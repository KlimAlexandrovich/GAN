import numpy as np
import torch
from torch import nn
from torchvision import io
from torchvision import transforms as tvt
from tensordict import TensorDict
from tensordict.nn import TensorDictModule, TensorDictSequential
import random
from typing import Any, Optional
# Custom modules.
from data import TensorDictDataset
from base_types import GeneratorModule, DiscriminatorModule, TrainState, LossFunction


# %%
class InputReader(tvt.Compose):
    """
    An image preprocessing pipeline that reads, resizes, and normalizes images.

    Args:
        size: Target image size (height, width).
        dtype: Target torch data type.
    """

    def __init__(self, size: tuple[int, int] = (48, 48), dtype: torch.dtype = torch.float32):
        super(InputReader, self).__init__([
            tvt.Lambda(lambda x: io.decode_image(x, mode=io.ImageReadMode.GRAY)),
            tvt.Resize(size),
            tvt.Grayscale(),
            tvt.Lambda(lambda x: (x / 255.).to(dtype)),
            tvt.Normalize((0.5,), (0.5,)),
        ])


class ModeSetter(nn.Module):
    """
    A wrapper to control the training mode and gradient requirements of a submodule.
    Useful for switching between Generator and Discriminator steps in a pipeline.
    Warning: **Causes problems due to gradient flow disturbances in a GAN training process.**
    """

    def __init__(self, model: nn.Module, train_mode: bool):
        super().__init__()
        self.model = model
        self.train_mode = train_mode

    def has_uninitialized_params(self):
        """ Checks if the model has any PyTorch Lazy parameters. """
        attr: str = "has_uninitialized_params"
        return any(module.has_uninitialized_params() for module in self.model.modules() if hasattr(module, attr))

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """
        Sets the model to the specified train/eval mode and enables/disables gradients.
        If the global module is in eval mode, the submodule will also be in eval mode.
        """
        mode: bool = self.train_mode if self.training else False
        self.model.train(mode)
        if not self.has_uninitialized_params(): self.model.requires_grad_(mode)
        return self.model(*args, **kwargs)


class RandomNoise(nn.Module):
    """
    Generates a random noise tensor (latent vector Z).

    Args:
        shape: The shape of the noise tensor (excluding batch size).
    """

    def __init__(self, shape: tuple[int, ...]):
        super().__init__()
        self.shape = shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """ Returns a noise tensor on the same device as the input tensor. """
        return torch.randn((x.size(0), *self.shape), device=x.device).float()


def n_parameters(module: nn.Module) -> int:
    """ Calculate the total number of trainable parameters in a module. """
    total: int = 0
    for param in module.parameters(): total += np.prod(list(param.shape))
    return total


# %% md
## Differentiable Augmentation (DiffAugment)
# ** Implementation of DiffAugment, which applies differentiable transformations to
# both real and fake images to improve training stability and data efficiency. **


class DiffAugment(nn.Module):
    """
    Applies differentiable augmentations: color jittering, translation, and cutout.

    Args:
        color_noise_std: Standard deviation for Gaussian color noise.
        brightness_range: Range for random brightness adjustment.
        brightness_offset: Minimum brightness value.
        contrast_range: Range for random contrast adjustment.
        contrast_offset: Minimum contrast value.
        translation_ratio: Maximum translation shift as a percentage of image size.
        cutout_ratio: Size of the cutout square as a percentage of image size.
    """

    def __init__(
            self,
            color_noise_std: float = 0.1,
            brightness_range: float = 0.5,
            brightness_offset: float = 0.75,
            contrast_range: float = 0.4,
            contrast_offset: float = 0.8,
            translation_ratio: float = 0.125,
            cutout_ratio: float = 0.15
    ):
        super(DiffAugment, self).__init__()
        self.color_noise_std = color_noise_std
        self.brightness_range = brightness_range
        self.brightness_offset = brightness_offset
        self.contrast_range = contrast_range
        self.contrast_offset = contrast_offset
        self.translation_ratio = translation_ratio
        self.cutout_ratio = cutout_ratio

    def _color(self, x: torch.Tensor) -> torch.Tensor:
        """ Applies color-based augmentations (noise, brightness, contrast). """
        # Add Gaussian noise.
        if self.color_noise_std > 0:
            x = x + (torch.randn_like(x) * self.color_noise_std)

        # Adjust brightness.
        mean = x.mean(dim=(2, 3), keepdim=True)
        brightness = torch.rand_like(mean) * self.brightness_range + self.brightness_offset
        x = (x - mean) * brightness + mean

        # Adjust contrast.
        contrast = torch.rand_like(x) * self.contrast_range + self.contrast_offset
        x = (x * contrast).clamp(-1, 1)
        return x

    def _translation(self, x: torch.Tensor) -> torch.Tensor:
        """ Applies random pixel-level translation. """
        shift = int(self.translation_ratio * x.shape[-1])
        if shift > 0:
            dx, dy = [torch.randint(-shift, shift + 1, ()).item() for _ in range(2)]
            x = torch.roll(x, (dy, dx), dims=(2, 3))
        return x

    def _cutout(self, x: torch.Tensor) -> torch.Tensor:
        """ Applies random cutout (masking out a square area). """
        cut = int(self.cutout_ratio * x.shape[-1])
        if cut > 0:
            h, w = x.shape[-2], x.shape[-1]
            cx, cy = random.randint(0, w - 1), random.randint(0, h - 1)
            y1, y2 = max(cy - cut, 0), min(cy + cut, h)
            x1, x2 = max(cx - cut, 0), min(cx + cut, w)
            mask = torch.ones_like(x)
            mask[:, :, y1:y2, x1:x2] = 0
            x = x * mask
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """ Performs augmentations only during training. """
        if not self.training: return x
        x = self._color(x)
        x = self._translation(x)
        x = self._cutout(x)
        return x


# %%
class FullyConnectedBlock(nn.Sequential):
    """ A building block for fully connected networks with Linear, BatchNorm, ReLU, and Dropout layers. """

    def __init__(self, out_features: int, final: bool = False, drop: float = 0.2):
        """ Initialize the block. 'final' flag removes normalization, activation, and dropout. """
        super(FullyConnectedBlock, self).__init__(
            nn.LazyLinear(out_features),
            nn.BatchNorm1d(out_features) if not final else nn.Identity(),
            nn.ReLU() if not final else nn.Identity(),
            nn.Dropout(drop) if not final else nn.Identity()
        )


class ConvBlock(nn.Sequential):
    """ A building block for convolutional networks with Conv2d, BatchNorm, LeakyReLU, and Dropout layers. """

    def __init__(
            self,
            out_channels: int,
            kernel_size: int | tuple[int, int],
            stride: int | tuple[int, int] = 1,
            padding: int | tuple[int, int] = 0,
            dilation: int | tuple[int, int] = 1,
            down: bool = True,
            final: bool = False,
            drop: float = 0.2
    ):
        """ Initialize the block. Supports downsampling (strided convolution)
            and upsampling (bilinear interpolation and convolution).
            'final' flag removes normalization, activation, and dropout. """
        # Using a combination of "Upsample" and "Conv2d" for minimizing artifacts in generated images discussion in next work:
        # "HingeRLC-GAN: Combating Mode Collapse with Hinge Loss and RLC Regularization" (https://arxiv.org/abs/2503.19074)
        resizing: nn.Module = nn.LazyConv2d(
            out_channels, kernel_size, stride, padding, dilation
        ) if down else nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear"),
            nn.LazyConv2d(out_channels, kernel_size, stride, padding, dilation)
        )
        super(ConvBlock, self).__init__(
            resizing,
            nn.BatchNorm2d(out_channels) if not final else nn.Identity(),
            nn.LeakyReLU() if not final else nn.Identity(),
            nn.Dropout2d(drop) if not final else nn.Identity()
        )


# %% md
### Loss Functions
class GANLoss(nn.Module, LossFunction):
    """
    Standard GAN loss using Binary Cross Entropy (BCE).
    Supports both Generator and Discriminator steps.
    """

    def __init__(self, real_key: str, fake_key: str, criterion: Optional[nn.Module] = None):
        super(GANLoss, self).__init__()
        self.real_key, self.fake_key = real_key, fake_key
        self.criterion = nn.BCEWithLogitsLoss(reduction="mean") if (criterion is None) else criterion

    def forward(self, td: TensorDict, state: TrainState) -> torch.Tensor:
        assert state in (TrainState.GEN, TrainState.DIS), f"Method not implemented for state: {state}."
        # Generator Loss: Attempt to fool the discriminator (fake images as "1").
        if state == TrainState.GEN: return self.criterion(td[self.fake_key], torch.ones_like(td[self.fake_key]))
        # Discriminator Loss: Classify real images as "1" and fake images as "0".
        loss_real: torch.Tensor = self.criterion(td[self.real_key], torch.ones_like(td[self.real_key]))
        loss_fake: torch.Tensor = self.criterion(td[self.fake_key], torch.zeros_like(td[self.fake_key]))
        return (loss_real + loss_fake) / 2


class HingeLoss(nn.Module, LossFunction):
    """
    Hinge loss for GANs. Often more stable than BCE, especially with Spectral Normalization.
    """

    def __init__(self, real_key: str, fake_key: str):
        super().__init__()
        self.real_key = real_key
        self.fake_key = fake_key

    def forward(self, td: TensorDict, state: TrainState) -> torch.Tensor:
        assert state in (TrainState.GEN, TrainState.DIS), f"Method not implemented for state: {state}."
        # Generator: minimize -D(G(z))
        if state == TrainState.GEN: return -td[self.fake_key].mean()
        # Discriminator: max(0, 1 - D(x)) + max(0, 1 + D(G(z)))
        loss_real = torch.relu(1.0 - td[self.real_key]).mean()
        loss_fake = torch.relu(1.0 + td[self.fake_key]).mean()
        return loss_real + loss_fake


# %%
def init_lazy_layers(network: nn.Module, data: TensorDictDataset) -> nn.Module:
    """ Perform a dummy forward pass to initialize PyTorch Lazy layers. """
    _ = network(data)
    return network


def weights_init(module: nn.Module) -> None:
    classname: str = module.__class__.__name__
    if classname.find("Conv2d") != -1:
        nn.init.normal_(module.weight.data, 0.0, 0.02)
        if module.bias is not None:
            nn.init.constant_(module.bias.data, 0)
    elif classname.find("BatchNorm2d") != -1:
        nn.init.normal_(module.weight.data, 1.0, 0.02)
        nn.init.constant_(module.bias.data, 0)
    elif classname.find("Linear") != -1:
        nn.init.normal_(module.weight.data, 0.0, 0.02)
        if module.bias is not None:
            nn.init.constant_(module.bias.data, 0)


# %%
def build_dis_pipeline(
        gen: GeneratorModule, dis: DiscriminatorModule, hidden_size: int, **aug_kwargs
) -> TensorDictSequential:
    """
    Constructs the Discriminator training pipeline.
    Includes: noise generation, fake image generation, augmentation, and discriminator forward passes.
    """
    return TensorDictSequential(
        TensorDictModule(RandomNoise((hidden_size,)), in_keys=["images"], out_keys=["noise"]),
        TensorDictModule(gen, in_keys=["noise"], out_keys=["fake_images"]),
        TensorDictModule(DiffAugment(**aug_kwargs), in_keys=["images"], out_keys=["aug_real"]),
        TensorDictModule(DiffAugment(**aug_kwargs), in_keys=["fake_images"], out_keys=["aug_fake"]),
        TensorDictModule(dis, in_keys=["aug_real"], out_keys=["pred_real"]),
        TensorDictModule(dis, in_keys=["aug_fake"], out_keys=["pred_fake"]),
    )


def build_gen_pipeline(
        gen: GeneratorModule, dis: DiscriminatorModule, hidden_size: int, **aug_kwargs
) -> TensorDictSequential:
    """
    Constructs the Generator training pipeline.
    Includes: noise generation, fake image generation, augmentation, and discriminator evaluation of fake images.
    """
    return TensorDictSequential(
        TensorDictModule(RandomNoise((hidden_size,)), in_keys=["images"], out_keys=["noise"]),
        TensorDictModule(gen, in_keys=["noise"], out_keys=["fake_images"]),
        TensorDictModule(DiffAugment(**aug_kwargs), in_keys=["fake_images"], out_keys=["aug_fake"]),
        TensorDictModule(dis, in_keys=["aug_fake"], out_keys=["pred_fake"]),
    )
