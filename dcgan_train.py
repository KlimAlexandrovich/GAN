# %%
import sys
import os
import warnings
from typing import Callable

# %%
warnings.filterwarnings("ignore")
# %%
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

# %%
if os.path.abspath("package") not in sys.path: sys.path.append(os.path.abspath("package"))
# %%
from package import modules as pm
from package.configs import Configurations, LogsConfig
from package.data import build_dataset, TensorDictDataset, KaggleDataConfig
from package.preprocessing import IncrementalLabelEncoder
from package.base_types import GeneratorModule, DiscriminatorModule
from package.Logger import Logger
from package.train import GANTrainer, Optimizer
from package.utils import is_image


class Generator(nn.Module, GeneratorModule):
    def __init__(self, output: nn.Module = nn.Identity()):
        super(Generator, self).__init__()
        self.net = nn.Sequential(
            pm.ConvBlock(64 * 8, kernel_size=2, stride=1, padding=1, down=False),
            pm.ConvBlock(64 * 4, kernel_size=3, stride=1, padding=1, down=False),
            pm.ConvBlock(64 * 2, kernel_size=3, stride=1, padding=1, down=False),
            pm.ConvBlock(64 * 1, kernel_size=3, stride=1, padding=1, down=False),
            pm.ConvBlock(1, kernel_size=3, stride=1, padding=1, down=False, final=True),
            output
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1, 1, 1)
        return self.net(x)


class Discriminator(nn.Module, DiscriminatorModule):
    def __init__(self, output: nn.Module = nn.Identity()):
        super(Discriminator, self).__init__()
        self.main = nn.Sequential(
            nn.LazyConv2d(64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            pm.ConvBlock(64 * 2, kernel_size=4, stride=2, padding=1, down=True),
            pm.ConvBlock(64 * 4, kernel_size=4, stride=2, padding=1, down=True),
            pm.ConvBlock(64 * 8, kernel_size=4, stride=2, padding=1, down=True),
            pm.ConvBlock(1, kernel_size=3, stride=1, padding=0, down=True, final=True),
            output
        )

    def forward(self, x: torch.Tensor):
        x: torch.Tensor = self.main(x)
        return x.flatten(start_dim=1)


if __name__ == "__main__":
    # ------------------------------------
    config: Configurations = Configurations(
        hidden_size=256, batch_size=128, lr=2e-4, n_epochs=50, dev=torch.device("mps")
    )
    logs_config: LogsConfig = LogsConfig(log_dir="logs", metrics_save_freq=1, weights_save_freq=5)
    data_config: KaggleDataConfig = KaggleDataConfig().download()
    class_names: tuple[str] = ("Angry", "Happy")
    data_storage = data_config.as_list(lambda path: os.path.dirname(path).endswith(class_names) and is_image(path))
    # ------------------------------------
    label_encoder: IncrementalLabelEncoder = IncrementalLabelEncoder(unknown_token=-1)
    get_dir_name: Callable[[str], str] = lambda label: os.path.basename(os.path.dirname(label))
    label2tensor: Callable[[str], torch.Tensor] = lambda label: torch.tensor(
        label_encoder([get_dir_name(label)])
    ).long()

    # ------------------------------------
    dset = build_dataset(
        data=data_storage[:],
        img_transform=pm.InputReader(size=(48, 48)),
        trg_transform=label2tensor,
        img_shape=(1, 48, 48),
        memmap=data_config.memmap_path,
    )
    # ------------------------------------
    assert -1 <= dset["images"].min().item() < dset["images"].max().item() <= 1, "Input data is not normalized."
    print(f"{dset["images"].min().item()} < x < {dset["images"].max().item()}")
    # ------------------------------------
    # Split the dataset into training (85%) and validation (15%) sets.
    train_dset, valid_dset = random_split(dset, (0.85, 0.15))
    # ------------------------------------
    # If using memmap, torch can raise an exception for in-place operations for locked TensorDict.
    # To avoid this, the dataloader will unlock batches from the memmap.
    ldr_kwargs = dict(batch_size=config.batch_size, collate_fn=lambda x: x.unlock_().to(config.dev))
    train_ldr: DataLoader[TensorDictDataset] = DataLoader(train_dset, shuffle=True, **ldr_kwargs)
    valid_ldr: DataLoader[TensorDictDataset] = DataLoader(valid_dset, **ldr_kwargs)
    # ------------------------------------
    generator = Generator(output=nn.Tanh())
    discriminator = Discriminator(output=nn.Sigmoid())
    # Default augmentation arguments (with no effect).
    augment_params: dict[str, float] = dict(
        color_noise_std=0.05,
        brightness_range=0.0,
        brightness_offset=1.0,
        contrast_range=0.0,
        contrast_offset=1.,
        translation_ratio=0.1,
        cutout_ratio=0.1,
    )
    logger = Logger("generator", "discriminator", options=logs_config, exp_name="DCGAN")
    # ------------------------------------
    dis_pipeline = pm.build_dis_pipeline(generator, discriminator, config.hidden_size, **augment_params).to(config.dev)
    gen_pipeline = pm.build_gen_pipeline(generator, discriminator, config.hidden_size, **augment_params).to(config.dev)
    # ------------------------------------
    dis_pipeline = pm.init_lazy_layers(dis_pipeline, next(iter(train_ldr))).apply(pm.weights_init)
    gen_pipeline = pm.init_lazy_layers(gen_pipeline, next(iter(train_ldr))).apply(pm.weights_init)
    # ------------------------------------
    last_generator: str | None = logger.get_last_update("generator")
    last_discriminator: str | None = logger.get_last_update("discriminator")
    # ------------------------------------
    if last_generator is not None: generator.load_state_dict(torch.load(last_generator))
    if last_discriminator is not None: discriminator.load_state_dict(torch.load(last_discriminator))
    # ------------------------------------
    print(f"Generator has {int(pm.n_parameters(generator))} parameters.")
    print(f"Discriminator has {int(pm.n_parameters(discriminator))} parameters.")
    # ------------------------------------
    trainer = GANTrainer(
        gen=gen_pipeline,
        dis=dis_pipeline,
        gen_opt=Optimizer(
            get_params=lambda: generator.parameters(),
            get_state=lambda: generator.state_dict(),
            loss_fn=pm.GANLoss(real_key="pred_real", fake_key="pred_fake", criterion=nn.BCELoss(reduction="mean")),
            options=config
        ),
        dis_opt=Optimizer(
            get_params=lambda: discriminator.parameters(),
            get_state=lambda: discriminator.state_dict(),
            loss_fn=pm.GANLoss(real_key="pred_real", fake_key="pred_fake", criterion=nn.BCELoss(reduction="mean")),
            options=config
        ),
        manager=logger
    )
    # ------------------------------------
    trainer.start_loop(200, train_ldr, valid_ldr)
