import torch
from torch import nn
from torch.nn.utils import spectral_norm


class CategoryConditionalBatchNorm2d(nn.Module):
    def __init__(self, num_channels: int = 128, num_cond: int = 10):
        super(CategoryConditionalBatchNorm2d, self).__init__()
        self.num_channels = num_channels
        self.num_cond = num_cond
        self.norm = nn.BatchNorm2d(num_channels, affine=False)
        self.embed = nn.Embedding(num_cond, num_channels * 2)
        self._init_weights()  # Начальное γ ≈ 1, β ≈ 0.

    def _init_weights(self):
        nn.init.ones_(self.embed.weight[:, :self.num_channels])
        nn.init.zeros_(self.embed.weight[:, self.num_channels:])

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        assert x.dim() == 4 and x.size(1) == self.num_channels, \
            f"Not compatible size. Should be (bs, {self.num_channels}, h, w)."
        out = self.norm(x)
        gamma_beta = self.embed(cond.flatten())
        gamma, beta = gamma_beta.chunk(2, dim=1)
        gamma = gamma.view(-1, x.size(1), 1, 1)
        beta = beta.view(-1, x.size(1), 1, 1)
        return gamma * out + beta


class UpResNetBlock(nn.Module):
    def __init__(self, num_cond: int, in_ch: int = 128):
        super(UpResNetBlock, self).__init__()
        self.ccbn1 = CategoryConditionalBatchNorm2d(num_channels=in_ch, num_cond=num_cond)
        self.ccbn2 = CategoryConditionalBatchNorm2d(num_channels=in_ch, num_cond=num_cond)
        self.upsample1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.upsample2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv1 = nn.Conv2d(in_channels=in_ch, out_channels=in_ch, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels=in_ch, out_channels=in_ch, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(in_channels=in_ch, out_channels=in_ch, kernel_size=3, padding=1)
        self.activation = nn.ReLU()

    def main_chain(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = self.activation(self.ccbn1(x, y))
        x = self.conv1(self.upsample1(x))
        x = self.activation(self.ccbn2(x, y))
        x = self.conv2(x)
        return x

    def skip_connection(self, x: torch.Tensor):
        x = self.conv3(self.upsample2(x))
        return x

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = self.main_chain(x, y) + self.skip_connection(x)
        return x


class ResNetGenerator(nn.Module):
    def __init__(self, out_channels: int = 1, hidden_dim: int = 128, num_cond: int = 10):
        super(ResNetGenerator, self).__init__()
        self.reshape = nn.Sequential(
            nn.Flatten(),  # (bs, hidden_dim, 1, 1) --> (bs, hidden_dim)
            nn.Linear(hidden_dim, hidden_dim * 4 * 4),  # (bs, hidden_dim) --> (bs, hidden_dim * 4 * 4)
            nn.Unflatten(1, (hidden_dim, 4, 4)),  # (bs, hidden_dim * 4 * 4) --> (bs, hidden_dim, 4, 4)
        )
        self.res_net_block1 = UpResNetBlock(num_cond=num_cond, in_ch=hidden_dim)
        self.res_net_block2 = UpResNetBlock(num_cond=num_cond, in_ch=hidden_dim)
        self.res_net_block3 = UpResNetBlock(num_cond=num_cond, in_ch=hidden_dim)
        self.output = nn.Sequential(
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, out_channels, kernel_size=3, stride=1, padding=1),
            nn.Tanh()
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = self.reshape(x)
        x = self.res_net_block1(x, y)
        x = self.res_net_block2(x, y)
        x = self.res_net_block3(x, y)
        x = self.output(x)
        return x


class DownResNetBlock(nn.Module):
    def __init__(self, num_cond: int = 10, in_ch: int = 128):
        super(DownResNetBlock, self).__init__()
        self.ccbn1 = CategoryConditionalBatchNorm2d(num_channels=in_ch, num_cond=num_cond)
        self.ccbn2 = CategoryConditionalBatchNorm2d(num_channels=in_ch, num_cond=num_cond)
        self.conv1 = spectral_norm(nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=1, padding=1))
        self.conv2 = spectral_norm(nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=1, padding=1))
        self.conv3 = spectral_norm(nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=1, padding=1))
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.activation = nn.ReLU()

    def main_chain(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = self.conv1(self.activation(self.ccbn1(x, y)))
        x = self.conv2(self.activation(self.ccbn2(x, y)))
        x = self.pool(x)
        return x

    def skip_connection(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv3(self.pool(x))
        return x

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = self.main_chain(x, y) + self.skip_connection(x)
        return x


class ResNetDiscriminator(nn.Module):
    def __init__(self, input_channels: int = 1, hidden_dim: int = 128, num_cond: int = 10):
        super(ResNetDiscriminator, self).__init__()
        self.conv = nn.Sequential(
            spectral_norm(nn.Conv2d(input_channels, hidden_dim, kernel_size=3, stride=1, padding=1)),
            nn.ReLU(),
            spectral_norm(nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=1, padding=1)),
            nn.AvgPool2d(2, 2),
        )
        self.res_net_block1 = DownResNetBlock(num_cond=num_cond, in_ch=hidden_dim)
        self.res_net_block2 = DownResNetBlock(num_cond=num_cond, in_ch=hidden_dim)
        self.res_net_block3 = DownResNetBlock(num_cond=num_cond, in_ch=hidden_dim)
        self.output = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            spectral_norm(nn.Linear(hidden_dim, 1)),
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.res_net_block1(x, y)
        x = self.res_net_block2(x, y)
        x = self.res_net_block3(x, y)
        x = self.output(x)
        return x


class GAN(nn.Module):
    def __init__(self, generator: nn.Module, discriminator: nn.Module):
        super(GAN, self).__init__()
        self.generator = generator
        self.discriminator = discriminator

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = self.generator(x, y)
        x = self.discriminator(x, y)
        return x
