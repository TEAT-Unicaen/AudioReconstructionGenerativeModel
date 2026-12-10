import math

import torch
from torch import nn
from torch.nn import functional as F


def _activation(name):
    activations = {
        "elu": nn.ELU,
        "relu": nn.ReLU,
        "leaky_relu": nn.LeakyReLU,
        "tanh": nn.Tanh,
    }
    try:
        return activations[name.lower()]()
    except KeyError as exc:
        raise ValueError(f"Unsupported activation: {name}") from exc


def _initialize(module):
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.trunc_normal_(module.weight, std=0.05, a=-0.1, b=0.1)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def _symmetric_pad(x, padding):
    left, right, top, bottom = padding
    if left or right:
        width = x.shape[-1]
        indices = torch.arange(-left, width + right, device=x.device)
        indices = indices.remainder(2 * width)
        indices = torch.where(indices < width, indices, 2 * width - 1 - indices)
        x = x.index_select(-1, indices)
    if top or bottom:
        height = x.shape[-2]
        indices = torch.arange(-top, height + bottom, device=x.device)
        indices = indices.remainder(2 * height)
        indices = torch.where(indices < height, indices, 2 * height - 1 - indices)
        x = x.index_select(-2, indices)
    return x


def _same_symmetric(x, kernel_size):
    height, width = kernel_size
    top = height // 2
    bottom = top - (1 - height % 2)
    left = width // 2
    right = left - (1 - width % 2)
    return _symmetric_pad(x, (left, right, top, bottom))


def _fit_spatial(x, reference):
    target_height, target_width = reference.shape[-2:]
    height, width = x.shape[-2:]
    if height > target_height:
        start = (height - target_height) // 2
        x = x[..., start : start + target_height, :]
    if width > target_width:
        start = (width - target_width) // 2
        x = x[..., start : start + target_width]
    height, width = x.shape[-2:]
    if height < target_height or width < target_width:
        pad_height = target_height - height
        pad_width = target_width - width
        x = _symmetric_pad(
            x,
            (
                pad_width // 2,
                pad_width - pad_width // 2,
                pad_height // 2,
                pad_height - pad_height // 2,
            ),
        )
    return x


class DenseBlock(nn.Module):
    def __init__(self, input_channels, channels, num_layers, activation):
        super().__init__()
        self.convs = nn.ModuleList(
            nn.Conv2d(input_channels + index * channels, channels, kernel_size=3)
            for index in range(num_layers)
        )
        self.activation = _activation(activation)

    def forward(self, x):
        features = x
        output = None
        for conv in self.convs:
            output = self.activation(conv(_same_symmetric(features, (3, 3))))
            features = torch.cat((output, features), dim=1)
        return output


class IBlock(nn.Module):
    def __init__(self, input_channels, channels, activation, num_tfc):
        super().__init__()
        self.dense = DenseBlock(input_channels, channels, num_tfc, activation)
        self.residual = nn.Conv2d(input_channels, channels, kernel_size=1)

    def forward(self, x):
        return self.dense(x) + self.residual(x)


class EBlock(nn.Module):
    def __init__(self, input_channels, channels_in, channels_out, activation, num_tfc):
        super().__init__()
        self.inner = IBlock(input_channels, channels_in, activation, num_tfc)
        self.down = nn.Conv2d(
            channels_in, channels_out, kernel_size=4, stride=2
        )
        self.down_activation = _activation(activation)

    def forward(self, x):
        bridge = self.inner(x)
        down = self.down(_same_symmetric(bridge, (4, 4)))
        return self.down_activation(down), bridge


class DBlock(nn.Module):
    def __init__(self, input_channels, channels, activation, num_tfc):
        super().__init__()
        self.up_conv = nn.ConvTranspose2d(
            input_channels, channels, kernel_size=4, stride=2
        )
        self.up_activation = _activation(activation)
        self.projection = (
            nn.Conv2d(input_channels, channels, kernel_size=1)
            if input_channels != channels
            else nn.Identity()
        )
        self.projection_activation = _activation(activation)
        self.inner = IBlock(2 * channels, channels, activation, num_tfc)

    def forward(self, x, bridge):
        upsampled = F.interpolate(x, scale_factor=2, mode="nearest")
        upsampled = self.projection_activation(self.projection(upsampled))
        transposed = self.up_activation(self.up_conv(x))
        x = _fit_spatial(transposed, upsampled) + upsampled
        x = torch.cat((_fit_spatial(x, bridge), bridge), dim=1)
        return self.inner(x)


class Encoder(nn.Module):
    def __init__(
        self, channels, depth, activation, num_tfc, input_channels=None
    ):
        super().__init__()
        blocks = []
        for index in range(depth):
            blocks.append(
                EBlock(
                    (
                        input_channels
                        if index == 0 and input_channels is not None
                        else channels[index]
                    ),
                    channels[index],
                    channels[index + 1],
                    activation,
                    num_tfc,
                )
            )
        self.blocks = nn.ModuleList(blocks)
        self.bottleneck = IBlock(
            channels[depth], channels[depth], activation, num_tfc
        )

    def forward(self, x):
        bridges = []
        for block in self.blocks:
            x, bridge = block(x)
            bridges.append(bridge)
        return self.bottleneck(x), bridges


class Decoder(nn.Module):
    def __init__(self, channels, depth, activation, num_tfc):
        super().__init__()
        self.blocks = nn.ModuleList(
            DBlock(
                channels[index + 1], channels[index], activation, num_tfc
            )
            for index in range(depth)
        )

    def forward(self, x, bridges):
        for index in range(len(self.blocks) - 1, -1, -1):
            x = self.blocks[index](x, bridges[index])
        return x


class SAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.feature = nn.Conv2d(channels, channels, kernel_size=3)
        self.residual = nn.Conv2d(channels, 2, kernel_size=3)
        self.attention = nn.Conv2d(2, channels, kernel_size=3)

    def forward(self, features, spectrogram):
        feature = self.feature(_same_symmetric(features, (3, 3)))
        residual = self.residual(_same_symmetric(features, (3, 3)))
        prediction = residual + spectrogram
        mask = torch.sigmoid(
            self.attention(_same_symmetric(prediction, (3, 3)))
        )
        return feature * mask + features, prediction


class UNetStage(nn.Module):
    def __init__(
        self,
        input_channels,
        channels,
        depth,
        activation,
        num_tfc,
        encoder_input_channels=None,
    ):
        super().__init__()
        self.initial = nn.Conv2d(input_channels, channels[0], kernel_size=7)
        self.initial_activation = _activation(activation)
        self.encoder = Encoder(
            channels,
            depth,
            activation,
            num_tfc,
            input_channels=encoder_input_channels,
        )
        self.decoder = Decoder(channels, depth, activation, num_tfc)

    def forward(self, x, extra_features=None):
        x = self.initial_activation(self.initial(_same_symmetric(x, (7, 7))))
        if extra_features is not None:
            x = torch.cat((x, extra_features), dim=1)
        x, bridges = self.encoder(x)
        return self.decoder(x, bridges)


class MultiStageDenoise(nn.Module):
    def __init__(self, unet_args):
        super().__init__()
        self.depth = int(unet_args.depth)
        if not 1 <= self.depth <= 6:
            raise ValueError("unet.depth must be between 1 and 6")
        self.use_frequency_encoding = bool(unet_args.use_fencoding)
        self.use_sam = bool(unet_args.use_SAM)
        self.num_stages = int(unet_args.num_stages)
        self.frequency_dim = int(unet_args.f_dim)
        self.activation = unet_args.activation
        self.num_tfc = int(unet_args.num_tfc)
        if self.num_stages < 1:
            raise ValueError("unet.num_stages must be at least 1")
        if self.num_tfc < 1:
            raise ValueError("unet.num_tfc must be at least 1")
        self.channels = [32, 64, 64, 128, 128, 256, 512]
        encoded_channels = 12 if self.use_frequency_encoding else 2

        self.stage1 = UNetStage(
            encoded_channels,
            self.channels,
            self.depth,
            self.activation,
            self.num_tfc,
        )
        self.final = nn.Conv2d(self.channels[0], 2, kernel_size=3)
        if self.num_stages > 1:
            self.sam = SAM(self.channels[0])
            self.stage2 = UNetStage(
                encoded_channels,
                self.channels,
                self.depth,
                self.activation,
                self.num_tfc,
                encoder_input_channels=2 * self.channels[0],
            )
        self.apply(_initialize)

    def _add_frequency_encoding(self, x):
        if not self.use_frequency_encoding:
            return x
        if x.shape[-1] != self.frequency_dim:
            raise ValueError(
                f"Expected {self.frequency_dim} frequency bins, got {x.shape[-1]}"
            )
        bins = torch.linspace(
            0, 1, self.frequency_dim, device=x.device, dtype=x.dtype
        )
        embeddings = torch.stack(
            [torch.cos((2**index) * math.pi * bins) for index in range(10)],
            dim=0,
        )
        embeddings = embeddings.view(1, 10, 1, self.frequency_dim)
        embeddings = embeddings.expand(x.shape[0], -1, x.shape[-2], -1)
        return torch.cat((x, embeddings), dim=1)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 2:
            raise ValueError("Expected spectrogram input with shape [batch, 2, time, frequency]")
        encoded = self._add_frequency_encoding(x)
        features1 = self.stage1(encoded)
        if self.num_stages <= 1:
            return self.final(_same_symmetric(features1, (3, 3)))
        guided, prediction1 = self.sam(features1, x)
        features2 = self.stage2(
            encoded, guided if self.use_sam else features1
        )
        prediction2 = self.final(_same_symmetric(features2, (3, 3)))
        return prediction2, prediction1


def build_model_denoise(unet_args=None):
    if unet_args is None:
        raise ValueError("unet_args is required")
    return MultiStageDenoise(unet_args)
