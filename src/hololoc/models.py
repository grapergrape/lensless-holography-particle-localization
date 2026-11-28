"""Compact convolutional regressors: hologram (1 x H x W) -> particle position (x, y, z).

Four fixed architectures share one building plan: a 3x3 convolution stem,
four stages of depthwise-separable residual blocks (stride 2 at the start of
stages 2-4), adaptive average pooling to a small position-aware grid and a
two-layer regression head.  Every convolution is followed by GroupNorm, which
normalises each sample on its own, so the network computes the same function
in training and in evaluation.
"""

from __future__ import annotations

import torch
import torch.nn as nn

GROUPNORM_GROUPS = 8


def make_feature_norm(channels: int, groups: int = GROUPNORM_GROUPS) -> nn.Module:
    if channels % groups:
        raise ValueError(f"GroupNorm needs channels ({channels}) divisible by groups ({groups})")
    return nn.GroupNorm(groups, channels)


class SeparableResidualBlock(nn.Module):
    """Depthwise-separable residual block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        stride: int = 1,
        dilation: int = 1,
        norm_groups: int = GROUPNORM_GROUPS,
    ) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=stride,
            padding=dilation,
            dilation=dilation,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.norm = make_feature_norm(out_channels, norm_groups)
        self.activation = nn.SiLU(inplace=True)
        self.shortcut = None
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                make_feature_norm(out_channels, norm_groups),
            )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = inputs if self.shortcut is None else self.shortcut(inputs)
        features = self.depthwise(inputs)
        features = self.pointwise(features)
        features = self.norm(features)
        return self.activation(features + residual)


class CompactHologramRegressor(nn.Module):
    """Variable-size regressor for single-channel hologram arrays.

    Adaptive spatial pooling retains a small position-aware grid instead of
    reducing every feature map to one translation-invariant scalar.  Optional
    coordinate channels make absolute detector position explicit.
    """

    def __init__(
        self,
        *,
        output_dim: int = 3,
        dropout_rate: float = 0.15,
        channels: tuple[int, ...] = (24, 48, 96, 192),
        blocks: tuple[int, ...] = (1, 2, 2, 1),
        pool_size: int = 2,
        coordinate_channels: bool = False,
        high_frequency_dilation: bool = False,
        architecture_name: str = "raw_small",
        norm_groups: int = GROUPNORM_GROUPS,
    ) -> None:
        super().__init__()
        if len(channels) != len(blocks) or not channels:
            raise ValueError("channels and blocks must have the same non-zero length")
        if pool_size <= 0:
            raise ValueError("pool_size must be positive")
        self.output_dim = output_dim
        self.coordinate_channels = coordinate_channels
        self.architecture_name = architecture_name
        input_channels = 3 if coordinate_channels else 1

        self.stem = nn.Sequential(
            nn.Conv2d(input_channels, channels[0], kernel_size=3, padding=1, bias=False),
            make_feature_norm(channels[0], norm_groups),
            nn.SiLU(inplace=True),
        )
        stages = []
        in_channels = channels[0]
        for stage_index, (out_channels, depth) in enumerate(zip(channels, blocks)):
            for block_index in range(depth):
                stride = 2 if stage_index > 0 and block_index == 0 else 1
                dilation = 1
                if high_frequency_dilation and stage_index >= len(channels) - 2 and stride == 1:
                    dilation = 2 if block_index % 2 == 0 else 4
                stages.append(
                    SeparableResidualBlock(
                        in_channels,
                        out_channels,
                        stride=stride,
                        dilation=dilation,
                        norm_groups=norm_groups,
                    )
                )
                in_channels = out_channels
        self.encoder = nn.Sequential(*stages)
        self.spatial_pool = nn.AdaptiveAvgPool2d((pool_size, pool_size))
        hidden = max(64, channels[-1])
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels[-1] * pool_size * pool_size, hidden),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden, output_dim),
        )
        self.model_spec = {
            "architecture_name": architecture_name,
            "channels": list(channels),
            "blocks": list(blocks),
            "pool_size": pool_size,
            "coordinate_channels": coordinate_channels,
            "high_frequency_dilation": high_frequency_dilation,
            "dropout_rate": dropout_rate,
            "output_dim": output_dim,
            "normalisation": {"kind": "groupnorm", "groups": norm_groups},
        }

    @staticmethod
    def _with_coordinates(inputs: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = inputs.shape
        dtype = inputs.dtype
        device = inputs.device
        x = torch.linspace(-1.0, 1.0, width, dtype=dtype, device=device)
        y = torch.linspace(-1.0, 1.0, height, dtype=dtype, device=device)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        coordinates = torch.stack((xx, yy), dim=0).expand(batch, -1, -1, -1)
        return torch.cat((inputs, coordinates), dim=1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.dim() == 3:
            inputs = inputs.unsqueeze(1)
        if inputs.dim() != 4 or inputs.shape[1] != 1:
            raise ValueError(f"Expected BCHW input with one channel, got {tuple(inputs.shape)}")
        if self.coordinate_channels:
            inputs = self._with_coordinates(inputs)
        features = self.stem(inputs)
        features = self.encoder(features)
        features = self.spatial_pool(features)
        return self.regressor(features)

    def count_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)


ARCHITECTURES: dict[str, dict] = {
    "raw_tiny": {
        "channels": (16, 32, 64, 128),
        "blocks": (1, 1, 1, 1),
        "pool_size": 2,
    },
    "raw_small": {
        "channels": (24, 48, 96, 192),
        "blocks": (1, 2, 2, 1),
        "pool_size": 2,
    },
    "raw_coord": {
        "channels": (24, 48, 96, 192),
        "blocks": (1, 2, 2, 1),
        "pool_size": 4,
        "coordinate_channels": True,
    },
    "raw_hf_lite": {
        "channels": (24, 48, 96, 192),
        "blocks": (1, 2, 3, 2),
        "pool_size": 4,
        "high_frequency_dilation": True,
    },
}
ARCHITECTURE_NAMES = tuple(ARCHITECTURES)


def create_model(
    architecture_name: str,
    *,
    output_dim: int = 3,
    dropout_rate: float = 0.15,
    norm_groups: int = GROUPNORM_GROUPS,
) -> CompactHologramRegressor:
    """Create one of the four architectures by name."""

    try:
        kwargs = ARCHITECTURES[architecture_name]
    except KeyError as error:
        raise ValueError(
            f"Unknown architecture {architecture_name!r}; choose one of: {', '.join(ARCHITECTURE_NAMES)}"
        ) from error
    return CompactHologramRegressor(
        output_dim=output_dim,
        dropout_rate=dropout_rate,
        architecture_name=architecture_name,
        norm_groups=norm_groups,
        **kwargs,
    )
