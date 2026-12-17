
"""Stage 1：Residual U-Net 邊緣生成器。

輸入：
    Masked Image + Mask + Known Edge
    灰階影像：1 + 1 + 1 = 3 channels
    RGB 影像：3 + 1 + 1 = 5 channels

輸出：
    單通道 Edge Logits，形狀為 (B, 1, H, W)。

設計：
    1. Encoder 提取多尺度特徵。
    2. Residual Blocks 學習遮罩內的邊緣結構。
    3. Skip Connections 保留高解析度資訊。
    4. Bilinear Upsampling 減少轉置卷積偽影。

注意：
    本模型不執行 Sigmoid。
    訓練時交由 BCEWithLogitsLoss 處理；
    推論時再使用 torch.sigmoid(logits)。
"""

import torch
import torch.nn.functional as F
from torch import nn


class ResidualBlock(nn.Module):
    """使用兩層卷積與殘差連接的特徵學習模組。"""

    def __init__(self, channels, dilation=1):
        super().__init__()

        if not isinstance(dilation, int) or dilation < 1:
            raise ValueError("dilation must be a positive integer")

        self.net = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
            ),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=False),

            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1
            ),
            nn.InstanceNorm2d(channels)
        )

        self.activation = nn.ReLU(inplace=False)

    def forward(self, x):
        residual = self.net(x)
        return self.activation(x + residual)


class EncoderBlock(nn.Module):
    """透過 Strided Convolution 降低解析度。"""

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=4,
                stride=2,
                padding=1
            ),
            nn.ReLU(inplace=False),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(inplace=False)
        )

    def forward(self, x):
        return self.net(x)


class DecoderBlock(nn.Module):
    """Bilinear 上採樣並融合 Encoder 的 Skip Features。"""

    def __init__(
        self,
        in_channels,
        skip_channels,
        out_channels
    ):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels + skip_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(inplace=False),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(inplace=False)
        )

    def forward(self, x, skip):
        x = F.interpolate(
            x,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        x = torch.cat(
            [x, skip],
            dim=1
        )

        return self.conv(x)


class EdgeGenerator(nn.Module):
    """Residual U-Net 邊緣生成器。

    介面與原版 EdgeGenerator 相同，
    可直接由既有 Stage1Trainer 建立模型。
    """

    def __init__(
        self,
        input_channels=5,
        base=32,
        residual_blocks=4,
        dilations=None,
    ):
        super().__init__()

        if input_channels not in (3, 5):
            raise ValueError(
                "input_channels 必須為 3（灰階）或 5（RGB）"
            )

        if base <= 0:
            raise ValueError("base 必須大於 0")

        if residual_blocks < 1:
            raise ValueError(
                "residual_blocks 必須至少為 1"
            )

        if dilations is None:
            dilations = [1] * residual_blocks
        if len(dilations) != residual_blocks:
            raise ValueError("dilations length must equal residual_blocks")
        self.dilations = tuple(dilations)

        # -----------------------------------------
        # 1. Encoder
        # -----------------------------------------

        self.input_conv = nn.Sequential(
            nn.Conv2d(
                input_channels,
                base,
                kernel_size=7,
                padding=3
            ),
            nn.ReLU(inplace=False)
        )

        self.encoder1 = EncoderBlock(
            base,
            base * 2
        )

        self.encoder2 = EncoderBlock(
            base * 2,
            base * 4
        )

        # -----------------------------------------
        # 2. Residual Bottleneck
        # -----------------------------------------

        self.mid = nn.Sequential(
            *[
                ResidualBlock(base * 4, dilation=dilation)
                for dilation in self.dilations
            ]
        )

        # -----------------------------------------
        # 3. Decoder + Skip Connections
        # -----------------------------------------

        self.decoder1 = DecoderBlock(
            in_channels=base * 4,
            skip_channels=base * 2,
            out_channels=base * 2
        )

        self.decoder2 = DecoderBlock(
            in_channels=base * 2,
            skip_channels=base,
            out_channels=base
        )

        # -----------------------------------------
        # 4. Edge Logits Output
        # -----------------------------------------

        self.output_conv = nn.Conv2d(
            base,
            1,
            kernel_size=7,
            padding=3
        )

    def forward(self, x):
        """執行 Encoder、Bottleneck 與 Decoder。"""

        # 高解析度特徵：512 × 512
        skip0 = self.input_conv(x)

        # 中解析度特徵：256 × 256
        skip1 = self.encoder1(skip0)

        # 低解析度特徵：128 × 128
        bottleneck = self.encoder2(skip1)

        # Residual 特徵學習
        bottleneck = self.mid(bottleneck)

        # 上採樣至 256 × 256
        x = self.decoder1(
            bottleneck,
            skip1
        )

        # 上採樣至 512 × 512
        x = self.decoder2(
            x,
            skip0
        )

        # 輸出 Raw Logits
        logits = self.output_conv(x)

        return logits


def build_edge_generator(cfg, channels):
    """建立與 YAML 相符的 G1；Stage 1/2 與推論共用。"""
    model = cfg["model"]
    options = model.get("edge_generator", {})
    return EdgeGenerator(
        input_channels=channels + 2,
        base=model["base_channels"],
        residual_blocks=options.get("residual_blocks", 4),
        dilations=options.get("dilations"),
    )
