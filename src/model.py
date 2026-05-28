"""
model.py - U-Net Architecture for Retinal Vessel Segmentation.

U-Net was originally proposed by Ronneberger et al. (2015) for biomedical
image segmentation. It uses an encoder-decoder structure with skip connections
that preserve fine spatial details lost during downsampling.

Architecture Overview:
    Input (3, 256, 256)
        ↓
    Encoder (contracting path):
        Block 1: 3  → 64   (conv × 2) → MaxPool 2×2
        Block 2: 64 → 128  (conv × 2) → MaxPool 2×2
        Block 3: 128→ 256  (conv × 2) → MaxPool 2×2
        Block 4: 256→ 512  (conv × 2) → MaxPool 2×2
        ↓
    Bottleneck: 512→ 1024  (conv × 2)
        ↓
    Decoder (expanding path):
        Up 4: TransposeConv + Skip from Block 4 → 512
        Up 3: TransposeConv + Skip from Block 3 → 256
        Up 2: TransposeConv + Skip from Block 2 → 128
        Up 1: TransposeConv + Skip from Block 1 → 64
        ↓
    Output conv 1×1: 64 → 1  (binary segmentation logit)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import src.config as cfg


# ─────────────────────────────────────────────
#  BUILDING BLOCKS
# ─────────────────────────────────────────────

class DoubleConv(nn.Module):
    """
    Two consecutive Conv → BatchNorm → ReLU blocks.

    This is the fundamental building block of U-Net.
    Using BatchNorm stabilizes training and allows higher learning rates.

    Shape: (N, in_ch, H, W) → (N, out_ch, H, W)  [spatial dims unchanged]
    """

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(p=dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class EncoderBlock(nn.Module):
    """
    Encoder (contracting) block: DoubleConv → MaxPool.

    Returns BOTH the feature map before pooling (for skip connections)
    and the downsampled feature map (fed to next level).

    Downsampling: spatial dims halved (H, W → H/2, W/2).
    """

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        self.conv = DoubleConv(in_channels, out_channels, dropout=dropout)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor):
        skip = self.conv(x)        # Feature map saved for skip connection
        down = self.pool(skip)     # Downsampled feature map for next encoder level
        return skip, down


class DecoderBlock(nn.Module):
    """
    Decoder (expanding) block: TransposeConv → Concatenate skip → DoubleConv.

    TransposeConv doubles spatial resolution (H, W → 2H, 2W).
    Skip connection from corresponding encoder level restores spatial detail.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        # Transpose convolution upsamples spatial dims × 2
        self.up   = nn.ConvTranspose2d(in_channels, out_channels,
                                        kernel_size=2, stride=2)
        # After concatenating skip connection, channel count doubles → out_channels * 2
        self.conv = DoubleConv(out_channels * 2, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)   # Upsample

        # Handle spatial size mismatch (can occur with odd input dimensions)
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=True)

        # Concatenate along channel dimension (skip features + upsampled features)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


# ─────────────────────────────────────────────
#  FULL U-NET
# ─────────────────────────────────────────────

class UNet(nn.Module):
    """
    Full U-Net for binary segmentation.

    Args:
        in_channels : Number of input image channels (3 for RGB).
        out_channels: Number of output channels (1 for binary segmentation).
        features    : List of channel sizes at each encoder stage.
                      Default [64, 128, 256, 512] matches original U-Net.
        dropout     : Dropout probability applied in bottleneck block.

    Input : (N, in_channels, H, W)
    Output: (N, out_channels, H, W)  ← raw logits (no sigmoid applied here)

    Note: BCEWithLogitsLoss combines sigmoid + BCE in one numerically stable op,
          so we do NOT apply sigmoid in forward(). Apply sigmoid at inference time.
    """

    def __init__(
        self,
        in_channels: int  = cfg.IMAGE_CHANNELS,
        out_channels: int = cfg.OUT_CHANNELS,
        features: list    = cfg.FEATURES,
        dropout: float    = cfg.DROPOUT,
    ):
        super().__init__()

        self.in_channels  = in_channels
        self.out_channels = out_channels
        self.features     = features

        # ── Encoder ────────────────────────────────────────────────────
        self.encoder_blocks = nn.ModuleList()
        prev_channels = in_channels
        for feat in features:
            self.encoder_blocks.append(EncoderBlock(prev_channels, feat))
            prev_channels = feat

        # ── Bottleneck ─────────────────────────────────────────────────
        # Deepest representation: no pooling, just double convolution
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2, dropout=dropout)

        # ── Decoder ────────────────────────────────────────────────────
        self.decoder_blocks = nn.ModuleList()
        reversed_features = list(reversed(features))
        in_feat = features[-1] * 2          # Bottleneck output channels
        for feat in reversed_features:
            self.decoder_blocks.append(DecoderBlock(in_feat, feat))
            in_feat = feat

        # ── Final 1×1 convolution ───────────────────────────────────────
        # Maps last decoder feature map to segmentation logits
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

        # Initialize weights using Kaiming (He) initialization
        self._initialize_weights()

    def _initialize_weights(self):
        """
        Apply Kaiming normal initialization to Conv2d layers and
        constant initialization to BatchNorm layers.
        This helps the network converge faster from a better starting point.
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the full U-Net.

        Args:
            x: Input tensor (N, in_channels, H, W).

        Returns:
            Logit tensor (N, out_channels, H, W).
        """
        # ── Encoding path ────────────────────────────────────────────
        skips = []
        for enc_block in self.encoder_blocks:
            skip, x = enc_block(x)
            skips.append(skip)     # Store for later skip connections

        # ── Bottleneck ───────────────────────────────────────────────
        x = self.bottleneck(x)

        # ── Decoding path ────────────────────────────────────────────
        # Process skip connections in reverse (deepest → shallowest)
        skips = list(reversed(skips))
        for dec_block, skip in zip(self.decoder_blocks, skips):
            x = dec_block(x, skip)

        # ── Output ───────────────────────────────────────────────────
        return self.final_conv(x)

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def summary(self):
        """Print a brief model summary."""
        total = self.count_parameters()
        print("=" * 55)
        print("  U-Net Architecture Summary")
        print("=" * 55)
        print(f"  Input channels  : {self.in_channels}")
        print(f"  Output channels : {self.out_channels}")
        print(f"  Encoder stages  : {len(self.features)}")
        print(f"  Feature sizes   : {self.features}")
        print(f"  Bottleneck      : {self.features[-1] * 2} channels")
        print(f"  Dropout         : {cfg.DROPOUT}")
        print(f"  Total params    : {total:,}")
        print(f"  Trainable params: {total:,}")
        print("=" * 55)


# ─────────────────────────────────────────────
#  FACTORY FUNCTION
# ─────────────────────────────────────────────

def build_model(device: str = cfg.DEVICE) -> UNet:
    """
    Instantiate U-Net and move to target device.

    Args:
        device: 'cuda' or 'cpu'.

    Returns:
        UNet model on the specified device.
    """
    model = UNet(
        in_channels=cfg.IMAGE_CHANNELS,
        out_channels=cfg.OUT_CHANNELS,
        features=cfg.FEATURES,
        dropout=cfg.DROPOUT,
    )
    model = model.to(device)
    model.summary()
    return model


if __name__ == "__main__":
    # Quick sanity check — verify shapes are correct
    model = build_model(device="cpu")
    dummy = torch.randn(2, 3, 256, 256)   # Batch of 2 RGB images
    out   = model(dummy)
    print(f"\nInput  shape : {dummy.shape}")
    print(f"Output shape : {out.shape}")
    assert out.shape == (2, 1, 256, 256), "Output shape mismatch!"
    print("✓ Shape check passed.")
