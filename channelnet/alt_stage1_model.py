# -*- coding: utf-8 -*-

"""
Alternative Stage-1 EEG encoders for Thought2Text.

All models in this file return the same dict interface:

{
    "global_emb":   [B, D],
    "cls_logits":   [B, num_classes],
    "token_seq":    [B, K, D],
    "token_sketch": [B, K/2, D],
    "token_raw":    [B, K/2, D],
    "z_sketch":     [B, D],
    "z_raw":        [B, D],
}

So they can directly replace ChannelDualViewNetModel in Stage-1 training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel

from .config import EEGModelConfig


# ============================================================
# Common utilities
# ============================================================

def ensure_4d_eeg(x: torch.Tensor) -> torch.Tensor:
    """
    Convert EEG input to [B, 1, C, T].

    Supported:
        [B, C, T]
        [B, 1, C, T]
    """
    if x.dim() == 3:
        x = x.unsqueeze(1)

    if x.dim() != 4:
        raise ValueError(f"Unexpected EEG input shape: {tuple(x.shape)}")

    return x


class TokenAttentionPool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        tokens: [B, K, D]
        return: [B, D]
        """
        attn = torch.softmax(self.score(tokens), dim=1)
        pooled = (attn * tokens).sum(dim=1)
        return pooled


class DualViewTokenHead(nn.Module):
    """
    Convert temporal feature sequence [B, L, C] into dual-view EEG tokens.
    """

    def __init__(
        self,
        in_dim: int,
        embedding_size: int,
        num_tokens: int,
        num_classes: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        assert num_tokens % 2 == 0, "num_tokens must be even."

        self.in_dim = in_dim
        self.embedding_size = embedding_size
        self.num_tokens = num_tokens
        self.half_tokens = num_tokens // 2

        self.token_proj = nn.Linear(in_dim, embedding_size)
        self.token_ln = nn.LayerNorm(embedding_size)

        self.token_pos = nn.Parameter(
            torch.zeros(1, num_tokens, embedding_size)
        )
        nn.init.trunc_normal_(self.token_pos, std=0.02)

        self.sketch_pool = TokenAttentionPool(embedding_size)
        self.raw_pool = TokenAttentionPool(embedding_size)

        self.sketch_proj = nn.Sequential(
            nn.Linear(embedding_size, embedding_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(embedding_size),
        )

        self.raw_proj = nn.Sequential(
            nn.Linear(embedding_size, embedding_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(embedding_size),
        )

        self.fuse_gate = nn.Sequential(
            nn.Linear(embedding_size * 2, embedding_size),
            nn.GELU(),
            nn.Linear(embedding_size, 2),
        )

        self.classifier = nn.Linear(embedding_size, num_classes)

    def resample_to_tokens(self, seq_feat: torch.Tensor) -> torch.Tensor:
        """
        seq_feat: [B, L, C]
        return:   [B, K, C]
        """
        if seq_feat.dim() != 3:
            raise ValueError(
                f"seq_feat must be [B, L, C], got {tuple(seq_feat.shape)}"
            )

        x = seq_feat.transpose(1, 2)
        x = F.interpolate(
            x,
            size=self.num_tokens,
            mode="linear",
            align_corners=False,
        )
        x = x.transpose(1, 2)
        return x

    def forward(self, seq_feat: torch.Tensor) -> dict:
        token_feat = self.resample_to_tokens(seq_feat)

        token_seq = self.token_proj(token_feat)
        token_seq = self.token_ln(token_seq + self.token_pos)

        token_sketch = token_seq[:, :self.half_tokens, :]
        token_raw = token_seq[:, self.half_tokens:, :]

        g_sketch = self.sketch_pool(token_sketch)
        g_raw = self.raw_pool(token_raw)

        z_sketch = self.sketch_proj(g_sketch)
        z_raw = self.raw_proj(g_raw)

        gate_logits = self.fuse_gate(torch.cat([z_sketch, z_raw], dim=-1))
        gate = torch.softmax(gate_logits, dim=-1)

        global_emb = gate[:, 0:1] * z_sketch + gate[:, 1:2] * z_raw
        cls_logits = self.classifier(global_emb)

        return {
            "global_emb": global_emb,
            "cls_logits": cls_logits,
            "token_seq": token_seq,
            "token_sketch": token_sketch,
            "token_raw": token_raw,
            "z_sketch": z_sketch,
            "z_raw": z_raw,
        }


# ============================================================
# 1. EEGNet-DualView
# ============================================================

class EEGNetDualViewModel(PreTrainedModel):
    config_class = EEGModelConfig

    def __init__(
        self,
        config: EEGModelConfig,
        f1: int = 16,
        depth_multiplier: int = 2,
        f2: int = 32,
        temporal_kernel: int = 64,
        separable_kernel: int = 16,
        dropout: float = 0.25,
    ):
        super().__init__(config=config)

        self.config = config

        num_channels = int(config.input_height)
        num_tokens = int(getattr(config, "num_tokens", 8))
        embedding_size = int(config.embedding_size)
        num_classes = int(config.num_classes)

        self.temporal_conv = nn.Sequential(
            nn.Conv2d(
                in_channels=1,
                out_channels=f1,
                kernel_size=(1, temporal_kernel),
                padding=(0, temporal_kernel // 2),
                bias=False,
            ),
            nn.BatchNorm2d(f1),
        )

        self.depthwise_spatial = nn.Sequential(
            nn.Conv2d(
                in_channels=f1,
                out_channels=f1 * depth_multiplier,
                kernel_size=(num_channels, 1),
                groups=f1,
                bias=False,
            ),
            nn.BatchNorm2d(f1 * depth_multiplier),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(dropout),
        )

        self.separable_temporal = nn.Sequential(
            nn.Conv2d(
                in_channels=f1 * depth_multiplier,
                out_channels=f1 * depth_multiplier,
                kernel_size=(1, separable_kernel),
                padding=(0, separable_kernel // 2),
                groups=f1 * depth_multiplier,
                bias=False,
            ),
            nn.Conv2d(
                in_channels=f1 * depth_multiplier,
                out_channels=f2,
                kernel_size=(1, 1),
                bias=False,
            ),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(dropout),
        )

        self.head = DualViewTokenHead(
            in_dim=f2,
            embedding_size=embedding_size,
            num_tokens=num_tokens,
            num_classes=num_classes,
            dropout=dropout,
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = ensure_4d_eeg(x)

        x = self.temporal_conv(x)
        x = self.depthwise_spatial(x)
        x = self.separable_temporal(x)

        seq_feat = x.squeeze(2).transpose(1, 2)
        return seq_feat

    def forward(self, x: torch.Tensor) -> dict:
        seq_feat = self.forward_features(x)
        return self.head(seq_feat)


# ============================================================
# 2. ShallowConvNet-DualView
# ============================================================

class ShallowConvNetDualViewModel(PreTrainedModel):
    config_class = EEGModelConfig

    def __init__(
        self,
        config: EEGModelConfig,
        num_filters: int = 64,
        temporal_kernel: int = 25,
        pool_size: int = 35,
        pool_stride: int = 7,
        dropout: float = 0.35,
    ):
        super().__init__(config=config)

        self.config = config

        num_channels = int(config.input_height)
        num_tokens = int(getattr(config, "num_tokens", 8))
        embedding_size = int(config.embedding_size)
        num_classes = int(config.num_classes)

        self.temporal_conv = nn.Conv2d(
            in_channels=1,
            out_channels=num_filters,
            kernel_size=(1, temporal_kernel),
            padding=(0, temporal_kernel // 2),
            bias=False,
        )

        self.spatial_conv = nn.Conv2d(
            in_channels=num_filters,
            out_channels=num_filters,
            kernel_size=(num_channels, 1),
            bias=False,
        )

        self.bn = nn.BatchNorm2d(num_filters)

        self.pool = nn.AvgPool2d(
            kernel_size=(1, pool_size),
            stride=(1, pool_stride),
        )

        self.dropout = nn.Dropout(dropout)

        self.head = DualViewTokenHead(
            in_dim=num_filters,
            embedding_size=embedding_size,
            num_tokens=num_tokens,
            num_classes=num_classes,
            dropout=dropout,
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = ensure_4d_eeg(x)

        x = self.temporal_conv(x)
        x = self.spatial_conv(x)
        x = self.bn(x)

        x = torch.square(x)
        x = self.pool(x)
        x = torch.log(torch.clamp(x, min=1e-6))
        x = self.dropout(x)

        seq_feat = x.squeeze(2).transpose(1, 2)
        return seq_feat

    def forward(self, x: torch.Tensor) -> dict:
        seq_feat = self.forward_features(x)
        return self.head(seq_feat)


# ============================================================
# 3. EEGConformer-DualView
# ============================================================

class EEGConformerDualViewModel(PreTrainedModel):
    config_class = EEGModelConfig

    def __init__(
        self,
        config: EEGModelConfig,
        conv_dim: int = 64,
        depth: int = 4,
        num_heads: int = 4,
        ff_mult: int = 4,
        temporal_kernel: int = 25,
        pool_size: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__(config=config)

        self.config = config

        num_channels = int(config.input_height)
        num_tokens = int(getattr(config, "num_tokens", 8))
        embedding_size = int(config.embedding_size)
        num_classes = int(config.num_classes)

        self.patch_embed = nn.Sequential(
            nn.Conv2d(
                in_channels=1,
                out_channels=conv_dim,
                kernel_size=(1, temporal_kernel),
                padding=(0, temporal_kernel // 2),
                bias=False,
            ),
            nn.Conv2d(
                in_channels=conv_dim,
                out_channels=conv_dim,
                kernel_size=(num_channels, 1),
                bias=False,
            ),
            nn.BatchNorm2d(conv_dim),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, pool_size)),
            nn.Dropout(dropout),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=conv_dim,
            nhead=num_heads,
            dim_feedforward=conv_dim * ff_mult,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=depth,
        )

        self.head = DualViewTokenHead(
            in_dim=conv_dim,
            embedding_size=embedding_size,
            num_tokens=num_tokens,
            num_classes=num_classes,
            dropout=dropout,
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = ensure_4d_eeg(x)

        x = self.patch_embed(x)
        seq_feat = x.squeeze(2).transpose(1, 2)

        seq_feat = self.transformer(seq_feat)
        return seq_feat

    def forward(self, x: torch.Tensor) -> dict:
        seq_feat = self.forward_features(x)
        return self.head(seq_feat)


# ============================================================
# 4. ATCNet-DualView
# ============================================================

class TemporalConvBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        kernel_size: int = 5,
        dilation: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()

        padding = dilation * (kernel_size - 1) // 2

        self.net = nn.Sequential(
            nn.Conv1d(
                in_channels=dim,
                out_channels=dim,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
            ),
            nn.BatchNorm1d(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(
                in_channels=dim,
                out_channels=dim,
                kernel_size=1,
            ),
            nn.Dropout(dropout),
        )

        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, L, D]
        """
        residual = x

        y = x.transpose(1, 2)
        y = self.net(y)
        y = y.transpose(1, 2)

        return self.norm(residual + y)


class ATCNetDualViewModel(PreTrainedModel):
    config_class = EEGModelConfig

    def __init__(
        self,
        config: EEGModelConfig,
        f1: int = 32,
        depth_multiplier: int = 2,
        conv_kernel: int = 64,
        num_heads: int = 4,
        tcn_depth: int = 3,
        tcn_kernel: int = 5,
        dropout: float = 0.15,
    ):
        super().__init__(config=config)

        self.config = config

        num_channels = int(config.input_height)
        num_tokens = int(getattr(config, "num_tokens", 8))
        embedding_size = int(config.embedding_size)
        num_classes = int(config.num_classes)

        conv_dim = f1 * depth_multiplier

        self.conv_block = nn.Sequential(
            nn.Conv2d(
                in_channels=1,
                out_channels=f1,
                kernel_size=(1, conv_kernel),
                padding=(0, conv_kernel // 2),
                bias=False,
            ),
            nn.BatchNorm2d(f1),
            nn.Conv2d(
                in_channels=f1,
                out_channels=conv_dim,
                kernel_size=(num_channels, 1),
                groups=f1,
                bias=False,
            ),
            nn.BatchNorm2d(conv_dim),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(dropout),
        )

        self.attn_norm = nn.LayerNorm(conv_dim)

        self.self_attn = nn.MultiheadAttention(
            embed_dim=conv_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.tcn_blocks = nn.ModuleList(
            [
                TemporalConvBlock(
                    dim=conv_dim,
                    kernel_size=tcn_kernel,
                    dilation=2 ** i,
                    dropout=dropout,
                )
                for i in range(tcn_depth)
            ]
        )

        self.head = DualViewTokenHead(
            in_dim=conv_dim,
            embedding_size=embedding_size,
            num_tokens=num_tokens,
            num_classes=num_classes,
            dropout=dropout,
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = ensure_4d_eeg(x)

        x = self.conv_block(x)
        seq_feat = x.squeeze(2).transpose(1, 2)

        y = self.attn_norm(seq_feat)
        y, _ = self.self_attn(y, y, y, need_weights=False)
        seq_feat = seq_feat + y

        for block in self.tcn_blocks:
            seq_feat = block(seq_feat)

        return seq_feat

    def forward(self, x: torch.Tensor) -> dict:
        seq_feat = self.forward_features(x)
        return self.head(seq_feat)