"""
EEG Transformer for Motor Imagery Classification (BCI IV 2a).

Design goals for Phase 0:
  - Simple enough to train quickly on CPU (< 1M parameters)
  - All attention layers use separate q/k/v nn.Linear (not fused in_proj_weight)
    so that PEFT LoRA can target them individually
  - Standard PyTorch modules only — no exotic dependencies
  - Good enough accuracy (60-75% on 4-class) to demonstrate O-LoRA effects

Architecture:
  Input: (batch, 22, 1000) — 22 EEG channels, 1000 timepoints (4s @ 250Hz)
  1. Temporal Conv Embedding: 1D conv to reduce temporal dimension and project to d_model
  2. Positional Encoding: learnable
  3. Transformer Encoder: N layers with separate q/k/v projections
  4. Classification Head: global average pool → linear → 4 classes

References:
  - CTNet (Gao et al., 2024): Conv + Transformer + classifier baseline
  - EEGNet (Lawhern et al., 2018): Compact CNN for EEG, used for comparison
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Optional


@dataclass
class EEGTransformerConfig:
    """Configuration for the EEG Transformer model."""
    n_channels: int = 22        # EEG channels
    n_timepoints: int = 1000    # Timepoints per trial (4s @ 250Hz)
    n_classes: int = 4          # Motor imagery classes
    
    # Temporal convolution embedding
    conv_filters: int = 40      # Number of temporal conv filters
    conv_kernel: int = 25       # Temporal conv kernel size (~100ms @ 250Hz)
    conv_stride: int = 5        # Stride for temporal reduction
    
    # Spatial convolution (depthwise over channels)
    spatial_filters: int = 40   # Must equal conv_filters for depthwise
    
    # Transformer
    d_model: int = 40           # Must equal spatial_filters
    n_heads: int = 4            # Attention heads (d_model must be divisible)
    n_layers: int = 2           # Transformer encoder layers
    dim_feedforward: int = 128  # FFN hidden dimension
    dropout: float = 0.3        # Dropout rate
    
    def __post_init__(self):
        assert self.d_model % self.n_heads == 0, \
            f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
        assert self.spatial_filters == self.d_model, \
            "spatial_filters must equal d_model"


class SeparateQKVAttention(nn.Module):
    """
    Multi-head attention with SEPARATE q/k/v Linear layers.
    
    Unlike PyTorch's nn.MultiheadAttention which fuses q/k/v into a single
    in_proj_weight tensor, this module exposes q_proj, k_proj, v_proj as
    individual nn.Linear layers that PEFT can target independently.
    
    This is critical for O-LoRA: we need to inject LoRA into specific
    projection matrices and track their A matrices separately.
    """
    
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5
        
        # Separate projections — each is an nn.Linear that PEFT can target
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        
        self.attn_dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
            mask: optional attention mask
        Returns:
            (batch, seq_len, d_model)
        """
        B, L, D = x.shape
        
        # Project to q, k, v
        q = self.q_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, L, hd)
        k = self.k_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, H, L, L)
        if mask is not None:
            attn = attn.masked_fill(mask == 0, float("-inf"))
        attn = attn.softmax(dim=-1)
        attn = self.attn_dropout(attn)
        
        out = (attn @ v).transpose(1, 2).contiguous().view(B, L, D)  # (B, L, D)
        return self.out_proj(out)


class TransformerEncoderLayer(nn.Module):
    """
    Transformer encoder layer with SeparateQKVAttention.
    
    Pre-norm architecture (LayerNorm before attention/FFN) for training stability.
    """
    
    def __init__(self, d_model: int, n_heads: int, dim_feedforward: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = SeparateQKVAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class EEGTransformer(nn.Module):
    """
    Compact EEG Transformer for 4-class motor imagery classification.
    
    Architecture:
      1. Temporal Conv: 1D conv across time → reduce temporal dimension
      2. Spatial Conv: depthwise conv across channels → spatial filtering
      3. Positional Encoding: learnable
      4. Transformer Encoder: N layers with separate q/k/v
      5. Classification: global average pooling → linear → 4 classes
    
    All nn.Linear layers in the Transformer are exposed as individual modules,
    making this model fully compatible with PEFT LoRA injection.
    
    Approximate parameter count: ~150K (with default config)
    """
    
    def __init__(self, config: Optional[EEGTransformerConfig] = None):
        super().__init__()
        if config is None:
            config = EEGTransformerConfig()
        self.config = config
        
        # 1. Temporal Convolution Embedding
        # Input: (B, C=22, T=1000) → (B, conv_filters, T')
        # T' = (1000 - 25) / 5 + 1 = 196
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(
                in_channels=config.n_channels,
                out_channels=config.conv_filters,
                kernel_size=config.conv_kernel,
                stride=config.conv_stride,
                padding=0,
            ),
            nn.BatchNorm1d(config.conv_filters),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        
        # Compute temporal output length
        self._seq_len = (config.n_timepoints - config.conv_kernel) // config.conv_stride + 1
        
        # 2. Learnable Positional Encoding
        self.pos_encoding = nn.Parameter(
            torch.randn(1, self._seq_len, config.d_model) * 0.02
        )
        
        # 3. Transformer Encoder
        self.transformer_layers = nn.ModuleList([
            TransformerEncoderLayer(
                d_model=config.d_model,
                n_heads=config.n_heads,
                dim_feedforward=config.dim_feedforward,
                dropout=config.dropout,
            )
            for _ in range(config.n_layers)
        ])
        
        self.final_norm = nn.LayerNorm(config.d_model)
        
        # 4. Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(config.d_model, config.n_classes),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, n_channels=22, n_timepoints=1000)
        Returns:
            logits: (batch, n_classes=4)
        """
        # Temporal conv: (B, 22, 1000) → (B, 40, 196)
        h = self.temporal_conv(x)
        
        # Transpose for transformer: (B, 40, 196) → (B, 196, 40)
        h = h.transpose(1, 2)
        
        # Add positional encoding
        h = h + self.pos_encoding
        
        # Transformer layers
        for layer in self.transformer_layers:
            h = layer(h)
        
        h = self.final_norm(h)
        
        # Global average pooling: (B, 196, 40) → (B, 40)
        h = h.mean(dim=1)
        
        # Classification: (B, 40) → (B, 4)
        return self.classifier(h)
    
    def get_lora_target_modules(self) -> list[str]:
        """
        Return module name patterns for PEFT LoRA injection.
        
        Targets q_proj and v_proj in all transformer layers,
        following the O-LoRA paper convention.
        """
        targets = []
        for i in range(self.config.n_layers):
            targets.append(f"transformer_layers.{i}.attn.q_proj")
            targets.append(f"transformer_layers.{i}.attn.v_proj")
        return targets
    
    def count_parameters(self) -> dict:
        """Count parameters by component."""
        counts = {
            "temporal_conv": sum(p.numel() for p in self.temporal_conv.parameters()),
            "pos_encoding": self.pos_encoding.numel(),
            "transformer": sum(
                p.numel() for layer in self.transformer_layers for p in layer.parameters()
            ),
            "final_norm": sum(p.numel() for p in self.final_norm.parameters()),
            "classifier": sum(p.numel() for p in self.classifier.parameters()),
        }
        counts["total"] = sum(counts.values())
        return counts


# ─── PEFT Integration Helper ─────────────────────────────────────

def get_lora_config_for_eeg(
    r: int = 4,
    lora_alpha: int = 8,
    lora_dropout: float = 0.05,
    target_modules: Optional[list[str]] = None,
):
    """
    Create a PEFT LoraConfig suitable for the EEG Transformer.
    
    Args:
        r: LoRA rank
        lora_alpha: LoRA scaling factor
        lora_dropout: Dropout for LoRA layers
        target_modules: Module name patterns to target. 
            Defaults to q_proj and v_proj in all transformer layers.
    
    Returns:
        A dict that can be used to create peft.LoraConfig.
        (Returns a dict to avoid hard PEFT dependency)
    """
    if target_modules is None:
        target_modules = ["q_proj", "v_proj"]
    
    return {
        "r": r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "bias": "none",
        "target_modules": target_modules,
    }
