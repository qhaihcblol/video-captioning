from __future__ import annotations

import torch
import torch.nn as nn


class TemporalAdapter(nn.Module):
    """
    Lightweight temporal module for per-frame visual features.

    Input:
        x: (B, T, P, D)
    Output:
        x': (B, T, P, D)

    Strategy:
    - Attention-pool patches inside each frame -> frame tokens (B, T, D)
    - Add temporal positional embeddings
    - Temporal self-attention across frames
    - Inject temporal context back to all patch tokens with a gated residual
    """

    def __init__(
        self,
        hidden_size: int,
        num_layers: int = 2,
        num_attention_heads: int = 8,
        ff_hidden_size: int = 2048,
        dropout: float = 0.1,
        max_frames: int = 128,
        layer_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()

        if hidden_size % num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if max_frames <= 0:
            raise ValueError("max_frames must be > 0")

        self.max_frames = max_frames

        self.frame_pool_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.frame_pool_proj = nn.Linear(hidden_size, 1)

        self.temporal_position_embeddings = nn.Parameter(
            torch.empty(1, max_frames, hidden_size)
        )
        nn.init.normal_(self.temporal_position_embeddings, mean=0.0, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_attention_heads,
            dim_feedforward=ff_hidden_size,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers,
        )

        self.out_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.gate = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Sigmoid(),
        )

    def _pool_frame_tokens(self, x: torch.Tensor) -> torch.Tensor:
        pool_scores = self.frame_pool_proj(self.frame_pool_norm(x)).squeeze(-1)
        pool_weights = torch.softmax(pool_scores, dim=2)
        return (x * pool_weights.unsqueeze(-1)).sum(dim=2)

    def forward(
        self,
        x: torch.Tensor,
        frame_attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError("TemporalAdapter expects x with shape (B, T, P, D)")

        _, num_frames, _, _ = x.shape
        if num_frames > self.max_frames:
            raise ValueError(
                f"Received {num_frames} frames, but max_frames={self.max_frames}. "
                "Increase max_frames for longer videos."
            )

        frame_mask = None
        if frame_attention_mask is not None:
            if frame_attention_mask.ndim != 2:
                raise ValueError("frame_attention_mask must have shape (B, T)")
            frame_mask = frame_attention_mask.to(dtype=x.dtype).unsqueeze(-1).unsqueeze(-1)
            x = x * frame_mask

        frame_tokens = self._pool_frame_tokens(x)
        frame_tokens = (
            frame_tokens + self.temporal_position_embeddings[:, :num_frames]
        )

        src_key_padding_mask = None
        if frame_attention_mask is not None:
            src_key_padding_mask = ~frame_attention_mask.bool()

        temporal_context = self.temporal_encoder(
            frame_tokens,
            src_key_padding_mask=src_key_padding_mask,
        )
        temporal_context = self.out_norm(temporal_context)

        if frame_attention_mask is not None:
            temporal_context = temporal_context * frame_attention_mask.unsqueeze(-1).to(
                dtype=temporal_context.dtype
            )

        gate = self.gate(temporal_context).unsqueeze(2)
        temporal_context = temporal_context.unsqueeze(2)
        x = x + gate * temporal_context

        if frame_mask is not None:
            x = x * frame_mask

        return x
