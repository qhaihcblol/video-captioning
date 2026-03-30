from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn


class QFormerLayer(nn.Module):
    """
    BLIP-2 style query block:
    - self-attention over learnable queries
    - optional cross-attention from queries -> visual tokens
    - feed-forward network
    """

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        ff_hidden_size: int,
        dropout: float = 0.1,
        add_cross_attention: bool = True,
        layer_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()

        self.self_attn_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_attention_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.self_attn_dropout = nn.Dropout(dropout)

        self.cross_attn = None
        self.cross_attn_norm = None
        self.cross_attn_dropout = None
        if add_cross_attention:
            self.cross_attn_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=hidden_size,
                num_heads=num_attention_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.cross_attn_dropout = nn.Dropout(dropout)

        self.ffn_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, ff_hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_hidden_size, hidden_size),
        )
        self.ffn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        query_states: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = query_states
        query_states = self.self_attn_norm(query_states)
        attn_output, _ = self.self_attn(
            query_states,
            query_states,
            query_states,
            need_weights=False,
        )
        query_states = residual + self.self_attn_dropout(attn_output)

        if self.cross_attn is not None and self.cross_attn_norm is not None:
            residual = query_states
            query_states = self.cross_attn_norm(query_states)
            attn_output, _ = self.cross_attn(
                query_states,
                memory,
                memory,
                key_padding_mask=memory_key_padding_mask,
                need_weights=False,
            )
            query_states = residual + self.cross_attn_dropout(attn_output)

        residual = query_states
        query_states = self.ffn_norm(query_states)
        query_states = residual + self.ffn_dropout(self.ffn(query_states))

        return query_states


class QFormerBridge(nn.Module):
    """
    BLIP-2 inspired query bridge for video or image tokens.

    Expected visual input from VisionEncoder:
    - (B, T, P, Dv): batch, frames, patches, hidden dim
    - or (B, N, Dv): already flattened tokens

    Output:
    - query_tokens: (B, num_query_tokens, output_hidden_size)
    - query_mask:   (B, num_query_tokens), all ones
    """

    def __init__(
        self,
        vision_hidden_size: int,
        num_query_tokens: int = 32,
        qformer_hidden_size: int = 768,
        num_layers: int = 6,
        num_attention_heads: int = 12,
        ff_hidden_size: int = 3072,
        dropout: float = 0.1,
        output_hidden_size: Optional[int] = None,
        cross_attention_frequency: int = 2,
        use_frame_position_embeddings: bool = True,
        max_frames: int = 128,
        layer_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()

        if num_query_tokens <= 0:
            raise ValueError("num_query_tokens must be > 0")
        if qformer_hidden_size % num_attention_heads != 0:
            raise ValueError(
                "qformer_hidden_size must be divisible by num_attention_heads"
            )
        if num_layers <= 0:
            raise ValueError("num_layers must be > 0")
        if cross_attention_frequency <= 0:
            raise ValueError("cross_attention_frequency must be > 0")
        if max_frames <= 0:
            raise ValueError("max_frames must be > 0")

        self.vision_hidden_size = vision_hidden_size
        self.num_query_tokens = num_query_tokens
        self.qformer_hidden_size = qformer_hidden_size
        self.output_hidden_size = output_hidden_size or qformer_hidden_size
        self.cross_attention_frequency = cross_attention_frequency
        self.use_frame_position_embeddings = use_frame_position_embeddings
        self.max_frames = max_frames

        self.vision_proj = nn.Linear(vision_hidden_size, qformer_hidden_size)
        self.vision_norm = nn.LayerNorm(qformer_hidden_size, eps=layer_norm_eps)
        self.vision_dropout = nn.Dropout(dropout)

        self.query_tokens = nn.Parameter(
            torch.empty(1, num_query_tokens, qformer_hidden_size)
        )
        nn.init.normal_(self.query_tokens, mean=0.0, std=0.02)

        self.frame_position_embeddings = None
        if use_frame_position_embeddings:
            self.frame_position_embeddings = nn.Parameter(
                torch.empty(1, max_frames, 1, qformer_hidden_size)
            )
            nn.init.normal_(self.frame_position_embeddings, mean=0.0, std=0.02)

        self.layers = nn.ModuleList(
            [
                QFormerLayer(
                    hidden_size=qformer_hidden_size,
                    num_attention_heads=num_attention_heads,
                    ff_hidden_size=ff_hidden_size,
                    dropout=dropout,
                    add_cross_attention=(layer_idx % cross_attention_frequency == 0),
                    layer_norm_eps=layer_norm_eps,
                )
                for layer_idx in range(num_layers)
            ]
        )
        self.query_norm = nn.LayerNorm(qformer_hidden_size, eps=layer_norm_eps)
        self.output_proj = (
            nn.Identity()
            if self.output_hidden_size == qformer_hidden_size
            else nn.Linear(qformer_hidden_size, self.output_hidden_size)
        )

    def _expand_frame_mask(
        self,
        frame_attention_mask: torch.Tensor,
        num_patches: int,
    ) -> torch.Tensor:
        if frame_attention_mask.ndim != 2:
            raise ValueError("frame_attention_mask must have shape (B, T)")

        return frame_attention_mask.unsqueeze(-1).expand(-1, -1, num_patches)

    def _prepare_visual_inputs(
        self,
        visual_tokens: torch.Tensor,
        visual_attention_mask: Optional[torch.Tensor] = None,
        frame_attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if visual_tokens.ndim == 4:
            bsz, num_frames, num_patches, hidden = visual_tokens.shape

            if hidden != self.vision_hidden_size:
                raise ValueError(
                    "Last dim of visual_tokens must match vision_hidden_size"
                )

            memory = self.vision_proj(visual_tokens)

            if self.frame_position_embeddings is not None:
                if num_frames > self.max_frames:
                    raise ValueError(
                        f"Received {num_frames} frames, but max_frames={self.max_frames}. "
                        "Increase max_frames for longer videos."
                    )
                memory = memory + self.frame_position_embeddings[:, :num_frames]

            if visual_attention_mask is None and frame_attention_mask is not None:
                visual_attention_mask = self._expand_frame_mask(
                    frame_attention_mask,
                    num_patches=num_patches,
                )
            elif visual_attention_mask is not None:
                if visual_attention_mask.ndim == 2:
                    if visual_attention_mask.shape[1] == num_frames:
                        visual_attention_mask = self._expand_frame_mask(
                            visual_attention_mask,
                            num_patches=num_patches,
                        )
                    elif visual_attention_mask.shape[1] == num_frames * num_patches:
                        visual_attention_mask = visual_attention_mask.reshape(
                            bsz,
                            num_frames,
                            num_patches,
                        )
                    else:
                        raise ValueError(
                            "For 4D visual_tokens, 2D visual_attention_mask must be "
                            "(B, T) or (B, T*P)"
                        )
                elif visual_attention_mask.ndim != 3:
                    raise ValueError(
                        "For 4D visual_tokens, visual_attention_mask must be "
                        "(B, T), (B, T, P), or (B, T*P)"
                    )

            if frame_attention_mask is not None:
                expanded_frame_mask = self._expand_frame_mask(
                    frame_attention_mask,
                    num_patches=num_patches,
                )
                if visual_attention_mask is None:
                    visual_attention_mask = expanded_frame_mask
                else:
                    visual_attention_mask = (
                        visual_attention_mask.bool() & expanded_frame_mask.bool()
                    ).long()

            memory = memory.reshape(bsz, num_frames * num_patches, self.qformer_hidden_size)

            if visual_attention_mask is not None:
                visual_attention_mask = visual_attention_mask.reshape(
                    bsz,
                    num_frames * num_patches,
                )
        elif visual_tokens.ndim == 3:
            if visual_tokens.shape[-1] != self.vision_hidden_size:
                raise ValueError(
                    "Last dim of visual_tokens must match vision_hidden_size"
                )
            if frame_attention_mask is not None:
                raise ValueError(
                    "frame_attention_mask is only supported for visual_tokens with shape (B, T, P, D)"
                )
            if visual_attention_mask is not None and visual_attention_mask.ndim != 2:
                raise ValueError(
                    "For visual_tokens (B, N, D), visual_attention_mask must be (B, N)"
                )

            memory = self.vision_proj(visual_tokens)
        else:
            raise ValueError(
                "visual_tokens must be (B, T, P, D) from VisionEncoder or (B, N, D)"
            )

        memory = self.vision_norm(memory)
        memory = self.vision_dropout(memory)
        return memory, visual_attention_mask

    def forward(
        self,
        visual_tokens: torch.Tensor,
        visual_attention_mask: Optional[torch.Tensor] = None,
        frame_attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            visual_tokens:
                (B, T, P, Dv) from VisionEncoder or (B, N, Dv) pre-flattened.
            visual_attention_mask:
                Optional valid-token mask.
                - 1 means valid token, 0 means padding.
                - for 4D visual input: (B, T), (B, T, P), or (B, T*P)
                - for 3D visual input: (B, N)
            frame_attention_mask:
                Optional frame-level mask with shape (B, T). This is expanded to
                patch-level masking before cross-attention.

        Returns:
            query_states: (B, num_query_tokens, output_hidden_size)
            query_mask:   (B, num_query_tokens), all ones
        """
        memory, visual_attention_mask = self._prepare_visual_inputs(
            visual_tokens,
            visual_attention_mask=visual_attention_mask,
            frame_attention_mask=frame_attention_mask,
        )

        bsz = memory.shape[0]
        query_states = self.query_tokens.expand(bsz, -1, -1)

        memory_key_padding_mask = None
        if visual_attention_mask is not None:
            memory_key_padding_mask = ~visual_attention_mask.bool()

        for layer in self.layers:
            query_states = layer(
                query_states=query_states,
                memory=memory,
                memory_key_padding_mask=memory_key_padding_mask,
            )

        query_states = self.query_norm(query_states)
        query_states = self.output_proj(query_states)

        query_mask = torch.ones(
            bsz,
            self.num_query_tokens,
            dtype=torch.long,
            device=query_states.device,
        )

        return query_states, query_mask
