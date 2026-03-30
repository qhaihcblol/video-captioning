import torch
import torch.nn as nn

from .video_encoders.clip import CLIPVideoEncoder
from .video_encoders.dinov2 import DINOv2VideoEncoder
from .video_temporal_adapter import TemporalAdapter


class VisionEncoder(nn.Module):

    def __init__(
        self,
        model_name: str = "openai/clip-vit-large-patch14",
        freeze: bool = True,
        include_cls_token: bool = True,
        use_temporal_adapter: bool = True,
        temporal_num_layers: int = 2,
        temporal_num_attention_heads: int = 8,
        temporal_ff_hidden_size: int = 2048,
        temporal_dropout: float = 0.1,
        temporal_max_frames: int = 128,
    ):
        super().__init__()

        if "dinov2" in model_name.lower():
            self.encoder = DINOv2VideoEncoder(
                model_name=model_name,
                freeze=freeze,
                include_cls_token=include_cls_token,
            )
        else:
            self.encoder = CLIPVideoEncoder(
                model_name=model_name,
                freeze=freeze,
                include_cls_token=include_cls_token,
            )

        self.hidden_size = self.encoder.hidden_size
        self.use_temporal_adapter = use_temporal_adapter

        self.temporal_adapter = (
            TemporalAdapter(
                hidden_size=self.hidden_size,
                num_layers=temporal_num_layers,
                num_attention_heads=temporal_num_attention_heads,
                ff_hidden_size=temporal_ff_hidden_size,
                dropout=temporal_dropout,
                max_frames=temporal_max_frames,
            )
            if use_temporal_adapter
            else None
        )

    def forward(
        self,
        pixel_values: torch.Tensor,
        frame_attention_mask: torch.Tensor | None = None,
    ):
        features = self.encoder(pixel_values)  # (B, T, P, D)

        if self.temporal_adapter is not None:
            features = self.temporal_adapter(
                features, frame_attention_mask=frame_attention_mask
            )

        return features
