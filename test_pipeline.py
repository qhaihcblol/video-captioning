import torch

from src.models.token_bridges.qformer import QFormerBridge
from src.models.vision_encoder import VisionEncoder


def main():
    batch_size = 2
    num_frames = 8
    channels = 3
    height = 224
    width = 224

    pixel_values = torch.randn(batch_size, num_frames, channels, height, width)
    frame_attention_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    pixel_values[1, 5:] = 0

    vision_encoder = VisionEncoder(
        model_name="openai/clip-vit-large-patch14",
        freeze=True,
        use_temporal_adapter=True,
        temporal_max_frames=num_frames,
    )
    vision_encoder.eval()

    qformer = QFormerBridge(
        vision_hidden_size=vision_encoder.hidden_size,
        num_query_tokens=32,
        qformer_hidden_size=768,
        num_layers=6,
        num_attention_heads=12,
        ff_hidden_size=3072,
        output_hidden_size=768,
        cross_attention_frequency=2,
        use_frame_position_embeddings=True,
        max_frames=num_frames,
    )
    qformer.eval()

    with torch.no_grad():
        visual_tokens = vision_encoder(
            pixel_values=pixel_values,
            frame_attention_mask=frame_attention_mask,
        )
        query_tokens, query_mask = qformer(
            visual_tokens,
            frame_attention_mask=frame_attention_mask,
        )

    assert visual_tokens.ndim == 4, "visual_tokens must be (B, T, P, D)"
    assert query_tokens.shape == (batch_size, 32, 768), "unexpected Q-Former output shape"
    assert query_mask.shape == (batch_size, 32), "unexpected Q-Former mask shape"
    assert torch.equal(
        query_mask,
        torch.ones_like(query_mask),
    ), "Q-Former query mask should be all ones"

    print("Pipeline OK")
    print("Input pixel_values :", tuple(pixel_values.shape))
    print("Frame mask         :", tuple(frame_attention_mask.shape))
    print("Vision output      :", tuple(visual_tokens.shape))
    print("Q-Former output    :", tuple(query_tokens.shape))
    print("Q-Former mask      :", tuple(query_mask.shape))


if __name__ == "__main__":
    main()
