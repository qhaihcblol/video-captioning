import torch
import torch.nn as nn
from transformers import CLIPVisionModel


class CLIPVideoEncoder(nn.Module):

    def __init__(
        self,
        model_name="openai/clip-vit-large-patch14",
        freeze=True,
        include_cls_token: bool = True,
    ):
        super().__init__()

        self.model = CLIPVisionModel.from_pretrained(model_name)
        self.hidden_size = self.model.config.hidden_size
        self.include_cls_token = include_cls_token

        self._frozen = False

        if freeze:
            self.freeze()

    def freeze(self):
        """Freeze encoder: disable gradients and set eval mode."""
        self.model.requires_grad_(False)
        self.model.eval()
        self._frozen = True

    def unfreeze(self):
        """Unfreeze encoder: enable gradients and set train mode."""
        self.model.requires_grad_(True)
        self.model.train()
        self._frozen = False

    def forward(self, pixel_values: torch.Tensor):
        """
        pixel_values: (B, T, C, H, W)
        return: (B, T, P, D)
        """
        B, T, C, H, W = pixel_values.shape
        pixel_values = pixel_values.reshape(B * T, C, H, W)

        if self._frozen:
            with torch.inference_mode():
                outputs = self.model(pixel_values=pixel_values)
        else:
            outputs = self.model(pixel_values=pixel_values)

        visual_tokens = outputs.last_hidden_state
        if not self.include_cls_token:
            visual_tokens = visual_tokens[:, 1:, :]

        num_tokens = visual_tokens.shape[1]

        return visual_tokens.reshape(B, T, num_tokens, self.hidden_size)


    def train(self, mode=True):
        """Override to keep frozen encoder in eval mode when parent calls .train()."""
        super().train(mode)

        if self._frozen:
            self.model.eval()

        return self
