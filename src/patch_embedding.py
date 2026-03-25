import torch
import torch.nn as nn
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.base_config import config


class PatchEmbedding(nn.Module):
    def __init__(self):
        super().__init__()

        self.patch_size = config["patch_size"]
        self.embed_dim = config["embed_dim"]

        # Divide the image into patches and project to embed_dim
        # kernel and stride = patch_size → patches do not overlap
        self.projection = nn.Conv2d(
            in_channels=config["in_channels"],
            out_channels=self.embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size
        )

    def forward(self, x):
        # x: [B, 3, 224, 224]

        x = self.projection(x)
        # → [B, 768, 14, 14]
        # 14 = 224 / 16

        x = x.flatten(2)
        # → [B, 768, 196]
        # Flatten starting from the 2nd dimension (14×14 → 196)

        x = x.transpose(1, 2)
        # → [B, 196, 768]
        # Transformer expects (sequence, feature) format

        return x


if __name__ == "__main__":
    model = PatchEmbedding()
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    assert out.shape == (2, 196, 768), f"Expected (2,196,768), got {out.shape}"
    print(f"PatchEmbedding passed: {out.shape}")