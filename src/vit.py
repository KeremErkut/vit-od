import torch
import torch.nn as nn
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.base_config import config
from src.patch_embedding import PatchEmbedding
from src.encoder import EncoderBlock
from src.detection_head import DetectionHead


class ViT(nn.Module):
    def __init__(self):
        super().__init__()

        self.embed_dim = config["embed_dim"]
        self.num_blocks = config["num_blocks"]
        num_patches = (config["image_size"] // config["patch_size"]) ** 2
        # (224 // 16)^2 = 196 spatial tokens

        # --- Stem ---
        self.patch_embedding = PatchEmbedding()

        # Learnable classification token prepended to the patch sequence
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))

        # Learnable positional encodings for all tokens including CLS
        self.pos_embedding = nn.Parameter(
            torch.zeros(1, num_patches + 1, self.embed_dim)
        )
        self.dropout = nn.Dropout(config["dropout"])

        # --- Encoder ---
        # Stack of N transformer encoder blocks
        self.blocks = nn.ModuleList(
            [EncoderBlock() for _ in range(self.num_blocks)]
        )

        # Final layer normalization before detection head
        self.norm = nn.LayerNorm(self.embed_dim)

        # --- Detection Head ---
        self.detection_head = DetectionHead()

    def forward(self, x):
        B = x.shape[0]

        # Project image patches into token embeddings
        x = self.patch_embedding(x)
        # -> [B, 196, 768]

        # Expand CLS token across batch and prepend to sequence
        cls_token = self.cls_token.expand(B, -1, -1)
        # -> [B, 1, 768]
        x = torch.cat([cls_token, x], dim=1)
        # -> [B, 197, 768]

        # Add positional information and apply dropout
        x = x + self.pos_embedding
        x = self.dropout(x)

        # Pass through each encoder block, collecting attention maps
        all_attn_weights = []
        for block in self.blocks:
            x, attn_weights = block(x)
            all_attn_weights.append(attn_weights)
        # all_attn_weights: list of 6 tensors, each [B, 8, 197, 197]

        x = self.norm(x)

        # Predict bounding boxes and class logits from spatial tokens
        bboxes, logits = self.detection_head(x)

        return bboxes, logits, all_attn_weights
        # bboxes:           [B, 196, 4]   — normalized (x, y, w, h) per patch
        # logits:           [B, 196, 21]  — class scores per patch (20 + background)
        # all_attn_weights: 6 x [B, 8, 197, 197] — per-block attention maps


if __name__ == "__main__":
    model = ViT()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    # End-to-end forward pass test
    x = torch.randn(2, 3, 224, 224)
    bboxes, logits, all_attn_weights = model(x)

    assert bboxes.shape == (2, 196, 4), \
        f"Expected (2,196,4), got {bboxes.shape}"
    assert logits.shape == (2, 196, 21), \
        f"Expected (2,196,21), got {logits.shape}"
    assert len(all_attn_weights) == config["num_blocks"], \
        f"Expected {config['num_blocks']} attention maps"
    assert all_attn_weights[0].shape == (2, 8, 197, 197), \
        f"Expected (2,8,197,197), got {all_attn_weights[0].shape}"

    print(f"Bounding boxes: {bboxes.shape}")
    print(f"Class logits:   {logits.shape}")
    print(f"Attention maps: {len(all_attn_weights)} blocks, "
          f"each {all_attn_weights[0].shape}")

    # Inspect raw predictions of untrained model
    print(f"\nFirst image — bbox predictions for first 3 patches:")
    print(bboxes[0, :3, :])

    print(f"\nFirst image — predicted class index for first 3 patches:")
    print(logits[0].argmax(dim=-1)[:3])
    print(f"(Class index 20 = background)")