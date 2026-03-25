import torch
import torch.nn as nn
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.base_config import config
from src.patch_embedding import PatchEmbedding
from src.encoder import EncoderBlock

class ViT(nn.Module):
    def __init__(self):
        super().__init__()

        self.embed_dim = config["embed_dim"]
        self.num_blocks = config["num_blocks"]
        num_patches = (config["image_size"] // config["patch_size"]) ** 2
        # Result: (224 // 16)^2 = 196 patches

        # --- Input Stem ---
        self.patch_embedding = PatchEmbedding()

        # Learnable classification token (CLS token) prepended to the patch sequence
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))

        # Learnable positional embeddings for patches + CLS token
        self.pos_embedding = nn.Parameter(
            torch.zeros(1, num_patches + 1, self.embed_dim)
        )

        self.dropout = nn.Dropout(config["dropout"])

        # --- Transformer Encoder Architecture ---
        # Stacking individual EncoderBlocks as defined in the config
        self.blocks = nn.ModuleList(
            [EncoderBlock() for _ in range(self.num_blocks)]
        )

        self.norm = nn.LayerNorm(self.embed_dim)

    def forward(self, x):
        B = x.shape[0] # Batch size

        # 1. Image to Patch Embeddings
        x = self.patch_embedding(x) # -> [B, 196, 768]

        # 2. Expand CLS token to match batch size and prepend it to the sequence
        cls_token = self.cls_token.expand(B, -1, -1) # -> [B, 1, 768]
        x = torch.cat([cls_token, x], dim=1) # -> [B, 197, 768]

        # 3. Inject positional information and apply dropout
        x = x + self.pos_embedding
        x = self.dropout(x)

        # 4. Pass through each EncoderBlock and collect attention weights for visualization
        all_attn_weights = []
        for block in self.blocks:
            x, attn_weights = block(x)
            all_attn_weights.append(attn_weights)
        # all_attn_weights contains N blocks, each with shape [B, 8, 197, 197]

        # 5. Final Normalization
        x = self.norm(x)

        return x, all_attn_weights
        # Returns encoded features and all attention maps for analysis

if __name__ == "__main__":
    model = ViT()

    # Calculate and display total model parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    # Dummy input test
    x = torch.randn(2, 3, 224, 224)
    out, all_attn_weights = model(x)

    # Verification of output and attention map shapes
    assert out.shape == (2, 197, 768), \
        f"Expected (2,197,768), got {out.shape}"
    assert len(all_attn_weights) == config["num_blocks"], \
        f"Expected {config['num_blocks']} attention maps, got {len(all_attn_weights)}"
    assert all_attn_weights[0].shape == (2, 8, 197, 197), \
        f"Expected (2,8,197,197), got {all_attn_weights[0].shape}"

    print(f" ViT core output: {out.shape}")
    print(f" Attention maps per block: {len(all_attn_weights)}")
    print(f" Single attention map shape: {all_attn_weights[0].shape}")