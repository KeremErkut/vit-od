import torch
import torch.nn as nn
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.base_config import config
from src.attention import MultiHeadAttention

class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()

        embed_dim = config["embed_dim"]
        # Expansion factor (usually 4x) to project into a higher-dimensional space
        hidden_dim = embed_dim * config["mlp_ratio"]
        
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(), # More modern approach than ReLU for Transformers
            nn.Dropout(config["dropout"]),
            nn.Linear(hidden_dim, embed_dim), # Project back to original dimension
            nn.Dropout(config["dropout"])
        )

    def forward(self, x):
        return self.net(x)

class EncoderBlock(nn.Module):
    def __init__(self):
        super().__init__()

        embed_dim = config["embed_dim"]

        #Layer Normalization for stability
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention()
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = FeedForward()

    def forward(self, x):
        # 1. Multi-Head Attention + Residual Connection
        # Using Pre-Norm architecture for more stable training.
        # It's much easier and more stable to train than the Post-Norm models
        # in the original VIT article.
        attn_out, attn_weights = self.attn(self.norm1(x))
        x = x + attn_out

        # 2. Feed-Forward Network + Residual Connection
        x = x + self.ffn(self.norm2(x))

        return x, attn_weights

if __name__ == "__main__":
    # Internal test to verify block output and attention shapes
    block = EncoderBlock()
    x = torch.randn(2, 197, 768)
    out, attn_weights = block(x)
    assert out.shape == (2, 197, 768), \
        f"Expected (2,197,768), got {out.shape}"
    x = torch.rand(2, 197, 768), \
        f"Expected (2, 8, 197, 197), got {attn_weights.shape}"
    
    print(f"EncoderBlock output: {out.shape}")
    print(f"Attention weights: {attn_weights.shape}")
    

    