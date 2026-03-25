import torch
import torch.nn as nn
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.base_config import config


class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()

        self.embed_dim = config["embed_dim"]
        self.num_heads = config["num_heads"]
        self.head_dim = self.embed_dim // self.num_heads
        
        # Scaling factor for the dot product attention to avoid large values 
        # that could saturate the softmax function
        self.scale = self.head_dim ** -0.5

        # Combined linear layer for Query, Key, and Value projections
        # This increases computational efficiency on GPUs
        self.qkv = nn.Linear(self.embed_dim, 3 * self.embed_dim)
        
        self.dropout = nn.Dropout(config["dropout"])
        
        # Output projection to integrate multi-head information back to original dim
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim)

    def forward(self, x):
        # Input shape: [Batch, Sequence_Length, Embed_Dim] -> [B, 197, 768]
        B, N, D = x.shape

        # Generate Q, K, V in a single forward pass
        qkv = self.qkv(x)
        
        # Reshape for multi-head processing: [B, N, 3, Heads, Head_Dim]
        qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim)
        
        # Reorder dimensions to [QKV, Batch, Heads, Tokens, Head_Dim]
        # This allows parallel computation across all heads
        qkv = qkv.permute(2, 0, 3, 1, 4)
        
        # Split into individual Query, Key, and Value tensors
        q, k, v = qkv.unbind(0)

        # Dot-product attention: Calculate similarity between Q and K
        # Resulting shape: [B, Heads, N, N]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        
        # Apply softmax to obtain attention weights (probabilities)
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)

        # Weight the Values (v) based on the attention scores
        out = attn @ v
        
        # Concatenate heads and restore the original embedding dimension
        out = out.transpose(1, 2).reshape(B, N, D)
        
        # Final linear mapping
        out = self.out_proj(out)

        return out, attn


if __name__ == "__main__":
    # Internal test to verify tensor dimensions
    model = MultiHeadAttention()
    x = torch.randn(2, 197, 768)
    out, attn_weights = model(x)

    # Validate output sequence and embedding dimensions
    assert out.shape == (2, 197, 768), \
        f"Expected (2,197,768), got {out.shape}"
    
    # Validate attention matrix: (Batch, Heads, Tokens, Tokens)
    assert attn_weights.shape == (2, 8, 197, 197), \
        f"Expected (2,8,197,197), got {attn_weights.shape}"

    print(f"MultiHeadAttention output: {out.shape}")
    print(f"Attention weights: {attn_weights.shape}")