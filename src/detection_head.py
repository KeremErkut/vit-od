import torch
import torch.nn as nn
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.base_config import config

class DetectionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_dim = config["embed_dim"]
        # num_classes should be 20 for PASCAL VOC
        self.num_classes = config["num_classes"] 

        # Bounding Box Head: Predicts (x_center, y_center, width, height) 
        # for each of the 196 spatial patches.
        self.bbox_head = nn.Sequential(
            nn.Linear(self.embed_dim, 256),
            nn.GELU(),
            nn.Linear(256, 4),
            nn.Sigmoid() # Sigmoid forces coordinates to be in [0, 1] range
        )

        # Classification Head: Predicts class probabilities per patch.
        # We add +1 to num_classes to account for the "background" (no object) class.
        self.cls_head = nn.Sequential(
            nn.Linear(self.embed_dim, 256),
            nn.GELU(),
            nn.Linear(256, self.num_classes + 1)
        )

    def forward(self, x):
        # Input x shape from ViT encoder: [B, 197, 768]
        
        # We discard the [CLS] token (index 0) to maintain spatial resolution.
        # We only need the 196 tokens that correspond to the 14x14 grid patches.
        spatial_tokens = x[:, 1:, :] # -> [B, 196, 768]

        # Process the tokens through the respective heads
        bboxes = self.bbox_head(spatial_tokens) # -> [B, 196, 4]
        logits = self.cls_head(spatial_tokens)  # -> [B, 196, 21]

        return bboxes, logits

if __name__ == "__main__":
    # Internal test to verify detection head tensor dimensions
    
    # We temporarily mock the config dictionary if running directly
    if "num_classes" not in config:
        config["num_classes"] = 20

    model = DetectionHead()
    
    # Mock output from the ViT encoder (Batch: 2, Sequence: 197, Dim: 768)
    x = torch.randn(2, 197, 768)
    
    bboxes, logits = model(x)

    # Validate output sequence and embedding dimensions
    assert bboxes.shape == (2, 196, 4), \
        f"Expected (2, 196, 4), got {bboxes.shape}"
    assert logits.shape == (2, 196, 21), \
        f"Expected (2, 196, 21), got {logits.shape}"

    print(f"DetectionHead bounding box output: {bboxes.shape}")
    print(f"DetectionHead class logits output: {logits.shape}")