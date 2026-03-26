# ViT-OD: Vision Transformer for Object Detection Configuration
# Optimized for NVIDIA RTX 4060 Mobile (8GB VRAM)
# --------------------------------------------------------------

config = {
    # --- Input Image Specifications ---
    "image_size": 224,    # Spatial resolution of input images (Height & Width)
    "in_channels": 3,     # Number of input color channels (Standard RGB)

    # --- Patch Partitioning Parameters ---
    # ViT divides the image into fixed-size square patches
    "patch_size": 16,     # Resulting in (224/16)^2 = 196 patches per image

    # --- Transformer Encoder Architecture ---
    "embed_dim": 768,     # Dimensionality of the latent vector (Hidden size)
    "num_blocks": 6,      # Number of Transformer layers (Model depth)
    "num_heads": 4,       # Number of Attention heads (Parallel processing)
    "mlp_ratio": 4,       # Ratio of MLP hidden dim to embed_dim (4 * 768)
    "dropout": 0.1,       # Dropout rate to prevent overfitting during training

    # --- Dataset & Classification Head ---
    # Based on PASCAL VOC (Visual Object Classes) Challenge
    "num_classes": 20,    # Number of target categories to detect
    
    # --- Training Hyperparameters ---
    "batch_size": 32,  # Reduced from 32 — patch_size 8 requires 16x more memory
    "lr": 1e-4,           # Initial learning rate for Adam/AdamW optimizer
    "weight_decay": 0.01  # Regularization to keep weights small and reduce overfitting.
}