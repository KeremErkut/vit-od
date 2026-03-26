import torch
import torch.nn as nn
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from configs.base_config import config
from src.vit import ViT


def build_dummy_batch(batch_size, device):
    """
    Generates a synthetic batch for pipeline validation.
    Token count is derived from config to support variable patch sizes.
    """
    num_patches = (config["image_size"] // config["patch_size"]) ** 2
    # Dynamically computed — supports any patch size

    images = torch.randn(batch_size, 3, 224, 224).to(device)
    target_bboxes = torch.rand(batch_size, num_patches, 4).to(device)
    target_classes = torch.randint(0, 21, (batch_size, num_patches)).to(device)
    return images, target_bboxes, target_classes


def train(num_epochs=3, num_steps_per_epoch=10):

    # --- Device ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    # --- Token count — derived from config, supports any patch size ---
    num_patches = (config["image_size"] // config["patch_size"]) ** 2
    print(f"Token count: {num_patches} patches per image")

    # --- Model ---
    model = ViT().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}\n")

    # --- Loss Functions ---
    cls_criterion = nn.CrossEntropyLoss()
    bbox_criterion = nn.SmoothL1Loss()
    bbox_loss_weight = 5.0
    # Lambda — bbox loss'u cls loss ile dengele

    # --- Optimizer ---
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"]
    )

    # --- Training Loop ---
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0

        for step in range(num_steps_per_epoch):
            images, target_bboxes, target_classes = build_dummy_batch(
                config["batch_size"], device
            )

            # Forward pass
            bboxes, logits, _ = model(images)

            # Classification loss
            # CrossEntropyLoss expects [B*num_patches, 21] and [B*num_patches]
            cls_loss = cls_criterion(
                logits.reshape(-1, config["num_classes"] + 1),
                target_classes.reshape(-1)
            )

            # Bounding box loss
            bbox_loss = bbox_criterion(bboxes, target_bboxes)

            # Combined loss
            loss = cls_loss + bbox_loss_weight * bbox_loss

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

            print(f"Epoch [{epoch+1}/{num_epochs}] "
                  f"Step [{step+1}/{num_steps_per_epoch}] "
                  f"Loss: {loss.item():.4f} "
                  f"(cls: {cls_loss.item():.4f}, "
                  f"bbox: {bbox_loss.item():.4f})")

        avg_loss = epoch_loss / num_steps_per_epoch
        print(f"\n→ Epoch {epoch+1} avg loss: {avg_loss:.4f}\n")

    print("✅ Training loop verified.")


if __name__ == "__main__":
    train(num_epochs=3, num_steps_per_epoch=10)