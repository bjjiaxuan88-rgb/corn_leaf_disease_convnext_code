from __future__ import annotations

import argparse
import json
from pathlib import Path

from dataset import class_counts, load_datasets
from losses import FocalLoss, compute_class_weights
from models import build_model


def evaluate(model, loader, criterion, device):
    import torch

    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


def main():
    parser = argparse.ArgumentParser(description="Train improved ConvNeXt-Tiny for corn leaf disease classification.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--classes", default="configs/classes.json")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--use-focal-loss", action="store_true")
    parser.add_argument("--output", default="checkpoints/corn_convnext_cbam.pt")
    args = parser.parse_args()

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    classes = json.loads(Path(args.classes).read_text(encoding="utf-8"))
    train_set, val_set, _ = load_datasets(args.data_dir, image_size=args.image_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(num_classes=len(classes), pretrained=True).to(device)
    weights = compute_class_weights(class_counts(train_set)).to(device)
    criterion = FocalLoss(gamma=2.0, weight=weights) if args.use_focal_loss else nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=2)

    best_acc = 0.0
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}"):
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)
        scheduler.step()

        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        print(
            f"epoch={epoch} train_loss={running_loss / len(train_set):.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "model": model.state_dict(),
                    "classes": classes,
                    "class_to_idx": train_set.class_to_idx,
                    "val_acc": best_acc,
                    "architecture": "ConvNeXt-Tiny-CBAM",
                },
                args.output,
            )
            print(f"saved best checkpoint to {args.output}")


if __name__ == "__main__":
    main()
