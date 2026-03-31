import argparse
import os
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def convert_to_rgb(image):
    return image.convert("RGB")


class CTScanCNN(nn.Module):
    def __init__(self, num_classes: int = 3):
        super(CTScanCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(128 * 14 * 14, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


def get_data_loaders(data_dir: str, image_size: int, batch_size: int, seed: int):
    train_transform = transforms.Compose([
        transforms.Lambda(convert_to_rgb),
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    test_transform = transforms.Compose([
        transforms.Lambda(convert_to_rgb),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    full_dataset = datasets.ImageFolder(root=data_dir, transform=train_transform)
    if len(full_dataset) == 0:
        raise RuntimeError(f"No images found in data directory: {data_dir}")

    class_counts = Counter(full_dataset.targets)
    class_names = full_dataset.classes
    print("Loaded dataset from:", data_dir)
    print("Classes:", class_names)
    print("Class counts:")
    for idx, name in enumerate(class_names):
        print(f"  {name}: {class_counts[idx]}")

    total_length = len(full_dataset)
    train_len = int(0.8 * total_length)
    val_len = total_length - train_len

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(total_length, generator=generator).tolist()
    train_indices = indices[:train_len]
    val_indices = indices[train_len:]

    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(datasets.ImageFolder(root=data_dir, transform=test_transform), val_indices)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)

    return train_loader, val_loader, class_names


def load_checkpoint(model: nn.Module, checkpoint_path: str, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    model.load_state_dict(state_dict)
    return checkpoint


def train_one_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in dataloader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == targets).sum().item()
        total += inputs.size(0)

    return running_loss / total, correct / total if total else 0.0


def evaluate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == targets).sum().item()
            total += inputs.size(0)

    return running_loss / total, correct / total if total else 0.0


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune a CT scan classifier on the same dataset structure.")
    parser.add_argument("--data-dir", default="ct-scans", help="Root dataset directory containing class folders.")
    parser.add_argument("--checkpoint", required=True, help="Path to the .pth checkpoint to fine-tune.")
    parser.add_argument("--epochs", type=int, default=8, help="Number of fine-tuning epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for training and evaluation.")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate for fine-tuning.")
    parser.add_argument("--image-size", type=int, default=224, help="Input image resize size.")
    parser.add_argument("--save-path", default="ct_scan_finetuned.pth", help="Path to save the fine-tuned model.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible split.")
    parser.add_argument("--freeze-features", action="store_true", help="Freeze feature extractor weights during fine-tuning.")
    return parser.parse_args()


def main():
    args = parse_args()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, args.data_dir)

    if not os.path.isdir(data_dir):
        raise RuntimeError(f"Dataset directory not found: {data_dir}")
    if not os.path.isfile(args.checkpoint):
        raise RuntimeError(f"Checkpoint file not found: {args.checkpoint}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_loader, val_loader, class_names = get_data_loaders(data_dir, args.image_size, args.batch_size, args.seed)
    model = CTScanCNN(num_classes=len(class_names)).to(device)

    checkpoint = load_checkpoint(model, args.checkpoint, device)
    if args.freeze_features:
        for param in model.features.parameters():
            param.requires_grad = False
        print("Feature extractor frozen; fine-tuning classifier only.")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)

    best_val_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        print(f"Epoch {epoch}/{args.epochs} | train_loss={train_loss:.4f} train_acc={train_acc:.4f} | val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "image_size": args.image_size,
                "checkpoint_source": args.checkpoint,
            }, os.path.join(script_dir, args.save_path))
            print(f"Saved best fine-tuned model to {args.save_path} (val_acc={val_acc:.4f})")

    print(f"Fine-tuning complete. Best validation accuracy: {best_val_acc:.4f}")
    print("Classes:", class_names)


if __name__ == "__main__":
    main()
