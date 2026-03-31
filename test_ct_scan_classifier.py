import argparse
import os
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image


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


def load_checkpoint(model: nn.Module, checkpoint_path: str, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    model.load_state_dict(state_dict)
    class_names = checkpoint.get("class_names") if isinstance(checkpoint, dict) else None
    return class_names


def preprocess_image(image_path: str, image_size: int):
    transform = transforms.Compose([
        transforms.Lambda(convert_to_rgb),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    image = Image.open(image_path)
    return transform(image).unsqueeze(0)


def parse_args():
    parser = argparse.ArgumentParser(description="Test a trained CT scan classifier on a single image.")
    parser.add_argument("--checkpoint", required=True, help="Path to the trained .pth checkpoint file.")
    parser.add_argument("--image-path", required=True, help="Path to the image file to classify.")
    parser.add_argument("--image-size", type=int, default=224, help="Input image size used by the model.")
    parser.add_argument("--classes", default=None, help="Optional path to a text file listing class names, one per line.")
    return parser.parse_args()


def load_class_names(checkpoint_classes, classes_file):
    if checkpoint_classes is not None:
        return checkpoint_classes
    if classes_file is not None:
        if not os.path.isfile(classes_file):
            raise RuntimeError(f"Class names file not found: {classes_file}")
        with open(classes_file, "r", encoding="utf-8") as fh:
            names = [line.strip() for line in fh if line.strip()]
        if len(names) == 0:
            raise RuntimeError("Class names file is empty.")
        return names
    return ["Benign cases", "Malignant cases", "Normal cases"]


def main():
    args = parse_args()

    if not os.path.isfile(args.checkpoint):
        raise RuntimeError(f"Checkpoint not found: {args.checkpoint}")
    if not os.path.isfile(args.image_path):
        raise RuntimeError(f"Image file not found: {args.image_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    model = CTScanCNN(num_classes=3).to(device)
    checkpoint_classes = load_checkpoint(model, args.checkpoint, device)
    class_names = load_class_names(checkpoint_classes, args.classes)

    model.eval()
    image_tensor = preprocess_image(args.image_path, args.image_size).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1).cpu().squeeze(0)
        top_prob, top_idx = torch.max(probabilities, dim=0)

    diagnosis = class_names[top_idx.item()] if top_idx.item() < len(class_names) else f"class_{top_idx.item()}"
    print(f"Image: {args.image_path}")
    print(f"Diagnosis: {diagnosis}")
    print(f"Confidence: {top_prob.item():.4f}")
    print("Scores:")
    for idx, score in enumerate(probabilities.tolist()):
        label = class_names[idx] if idx < len(class_names) else f"class_{idx}"
        print(f"  {label}: {score:.4f}")


if __name__ == "__main__":
    main()
