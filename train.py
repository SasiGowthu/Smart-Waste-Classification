from load_data import load_waste_data
import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import MobileNet_V2_Weights

from load_data import load_waste_data
def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(num_classes, hidden_units=512, dropout=0.30):
    """MobileNetV2 feature extractor with an MLP (ANN) classifier."""
    model = models.mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
    model.classifier = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(model.last_channel, hidden_units),
        nn.ReLU(inplace=True),
        nn.Dropout(dropout),
        nn.Linear(hidden_units, num_classes),
    )
    return model


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = correct = total = 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            if training:
                loss.backward()
                optimizer.step()
            count = labels.size(0)
            loss_sum += loss.item() * count
            correct += (outputs.argmax(1) == labels).sum().item()
            total += count

    return loss_sum / total, correct / total


def main():
    parser = argparse.ArgumentParser(description="Train Smart Waste AI: MobileNetV2 + MLP (ANN)")
    parser.add_argument("--data_dir", default="data/garbage")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--val_split", type=float, default=0.2)
    parser.add_argument("--hidden_units", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.30)
    args = parser.parse_args()

    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"GPU Memory: {memory:.2f} GB")

    train_loader, val_loader, class_names = load_waste_data(
        data_dir=args.data_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        val_split=args.val_split
    )

    print(f"Classes ({len(class_names)}): {class_names}")
    print(
        f"Total Images: {len(train_loader.dataset) + len(val_loader.dataset)}"
        f" | Training: {len(train_loader.dataset)}"
        f" | Validation: {len(val_loader.dataset)}"
    )

    model = build_model(len(class_names), args.hidden_units, args.dropout).to(device)
    print(f"Model: MobileNetV2 + MLP (ANN) | Hidden units: {args.hidden_units} | Dropout: {args.dropout}")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    history = {key: [] for key in ("train_loss", "val_loss", "train_accuracy", "val_accuracy")}
    best_val_accuracy = 0.0

    for epoch in range(args.epochs):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        for key, value in (("train_loss", train_loss), ("val_loss", val_loss),
                           ("train_accuracy", train_acc), ("val_accuracy", val_acc)):
            history[key].append(value)
        print(f"Epoch [{epoch + 1}/{args.epochs}] Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2%} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2%}")

        if val_acc >= best_val_accuracy:
            best_val_accuracy = val_acc
            Path("models").mkdir(exist_ok=True)
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "image_size": args.image_size,
                "val_accuracy": best_val_accuracy,
                "model_type": "mobilenetv2_mlp_ann",
                "hidden_units": args.hidden_units,
                "dropout": args.dropout,
            }, "models/waste_classifier.pth")

    Path("outputs").mkdir(exist_ok=True)
    with open("outputs/training_history.json", "w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)

    epochs = range(1, args.epochs + 1)
    for metric, title, ylabel, filename in (
        (("train_accuracy", "val_accuracy"), "Training and Validation Accuracy", "Accuracy", "accuracy.png"),
        (("train_loss", "val_loss"), "Training and Validation Loss", "Loss", "loss.png"),
    ):
        plt.figure()
        for key in metric:
            plt.plot(epochs, history[key], label=key.replace("_", " ").title())
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.legend()
        plt.tight_layout()
        plt.savefig(Path("outputs") / filename)
        plt.close()

    print(f"Training complete. Best validation accuracy: {best_val_accuracy:.2%}")
    print("Model: models/waste_classifier.pth | Graphs: outputs/accuracy.png, outputs/loss.png")


if __name__ == "__main__":
    main()