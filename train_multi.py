
import argparse
import json
import time
from pathlib import Path
from typing import TypedDict

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from load_data import load_waste_data
from train import run_epoch, set_seed

from models.architectures import (
    cnn_model,
    resnet_model,
    efficientnet_model,
    convnext_model
)

MODELS = {
    "cnn": cnn_model.build_model,
    "resnet18": resnet_model.build_model,
    "efficientnet_b0": efficientnet_model.build_model,
    "convnext_tiny": convnext_model.build_model
}


class TrainingHistory(TypedDict, total=False):
    train_accuracy: list[float]
    val_accuracy: list[float]
    train_loss: list[float]
    val_loss: list[float]
    best_accuracy: float
    training_time: float



def save_checkpoint(data, path):
    temp_path = path.with_suffix(".tmp")
    torch.save(data, temp_path)
    temp_path.replace(path)


def save_history(history, output_dir):
    with open(output_dir / "history.json", "w") as file:
        json.dump(history, file, indent=2)


def save_graphs(history, output_dir, model_name):
    epochs = range(1, len(history["train_accuracy"]) + 1)

    for metric in ["accuracy", "loss"]:
        plt.figure(figsize=(8, 5))

        plt.plot(
            epochs,
            history[f"train_{metric}"],
            marker="o",
            label="Training"
        )

        plt.plot(
            epochs,
            history[f"val_{metric}"],
            marker="o",
            label="Validation"
        )

        plt.title(f"{model_name} - {metric.title()}")
        plt.xlabel("Epoch")
        plt.ylabel(metric.title())
        plt.legend()
        plt.grid()
        plt.tight_layout()
        plt.savefig(output_dir / f"{metric}.png")
        plt.close()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=MODELS,
        required=True
    )

    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--resume", action="store_true")

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive.")

    set_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)
    print("Selected Model:", args.model)

    model_dir = Path("models/checkpoints")
    output_dir = Path("outputs") / args.model

    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_path = model_dir / f"{args.model}.pth"
    latest_path = model_dir / f"{args.model}_latest.pth"

    if args.resume and not latest_path.exists():
        raise FileNotFoundError(
            f"No resumable training checkpoint: {latest_path}"
        )

    if not args.resume and (
        best_path.exists() or latest_path.exists()
    ):
        raise FileExistsError(
            "Existing checkpoint detected. "
            "Back it up before starting fresh training."
        )

    train_loader, val_loader, classes = load_waste_data(
        batch_size=args.batch_size
    )

    model = MODELS[args.model](
        num_classes=len(classes),
        pretrained=args.model != "cnn" and not args.resume
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr
    )

    history: TrainingHistory = {
        "train_accuracy": [],
        "val_accuracy": [],
        "train_loss": [],
        "val_loss": []
    }

    best_accuracy = -1
    start_epoch = 0
    previous_time = 0.0

    # Resume from the latest completed epoch
    if args.resume:
        checkpoint = torch.load(
            latest_path,
            map_location="cpu"
        )

        if checkpoint["class_names"] != classes:
            raise ValueError("Dataset classes have changed.")

        if checkpoint["batch_size"] != args.batch_size:
            raise ValueError(
                "Use the original batch size when resuming."
            )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        history = checkpoint["history"]
        best_accuracy = checkpoint["best_accuracy"]
        start_epoch = checkpoint["epoch"]
        previous_time = checkpoint["training_time"]

        del checkpoint

        print("Resuming model:", args.model)
        print("Completed Epochs:", start_epoch)
        print(f"Previous Best Accuracy: {best_accuracy:.2%}")

    total_epochs = args.epochs

    if start_epoch >= total_epochs:
        print("Requested training already completed.")
        save_history(history, output_dir)
        save_graphs(history, output_dir, args.model)
        return

    start = time.time()

    try:
        for epoch in range(start_epoch, total_epochs):

            train_loss, train_acc = run_epoch(
                model,
                train_loader,
                criterion,
                device,
                optimizer
            )

            val_loss, val_acc = run_epoch(
                model,
                val_loader,
                criterion,
                device
            )

            history["train_accuracy"].append(train_acc)
            history["val_accuracy"].append(val_acc)
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            print(
                f"Epoch [{epoch + 1}/{total_epochs}] "
                f"Train Loss: {train_loss:.4f} | "
                f"Train Acc: {train_acc:.2%} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.2%}"
            )

            # Save best model for classification
            if val_acc > best_accuracy:
                best_accuracy = val_acc

                save_checkpoint({
                    "model_state_dict": model.state_dict(),
                    "class_names": classes,
                    "model_type": args.model,
                    "image_size": 224,
                    "val_accuracy": best_accuracy,
                    "epoch": epoch + 1
                }, best_path)

                print(
                    f"Best model saved: {best_accuracy:.2%}"
                )

            elapsed = previous_time + time.time() - start

            history["best_accuracy"] = best_accuracy
            history["training_time"] = elapsed

            # Save latest complete training state
            save_checkpoint({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "class_names": classes,
                "model_type": args.model,
                "image_size": 224,
                "batch_size": args.batch_size,
                "epoch": epoch + 1,
                "best_accuracy": best_accuracy,
                "history": history,
                "training_time": elapsed
            }, latest_path)

            save_history(history, output_dir)

            print("Training checkpoint saved.")

    except KeyboardInterrupt:
        print("\nTRAINING INTERRUPTED")
        print("Last completed checkpoint:", latest_path)

        if latest_path.exists():
            print("Use --resume to continue training.")
        else:
            print("No completed epoch checkpoint yet.")

        return

    save_graphs(history, output_dir, args.model)

    print("\nTRAINING COMPLETE")
    print("Model:", args.model)
    print(f"Best Accuracy: {best_accuracy:.2%}")
    print(
        f"Training Time: "
        f"{history['training_time']:.2f} seconds"
    )
    print("Saved Model:", best_path)
    print("Latest Checkpoint:", latest_path)


if __name__ == "__main__":
    main()
