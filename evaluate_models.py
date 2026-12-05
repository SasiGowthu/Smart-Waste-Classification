
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from torchvision import models
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from load_data import load_waste_data

from models.architectures import (
    cnn_model,
    resnet_model,
    efficientnet_model,
    convnext_model
)


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

OUTPUT_DIR = Path("outputs/evaluation")

MODEL_PATHS = {
    "ANN": "models/waste_classifier.pth",
    "CNN": "models/checkpoints/cnn.pth",
    "ResNet18": "models/checkpoints/resnet18.pth",
    "EfficientNet-B0": "models/checkpoints/efficientnet_b0.pth",
    "ConvNeXt-Tiny": "models/checkpoints/convnext_tiny.pth"
}


def build_ann(num_classes):
    model = models.mobilenet_v2(weights=None)

    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(1280, 512),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(512, num_classes)
    )

    return model


def load_model(model_name, class_names):
    num_classes = len(class_names)

    if model_name == "ANN":
        model = build_ann(num_classes)

    elif model_name == "CNN":
        model = cnn_model.build_model(
            num_classes=num_classes,
            pretrained=False
        )

    elif model_name == "ResNet18":
        model = resnet_model.build_model(
            num_classes=num_classes,
            pretrained=False
        )

    elif model_name == "EfficientNet-B0":
        model = efficientnet_model.build_model(
            num_classes=num_classes,
            pretrained=False
        )

    elif model_name == "ConvNeXt-Tiny":
        model = convnext_model.build_model(
            num_classes=num_classes,
            pretrained=False
        )

    else:
        raise ValueError(f"Unknown model: {model_name}")

    checkpoint = torch.load(
        MODEL_PATHS[model_name],
        map_location="cpu"
    )

    if "class_names" in checkpoint:
        if list(checkpoint["class_names"]) != list(class_names):
            raise ValueError(
                f"Class order mismatch for {model_name}"
            )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)
    model.eval()

    return model


def synchronize():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


def evaluate_model(model_name, model, val_loader, classes):

    print(f"\nEvaluating {model_name}...")

    y_true = []
    y_pred = []

    total_inference_time = 0.0

    # Warm up the model before measuring speed
    with torch.inference_mode():
        sample = torch.zeros(
            1, 3, 224, 224, device=DEVICE
        )

        for _ in range(5):
            model(sample)

        synchronize()

        for images, labels in val_loader:

            images = images.to(DEVICE)

            synchronize()
            start = time.perf_counter()

            outputs = model(images)

            synchronize()
            end = time.perf_counter()

            total_inference_time += end - start

            predictions = outputs.argmax(dim=1)

            y_true.extend(labels.tolist())
            y_pred.extend(predictions.cpu().tolist())

    labels = list(range(len(classes)))

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred,
        labels=labels,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_true, y_pred,
        labels=labels,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred,
        labels=labels,
        average="macro",
        zero_division=0
    )

    inference_ms = (
        total_inference_time / len(y_true)
    ) * 1000

    model_dir = OUTPUT_DIR / model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=classes,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        model_dir / "classification_report.csv"
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    pd.DataFrame(
        matrix,
        index=classes,
        columns=classes
    ).to_csv(model_dir / "confusion_matrix.csv")

    plt.figure(figsize=(12, 10))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes
    )

    plt.title(f"{model_name} - Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        model_dir / "confusion_matrix.png",
        dpi=200
    )

    plt.close()

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    results = {
        "Model": model_name,
        "Accuracy": float(accuracy * 100),
        "Precision": float(precision * 100),
        "Recall": float(recall * 100),
        "F1-Score": float(f1 * 100),
        "Inference Time (ms)": float(inference_ms),
        "Parameters": parameters,
        "Model Size (MiB)": (
            Path(MODEL_PATHS[model_name]).stat().st_size
            / (1024 ** 2)
        )
    }

    with open(model_dir / "metrics.json", "w") as file:
        json.dump(results, file, indent=4)

    print(f"Accuracy:  {accuracy:.2%}")
    print(f"Precision: {precision:.2%}")
    print(f"Recall:    {recall:.2%}")
    print(f"F1-Score:  {f1:.2%}")
    print(f"Inference: {inference_ms:.3f} ms/image")

    return results


def save_comparison(results):

    df = pd.DataFrame(results)

    df.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False
    )

    with open(
        OUTPUT_DIR / "model_comparison.json", "w"
    ) as file:
        json.dump(results, file, indent=4)

    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score"
    ]

    ax = df.set_index("Model")[metrics].plot(
        kind="bar",
        figsize=(14, 7),
        width=0.8
    )

    plt.title("Waste Classification Model Comparison")
    plt.ylabel("Performance (%)")
    plt.xlabel("Model")
    plt.ylim(0, 110)
    plt.xticks(rotation=15)
    plt.legend(loc="lower right")
    plt.grid(axis="y", alpha=0.3)

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.1f",
            fontsize=8
        )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "performance_comparison.png",
        dpi=200
    )

    plt.close()

    for metric, filename in [
        ("Inference Time (ms)", "inference_comparison.png"),
        ("Model Size (MiB)", "model_size_comparison.png"),
        ("Parameters", "parameter_comparison.png")
    ]:

        plt.figure(figsize=(10, 6))

        sns.barplot(
            data=df,
            x="Model",
            y=metric
        )

        plt.title(f"Model Comparison - {metric}")
        plt.xticks(rotation=15)
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / filename,
            dpi=200
        )

        plt.close()

    print("\nFINAL MODEL COMPARISON")
    print(df.round(3).to_string(index=False))


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("SMART WASTE CLASSIFICATION - MODEL EVALUATION")
    print("=" * 60)
    print("Device:", DEVICE)

    for path in MODEL_PATHS.values():
        if not Path(path).is_file():
            raise FileNotFoundError(path)

    _, val_loader, classes = load_waste_data(
        batch_size=2
    )

    print("Waste Categories:", len(classes))
    print("Validation Images:", len(val_loader.dataset))

    all_results = []

    for model_name in MODEL_PATHS:

        model = load_model(model_name, classes)

        results = evaluate_model(
            model_name,
            model,
            val_loader,
            classes
        )

        all_results.append(results)

        del model

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    save_comparison(all_results)

    print("\nEVALUATION COMPLETE")
    print("Results saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
