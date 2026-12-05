
import os
import matplotlib.pyplot as plt
from torchvision import datasets
from collections import Counter


DATA_DIR = "data/garbage"
CHART_DIR = "static/charts"


def explore_dataset():
    if not os.path.isdir(DATA_DIR):
        raise FileNotFoundError(f"Dataset not found: {DATA_DIR}")

    dataset = datasets.ImageFolder(DATA_DIR)
    counts = Counter(dataset.targets)

    categories = dataset.classes
    image_counts = [counts[i] for i in range(len(categories))]

    total_images = len(dataset)

    print("\nSMART WASTE AI - DATASET EXPLORATION")
    print("-" * 45)
    print(f"Total images: {total_images}")
    print(f"Total categories: {len(categories)}\n")

    for category, count in zip(categories, image_counts):
        print(f"{category:<15} {count:>6} images")

    os.makedirs(CHART_DIR, exist_ok=True)

    plt.figure(figsize=(12, 6))
    plt.bar(categories, image_counts)
    plt.title("Waste Category Distribution")
    plt.xlabel("Waste Categories")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=45)
    plt.tight_layout()

    chart_path = os.path.join(
        CHART_DIR, "waste_distribution.png"
    )
    plt.savefig(chart_path)
    plt.close()

    print(f"\nChart saved to: {chart_path}")


if __name__ == "__main__":
    explore_dataset()
