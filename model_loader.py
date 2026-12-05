
from pathlib import Path
from urllib.request import urlopen
import shutil
import hashlib
import tempfile
from threading import Lock

import torch
import torch.nn as nn
import streamlit as st
from torchvision import models, transforms

from models.architectures import (
    cnn_model,
    resnet_model,
    efficientnet_model,
    convnext_model
)


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DEFAULT_MODEL = "MobileNetV2 + ANN"
CONVNEXT_URL = (
    "https://github.com/SasiGowthu/"
    "Smart-Waste-Classification/releases/"
    "download/v2/convnext_tiny.pth"
)

CONVNEXT_FILE_SIZE = 111385595
CONVNEXT_SHA256 = (
    "2103945c7a0f46da03d62e84de977e869"
    "7d56e2b7784ca15f0ea6525ddae548a"
)
DOWNLOAD_LOCK = Lock()

CLASS_NAMES = [
    "battery",
    "biological",
    "brown-glass",
    "cardboard",
    "clothes",
    "green-glass",
    "metal",
    "paper",
    "plastic",
    "shoes",
    "trash",
    "white-glass"
]


# ==========================================
# MODEL INFORMATION
# ==========================================

MODEL_INFO = {
    "MobileNetV2 + ANN": {
        "path": "models/waste_classifier.pth",
        "accuracy": 96.36,
        "precision": 94.80,
        "recall": 94.99,
        "f1_score": 94.84,
        "parameters": 2885900,
        "size": 11.25,
        "inference_time": 8.512,
        "description": "MobileNetV2 with an ANN classification head."
    },

    "CNN": {
        "path": "models/checkpoints/cnn.pth",
        "accuracy": 65.74,
        "precision": 61.23,
        "recall": 57.44,
        "f1_score": 57.12,
        "parameters": 392460,
        "size": 1.51,
        "inference_time": 2.883,
        "description": "Custom convolutional neural network."
    },

    "ResNet18": {
        "path": "models/checkpoints/resnet18.pth",
        "accuracy": 94.88,
        "precision": 92.89,
        "recall": 93.36,
        "f1_score": 93.03,
        "parameters": 11182668,
        "size": 42.73,
        "inference_time": 3.927,
        "description": "Residual neural network with transfer learning."
    },

    "EfficientNet-B0": {
        "path": "models/checkpoints/efficientnet_b0.pth",
        "accuracy": 95.36,
        "precision": 93.36,
        "recall": 94.14,
        "f1_score": 93.70,
        "parameters": 4022920,
        "size": 15.63,
        "inference_time": 12.029,
        "description": "Efficient convolutional neural network."
    },

    "ConvNeXt-Tiny": {
        "path": "models/checkpoints/convnext_tiny.pth",
        "accuracy": 96.26,
        "precision": 95.21,
        "recall": 94.68,
        "f1_score": 94.85,
        "parameters": 27829356,
        "size": 106.23,
        "inference_time": 9.048,
        "description": "Modern convolutional neural network."
    }
}


# ==========================================
# ANN ARCHITECTURE
# ==========================================

def build_ann(num_classes, checkpoint):

    model = models.mobilenet_v2(weights=None)

    model_type = checkpoint.get(
        "model_type", "mobilenetv2"
    )

    if model_type == "mobilenetv2_mlp_ann":

        hidden_units = checkpoint.get(
            "hidden_units", 512
        )

        dropout = checkpoint.get("dropout", 0.30)

        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(model.last_channel, hidden_units),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_units, num_classes)
        )

    else:

        model.classifier[1] = nn.Linear(
            model.last_channel,
            num_classes
        )

    return model


# ==========================================
# BUILD SELECTED MODEL
# ==========================================

def build_model(model_name, num_classes, checkpoint):

    if model_name == "MobileNetV2 + ANN":
        return build_ann(num_classes, checkpoint)

    elif model_name == "CNN":
        return cnn_model.build_model(
            num_classes=num_classes,
            pretrained=False
        )

    elif model_name == "ResNet18":
        return resnet_model.build_model(
            num_classes=num_classes,
            pretrained=False
        )

    elif model_name == "EfficientNet-B0":
        return efficientnet_model.build_model(
            num_classes=num_classes,
            pretrained=False
        )

    elif model_name == "ConvNeXt-Tiny":
        return convnext_model.build_model(
            num_classes=num_classes,
            pretrained=False
        )

    raise ValueError(f"Unknown model: {model_name}")


# ==========================================
# AUTOMATIC CHECKPOINT DOWNLOAD
# ==========================================
def calculate_sha256(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()

def download_convnext_checkpoint(model_path):

    with DOWNLOAD_LOCK:

        if model_path.is_file():
            return

        model_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        temp_path = None

        try:

            with st.spinner(
                "Downloading ConvNeXt-Tiny checkpoint..."
            ):

                with urlopen(
                    CONVNEXT_URL, timeout=120
                ) as response:

                    with tempfile.NamedTemporaryFile(
                        dir=model_path.parent,
                        suffix=".tmp",
                        delete=False
                    ) as temp_file:

                        temp_path = Path(temp_file.name)

                        shutil.copyfileobj(
                            response, temp_file
                        )

                if temp_path.stat().st_size != CONVNEXT_FILE_SIZE:
                    raise ValueError(
                        "Downloaded checkpoint size is incorrect."
                    )

                if calculate_sha256(temp_path) != CONVNEXT_SHA256:
                    raise ValueError(
                        "Checkpoint SHA256 verification failed."
                    )

                temp_path.replace(model_path)

        except Exception as error:

            raise RuntimeError(
                f"ConvNeXt checkpoint download failed: {error}"
            ) from error

        finally:

            if temp_path is not None:
                temp_path.unlink(missing_ok=True)



# ==========================================
# LOAD TRAINED CLASSIFIER
# ==========================================

@st.cache_resource(max_entries=1, show_spinner=False)
def load_classifier(model_name=DEFAULT_MODEL):

    if model_name not in MODEL_INFO:
        raise ValueError(f"Unknown model: {model_name}")

    model_path = BASE_DIR / MODEL_INFO[model_name]["path"]
    if model_name == "ConvNeXt-Tiny":
        if not model_path.is_file():
            download_convnext_checkpoint(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}"
        )

    checkpoint = torch.load(
        model_path,
        map_location="cpu"
    )

    class_names = list(checkpoint["class_names"])

    if class_names != CLASS_NAMES:
        raise ValueError(
            f"Class order mismatch for {model_name}"
        )

    image_size = checkpoint.get("image_size", 224)

    model = build_model(
        model_name,
        len(class_names),
        checkpoint
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    preprocess = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    return model, class_names, preprocess, image_size


# ==========================================
# MODEL INFORMATION FUNCTIONS
# ==========================================

def get_model_names():
    return list(MODEL_INFO.keys())


def get_model_info(model_name):
    return MODEL_INFO[model_name]


# ==========================================
# INDEPENDENT MODEL TEST
# ==========================================

if __name__ == "__main__":

    print("=" * 60)
    print("SMART WASTE AI - MODEL LOADER TEST")
    print("=" * 60)

    print("Device:", DEVICE)

    for model_name in get_model_names():

        print(f"\nTesting: {model_name}")

        try:

            model, classes, preprocess, image_size = (
                load_classifier(model_name)
            )

            sample = torch.zeros(
                1, 3, image_size, image_size,
                device=DEVICE
            )

            with torch.inference_mode():
                output = model(sample)

            assert output.shape == (1, len(CLASS_NAMES))

            parameters = sum(
                p.numel() for p in model.parameters()
            )

            print("Classes:", len(classes))
            print("Image Size:", image_size)
            print("Parameters:", parameters)
            print("Output Shape:", list(output.shape))
            print("Status: SUCCESS")

            del model, sample, output

        except Exception as error:

            print("Status: FAILED")
            print("Error:", error)

        finally:

            load_classifier.clear()

            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

    print("\nMODEL LOADER TEST COMPLETE")
