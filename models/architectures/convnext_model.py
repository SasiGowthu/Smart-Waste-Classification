
import torch.nn as nn
from torchvision import models


def build_model(num_classes=12, pretrained=True):
    weights = (
        models.ConvNeXt_Tiny_Weights.DEFAULT
        if pretrained else None
    )
    model = models.convnext_tiny(weights=weights)

    input_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(input_features, num_classes)

    return model
