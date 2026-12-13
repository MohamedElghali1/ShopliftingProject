"""Pretrained R3D-18 and ResNet-18 with a new 2-class head."""

from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.models.video import R3D_18_Weights, r3d_18


def build_model(model_name="r3d18"):
    """Load pretrained weights, freeze the encoder, and add a new head."""
    if model_name == "resnet18":
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    else:
        model = r3d_18(weights=R3D_18_Weights.KINETICS400_V1)
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, 2)  # new layers are trainable
    return model
