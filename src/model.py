"""Pretrained R3D-18 and ResNet-18 with a new 2-class head."""

import torch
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


def load_trained_model(checkpoint, device):
    """Load a trained R3D-18 (Stage 1 or Stage 2) and its chosen threshold."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = build_model()
    model.fc.load_state_dict(state["head"])
    if "layer4" in state:  # only Stage 2 checkpoints changed layer4
        model.layer4.load_state_dict(state["layer4"])
    return model.to(device).eval(), state["threshold"]
