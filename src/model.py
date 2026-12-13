"""R3D-18 with a new 2-class output layer. Input shape: (batch, 3, 16, 112, 112)."""

from torch import nn
from torchvision.models.video import R3D_18_Weights, r3d_18


def build_model():
    """Load R3D-18 pretrained on Kinetics-400, freeze it, and add a new last layer."""
    model = r3d_18(weights=R3D_18_Weights.KINETICS400_V1)
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, 2)  # new layers are trainable
    return model
