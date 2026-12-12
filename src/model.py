"""R3D-18 with a new classification head. Input shape: (batch, 3, 16, 112, 112)."""
from torch import nn
from torchvision.models.video import R3D_18_Weights, r3d_18


def build_model(num_classes=2):
    """Load pretrained R3D-18 and replace its classifier with a trainable head."""
    model = r3d_18(weights=R3D_18_Weights.KINETICS400_V1)
    for p in model.parameters():
        p.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)  # trainable
    return model
