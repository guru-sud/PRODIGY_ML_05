import torch
import torch.nn as nn
from torchvision import models

def get_model(num_classes=10):
    # Use pretrained ResNet18 - Transfer Learning
    model = models.resnet18(weights='IMAGENET1K_V1')

    # Freeze all layers
    for param in model.parameters():
        param.requires_grad = False

    # Replace final layer for our classes
    model.fc = nn.Sequential(
        nn.Linear(model.fc.in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(256, num_classes)
    )
    return model