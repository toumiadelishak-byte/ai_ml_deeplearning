import torch
import torch.nn as nn
import torchvision.models as models

def get_resnet50_finetune(num_classes: int, freeze_backbone=True):
    """ResNet50 pré-entraîné sur ImageNet, tête remplacée pour fine-tuning."""
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False
    # Remplace la couche FC finale
    in_features    = model.fc.in_features
    model.fc       = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Linear(256, num_classes)
    )
    return model

def get_mobilenet_finetune(num_classes: int):
    """MobileNetV2 — léger et efficace."""
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    for p in model.parameters():
        p.requires_grad = False
    model.classifier[1] = nn.Linear(1280, num_classes)
    return model
