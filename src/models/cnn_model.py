import torch.nn as nn
from torchvision.models import densenet121, DenseNet121_Weights


def get_model(num_classes=2, fine_tune=False):

    # Load pretrained DenseNet121 with new syntax
    model = densenet121(weights=DenseNet121_Weights.DEFAULT)

    # Freeze all layers first
    for param in model.parameters():
        param.requires_grad = False

    # Fine-tune last dense block if enabled
    if fine_tune:
        for param in model.features.denseblock4.parameters():
            param.requires_grad = True

    # Replace classifier
    num_features = model.classifier.in_features
    model.classifier = nn.Linear(num_features, num_classes)

    return model