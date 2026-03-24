import torch
from src.models.cnn_model import get_model

model = get_model()

dummy_input = torch.randn(1, 3, 224, 224)
output = model(dummy_input)

print("Output shape:", output.shape)