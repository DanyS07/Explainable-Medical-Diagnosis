import torch
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from src.models.cnn_model import get_model


def run_gradcam(image_path):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model = get_model(fine_tune=True).to(device)
    model.load_state_dict(torch.load("best_model.pth"))
    model.eval()

    # Target layer (last convolution layer)
    target_layers = [model.features.norm5]

    # Image preprocessing
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
    ])

    image = Image.open(image_path).convert("L")
    input_tensor = transform(image).unsqueeze(0).to(device)

    # Convert image for visualization
    rgb_image = np.array(image.resize((224, 224))) / 255.0
    rgb_image = np.stack([rgb_image]*3, axis=-1)

    # Grad-CAM
    cam = GradCAM(model=model, target_layers=target_layers)

    grayscale_cam = cam(input_tensor=input_tensor)[0]

    visualization = show_cam_on_image(rgb_image, grayscale_cam, use_rgb=True)

    # Save result
    cv2.imwrite("gradcam_output.jpg", visualization)

    print("Grad-CAM saved as gradcam_output.jpg")