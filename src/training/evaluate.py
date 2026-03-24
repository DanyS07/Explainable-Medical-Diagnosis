import torch
from src.models.cnn_model import get_model
from src.data.preprocessing import load_data


def evaluate():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Load test data
    _, _, test_loader = load_data()

    # Load trained model
    model = get_model(fine_tune=True).to(device)
    model.load_state_dict(torch.load("best_model.pth"))

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"Test Accuracy: {accuracy:.2f}%")


if __name__ == "__main__":
    evaluate()