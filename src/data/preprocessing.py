import os
from torchvision import transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

def get_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
    ])

    return train_transform, test_transform


def load_data(data_dir="data/raw/chest_xray"):

    train_transform, test_transform = get_transforms()

    train_dataset = ImageFolder(
        root=os.path.join(data_dir, "train"),
        transform=train_transform
    )

    val_dataset = ImageFolder(
        root=os.path.join(data_dir, "val"),
        transform=test_transform
    )

    test_dataset = ImageFolder(
        root=os.path.join(data_dir, "test"),
        transform=test_transform
    )

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32)
    test_loader = DataLoader(test_dataset, batch_size=32)

    return train_loader, val_loader, test_loader