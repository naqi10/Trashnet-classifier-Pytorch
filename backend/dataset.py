import os
import torch
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, random_split

def get_dataloaders(
    data_dir,
    batch_size=32,
    img_size=128,
    val_split=0.2,
    shuffle=True,
    augment=False
):
    """
    Prepares PyTorch DataLoaders for training and validation.

    Parameters:
    - data_dir (str): Root directory containing image folders for each class.
    - batch_size (int): Number of samples per batch.
    - img_size (int): Resize images to (img_size x img_size).
    - val_split (float): Fraction of data used for validation.
    - shuffle (bool): Whether to shuffle the dataset.
    - augment (bool): Whether to apply data augmentation.

    Returns:
    - train_loader (DataLoader): Training data loader.
    - val_loader (DataLoader): Validation data loader.
    - class_names (list): List of class names.
    """

    # Basic or Augmented Transform
    if augment:
        transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3)
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3)
        ])

    # Load dataset
    try:
        dataset = ImageFolder(root=data_dir, transform=transform)
    except Exception as e:
        raise RuntimeError(f"Failed to load dataset from '{data_dir}': {e}")

    if len(dataset) == 0:
        raise ValueError(f"No images found in dataset directory: '{data_dir}'")

    # Split dataset
    train_size = int((1 - val_split) * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    # DataLoaders
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=shuffle)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    return train_loader, val_loader, dataset.classes
