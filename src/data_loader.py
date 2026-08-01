#Load data
"""
==========================================================
AURA Data Loader
==========================================================

Loads the CheXpert dataset and prepares PyTorch DataLoaders.

Author: Parvathy Sabeesh
==========================================================
"""

import torch
from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader

import src.config as config
from src.preprocessing import (
    get_train_transforms,
    get_validation_transforms,
)


class CheXpertDataset(Dataset):
    """
    PyTorch Dataset wrapper for the CheXpert dataset.

    Applies preprocessing transforms and returns
    (image, label) pairs.
    """

    def __init__(self, dataset_split, transform=None):
        self.dataset = dataset_split
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):

        sample = self.dataset[idx]

        image = sample["image"]

        # Verify field name once dataset access is granted
        label = torch.tensor(
            sample["label"],
            dtype=torch.float32,
        )

        if self.transform:
            image = self.transform(image)

        return image, label


def load_chexpert():
    """
    Loads the CheXpert dataset from Hugging Face.
    """

    dataset = load_dataset(config.DATASET_NAME)

    return dataset


def create_dataloaders(dataset) -> tuple[DataLoader, DataLoader]:
    """
    Creates training and validation DataLoaders.
    """

    train_dataset = CheXpertDataset(
        dataset["train"],
        transform=get_train_transforms(),
    )

    validation_dataset = CheXpertDataset(
        dataset["validation"],
        transform=get_validation_transforms(),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
    )

    return train_loader, validation_loader


def preview_dataset(dataset):
    """
    Displays dataset information.
    """

    print("\n========== DATASET ==========")
    print(dataset)

    print("\n========== FEATURES ==========")
    print(dataset["train"].features)

    print("\n========== SPLITS ==========")
    print(f"Training samples:   {len(dataset['train'])}")
    print(f"Validation samples: {len(dataset['validation'])}")


if __name__ == "__main__":

    dataset = load_chexpert()

    preview_dataset(dataset)