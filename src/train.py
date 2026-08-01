#Train model


"""
==========================================================
AURA Training Module
==========================================================

Handles model creation, training and validation.

Author: Parvathy Sabeesh
==========================================================
"""
from src.data_loader import (
    load_chexpert,
    create_dataloaders,
)

import torch
import torch.nn as nn
import torch.optim as optim
from src import config

from torchvision import models

from src.utils import (
    print_header,
    save_model,
)

def create_model():
    """
    Creates the DenseNet121 model.
    """

    print_header("Creating Model")

    model = models.densenet121(
        weights=models.DenseNet121_Weights.DEFAULT
    )

    in_features = model.classifier.in_features

    model.classifier = nn.Linear(
        in_features,
        config.NUM_CLASSES,
    )

    model = model.to(config.DEVICE)

    return model

def create_optimizer(model):
    """
    Creates the optimizer.
    """

    return optim.Adam(
        model.parameters(),
        lr=config.LEARNING_RATE,
    )

def create_loss():
    """
    Creates the loss function.
    """

    return nn.BCEWithLogitsLoss()

def train_epoch(
    model,
    loader,
    optimizer,
    criterion,
):
    """
    Trains one epoch.
    """

    model.train()

    running_loss = 0.0

    for images, labels in loader:

        images = images.to(config.DEVICE)
        labels = labels.to(config.DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    return running_loss / len(loader)

def validate_epoch(
    model,
    loader,
    criterion,
):
    """
    Validates one epoch.
    """

    model.eval()

    running_loss = 0.0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(config.DEVICE)
            labels = labels.to(config.DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item()

    return running_loss / len(loader)

def fit():
    """
    Full training pipeline.
    """

    print_header("Training Pipeline")

    # Create model
    model = create_model()

    # Create optimizer
    optimizer = create_optimizer(model)

    # Create loss function
    criterion = create_loss()

    # Load dataset
    dataset = load_chexpert()

    # Create dataloaders
    train_loader, validation_loader = create_dataloaders(dataset)

    # Training loop
    for epoch in range(config.EPOCHS):

        print(f"\nEpoch {epoch + 1}/{config.EPOCHS}")

        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
        )

        validation_loss = validate_epoch(
            model,
            validation_loader,
            criterion,
        )

        print(f"Train Loss: {train_loss:.4f}")

        print(f"Validation Loss: {validation_loss:.4f}")

        save_model(
            model,
            f"model_epoch_{epoch + 1}.pth",
        )
    print_header("Training Complete!")
    return model

if __name__ == "__main__":

    model = fit()

    print(model)
