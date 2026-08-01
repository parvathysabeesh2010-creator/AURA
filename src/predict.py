"""
==========================================================
AURA Prediction Module
==========================================================

Runs inference on new chest X-rays.

Author: Parvathy Sabeesh
==========================================================
"""

from pathlib import Path

from PIL import Image

import torch
import torch.nn as nn
from torchvision import models

from src import config
from src.preprocessing import get_validation_transforms
from src.utils import load_model


def create_model():
    """
    Creates the DenseNet121 architecture.
    """

    model = models.densenet121(
        weights=None,
    )

    in_features = model.classifier.in_features

    model.classifier = nn.Linear(
        in_features,
        config.NUM_CLASSES,
    )

    return model


def load_prediction_model(model_path):
    """
    Loads a trained prediction model.
    """

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    model = create_model()

    model = load_model(
        model,
        model_path,
    )

    model.to(config.DEVICE)

    model.eval()

    return model


def predict_image(
    model,
    image_path,
):
    """
    Predicts diseases from a chest X-ray.

    Returns
    -------
    probabilities : numpy.ndarray
        Probability for every disease class.

    predictions : list[dict]
        High-confidence predictions.
    """

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    transform = get_validation_transforms()

    image = Image.open(
        image_path
    ).convert("RGB")

    image = transform(image)

    image = image.unsqueeze(0).to(config.DEVICE)

    with torch.no_grad():

        outputs = model(image)

        probabilities = torch.sigmoid(outputs)

    probabilities = (
        probabilities
        .squeeze()
        .cpu()
        .numpy()
    )

    predictions = []

    for class_name, probability in zip(
        config.CLASS_NAMES,
        probabilities,
    ):

        probability = float(probability)

        if probability >= config.PREDICTION_THRESHOLD:

            predictions.append(
                {
                    "disease": class_name,
                    "confidence": probability,
                }
            )

    predictions.sort(
        key=lambda x: x["confidence"],
        reverse=True,
    )

    return probabilities, predictions


if __name__ == "__main__":

    print("Prediction module ready.")