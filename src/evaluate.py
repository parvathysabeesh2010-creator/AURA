#Metrics

"""
==========================================================
AURA Evaluation Module
==========================================================

Evaluates trained models using common metrics.

Author: Parvathy Sabeesh
==========================================================
"""

import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from src import config

def evaluate(
    model,
    loader,
):
    """
    Evaluates the trained model.
    """

    model.eval()

    predictions = []
    labels = []

    with torch.no_grad():

        for images, targets in loader:

            images = images.to(config.DEVICE)
            targets = targets.to(config.DEVICE)

            outputs = model(images)

            probs = torch.sigmoid(outputs)

            preds = (probs > 0.5).float()

            predictions.extend(
                preds.cpu().numpy()
            )

            labels.extend(
                targets.cpu().numpy()
            )