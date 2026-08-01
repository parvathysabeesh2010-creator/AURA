"""
==========================================================
AURA Utility Functions
==========================================================

General helper functions used throughout the project.

Author: Parvathy Sabeesh
==========================================================
"""

from pathlib import Path
import random
import numpy as np
import torch

from src import config


# ==========================================================
# Reproducibility
# ==========================================================

def set_seed(seed=config.RANDOM_SEED):
    """
    Makes experiments reproducible.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==========================================================
# Directories
# ==========================================================

def create_directories():
    """
    Creates all required project folders.
    """

    directories = [
        config.MODEL_DIR,
        config.CHECKPOINT_DIR,
        config.OUTPUT_DIR,
        config.FIGURE_DIR,
        config.GRADCAM_DIR,
        config.METRICS_DIR,
        config.LOG_DIR,
        config.REPORT_DIR,
        config.EXPERIMENT_DIR,
    ]

    for directory in directories:
        Path(directory).mkdir(
            parents=True,
            exist_ok=True,
        )


# ==========================================================
# Model Utilities
# ==========================================================

def save_model(model, filepath):
    """
    Saves model weights.
    """

    filepath = Path(filepath)

    filepath.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        model.state_dict(),
        filepath,
    )

    print(f"✓ Model saved to {filepath}")


def load_model(model, filepath):
    """
    Loads model weights.
    """

    model.load_state_dict(
        torch.load(
            filepath,
            map_location=config.DEVICE,
        )
    )

    return model


def count_parameters(model):
    """
    Returns the number of trainable parameters.
    """

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


# ==========================================================
# Pretty Printing
# ==========================================================

def print_logo():
    """
    Prints the AURA logo.
    """

    print(r"""

    █████╗ ██╗   ██╗██████╗  █████╗
   ██╔══██╗██║   ██║██╔══██╗██╔══██╗
   ███████║██║   ██║██████╔╝███████║
   ██╔══██║██║   ██║██╔══██╗██╔══██║
   ██║  ██║╚██████╔╝██║  ██║██║  ██║
   ╚═╝  ╚═╝ ╚═════╝ ╚═╝  ╚═╝╚═╝  ╚═╝

          AI Unified Radiology Assistant
      Explainable AI for Chest X-ray Analysis

       Version 1.0.0 | By Parvathy Sabeesh

    """)


def print_header(title):
    """
    Prints section headers.
    """

    print()
    print("=" * 60)
    print(title.center(60))
    print("=" * 60)