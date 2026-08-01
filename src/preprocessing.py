#Image transforms
"""
==========================================================
AURA Image Preprocessing
==========================================================

Image transformations used before model training
and validation.

Author: Parvathy Sabeesh
==========================================================
"""

from torchvision import transforms

import src.config as config

# ==================================================
# ImageNet Normalization
# ==================================================

IMAGENET_MEAN = [0.485, 0.456, 0.406]

IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transforms():
    """
    Image preprocessing used during training.
    """

    return transforms.Compose([
        transforms.Resize(
            (config.IMAGE_SIZE, config.IMAGE_SIZE)
        ),

        transforms.RandomHorizontalFlip(p=0.5),

        transforms.RandomRotation(5),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        ),
    ])


def get_validation_transforms():
    """
    Image preprocessing used during validation
    and inference.
    """

    return transforms.Compose([
        transforms.Resize(
            (config.IMAGE_SIZE, config.IMAGE_SIZE)
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        ),
    ])


if __name__ == "__main__":

    print("Training Transforms")
    print(get_train_transforms())

    print("\nValidation Transforms")
    print(get_validation_transforms())