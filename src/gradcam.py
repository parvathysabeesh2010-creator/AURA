"""
==========================================================
AURA Explainability Module (Grad-CAM)
==========================================================

Generates Grad-CAM visualizations showing which
regions of the chest X-ray influenced the model.

Author: Parvathy Sabeesh
==========================================================
"""

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src import config
from src.preprocessing import get_validation_transforms


class GradCAM:
    """
    Grad-CAM implementation for DenseNet121.
    """

    def __init__(self, model):

        self.model = model
        self.model.eval()

        self.gradients = None
        self.activations = None

        # Final convolutional feature layer
        target_layer = self.model.features.norm5

        target_layer.register_forward_hook(
            self.save_activation
        )

        target_layer.register_full_backward_hook(
            self.save_gradient
        )

    def save_activation(
        self,
        module,
        input,
        output,
    ):
        """
        Stores feature maps.
        """

        self.activations = output

    def save_gradient(
        self,
        module,
        grad_input,
        grad_output,
    ):
        """
        Stores gradients.
        """

        self.gradients = grad_output[0]

    def generate(
        self,
        image_tensor,
        target_class=None,
    ):
        """
        Generates a Grad-CAM heatmap.
        """

        self.model.zero_grad()

        output = self.model(image_tensor)

        if target_class is None:

            probabilities = torch.sigmoid(output)

            target_class = probabilities.argmax().item()

        score = output[:, target_class]

        score.backward()

        gradients = self.gradients[0]

        activations = self.activations[0]

        weights = gradients.mean(dim=(1, 2))

        cam = torch.zeros(
            activations.shape[1:],
            device=config.DEVICE,
        )

        for weight, activation in zip(
            weights,
            activations,
        ):

            cam += weight * activation

        cam = F.relu(cam)

        cam -= cam.min()

        if cam.max() != 0:

            cam /= cam.max()

        return cam.cpu().numpy()


def overlay_heatmap(
    image,
    heatmap,
    alpha=config.GRADCAM_ALPHA,
):
    """
    Overlays the Grad-CAM heatmap onto the image.
    """

    heatmap = cv2.resize(
        heatmap,
        image.size,
    )

    heatmap = np.uint8(
        255 * heatmap
    )

    heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET,
    )

    image = np.array(image)

    overlay = cv2.addWeighted(
        image,
        1 - alpha,
        heatmap,
        alpha,
        0,
    )

    return heatmap, overlay


def save_gradcam(
    heatmap,
    overlay,
    output_path=config.GRADCAM_OUTPUT_PATH,
):
    """
    Saves Grad-CAM outputs.
    """

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    heatmap_path = output_path.parent / "heatmap.png"

    overlay_path = output_path.parent / "overlay.png"

    cv2.imwrite(
        str(heatmap_path),
        heatmap,
    )

    cv2.imwrite(
        str(overlay_path),
        cv2.cvtColor(
            overlay,
            cv2.COLOR_RGB2BGR,
        ),
    )

    cv2.imwrite(
        str(output_path),
        cv2.cvtColor(
            overlay,
            cv2.COLOR_RGB2BGR,
        ),
    )

    return {
        "gradcam": output_path,
        "heatmap": heatmap_path,
        "overlay": overlay_path,
    }


def generate_gradcam(
    model,
    image_path,
):
    """
    Complete Grad-CAM pipeline.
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

    tensor = transform(image)

    tensor = tensor.unsqueeze(0)

    tensor = tensor.to(config.DEVICE)

    gradcam = GradCAM(model)

    heatmap = gradcam.generate(
        tensor,
    )

    heatmap_image, overlay = overlay_heatmap(
        image=image,
        heatmap=heatmap,
        alpha=config.GRADCAM_ALPHA,
    )

    save_paths = save_gradcam(
        heatmap_image,
        overlay,
    )

    return {
        "heatmap": heatmap,
        "overlay": overlay,
        "paths": save_paths,
    }


if __name__ == "__main__":

    print("Grad-CAM module ready.")