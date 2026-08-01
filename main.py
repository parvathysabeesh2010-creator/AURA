"""
==========================================================
AURA Main Runner
==========================================================

Runs the complete AURA pipeline.

Author: Parvathy Sabeesh
==========================================================
"""

import json
from pathlib import Path

from src import config
from src.logger import setup_logger
from src.predict import (
    load_prediction_model,
    predict_image,
)
from src.report import generate_report
from src.gradcam import generate_gradcam
from src.utils import (
    create_directories,
    print_header,
    print_logo,
)


# ==========================================================
# Save Prediction JSON
# ==========================================================

def save_prediction_json(
    predictions,
    output_path=config.PREDICTION_JSON_PATH,
):
    """
    Saves predictions to a JSON file.
    """

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    data = {
        "project": config.PROJECT_NAME,
        "version": config.VERSION,
        "author": config.AUTHOR,
        "model": config.MODEL_NAME,
        "threshold": config.PREDICTION_THRESHOLD,
        "predictions": predictions,
    }

    with open(output_path, "w") as file:
        json.dump(
            data,
            file,
            indent=4,
        )

    return output_path


# ==========================================================
# Save Clinical Report
# ==========================================================

def save_report(
    report,
    output_path=config.REPORT_PATH,
):
    """
    Saves the generated report.
    """

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(output_path, "w") as file:
        file.write(report)

    return output_path


# ==========================================================
# Main Pipeline
# ==========================================================

def main():

    # ----------------------------------------
    # Initialisation
    # ----------------------------------------

    logger = setup_logger()

    print_logo()
    print_header(config.PROJECT_NAME)

    create_directories()

    model_path = config.BEST_MODEL_PATH
    image_path = config.SAMPLE_IMAGE_PATH

    logger.info("Initializing AURA...")
    logger.info("Loading DenseNet121 model...")

    # ----------------------------------------
    # Load model
    # ----------------------------------------

    try:

        model = load_prediction_model(
            model_path,
        )

    except FileNotFoundError:

        logger.error("Model not found.")

        print()
        print("=" * 60)
        print("MODEL NOT FOUND".center(60))
        print("=" * 60)
        print()

        print("No trained model was found.")
        print("Please train AURA before running predictions.")
        print()
        print(f"Expected location:\n{model_path}")

        return

    logger.info("✓ Model loaded")

    # ----------------------------------------
    # Check image exists
    # ----------------------------------------

    image_path = Path(image_path)

    if not image_path.exists():

        logger.error("Sample image not found.")

        print()
        print("=" * 60)
        print("IMAGE NOT FOUND".center(60))
        print("=" * 60)
        print()

        print("No sample X-ray image was found.")
        print()
        print(f"Expected location:\n{image_path}")

        return

    print()

    # ----------------------------------------
    # Prediction
    # ----------------------------------------

    logger.info("Running diagnostic inference...")

    probabilities, predictions = predict_image(
        model,
        image_path,
    )

    logger.info("✓ Prediction complete")

    print()

    # ----------------------------------------
    # Report
    # ----------------------------------------

    logger.info("Generating clinical report...")

    report = generate_report(
        probabilities,
    )

    report_path = save_report(report)

    logger.info(
        f"Report saved to {report_path}"
    )

    print(f"✓ Report saved to\n{report_path}")

    print()

    # ----------------------------------------
    # JSON Export
    # ----------------------------------------

    logger.info("Saving prediction JSON...")

    json_path = save_prediction_json(
        predictions,
    )

    logger.info(
        f"JSON saved to {json_path}"
    )

    print(f"✓ JSON saved to\n{json_path}")

    print()

    # ----------------------------------------
    # Grad-CAM
    # ----------------------------------------

    logger.info("Generating Grad-CAM...")

    gradcam_results = generate_gradcam(
        model,
        image_path,
    )

    logger.info("✓ Grad-CAM generated")

    print()

    print("Saved Images")
    print("-" * 60)

    print(
        f"Grad-CAM : {gradcam_results['paths']['gradcam']}"
    )

    print(
        f"Heatmap  : {gradcam_results['paths']['heatmap']}"
    )

    print(
        f"Overlay  : {gradcam_results['paths']['overlay']}"
    )

    # ----------------------------------------
    # Finish
    # ----------------------------------------

    logger.info("Pipeline completed successfully.")

    print()
    print("=" * 60)
    print("✓ ANALYSIS COMPLETE".center(60))
    print("=" * 60)
    print()

    print("Thank you for using AURA.")
    print("AI Unified Radiology Assistant")


if __name__ == "__main__":
    main()

