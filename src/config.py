"""
==========================================================
AURA Configuration File
==========================================================

Central configuration file for the AURA project.

Author: Parvathy Sabeesh
==========================================================
"""

from pathlib import Path
import torch

# ==================================================
# Project Information
# ==================================================

PROJECT_NAME = "AURA"
VERSION = "1.0.0"
AUTHOR = "Parvathy Sabeesh"

# ==================================================
# Project Paths
# ==================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

# ---------------- Data ----------------

DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Demo image

SAMPLE_IMAGE_NAME = "sample_xray.png"
SAMPLE_IMAGE_PATH = DATA_DIR / SAMPLE_IMAGE_NAME

# ---------------- Models ----------------

MODEL_DIR = ROOT_DIR / "models"
CHECKPOINT_DIR = MODEL_DIR / "checkpoints"

BEST_MODEL_NAME = "best_model.pth"
BEST_MODEL_PATH = MODEL_DIR / BEST_MODEL_NAME

# ---------------- Outputs ----------------

OUTPUT_DIR = ROOT_DIR / "outputs"

FIGURE_DIR = OUTPUT_DIR / "figures"
GRADCAM_DIR = FIGURE_DIR / "gradcam"

METRICS_DIR = OUTPUT_DIR / "metrics"

LOG_DIR = OUTPUT_DIR / "logs"

LOG_FILE = LOG_DIR / "aura.log"

REPORT_PATH = OUTPUT_DIR / "report.txt"

PREDICTION_JSON_PATH = OUTPUT_DIR / "prediction.json"

GRADCAM_OUTPUT_PATH = GRADCAM_DIR / "gradcam.png"

LOG_FILE = LOG_DIR / "aura.log"

# ---------------- Reports ----------------

REPORT_DIR = ROOT_DIR / "reports"

EXPERIMENT_DIR = ROOT_DIR / "experiments"

# ==================================================
# Dataset
# ==================================================

DATASET_NAME = "StanfordAIMI/CheXpert-v1.0-512"

CLASS_NAMES = [

    "No Finding",
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",

]

NUM_CLASSES = len(CLASS_NAMES)

# ==================================================
# Image Settings
# ==================================================

IMAGE_SIZE = 512

IMAGE_CHANNELS = 3

# ==================================================
# Training Settings
# ==================================================

BATCH_SIZE = 8

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-5

EPOCHS = 5

NUM_WORKERS = 2

PIN_MEMORY = True

SHUFFLE_TRAIN = True

SHUFFLE_VALIDATION = False

# ==================================================
# Prediction Settings
# ==================================================

PREDICTION_THRESHOLD = 0.50

TOP_K_PREDICTIONS = 5

# ==================================================
# Model Settings
# ==================================================

MODEL_NAME = "DenseNet121"

PRETRAINED = True

# ==================================================
# Grad-CAM Settings
# ==================================================

GRADCAM_ALPHA = 0.40

SAVE_GRADCAM = True

# ==================================================
# Logging
# ==================================================

SAVE_CHECKPOINTS = True

SAVE_REPORT = True

SAVE_JSON = True

SAVE_METRICS = True

# ==================================================
# Randomness
# ==================================================

RANDOM_SEED = 42

# ==================================================
# Device Selection
# ==================================================

if torch.backends.mps.is_available():
    DEVICE = "mps"

elif torch.cuda.is_available():
    DEVICE = "cuda"

else:
    DEVICE = "cpu"

LOG_FILE = LOG_DIR / "aura.log"