"""Central configuration for paths, seeds, image sizing, and labels."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_ARCHIVE_DIR = DATA_DIR / "raw"
DATASET_DIR = DATA_DIR / "rps"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
BEST_MODEL_PATH = ARTIFACTS_DIR / "best_model.joblib"

CLASSES = ("rock", "paper", "scissors")
SAMPLES_PER_CLASS = 100
TEST_SIZE = 0.2
RANDOM_SEED = 42

RAW_IMAGE_SIZE = (32, 32)
OPENCV_IMAGE_SIZE = (128, 128)

DATASET_URL = "https://storage.googleapis.com/download.tensorflow.org/data/rps-test-set.zip"
DATASET_ARCHIVE_NAME = "rps-test-set.zip"
