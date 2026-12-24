"""Constantes communes aux trois membres."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

RANDOM_STATE = 42
TEST_SIZE = 0.20
TRAIN_SAMPLES = 219_523
PCA_COMPONENTS = 11
CV_FOLDS = 3

TARGET = "Label"
VARIANTS = ("nopca", "pca")
SCORING = {"binary": "f1", "multiclass": "f1_macro"}
