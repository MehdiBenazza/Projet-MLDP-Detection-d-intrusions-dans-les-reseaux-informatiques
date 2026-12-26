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

QUASI_CONSTANT = 0.99   # part maximale d'une même valeur dans une colonne
CORR_THRESHOLD = 0.95   # au-delà, deux variables sont jugées redondantes
SKEW_THRESHOLD = 1.0    # au-delà, log1p est appliqué
