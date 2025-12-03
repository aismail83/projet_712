"""
Configuration du projet IFT712
"""
import os
from pathlib import Path

# Chemins des répertoires
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Paramètres des données
RANDOM_STATE = 42
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.2

# Paramètres de validation croisée
CV_FOLDS = 5
SCORING_METRIC = "accuracy"

# Chemins des fichiers
KAGGLE_DATASET = "leaf-classification"
TRAIN_DATA_FILE = "train.csv"
TEST_DATA_FILE = "test.csv"

# Configuration du logging
LOGGING_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "standard": {
            "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        }
    },
    "handlers": {
        "default": {
            "level": "INFO",
            "formatter": "standard",
            "class": "logging.StreamHandler",
        }
    },
    "loggers": {
        "": {
            "handlers": ["default"],
            "level": "INFO",
            "propagate": True
        }
    }
}