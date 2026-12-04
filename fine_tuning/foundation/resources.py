"""FD resource location: where the package, the repository and the committed datasets live."""
import os

PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../fine_tuning
REPO_DIR = os.path.dirname(PACKAGE_DIR)
DATASET_DIR = os.path.join(PACKAGE_DIR, "dataset")
TRAIN_SET_DIR = os.path.join(PACKAGE_DIR, "ft-training_set")
