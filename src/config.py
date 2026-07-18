import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
STATIC_DIR = os.path.join(PROJECT_ROOT, "static")
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")
VAL_SPLIT = 0.2
BATCH_SIZE = 64
NUM_WORKERS = 0          # keep 0 on Windows unless the entry point is guarded
SEED = 42

EPOCHS = 100
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

LR_FACTOR = 0.5
LR_PATIENCE = 3
MIN_LR = 1e-6

EARLY_STOPPING_PATIENCE = 10
MIN_IMPROVEMENT = 0.001

OUTPUT_PATH = os.path.join(ARTIFACTS_DIR, "cnn_model.pth")
