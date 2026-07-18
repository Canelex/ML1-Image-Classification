# CIFAR-10 Image Classification — ResidualCNN

A compact ResNet-style CNN that classifies CIFAR-10 images (32×32 RGB) into 10
classes: `airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck`.

## Project layout

```
ImageClassification/
├── data/
│   ├── train.parquet      # 50,000 labeled training images
│   └── test.parquet       # 10,000 labeled test images
├── src/
│   ├── model.py           # ResidualBlock + ResidualCNN
│   ├── data.py            # dataset, transforms, and DataLoaders
│   ├── config.py          # all training hyperparameters / paths
│   ├── train.py           # training loop entry point
│   └── ...
└── notebooks/             # exploration + the reference "best CNN" notebook
```

Each parquet row holds a PNG-encoded image (`img.bytes`) and an integer `label`.
`data.py` splits `train.parquet` 80/20 into train/validation sets (reproducible
seed) and uses `test.parquet` for the final evaluation.

## Setup

The repo ships with a virtual environment in `.venv/` that already has PyTorch
(CUDA build), torchvision, pandas, pyarrow, and Pillow installed. Activate it:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Git Bash / Linux / macOS
source .venv/Scripts/activate     # or .venv/bin/activate on Linux/macOS
```

If you need to recreate the environment, install the core dependencies:

```bash
pip install torch torchvision pandas pyarrow pillow
```

## Start training

From the project root, run:

```bash
python src/train.py
```

This will:

1. Build a fresh `ResidualCNN`.
2. Load the parquet data and construct the train/val/test loaders (with
   augmentation applied only to the training set).
3. Train with Adam + `ReduceLROnPlateau`, evaluating on the validation set each
   epoch and printing per-epoch loss / accuracy / learning rate.
4. Early-stop when validation accuracy plateaus, restore the best epoch's
   weights, and save them to `best_model.pt`.
5. Report final test-set loss and accuracy.

Training uses the GPU automatically when CUDA is available, otherwise the CPU.
With the default recipe this reaches roughly **93% test accuracy**.

### Configuration

There are no command-line flags. All hyperparameters, paths, and the data
location live in **`src/config.py`** — edit that file to change them, then rerun
`python src/train.py`. The main settings:

| Setting                   | Default         | Description                                |
| ------------------------- | --------------- | ------------------------------------------ |
| `EPOCHS`                  | `100`           | Maximum training epochs                    |
| `BATCH_SIZE`              | `64`            | Images per batch                           |
| `LEARNING_RATE`           | `1e-3`          | Initial learning rate                      |
| `WEIGHT_DECAY`            | `1e-4`          | Adam weight decay                          |
| `VAL_SPLIT`               | `0.2`           | Fraction of training data held out for val |
| `EARLY_STOPPING_PATIENCE` | `10`            | Early-stopping patience (epochs)           |
| `NUM_WORKERS`             | `0`             | DataLoader worker processes                |
| `DATA_DIR`                | `./data`        | Directory with the parquet files           |
| `OUTPUT_PATH`             | `best_model.pt` | Path to save the best model weights        |
| `SEED`                    | `42`            | Random seed (weights + train/val split)    |

`config.py` also exposes the LR-schedule knobs (`LR_FACTOR`, `LR_PATIENCE`,
`MIN_LR`) and the early-stopping threshold (`MIN_IMPROVEMENT`).

> **Note (Windows):** keep `NUM_WORKERS = 0` (the default). Multi-process data
> loading on Windows requires the `if __name__ == "__main__"` guard, which
> `train.py` has, so you *can* raise it — but 0 is the safe default.

## Serving the model (API + web UI)

![Web UI screenshot](static/ui-screenshot.png)

`src/api.py` is a small FastAPI app that hosts the frontend and two routes:

| Route            | Method | Description                                                        |
| ---------------- | ------ | ------------------------------------------------------------------ |
| `/`              | GET    | Serves the single-page frontend (`src/static/index.html`)          |
| `/health`        | GET    | Service status, whether weights are loaded, device, and class list |
| `/classify`      | POST   | Multipart `file` upload → softmax distribution over the 10 classes  |

`/classify` center-crops the upload to a square, downscales to 32×32, and runs
the model, returning the sorted class distribution plus `took_ms`. On startup
the server logs the weight-load time and parameter count; each request logs its
inference time. It loads weights from `config.OUTPUT_PATH`; run `src/train.py`
first, or `/classify` returns `503`.

Install the serving dependencies and run it:

```bash
pip install fastapi "uvicorn[standard]" python-multipart
python src/api.py                     # or: uvicorn src.api:app --reload
```

Then open http://127.0.0.1:8000/. The frontend lets you upload, drag-drop, or
paste (Ctrl/⌘+V) an image, crop it to 1:1, and view the predicted distribution.
`API_HOST` / `API_PORT` environment variables override the bind address.

## Loading a trained model

```python
import torch
from src.model import ResidualCNN

model = ResidualCNN()
model.load_state_dict(torch.load("best_model.pt"))
model.eval()
```
