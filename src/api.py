import io
import os
import time
from contextlib import asynccontextmanager

import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

import config
from data import CLASSES, build_transforms
from model import ResidualCNN

INDEX_PATH = os.path.join(config.STATIC_DIR, "index.html")
MAX_UPLOAD_BYTES = 16 * 1024 * 1024
INPUT_SIZE = 32

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_, _EVAL_TRANSFORM = build_transforms()
_model = None

def load_model():
    if not os.path.exists(config.OUTPUT_PATH):
        print(f"[api] No weights at {config.OUTPUT_PATH}; /classify will 503.")
        return None
    start = time.perf_counter()
    model = ResidualCNN().to(_DEVICE)
    model.load_state_dict(torch.load(config.OUTPUT_PATH, map_location=_DEVICE))
    model.eval()
    elapsed_ms = (time.perf_counter() - start) * 1000
    num_params = sum(p.numel() for p in model.parameters())
    print(
        f"[api] Loaded weights from {config.OUTPUT_PATH} onto {_DEVICE} "
        f"in {elapsed_ms:.0f} ms ({num_params:,} parameters)."
    )
    return model

@asynccontextmanager
async def lifespan(app):
    global _model
    _model = load_model()
    yield

app = FastAPI(title="CIFAR-10 Classifier", lifespan=lifespan)

def preprocess(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # The frontend already downscales its crop to INPUT_SIZE, so skip the work
    # when the upload arrives at model resolution. Anything else (direct API
    # calls, larger images) still gets center-cropped and resized here.
    if image.size != (INPUT_SIZE, INPUT_SIZE):
        # Center-crop to a square in case the upload is not exactly 1:1.
        width, height = image.size
        side = min(width, height)
        left = (width - side) // 2
        top = (height - side) // 2
        image = image.crop((left, top, left + side, top + side))
        image = image.resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.LANCZOS)

    tensor = _EVAL_TRANSFORM(image)
    return tensor.unsqueeze(0).to(_DEVICE)

@torch.no_grad()
def classify(image_bytes):
    start = time.perf_counter()
    logits = _model(preprocess(image_bytes))
    probabilities = F.softmax(logits, dim=1)[0].tolist()
    predictions = [
        {"label": CLASSES[i], "index": i, "probability": p}
        for i, p in enumerate(probabilities)
    ]
    predictions.sort(key=lambda item: item["probability"], reverse=True)
    elapsed_ms = (time.perf_counter() - start) * 1000
    print(f"[api] Classified as '{predictions[0]['label']}' in {elapsed_ms:.1f} ms.")
    return {
        "top": predictions[0]["label"],
        "took_ms": round(elapsed_ms, 1),
        "predictions": predictions,
    }

@app.get("/")
def index():
    return FileResponse(INDEX_PATH, media_type="text/html")

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": _model is not None,
        "device": str(_DEVICE),
        "classes": list(CLASSES),
    }

@app.post("/classify")
async def classify_route(file: UploadFile = File(...)):
    if _model is None:
        raise HTTPException(503, "Model not loaded. Train it first (src/train.py).")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(400, "Empty request body.")
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image too large.")

    try:
        return classify(image_bytes)
    except Exception as exc:
        raise HTTPException(400, f"Could not classify image: {exc}")


app.mount("/static", StaticFiles(directory=config.STATIC_DIR), name="static")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.environ.get("API_HOST", "127.0.0.1"),
                port=int(os.environ.get("API_PORT", "8000")))
