import io
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from .model import ActionRecognizer, MODEL_ID

app = FastAPI(title="Human Action Recognition", version="0.1.0")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

recognizer: ActionRecognizer | None = None


@app.on_event("startup")
def load_model() -> None:
    global recognizer
    # Load once at startup so the first request is responsive.
    recognizer = ActionRecognizer(MODEL_ID)


def get_recognizer() -> ActionRecognizer:
    if recognizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    return recognizer


@app.get("/api/health")
def health():
    r = get_recognizer()
    return {"status": "ok", "model": MODEL_ID, "device": r.device, "num_labels": len(r.labels)}


@app.post("/api/reset")
def reset():
    r = get_recognizer()
    r.reset()
    return {"status": "ok"}


@app.post("/api/predict")
async def predict(frame: UploadFile = File(...), top_k: int = 5):
    r = get_recognizer()
    if not frame.content_type or not frame.content_type.startswith("image/"):
        # Some browsers may omit content_type; fall back to attempting decode.
        if not frame.filename:
            raise HTTPException(status_code=400, detail="Upload an image frame (jpeg/png)")
    data = await frame.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty frame")
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}") from e

    r.add_frame(image)
    return r.predict(top_k=top_k)


# Serve frontend
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))
