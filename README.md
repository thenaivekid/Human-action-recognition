# Human Action Recognition

A web app for real-time human action recognition from a live webcam feed using [`MCG-NJU/videomae-base-finetuned-kinetics`](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics) (VideoMAE, fine-tuned on Kinetics-400).

The browser captures webcam frames, sends them to a FastAPI backend, and the model classifies the action from a rolling buffer of recent frames.
This is the publicly available version of the code repo that does not include the finetuned model on custom dataset.

## Features

- Live webcam action recognition
- Real-time top predictions with confidence scores
- FastAPI backend with a simple prediction API


## Project structure

```text
.
├── app/
│   ├── main.py          # FastAPI app + API routes
│   ├── model.py         # VideoMAE model wrapper + frame buffer
│   └── static/
│       ├── index.html   # Frontend UI
│       ├── styles.css
│       └── app.js
├── pyproject.toml       # project metadata / dependencies (uv)
├── requirements.txt     # pip fallback
└── README.md
```

## Requirements

- Python 3.10+
- [uv](https://docs.astral.sh/uv/)
- A webcam
- Internet access on first run (to download model weights from Hugging Face)

## Setup (uv)

From the repo root:

```bash
# create venv
uv venv

# install dependencies
uv sync
```

## Run

```bash
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open http://localhost:8000, click **Start camera**, and allow camera permission.

## API

- `GET /api/health` — model/status info
- `POST /api/reset` — clear the frame buffer
- `POST /api/predict?top_k=5` — multipart form field `frame` (image); returns predictions

Example:

```bash
curl -X POST "http://localhost:8000/api/predict?top_k=5" \
  -F "frame=@frame.jpg"
```

## Notes

- First run downloads model weights (can take a minute).
- CPU works, but inference is faster on CUDA (used automatically when available).
- For best results: keep your upper body in frame and perform an action for ~2 seconds.

## Model

- Model: `MCG-NJU/videomae-base-finetuned-kinetics`
- Task: video classification (Kinetics-400)
- Input: 16 sampled frames
