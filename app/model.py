import threading
from collections import deque
from typing import Deque, List

import numpy as np
import torch
from PIL import Image
from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor

MODEL_ID = "MCG-NJU/videomae-base-finetuned-kinetics"
NUM_FRAMES = 16


class ActionRecognizer:
    def __init__(self, model_id: str = MODEL_ID):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = VideoMAEImageProcessor.from_pretrained(model_id)
        self.model = VideoMAEForVideoClassification.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()
        self.frames: Deque[Image.Image] = deque(maxlen=NUM_FRAMES)
        self.lock = threading.Lock()

    @property
    def labels(self):
        return self.model.config.id2label

    def reset(self) -> None:
        with self.lock:
            self.frames.clear()

    def _sample_indices(self, n: int, target: int) -> np.ndarray:
        if n <= 0:
            return np.array([], dtype=int)
        # Uniformly sample target indices across available frames (with repetition if needed).
        return np.linspace(0, n - 1, num=target).astype(int)

    def add_frame(self, image: Image.Image) -> int:
        # Expect RGB PIL image.
        with self.lock:
            self.frames.append(image.convert("RGB"))
            return len(self.frames)

    def predict(self, top_k: int = 5) -> dict:
        with self.lock:
            if len(self.frames) == 0:
                return {"ready": False, "reason": "no frames received", "buffer": 0, "needed": NUM_FRAMES}
            frames = list(self.frames)

        n = len(frames)
        indices = self._sample_indices(n, NUM_FRAMES)
        sampled: List[Image.Image] = [frames[i] for i in indices]

        # VideoMAE processor expects a list of frames (video).
        inputs = self.processor(list(sampled), return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0]

        top_k = max(1, min(top_k, probs.shape[0]))
        scores, ids = torch.topk(probs, k=top_k)
        predictions = []
        for score, idx in zip(scores.tolist(), ids.tolist()):
            label = self.model.config.id2label.get(idx, self.model.config.id2label.get(str(idx), str(idx)))
            predictions.append({"label": label, "score": float(score)})

        top = predictions[0]
        return {
            "ready": n >= NUM_FRAMES,
            "buffer": n,
            "needed": NUM_FRAMES,
            "label": top["label"],
            "score": top["score"],
            "top": predictions,
            "device": self.device,
        }
