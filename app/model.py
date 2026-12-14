import json
import logging
import os
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)

MAX_LENGTH = int(os.getenv("MAX_LENGTH", "128"))


class Classifier:
    def __init__(self, model_path: str | None = None, label_path: str | None = None):
        self.base_dir = Path(__file__).parent.parent
        resolved_model = (
            model_path
            or os.getenv("MODEL_PATH")
            or str(self.base_dir / "models/distilbert_finetuned")
        )
        resolved_label = (
            label_path
            or os.getenv("LABEL_PATH")
            or str(self.base_dir / "models/label_map.json")
        )

        if not os.path.isdir(resolved_model):
            raise FileNotFoundError(f"Model not found: {resolved_model}")
        if not os.path.isfile(resolved_label):
            raise FileNotFoundError(f"Label map not found: {resolved_label}")

        logger.info(f"Loading model from {resolved_model}")
        self.tokenizer = AutoTokenizer.from_pretrained(resolved_model)
        self.model = AutoModelForSequenceClassification.from_pretrained(resolved_model)

        with open(resolved_label, encoding="utf-8") as f:
            label_map = json.load(f)

        if sorted(label_map.values()) != list(range(len(label_map))):
            raise ValueError(
                f"Label indices in {resolved_label} must be contiguous 0..{len(label_map) - 1}"
            )

        if self.model.config.num_labels != len(label_map):
            raise ValueError(
                f"Model num_labels ({self.model.config.num_labels}) does not match "
                f"label_map size ({len(label_map)})"
            )

        self.labels: list[str] = [""] * len(label_map)
        for intent, idx in label_map.items():
            self.labels[idx] = intent

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

        self._ready_cache: bool | None = None
        logger.info(
            f"Model loaded. Device: {self.device}, "
            f"Intents: {len(self.labels)}, Max length: {MAX_LENGTH}"
        )

    def predict(self, text: str) -> tuple[str, float]:
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty")

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_LENGTH,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        confidence, predicted_class = torch.max(probs, dim=-1)

        intent = self.labels[predicted_class.item()]
        return intent, confidence.item()

    def predict_batch(self, texts: list[str]) -> list[tuple[str, float]]:
        if not texts or any(not t or not t.strip() for t in texts):
            raise ValueError("Input texts cannot be empty")

        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=MAX_LENGTH,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        confidences, predicted_classes = torch.max(probs, dim=-1)

        return [
            (self.labels[pc.item()], c.item())
            for pc, c in zip(predicted_classes, confidences)
        ]

    def is_ready(self) -> bool:
        if self._ready_cache is None:
            try:
                self.predict("test")
                self._ready_cache = True
            except Exception:
                self._ready_cache = False
        return self._ready_cache
