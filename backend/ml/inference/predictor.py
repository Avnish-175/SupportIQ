from datetime import datetime, timezone

import torch

from ml.inference.model_loader import LoadedModelBundle
from ml.inference.schemas import PredictionCandidate, TriagePrediction
from ml.preprocessing.cleaner import normalize_text
from ml.preprocessing.label_mapping import map_intent_to_department


class TicketPredictor:
    """Runs torch.inference_mode() intent prediction on a LoadedModelBundle."""

    def __init__(self, bundle: LoadedModelBundle) -> None:
        self.bundle = bundle

    @torch.inference_mode()
    def predict(
        self, subject: str, description: str, top_k: int = 3
    ) -> TriagePrediction:
        """Predict intent, confidence, top-k candidates, and suggested department."""
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        if not isinstance(subject, str) or not isinstance(description, str):
            raise ValueError("subject and description must be strings.")
        text = normalize_text(f"{subject} {description}")
        if not text:
            raise ValueError("Cannot run inference on empty ticket text.")

        if self.bundle.tokenizer is not None:
            encoded = self.bundle.tokenizer(
                text,
                truncation=True,
                max_length=self.bundle.max_length,
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"].to(self.bundle.device)
            attention_mask = encoded["attention_mask"].to(self.bundle.device)
        elif self.bundle.vocab is not None:
            ids = self.bundle.vocab.encode(text, max_length=self.bundle.max_length)
            if not ids:
                ids = [self.bundle.vocab.unk_id]
            input_ids = torch.tensor(
                [ids], dtype=torch.long, device=self.bundle.device
            )
            attention_mask = torch.ones_like(input_ids)
        else:
            raise RuntimeError("LoadedModelBundle has neither tokenizer nor vocab.")

        logits = self.bundle.model(input_ids=input_ids, attention_mask=attention_mask)
        probs = torch.softmax(logits, dim=-1).squeeze(0)

        k = min(max(1, top_k), probs.numel())
        top_probs, top_indices = torch.topk(probs, k=k)

        candidates = [
            PredictionCandidate(
                label=self.bundle.label_encoder.decode(int(idx.item())),
                confidence=float(prob.item()),
            )
            for prob, idx in zip(top_probs, top_indices)
        ]

        best = candidates[0]
        suggested_dept = map_intent_to_department(best.label)

        return TriagePrediction(
            predicted_intent=best.label,
            confidence=best.confidence,
            top_k=candidates,
            suggested_department=suggested_dept,
            model_name=self.bundle.info.model_name,
            model_version=self.bundle.info.version,
            predicted_at=datetime.now(timezone.utc),
        )
