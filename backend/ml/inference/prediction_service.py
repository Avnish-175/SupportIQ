import threading

from ml.inference.model_loader import LoadedModelBundle, load_model_bundle
from ml.inference.model_registry import ModelRegistry
from ml.inference.predictor import TicketPredictor
from ml.inference.schemas import ModelVersionInfo, TriagePrediction


class PredictionService:
    """Thread-safe inference service that caches loaded models by (task, name, version)."""

    def __init__(
        self,
        registry: ModelRegistry | None = None,
        device_preference: str = "auto",
    ) -> None:
        self.registry = registry or ModelRegistry()
        self.device_preference = device_preference
        self._lock = threading.RLock()
        self._cache: dict[str, LoadedModelBundle] = {}

    def invalidate_cache(self, label_field: str | None = None) -> None:
        with self._lock:
            if label_field is None:
                self._cache.clear()
            else:
                self._cache.pop(label_field, None)

    def predict_with_version(
        self,
        info: ModelVersionInfo,
        subject: str,
        description: str,
        *,
        top_k: int = 3,
    ) -> TriagePrediction:
        """Predict using a specific ModelVersionInfo, caching by (label_field, name, version)."""
        with self._lock:
            cached = self._cache.get(info.label_field)
            if (
                cached is None
                or cached.info.model_name != info.model_name
                or cached.info.version != info.version
            ):
                cached = load_model_bundle(
                    info, device_preference=self.device_preference
                )
                self._cache[info.label_field] = cached
            predictor = TicketPredictor(cached)

        return predictor.predict(subject=subject, description=description, top_k=top_k)

    def predict_ticket(
        self,
        subject: str,
        description: str,
        *,
        top_k: int = 3,
        label_field: str = "intent_label",
    ) -> TriagePrediction:
        active_info = self.registry.get_active(label_field=label_field)
        return self.predict_with_version(
            active_info, subject=subject, description=description, top_k=top_k
        )


_default_prediction_service = PredictionService()


def get_prediction_service() -> PredictionService:
    """Return the shared PredictionService instance."""
    return _default_prediction_service
