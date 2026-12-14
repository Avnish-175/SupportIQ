import threading

from ml.inference.model_loader import LoadedModelBundle, load_model_bundle
from ml.inference.model_registry import ModelRegistry
from ml.inference.predictor import TicketPredictor
from ml.inference.schemas import ModelVersionInfo, TriagePrediction


class PredictionService:
    """Thread-safe inference service that caches the active loaded model."""

    def __init__(
        self,
        registry: ModelRegistry | None = None,
        device_preference: str = "auto",
    ) -> None:
        self.registry = registry or ModelRegistry()
        self.device_preference = device_preference
        self._lock = threading.RLock()
        self._cached_bundle: LoadedModelBundle | None = None
        self._cached_label_field: str | None = None

    def _get_predictor(self, label_field: str = "intent_label") -> TicketPredictor:
        active_info = self.registry.get_active(label_field=label_field)
        with self._lock:
            if (
                self._cached_bundle is None
                or self._cached_bundle.info.model_name != active_info.model_name
                or self._cached_bundle.info.version != active_info.version
                or self._cached_label_field != label_field
            ):
                self._cached_bundle = load_model_bundle(
                    active_info, device_preference=self.device_preference
                )
                self._cached_label_field = label_field
            return TicketPredictor(self._cached_bundle)

    def register_and_activate(self, info: ModelVersionInfo) -> ModelVersionInfo:
        with self._lock:
            self.registry.register(info)
            activated = self.registry.activate(info.model_name, info.version)
            self._cached_bundle = None
            self._cached_label_field = None
            return activated

    def predict_ticket(
        self,
        subject: str,
        description: str,
        *,
        top_k: int = 3,
        label_field: str = "intent_label",
    ) -> TriagePrediction:
        predictor = self._get_predictor(label_field=label_field)
        return predictor.predict(subject=subject, description=description, top_k=top_k)


_default_prediction_service = PredictionService()


def get_prediction_service() -> PredictionService:
    """Return the shared PredictionService instance."""
    return _default_prediction_service
