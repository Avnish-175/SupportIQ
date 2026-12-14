import threading
from dataclasses import replace
from datetime import datetime, timezone

from ml.inference.model_loader import validate_artifacts_exist
from ml.inference.schemas import ModelUnavailableError, ModelVersionInfo


class ModelRegistry:
    """Thread-safe registry ensuring at most one active model per prediction task."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._versions: dict[tuple[str, str], ModelVersionInfo] = {}

    def register(self, info: ModelVersionInfo) -> ModelVersionInfo:
        with self._lock:
            key = (info.model_name, info.version)
            existing = self._versions.get(key)
            if existing is not None and existing.is_active:
                raise ModelUnavailableError(
                    "An active model version cannot be overwritten; register a new version."
                )
            stored = replace(
                info,
                is_active=False,
                created_at=info.created_at or datetime.now(timezone.utc),
            )
            self._versions[key] = stored
            return stored

    def activate(self, model_name: str, version: str) -> ModelVersionInfo:
        """Validate local artifacts and activate a single model version for its task."""
        with self._lock:
            key = (model_name, version)
            if key not in self._versions:
                raise ModelUnavailableError(
                    f"Model {model_name}:{version} is not registered."
                )
            target = self._versions[key]
            # Validate before deactivating the current version so a bad candidate
            # can never leave the prediction task without its previous active model.
            validate_artifacts_exist(target)

            for k, existing in list(self._versions.items()):
                if existing.label_field == target.label_field and existing.is_active:
                    self._versions[k] = replace(existing, is_active=False)

            activated = replace(target, is_active=True)
            self._versions[key] = activated
            return activated

    def get_active(self, label_field: str = "intent_label") -> ModelVersionInfo:
        with self._lock:
            for info in self._versions.values():
                if info.label_field == label_field and info.is_active:
                    return info
            raise ModelUnavailableError(
                f"No active model registered for task {label_field!r}."
            )
