from typing import Any, Sequence

import torch


def get_device(preference: str = "auto") -> torch.device:
    """Select CUDA when available and requested, otherwise fall back to CPU."""
    pref = preference.strip().lower()
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but no CUDA device is available.")
        return torch.device("cuda")
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise ValueError(f"Unsupported device preference: {preference!r}")


def to_tensor(
    data: Any,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Convert Python sequences or tensors into a PyTorch tensor with safe dtype/device."""
    if isinstance(data, torch.Tensor):
        tensor = data.clone() if dtype is None else data.to(dtype=dtype)
    else:
        tensor = torch.tensor(data, dtype=dtype)
    if device is not None:
        tensor = tensor.to(device=device)
    return tensor


def validate_tensor_shape(
    tensor: torch.Tensor,
    *,
    expected_ndim: int | None = None,
    expected_shape: Sequence[int | None] | None = None,
    name: str = "tensor",
) -> None:
    """Validate tensor rank and/or dimension sizes (None acts as a wildcard)."""
    if expected_ndim is not None and tensor.ndim != expected_ndim:
        raise ValueError(
            f"{name} expected {expected_ndim}D tensor, got {tensor.ndim}D with shape {tuple(tensor.shape)}."
        )
    if expected_shape is not None:
        if len(expected_shape) != tensor.ndim:
            raise ValueError(
                f"{name} expected shape length {len(expected_shape)}, got {tuple(tensor.shape)}."
            )
        for idx, (actual, expected) in enumerate(zip(tensor.shape, expected_shape)):
            if expected is not None and actual != expected:
                raise ValueError(
                    f"{name} dimension {idx} expected {expected}, got {actual} (shape={tuple(tensor.shape)})."
                )


def safe_reshape(tensor: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
    """Reshape a tensor safely using reshape() to handle non-contiguous views."""
    return tensor.reshape(*shape)


def batch_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Perform batched matrix multiplication with rank and dtype checks."""
    if a.ndim < 2 or b.ndim < 2:
        raise ValueError(
            f"batch_matmul requires >=2D tensors, got {a.ndim}D and {b.ndim}D."
        )
    if a.shape[-1] != b.shape[-2]:
        raise ValueError(
            f"Incompatible inner dimensions for matmul: {tuple(a.shape)} and {tuple(b.shape)}."
        )
    if a.dtype != b.dtype:
        b = b.to(dtype=a.dtype)
    return torch.matmul(a, b)


def create_padding_mask(
    token_ids: torch.Tensor, pad_token_id: int = 0
) -> torch.Tensor:
    """Create a boolean attention mask (1 for real tokens, 0 for padding)."""
    validate_tensor_shape(token_ids, expected_ndim=2, name="token_ids")
    return (token_ids != pad_token_id).long()
