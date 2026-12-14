from dataclasses import dataclass
import math

import torch
import torch.nn as nn

from ml.models.attention import scaled_dot_product_attention
from ml.models.embeddings import TokenEmbeddingWithPosition


def _validate_dropout(dropout: float) -> None:
    if not math.isfinite(dropout) or not 0.0 <= dropout < 1.0:
        raise ValueError("dropout must be a finite value in the range [0, 1).")


@dataclass(frozen=True)
class TransformerConfig:
    """Configuration for SupportIQTransformerClassifier (8 GB RAM / RTX 2050 defaults)."""

    vocab_size: int
    num_classes: int
    d_model: int = 128
    num_heads: int = 4
    num_layers: int = 2
    d_ff: int = 256
    max_len: int = 128
    pad_token_id: int = 0
    dropout: float = 0.1
    learning_rate: float = 3e-4

    def __post_init__(self) -> None:
        positive_fields = {
            "vocab_size": self.vocab_size,
            "num_classes": self.num_classes,
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
            "d_ff": self.d_ff,
            "max_len": self.max_len,
        }
        for name, value in positive_fields.items():
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if self.num_classes < 2:
            raise ValueError("num_classes must be at least 2 for classification.")
        if self.d_model % self.num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads.")
        if type(self.pad_token_id) is not int or not 0 <= self.pad_token_id < self.vocab_size:
            raise ValueError("pad_token_id must be an index within the vocabulary.")
        _validate_dropout(self.dropout)
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be a finite positive value.")


class MultiHeadSelfAttention(nn.Module):
    """Multi-Head Self-Attention implemented from scratch using scaled_dot_product_attention."""

    def __init__(
        self, d_model: int, num_heads: int, dropout: float = 0.1
    ) -> None:
        super().__init__()
        if type(d_model) is not int or d_model <= 0:
            raise ValueError("d_model must be a positive integer.")
        if type(num_heads) is not int or num_heads <= 0:
            raise ValueError("num_heads must be a positive integer.")
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads.")
        _validate_dropout(dropout)

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(p=dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        return x.reshape(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

    def _combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, seq_len, _ = x.shape
        return x.transpose(1, 2).contiguous().reshape(batch_size, seq_len, self.d_model)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute multi-head self-attention for input (B, L, d_model)."""
        if x.ndim != 3 or x.size(-1) != self.d_model:
            raise ValueError(f"x must have shape (batch, sequence, {self.d_model}).")
        if x.size(0) == 0 or x.size(1) == 0:
            raise ValueError("Attention input batch and sequence dimensions must be non-empty.")
        if mask is not None:
            if mask.ndim != 2 or tuple(mask.shape) != tuple(x.shape[:2]):
                raise ValueError("mask must have shape (batch, sequence_length).")
            if mask.device != x.device:
                raise ValueError("mask and attention input must be on the same device.")
            if not torch.all((mask == 0) | (mask == 1)):
                raise ValueError("mask must contain only 0 (padding) and 1 (valid) values.")

        q = self._split_heads(self.q_proj(x))  # (B, H, L, d_k)
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))

        expanded_mask = mask.unsqueeze(1) if mask is not None else None
        context, attn_weights = scaled_dot_product_attention(
            query=q,
            key=k,
            value=v,
            mask=expanded_mask,
            dropout=self.attn_dropout,
        )
        output = self.out_proj(self._combine_heads(context))
        return output, attn_weights


class PositionWiseFeedForward(nn.Module):
    """Position-wise two-layer feed-forward network with GELU activation."""

    def __init__(
        self, d_model: int, d_ff: int, dropout: float = 0.1
    ) -> None:
        super().__init__()
        if type(d_model) is not int or d_model <= 0:
            raise ValueError("d_model must be a positive integer.")
        if type(d_ff) is not int or d_ff <= 0:
            raise ValueError("d_ff must be a positive integer.")
        _validate_dropout(dropout)
        self.linear1 = nn.Linear(d_model, d_ff)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(p=dropout)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(self.activation(self.linear1(x))))


class TransformerEncoderLayer(nn.Module):
    """Post-LN Transformer encoder layer with residual connections."""

    def __init__(
        self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.self_attn = MultiHeadSelfAttention(
            d_model=d_model, num_heads=num_heads, dropout=dropout
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(p=dropout)

        self.ffn = PositionWiseFeedForward(
            d_model=d_model, d_ff=d_ff, dropout=dropout
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(p=dropout)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        attn_out, _ = self.self_attn(x, mask=mask)
        x = self.norm1(x + self.dropout1(attn_out))
        ffn_out = self.ffn(x)
        return self.norm2(x + self.dropout2(ffn_out))


class TransformerEncoder(nn.Module):
    """Configurable stack of TransformerEncoderLayer blocks."""

    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if type(num_layers) is not int or num_layers <= 0:
            raise ValueError("num_layers must be a positive integer.")
        self.layers = nn.ModuleList(
            [
                TransformerEncoderLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, mask=mask)
        return x


class SupportIQTransformerClassifier(nn.Module):
    """Custom Transformer encoder classifier for SupportIQ ticket intent/department."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = TokenEmbeddingWithPosition(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            pad_token_id=config.pad_token_id,
            max_len=config.max_len,
            dropout=config.dropout,
        )
        self.encoder = TransformerEncoder(
            num_layers=config.num_layers,
            d_model=config.d_model,
            num_heads=config.num_heads,
            d_ff=config.d_ff,
            dropout=config.dropout,
        )
        self.dropout = nn.Dropout(p=config.dropout)
        self.classifier = nn.Linear(config.d_model, config.num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.padding_idx is not None:
                    with torch.no_grad():
                        module.weight[module.padding_idx].zero_()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return classification logits of shape (B, num_classes)."""
        if input_ids.ndim != 2 or input_ids.size(0) == 0 or input_ids.size(1) == 0:
            raise ValueError("input_ids must have non-empty shape (batch, sequence_length).")
        if input_ids.size(1) > self.config.max_len:
            raise ValueError(
                f"Input sequence length {input_ids.size(1)} exceeds max_len {self.config.max_len}."
            )
        if attention_mask is not None:
            if attention_mask.ndim != 2 or tuple(attention_mask.shape) != tuple(input_ids.shape):
                raise ValueError("attention_mask must have the same (batch, sequence) shape as input_ids.")
            if attention_mask.device != input_ids.device:
                raise ValueError("attention_mask and input_ids must be on the same device.")
            if not torch.all((attention_mask == 0) | (attention_mask == 1)):
                raise ValueError("attention_mask must contain only 0 (padding) and 1 (valid) values.")

        x = self.embedding(input_ids)  # (B, L, d_model)
        x = self.encoder(x, mask=attention_mask)  # (B, L, d_model)

        if attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1).to(dtype=x.dtype)
            summed = (x * mask_expanded).sum(dim=1)
            counts = mask_expanded.sum(dim=1).clamp(min=1.0)
            pooled = summed / counts
        else:
            pooled = x.mean(dim=1)

        return self.classifier(self.dropout(pooled))
