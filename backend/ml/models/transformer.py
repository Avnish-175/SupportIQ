from dataclasses import dataclass

import torch
import torch.nn as nn

from ml.models.attention import scaled_dot_product_attention
from ml.models.embeddings import TokenEmbeddingWithPosition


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


class MultiHeadSelfAttention(nn.Module):
    """Multi-Head Self-Attention implemented from scratch using scaled_dot_product_attention."""

    def __init__(
        self, d_model: int, num_heads: int, dropout: float = 0.1
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads})."
            )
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
        return x.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

    def _combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, seq_len, _ = x.shape
        return x.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute multi-head self-attention for input (B, L, d_model)."""
        q = self._split_heads(self.q_proj(x))  # (B, H, L, d_k)
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))

        expanded_mask = mask.unsqueeze(1) if mask is not None else None  # (B, 1, L)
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
                    module.weight.data[module.padding_idx].zero_()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return classification logits of shape (B, num_classes)."""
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
