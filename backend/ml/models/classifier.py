import torch
import torch.nn as nn

from ml.models.attention import ScaledDotProductAttention
from ml.models.embeddings import TokenEmbeddingWithPosition


class BaselineAttentionClassifier(nn.Module):
    """Foundational single-head self-attention classifier for Phase 5."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        *,
        d_model: int = 128,
        max_len: int = 128,
        pad_token_id: int = 0,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.embedding = TokenEmbeddingWithPosition(
            vocab_size=vocab_size,
            d_model=d_model,
            pad_token_id=pad_token_id,
            max_len=max_len,
            dropout=dropout,
        )
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.attention = ScaledDotProductAttention(dropout=dropout)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(d_model, num_classes)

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
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        attn_out, _ = self.attention(q, k, v, mask=attention_mask)
        x = self.norm(x + self.dropout(attn_out))

        if attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1).to(dtype=x.dtype)
            summed = (x * mask_expanded).sum(dim=1)
            counts = mask_expanded.sum(dim=1).clamp(min=1.0)
            pooled = summed / counts
        else:
            pooled = x.mean(dim=1)

        return self.classifier(self.dropout(pooled))
