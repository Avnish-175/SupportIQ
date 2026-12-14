import math

import torch
import torch.nn as nn


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None = None,
    dropout: nn.Dropout | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute scaled dot-product attention from scratch.

    Args:
        query: Tensor of shape (B, ..., L_q, d_k)
        key: Tensor of shape (B, ..., L_k, d_k)
        value: Tensor of shape (B, ..., L_k, d_v)
        mask: Optional tensor where 1 indicates valid tokens and 0 indicates masked
              positions. Supports (B, L_k) or shapes broadcastable to scores.
        dropout: Optional dropout layer applied to attention weights.

    Returns:
        Tuple of (context tensor of shape (B, ..., L_q, d_v), attention weights).
    """
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

    all_masked: torch.Tensor | None = None
    if mask is not None:
        expanded_mask = mask
        while expanded_mask.ndim < scores.ndim:
            expanded_mask = expanded_mask.unsqueeze(-2)
        mask_bool = expanded_mask == 0
        all_masked = mask_bool.all(dim=-1, keepdim=True)
        neg_inf = torch.finfo(scores.dtype).min / 2.0
        scores = scores.masked_fill(mask_bool, neg_inf)

    attn_weights = torch.softmax(scores, dim=-1)
    if all_masked is not None:
        attn_weights = torch.where(
            all_masked, torch.zeros_like(attn_weights), attn_weights
        )

    if dropout is not None:
        attn_weights = dropout(attn_weights)

    output = torch.matmul(attn_weights, value)
    return output, attn_weights


class ScaledDotProductAttention(nn.Module):
    """nn.Module wrapper around scaled_dot_product_attention."""

    def __init__(self, dropout: float = 0.0) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else None

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return scaled_dot_product_attention(
            query=query,
            key=key,
            value=value,
            mask=mask,
            dropout=self.dropout,
        )
