import math

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding compatible with Transformer encoders."""

    def __init__(
        self, d_model: int, max_len: int = 512, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to embeddings of shape (B, L, d_model)."""
        seq_len = x.size(1)
        if seq_len > self.pe.size(1):
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_len {self.pe.size(1)}."
            )
        x = x + self.pe[:, :seq_len, :].to(dtype=x.dtype, device=x.device)
        return self.dropout(x)


class TokenEmbeddingWithPosition(nn.Module):
    """Token embedding layer with scaling and sinusoidal positional encoding."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        *,
        pad_token_id: int = 0,
        max_len: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.pad_token_id = pad_token_id
        self.token_embedding = nn.Embedding(
            vocab_size, d_model, padding_idx=pad_token_id
        )
        self.positional_encoding = SinusoidalPositionalEncoding(
            d_model=d_model, max_len=max_len, dropout=dropout
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embed token IDs of shape (B, L) into (B, L, d_model)."""
        embeddings = self.token_embedding(input_ids) * math.sqrt(self.d_model)
        return self.positional_encoding(embeddings)
