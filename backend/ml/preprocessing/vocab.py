import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def whitespace_punctuation_tokenize(text: str) -> list[str]:
    """Simple deterministic word-and-punctuation tokenizer for Phase 5."""
    return TOKEN_RE.findall(text.lower())


class Vocabulary:
    """Maps string tokens to integer indices with <PAD> and <UNK> handling."""

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"

    def __init__(self, token_to_idx: dict[str, int] | None = None) -> None:
        if token_to_idx is None:
            self.token_to_idx: dict[str, int] = {
                self.PAD_TOKEN: 0,
                self.UNK_TOKEN: 1,
            }
        else:
            self.token_to_idx = dict(token_to_idx)
        self.idx_to_token: dict[int, str] = {
            idx: tok for tok, idx in self.token_to_idx.items()
        }

    @property
    def pad_id(self) -> int:
        return self.token_to_idx[self.PAD_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.token_to_idx[self.UNK_TOKEN]

    def __len__(self) -> int:
        return len(self.token_to_idx)

    @classmethod
    def build_from_texts(
        cls,
        texts: Iterable[str],
        *,
        min_freq: int = 1,
        max_size: int | None = None,
    ) -> "Vocabulary":
        """Build vocabulary from training texts only (never include test texts)."""
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(whitespace_punctuation_tokenize(text))

        vocab = cls()
        sorted_tokens = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        for token, freq in sorted_tokens:
            if freq < min_freq:
                continue
            if max_size is not None and len(vocab) >= max_size:
                break
            if token not in vocab.token_to_idx:
                idx = len(vocab.token_to_idx)
                vocab.token_to_idx[token] = idx
                vocab.idx_to_token[idx] = token
        return vocab

    def encode(self, text: str, max_length: int = 128) -> list[int]:
        """Convert text to truncated token IDs (at least 1 token if non-empty)."""
        if max_length < 1:
            raise ValueError("max_length must be >= 1.")
        tokens = whitespace_punctuation_tokenize(text)[:max_length]
        return [self.token_to_idx.get(tok, self.unk_id) for tok in tokens]

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        """Convert token IDs back to a space-joined string."""
        special = {self.pad_id, self.unk_id} if skip_special else set()
        tokens = [
            self.idx_to_token.get(idx, self.UNK_TOKEN)
            for idx in ids
            if idx not in special
        ]
        return " ".join(tokens)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.token_to_idx, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(token_to_idx=data)


class LabelEncoder:
    """Deterministic string-to-integer label encoder for classification targets."""

    def __init__(self, label_to_idx: dict[str, int] | None = None) -> None:
        self.label_to_idx: dict[str, int] = dict(label_to_idx or {})
        self.idx_to_label: dict[int, str] = {
            idx: lbl for lbl, idx in self.label_to_idx.items()
        }

    @property
    def num_classes(self) -> int:
        return len(self.label_to_idx)

    @classmethod
    def fit(cls, labels: Iterable[str]) -> "LabelEncoder":
        unique_sorted = sorted(set(labels))
        return cls({label: idx for idx, label in enumerate(unique_sorted)})

    def encode(self, label: str) -> int:
        if label not in self.label_to_idx:
            raise KeyError(f"Unknown label: {label!r}")
        return self.label_to_idx[label]

    def decode(self, idx: int) -> str:
        if idx not in self.idx_to_label:
            raise KeyError(f"Unknown label index: {idx}")
        return self.idx_to_label[idx]
