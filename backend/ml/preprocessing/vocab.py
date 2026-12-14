import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def whitespace_punctuation_tokenize(text: str) -> list[str]:
    """Simple deterministic word-and-punctuation tokenizer for Phase 5."""
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    return TOKEN_RE.findall(text.lower())


def _validate_index_mapping(mapping: dict[str, int], *, name: str) -> None:
    if not mapping:
        raise ValueError(f"{name} cannot be empty.")
    if any(not isinstance(label, str) or not label for label in mapping):
        raise ValueError(f"{name} keys must be non-empty strings.")
    indices = list(mapping.values())
    if any(type(index) is not int or index < 0 for index in indices):
        raise ValueError(f"{name} indices must be non-negative integers.")
    if len(set(indices)) != len(indices):
        raise ValueError(f"{name} indices must be unique.")
    if set(indices) != set(range(len(indices))):
        raise ValueError(f"{name} indices must be contiguous starting at zero.")


class Vocabulary:
    """Maps string tokens to integer indices with <PAD> and <UNK> handling."""

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"

    def __init__(self, token_to_idx: dict[str, int] | None = None) -> None:
        mapping = (
            {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}
            if token_to_idx is None
            else dict(token_to_idx)
        )
        _validate_index_mapping(mapping, name="Vocabulary")
        if mapping.get(self.PAD_TOKEN) != 0 or mapping.get(self.UNK_TOKEN) != 1:
            raise ValueError("Vocabulary must reserve <PAD> = 0 and <UNK> = 1.")
        self.token_to_idx: dict[str, int] = mapping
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
        if min_freq < 1:
            raise ValueError("min_freq must be >= 1.")
        if max_size is not None and max_size < 2:
            raise ValueError("max_size must be >= 2 to include <PAD> and <UNK>.")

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
        """Convert text to truncated token IDs; empty text remains an empty sequence."""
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
        if not isinstance(data, dict):
            raise ValueError("Vocabulary file must contain a JSON object.")
        return cls(token_to_idx=data)


class LabelEncoder:
    """Deterministic string-to-integer label encoder for classification targets."""

    def __init__(self, label_to_idx: dict[str, int] | None = None) -> None:
        mapping = dict(label_to_idx or {})
        if mapping:
            _validate_index_mapping(mapping, name="LabelEncoder")
        self.label_to_idx: dict[str, int] = mapping
        self.idx_to_label: dict[int, str] = {
            idx: lbl for lbl, idx in self.label_to_idx.items()
        }

    @property
    def num_classes(self) -> int:
        return len(self.label_to_idx)

    @classmethod
    def fit(cls, labels: Iterable[str]) -> "LabelEncoder":
        normalized = list(labels)
        if any(not isinstance(label, str) or not label for label in normalized):
            raise ValueError("Labels must be non-empty strings; filter missing labels first.")
        unique_sorted = sorted(set(normalized))
        if not unique_sorted:
            raise ValueError("Cannot fit LabelEncoder without at least one label.")
        return cls({label: idx for idx, label in enumerate(unique_sorted)})

    def encode(self, label: str) -> int:
        if label not in self.label_to_idx:
            raise KeyError(f"Unknown label: {label!r}")
        return self.label_to_idx[label]

    def decode(self, idx: int) -> str:
        if idx not in self.idx_to_label:
            raise KeyError(f"Unknown label index: {idx}")
        return self.idx_to_label[idx]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.label_to_idx, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "LabelEncoder":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(label_to_idx=data)
