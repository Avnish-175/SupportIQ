import re
import unicodedata
from dataclasses import replace

from ml.datasets.schema import UnifiedTicketRecord

WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: str | None) -> str:
    """Apply non-destructive text normalization (Unicode NFC and whitespace cleanup)."""
    if text is None:
        return ""
    normalized = unicodedata.normalize("NFC", text)
    return WHITESPACE_RE.sub(" ", normalized).strip()


def clean_and_deduplicate(
    records: list[UnifiedTicketRecord],
) -> tuple[list[UnifiedTicketRecord], dict[str, int]]:
    """Filter empty texts and remove exact/normalized duplicate ticket texts."""
    seen_texts: set[str] = set()
    cleaned: list[UnifiedTicketRecord] = []
    empty_removed = 0
    duplicates_removed = 0

    for record in records:
        cleaned_text = normalize_text(record.ticket_text)
        if not cleaned_text:
            empty_removed += 1
            continue

        dedup_key = cleaned_text.lower()
        if dedup_key in seen_texts:
            duplicates_removed += 1
            continue

        seen_texts.add(dedup_key)
        cleaned.append(replace(record, ticket_text=cleaned_text))

    stats = {
        "total_input": len(records),
        "empty_text_removed": empty_removed,
        "duplicates_removed": duplicates_removed,
        "total_output": len(cleaned),
    }
    return cleaned, stats
