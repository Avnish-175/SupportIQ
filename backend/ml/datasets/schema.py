from dataclasses import dataclass


@dataclass(frozen=True)
class UnifiedTicketRecord:
    """Unified dataset record schema across all SupportIQ ML datasets."""

    ticket_text: str
    intent_label: str | None
    department_label: str | None
    urgency_label: str | None
    sentiment_label: str | None
    source_dataset: str
    original_label: str | None
