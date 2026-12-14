import re

BILLING_KEYWORDS = (
    "payment",
    "invoice",
    "refund",
    "charge",
    "fee",
    "billing",
    "card",
    "transfer",
    "exchange",
    "top_up",
    "cash",
    "atm",
    "balance",
    "currency",
    "order",
    "cancel_order",
)

TECHNICAL_KEYWORDS = (
    "app",
    "error",
    "bug",
    "crash",
    "login",
    "password",
    "pin",
    "verify",
    "verification",
    "declined",
    "not_working",
    "failed",
    "apple_pay",
    "google_pay",
    "contactless",
)

ACCOUNT_KEYWORDS = (
    "account",
    "profile",
    "address",
    "email",
    "phone",
    "close_account",
    "terminate",
    "activate",
    "registration",
    "newsletter",
    "identity",
    "kyc",
    "compromised",
    "lost_or_stolen",
)


def normalize_label(label: str | None) -> str | None:
    """Normalize a label string to lowercase snake_case, returning None if empty."""
    if label is None:
        return None
    cleaned = re.sub(r"[^a-z0-9]+", "_", label.strip().lower()).strip("_")
    return cleaned or None


def map_intent_to_department(intent_label: str | None) -> str | None:
    """Map a normalized intent label to one of SupportIQ's 4 default departments."""
    if not intent_label:
        return None

    normalized = normalize_label(intent_label) or ""
    if any(kw in normalized for kw in BILLING_KEYWORDS):
        return "Billing"
    if any(kw in normalized for kw in TECHNICAL_KEYWORDS):
        return "Technical Support"
    if any(kw in normalized for kw in ACCOUNT_KEYWORDS):
        return "Account Support"
    return "General Support"
