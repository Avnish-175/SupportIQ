# SupportIQ Preprocessing & Label Mapping

## Text Normalization (`backend/ml/preprocessing/cleaner.py`)

- `normalize_text`: Applies Unicode NFC normalization and collapses consecutive whitespace into single spaces while preserving casing, punctuation, and numbers.
- `clean_and_deduplicate`: Filters out empty/whitespace-only texts and removes case-insensitive duplicate `ticket_text` entries, returning cleaned records and deduplication statistics.

## Label Normalization & Department Mapping (`backend/ml/preprocessing/label_mapping.py`)

- `normalize_label`: Converts raw labels to lowercase `snake_case`.
- `map_intent_to_department`: Maps normalized intent labels to SupportIQ's 4 default departments:
  - `Billing`: payment, invoice, refund, charge, fee, card, transfer, balance, order.
  - `Technical Support`: app, error, bug, crash, login, password, pin, verify, declined, contactless.
  - `Account Support`: account, profile, address, email, phone, close_account, identity, compromised.
  - `General Support`: fallback for remaining intents.
