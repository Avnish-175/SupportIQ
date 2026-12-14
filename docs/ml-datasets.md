# SupportIQ Dataset Engineering

## Candidate Datasets & Task Alignment

1. **Banking77 (`PolyAI/banking77`)**
   - **Directly Labelled Tasks**: `intent_label` (77 fine-grained banking customer intents).
   - **Derived Tasks**: `department_label` (mapped deterministically via `map_intent_to_department`).
   - **Unlabelled Tasks**: `urgency_label` and `sentiment_label` are `None` (no fake labels generated).

2. **Bitext Customer Support (`bitext/Bitext-customer-support-llm-chatbot-training-dataset`)**
   - **Directly Labelled Tasks**: `intent_label` (customer support intents) and `original_label` (`category:intent`).
   - **Derived Tasks**: `department_label` (mapped deterministically via `map_intent_to_department`).
   - **Unlabelled Tasks**: `urgency_label` and `sentiment_label` are `None`.

## Unified Schema (`UnifiedTicketRecord`)

Defined in `backend/ml/datasets/schema.py`:
- `ticket_text`: Normalized customer text.
- `intent_label`: Normalized `snake_case` intent (optional).
- `department_label`: Mapped SupportIQ department (`Billing`, `Technical Support`, `Account Support`, `General Support`, or `None`).
- `urgency_label`: `None` until an urgency-annotated dataset is added.
- `sentiment_label`: `None` until a sentiment-annotated dataset is added.
- `source_dataset`: Source identifier (`banking77`, `bitext_customer_support`).
- `original_label`: Raw label preserved for traceability.

## Limitations & Bias

- **Domain Bias**: Banking77 is finance-specific; Bitext is general e-commerce/retail support.
- **Class Imbalance**: Mapping 77+ intents into 4 departments creates natural imbalance (e.g., `Billing` vs `General Support`), which must be handled via class weights or focal loss during Phase 5 training.
- **Missing Urgency/Sentiment**: Neither dataset provides ground-truth urgency or sentiment labels; those tasks require separate annotated datasets in future phases.

## Reproducibility

- Splitting uses `stratified_split(..., seed=42)` in `backend/ml/datasets/splitter.py` with `70%` train, `15%` validation, and `15%` test ratios.
- Deduplication runs prior to splitting to prevent text leakage across splits.
