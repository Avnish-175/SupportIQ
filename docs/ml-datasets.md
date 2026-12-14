# SupportIQ Dataset Engineering

## Candidate Datasets & Task Alignment

1. **Banking77 (`PolyAI/banking77`)**
   - **Directly labelled**: `intent_label` (77 fine-grained banking customer intents).
   - **Derived**: `department_label` (mapped deterministically via `map_intent_to_department`).
   - **Unlabelled**: `urgency_label` and `sentiment_label` remain `None`.

2. **Bitext Customer Support (`bitext/Bitext-customer-support-llm-chatbot-training-dataset`)**
   - **Directly labelled**: `intent_label` and source category/intent retained in `original_label`.
   - **Derived**: `department_label` (mapped deterministically via `map_intent_to_department`).
   - **Unlabelled**: `urgency_label` and `sentiment_label` remain `None`.

## Unified Schema

`UnifiedTicketRecord` contains `ticket_text`, optional intent/department/urgency/sentiment labels, `source_dataset`, and `original_label`. Optional task labels remain null when the source does not provide ground truth.

## Preprocessing and Leakage Controls

- Apply Unicode NFC normalization and whitespace collapsing.
- Remove empty records and case-insensitive exact duplicates before splitting.
- The splitter also checks normalized exact-text duplicates and refuses to split if cleaning was skipped.
- Near-duplicate detection is not implemented; semantically similar paraphrases may still cross splits.
- Split ratios default to 70% train, 15% validation, and 15% test, with seed 42.
- Stratification defaults to department but can target any record label field.
- Each class with at least three records is represented in all three splits. Classes with one or two records remain in training (and validation for a two-record class); they cannot appear in every split.

## Dataset Analysis

The report includes record counts per source, class counts/distributions for all four label fields, missing-label counts and percentages, deduplication statistics, and label distributions per split.

## Limitations and Bias

- Banking77 is banking-domain data; Bitext is customer-support data with a strong retail/e-commerce flavour. Neither alone represents all support domains.
- Department labels are derived heuristically from intent names, not human-verified ground truth. Evaluate mapping quality and inspect class imbalance before using department labels as a supervised target.
- Neither selected dataset provides ground-truth urgency or sentiment labels. Do not train those tasks until suitable annotated data is sourced.
- Combining sources may produce domain and annotation-style shifts. Keep `source_dataset` available for source-wise evaluation.
