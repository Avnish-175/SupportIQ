# SupportIQ

SupportIQ is an intelligent, multi-tenant customer support and ticket management platform powered by PyTorch and Hugging Face Transformers.

## Key Features

- **Multi-Tenant Authentication & RBAC**: JWT authentication, organization onboarding, and role-based access control (`ADMIN`, `AGENT`, `CUSTOMER`) with strict organization-level tenant isolation.
- **Core Ticket Management**: Per-organization ticket numbering, department routing, status lifecycle (`OPEN`, `IN_PROGRESS`, `WAITING_FOR_CUSTOMER`, `RESOLVED`, `CLOSED`), agent assignment, internal notes (hidden from customers), and immutable audit logging.
- **ML Training & Benchmarking**: Leakage-free dataset pipeline (`Banking77` + `Bitext Customer Support`), 4 PyTorch architectures (`baseline`, `custom_transformer`, `distilbert`, `distilbert_lora`), and controlled benchmarking tuned for 8 GB RAM / RTX 2050 (4 GB VRAM).
- **Persistent Model Registry & Advisory AI Triage**: Admin-only model registration/activation backed by PostgreSQL (`model_versions`), thread-safe in-memory model caching, and non-blocking `POST /api/v1/organizations/{organization_id}/tickets/{ticket_id}/ai-triage` returning advisory intent predictions and suggested departments without mutating ticket fields.

## Technology Stack

- **Backend**: Python, FastAPI, SQLAlchemy 2, Alembic, PostgreSQL 16+, Pydantic v2, PyJWT, Passlib (bcrypt)
- **ML / Deep Learning**: PyTorch, Hugging Face Transformers, Datasets, PEFT (LoRA)
- **Frontend**: React (JavaScript/JSX), Vite, CSS, Recharts

## Setup Instructions (Not Executed)

### 1. Backend & Database Setup

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Configure DATABASE_URL, SECRET_KEY, CORS_ORIGINS, and MODEL_ARTIFACTS_BASE_DIR

alembic upgrade head
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 2. Frontend Setup

```bash
cd frontend
npm install
cp .env.example .env
# Configure VITE_API_BASE_URL=http://localhost:8000/api/v1
npm run dev
```

## Local-Run AI Benchmark Results (`supportiq-benchmark-v2`)

> These are local-run results. The trained model checkpoints and benchmark output artifacts are not committed in this repository.

Evaluated on combined `banking77` + `bitext` (`intent_label`, 106 classes):

| Architecture | Accuracy | Macro F1 | Weighted F1 | Inference (ms/sample) | Size (bytes) |
| --- | --- | --- | --- | --- | --- |
| `distilbert` (Primary) | 0.9692 | 0.9334 | 0.9691 | 4.31 | 798,288,042 |
| `distilbert_lora` | 0.9631 | 0.9215 | 0.9627 | 13.09 | 272,440,497 |
| `baseline` (Fallback) | 0.9575 | 0.9103 | 0.9575 | 0.36 | 3,933,331 |
| `custom_transformer` | 0.9481 | 0.8869 | 0.9478 | 1.36 | 6,544,945 |

## Model Registration & Activation Workflow

1. Admin registers a trained model version via `/models` (or `POST /api/v1/organizations/{organization_id}/models`) using `artifact_subpath` relative to `MODEL_ARTIFACTS_BASE_DIR`.
2. Admin activates the model (`POST .../models/{model_id}/activate`), which validates local artifacts, deactivates prior active models for `intent_label`, logs `MODEL_ACTIVATED`, and invalidates the inference cache.
3. Agents/Admins request advisory AI triage on a ticket via `Run AI Triage` on the Ticket Detail page.

## Known Limitations

- **Supported ML Tasks**: Intent classification (`intent_label`) and heuristic department suggestion are supported. Urgency and sentiment predictions are not implemented due to the absence of ground-truth labels in the training datasets.
- **Verification**: Setup, migrations, and end-to-end runtime flows should be executed locally in your target environment.

## Documentation

- [Architecture](docs/architecture.md)
- [Database Design](docs/database-design.md)
- [ML Roadmap](docs/ml-roadmap.md)
- [ML Datasets](docs/ml-datasets.md)
- [ML Inference](docs/ml-inference.md)
- [ML Model Management](docs/ml-model-management.md)
- [ML Model Evaluation](docs/ml-model-evaluation.md)
