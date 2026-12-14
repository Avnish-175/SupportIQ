# SupportIQ

SupportIQ is an intelligent customer support and ticket management platform powered by PyTorch Transformers.

## Architecture Overview

- **Backend (`backend/app/`)**: FastAPI, SQLAlchemy 2, Alembic, PostgreSQL 16+, Pydantic, JWT authentication foundation.
- **ML Package (`backend/ml/`)**: PyTorch, Hugging Face Transformers, Hugging Face Datasets, PEFT (LoRA/QLoRA) designed for lightweight local development (8 GB RAM, NVIDIA RTX 2050 with CUDA and CPU fallback).
- **Frontend (`frontend/`)**: React (JavaScript/JSX), Vite, CSS, Recharts.
- **Documentation (`docs/`)**: Architecture, database design, and ML roadmap.

## Setup Instructions (Not Executed)

### 1. Backend Setup

```bash
cd backend
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Edit .env with your PostgreSQL credentials and SECRET_KEY
```

Run the backend development server:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Health check endpoint: `GET http://localhost:8000/api/v1/health`

### 2. Frontend Setup

```bash
cd frontend
npm install
cp .env.example .env
npm run dev
```

The frontend will be available at `http://localhost:5173`.

## Documentation

- [Architecture](docs/architecture.md)
- [Database Design](docs/database-design.md)
- [ML Roadmap](docs/ml-roadmap.md)
