# SupportIQ Architecture

## System Separation

SupportIQ is structured into four distinct layers to ensure clean separation of concerns, maintainability, and independent scaling:

1. **Application Backend (`backend/app/`)**
   - Built with FastAPI, SQLAlchemy 2 (async/sync foundation), Pydantic v2, and PostgreSQL 16+.
   - Exposes versioned REST APIs under `/api/v1`.
   - Handles request validation, centralized error handling, CORS, authentication/authorization, and business logic.
   - Completely decoupled from ML training and heavy PyTorch dependencies at import time.

2. **ML Training Pipeline (`backend/ml/training/`, `datasets/`, `preprocessing/`, `evaluation/`)**
   - Offline/batch pipeline using PyTorch, Hugging Face Transformers, Datasets, and PEFT.
   - Designed for hardware-constrained environments (8 GB RAM, NVIDIA RTX 2050 4 GB VRAM) using gradient accumulation, mixed precision (`fp16`), and parameter-efficient fine-tuning (LoRA).
   - Outputs versioned model artifacts and evaluation metrics tracked in `model_versions`.

3. **ML Inference Service Layer (`backend/ml/inference/`)**
   - Provides a clean, typed interface (`BasePredictor`) for the application backend's service layer to consume.
   - Supports lazy model loading, device selection (CUDA with automatic CPU fallback), and structured prediction outputs.

4. **Frontend (`frontend/`)**
   - Built with React (JavaScript/JSX), Vite, vanilla CSS with design tokens, and Recharts.
   - Communicates exclusively with `/api/v1` via a centralized API client configured by `VITE_API_BASE_URL`.

## Organization Isolation & Role-Based Authorization

- **Multi-Tenancy (Organization Isolation)**:
  - Every tenant-scoped resource (`departments`, `tickets`, `ticket_messages`, `ticket_assignments`, `ai_predictions`, `audit_logs`) is associated with an `organization_id`.
  - All database queries in the service layer must enforce `organization_id` filtering derived from the authenticated user's active membership context.
- **Role-Based Access Control (RBAC)**:
  - Users belong to organizations via `memberships`, which carry a role (e.g., `admin`, `agent`, `viewer`).
  - Route dependencies will validate both JWT identity and organization membership role before granting access to endpoints.
