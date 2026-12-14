# Zero-Day IDS — Self-Supervised Zero-Day Intrusion Detection for Unknown Cyber Attacks

**Current Phase:** Milestone 1 — Project Foundation

This repository provides the clean full-stack foundation for **Self-Supervised Zero-Day Intrusion Detection for Unknown Cyber Attacks**, consisting of a FastAPI + SQLAlchemy/SQLite backend and a React + TypeScript + Vite + Tailwind CSS SOC dashboard frontend.

> **Milestone 1 Boundary:** No ML training, Graph Transformer inference, contrastive learning, few-shot classification, SHAP attribution, or live traffic capture is implemented in this milestone. All dashboard panels clearly reflect that the ML pipeline is inactive.

---

## 1. Intended 10-Stage System Architecture

1. Network traffic collection
2. Data preprocessing
3. Self-supervised learning
4. Graph construction
5. Graph Transformer
6. Contrastive learning
7. Few-shot classification
8. Known and unknown attack detection
9. SHAP explainability
10. Monitoring dashboard and alerts

---

## 2. Project Structure

```text
zero-day-ids/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   ├── routes/
│   │   │   └── router.py
│   │   ├── core/
│   │   ├── database/
│   │   ├── ml/
│   │   ├── models/
│   │   ├── schemas/
│   │   ├── services/
│   │   └── main.py
│   ├── tests/
│   ├── pytest.ini
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── assets/
│   │   ├── components/
│   │   ├── hooks/
│   │   ├── layouts/
│   │   ├── pages/
│   │   ├── services/
│   │   ├── types/
│   │   ├── utils/
│   │   ├── App.tsx
│   │   └── main.tsx
│   ├── .env.example
│   └── package.json
├── data/
│   ├── raw/
│   ├── processed/
│   └── samples/
├── models/
│   ├── checkpoints/
│   └── embeddings/
├── experiments/
├── docs/
├── scripts/
├── .gitignore
├── README.md
└── requirements-dev.txt
```

---

## 3. Prerequisites

- **Python:** 3.11.x
- **Node.js:** 20+ (tested with Node 24.15.0 and npm 11.12.1)
- **OS:** Windows PowerShell

---

## 4. Local Setup & Execution (Windows PowerShell)

### Backend Setup & Run

Open a PowerShell terminal in `zero-day-ids\backend`:

```powershell
cd zero-day-ids\backend

# 1. Create and activate Python 3.11 virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install backend and test dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt -r ..\requirements-dev.txt

# 3. Create local environment file from example
Copy-Item .env.example .env

# 4. Run backend tests
pytest -v

# 5. Start FastAPI development server
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

**Expected Backend Startup Output:**

```text
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO:     Started reloader process [...] using WatchFiles
INFO:     Started server process [...]
INFO:     Waiting for application startup.
2026-.. ..:..:.. | INFO     | app.main | Starting Zero-Day IDS v0.1.0 in 'development' environment
INFO:     Application startup complete.
```

### Frontend Setup & Run

Open a second PowerShell terminal in `zero-day-ids\frontend`:

```powershell
cd zero-day-ids\frontend

# 1. Install Node dependencies
npm install

# 2. Create local environment file from example
Copy-Item .env.example .env

# 3. Start Vite development server
npm run dev
```

**Expected Frontend Startup Output:**

```text
  VITE v6.x.x  ready in ... ms

  ➜  Local:   http://127.0.0.1:5173/
  ➜  Network: use --host to expose
```

To create a production build:

```powershell
npm run build
```

---

## 5. Local URLs & API Endpoints

| Service | URL | Notes |
| --- | --- | --- |
| Frontend Dashboard | `http://127.0.0.1:5173` | React + Vite SOC console |
| Backend Root / OpenAPI Docs | `http://127.0.0.1:8000/docs` | Interactive Swagger UI |
| Health Check | `http://127.0.0.1:8000/api/v1/health` | Returns API & SQLite status |
| Project Info | `http://127.0.0.1:8000/api/v1/info` | Returns project & 10-stage metadata |

---

## 6. Troubleshooting (Windows PowerShell)

1. **PowerShell script execution policy error on `Activate.ps1`:**
   Run `.\.venv\Scripts\python.exe` directly, or run:
   ```powershell
   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
   ```
2. **Dashboard displays `API: Offline` / `Backend connection failed`:**
   - Verify FastAPI is running on `http://127.0.0.1:8000`.
   - Verify `frontend\.env` has `VITE_API_BASE_URL=http://127.0.0.1:8000/api/v1`.
   - Verify `backend\.env` includes `http://localhost:5173,http://127.0.0.1:5173` in `CORS_ORIGINS`.
3. **Port already in use (`8000` or `5173`):**
   Specify an alternate port (e.g., `--port 8001`) and update `VITE_API_BASE_URL` / `CORS_ORIGINS` accordingly.
