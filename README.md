# Looma ResearchLens

**Looma ResearchLens** is an end-to-end **Scientific Literature Intelligence & Research Knowledge Graph Platform** powered by **SciBERT**, **T5 / FLAN-T5 / LED**, **PyMuPDF**, **FastAPI**, **NetworkX**, **Next.js 14**, **Framer Motion**, and **React Flow**.

It ingests academic PDFs or raw scientific manuscripts, parses structured sections and metadata, generates context-aware titles when unlabelled, executes three calibrated NLP pipelines, and constructs interactive, evidence-grounded Research Knowledge Graphs behind a 24-hour authenticated researcher portal.

<p align="center">
  <img src="docs/assets/pipeline-motion.svg" alt="Looma End-to-End Scientific NLP Pipeline" />
</p>

---

## Key Features & Architecture

### 1. Intelligent Document Ingestion & Title Generation
- **Deterministic Header & Metadata Parser:** Extracts explicit `Title:`, `Authors:`, `Year:`, `DOI:`, `Venue:`, `Keywords:`, and `Abstract:` headers, plus unlabelled PDF layout/title scoring without fabricating missing fields.
- **12-Category Section Taxonomy:** Segments documents into `abstract`, `introduction`, `related_work`, `problem_statement`, `proposed_approach`, `methodology`, `experiments`, `discussion`, `limitations`, `future_work`, `conclusion`, and `references`, validating that `methodology` contains actual algorithmic/experimental cues.
- **Input Quality Guardrails:** Reports real-time word-count warnings (`< 150` words too short, `150–200` limited context, `> 200` sufficient).
- **Context-Aware Title Generation:** Automatically synthesizes concise 6–14 word academic titles when an explicit title is unavailable, with `Extracted` / `AI Generated` / `User Edited` provenance and inline editing synced across Workspace, Metadata, and Knowledge Graph.

### 2. Three-Model Scientific NLP Pipeline

| Stage | Model & Base Checkpoint | Capabilities & Safeguards |
| :--- | :--- | :--- |
| **Model 1** | **SciBERT Domain Classifier** (`allenai/scibert_scivocab_uncased`) | Weighted representation (Title + Abstract + Headings + Body), **Temperature Scaling** (`T = 0.42`, ECE reduced `0.3096 → 0.0968`), multi-label domain tags, and `< 40%` uncertainty warning. |
| **Model 2** | **SciBERT NER + Entity-Marker RE** (`SciERC + SciREX + MeasEval`) | Label-specific NER confidence thresholds, context-aware structural noise filtering (`title`, `body sections`, `input documents`), compound metric reconstruction, and semantic relation compatibility checks. |
| **Model 3** | **Section-Aware Summarizer** (`t5-small` / `flan-t5-base` / `led-base-16384`) | Per-summary-type beam/repetition presets, degenerate output detection + controlled retry, dedicated **Key Contributions** extraction, strict **Motivation vs. Supported Limitations** separation, and full sentence/section provenance. |

### 3. Interactive Knowledge Graph & Evaluation Dashboard
- **Evidence-Grounded Graph (`/graph`):** Built with NetworkX + React Flow, supporting minimum entity/relation confidence sliders, domain filtering, `Concept (OtherScientificTerm)` toggle, node/edge click evidence inspection, and multi-paper global graph merging.
- **Real Evaluation Dashboard (`/models`):** Reports measured held-out accuracy/F1, **ECE**, **Brier Score**, **ROUGE-1/2/L**, runtime **Empty/Degenerate/Repetition/Grounding** rates, **OtherScientificTerm Noise Rate**, **Invalid Relation Rate**, and **Motivation vs. Limitation Precision**.

### 4. Authentication, 24h Session Guard, Brevo Email & Live Dashboard
<p align="center">
  <img src="docs/assets/auth-dashboard-motion.svg" alt="Looma Auth, 24h Session Guard, and Real-Time Dashboard" />
</p>

- **Protected Routes & 24h Max Session:** Unauthenticated visitors remain on the animated landing page (`/`). Signing up or logging in issues a bearer session strictly capped at **24 hours (86,400s)** enforced by both FastAPI and Next.js Middleware (`/dashboard`, `/workspace`, `/graph`, `/library`, `/models`, `/profile`).
- **Auth & Social OAuth:** Supports Email/Password, **Google**, **LinkedIn**, and **GitHub** OAuth2, plus email verification and password reset via **Nodemailer + Brevo SMTP** (`/api/email/send`).
- **Dynamic Dashboard (`/dashboard`) & Profile (`/profile`):** Auto-syncing Recharts visualizations (7-Day Activity Timeline, Domain Distribution, Entity Breakdown, Model Latency, Live Activity Feed) and a researcher profile with verified badge, connected providers, and 24h session countdown.

---

## System Workflow

```mermaid
flowchart LR
    A[PDF / Text Input] --> B[Metadata & 12-Section Parser]
    B --> C[Title Gen & Quality Guardrails]
    C --> D[Model 1: Calibrated SciBERT Classifier]
    C --> E[Model 2: SciBERT NER & Relation Extractor]
    C --> F[Model 3: T5 / FLAN-T5 / LED Summarizer]
    E --> G[NetworkX Knowledge Graph]
    D & F & G --> H[Protected Dashboard, Workspace & Graph UI]
```

---

## Quickstart

### 1. Environment Configuration
Copy `.env.example` to `.env` (root/backend) and `frontend/.env.local`, and optionally configure Brevo SMTP & OAuth keys:
```env
NEXT_PUBLIC_API_URL=http://localhost:8000/api/v1
NEXT_PUBLIC_APP_URL=http://localhost:3000
BREVO_SMTP_HOST=smtp-relay.brevo.com
BREVO_SMTP_PORT=587
BREVO_SMTP_USER=your_brevo_login
BREVO_SMTP_KEY=your_brevo_smtp_key
```

### 2. Run Backend (FastAPI)
```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 3. Run Frontend (Next.js)
```bash
cd frontend
npm install
npm run dev
```
Open `http://127.0.0.1:3000`.

### 4. GPU / Colab Training
See [docs/colab_training_guide.md](docs/colab_training_guide.md) for preparing OpenAlex, combined SciERC+SciREX+MeasEval, and SumSurvery+arXiv datasets and training `flan-t5-base` or `led-base-16384` on Google Colab T4/A100 GPUs.

---

## Verification
- **Backend (`pytest -v`):** 24/24 tests passing (`tests/test_phase2_foundation.py`, `tests/test_phase3_pipelines.py`, `tests/test_phase4_graph.py`, `tests/test_integration_e2e.py`, `tests/test_upgrades.py`).
- **Frontend (`vitest run` & `next build`):** 2/2 test suites passing, 14/14 routes built cleanly with zero TypeScript errors.
