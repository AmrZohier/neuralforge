# AI Training Platform — Implementation Plan (V2)

> Local-first, dual-mode model training platform: **Learning Ground** (beginners) + **Accelerator** (experts) on one shared engine.
> 
> Based on [ARCHITECTURE_V2.md](file:///e:/Projects/ai-training-platform/ARCHITECTURE_V2.md).

---

## Impact Analysis: V1 → V2 Changes on Existing Scaffolding

Before the chapter breakdown, here's what the architecture revision means for the work already completed in Chapter 1.

### What We've Already Built (Chapter 1, partial)

| Item | Status | V2 Impact |
|------|--------|-----------|
| Tauri 2.x project scaffolding | ✅ Done | **No change needed** — Tauri shell is still the same. |
| Frontend directory + React/TS/Vite | ✅ Done | **No change needed** — framework choice unchanged. |
| Tailwind + Recharts + react-router installed | ✅ Done | **No change needed** — same libs. |
| `vite.config.ts` with Tailwind plugin + `@` alias | ✅ Done | **No change needed.** |
| `tsconfig.json` with path aliases | ✅ Done | **No change needed.** |
| `src-tauri/tauri.conf.json` | ✅ Done | **Minor update needed** — `externalBin` will need *two* sidecar entries (API + worker) instead of one. Not urgent — this is a Chapter 1.6 task we haven't done yet. |
| Root `package.json` (monorepo scripts) | ✅ Done | **Minor update needed** — add `schema:gen` and `schema:check` scripts for the new `/schemas` codegen step. |
| `.gitignore`, `LICENSE`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `README.md` | ✅ Done | **No change needed.** |
| Backend `pyproject.toml` | ✅ Done | **Needs modification** — must explicitly exclude PyTorch from API process dependencies. Backend should depend on `neuralforge-schemas` but NOT on `torch`/`lightning`. |
| Backend `app/main.py` (FastAPI health check) | ✅ Done | **Needs modification** — add auth middleware (token validation), bind to `127.0.0.1` explicitly, add origin checking. |
| Backend directory structure (`app/api/`, `app/ws/`, `app/jobs/`, `app/diagnostics/`, `app/core/`, `app/db/`) | ✅ Done (empty `__init__.py` stubs) | **Needs restructuring** — V2 moves from `backend/app/api/` to `backend/api/routers/`, adds `backend/api/auth/`. The `__init__.py` files are trivial to recreate, so this is a low-cost change. |
| ML-engine `pyproject.toml` | ✅ Done | **No change needed** — this package correctly has PyTorch/Lightning deps. |
| ML-engine directory structure (stubs) | ✅ Done | **Minor addition needed** — add `worker_main.py` entry point. |

### Summary

> [!TIP]
> **Most of the scaffolding work is still valid.** The core project structure (Tauri + frontend + backend + ml-engine) is unchanged. The three concrete modifications needed are:
> 1. **Backend `pyproject.toml`** — remove PyTorch from deps, add schemas dep
> 2. **Backend directory layout** — minor restructuring from `app/api/` to `api/routers/` + add `api/auth/`
> 3. **New `/schemas` directory** — add Pydantic models + codegen script
> 
> All of these are addressed in Chapter 1 below. Nothing needs to be torn down or redone.

---

## Dependency Graph (Chapter Order)

```mermaid
flowchart LR
    C1["Ch 1<br/>Foundation &<br/>Scaffolding<br/>(finish + fix)"] --> C2["Ch 2<br/>Schema Layer<br/>& Data Layer"]
    C2 --> C3["Ch 3<br/>ML Engine<br/>(Worker Process)"]
    C3 --> C4["Ch 4<br/>Backend API,<br/>Job Manager<br/>& WebSocket"]
    C1 --> C5["Ch 5<br/>Frontend Shell<br/>& Design System"]
    C4 --> C6["Ch 6<br/>Live Training<br/>View"]
    C5 --> C6
    C4 --> C7["Ch 7<br/>Diagnostic<br/>Engine"]
    C7 --> C8["Ch 8<br/>Dual-Mode UI<br/>(Mentor + Insights)"]
    C6 --> C8
    C4 --> C9["Ch 9<br/>Expert-Only<br/>Features"]
    C8 --> C9
    C9 --> C10["Ch 10<br/>Packaging,<br/>CI & Polish"]
```

> [!IMPORTANT]
> Chapters 1–4 are strictly sequential. Chapter 5 can start in parallel with Chapters 2–4. Chapters 6–9 build on both tracks merging. Chapter 10 is the final wrap-up.

---

## Chapter 1: Foundation & Scaffolding (Finish + Fix)

**Goal:** Complete the remaining scaffolding from the initial pass and apply the V2 structural changes (backend restructuring, schemas directory, dual-sidecar config).

### Tasks

| # | Task | Details |
|---|------|---------|
| 1.1 | ~~Initialize Tauri 2.x project~~ | ✅ Already done. |
| 1.2 | ~~Restructure to match repo layout~~ | ✅ Already done, but needs V2 adjustments (see 1.2b). |
| 1.2b | **Apply V2 backend directory restructuring** | Restructure `backend/` from `app/api/` flat layout to the V2 layout: `backend/api/routers/`, `backend/api/ws/`, `backend/api/auth/`, `backend/jobs/`, `backend/diagnostics/`. Move `main.py` to `backend/api/main.py`. Remove the old `backend/app/` tree. |
| 1.3 | ~~Frontend: install core dependencies~~ | ✅ Already done (Tailwind, Recharts, react-router, lucide-react, shadcn utils). Still need to complete: shadcn init, CSS design system setup. |
| 1.3b | **Complete frontend foundation** | Finish CSS setup with Tailwind v4 import. Initialize shadcn/ui. Create `frontend/src/lib/utils.ts` (cn helper). |
| 1.4 | **Fix backend `pyproject.toml`** | Remove `torch`/`lightning` from backend deps (V2: API process has zero PyTorch imports). Add dependency on the schemas package. |
| 1.5 | ~~ML Engine: initialize Python package~~ | ✅ Already done. |
| 1.5b | **Add `worker_main.py` entry point** | Create `ml-engine/worker_main.py` — the entry point that the job manager spawns as a separate OS process. Stub for now. |
| 1.6 | **Create `/schemas` directory (V2 new)** | Create `schemas/` with `__init__.py`, stub Pydantic model files (`job_config.py`, `diagnostic_events.py`, `dataset_meta.py`), and a `gen-types.py` codegen script. Create `frontend/src/types/generated/` directory. |
| 1.7 | **Configure Tauri sidecar (dual binary)** | Edit `src-tauri/tauri.conf.json` → register TWO external binaries: the API process and the training worker. Write Rust helper to spawn/manage the API sidecar, generate an auth token at launch, and pass it to the frontend via Tauri's IPC. |
| 1.8 | **Update root scripts** | Update root `package.json` with: `schema:gen` (run codegen), `schema:check` (verify types are fresh), `dev` (starts Tauri + frontend + backend). |
| 1.9 | ~~Add `.gitignore` and project files~~ | ✅ Already done. |
| 1.10 | **Git init + initial commit** | Initialize git repo, stage all files, create initial commit. |

### Files Created / Modified

```
.
├── schemas/                       # NEW: Pydantic source-of-truth
│   ├── __init__.py
│   ├── job_config.py              # TrainingConfig Pydantic model (stub)
│   ├── diagnostic_events.py       # DiagnosticEvent model (stub)
│   ├── dataset_meta.py            # DatasetMeta model (stub)
│   └── gen-types.py               # Codegen script → frontend types
├── backend/                       # RESTRUCTURED from backend/app/
│   ├── pyproject.toml             # MODIFIED: no PyTorch deps
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py                # MOVED from backend/app/main.py, add auth
│   │   ├── routers/__init__.py
│   │   ├── ws/__init__.py
│   │   └── auth/__init__.py
│   ├── jobs/__init__.py
│   ├── diagnostics/__init__.py
│   ├── db/__init__.py
│   ├── core/__init__.py
│   └── tests/__init__.py
├── ml-engine/
│   └── worker_main.py             # NEW: worker process entry point (stub)
├── frontend/
│   ├── src/
│   │   ├── types/generated/       # NEW: auto-generated TS types go here
│   │   └── lib/utils.ts           # NEW: cn() helper for shadcn
│   └── components.json            # NEW: shadcn config
├── src-tauri/
│   ├── tauri.conf.json            # MODIFIED: two sidecar binaries
│   └── src/lib.rs                 # MODIFIED: token gen + IPC + sidecar mgmt
├── package.json                   # MODIFIED: add schema scripts
└── (all previously created files) # NO CHANGES to .gitignore, LICENSE, etc.
```

### Expected Outcome
- Project structure matches V2 architecture exactly.
- Backend has zero PyTorch dependencies.
- `/schemas` directory exists with stubs.
- `frontend/src/types/generated/` exists as the codegen target.
- Tauri config references both sidecar binaries.
- `npm run dev` from frontend still works.

---

## Chapter 2: Schema Layer & Data Layer

**Goal:** Build the shared schema package (Pydantic models + TypeScript codegen), the SQLite data layer, the event bus, and the app data directory management. This is the foundation that both the API process and the training worker depend on.

### Tasks

| # | Task | Details |
|---|------|---------|
| 2.1 | **Define Pydantic schemas (source of truth)** | In `/schemas`: define `TrainingConfig` (model_template, dataset_path, batch_size, epochs, lr, optimizer, scheduler, early_stopping, augmentation — with field metadata: `beginner_visible`, `description`, `default`, `min/max`), `DatasetMeta`, `MetricSnapshot`, `DiagnosticEvent` (rule_id, severity, message, suggestion, context), `JobState` enum, `JobRecord`. |
| 2.2 | **Build the codegen script** | `schemas/gen-types.py`: exports Pydantic models to JSON Schema, pipes through `quicktype` or `datamodel-code-generator` to produce TypeScript interfaces, writes to `frontend/src/types/generated/`. Add a checksum/hash file so CI can detect drift. |
| 2.3 | **Create `schemas/pyproject.toml`** | Make schemas its own installable Python package so both backend and ml-engine can depend on it. |
| 2.4 | **Define SQLModel database models** | In `backend/db/models.py`: SQLModel classes for `Job`, `MetricSnapshot`, `DiagnosticEvent`, `DatasetMeta`, `CalibrationFeedback` (rule_id, was_correct, context, timestamp — V2 Section 5.4), `WorkerHeartbeat` (job_id, timestamp, pid). |
| 2.5 | **Database initialization** | `backend/db/database.py`: create SQLite at `~/.neuralforge/data.db`, session factory, table creation on startup. |
| 2.6 | **Internal event bus** | `backend/core/event_bus.py`: async pub/sub with typed events (`MetricsEvent`, `DiagnosticEvent`, `JobStateEvent`, `CrashEvent`). Multi-consumer broadcast pattern. |
| 2.7 | **Metrics throttler (V2 new)** | `backend/core/throttler.py`: bounded-queue throttler with drop-oldest backpressure policy. Configurable target rate (default ~5–10 Hz). Used between job manager and WebSocket broadcaster. |
| 2.8 | **App data directory management** | `backend/core/paths.py`: resolve `~/.neuralforge/`, create subdirs (`datasets/`, `checkpoints/`, `exports/`, `db/`), expose path constants. |
| 2.9 | **Unit tests** | Tests for: schemas validation, codegen output matches, DB table creation, event bus pub/sub, throttler rate limiting. |

### Files Created / Modified

```
schemas/
├── pyproject.toml                 # Installable package
├── __init__.py
├── job_config.py                  # TrainingConfig with field metadata
├── dataset_meta.py                # DatasetMeta
├── events.py                      # MetricSnapshot, DiagnosticEvent, JobStateEvent
├── gen-types.py                   # Codegen: Pydantic → JSON Schema → TypeScript

backend/
├── db/
│   ├── database.py                # SQLite init + session factory
│   └── models.py                  # SQLModel tables
├── core/
│   ├── event_bus.py               # Async pub/sub
│   ├── throttler.py               # Metrics throttler (V2)
│   └── paths.py                   # App data directory management
└── tests/
    ├── test_schemas.py
    ├── test_database.py
    ├── test_event_bus.py
    └── test_throttler.py

frontend/src/types/generated/
├── index.ts                       # Generated: all types
├── TrainingConfig.ts              # Generated
├── DiagnosticEvent.ts             # Generated
└── ...                            # Generated from each schema
```

### Expected Outcome
- `python schemas/gen-types.py` produces valid TypeScript types matching the Pydantic models.
- Backend starts and creates `~/.neuralforge/data.db` with all tables.
- Event bus can broadcast typed events to multiple subscribers.
- Throttler correctly rate-limits a high-frequency event stream.
- All unit tests pass.

---

## Chapter 3: ML Engine (Training Worker Process)

**Goal:** Build the PyTorch Lightning training engine that runs as a standalone OS process, communicates with the job manager via local IPC (stdio pipe), and supports the full lifecycle (start, pause, resume, stop, crash-safe checkpointing).

### Tasks

| # | Task | Details |
|---|------|---------|
| 3.1 | **Worker IPC protocol** | Define the IPC message format (JSON lines over stdin/stdout or a loopback socket). Message types: `config` (job manager → worker), `metrics` (worker → manager), `heartbeat` (worker → manager), `command` (manager → worker: pause/resume/stop), `status` (worker → manager: started/completed/failed). |
| 3.2 | **Worker entry point** | Flesh out `ml-engine/worker_main.py`: parse config from IPC, instantiate the training runner, start the heartbeat loop, handle graceful shutdown signals. |
| 3.3 | **Base LightningModule wrapper** | `ml-engine/core/base_module.py`: `BaseTrainingModule(LightningModule)` with standard `training_step`, `validation_step`, `configure_optimizers`. |
| 3.4 | **Model templates — Beginner set** | `ml-engine/templates/`: `classification.py` (MLP), `regression.py`, `image_cnn.py` (simple CNN). Each returns a configured `BaseTrainingModule`. |
| 3.5 | **Model templates — Expert extensions** | `ml-engine/templates/custom.py`: raw `nn.Module` access. |
| 3.6 | **Dataset loaders** | `ml-engine/data/loaders.py`: load from CSV, image folders, PyTorch datasets. Train/val split. Wrap in `DataLoader`s. |
| 3.7 | **Lightning Callbacks for IPC emission** | `ml-engine/core/callbacks.py`: `MetricsCallback(Callback)` that hooks `on_train_batch_end`, `on_validation_epoch_end`, etc. and writes `MetricsEvent` JSON to the IPC channel (not to an in-process queue — this is a separate process now). Also a `HeartbeatCallback` that emits periodic heartbeats. |
| 3.8 | **Crash-safe checkpointing (V2 enhanced)** | `ml-engine/core/checkpointing.py`: save model weights + optimizer state + LR scheduler state + dataloader/sampler position + RNG state (V2 Section 6.1). Configurable cadence (per-epoch or every N steps). Graceful shutdown writes a checkpoint before exit. |
| 3.9 | **Training runner** | `ml-engine/core/runner.py`: orchestrates build model → build dataloaders → attach callbacks → instantiate `Trainer` → `trainer.fit()`. Supports pause (`trainer.should_stop`) and resume (from checkpoint). |
| 3.10 | **Export pipeline with fallback (V2 new)** | `ml-engine/export/exporter.py`: attempt ONNX/TorchScript, catch conversion failures, fall back to raw `.ckpt` with a clear error message naming the unsupported operation (V2 Section 8.1). |
| 3.11 | **Unit tests** | Test: worker IPC protocol roundtrip, template instantiation, callback event emission, checkpoint save/restore, export with fallback (force a failure). All with CPU-only PyTorch, tiny synthetic datasets. |

### Files Created / Modified

```
ml-engine/
├── worker_main.py                 # MODIFIED: full entry point
├── core/
│   ├── base_module.py             # BaseTrainingModule
│   ├── callbacks.py               # MetricsCallback, HeartbeatCallback
│   ├── checkpointing.py           # Crash-safe checkpoint (V2 enhanced)
│   ├── runner.py                  # TrainingRunner
│   └── ipc.py                     # IPC protocol: send/receive JSON lines
├── data/
│   └── loaders.py                 # Dataset loading
├── templates/
│   ├── classification.py
│   ├── regression.py
│   ├── image_cnn.py
│   └── custom.py
├── export/
│   └── exporter.py                # Export with fallback (V2)
└── tests/
    ├── test_worker_ipc.py
    ├── test_base_module.py
    ├── test_callbacks.py
    ├── test_checkpointing.py
    ├── test_runner.py
    └── test_exporter.py
```

### Expected Outcome
- `python worker_main.py` can be spawned as a subprocess, receive a config over stdin, train a classification model on a synthetic dataset for 2 epochs, emit metrics + heartbeats over stdout, write a crash-safe checkpoint, and exit cleanly.
- Resume from checkpoint restores exact training state (optimizer, scheduler, RNG).
- Export attempts ONNX, falls back to raw checkpoint on failure with a descriptive error.
- All tests pass with CPU-only PyTorch.

---

## Chapter 4: Backend API, Job Manager & WebSocket Layer

**Goal:** Build the API process: REST endpoints, auth middleware, WebSocket broadcaster, and the **job manager** that spawns/monitors/kills training worker processes (V2's key architectural change).

### Tasks

| # | Task | Details |
|---|------|---------|
| 4.1 | **Auth system (V2 new)** | `backend/api/auth/`: generate a random token at app startup, expose it via a Tauri IPC command (not over the network). Middleware validates the token on every REST request and WebSocket handshake. Origin check against the app's webview origin. Server binds to `127.0.0.1` only. |
| 4.2 | **Dataset API router** | `backend/api/routers/datasets.py`: `POST /datasets/import`, `GET /datasets`, `GET /datasets/{id}`, `DELETE /datasets/{id}`. |
| 4.3 | **Job API router** | `backend/api/routers/jobs.py`: `POST /jobs`, `GET /jobs`, `GET /jobs/{id}`, `POST /jobs/{id}/pause`, `POST /jobs/{id}/resume`, `POST /jobs/{id}/stop`, `DELETE /jobs/{id}`. |
| 4.4 | **Config API router** | `backend/api/routers/configs.py`: `GET /config/schema` (returns JSON Schema with field metadata), `POST /config/validate`. |
| 4.5 | **Export API router** | `backend/api/routers/exports.py`: `POST /jobs/{id}/export`, `GET /exports`, `GET /exports/{id}/download`. |
| 4.6 | **WebSocket broadcaster** | `backend/api/ws/broadcaster.py`: WebSocket at `/ws`, token-authenticated, receives throttled events from the job manager, forwards to connected clients. Handles multiple concurrent clients. |
| 4.7 | **Job manager — process spawner (V2 key change)** | `backend/jobs/manager.py`: spawn a training worker as a separate OS process (subprocess), send config over IPC, receive metrics/heartbeats over IPC, republish events on the event bus. Track active workers by PID. |
| 4.8 | **Job manager — heartbeat monitor (V2 new)** | `backend/jobs/heartbeat.py`: async task that checks heartbeat timestamps in SQLite. If a worker misses heartbeats beyond a threshold, mark job as `failed`, capture exit code/traceback, emit `CrashEvent`. |
| 4.9 | **Job manager — crash isolation (V2 new)** | When a worker process dies, the job manager detects it via process exit + missed heartbeat, persists a clean `failed` state with last checkpoint path and captured error, and emits a crash event distinct from diagnostic events. |
| 4.10 | **Metrics throttling integration** | Wire the throttler (from Ch 2) between job manager IPC reader and the WebSocket broadcaster. Raw events at full frequency → throttled to ~5–10 Hz for the UI. Coarser sampling written to SQLite for later inspection. |
| 4.11 | **CORS & middleware** | Configure CORS for Tauri origins + dev server. Request logging. |
| 4.12 | **Integration tests** | Full flow: import dataset → create job → job manager spawns worker subprocess → receive WebSocket events → worker completes → export. Also test: worker crash → clean `failed` state → UI notified. |

### Files Created / Modified

```
backend/
├── api/
│   ├── main.py                    # MODIFIED: mount routers, auth, CORS, bind 127.0.0.1
│   ├── auth/
│   │   ├── __init__.py
│   │   └── token.py               # Token generation, validation, origin check
│   ├── routers/
│   │   ├── __init__.py
│   │   ├── datasets.py
│   │   ├── jobs.py
│   │   ├── configs.py
│   │   └── exports.py
│   └── ws/
│       ├── __init__.py
│       └── broadcaster.py         # WebSocket event broadcaster
├── jobs/
│   ├── __init__.py
│   ├── manager.py                 # Process spawner + IPC reader
│   └── heartbeat.py               # Heartbeat monitor + crash detection
└── tests/
    ├── test_auth.py
    ├── test_api_datasets.py
    ├── test_api_jobs.py
    ├── test_ws_broadcaster.py
    ├── test_job_manager.py
    ├── test_heartbeat.py
    └── test_integration_full_flow.py
```

### Expected Outcome
- All REST endpoints functional (auto-docs at `/docs`).
- Auth token required for all API access — unauthenticated requests rejected.
- Creating a job spawns a separate OS process; killing it doesn't crash the API.
- WebSocket receives throttled metric updates during training.
- Worker crash → clean `failed` job state with error info → UI notified via WebSocket.
- Integration tests confirm the full lifecycle including crash recovery.

---

## Chapter 5: Frontend Shell & Design System

**Goal:** Build the React app shell — routing, global state, design system, auth integration, and shared layout. No training functionality yet.

> [!NOTE]
> This chapter can start in parallel with Chapters 2–4.

### Tasks

| # | Task | Details |
|---|------|---------|
| 5.1 | **Design system & theme** | Configure shadcn theme tokens, dark-mode-first palette, typography. Set up core shadcn components (Button, Card, Dialog, Tabs, Select, Input, Badge, etc.). |
| 5.2 | **Mode Context** | `src/context/ModeContext.tsx`: `{ mode: 'beginner' \| 'expert', setMode }`, persisted to `localStorage`. |
| 5.3 | **App layout & routing** | Routes: `/` (Dashboard), `/datasets`, `/train/new`, `/train/:id`, `/jobs`, `/exports`, `/settings`. Shared `AppLayout` with sidebar, header (mode toggle), content area. |
| 5.4 | **API client module (token-aware — V2)** | `src/lib/api.ts`: typed API client wrapping `fetch`. Retrieves auth token from Tauri IPC at app startup, attaches to all requests. |
| 5.5 | **WebSocket client module (token-aware — V2)** | `src/lib/ws.ts`: WebSocket client with auto-reconnect. Sends auth token as subprotocol/header. Exposes `useTrainingEvents(jobId)` hook. |
| 5.6 | **Placeholder pages** | Stub pages for each route. |
| 5.7 | **Onboarding flow** | First-run modal: pick Learning Ground or Accelerator. |
| 5.8 | **Mode toggle component** | Header toggle with confirmation dialog. |
| 5.9 | **Crash/error surface (V2 new)** | `src/components/shared/CrashNotice.tsx`: a distinct UI state for "worker process died" — visually different from diagnostic warnings. Shows: what happened, last checkpoint, recoverable state. |

### Files Created / Modified

```
frontend/src/
├── context/
│   └── ModeContext.tsx
├── components/
│   ├── shared/
│   │   ├── AppLayout.tsx
│   │   ├── Sidebar.tsx
│   │   ├── Header.tsx
│   │   ├── ModeToggle.tsx
│   │   ├── Onboarding.tsx
│   │   └── CrashNotice.tsx        # V2 new: worker crash surface
│   ├── beginner/
│   └── expert/
├── pages/
│   ├── Dashboard.tsx
│   ├── Datasets.tsx
│   ├── NewTrainingJob.tsx
│   ├── LiveTraining.tsx
│   ├── JobHistory.tsx
│   ├── Exports.tsx
│   └── Settings.tsx
├── lib/
│   ├── api.ts                     # Token-aware API client
│   ├── ws.ts                      # Token-aware WebSocket client
│   └── utils.ts                   # cn() helper
├── types/generated/               # Auto-generated from /schemas
├── App.tsx
├── main.tsx
└── index.css
```

### Expected Outcome
- Professional dark-mode UI renders in the Tauri window.
- Sidebar navigation works across all routes.
- Onboarding modal appears on first run.
- API and WebSocket clients are token-aware (retrieve token from Tauri IPC).

---

## Chapter 6: Live Training View & Job Management UI

**Goal:** Wire the frontend to the backend — full training lifecycle from the user's perspective.

### Tasks

| # | Task | Details |
|---|------|---------|
| 6.1 | **Dataset management page** | Import (via Tauri file dialog), list, preview, delete. |
| 6.2 | **Training config form — mode-aware** | Dynamic form generated from `GET /config/schema`. Beginner: curated subset with guardrails. Expert: full schema. Uses generated TypeScript types from `/schemas`. |
| 6.3 | **New Training Job page** | Dataset selector → config form → validation → start → redirect to live view. |
| 6.4 | **Live Training View** | WebSocket subscription. Real-time charts (Recharts). Throttled metrics (V2: UI renders at ~5–10 Hz, not raw step frequency). Throughput display. Job status. Pause/resume/stop controls. **Crash state handling** (V2): distinct from "training diverged," shows last checkpoint info and resume option. |
| 6.5 | **Job History page** | List jobs, filter by status (including `failed` with crash info). |
| 6.6 | **Exports page** | List exports, open in file manager. |
| 6.7 | **Tauri integration** | Native file dialogs, `shell.open()`, auth token retrieval via IPC. |

### Expected Outcome
- Full flow: import dataset → configure → train → watch live curves → complete → export.
- Worker crash during training → clean "failed" state shown in UI with recovery options.

---

## Chapter 7: Diagnostic Engine

**Goal:** Build the rule-based diagnostic engine with V2 improvements: scale-normalized thresholds, minimum-evidence windows, and calibration feedback logging.

### Tasks

| # | Task | Details |
|---|------|---------|
| 7.1 | **Diagnostic rule interface** | `backend/diagnostics/base.py`: abstract `DiagnosticRule` with `check(metrics_window, run_stats) -> Optional[DiagnosticEvent]`. `run_stats` provides the run's own early-training statistics for scale normalization (V2). |
| 7.2 | **Scale-normalized thresholds (V2 new)** | `backend/diagnostics/normalization.py`: compute baseline statistics from first-epoch metrics (mean, range, variance). Rules use relative thresholds (e.g., "no improvement > X% of first-epoch range in N steps") not absolute constants. |
| 7.3 | **Minimum-evidence window (V2 new)** | Rules require a pattern to hold over a configurable rolling window (not a single step) before firing. Reduces false-positive Mentor Card interruptions. |
| 7.4 | **Implement core rules** | `backend/diagnostics/rules/`: `overfitting.py`, `underfitting.py`, `lr_too_low.py`, `lr_too_high.py`, `data_issue.py`. All using scale-normalized thresholds and windowed evidence. |
| 7.5 | **Rule registry** | `backend/diagnostics/registry.py`: load, enable/disable, `run_all()`. |
| 7.6 | **Diagnostic engine service** | `backend/diagnostics/engine.py`: subscribes to the throttled event stream from the job manager (runs in the API process, not the worker — V2 design), runs rules, publishes diagnostic events. |
| 7.7 | **Calibration feedback storage (V2 new)** | Persist `CalibrationFeedback` records. Expose per-rule accuracy stats. |
| 7.8 | **Mentor explanation templates** | YAML files mapping rule IDs to beginner-friendly explanations + one-click fix actions. |
| 7.9 | **Unit tests** | Test each rule with synthetic metric sequences, scale normalization, windowed evidence, calibration feedback. |

### Expected Outcome
- Diagnostic engine runs in the API process, observing the throttled metric stream.
- Scale-normalized thresholds adapt to each run's own loss magnitude.
- Minimum-evidence windows prevent single-step noise from triggering alerts.
- Calibration feedback stored locally, per-rule accuracy visible.

---

## Chapter 8: Dual-Mode UI (Mentor Card & Insights Panel)

**Goal:** The two presentation layers for diagnostic events, plus the V2 calibration feedback control.

### Tasks

| # | Task | Details |
|---|------|---------|
| 8.1 | **Mentor Card** | Modal/slide-over with: "What happened," "Why," "Suggested fix" + one-click apply. Optional pause. Warm, non-intimidating design. |
| 8.2 | **Mentor Card — feedback control (V2 new)** | Thumbs-down affordance: "This diagnosis didn't match what was happening." Writes to local calibration log. |
| 8.3 | **Mentor Card — one-click fix** | Apply config mutation, optionally restart run. |
| 8.4 | **Insights Panel** | Collapsible log of diagnostic events. Never interrupts. |
| 8.5 | **Event routing by mode** | Mode context determines which component renders diagnostic events. |
| 8.6 | **Diagnostic event history** | Timeline on Job Detail page. |
| 8.7 | **Settings: mentor behavior + calibration stats** | Pause toggle, diagnostic sensitivity, per-rule accuracy display (V2). |
| 8.8 | **Visual & UX polish** | Warm tone for Mentor Card, subtle for Insights Panel. |

### Expected Outcome
- Beginner mode: Mentor Card with feedback control. Expert mode: Insights Panel.
- Calibration feedback persists locally, per-rule accuracy shown in Settings.

---

## Chapter 9: Expert-Only Features (Optuna & Advanced Config)

**Goal:** Expert-exclusive features with V2 guardrails: sequential search by default, time estimates, pruning.

### Tasks

| # | Task | Details |
|---|------|---------|
| 9.1 | **Optuna integration** | `ml-engine/search/optuna_search.py`: sequential trials by default (V2), `MedianPruner` enabled, SQLite storage. |
| 9.2 | **Search budget display (V2 new)** | Live estimated total search time (running average trial time × remaining trials). |
| 9.3 | **Search API endpoints** | `POST /search`, `GET /search/{id}`, `POST /search/{id}/stop`, `GET /search/{id}/trials`. |
| 9.4 | **Hyperparameter Search UI** | Expert-only page: search space config, live trial progress, time estimate display, parallel coordinates chart, "Train with best params" button. |
| 9.5 | **Parallel trials opt-in (V2 new)** | Gated on detected CPU cores / GPU memory. Not default. |
| 9.6 | **Full config editor** | JSON editing, import/export, presets. |
| 9.7 | **Mode-gated routing** | Expert-only routes redirect in beginner mode. |

### Expected Outcome
- Sequential Optuna search with pruning and live time estimates.
- Parallel trials available as explicit opt-in with hardware detection.

---

## Chapter 10: Packaging, CI & Polish

**Goal:** Package for distribution (CPU + GPU installer variants), CI/CD, and final polish.

### Tasks

| # | Task | Details |
|---|------|---------|
| 10.1 | **PyInstaller `--onedir` for API process** | Bundle `backend/` + `schemas/` (no PyTorch) into an `--onedir` output. |
| 10.2 | **PyInstaller `--onedir` for training worker** | Bundle `ml-engine/` + `schemas/` + PyTorch CPU into an `--onedir` output. |
| 10.3 | **Tauri sidecar config (production)** | Register both binaries in `externalBin` with target-triple suffixes. |
| 10.4 | **Tauri build & installers** | `.msi`, `.dmg`, `.AppImage`/`.deb`. Test cold start. |
| 10.5 | **GPU installer variant (V2 new)** | Separate installer with CUDA PyTorch (e.g., `NeuralForge-Setup-cuda.exe`). Runtime GPU detection with CPU fallback and visible message. |
| 10.6 | **GitHub Actions CI** | Schema-drift check (`schema:check` fails if generated types are stale — V2 enforced). Pinned Python + PyTorch versions. Matrix build: CPU + GPU × OS. Smoke tests before release attachment. |
| 10.7 | **Dependency lockfile (V2 new)** | `uv.lock` or pinned `requirements.txt` checked into CI. |
| 10.8 | **Code signing** | Apple notarization, Windows Authenticode. |
| 10.9 | **Dashboard, Settings, error handling** | Full implementations + global error boundary. |
| 10.10 | **Documentation** | README, CONTRIBUTING, dev guide. |
| 10.11 | **Accessibility & responsive polish** | Keyboard nav, ARIA, focus management. |

### Expected Outcome
- Tagged release → CI builds CPU and GPU installers for all 3 OSes.
- Schema drift blocks the build.
- Each installer works from cold start with no external dependencies.

---

## Summary: Execution Order

| Phase | Chapters | Can Parallelize? | Estimate |
|-------|----------|-------------------|----------|
| **Foundation (finish)** | Ch 1 | No | 1 day |
| **Schema + Data** | Ch 2 | No | 2–3 days |
| **ML Engine** | Ch 3 | No | 3–4 days |
| **Backend API** | Ch 4 | No | 3–4 days |
| **Frontend Shell** | Ch 5 (parallel w/ Ch 2–4) | Yes | 2–3 days |
| **Integration** | Ch 6 (needs Ch 4 + 5) | No | 2–3 days |
| **Diagnostics** | Ch 7 → Ch 8 | Sequential | 3–4 days |
| **Expert Features** | Ch 9 | No | 2–3 days |
| **Ship** | Ch 10 | No | 3–4 days |
| **Total** | | | **~20–28 days** |

---

## Key V2 Changes Summary (vs. V1 Plan)

| Change | V1 Plan | V2 Plan | Chapters Affected |
|--------|---------|---------|-------------------|
| Training process | asyncio task inside FastAPI | Separate OS process per job | Ch 3, 4 |
| Schema management | Hand-maintained in Python + TS | Pydantic → codegen → TS, CI-enforced | Ch 1, 2 |
| New `/schemas` directory | Didn't exist | Source-of-truth Pydantic package | Ch 1, 2 |
| Backend PyTorch deps | Included | Explicitly excluded | Ch 1, 4 |
| Auth on localhost API | None | Random token via Tauri IPC | Ch 4, 5 |
| Worker crash detection | N/A (in-process) | Heartbeat monitor + exit code capture | Ch 3, 4 |
| Metrics delivery | Raw per-step to WebSocket | Throttled (5–10 Hz) with bounded queue | Ch 2, 4, 6 |
| Diagnostic thresholds | Fixed absolute constants | Scale-normalized to run's own stats | Ch 7 |
| Diagnostic evidence | Single-step trigger | Minimum-evidence rolling window | Ch 7 |
| Calibration feedback | None | Local "this was wrong" log per rule | Ch 7, 8 |
| Optuna defaults | Unspecified | Sequential, with pruning + time estimate | Ch 9 |
| PyInstaller mode | `--onefile` | `--onedir` | Ch 10 |
| GPU build | First-run fetcher option | Separate installer variant, never network | Ch 10 |
| Backend directory | `backend/app/api/` | `backend/api/routers/` + `api/auth/` | Ch 1 |
| Crash UI | None | Distinct from diagnostics | Ch 5, 6 |
