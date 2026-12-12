# Task Tracker — NeuralForge (V2 Architecture)

## Chapter 1: Foundation & Scaffolding (Finish + Fix)
- [x] 1.1 Initialize Tauri 2.x project
- [x] 1.2 Restructure to match repo layout
- [x] 1.2b Apply V2 backend directory restructuring (`backend/app/` → `backend/api/routers/` + `api/auth/`)
- [x] 1.3 Frontend: install core dependencies (Tailwind, Recharts, react-router, etc.)
- [x] 1.3b Complete frontend foundation (CSS setup, shadcn init, utils.ts)
- [x] 1.4 Fix backend `pyproject.toml` (remove PyTorch deps, add schemas dep)
- [x] 1.5 ML Engine: initialize Python package
- [x] 1.5b Add `worker_main.py` entry point (stub)
- [x] 1.6 Create `/schemas` directory (V2 new — Pydantic source-of-truth)
- [x] 1.7 Configure Tauri sidecar (dual binary: API + worker)
- [x] 1.8 Update root scripts (add schema:gen, schema:check)
- [x] 1.9 Add .gitignore, LICENSE, CONTRIBUTING.md, CODE_OF_CONDUCT.md, README.md
- [x] 1.10 Git init + initial commit

## Chapter 2: Schema Layer & Data Layer
- [x] 2.1 Define Pydantic schemas (TrainingConfig, DatasetMeta, events)
- [x] 2.2 Build codegen script (Pydantic → JSON Schema → TypeScript)
- [x] 2.3 Create schemas/pyproject.toml (installable package)
- [x] 2.4 Define SQLModel database models (Job, MetricSnapshot, DiagnosticEvent, CalibrationFeedback, WorkerHeartbeat)
- [x] 2.5 Database initialization (SQLite at ~/.neuralforge/)
- [x] 2.6 Internal event bus (async pub/sub, typed events incl. CrashEvent)
- [x] 2.7 Metrics throttler (V2: bounded queue, drop-oldest, ~5-10 Hz)
- [x] 2.8 App data directory management
- [x] 2.9 Unit tests

## Chapter 3: ML Engine (Training Worker Process)
- [x] 3.1 Worker IPC protocol (JSON lines over stdin/stdout)
- [x] 3.2 Worker entry point (flesh out worker_main.py)
- [x] 3.3 Base LightningModule wrapper
- [x] 3.4 Model templates — Beginner set (classification, regression, CNN)
- [x] 3.5 Model templates — Expert extensions (custom nn.Module)
- [x] 3.6 Dataset loaders
- [x] 3.7 Lightning Callbacks for IPC emission + HeartbeatCallback
- [x] 3.8 Crash-safe checkpointing (V2: full state save including RNG, sampler)
- [x] 3.9 Training runner
- [x] 3.10 Export pipeline with fallback (V2: catch conversion failures, fall back to .ckpt)
- [x] 3.11 Unit tests

## Chapter 4: Backend API, Job Manager & WebSocket Layer
- [x] 4.1 Auth system (V2: token gen at startup, Tauri IPC, origin check, 127.0.0.1 only)
- [x] 4.2 Dataset API router
- [x] 4.3 Job API router
- [x] 4.4 Config API router
- [x] 4.5 Export API router
- [x] 4.6 WebSocket broadcaster (token-authenticated)
- [x] 4.7 Job manager — process spawner (V2: subprocess per job)
- [x] 4.8 Job manager — heartbeat monitor (V2: missed heartbeat → failed)
- [x] 4.9 Job manager — crash isolation (V2: clean failed state + traceback)
- [x] 4.10 Metrics throttling integration
- [x] 4.11 CORS & middleware
- [x] 4.12 Integration tests (including crash recovery)

## Chapter 5: Frontend Shell & Design System
- [x] 5.1 Design system & theme
- [x] 5.2 Mode Context
- [x] 5.3 App layout & routing
- [x] 5.4 API client module (token-aware — V2)
- [x] 5.5 WebSocket client module (token-aware — V2)
- [x] 5.6 Placeholder pages
- [x] 5.7 Onboarding flow
- [x] 5.8 Mode toggle component
- [x] 5.9 Crash/error surface (V2 new: distinct from diagnostics)

## Chapter 6: Live Training View & Job Management UI
- [x] 6.1 Dataset management page
- [x] 6.2 Training config form — mode-aware (uses generated types)
- [x] 6.3 New Training Job page
- [x] 6.4 Live Training View (throttled metrics, crash state handling)
- [x] 6.5 Job History page (incl. failed/crashed jobs)
- [x] 6.6 Exports page
- [x] 6.7 Tauri integration (file dialogs, shell.open, IPC token)

## Chapter 7: Diagnostic Engine
- [x] 7.1 Diagnostic rule interface
- [x] 7.2 Scale-normalized thresholds (V2: relative to run's own early stats)
- [x] 7.3 Minimum-evidence window (V2: rolling window, not single-step)
- [x] 7.4 Implement core rules (overfitting, underfitting, LR, data issues)
- [x] 7.5 Rule registry
- [x] 7.6 Diagnostic engine service (runs in API process — V2)
- [x] 7.7 Calibration feedback storage (V2: local per-rule accuracy)
- [x] 7.8 Mentor explanation templates
- [x] 7.9 Unit tests

## Chapter 8: Dual-Mode UI (Mentor Card & Insights Panel)
- [x] 8.1 Mentor Card component
- [x] 8.2 Mentor Card — feedback control (V2: "this was wrong" thumbs-down)
- [x] 8.3 Mentor Card — one-click fix
- [x] 8.4 Insights Panel component
- [x] 8.5 Event routing by mode
- [x] 8.6 Diagnostic event history
- [x] 8.7 Settings: mentor behavior + calibration stats (V2)
- [x] 8.8 Visual & UX polish

## Chapter 9: Expert-Only Features (Optuna & Advanced Config)
- [x] 9.1 Optuna integration (sequential default, pruning — V2)
- [x] 9.2 API integration (start/stop/resume Optuna study)
- [x] 9.3 UI additions (Hyperparameter tuning mode, param bounds UI)

## Chapter 10: Packaging, CI & Polish
- [x] 10.1 PyInstaller Spec (backend)
- [x] 10.2 Tauri tauri.conf.json (sidecar config)
- [x] 10.3 GitHub Actions CI pipeline
- [x] 10.4 README & Documentation
- [x] 10.5 GPU installer variant (V2: separate installer, not first-run fetch)
- [x] 10.6 GitHub Actions CI (schema-drift check, pinned deps, smoke tests)
- [x] 10.7 Dependency lockfile (V2: uv.lock or pinned requirements.txt)
- [x] 10.8 End-to-end QA passigning
- [ ] 10.9 Dashboard, Settings, error handling
- [ ] 10.10 Documentation
- [ ] 10.11 Accessibility & responsive polish
