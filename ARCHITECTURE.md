# Architecture Overview

> Local-first, dual-mode AI model training platform — **Learning Ground** (beginners) and **Accelerator** (experts) on one shared engine, running entirely offline.

This document is the technical reference for contributors and maintainers. It covers the system architecture, the dual-mode design pattern, data flow, packaging, and repo structure. Replace the title above with the project's actual name once decided.

---

## 1. Goals & Non-Goals

**Goals**
- Runs 100% locally — no network calls required to train, evaluate, or export a model.
- Single installer per OS (Windows / macOS / Linux), no manual Python setup required for end users.
- One training engine and one config schema shared by both modes — no behavioral drift between them.
- Beginner mode actively teaches; Expert mode never interrupts.
- Free and open source (MIT or Apache 2.0).

**Non-Goals (v1)**
- Distributed / multi-node training.
- Cloud sync, telemetry, or account systems.
- Training models beyond what a single local machine (CPU or single GPU) can reasonably handle.
- Full AutoML — Expert mode exposes hyperparameter search tools (Optuna) but doesn't aim to fully automate model selection.

---

## 2. Tech Stack

| Layer | Choice | Why |
|---|---|---|
| Desktop shell | **Tauri 2.x** (Rust) | Uses the OS's native WebView instead of bundling Chromium — far smaller installer and lower idle memory than Electron, which matters when the same machine is also running model training. Stricter capability/permission model is a real security advantage for an app touching local files and user data. |
| Frontend | **React + TypeScript + Tailwind + shadcn/ui** | Component-driven UI, easy to gate by mode via a shared context. |
| Charts | **Recharts** or **Plotly.js** | Live training curves over the WebSocket stream. |
| Backend | **Python + FastAPI**, run as a Tauri **sidecar** process | FastAPI gives async REST + native WebSocket support out of the box; the sidecar pattern lets Tauri spawn/manage/kill it automatically so the user never sees a "server." |
| ML engine | **PyTorch** + **PyTorch Lightning** | Lightning's `Trainer`/callback hooks give clean, non-invasive points to tap training-loop events for diagnostics, without polluting core training code. |
| Hyperparameter search (Expert mode) | **Optuna** | Local, lightweight, good visualization of trial history. |
| Local state | **SQLite** (via SQLModel) | Job history, run configs, metrics snapshots, dataset metadata. |
| Local data | Plain filesystem under the app's user-data directory | Raw datasets, checkpoints, exported models. |
| Packaging | **PyInstaller** (Python → single binary) + **`tauri-action`** (CI) | Standard, well-documented pattern for bundling a full Python + PyTorch stack as a Tauri sidecar binary. |
| Optional, opt-in | **Ollama / llama.cpp** | A local LLM for richer, conversational mentor explanations — not a hard dependency. |

---

## 3. System Architecture

```mermaid
flowchart TB
    subgraph Shell["Tauri desktop app (single installer, fully offline)"]
        direction LR
        subgraph FE["Web UI — React + Tailwind"]
            UI["Dual-mode interface<br/>(Learning Ground / Accelerator)"]
        end
        subgraph BE["Python sidecar — FastAPI"]
            API["REST + WebSocket API"]
            Engine["PyTorch / Lightning training engine"]
            Diag["Diagnostic engine"]
            API --- Engine
            Engine --- Diag
        end
        FE <-- "localhost REST + WebSocket" --> BE
    end
    BE --> Disk[("Local disk<br/>SQLite + datasets + checkpoints")]
```

**Why a sidecar instead of embedding Python directly in Rust:** the entire ML ecosystem (PyTorch, Lightning, Optuna, dataset tooling) is Python-native. Tauri's Rust layer stays thin — spawn/manage the sidecar process, handle native file dialogs, and own window/OS integration. All the "hard logic" lives in the Python process behind a local HTTP/WebSocket boundary, which also means the frontend and backend can be developed, tested, and even swapped somewhat independently.

**Why no Celery/Redis:** this is a single-user, single-machine app. A background `asyncio` task inside FastAPI, with job state persisted to SQLite so a run survives an app restart, is sufficient. The same event stream that drives the live charts also drives diagnostics — see Section 5.

---

## 4. Component Breakdown

### 4.1 Frontend (`/frontend`)
- **Mode Context** — a single global state (`'beginner' | 'expert'`), set at onboarding or toggled anytime. Nearly every screen reads from it; very few screens are *forked* by it (see Section 5).
- **Shared config schema** — both modes write to the same underlying training-job config object. Beginner mode renders a curated subset of fields with guardrails and sane defaults; Expert mode renders the full schema. This is what lets a user toggle modes mid-project without losing or duplicating state.
- **Live training view** — WebSocket-driven charts (loss/accuracy curves, throughput, resource usage).
- **Mentor Card** (beginner-only component) — modal/inline card triggered by diagnostic events.
- **Insights panel** (expert-only component) — collapsible log of the same diagnostic events, non-blocking.

### 4.2 Backend (`/backend`)
- **API layer** — FastAPI routers for: dataset import, job creation/control (start/pause/stop), config CRUD, export.
- **WebSocket broadcaster** — pushes step-level metrics and diagnostic events to connected clients.
- **Training engine** — Lightning `Trainer` wrapping user-selected architectures; emits structured events (`on_train_batch_end`, `on_validation_epoch_end`, etc.) onto an internal event bus.
- **Diagnostic engine** — subscribes to the same event bus, runs **on a separate async task**, never blocks the training loop. See Section 5.
- **Job manager** — tracks run state in SQLite; supports resume-after-crash.

### 4.3 ML Engine (`/ml-engine`)
- Model templates (a small curated set for Beginner mode: classification, regression, simple CNN/transformer fine-tune; the same templates plus raw architecture access for Expert mode).
- Optuna integration for hyperparameter search (Expert mode).
- Export pipeline: ONNX / TorchScript / raw checkpoint, depending on target use.

### 4.4 Data Layer
- **SQLite** — job history, hyperparameter configs, metric snapshots, diagnostic event log.
- **Filesystem** — `~/.{app-name}/datasets/`, `~/.{app-name}/checkpoints/`, `~/.{app-name}/exports/`.

---

## 5. Dual-Mode System: Mentor vs. Expert Flow

**Core principle: one training engine, one diagnostic engine, two presentation layers.** The mentor is an *observer*, not a *gatekeeper* — it never sits inside the training loop itself.

```mermaid
flowchart TB
    A["Training loop<br/>emits step events"] --> B["Diagnostic engine<br/>matches failure patterns"]
    B --> C["Beginner mode<br/>Pauses run, explains cause + fix"]
    B --> D["Expert mode<br/>Logged to insights panel,<br/>never interrupts training"]
```

### 5.1 Diagnostic engine
A rule-based pattern matcher watching the metric stream — not a black box, and not initially an LLM. Example rules:

| Pattern | Signal | Diagnosis |
|---|---|---|
| Train/val accuracy gap widening | `train_acc - val_acc` trending up | Overfitting |
| Both losses high and flat | High bias, low capacity | Underfitting |
| Loss flat/not decreasing | Learning rate too low, or LR scheduler misconfigured | LR too low |
| Loss diverging or NaN | Learning rate too high, bad init, or unstable gradients | LR too high / exploding gradients |
| Validation metric stuck near chance | Possible class imbalance or label noise | Data issue |

This mirrors the approach used in academic auto-tuning tools (e.g. DNN-Tuner), which detect overfitting by correlating train/val accuracy and loss trends, and detect learning-rate problems from loss trajectory — all from outside the training loop, by watching the metric stream.

### 5.2 Beginner mode behavior
On a flagged event:
1. Optionally pause the run (configurable — some users prefer to keep training while reading).
2. Surface a **Mentor Card**: what happened → why it happened in plain language → a one-click fix that edits the run config and (optionally) reruns.
3. Log the event to run history so it's revisitable later.

### 5.3 Expert mode behavior
On the same flagged event:
1. No pause, no modal — ever.
2. A row is appended to the collapsible **Insights panel**.
3. That's it. The expert can ignore it entirely or glance at it; nothing about the training run changes.

### 5.4 Performance notes
- Diagnostics run on a separate async task reading from the same event queue the WebSocket broadcaster reads from. Expert mode is zero-overhead *in feel* even though the same checks run underneath.
- Mentor explanation copy is template-based per failure pattern by default — clearer to trust and easier to debug than free-form generation. An optional local LLM (Ollama/llama.cpp) can later generate more conversational, context-aware explanations, strictly opt-in.

---

## 6. Training Job Lifecycle

```mermaid
sequenceDiagram
    participant UI as Web UI
    participant API as FastAPI
    participant Eng as Training Engine
    participant Diag as Diagnostic Engine
    participant DB as SQLite

    UI->>API: POST /jobs (config)
    API->>DB: persist job (status: queued)
    API->>Eng: start training (async task)
    loop each step/epoch
        Eng->>API: emit metrics event
        API->>UI: WebSocket: metrics update
        Eng->>Diag: emit metrics event
        Diag->>Diag: pattern match
        alt issue detected
            Diag->>API: emit diagnostic event
            API->>UI: WebSocket: diagnostic event
            Note over UI: Beginner: Mentor Card<br/>Expert: Insights panel row
        end
    end
    Eng->>API: job complete
    API->>DB: persist final metrics + checkpoint path
    API->>UI: WebSocket: job complete
```

---

## 7. Packaging & Distribution

1. **Python build:** `pyinstaller --onefile` packages the FastAPI app, PyTorch, Lightning, and all dependencies into a single platform-specific binary.
2. **Tauri sidecar config:** the PyInstaller binary is registered under `tauri.conf.json → bundle.externalBin`, with the target-triple suffix per platform (e.g. `bin/python-x86_64-pc-windows-msvc.exe`).
3. **Tauri build:** `tauri build` compiles the Rust shell + bundles the frontend + bundles the sidecar binary into native installers (`.msi`, `.dmg`, `.AppImage`/`.deb`).
4. **CI:** GitHub Actions matrix build using `tauri-action` across Windows/macOS/Linux runners, triggered on tagged releases, with artifacts attached directly to GitHub Releases.
5. **Code signing:** budget time for Apple notarization and Windows Authenticode — unsigned installers trigger OS warnings that significantly hurt adoption with non-technical Beginner-mode users especially.
6. **CPU vs GPU builds:** GPU acceleration (CUDA/Metal/ROCm) substantially increases bundle size. Plan a default CPU-only installer plus either a separate GPU build or a first-run dependency fetcher for users with a compatible GPU.

---

## 8. Repository Structure

```
.
├── frontend/                  # React + TS + Tailwind
│   ├── src/
│   │   ├── context/            # ModeContext (beginner | expert)
│   │   ├── components/
│   │   │   ├── shared/          # Used by both modes
│   │   │   ├── beginner/        # MentorCard, guided config forms
│   │   │   └── expert/          # InsightsPanel, full config editor
│   │   └── lib/                # WebSocket client, API client
│   └── package.json
├── backend/                   # FastAPI app
│   ├── app/
│   │   ├── api/                 # REST routers
│   │   ├── ws/                  # WebSocket broadcaster
│   │   ├── jobs/                # Job manager, SQLite models
│   │   └── diagnostics/         # Rule-based diagnostic engine
│   └── pyproject.toml
├── ml-engine/                  # Training logic, decoupled from the API layer
│   ├── templates/               # Curated model templates (beginner-accessible)
│   ├── search/                  # Optuna integration (expert)
│   └── export/                  # ONNX / TorchScript / checkpoint export
├── src-tauri/                  # Rust shell, tauri.conf.json, sidecar config
├── docs/
├── .github/workflows/          # CI: tests + tauri-action release builds
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── LICENSE
└── README.md
```

---

## 9. Open Questions / Future Considerations

- **Local LLM integration depth** — how far to go with conversational mentor explanations before it adds more complexity than value for v1.
- **Dataset size limits** — at what point should the app warn users a dataset is too large for comfortable local training, and what's the UX for that warning in each mode?
- **Plugin system** — should model templates and diagnostic rules eventually be community-extensible (e.g. a `diagnostics/` plugin folder), so contributors can add new failure-pattern detectors without touching core code?
- **Multi-GPU / multi-process** on a single machine — out of scope for v1, but the event-bus design should not actively block it later.
