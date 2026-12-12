# Architecture Overview (Revised)

> Local-first, dual-mode AI model training platform — **Learning Ground** (beginners) and **Accelerator** (experts) on one shared engine, running entirely offline by default.

This revision keeps the original's core idea — one engine, one diagnostic layer, two presentation modes — but changes the process topology, packaging strategy, and schema/security handling to close the failure modes identified in review. Section headers map roughly 1:1 to the original document so diffs are easy to follow.

---

## 1. Goals & Non-Goals

**Goals**
- Runs 100% locally with zero required network calls for the default (CPU) install path — training, evaluation, and export all work fully offline out of the box.
- Single installer per OS for the CPU path. GPU acceleration is an explicit, separately-distributed installer variant — never a first-run network fetch — so the offline guarantee is never silently broken.
- One training engine, one config schema, one diagnostic engine shared by both modes.
- Beginner mode actively teaches; Expert mode never interrupts.
- A crash in a training run never takes down the app shell or the job history.
- Free and open source (MIT or Apache 2.0).

**Non-Goals (v1)**
- Distributed / multi-node training.
- Cloud sync, telemetry, or account systems. (A purely local, opt-in "help calibrate diagnostics" log is allowed — see Section 5.4 — but it never leaves the machine.)
- Full AutoML — Optuna is exposed as a tool, not an automated pipeline.
- Parallel multi-trial hyperparameter search by default (see Section 5.5) — sequential is the safe default on a single consumer machine.

---

## 2. Tech Stack

| Layer | Choice | Why (and what changed) |
|---|---|---|
| Desktop shell | **Tauri 2.x** (Rust) | Same rationale as before: native WebView, smaller idle footprint, stricter permission model than Electron. |
| Frontend | **React + TypeScript + Tailwind + shadcn/ui** | Unchanged. Mode-gating via shared context. |
| Charts | **Recharts** or **Plotly.js**, fed a *throttled* event stream (Section 6.3) | Unchanged choice, changed delivery — see below. |
| API process | **Python + FastAPI**, Tauri sidecar #1 | Stays thin: REST + WebSocket only, job orchestration, SQLite access. No PyTorch import here. |
| Training worker | **Python + PyTorch + PyTorch Lightning**, a *separate OS process per running job*, spawned by the API process | This is the key change from v1. Splitting training into its own process means a CUDA OOM, a segfault in a native op, or an unhandled exception in user-selected model code kills only that worker — the API server, the WebSocket connections, and the job history stay alive and can report the crash cleanly. |
| Hyperparameter search (Expert mode) | **Optuna**, with pruning enabled by default | Same library, added guardrails on trial budget and parallelism (Section 5.5). |
| Local state | **SQLite** (via SQLModel) | Unchanged. |
| Local data | Plain filesystem under the app's user-data directory | Unchanged. |
| Schema source of truth | **Pydantic models in `/schemas`**, compiled to JSON Schema, codegen'd to TypeScript at build time | New layer — see Section 4.5. Closes the Python/TS drift gap. |
| Packaging | **PyInstaller `--onedir`** (not `--onefile`) for both Python processes, pinned dependency lockfile, version-pinned CI matrix | `--onedir` instead of `--onefile`: slower to feel "magic" but dramatically easier to debug missing-import failures, faster cold start, and the standard recommendation when bundling PyTorch. |
| Optional, opt-in | **Ollama / llama.cpp** | Unchanged — strictly opt-in, never a default dependency. |

---

## 3. System Architecture

```mermaid
flowchart TB
    subgraph Shell["Tauri desktop app (Rust shell)"]
        direction LR
        subgraph FE["Web UI — React + Tailwind"]
            UI["Dual-mode interface<br/>(Learning Ground / Accelerator)"]
        end
        subgraph API_P["API sidecar — FastAPI (always running, no ML deps)"]
            API["REST + WebSocket API"]
            JM["Job manager"]
            Diag["Diagnostic engine<br/>(rule-based, runs here)"]
            API --- JM
            JM --- Diag
        end
        subgraph Worker_P["Training worker (spawned per active job, separate process)"]
            Eng["PyTorch / Lightning training engine"]
        end
        FE <-- "localhost REST + WebSocket<br/>(token-authenticated, 127.0.0.1 only)" --> API
        JM <-- "local IPC: stdin/stdout pipe or<br/>loopback socket, per-job" --> Eng
    end
    JM --> Disk[("Local disk<br/>SQLite + datasets + checkpoints")]
    Eng --> Disk
```

**What changed from v1 and why:**

- **Training is no longer in-process with the API server.** In v1, an `asyncio` task inside FastAPI ran training. That's fine for clean runs, but a hard crash (CUDA OOM, native extension segfault, a bad custom layer from Expert mode) takes the whole API process — and every open WebSocket — down with it. Spawning each job as its own OS process means the job manager can detect a dead worker, mark the run `failed` with a real exit code/traceback, and keep serving the UI without a restart.
- **The API sidecar has no PyTorch import at all.** This keeps it small and fast to start (it's the process the user waits on at app launch), and means a PyTorch/CUDA packaging issue can never prevent the app shell itself from opening — at worst, "start training" fails with a clear error while the rest of the app (history, datasets, settings) still works.
- **Local IPC is intentionally simple.** A loopback socket or stdio pipe per worker, not a message broker — this is still a single-user, single-machine app, so the "no Celery/Redis" reasoning from v1 still holds. It just moves one level down, between the job manager and the worker, instead of being absent.

---

## 4. Component Breakdown

### 4.1 Frontend (`/frontend`)
- **Mode Context** — unchanged from v1: global `'beginner' | 'expert'` state.
- **Shared config schema** — now generated, not hand-maintained (4.5), so beginner/expert forms can never drift from what the backend actually accepts.
- **Live training view** — subscribes to a throttled metrics channel (6.3), not the raw per-step event stream.
- **Mentor Card** (beginner-only) — same as v1, plus a thumbs-down affordance that logs "this diagnosis was wrong" locally (5.4).
- **Insights panel** (expert-only) — unchanged.
- **Crash/error surface** (new) — a visible state for "worker process died," distinct from "training diverged." The diagnostic engine explains *why a run is going badly*; this surface explains *that the process itself stopped*, which is a different failure users need to be able to tell apart.

### 4.2 API process (`/backend/api`)
- REST routers: dataset import, job CRUD, config CRUD, export.
- WebSocket broadcaster — receives the throttled stream from the job manager, no direct PyTorch/Lightning dependency.
- **Auth**: a random token generated at app launch, passed to the frontend over Tauri's IPC bridge (not over the network), required on every REST call and as a WebSocket subprotocol/header. The server binds explicitly to `127.0.0.1`, and the WebSocket handshake checks `Origin` against the app's own webview origin, closing the DNS-rebinding / malicious-webpage attack surface that v1 left unaddressed.

### 4.3 Job manager (`/backend/jobs`)
- Spawns/monitors/kills training worker processes; one per active job.
- Persists run state, hyperparameters, and a heartbeat timestamp to SQLite, so a dead worker (missed heartbeat) is detected and surfaced rather than silently hanging.
- Owns checkpoint cadence policy (Section 6.2) and resume logic.

### 4.4 Training worker (`/ml-engine`, run as its own process)
- Lightning `Trainer` wrapping user-selected architectures.
- Emits structured events over the local IPC channel to the job manager; does not talk to the frontend directly.
- Writes checkpoints (model + optimizer + scheduler + sampler position + RNG state) at configured intervals, and on graceful shutdown signal.
- Optuna search runs as a sequence of worker-process invocations, one trial at a time by default (5.5).

### 4.5 Schema layer (`/schemas`) — new
- Pydantic models are the single source of truth for every config object (training job config, dataset metadata, diagnostic event payloads).
- A build step (`scripts/gen-types.py` + `quicktype` or `pydantic`'s JSON Schema export piped through `openapi-typescript`) generates the matching TypeScript types into `frontend/src/types/generated/`.
- CI fails the build if generated types are stale relative to the Python models (a checksum or `git diff --exit-code` check after regeneration). This is the concrete fix for the "two independent type systems" drift problem in v1 — it doesn't rely on developer discipline, it's enforced.

### 4.6 Data Layer
- **SQLite** — job history, hyperparameter configs, metric snapshots (downsampled — see 6.3), diagnostic event log, worker heartbeats.
- **Filesystem** — `~/.{app-name}/datasets/`, `~/.{app-name}/checkpoints/`, `~/.{app-name}/exports/`.

---

## 5. Dual-Mode System: Mentor vs. Expert Flow

Unchanged core principle: **one training engine, one diagnostic engine, two presentation layers**, mentor as observer not gatekeeper. Three substantive changes below: calibration, feedback, and search-budget honesty.

```mermaid
flowchart TB
    A["Training worker process<br/>emits step events over IPC"] --> B["Job manager:<br/>throttle + persist"]
    B --> C["Diagnostic engine<br/>pattern match, scale-normalized"]
    C --> D["Beginner mode<br/>Pauses run, explains cause + fix<br/>(+ optional 'this was wrong' feedback)"]
    C --> E["Expert mode<br/>Logged to insights panel,<br/>never interrupts training"]
```

### 5.1 Diagnostic engine
Same rule families as v1 (overfitting, underfitting, LR too low/high, data issues), with two additions:

- **Scale-normalized thresholds.** A fixed "loss flat for N steps" rule fails across tasks with wildly different loss magnitudes and batch sizes. Thresholds are computed relative to the run's own early-training statistics (e.g., "loss hasn't improved by more than X% of its own first-epoch range in N steps") rather than fixed absolute constants.
- **Minimum-evidence window.** A rule must see a pattern hold over a rolling window (not a single noisy step) before firing, reducing false-positive Mentor Card interruptions — which v1 didn't guard against, and which are especially costly for trust with beginner users.

### 5.2 Beginner mode behavior
Same three steps as v1 (optional pause, Mentor Card, log to history), plus a lightweight feedback control: "this diagnosis didn't match what was happening." That signal is written to a local-only calibration log (5.4) — never transmitted anywhere.

### 5.3 Expert mode behavior
Unchanged from v1: row in Insights panel, no pause, no modal, ever.

### 5.4 Calibration feedback (new)
The "this was wrong" signal from 5.2 feeds a small local SQLite table of (rule, context, was_correct) tuples. Initially this is just visible to the user as a per-rule accuracy note in settings ("this rule has been marked wrong 3 of 12 times"); later it can inform per-installation threshold adjustment. This stays entirely local and opt-in to even collect — it is explicitly not telemetry to any remote service, and the document should say so plainly in-product, not just here.

### 5.5 Hyperparameter search budget honesty (new)
Optuna trials run **sequentially by default** on a single machine, with pruning (e.g. `MedianPruner`) enabled so clearly bad trials stop early instead of running to completion. The UI shows an estimated total search time (running average trial time × remaining trials), updated live, so Expert mode users aren't surprised by a search that silently runs for hours. Parallel trials are an explicit opt-in, gated on detected CPU core count / available GPU memory, not a default.

### 5.6 Performance notes
- Diagnostics run inside the API process (not the worker), reading the same throttled event stream the WebSocket broadcaster reads from — cheap, and isolated from training-process crashes.
- Mentor explanation copy stays template-based by default, as in v1; optional local LLM elaboration remains strictly opt-in.

---

## 6. Training Job Lifecycle

```mermaid
sequenceDiagram
    participant UI as Web UI
    participant API as FastAPI (API process)
    participant JM as Job Manager
    participant W as Training Worker (separate process)
    participant Diag as Diagnostic Engine
    participant DB as SQLite

    UI->>API: POST /jobs (config) [token-authenticated]
    API->>DB: persist job (status: queued)
    API->>JM: request worker spawn
    JM->>W: spawn process, send config over local IPC
    loop each step/epoch
        W->>JM: emit metrics event (IPC)
        JM->>JM: throttle/downsample
        JM->>API: forward throttled event
        API->>UI: WebSocket: metrics update
        JM->>Diag: forward event
        Diag->>Diag: pattern match (scale-normalized, windowed)
        alt issue detected
            Diag->>API: emit diagnostic event
            API->>UI: WebSocket: diagnostic event
            Note over UI: Beginner: Mentor Card (+ feedback control)<br/>Expert: Insights panel row
        end
        W->>JM: heartbeat
    end
    alt worker crashes
        JM->>JM: missed heartbeat detected
        JM->>DB: persist job (status: failed, last checkpoint, error)
        JM->>API: emit crash event
        API->>UI: WebSocket: crash surfaced distinctly from diagnostics
    else worker completes
        W->>JM: job complete + final checkpoint path
        JM->>DB: persist final metrics + checkpoint path
        JM->>API: emit completion
        API->>UI: WebSocket: job complete
    end
```

### 6.1 Resume-after-crash, stated precisely
Checkpoints persist model weights, optimizer state, LR scheduler state, dataloader/sampler position, and RNG state — not just model weights, which is the minimum needed for a true resume rather than a from-scratch restart with old weights. Checkpoint cadence is configurable (default: end of each epoch, or every N steps for long epochs). The UI states plainly what's recoverable: training resumes from the **last saved checkpoint**, so work since that checkpoint is genuinely lost on a crash. This is a weaker guarantee than "survives a restart" implied loosely in v1, and it's better for users to see that stated upfront than to discover it.

### 6.2 Crash isolation
Because the worker is a separate process, a crash there produces a clean "failed" job state with a captured traceback, rather than taking down the WebSocket connections and the rest of the running app.

### 6.3 Metrics throttling
The worker emits one event per training step (could be very high frequency). The job manager downsamples this to a UI-appropriate rate (e.g., ~5–10 Hz, configurable) before forwarding to the WebSocket broadcaster, using a bounded queue with a drop-oldest policy under backpressure. Raw per-step values are still written to SQLite at a coarser sampling rate for later inspection, but the live chart never has to render faster than a chart usefully can.

---

## 7. Packaging & Distribution

1. **Python build:** `pyinstaller --onedir` (not `--onefile`) for both the API process and the training worker, with a dependency lockfile (`uv.lock` or pinned `requirements.txt`) checked into CI so a PyTorch/Lightning point release can't silently break a build. `--onedir` trades a slightly less "single magic binary" feel for materially easier debugging of missing native imports and faster startup — worth it for a PyTorch-sized dependency tree.
2. **Tauri sidecar config:** both binaries registered under `tauri.conf.json → bundle.externalBin`, target-triple suffixed per platform.
3. **Default build = CPU-only.** This is the installer most users get, and it has zero network dependency at runtime, preserving the offline goal unconditionally.
4. **GPU build = a separate, explicitly-labeled installer variant** (e.g. `AppName-Setup-cuda.exe`), built and distributed alongside the CPU installer on the releases page — not a first-run fetcher. A first-run fetcher is a network call, which directly contradicts the offline goal; a separate installer keeps the offline guarantee intact for everyone who doesn't choose the GPU variant.
5. **Runtime GPU detection in the GPU build:** if no compatible GPU/driver is found at launch, fall back to CPU execution with an explicit, visible message — never a silent performance downgrade the user has to notice on their own.
6. **CI:** GitHub Actions matrix across Windows/macOS/Linux, pinned Python and PyTorch versions per row, triggered on tagged releases. Each row builds and smoke-tests both the CPU installer and (where applicable) the GPU installer before attaching artifacts to the release.
7. **Code signing:** unchanged from v1 — budget time for Apple notarization and Windows Authenticode; unsigned installers hurt adoption most with the non-technical Beginner-mode audience.

---

## 8. Repository Structure

```
.
├── frontend/                  # React + TS + Tailwind
│   ├── src/
│   │   ├── context/            # ModeContext (beginner | expert)
│   │   ├── types/generated/    # TS types generated from /schemas — do not hand-edit
│   │   ├── components/
│   │   │   ├── shared/          # Used by both modes
│   │   │   ├── beginner/        # MentorCard (+ feedback control), guided config forms
│   │   │   └── expert/          # InsightsPanel, full config editor, search budget display
│   │   └── lib/                # WebSocket client, API client (token-aware)
│   └── package.json
├── schemas/                   # Single source of truth: Pydantic models
│   ├── job_config.py
│   ├── diagnostic_events.py
│   └── gen-types.py             # Codegen script → frontend/src/types/generated/
├── backend/
│   ├── api/                    # FastAPI app — NO PyTorch import here
│   │   ├── routers/             # REST: datasets, jobs, config, export
│   │   ├── ws/                  # WebSocket broadcaster
│   │   └── auth/                # Token issuance/validation, origin checks
│   ├── jobs/                   # Job manager: spawn/monitor workers, heartbeats, SQLite models
│   └── diagnostics/             # Rule-based engine, scale-normalized thresholds, calibration log
├── ml-engine/                  # Runs as its own OS process per job
│   ├── worker_main.py            # Entry point spawned by job manager
│   ├── templates/                # Curated model templates (beginner-accessible)
│   ├── search/                   # Optuna integration, pruning, sequential-by-default
│   └── export/                   # ONNX / TorchScript / checkpoint export, with fallback (8.1)
├── src-tauri/                  # Rust shell, tauri.conf.json, sidecar config for BOTH binaries
├── docs/
├── .github/workflows/          # CI: schema-drift check, pinned-dependency build matrix, smoke tests
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── LICENSE
└── README.md
```

### 8.1 Export pipeline fallback
ONNX and TorchScript export both fail on a meaningful fraction of real architectures (dynamic control flow, unsupported ops, custom layers — common exactly in Expert mode's "raw architecture access"). The export step always attempts the requested format first, catches the specific conversion failure, and falls back to a raw checkpoint export with a clear message naming the failed format and, where available, the unsupported operation — rather than failing the whole export with a generic error.

---

## 9. Open Questions / Future Considerations

- **Local LLM integration depth** — unchanged open question from v1.
- **Dataset size limits and warning UX** — unchanged open question from v1.
- **Plugin system for diagnostics/templates** — unchanged open question from v1; the schema codegen step (4.5) makes this somewhat easier, since a plugin's config additions would flow through the same generated-types pipeline.
- **Calibration log graduation** — at what point (if any) should the local per-rule accuracy log in 5.4 start actually adjusting thresholds automatically, versus staying a passive display for the user?
- **Multi-GPU / multi-process on a single machine** — out of scope for v1; the worker-per-job process model should make this somewhat more natural to add later (spawn N workers) than the original in-process design would have.
