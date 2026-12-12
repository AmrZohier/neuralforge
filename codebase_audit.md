# NeuralForge Codebase Audit Report

> Auditor perspective: Principal Software Engineer / Strict Code Reviewer
> Scope: Full codebase vs. ARCHITECTURE_V2.md specification
> Date: 2026-06-22

---

## Part 1: Bugs & Logical Flaws (Things That Are Broken or Dangerous)

### P0 — Will Silently Produce Wrong Results

#### 1. Data Leakage in `_load_presplit_csvs` Fallback Path
**File:** [runner.py#L168-L174](file:///e:/Projects/ai-training-platform/ml-engine/core/runner.py#L168-L174)

When no val/test split exists, the code does:
```python
X_train_np, y_train_np = X_train_np[perm[val_size:]], y_train_np[perm[val_size:]]
X_val_np = X_train_np[perm[:val_size]]   # ← BUG: X_train_np is ALREADY sliced
y_val_np = y_train_np[perm[:val_size]]   # ← BUG: same
```
After line 172 reassigns `X_train_np` to the *training* slice, line 173 indexes the *already-sliced* `X_train_np` with the validation indices. The validation set is a **random subset of the training set**, not the original data. This is a silent correctness bug — validation metrics will be meaninglessly optimistic, and users will believe their model generalizes when it does not.

**Fix:** Save the original array before slicing, or slice val first.

---

#### 2. Normalization Parameters Are NOT Saved With the Exported Model
**Files:** [runner.py#L96-L108](file:///e:/Projects/ai-training-platform/ml-engine/core/runner.py#L96-L108), [runner.py#L408-L414](file:///e:/Projects/ai-training-platform/ml-engine/core/runner.py#L408-L414)

When Standard or Min-Max scaling is applied, the `mean`, `std`, `v_min`, `v_max` values are computed, applied to the data, and then **thrown away**. The final `.pth` checkpoint saves `model_state_dict`, `config`, `input_dim`, and `num_classes` — but never the scaler parameters.

This means **any exported model is unusable for inference**. A user would load the model, feed it raw unnormalized data, and get garbage predictions. There is no way to reconstruct the scaling without the original training data.

**Fix:** Save `normalization_params` (mean/std or min/max arrays) into the checkpoint dict alongside `model_state_dict`.

---

#### 3. Exporter `_rebuild_model` Is Completely Out of Sync With `_build_model`
**File:** [exporter.py#L16-L50](file:///e:/Projects/ai-training-platform/backend/jobs/exporter.py#L16-L50)

The exporter hardcodes the old `128→64→num_classes` architecture. But `_build_model` in `runner.py` was refactored to dynamically construct layers from comma-separated config strings (`hidden_layers`, `conv_layers`, `activation`, `dropout`).

**Result:** Every ONNX/TorchScript/SafeTensors export will crash with a `state_dict` mismatch error (`Unexpected key(s)` or `size mismatch`) because the rebuilt model has different layer shapes than the one that was actually trained.

Even `.pth` export (raw copy) "works" but is still broken because there is no code that can reconstruct the correct architecture at load time.

**Fix:** The exporter must read the `config` from the checkpoint and call the same dynamic `_build_model` logic, not a hardcoded duplicate.

---

#### 4. `drop_columns` Not Applied in `_load_presplit_csvs`
**File:** [runner.py#L139](file:///e:/Projects/ai-training-platform/ml-engine/core/runner.py#L139)

In `_load_presplit_csvs`, the `feature_cols` line still reads:
```python
feature_cols = [c for c in train_df.columns if c != target_col]
```
The `drop_columns` config is never extracted or applied here. So if a user checks "Ignore Columns: id" and their dataset happens to use pre-split CSVs, the `id` column will still be fed to the neural network.

**Fix:** Add `drop_columns = self.config.get("drop_columns", [])` and filter `feature_cols` identically to `_load_csv_dataset`.

---

### P1 — Will Crash Under Normal Use

#### 5. `enable_checkpointing=False` Contradicts Custom Checkpoint Callback
**File:** [runner.py#L388-L398](file:///e:/Projects/ai-training-platform/ml-engine/core/runner.py#L388-L398)

The `Trainer` is instantiated with `enable_checkpointing=False`, which tells Lightning to disable its internal `ModelCheckpoint` callback. However, we add a custom `CrashSafeCheckpoint` callback to the callbacks list.

Depending on the Lightning version, `enable_checkpointing=False` may suppress `trainer.save_checkpoint()` calls from custom callbacks, or at minimum skips the default checkpoint callback. The `CrashSafeCheckpoint` calls `trainer.save_checkpoint(temp_path)` which may or may not work depending on internal Lightning state.

This is why the "Resume from Checkpoint" button has never worked.

**Fix:** Set `enable_checkpointing=True` (or remove the flag entirely — `True` is the default). The `CrashSafeCheckpoint` callback replaces Lightning's default; setting the flag to `False` fights it.

---

#### 6. `exporter.py` Imports `torch` at Module Level Inside the API Process
**File:** [exporter.py#L10-L11](file:///e:/Projects/ai-training-platform/backend/jobs/exporter.py#L10-L11)

```python
import torch
import torch.nn as nn
```

ARCHITECTURE_V2 Section 4.2 states explicitly: *"The API sidecar has no PyTorch import at all."* This is violated. The export router imports `exporter.py`, which eagerly imports `torch`. On machines where PyTorch is not installed (or has a CUDA mismatch), the entire FastAPI process will fail to start — preventing access to datasets, job history, and settings, exactly the failure mode the architecture was designed to prevent.

**Fix:** Move `torch` imports inside the function bodies (lazy import), or move the export logic to a separate worker process.

---

#### 7. HPO Sweep Runner Never Waits For Trial Completion
**File:** [hpo.py#L35-L41](file:///e:/Projects/ai-training-platform/backend/jobs/hpo.py#L35-L41)

`spawn_worker` returns immediately after spawning the subprocess. The HPO loop calls `spawn_worker` for each trial sequentially, but never `await`s the worker's completion. All trials launch nearly simultaneously, and `self.study.tell(trial, final_val_loss)` is commented out.

This means HPO is completely non-functional — it spawns N concurrent workers (violating the "sequential by default" spec from Section 5.5), never collects results, and the study has no data.

---

### P2 — Architectural Drift / Will Bite You Later

#### 8. Job Persistence Uses JSON Files Instead of SQLite
**Files:** [jobs.py#L28-L41](file:///e:/Projects/ai-training-platform/backend/api/routers/jobs.py#L28-L41), [exports.py#L23-L36](file:///e:/Projects/ai-training-platform/backend/api/routers/exports.py#L23-L36)

ARCHITECTURE_V2 Section 4.6 specifies SQLite (via SQLModel) for job history, metric snapshots, diagnostic events, and heartbeats. A `database.py` module exists with proper SQLModel setup, and models are defined — but **nothing calls `init_db()`** and no router uses `get_session()`.

Instead, jobs are stored in a flat `jobs.json` file, exports in `exports.json`, and metrics in per-job `.jsonl` files. This works for a single user, but:
- No ACID guarantees — concurrent writes can corrupt the JSON.
- `_load_jobs()` reads the entire file on every API call, then `_save_jobs()` rewrites it. With 100+ jobs this becomes a performance cliff.
- No indexes, no queries, no joins.

---

#### 9. CORS Is `allow_origins=["*"]` With No Origin Check on WebSocket
**File:** [main.py#L49](file:///e:/Projects/ai-training-platform/backend/api/main.py#L49), [main.py#L67](file:///e:/Projects/ai-training-platform/backend/api/main.py#L67)

ARCHITECTURE_V2 Section 4.2 requires:
- Server binds to `127.0.0.1` only
- WebSocket handshake checks `Origin` against the app's webview origin
- Token is verified on WebSocket connections

Currently: CORS allows all origins, the server binds to `0.0.0.0` (uvicorn default), and the WebSocket endpoint accepts a `token` query parameter that is **never validated** (line 67: `token: str = None` — it's received but ignored).

This is the DNS-rebinding attack surface the V2 architecture explicitly called out as needing closure.

---

#### 10. Schema Codegen Exists But Is Never Run and Types Are Not Used
**Files:** [gen_types.py](file:///e:/Projects/ai-training-platform/schemas/gen_types.py), [generated/index.ts](file:///e:/Projects/ai-training-platform/frontend/src/types/generated/index.ts)

The generated `index.ts` contains only an empty interface stub:
```typescript
export interface NeuralForgeSchemas {
  [k: string]: unknown;
}
```
No component in the frontend imports from `types/generated/`. Instead, types are hand-maintained in [AppStateContext.tsx](file:///e:/Projects/ai-training-platform/frontend/src/context/AppStateContext.tsx) (`Job`, `DatasetInfo`) and the `create_job` endpoint accepts `Dict[str, Any]` instead of `TrainingConfig`.

The CI pipeline has no schema-drift check step. The Pydantic `TrainingConfig` model is missing fields that the frontend sends: `target_column`, `normalization`, `val_split`, `drop_columns`, `activation`, `dropout`, `hidden_layers`, `conv_layers`, `fc_layers`, `run_hpo`.

**Result:** The "single source of truth" pipeline specified in Section 4.5 is scaffolded but entirely non-functional. Python and TypeScript types are fully diverged.

---

## Part 2: Missing Core Features (Required by V2 Architecture, Not Implemented)

| # | Feature | V2 Section | Current State |
|---|---------|-----------|---------------|
| 1 | **ONNX export fallback to `.pth`** on conversion failure | 8.1 | Export endpoint raises HTTP 500 on failure. No fallback, no specific error naming the unsupported op. |
| 2 | **Diagnostic engine "Mentor Card" feedback loop** | 5.2, 5.4 | MentorCard UI exists but the "this was wrong" feedback control is **not rendered**. The `/diagnostics/feedback` endpoint is a stub that doesn't actually write to SQLite. |
| 3 | **Scale-normalized diagnostic thresholds** | 5.1 | `RunBaselineStats` and `get_relative_threshold` are implemented, and the overfitting rule uses them. But only 2 of ~5 planned rule families exist (overfitting, LR too high). Missing: underfitting, data issues, loss plateau. |
| 4 | **Diagnostic events accumulated in InsightsPanel** | 5.3 | `InsightsPanel` receives only the single latest `diagnosticEvent` from the WebSocket. Past events are lost on each new message. The panel should accumulate all diagnostic events for the run. |
| 5 | **Crash/error surface distinct from diagnostics** | 4.1 | `CrashNotice` component exists and renders, but the "Resume from Checkpoint" button is a no-op (`alert("Resuming...")`). No actual resume logic is wired. |
| 6 | **LR Scheduler support** | 4.4 | The frontend sends `scheduler` config but `configure_optimizers` in [base_module.py](file:///e:/Projects/ai-training-platform/ml-engine/core/base_module.py#L48-L57) ignores it completely. Cosine annealing and StepLR are advertised but not implemented. |
| 7 | **Early stopping** | Config | `early_stopping: true` is in the default config but no `EarlyStopping` callback is ever created or added to the Trainer. |
| 8 | **Heartbeat timeout → job status update** | 6.2 | `HeartbeatMonitor` detects dead jobs and publishes `CrashEvent`, but never updates the job's status in the persistent store. The job stays `running` forever in the UI even after the heartbeat timeout fires. |
| 9 | **Optuna pruning / search budget display** | 5.5 | No `MedianPruner` is configured. No estimated search time is surfaced to the UI. |
| 10 | **Tauri sidecar integration** | 3, 7 | `src-tauri/` exists but the sidecar config for spawning the API process and the token-passing IPC bridge are not wired. The app currently runs as two manual terminal commands. |

---

## Part 3: Summary Prioritization

### Must fix before any user testing
1. **P0-1**: Data leakage in presplit fallback
2. **P0-2**: Normalization params not saved → exported models are useless
3. **P0-3**: Exporter architecture mismatch → all non-.pth exports crash
4. **P0-4**: `drop_columns` ignored in presplit path
5. **P1-5**: `enable_checkpointing=False` → checkpoints never saved

### Must fix before MVP release
6. **P1-6**: PyTorch imported in API process (architecture violation)
7. **P2-8**: CORS wildcard + no WebSocket auth (security)
8. **P2-10**: Schema codegen not functional (type drift)
9. **Missing-1**: ONNX export fallback
10. **Missing-6**: LR schedulers not wired
11. **Missing-7**: Early stopping not wired

### Should fix for quality
12. **P1-7**: HPO completely non-functional
13. **P2-9**: JSON persistence instead of SQLite
14. **Missing-2-4**: Diagnostic ecosystem incomplete
15. **Missing-8**: Heartbeat timeout doesn't update job status
