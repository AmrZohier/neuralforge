# NeuralForge

**NeuralForge** is a local-first, dual-mode model training platform powered by PyTorch, FastAPI, Tauri, and React. 

## Features
- **Dual-Mode UI:** Start in *Learning Ground* to learn the ropes with AI mentor guidance, then switch to *Accelerator* for full expert control.
- **V2 Process Architecture:** Unbreakable backend. The lightweight API process manages isolated PyTorch worker processes. If a training job crashes, the API survives and provides clean crash reports and checkpoint recovery.
- **Optuna Hyperparameter Sweeps:** Run automatic, isolated parameter searches.
- **Crash-safe Checkpoints:** Atomic file replacement ensures you never lose a checkpoint to an interrupted save process.
- **ONNX Export Fallback:** Automatically tries to export your model to ONNX, gracefully falling back to TorchScript if unsupported ops are found.

## Development Setup
### 1. Backend API
```powershell
pip install -e ./schemas
pip install -e ./backend
uvicorn backend.api.main:app --reload
```

### 2. Frontend
```powershell
cd frontend
npm install
npm run dev
```

### 3. ML Engine
```powershell
pip install -e ./ml-engine
# The engine is spawned automatically by the JobManager.
```

## Packaging
We use `pyinstaller` to bundle the backend API and the ML worker into separate `--onedir` bundles to avoid PyTorch startup overhead. Tauri then uses these as `externalBin` sidecars.

See `ARCHITECTURE_V2.md` for full design specs.
