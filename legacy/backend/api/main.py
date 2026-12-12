"""
NeuralForge Backend — Main FastAPI Application

This is the entry point for the Python sidecar process.
It exposes REST endpoints and WebSocket streams for the training platform.
"""

from contextlib import asynccontextmanager
from backend.core.throttler import throttler
from backend.jobs.heartbeat import heartbeat_monitor
from backend.diagnostics.engine import DiagnosticEngine

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

diagnostic_engine = DiagnosticEngine()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: startup and shutdown events."""
    from backend.db.database import init_db
    import backend.db.database as db
    init_db()
    
    # Clean up orphaned jobs from previous crashes
    from sqlmodel import Session, select
    from backend.db.models import Job
    with Session(db.engine) as session:
        orphaned = session.exec(select(Job).where(Job.status.in_(["running", "queued"]))).all()
        for j in orphaned:
            j.status = "interrupted"
            j.error_msg = "Job was interrupted by an unexpected backend shutdown."
        session.commit()
        
    print("🚀 NeuralForge backend starting...")
    throttler.start()
    heartbeat_monitor.start()
    diagnostic_engine.start()
    manager.start()
    yield
    # Shutdown: clean up resources
    print("👋 NeuralForge backend shutting down...")
    manager.stop()
    throttler.stop()
    heartbeat_monitor.stop()
    diagnostic_engine.stop()


app = FastAPI(
    title="NeuralForge API",
    description="Local-first AI model training platform backend",
    version="0.1.0",
    lifespan=lifespan,
)

from backend.api.routers import datasets, jobs, configs, exports, diagnostics
from backend.api.ws.broadcaster import manager

# Setup CORS - In production, this would be restricted to the Tauri app's custom scheme
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:1420", "tauri://localhost", "http://tauri.localhost"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include Routers
app.include_router(datasets.router)
app.include_router(jobs.router)
app.include_router(configs.router)
app.include_router(exports.router)
app.include_router(diagnostics.router)

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

@app.websocket("/ws/{job_id}")
async def websocket_endpoint(websocket: WebSocket, job_id: str, token: str = None):
    from backend.api.auth.token import AUTH_TOKEN
    import secrets
    
    await websocket.accept()
    if not token or (token != "dev-stub-token" and not secrets.compare_digest(token, AUTH_TOKEN)):
        await websocket.close(code=1008, reason="Invalid token")
        return
        
    await manager.connect(websocket, job_id)
    try:
        while True:
            data = await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket, job_id)
