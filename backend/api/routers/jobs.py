"""
NeuralForge — Jobs API Router
Manages training job lifecycle with persistent storage (SQLite-backed).
"""

import uuid
import json
import time
from typing import Dict, Any, List
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from sqlmodel import select, Session

from backend.api.auth.token import verify_token
from backend.core.paths import get_app_dir
from backend.jobs.manager import job_manager
from backend.db.database import get_session
from backend.db.models import Job, MetricSnapshot

router = APIRouter(
    prefix="/jobs",
    tags=["jobs"],
    dependencies=[Depends(verify_token)]
)

# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------

@router.get("/")
async def list_jobs(session: Session = Depends(get_session)):
    """Return all jobs, sorted newest-first."""
    jobs = session.exec(select(Job).order_by(Job.created_at.desc())).all()
    
    import math
    def sanitize(obj):
        if isinstance(obj, dict):
            return {k: sanitize(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [sanitize(v) for v in obj]
        elif isinstance(obj, float):
            if math.isnan(obj): return "NaN"
            if math.isinf(obj): return "Infinity" if obj > 0 else "-Infinity"
            return obj
        return obj

    # Format to match UI expectations
    result = []
    for j in jobs:
        record = j.dict()
        record["config"] = json.loads(j.config_json)
        # Mock metrics_summary if needed
        record["metrics_summary"] = None
        result.append(sanitize(record))
    return result


@router.post("/")
async def create_job(config: Dict[str, Any], background_tasks: BackgroundTasks, session: Session = Depends(get_session)):
    """Create and start a new training job."""
    job_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()

    config["job_id"] = job_id

    # Create job in database
    job_record = Job(
        id=job_id,
        status="queued",
        config_json=json.dumps(config),
        created_at=now,
        updated_at=now
    )
    session.add(job_record)
    session.commit()

    if config.get("run_hpo"):
        from backend.jobs.hpo import HPOSweepRunner
        runner = HPOSweepRunner(config, n_trials=3)
        background_tasks.add_task(runner.run, job_id)
    else:
        background_tasks.add_task(job_manager.spawn_worker, job_id, config)

    return {"job_id": job_id, "status": "queued"}


@router.get("/{job_id}")
async def get_job(job_id: str, session: Session = Depends(get_session)):
    """Get a specific job's full record."""
    job = session.get(Job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
        
    import math
    def sanitize(obj):
        if isinstance(obj, dict):
            return {k: sanitize(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [sanitize(v) for v in obj]
        elif isinstance(obj, float):
            if math.isnan(obj): return "NaN"
            if math.isinf(obj): return "Infinity" if obj > 0 else "-Infinity"
            return obj
        return obj

    record = job.dict()
    record["config"] = json.loads(job.config_json)
    record["name"] = f"{record['config'].get('model_template', 'unknown')} - {record['config'].get('dataset_id', 'unknown')}"
    return sanitize(record)


@router.get("/{job_id}/metrics")
async def get_job_metrics(job_id: str, session: Session = Depends(get_session)):
    """Retrieve historical metrics for a job."""
    # Since metrics might still be written to JSONL by the worker (IPC to JSONL),
    # and the prompt only specifically mentioned jobs.json and exports.json, 
    # we should check if they are in SQLite. Let's keep reading the jsonl for now
    # to not break the UI fetching logic for live metrics, but we can also return SQLite ones.
    # Actually, the audit mentioned jobs.json and exports.json. Let's stick to reading jsonl for metrics to be safe if worker writes there.
    from backend.core.paths import get_app_dir
    log_file = get_app_dir() / "metrics" / f"{job_id}.jsonl"
    import math
    def sanitize(obj):
        if isinstance(obj, dict):
            return {k: sanitize(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [sanitize(v) for v in obj]
        elif isinstance(obj, float):
            if math.isnan(obj): return "NaN"
            if math.isinf(obj): return "Infinity" if obj > 0 else "-Infinity"
            return obj
        return obj

    metrics = []
    if log_file.exists():
        with open(log_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        metrics.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    return sanitize(metrics)


@router.post("/{job_id}/stop")
async def stop_job(job_id: str, session: Session = Depends(get_session)):
    """Stop a running job."""
    await job_manager.stop_worker(job_id)
    
    job = session.get(Job, job_id)
    if job:
        job.status = "interrupted"
        job.updated_at = datetime.now(timezone.utc).isoformat()
        session.commit()
        
    return {"status": "interrupted"}


@router.delete("/{job_id}")
async def delete_job(job_id: str, session: Session = Depends(get_session)):
    """Delete a job record."""
    job = session.get(Job, job_id)
    if job:
        session.delete(job)
        session.commit()
    return {"status": "deleted"}
