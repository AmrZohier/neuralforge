"""
NeuralForge — Job Manager
Spawns and manages training worker subprocesses.
Reads worker stdout (JSON-lines), forwards metrics to the throttler,
updates job status in the persistent store, and broadcasts status via WebSocket.
"""

import asyncio
import sys
import json
import subprocess
import time
from typing import Dict
from pathlib import Path
from backend.core.event_bus import bus
from schemas.events import MetricSnapshot, JobStateEvent

class JobManager:
    """Spawns and manages training worker subprocesses."""
    def __init__(self):
        self.active_processes: Dict[str, subprocess.Popen] = {}

    def _update_job(self, job_id: str, **fields):
        from sqlmodel import Session
        from backend.db.database import engine
        from backend.db.models import Job
        from datetime import datetime, timezone
        
        try:
            with Session(engine) as session:
                job = session.get(Job, job_id)
                if job:
                    for k, v in fields.items():
                        setattr(job, k, v)
                    job.updated_at = datetime.now(timezone.utc).isoformat()
                    session.commit()
        except Exception as e:
            print(f"[JobManager] Error updating DB for job {job_id}: {e}")

    async def spawn_worker(self, job_id: str, config: dict):
        """Spawns a new worker process for the given job."""
        project_root = Path(__file__).parent.parent.parent
        worker_script = project_root / "ml-engine" / "worker_main.py"
        
        process = subprocess.Popen(
            [sys.executable, str(worker_script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        
        self.active_processes[job_id] = process
        
        # Write config to stdin as the first line
        config_msg = {"type": "config", "payload": config}
        process.stdin.write((json.dumps(config_msg) + "\n").encode())
        process.stdin.flush()
        
        # Mark job as running
        self._update_job(job_id, status="running")
        
        # Start reading from stdout and stderr
        asyncio.create_task(self._read_worker_output(job_id, process))
        asyncio.create_task(self._read_worker_stderr(job_id, process))
        asyncio.create_task(self._wait_for_exit(job_id, process))

    async def _read_worker_output(self, job_id: str, process):
        def read_line():
            return process.stdout.readline()
            
        last_metrics = {}
        
        while True:
            line = await asyncio.to_thread(read_line)
            if not line:
                break
            try:
                msg = json.loads(line.decode().strip())
                msg_type = msg.get("type")
                payload = msg.get("payload", {})
                
                if msg_type == "metrics":
                    event = MetricSnapshot(**payload)
                    from backend.core.throttler import throttler
                    throttler.push(event)
                    
                    # Track last metrics for summary
                    last_metrics = payload
                    
                    # Save to disk
                    from backend.core.paths import get_app_dir
                    metrics_dir = get_app_dir() / "metrics"
                    metrics_dir.mkdir(exist_ok=True)
                    log_file = metrics_dir / f"{job_id}.jsonl"
                    with open(log_file, "a", encoding="utf-8") as f:
                        f.write(json.dumps(payload) + "\n")
                    
                elif msg_type == "status":
                    status = payload.get("status", "unknown")
                    detail = payload.get("detail", "")
                    
                    self._update_job(job_id, status=status)
                    
                    # Also broadcast status change via WebSocket
                    from backend.api.ws.broadcaster import manager as ws_manager
                    await ws_manager.broadcast(job_id, {
                        "type": "status",
                        "payload": {"status": status, "detail": detail}
                    })
                    
                    # If completed, store final metrics summary
                    # For SQLite, maybe we just leave it or store in config_json. We don't have a metrics_summary column in DB models.py.
                    # We can skip metrics_summary or add it. The frontend can query metrics directly.
                    
                elif msg_type == "heartbeat":
                    from backend.jobs.heartbeat import heartbeat_monitor
                    heartbeat_monitor.update_heartbeat(job_id)
                    
                elif msg_type == "model_saved":
                    # Worker reports where the final model was saved
                    model_path = payload.get("path", "")
                    self._update_job(job_id, last_checkpoint_path=model_path)
                    
                elif msg_type == "data_preview":
                    from backend.api.ws.broadcaster import manager as ws_manager
                    await ws_manager.broadcast(job_id, {
                        "type": "data_preview",
                        "payload": payload
                    })
                    # Persist it in the job's config_json so it can be viewed later
                    from sqlmodel import Session
                    from backend.db.database import engine
                    from backend.db.models import Job
                    try:
                        with Session(engine) as session:
                            job = session.get(Job, job_id)
                            if job:
                                c = json.loads(job.config_json)
                                c["data_preview"] = payload.get("rows", [])
                                job.config_json = json.dumps(c)
                                session.commit()
                    except Exception as e:
                        print(f"Error saving data_preview to config: {e}")
                    
            except Exception as e:
                print(f"[JobManager] Error parsing message: {e}")

    async def _read_worker_stderr(self, job_id: str, process):
        def read_line():
            return process.stderr.readline()
            
        while True:
            line = await asyncio.to_thread(read_line)
            if not line:
                break
            print(f"[Worker {job_id} STDERR] {line.decode().strip()}")

    async def _wait_for_exit(self, job_id: str, process):
        def wait_proc():
            process.wait()
        await asyncio.to_thread(wait_proc)
        
        from backend.jobs.heartbeat import heartbeat_monitor
        heartbeat_monitor.remove_job(job_id)
        
        if process.returncode != 0:
            # Process crashed
            from schemas.events import CrashEvent
            crash_event = CrashEvent(
                job_id=job_id,
                error_message=f"Worker process exited with code {process.returncode}",
                timestamp=str(time.time())
            )
            await bus.publish(crash_event)
            self._update_job(job_id, status="failed", error_msg=f"Exit code {process.returncode}")
        else:
            # Clean exit — ensure status is completed
            self._update_job(job_id, status="completed")
            
        if job_id in self.active_processes:
            del self.active_processes[job_id]

    async def stop_worker(self, job_id: str):
        if job_id in self.active_processes:
            proc = self.active_processes[job_id]
            try:
                proc.terminate()
            except Exception:
                pass

job_manager = JobManager()
