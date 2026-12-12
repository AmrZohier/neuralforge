import asyncio
import time
from backend.core.event_bus import bus
from schemas.events import CrashEvent

class HeartbeatMonitor:
    """Monitors active workers and detects crashes if heartbeats are missed."""
    def __init__(self, timeout_sec: float = 10.0):
        self.timeout_sec = timeout_sec
        self.last_heartbeats = {}
        self._task = None

    def start(self):
        if self._task is None:
            self._task = asyncio.create_task(self._loop())

    def stop(self):
        if self._task:
            self._task.cancel()
            self._task = None

    def update_heartbeat(self, job_id: str):
        self.last_heartbeats[job_id] = time.time()

    def remove_job(self, job_id: str):
        if job_id in self.last_heartbeats:
            del self.last_heartbeats[job_id]

    async def _loop(self):
        try:
            while True:
                now = time.time()
                dead_jobs = []
                for job_id, last_hb in list(self.last_heartbeats.items()):
                    if now - last_hb > self.timeout_sec:
                        dead_jobs.append(job_id)
                
                for job_id in dead_jobs:
                    # Isolate crash: emit CrashEvent and remove from monitor
                    del self.last_heartbeats[job_id]
                    crash_event = CrashEvent(
                        job_id=job_id,
                        error_message="Worker process missed heartbeats. It may have crashed or hung.",
                        timestamp=str(time.time())
                    )
                    await bus.publish(crash_event)
                    
                    try:
                        from sqlmodel import Session
                        from backend.db.database import engine
                        from backend.db.models import Job
                        from datetime import datetime, timezone
                        with Session(engine) as session:
                            job = session.get(Job, job_id)
                            if job:
                                job.status = "failed"
                                job.error_msg = "Worker process missed heartbeats. It may have crashed or hung."
                                job.updated_at = datetime.now(timezone.utc).isoformat()
                                session.commit()
                    except Exception as e:
                        print(f"Error updating job status on crash: {e}")
                    
                await asyncio.sleep(2.0)
        except asyncio.CancelledError:
            pass

heartbeat_monitor = HeartbeatMonitor()
