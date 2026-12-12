import asyncio
import time
from typing import Dict, Any, Deque
from collections import deque
from backend.core.event_bus import bus
from schemas.events import MetricSnapshot

class MetricsThrottler:
    """
    Throttles high-frequency MetricSnapshot events to a UI-appropriate rate
    (e.g., 5-10 Hz) using a bounded queue with a drop-oldest policy.
    """
    def __init__(self, target_hz: float = 5.0):
        self.target_hz = target_hz
        self.interval = 1.0 / target_hz
        self._last_emitted: Dict[str, float] = {}
        self._queues: Dict[str, Deque[MetricSnapshot]] = {}
        self._task = None

    def start(self):
        if self._task is None:
            self._task = asyncio.create_task(self._loop())

    def stop(self):
        if self._task:
            self._task.cancel()
            self._task = None

    def push(self, event: MetricSnapshot):
        job_id = event.job_id
        if job_id not in self._queues:
            # Bounded queue: drop oldest if we get more than 10 events between ticks
            self._queues[job_id] = deque(maxlen=10)
        self._queues[job_id].append(event)

    async def _loop(self):
        try:
            while True:
                now = time.time()
                for job_id, queue in list(self._queues.items()):
                    last_emitted = self._last_emitted.get(job_id, 0.0)
                    if now - last_emitted >= self.interval and queue:
                        # Pop the most recent event, drop intermediate ones
                        latest_event = queue.pop()
                        queue.clear()
                        self._last_emitted[job_id] = now
                        
                        # Forward to the event bus for WebSocket to pick up
                        await bus.publish(latest_event)
                await asyncio.sleep(0.05)  # Tick at 20Hz
        except asyncio.CancelledError:
            pass

throttler = MetricsThrottler()
