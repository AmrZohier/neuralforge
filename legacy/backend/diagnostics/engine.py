import asyncio
from typing import Dict, List, Deque
from collections import deque
from backend.core.event_bus import bus
from schemas.events import MetricSnapshot, DiagnosticEvent
from backend.diagnostics.registry import get_all_rules
from backend.diagnostics.normalization import RunBaselineStats

class DiagnosticEngine:
    """
    Subscribes to the throttled metric stream and evaluates rules.
    Maintains a rolling window of metrics per job and a baseline stats tracker.
    """
    def __init__(self):
        self.rules = get_all_rules()
        self.metrics_windows: Dict[str, Deque[MetricSnapshot]] = {}
        self.baselines: Dict[str, RunBaselineStats] = {}
        # Maximum window size needed by any rule
        self.max_window = max(rule.window_size for rule in self.rules) if self.rules else 5

    def start(self):
        bus.subscribe(MetricSnapshot, self.handle_metric)

    def stop(self):
        bus.unsubscribe(MetricSnapshot, self.handle_metric)

    async def handle_metric(self, metric: MetricSnapshot):
        job_id = metric.job_id
        
        if job_id not in self.metrics_windows:
            self.metrics_windows[job_id] = deque(maxlen=self.max_window)
            self.baselines[job_id] = RunBaselineStats()
            
        window = self.metrics_windows[job_id]
        baseline = self.baselines[job_id]
        
        window.append(metric)
        baseline.update(metric)
        
        # We only evaluate rules if the baseline is ready (e.g. past step 10)
        # to avoid noise at the very start of training.
        if not baseline.is_ready():
            return
            
        metrics_list = list(window)
        
        for rule in self.rules:
            event = rule.check(metrics_list, baseline)
            if event:
                # Republish the diagnostic event to the bus so WebSocket can pick it up
                await bus.publish(event)
                
                # To prevent spam, we could clear the window or add a cooldown,
                # but for V2 MVP we just emit it. The UI Insights panel will show it,
                # and Mentor card might debounce it.
