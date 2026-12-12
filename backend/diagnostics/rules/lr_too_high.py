from typing import List, Optional
from schemas.events import MetricSnapshot, DiagnosticEvent
from backend.diagnostics.base import DiagnosticRule
from backend.diagnostics.normalization import RunBaselineStats

class LRTooHighRule(DiagnosticRule):
    def __init__(self):
        super().__init__(rule_id="lr_high_01", severity="critical", window_size=3)

    def check(self, metrics_window: List[MetricSnapshot], baseline: RunBaselineStats) -> Optional[DiagnosticEvent]:
        if len(metrics_window) < self.window_size:
            return None

        if not baseline.is_ready():
            return None

        spikes = 0
        # A spike is when loss jumps significantly above the baseline
        spike_threshold = baseline.initial_loss * 2.0 if baseline.initial_loss else 10.0
        
        for m in metrics_window:
            if m.train_loss is not None and m.train_loss > spike_threshold:
                spikes += 1
                
        if spikes >= self.window_size:
            latest = metrics_window[-1]
            return self.create_event(
                job_id=latest.job_id,
                step=latest.step,
                message="Training loss has spiked heavily. The learning rate is likely too high.",
                suggestion="Reduce the learning rate by a factor of 10.",
                context={"spikes": spikes, "threshold": spike_threshold, "current_loss": metrics_window[-1].train_loss}
            )
            
        return None
