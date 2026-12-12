from abc import ABC, abstractmethod
from typing import List, Optional
from schemas.events import DiagnosticEvent, MetricSnapshot
from backend.diagnostics.normalization import RunBaselineStats

class DiagnosticRule(ABC):
    """
    Base class for all diagnostic rules.
    Rules observe a sliding window of metrics to prevent single-step false positives.
    """
    
    def __init__(self, rule_id: str, severity: str, window_size: int = 5):
        self.rule_id = rule_id
        self.severity = severity
        self.window_size = window_size

    @abstractmethod
    def check(self, metrics_window: List[MetricSnapshot], baseline: RunBaselineStats) -> Optional[DiagnosticEvent]:
        """
        Evaluate the rule against the current window of metrics.
        Returns a DiagnosticEvent if the rule fires, else None.
        """
        pass

    def create_event(self, job_id: str, step: int, message: str, suggestion: str, context: dict = None) -> DiagnosticEvent:
        import time
        return DiagnosticEvent(
            job_id=job_id,
            step=step,
            rule_id=self.rule_id,
            severity=self.severity,
            message=message,
            suggestion=suggestion,
            context=context or {},
            timestamp=str(time.time())
        )
