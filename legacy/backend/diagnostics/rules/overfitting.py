from typing import List, Optional
from schemas.events import MetricSnapshot, DiagnosticEvent
from backend.diagnostics.base import DiagnosticRule
from backend.diagnostics.normalization import RunBaselineStats

class OverfittingRule(DiagnosticRule):
    def __init__(self):
        # Window size 5: We need evidence over 5 consecutive steps/epochs
        super().__init__(rule_id="overfitting_01", severity="warning", window_size=5)

    def check(self, metrics_window: List[MetricSnapshot], baseline: RunBaselineStats) -> Optional[DiagnosticEvent]:
        if len(metrics_window) < self.window_size:
            return None
            
        if not baseline.is_ready():
            return None

        # Check if validation loss is consistently diverging from training loss
        divergences = 0
        threshold = baseline.get_relative_threshold(0.1) # 10% of initial loss
        
        for m in metrics_window:
            if m.train_loss is not None and m.val_loss is not None:
                if m.val_loss > m.train_loss + threshold:
                    divergences += 1
                    
        # Requires consistent evidence over the window
        if divergences >= self.window_size:
            latest = metrics_window[-1]
            return self.create_event(
                job_id=latest.job_id,
                step=latest.step,
                message="Validation loss is diverging from training loss, indicating overfitting.",
                suggestion="Consider adding dropout, increasing weight decay, or using data augmentation.",
                context={"divergence_count": divergences, "threshold": threshold}
            )
            
        return None
