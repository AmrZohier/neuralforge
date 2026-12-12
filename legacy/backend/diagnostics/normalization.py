from typing import List, Dict, Optional, Any
from schemas.events import MetricSnapshot

class RunBaselineStats:
    """
    Computes baseline statistics from the early phases of training (e.g., first epoch).
    Used to provide scale-normalized thresholds for diagnostic rules.
    """
    def __init__(self):
        self.initial_loss: Optional[float] = None
        self.loss_variance: float = 0.0
        self.loss_range: float = 0.0
        self._losses = []

    def update(self, metric: MetricSnapshot):
        if metric.train_loss is not None:
            self._losses.append(metric.train_loss)
            if self.initial_loss is None:
                self.initial_loss = metric.train_loss
            
            # Keep only a window of the first 100 steps or 1 epoch for baseline
            if len(self._losses) > 1 and len(self._losses) < 100:
                self.loss_range = max(self._losses) - min(self._losses)
                mean = sum(self._losses) / len(self._losses)
                self.loss_variance = sum((x - mean) ** 2 for x in self._losses) / len(self._losses)

    def is_ready(self) -> bool:
        """Returns True if we have enough data to establish a baseline."""
        return len(self._losses) > 10

    def get_relative_threshold(self, fraction: float) -> float:
        """
        Returns a threshold relative to the run's own loss magnitude.
        E.g., fraction=0.05 -> 5% of the initial loss.
        """
        if not self.is_ready():
            return 0.01  # safe fallback
        
        # Use a combination of initial loss and observed variance to set a threshold
        magnitude = self.initial_loss or 1.0
        return magnitude * fraction
