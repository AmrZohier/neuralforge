from pydantic import BaseModel
from typing import Optional, Dict, Any

class MetricSnapshot(BaseModel):
    job_id: str
    step: int
    epoch: int
    total_epochs: Optional[int] = None
    train_loss: Optional[float] = None
    val_loss: Optional[float] = None
    train_acc: Optional[float] = None
    val_acc: Optional[float] = None
    timestamp: float
    learning_rate: Optional[float] = None
    grad_norm: Optional[float] = None
    compute_time_ms: Optional[float] = None
    data_load_time_ms: Optional[float] = None

class DiagnosticEvent(BaseModel):
    job_id: str
    step: int
    rule_id: str
    severity: str  # info, warning, critical
    message: str
    suggestion: Optional[str] = None
    context: Dict[str, Any] = {}
    timestamp: str

from schemas.core import JobState

class JobStateEvent(BaseModel):
    job_id: str
    status: JobState
    timestamp: str

class CrashEvent(BaseModel):
    job_id: str
    error_message: str
    traceback: Optional[str] = None
    timestamp: str
