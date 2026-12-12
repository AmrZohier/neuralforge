from sqlmodel import SQLModel, Field
from typing import Optional, Any
import datetime
from schemas.core import JobState

class Job(SQLModel, table=True):
    id: str = Field(primary_key=True)
    status: str = Field(default=JobState.QUEUED)
    config_json: str
    created_at: str = Field(default_factory=lambda: datetime.datetime.utcnow().isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.datetime.utcnow().isoformat())
    error_msg: Optional[str] = None
    last_checkpoint_path: Optional[str] = None

class MetricSnapshot(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    job_id: str = Field(index=True)
    step: int
    epoch: int
    train_loss: Optional[float] = None
    val_loss: Optional[float] = None
    train_acc: Optional[float] = None
    val_acc: Optional[float] = None
    timestamp: str = Field(default_factory=lambda: datetime.datetime.utcnow().isoformat())

class DiagnosticEvent(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    job_id: str = Field(index=True)
    step: int
    rule_id: str
    severity: str
    message: str
    suggestion: Optional[str] = None
    context_json: str = "{}"
    timestamp: str = Field(default_factory=lambda: datetime.datetime.utcnow().isoformat())

class DatasetMeta(SQLModel, table=True):
    id: str = Field(primary_key=True)
    name: str
    path: str
    format: str
    num_samples: Optional[int] = None
    created_at: str = Field(default_factory=lambda: datetime.datetime.utcnow().isoformat())

class CalibrationFeedback(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    job_id: str
    rule_id: str
    was_correct: bool
    context_json: str = "{}"
    timestamp: str = Field(default_factory=lambda: datetime.datetime.utcnow().isoformat())

class WorkerHeartbeat(SQLModel, table=True):
    job_id: str = Field(primary_key=True)
    timestamp: str
    pid: int

class ExportRecord(SQLModel, table=True):
    id: str = Field(primary_key=True)
    job_id: str = Field(index=True)
    job_name: str
    format: str
    label: str
    filename: str
    path: str
    size: int
    created_at: str = Field(default_factory=lambda: datetime.datetime.utcnow().isoformat())
