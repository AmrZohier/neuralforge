from enum import Enum
from pydantic import BaseModel
from typing import Optional, Any

class JobState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    INTERRUPTED = "interrupted"

class JobRecord(BaseModel):
    id: str
    status: JobState
    config: Any  # Usually a Dict representing TrainingConfig
    created_at: str
    updated_at: str
    error_msg: Optional[str] = None
    last_checkpoint_path: Optional[str] = None
