from pydantic import BaseModel
from typing import Optional

class DatasetMeta(BaseModel):
    id: str
    name: str
    path: str
    format: str
    num_samples: Optional[int] = None
    created_at: str
