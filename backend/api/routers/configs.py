from fastapi import APIRouter, Depends, HTTPException
from typing import List, Dict, Any
from backend.api.auth.token import verify_token
from schemas.job_config import TrainingConfig

router = APIRouter(
    prefix="/config",
    tags=["config"],
    dependencies=[Depends(verify_token)]
)

@router.get("/schema")
async def get_config_schema() -> Dict[str, Any]:
    """
    Returns the JSON Schema of TrainingConfig along with field metadata 
    for dynamic form generation in the frontend.
    """
    return TrainingConfig.model_json_schema()

@router.post("/validate")
async def validate_config(config: Dict[str, Any]):
    """Validates a partial or full config object."""
    try:
        # Validate and return the parsed Pydantic model
        validated = TrainingConfig(**config)
        return {"valid": True, "config": validated.model_dump()}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
