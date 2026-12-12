from fastapi import APIRouter, Depends, HTTPException
from backend.api.auth.token import verify_token
from sqlmodel import Session
from backend.db.database import get_session
from backend.db.models import CalibrationFeedback
import json
from typing import Dict, Any

router = APIRouter(
    prefix="/diagnostics",
    tags=["diagnostics"],
    dependencies=[Depends(verify_token)]
)

@router.post("/feedback")
async def submit_feedback(feedback: Dict[str, Any], session: Session = Depends(get_session)):
    """
    V2 Calibration Control: Stores user feedback on whether a diagnosis 
    was correct, powering the scale-normalized calibration loop.
    """
    job_id = feedback.get("job_id")
    rule_id = feedback.get("rule_id")
    was_correct = feedback.get("was_correct")
    context = feedback.get("context", {})
    
    # Store to database here
    fb = CalibrationFeedback(
        job_id=job_id,
        rule_id=rule_id,
        was_correct=was_correct,
        context_json=json.dumps(context)
    )
    session.add(fb)
    session.commit()
    
    return {"status": "saved"}
