"""
NeuralForge — Exports API Router
Handles model export to various formats and file downloads.
"""

import uuid
import json
from pathlib import Path
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlmodel import select, Session

from backend.api.auth.token import verify_token
from backend.core.paths import get_exports_dir, get_checkpoints_dir, get_app_dir
from backend.jobs.exporter import export_model, EXPORT_FORMATS
from backend.db.database import get_session
from backend.db.models import ExportRecord, Job

router = APIRouter(
    prefix="/exports",
    tags=["exports"],
    dependencies=[Depends(verify_token)]
)

@router.get("/formats")
async def list_formats():
    """Return available export formats."""
    return [
        {"id": k, "label": v["label"], "extension": v["extension"]}
        for k, v in EXPORT_FORMATS.items()
    ]


@router.get("/")
async def list_exports(session: Session = Depends(get_session)):
    """List all exported models."""
    exports = session.exec(select(ExportRecord).order_by(ExportRecord.created_at.desc())).all()
    return [e.dict() for e in exports]


@router.post("/{job_id}")
async def create_export(job_id: str, format: str = "pth", session: Session = Depends(get_session)):
    """Export a trained model to the specified format."""
    # Find the model checkpoint
    job = session.get(Job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    if job.status != "completed":
        raise HTTPException(status_code=400, detail=f"Job is not completed (status: {job.status})")
    
    # Try getting model path from config or fallback
    config = json.loads(job.config_json)
    job_name = f"{config.get('model_template', 'unknown')} - {config.get('dataset_id', 'unknown')}"
    
    model_path = job.last_checkpoint_path # We don't have model_path in Job exactly, let's use last_checkpoint_path or default
    if not model_path or not Path(model_path).exists():
        # Fallback: check default location
        model_path = str(get_checkpoints_dir() / job_id / "final_model.pth")
        if not Path(model_path).exists():
            raise HTTPException(status_code=404, detail="No model checkpoint found for this job")
    
    if format not in EXPORT_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown format '{format}'. Available: {list(EXPORT_FORMATS.keys())}"
        )
    
    # Export
    output_dir = str(get_exports_dir() / job_id)
    try:
        result = export_model(model_path, output_dir, format, job_id)
    except Exception as e:
        if format == "onnx":
            try:
                # Fallback to .pth
                result = export_model(model_path, output_dir, "pth", job_id)
                # Return the fallback result along with a warning
                # The prompt requested "falls back to exporting a raw .pth checkpoint, returning a clear JSON response explaining the fallback."
                result["fallback_warning"] = f"ONNX export failed: {str(e)}. Fell back to PyTorch (.pth) export."
            except Exception as e2:
                raise HTTPException(status_code=500, detail=f"Export failed, and fallback to .pth also failed: {str(e2)}")
        else:
            raise HTTPException(status_code=500, detail=f"Export failed: {str(e)}")
    
    # Record the export
    export_record = ExportRecord(
        id=str(uuid.uuid4()),
        job_id=job_id,
        job_name=job_name,
        format=result.get("format", format),
        label=result["label"],
        filename=result["filename"],
        path=result["path"],
        size=result["size"],
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    
    session.add(export_record)
    session.commit()
    
    resp = export_record.dict()
    if "fallback_warning" in result:
        resp["fallback_warning"] = result["fallback_warning"]
        
    return resp


@router.get("/{export_id}/download")
async def download_export(export_id: str, session: Session = Depends(get_session)):
    """Download an exported model file."""
    record = session.get(ExportRecord, export_id)
    
    if not record:
        raise HTTPException(status_code=404, detail="Export not found")
    
    file_path = Path(record.path)
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Export file not found on disk")
    
    return FileResponse(
        path=str(file_path),
        filename=record.filename,
        media_type="application/octet-stream",
    )


@router.delete("/{export_id}")
async def delete_export(export_id: str, session: Session = Depends(get_session)):
    """Delete an export record and its file."""
    record = session.get(ExportRecord, export_id)
    
    if not record:
        raise HTTPException(status_code=404, detail="Export not found")
    
    # Delete file
    file_path = Path(record.path)
    if file_path.exists():
        file_path.unlink()
    
    session.delete(record)
    session.commit()
    
    return {"status": "deleted"}
