"""
NeuralForge — Dataset Management API
Handles file uploads (CSV / ZIP), listing, peeking, and deletion.
"""

import os
import uuid
import json
import shutil
import zipfile
from pathlib import Path
from typing import List, Optional
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from fastapi.responses import JSONResponse
from backend.api.auth.token import verify_token
from backend.core.paths import get_datasets_dir

router = APIRouter(
    prefix="/datasets",
    tags=["datasets"],
    dependencies=[Depends(verify_token)]
)

ALLOWED_EXTENSIONS = {".csv", ".json", ".zip"}


def _meta_path(dataset_id: str) -> Path:
    return get_datasets_dir() / dataset_id / "meta.json"


def _read_meta(dataset_id: str) -> Optional[dict]:
    mp = _meta_path(dataset_id)
    if mp.exists():
        return json.loads(mp.read_text(encoding="utf-8"))
    return None


def _write_meta(dataset_id: str, meta: dict):
    mp = _meta_path(dataset_id)
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _detect_zip_structure(extract_dir: Path) -> dict:
    """Inspect an extracted ZIP and classify its structure."""
    # Collect all files
    all_files = list(extract_dir.rglob("*"))
    csv_files = [f for f in all_files if f.suffix.lower() == ".csv" and f.is_file()]
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp"}
    image_files = [f for f in all_files if f.suffix.lower() in image_exts and f.is_file()]

    # Pattern A: Pre-split CSVs (train.csv, test.csv, optionally val.csv)
    csv_names = {f.stem.lower(): f for f in csv_files}
    if "train" in csv_names:
        splits = {"train": str(csv_names["train"].relative_to(extract_dir))}
        if "test" in csv_names:
            splits["test"] = str(csv_names["test"].relative_to(extract_dir))
        if "val" in csv_names:
            splits["val"] = str(csv_names["val"].relative_to(extract_dir))
        elif "validation" in csv_names:
            splits["val"] = str(csv_names["validation"].relative_to(extract_dir))
        return {"type": "csv_splits", "splits": splits}

    # Pattern B: Single CSV
    if len(csv_files) == 1:
        return {
            "type": "single_csv",
            "file": str(csv_files[0].relative_to(extract_dir)),
        }

    # Pattern C/D: Image folders
    if image_files:
        # Check for pre-split structure: train/, test/
        top_dirs = {d.name.lower() for d in extract_dir.iterdir() if d.is_dir()}
        if "train" in top_dirs:
            splits = {}
            for split_name in ("train", "test", "val", "validation"):
                split_dir = extract_dir / split_name
                if not split_dir.exists():
                    # Try case-insensitive
                    for d in extract_dir.iterdir():
                        if d.is_dir() and d.name.lower() == split_name:
                            split_dir = d
                            break
                if split_dir.exists() and split_dir.is_dir():
                    classes = [c.name for c in split_dir.iterdir() if c.is_dir()]
                    actual_name = "val" if split_name == "validation" else split_name
                    splits[actual_name] = {
                        "path": str(split_dir.relative_to(extract_dir)),
                        "classes": classes,
                    }
            if splits:
                return {"type": "image_splits", "splits": splits}

        # Flat image folders (class_a/, class_b/)
        class_dirs = [
            d for d in extract_dir.iterdir()
            if d.is_dir() and any(f.suffix.lower() in image_exts for f in d.iterdir() if f.is_file())
        ]
        if class_dirs:
            classes = [d.name for d in class_dirs]
            return {"type": "image_flat", "classes": classes}

    return {"type": "unknown", "file_count": len(all_files)}


def _csv_info(csv_path: Path) -> dict:
    """Read basic info from a CSV file."""
    import csv as csv_mod
    info = {"columns": [], "num_rows": 0, "preview": []}
    try:
        with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv_mod.reader(f)
            headers = next(reader, None)
            if headers:
                info["columns"] = headers
            rows = []
            for i, row in enumerate(reader):
                if i < 5:
                    rows.append(row)
                info["num_rows"] = i + 1
            info["preview"] = rows
    except Exception:
        pass
    return info


@router.post("/upload")
async def upload_dataset(file: UploadFile = File(...)):
    """Upload a CSV or ZIP dataset file."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {ALLOWED_EXTENSIONS}",
        )

    dataset_id = str(uuid.uuid4())
    dataset_dir = get_datasets_dir() / dataset_id
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # Save the uploaded file
    file_path = dataset_dir / file.filename
    with open(file_path, "wb") as f:
        content = await file.read()
        f.write(content)

    file_size = file_path.stat().st_size
    meta = {
        "id": dataset_id,
        "name": file.filename,
        "original_name": file.filename,
        "format": ext.lstrip("."),
        "size": file_size,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    if ext == ".csv":
        csv_info = _csv_info(file_path)
        meta["columns"] = csv_info["columns"]
        meta["num_rows"] = csv_info["num_rows"]
        meta["structure"] = {"type": "single_csv", "file": file.filename}
    elif ext == ".zip":
        # Extract and inspect
        extract_dir = dataset_dir / "extracted"
        try:
            with zipfile.ZipFile(file_path, "r") as zf:
                zf.extractall(extract_dir)
        except zipfile.BadZipFile:
            shutil.rmtree(dataset_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail="Invalid ZIP file")

        structure = _detect_zip_structure(extract_dir)
        meta["structure"] = structure

        # If it contains CSVs, also extract column info
        if structure["type"] in ("single_csv", "csv_splits"):
            if structure["type"] == "single_csv":
                csv_path = extract_dir / structure["file"]
            else:
                csv_path = extract_dir / structure["splits"]["train"]
            csv_info = _csv_info(csv_path)
            meta["columns"] = csv_info["columns"]
            meta["num_rows"] = csv_info["num_rows"]
    elif ext == ".json":
        meta["structure"] = {"type": "json"}

    _write_meta(dataset_id, meta)

    return meta


@router.get("/")
async def list_datasets():
    """List all uploaded datasets."""
    datasets_dir = get_datasets_dir()
    result = []
    if datasets_dir.exists():
        for d in sorted(datasets_dir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            if d.is_dir():
                meta = _read_meta(d.name)
                if meta:
                    result.append(meta)
    return result


@router.get("/{dataset_id}")
async def get_dataset(dataset_id: str):
    """Get dataset metadata."""
    meta = _read_meta(dataset_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return meta


@router.get("/{dataset_id}/peek")
async def peek_dataset(dataset_id: str):
    """Return first 5 rows + column names + analysis of a CSV dataset."""
    meta = _read_meta(dataset_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Dataset not found")

    dataset_dir = get_datasets_dir() / dataset_id
    structure = meta.get("structure", {})

    # Find the CSV to peek at
    csv_path = None
    if structure.get("type") == "single_csv":
        csv_path = dataset_dir / structure.get("file", "")
    elif structure.get("type") == "csv_splits":
        csv_path = dataset_dir / "extracted" / structure["splits"]["train"]
    elif meta.get("format") == "csv":
        # Fallback: find the CSV in the dataset dir
        for f in dataset_dir.iterdir():
            if f.suffix.lower() == ".csv":
                csv_path = f
                break

    if not csv_path or not csv_path.exists():
        raise HTTPException(status_code=400, detail="No CSV file found in dataset")

    import pandas as pd
    try:
        df = pd.read_csv(csv_path)
        target_col = df.columns[-1] if not df.empty else None
        
        # Basic Analysis
        null_counts = df.isnull().sum().to_dict()
        total_nulls = df.isnull().sum().sum()
        
        # Target classes
        target_classes = []
        if target_col:
            target_classes = df[target_col].dropna().unique().tolist()
            # Limit to top 20 if there are too many (e.g. regression)
            if len(target_classes) > 20:
                target_classes = target_classes[:20] + ["..."]
        
        # Prepare preview (first 5 rows)
        preview_df = df.head(5).fillna("")
        preview = preview_df.astype(str).values.tolist()
        columns = df.columns.tolist()
        # Convert dtypes to string
        dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}
        
        import numpy as np
        
        # Calculate target distribution and correlations
        target_distribution = {}
        target_type = "unknown"
        correlations = {}
        
        if target_col:
            unique_vals = df[target_col].dropna().unique()
            # If not numeric, or if numeric with <= 20 unique values -> Classification
            if not pd.api.types.is_numeric_dtype(df[target_col]) or len(unique_vals) <= 20:
                target_type = "classification"
                vc = df[target_col].value_counts(normalize=True).to_dict()
                # Limit to top 20
                sorted_vc = sorted(vc.items(), key=lambda x: x[1], reverse=True)[:20]
                target_distribution = {str(k): float(v) for k, v in sorted_vc}
                
                # Correlation: label encode if not numeric
                if not pd.api.types.is_numeric_dtype(df[target_col]):
                    temp_target = df[target_col].astype('category').cat.codes
                else:
                    temp_target = df[target_col]
                    
                num_df = df.select_dtypes(include=[np.number])
                if not num_df.empty:
                    # Ignore the target col itself if it's in num_df
                    features_only = num_df.drop(columns=[target_col], errors='ignore')
                    if not features_only.empty:
                        corr = features_only.corrwith(temp_target).to_dict()
                        correlations = {str(k): (float(v) if not pd.isna(v) else 0.0) for k, v in corr.items()}
            else:
                target_type = "regression"
                num_df = df.select_dtypes(include=[np.number])
                if not num_df.empty and target_col in num_df.columns:
                    features_only = num_df.drop(columns=[target_col])
                    if not features_only.empty:
                        corr = features_only.corrwith(df[target_col]).to_dict()
                        correlations = {str(k): (float(v) if not pd.isna(v) else 0.0) for k, v in corr.items()}
        
        # Calculate stats for numeric columns
        stats = {}
        for col in df.select_dtypes(include=[np.number]).columns:
            desc = df[col].describe()
            stats[col] = {
                k: float(v) if not pd.isna(v) else None
                for k, v in desc.items()
            }
            
        # Calculate unique classes for categorical/string columns
        categorical_stats = {}
        for col in df.select_dtypes(include=['object', 'string', 'category']).columns:
            unique_vals = df[col].dropna().unique()
            if len(unique_vals) <= 50:
                categorical_stats[col] = [str(v) for v in unique_vals]
            else:
                categorical_stats[col] = [str(v) for v in unique_vals[:50]] + ["..."]
        
        return {
            "columns": columns,
            "num_rows": len(df),
            "preview": preview,
            "target_column": target_col,
            "analysis": {
                "total_nulls": int(total_nulls),
                "null_counts": {k: int(v) for k, v in null_counts.items() if v > 0},
                "target_classes": [str(c) for c in target_classes],
                "target_type": target_type,
                "target_distribution": target_distribution,
                "correlations": correlations,
                "dtypes": dtypes,
                "stats": stats,
                "categorical_stats": categorical_stats
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to analyze dataset: {str(e)}")


@router.delete("/{dataset_id}")
async def delete_dataset(dataset_id: str):
    """Delete a dataset and its files."""
    dataset_dir = get_datasets_dir() / dataset_id
    if not dataset_dir.exists():
        raise HTTPException(status_code=404, detail="Dataset not found")
    shutil.rmtree(dataset_dir, ignore_errors=True)
    return {"status": "deleted", "id": dataset_id}
