"""
NeuralForge — Model Exporter
Exports trained models to various formats:
  - .pth (PyTorch state_dict)
  - ONNX
  - TorchScript
  - SafeTensors
"""

from pathlib import Path
from typing import Optional

def _rebuild_model(checkpoint: dict):
    """Reconstruct the model architecture from saved config."""
    import sys
    import torch
    import torch.nn as nn
    
    # Add ml-engine to path so we can reuse the dynamic architecture builder
    project_root = Path(__file__).parent.parent.parent
    ml_engine_path = project_root / "ml-engine"
    if str(ml_engine_path) not in sys.path:
        sys.path.insert(0, str(ml_engine_path))
        
    from core.runner import TrainingRunner
    
    input_dim = checkpoint.get("input_dim", 10)
    num_classes = checkpoint.get("num_classes", 2)
    config = checkpoint.get("config", {})
    
    # Ensure backward compatibility if no config was saved
    if not config:
        config["model_template"] = checkpoint.get("model_template", "classification")
        
    runner = TrainingRunner(config)
    model = runner._build_model(input_dim, num_classes)
    
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, input_dim


def export_pth(checkpoint_path: str, output_path: str) -> str:
    """Export as .pth file (raw PyTorch weights)."""
    import shutil
    shutil.copy2(checkpoint_path, output_path)
    return output_path


def export_onnx(checkpoint_path: str, output_path: str) -> str:
    """Export to ONNX format."""
    import torch
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model, input_dim = _rebuild_model(checkpoint)
    
    dummy_input = torch.randn(1, input_dim)
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )
    return output_path


def export_torchscript(checkpoint_path: str, output_path: str) -> str:
    """Export to TorchScript format."""
    import torch
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model, input_dim = _rebuild_model(checkpoint)
    
    dummy_input = torch.randn(1, input_dim)
    traced = torch.jit.trace(model, dummy_input)
    traced.save(output_path)
    return output_path


def export_safetensors(checkpoint_path: str, output_path: str) -> str:
    """Export to SafeTensors format."""
    import torch
    try:
        from safetensors.torch import save_file
    except ImportError:
        raise RuntimeError(
            "safetensors package is not installed. "
            "Install it with: pip install safetensors"
        )
    
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["model_state_dict"]
    save_file(state_dict, output_path)
    return output_path


EXPORT_FORMATS = {
    "pth": {"func": export_pth, "extension": ".pth", "label": "PyTorch Weights (.pth)"},
    "onnx": {"func": export_onnx, "extension": ".onnx", "label": "ONNX (.onnx)"},
    "torchscript": {"func": export_torchscript, "extension": ".pt", "label": "TorchScript (.pt)"},
    "safetensors": {"func": export_safetensors, "extension": ".safetensors", "label": "SafeTensors (.safetensors)"},
}


def export_model(checkpoint_path: str, output_dir: str, format: str, job_id: str) -> dict:
    """
    Export a model from a checkpoint to the specified format.
    Returns metadata about the exported file.
    """
    if format not in EXPORT_FORMATS:
        raise ValueError(f"Unknown format '{format}'. Available: {list(EXPORT_FORMATS.keys())}")
    
    fmt = EXPORT_FORMATS[format]
    output_path = str(Path(output_dir) / f"{job_id}{fmt['extension']}")
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    fmt["func"](checkpoint_path, output_path)
    
    file_size = Path(output_path).stat().st_size
    
    return {
        "path": output_path,
        "format": format,
        "label": fmt["label"],
        "size": file_size,
        "filename": Path(output_path).name,
    }
