import os
import torch
from core.ipc import IPCClient

def export_model(model: torch.nn.Module, dummy_input: torch.Tensor, output_path: str):
    """
    V2 Export Pipeline:
    Attempts ONNX export first. If it fails due to unsupported ops, 
    falls back to a raw PyTorch TorchScript/checkpoint and emits a clear error.
    """
    IPCClient.emit_status("exporting", "Attempting ONNX export...")
    
    onnx_path = output_path + ".onnx"
    try:
        torch.onnx.export(
            model,
            dummy_input,
            onnx_path,
            export_params=True,
            opset_version=14,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output']
        )
        IPCClient.emit_status("completed", f"Exported to {onnx_path}")
        return onnx_path
        
    except Exception as e:
        error_msg = str(e)
        IPCClient.emit_status("warning", f"ONNX export failed: {error_msg}. Falling back to TorchScript.")
        
        ts_path = output_path + ".pt"
        try:
            traced_script_module = torch.jit.trace(model, dummy_input)
            traced_script_module.save(ts_path)
            IPCClient.emit_status("completed", f"Fallback export to {ts_path}")
            return ts_path
        except Exception as fallback_e:
            IPCClient.emit_status("failed", f"Fallback export also failed: {str(fallback_e)}")
            raise
