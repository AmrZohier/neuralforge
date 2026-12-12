import time
import pytorch_lightning as pl
from backend.core.paths import get_checkpoints_dir
from core.ipc import IPCClient

class MetricsCallback(pl.Callback):
    """Hooks into the Lightning training loop to emit metrics over IPC."""
    def __init__(self, job_id: str):
        super().__init__()
        self.job_id = job_id
        self._total_epochs = None
        self._last_batch_end_time = None
        self._batch_start_time = None
        
    def on_train_epoch_start(self, trainer, pl_module):
        self._last_batch_end_time = time.time()

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self._batch_start_time = time.time()
        
    def _emit(self, trainer, pl_module, step=None, extra_metrics=None):
        if self._total_epochs is None:
            self._total_epochs = trainer.max_epochs or 0
        
        metrics = trainer.callback_metrics
        payload = {
            "job_id": self.job_id,
            "step": step if step is not None else trainer.global_step,
            "epoch": trainer.current_epoch + 1,  # 1-indexed for display
            "total_epochs": self._total_epochs,
            "timestamp": time.time(),
        }
        
        # Only include metrics that exist in callback_metrics
        # Note: NaN/Infinity sanitization is handled by _sanitize_floats in ipc.py
        if "train_loss" in metrics:
            payload["train_loss"] = float(metrics["train_loss"])
        if "val_loss" in metrics:
            payload["val_loss"] = float(metrics["val_loss"])
        if "train_acc" in metrics:
            payload["train_acc"] = float(metrics["train_acc"])
        if "val_acc" in metrics:
            payload["val_acc"] = float(metrics["val_acc"])
            
        if extra_metrics:
            payload.update(extra_metrics)
            
        IPCClient.emit_metrics(payload)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        now = time.time()
        compute_time = (now - self._batch_start_time) * 1000 if self._batch_start_time else 0
        data_load_time = (self._batch_start_time - self._last_batch_end_time) * 1000 if self._last_batch_end_time and self._batch_start_time else 0
        self._last_batch_end_time = now
        
        # Calculate grad_norm
        total_norm = 0.0
        for p in pl_module.parameters():
            if p.grad is not None:
                param_norm = p.grad.detach().data.norm(2)
                total_norm += param_norm.item() ** 2
        grad_norm = total_norm ** 0.5
        
        # Get learning rate
        lr = 0.0
        if trainer.optimizers:
            lr = trainer.optimizers[0].param_groups[0]['lr']
            
        self._emit(trainer, pl_module, extra_metrics={
            "compute_time_ms": compute_time,
            "data_load_time_ms": data_load_time,
            "grad_norm": grad_norm,
            "learning_rate": lr
        })

    def on_validation_epoch_end(self, trainer, pl_module):
        extra = {}
        for cb in trainer.callbacks:
            if type(cb).__name__ == 'EarlyStopping':
                extra["es_wait_count"] = getattr(cb, 'wait_count', 0)
                extra["es_patience"] = getattr(cb, 'patience', 0)
                break
        self._emit(trainer, pl_module, extra_metrics=extra)

class HeartbeatCallback(pl.Callback):
    """Emits periodic heartbeats to prove the worker is still alive."""
    def __init__(self, interval_sec=2.0):
        super().__init__()
        self.interval_sec = interval_sec
        self.last_heartbeat = 0.0

    def _check_heartbeat(self):
        now = time.time()
        if now - self.last_heartbeat > self.interval_sec:
            IPCClient.emit_heartbeat()
            self.last_heartbeat = now

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self._check_heartbeat()
        
    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        self._check_heartbeat()
