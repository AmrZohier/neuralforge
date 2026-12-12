import os
import shutil
import tempfile
import pytorch_lightning as pl

class CrashSafeCheckpoint(pl.Callback):
    """
    Saves the full PyTorch Lightning trainer state (model weights, optimizer, 
    LR scheduler, RNG state) periodically to ensure we can resume cleanly 
    if the worker process dies unexpectedly (V2 Section 6.1).
    """
    def __init__(self, dirpath: str, save_every_n_epochs: int = 1):
        super().__init__()
        self.dirpath = dirpath
        self.save_every_n_epochs = save_every_n_epochs
        os.makedirs(self.dirpath, exist_ok=True)
        
    def _save_atomic(self, trainer):
        # Save to a temporary file first, then atomic rename
        fd, temp_path = tempfile.mkstemp(dir=self.dirpath, suffix=".tmp")
        os.close(fd)
        
        try:
            trainer.save_checkpoint(temp_path)
            
            # Atomic rename over the latest checkpoint
            final_path = os.path.join(self.dirpath, "latest.ckpt")
            if os.name == 'nt':
                # Windows atomic rename
                if os.path.exists(final_path):
                    os.remove(final_path)
            shutil.move(temp_path, final_path)
        except Exception:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            raise

    def on_train_epoch_end(self, trainer, pl_module):
        if (trainer.current_epoch + 1) % self.save_every_n_epochs == 0:
            self._save_atomic(trainer)

    def on_exception(self, trainer, pl_module, exception):
        """Try to save a final checkpoint right before we crash, if possible."""
        try:
            self._save_atomic(trainer)
        except Exception:
            pass # We're already crashing, don't mask the original error
