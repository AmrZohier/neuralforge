import pytorch_lightning as pl
import torch
import torch.nn as nn
from typing import Dict, Any

class BaseTrainingModule(pl.LightningModule):
    """
    Base wrapper for all model templates. 
    Handles the standard training/validation steps and optimizer setup based on the config.
    """
    def __init__(self, model: nn.Module, config: Dict[str, Any]):
        super().__init__()
        self.model = model
        self.config = config
        is_classification = config.get("task") == "classification" or config.get("model_template") == "classification"
        self.criterion = nn.CrossEntropyLoss() if is_classification else nn.MSELoss()

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.criterion(y_hat, y)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        
        # Simple accuracy for classification
        is_classification = self.config.get("task") == "classification" or self.config.get("model_template") == "classification"
        if is_classification:
            acc = (y_hat.argmax(dim=-1) == y).float().mean()
            self.log("train_acc", acc, on_step=True, on_epoch=True, prog_bar=True)
            
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.criterion(y_hat, y)
        self.log("val_loss", loss, on_epoch=True, prog_bar=True)
        
        is_classification = self.config.get("task") == "classification" or self.config.get("model_template") == "classification"
        if is_classification:
            acc = (y_hat.argmax(dim=-1) == y).float().mean()
            self.log("val_acc", acc, on_epoch=True, prog_bar=True)
            
        return loss

    def configure_optimizers(self):
        lr = self.config.get("learning_rate", 0.001)
        opt_name = self.config.get("optimizer", "adam").lower()
        
        if opt_name == "sgd":
            optimizer = torch.optim.SGD(self.parameters(), lr=lr)
        else:
            optimizer = torch.optim.Adam(self.parameters(), lr=lr)
            
        scheduler_name = self.config.get("scheduler")
        if not scheduler_name:
            return optimizer
            
        scheduler_name = scheduler_name.lower()
        if scheduler_name == "cosineannealing" or scheduler_name == "cosine":
            epochs = self.config.get("epochs", 10)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
            return {"optimizer": optimizer, "lr_scheduler": scheduler}
        elif scheduler_name == "steplr" or scheduler_name == "step":
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
            return {"optimizer": optimizer, "lr_scheduler": scheduler}
        elif scheduler_name == "reducelronplateau" or scheduler_name == "plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3)
            return {"optimizer": optimizer, "lr_scheduler": scheduler, "monitor": "val_loss"}
            
        return optimizer
