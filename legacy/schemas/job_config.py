from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List

class TrainingConfig(BaseModel):
    model_template: str = Field(..., description="ID of the model template to use")
    dataset_id: str = Field(..., description="ID of the dataset")
    batch_size: int = Field(32, ge=1, le=1024, description="Training batch size")
    epochs: int = Field(10, ge=1, le=1000, description="Number of epochs to train")
    learning_rate: float = Field(0.001, gt=0, description="Initial learning rate")
    optimizer: str = Field("adam", description="Optimizer algorithm (adam, sgd)")
    
    # Missing fields from audit report
    target_column: Optional[str] = Field(None, description="Target column for training")
    normalization: Optional[str] = Field("none", description="Normalization method")
    drop_columns: Optional[List[str]] = Field([], description="Columns to drop")
    val_split: Optional[float] = Field(0.2, description="Validation split ratio")
    
    # Architecture
    hidden_layers: Optional[str] = Field(None, description="Hidden layers configuration")
    conv_layers: Optional[str] = Field(None, description="Convolutional layers configuration")
    fc_layers: Optional[str] = Field(None, description="Fully connected layers configuration")
    activation: Optional[str] = Field("ReLU", description="Activation function")
    dropout: Optional[float] = Field(0.2, description="Dropout rate")
    
    # Expert fields (hidden in beginner mode UI by field metadata mapping)
    scheduler: Optional[str] = Field(None, description="LR scheduler")
    early_stopping: bool = Field(True, description="Stop training when validation loss plateaus")
    run_hpo: Optional[bool] = Field(False, description="Run Hyperparameter Optimization")
    
    class Config:
        json_schema_extra = {
            "beginner_visible_fields": ["model_template", "dataset_id", "batch_size", "epochs", "learning_rate", "optimizer"]
        }
