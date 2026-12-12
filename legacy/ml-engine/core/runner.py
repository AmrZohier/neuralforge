"""
NeuralForge ML Engine — Training Runner
Orchestrates dataset loading, model creation, and PyTorch Lightning training.
Supports CSV and image datasets with configurable train/val splits.
"""

import os
import sys
import json
import traceback
import pytorch_lightning as pl
from pathlib import Path
from core.ipc import IPCClient

class TrainingRunner:
    """Orchestrates the PyTorch Lightning Trainer setup and execution."""
    def __init__(self, config: dict):
        self.config = config
        self.job_id = config.get("job_id", "unknown")
        
    def _resolve_dataset_path(self) -> Path:
        """Find the dataset files on disk."""
        from backend.core.paths import get_datasets_dir
        dataset_id = self.config.get("dataset_id", "")
        dataset_dir = get_datasets_dir() / dataset_id
        
        if not dataset_dir.exists():
            # Try matching by name (backwards compat)
            datasets_root = get_datasets_dir()
            for d in datasets_root.iterdir():
                if d.is_dir():
                    meta_path = d / "meta.json"
                    if meta_path.exists():
                        meta = json.loads(meta_path.read_text(encoding="utf-8"))
                        if meta.get("name") == dataset_id or meta.get("id") == dataset_id:
                            return d
            raise FileNotFoundError(f"Dataset '{dataset_id}' not found")
        return dataset_dir

    def _get_normalize_mask(self, X_df_columns, encodings):
        import numpy as np
        skip_cols = self.config.get("skip_normalization_cols", None)
        if skip_cols is None:
            if not self.config.get("skip_encoded_normalization", True):
                return np.ones(len(X_df_columns), dtype=bool)
            skip_cols = list(encodings.keys())
            
        mask = np.ones(len(X_df_columns), dtype=bool)
        for i, col in enumerate(X_df_columns):
            if col in skip_cols:
                mask[i] = False
            elif col in encodings and encodings[col] == "label" and col in skip_cols:
                mask[i] = False
            else:
                for orig_col, enc_type in encodings.items():
                    if enc_type == "one_hot" and col.startswith(orig_col + "_") and orig_col in skip_cols:
                        mask[i] = False
        return mask

    def _load_csv_dataset(self, csv_path: Path, val_split: float = 0.2):
        """Load a CSV file into train/val PyTorch DataLoaders."""
        import torch
        import pandas as pd
        import numpy as np
        from torch.utils.data import DataLoader, TensorDataset
        
        df = pd.read_csv(csv_path)
        if df.empty:
            raise ValueError(f"CSV file is empty: {csv_path}")
            
        # Apply Missing Values Strategy
        missing_strategy = self.config.get("missing_values_strategy", "drop_rows")
        if missing_strategy == "drop_rows":
            df.dropna(inplace=True)
        elif missing_strategy == "fill_zero":
            df.fillna(0, inplace=True)
        elif missing_strategy == "fill_mean":
            df.fillna(df.mean(numeric_only=True), inplace=True)
            df.fillna("", inplace=True)
        elif missing_strategy == "fill_median":
            df.fillna(df.median(numeric_only=True), inplace=True)
            df.fillna("", inplace=True)
        
        if df.empty:
            raise ValueError("Dataset is empty after dropping missing values.")
        
        # Target = last column (as specified by user)
        target_col = self.config.get("target_column", df.columns[-1])
        drop_columns = self.config.get("drop_columns", [])
        
        feature_cols = [c for c in df.columns if c != target_col and c not in drop_columns]
        if not feature_cols:
            raise ValueError("Dataset must have at least one feature column besides the target")
        
        # Handle non-numeric features by encoding
        X_df = df[feature_cols].copy()
        
        encodings = self.config.get("column_encodings", {})
        for col in list(X_df.columns):
            if col in encodings:
                enc = encodings[col]
                if enc == "drop":
                    X_df.drop(columns=[col], inplace=True)
                elif enc == "label":
                    X_df[col] = X_df[col].astype("category").cat.codes
                elif enc == "one_hot":
                    X_df = pd.get_dummies(X_df, columns=[col], drop_first=False)
        
        # Auto-drop remaining objects and convert bools
        for col in list(X_df.columns):
            if not pd.api.types.is_numeric_dtype(X_df[col]) and not pd.api.types.is_bool_dtype(X_df[col]):
                X_df.drop(columns=[col], inplace=True)
            elif pd.api.types.is_bool_dtype(X_df[col]):
                X_df[col] = X_df[col].astype("float32")
                
        X_numpy = X_df.astype("float32").values
        
        # Handle target column
        y_series = df[target_col]
        is_classification = self.config.get("model_template") in ("classification", "image_cnn")
        
        if is_classification:
            if not pd.api.types.is_numeric_dtype(y_series):
                y_series = y_series.astype("category").cat.codes
            y_numpy = y_series.astype("int64").values
            num_classes = int(y_numpy.max()) + 1
        else:
            if not pd.api.types.is_numeric_dtype(y_series):
                y_series = y_series.astype("category").cat.codes
            y_numpy = y_series.astype("float32").values
            num_classes = 1
        
        # Split into train/val
        n = len(X_numpy)
        indices = np.random.permutation(n)
        val_size = max(1, int(n * val_split))
        train_size = n - val_size
        
        train_idx = indices[:train_size]
        val_idx = indices[train_size:]
        
        X_train_np = X_numpy[train_idx]
        X_val_np = X_numpy[val_idx]
        y_train_np = y_numpy[train_idx]
        y_val_np = y_numpy[val_idx]
        
        # Apply Normalization
        normalization = self.config.get("normalization", "none")
        self.normalization_params = {}
        normalize_mask = self._get_normalize_mask(X_df.columns, encodings)
        
        if normalization == "standard" and normalize_mask.any():
            mean = X_train_np[:, normalize_mask].mean(axis=0, keepdims=True)
            std = X_train_np[:, normalize_mask].std(axis=0, keepdims=True) + 1e-8
            X_train_np[:, normalize_mask] = (X_train_np[:, normalize_mask] - mean) / std
            X_val_np[:, normalize_mask] = (X_val_np[:, normalize_mask] - mean) / std
            self.normalization_params = {"mean": mean.tolist(), "std": std.tolist()}
        elif normalization == "minmax" and normalize_mask.any():
            v_min = X_train_np[:, normalize_mask].min(axis=0, keepdims=True)
            v_max = X_train_np[:, normalize_mask].max(axis=0, keepdims=True)
            range_vals = v_max - v_min + 1e-8
            X_train_np[:, normalize_mask] = (X_train_np[:, normalize_mask] - v_min) / range_vals
            X_val_np[:, normalize_mask] = (X_val_np[:, normalize_mask] - v_min) / range_vals
            self.normalization_params = {"v_min": v_min.tolist(), "v_max": v_max.tolist(), "range_vals": range_vals.tolist()}
            
        # Emit data preview (normalized)
        preview_data = []
        train_cols = list(X_df.columns)
        for row in X_train_np[:3]:
            preview_data.append({str(k): float(v) for k, v in zip(train_cols, row)})
        IPCClient.send_message("data_preview", {"rows": preview_data})
            
        X_train = torch.tensor(X_train_np, dtype=torch.float32)
        y_train = torch.tensor(y_train_np, dtype=torch.long if is_classification else torch.float32)
        
        X_val = torch.tensor(X_val_np, dtype=torch.float32)
        y_val = torch.tensor(y_val_np, dtype=torch.long if is_classification else torch.float32)
        
        train_ds = TensorDataset(X_train, y_train)
        val_ds = TensorDataset(X_val, y_val)
        
        batch_size = self.config.get("batch_size", 32)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size)
        
        return train_loader, val_loader, X_train.shape[1], num_classes

    def _load_presplit_csvs(self, dataset_dir: Path, structure: dict):
        """Load pre-split CSV files (train.csv, test.csv, val.csv)."""
        import torch
        import pandas as pd
        import numpy as np
        from torch.utils.data import DataLoader, TensorDataset
        
        splits = structure["splits"]
        extract_dir = dataset_dir / "extracted"
        
        train_path = extract_dir / splits["train"]
        train_df = pd.read_csv(train_path)
        
        # Apply Missing Values Strategy
        missing_strategy = self.config.get("missing_values_strategy", "drop_rows")
        if missing_strategy == "drop_rows":
            train_df.dropna(inplace=True)
        elif missing_strategy == "fill_zero":
            train_df.fillna(0, inplace=True)
        elif missing_strategy == "fill_mean":
            train_df.fillna(train_df.mean(numeric_only=True), inplace=True)
            train_df.fillna("", inplace=True)
        elif missing_strategy == "fill_median":
            train_df.fillna(train_df.median(numeric_only=True), inplace=True)
            train_df.fillna("", inplace=True)
            
        if train_df.empty:
            raise ValueError("Training dataset is empty after dropping missing values.")
        
        target_col = self.config.get("target_column", train_df.columns[-1])
        drop_columns = self.config.get("drop_columns", [])
        feature_cols = [c for c in train_df.columns if c != target_col and c not in drop_columns]
        is_classification = self.config.get("model_template") in ("classification", "image_cnn")
        
        def df_to_numpy(df, is_train=False):
            X_df = df[feature_cols].copy()
            
            encodings = self.config.get("column_encodings", {})
            for col in list(X_df.columns):
                if col in encodings:
                    enc = encodings[col]
                    if enc == "drop":
                        X_df.drop(columns=[col], inplace=True)
                    elif enc == "label":
                        X_df[col] = X_df[col].astype("category").cat.codes
                    elif enc == "one_hot":
                        X_df = pd.get_dummies(X_df, columns=[col], drop_first=False)
            
            for col in list(X_df.columns):
                if not pd.api.types.is_numeric_dtype(X_df[col]) and not pd.api.types.is_bool_dtype(X_df[col]):
                    X_df.drop(columns=[col], inplace=True)
                elif pd.api.types.is_bool_dtype(X_df[col]):
                    X_df[col] = X_df[col].astype("float32")
                    
            if is_train:
                self._train_columns = X_df.columns
            else:
                for c in getattr(self, "_train_columns", []):
                    if c not in X_df.columns:
                        X_df[c] = 0
                if hasattr(self, "_train_columns"):
                    X_df = X_df[self._train_columns]
            X_np = X_df.astype("float32").values
            
            y_series = df[target_col]
            if is_classification:
                if not pd.api.types.is_numeric_dtype(y_series):
                    y_series = y_series.astype("category").cat.codes
                y_np = y_series.astype("int64").values
            else:
                if not pd.api.types.is_numeric_dtype(y_series):
                    y_series = y_series.astype("category").cat.codes
                y_np = y_series.astype("float32").values
            return X_np, y_np
        
        X_train_np, y_train_np = df_to_numpy(train_df, is_train=True)
        
        # Use val split if available, else use test as val
        if "val" in splits:
            val_df = pd.read_csv(extract_dir / splits["val"])
        elif "test" in splits:
            val_df = pd.read_csv(extract_dir / splits["test"])
            
        if "val_df" in locals():
            if missing_strategy == "drop_rows":
                val_df.dropna(inplace=True)
            elif missing_strategy == "fill_zero":
                val_df.fillna(0, inplace=True)
            elif missing_strategy == "fill_mean":
                val_df.fillna(val_df.mean(numeric_only=True), inplace=True)
                val_df.fillna("", inplace=True)
            elif missing_strategy == "fill_median":
                val_df.fillna(val_df.median(numeric_only=True), inplace=True)
                val_df.fillna("", inplace=True)
        else:
            # No val/test — split train
            n = len(X_train_np)
            val_size = max(1, int(n * 0.2))
            perm = np.random.permutation(n)
            
            val_idx = perm[:val_size]
            train_idx = perm[val_size:]
            
            X_val_np = X_train_np[val_idx]
            y_val_np = y_train_np[val_idx]
            X_train_np = X_train_np[train_idx]
            y_train_np = y_train_np[train_idx]
            
            normalization = self.config.get("normalization", "none")
            self.normalization_params = {}
            normalize_mask = self._get_normalize_mask(getattr(self, "_train_columns", []), self.config.get("column_encodings", {}))
            
            if normalization == "standard" and normalize_mask.any():
                mean = X_train_np[:, normalize_mask].mean(axis=0, keepdims=True)
                std = X_train_np[:, normalize_mask].std(axis=0, keepdims=True) + 1e-8
                X_train_np[:, normalize_mask] = (X_train_np[:, normalize_mask] - mean) / std
                X_val_np[:, normalize_mask] = (X_val_np[:, normalize_mask] - mean) / std
                self.normalization_params = {"mean": mean.tolist(), "std": std.tolist()}
            elif normalization == "minmax" and normalize_mask.any():
                v_min = X_train_np[:, normalize_mask].min(axis=0, keepdims=True)
                v_max = X_train_np[:, normalize_mask].max(axis=0, keepdims=True)
                range_vals = v_max - v_min + 1e-8
                X_train_np[:, normalize_mask] = (X_train_np[:, normalize_mask] - v_min) / range_vals
                X_val_np[:, normalize_mask] = (X_val_np[:, normalize_mask] - v_min) / range_vals
                self.normalization_params = {"v_min": v_min.tolist(), "v_max": v_max.tolist(), "range_vals": range_vals.tolist()}
                
            # Emit data preview (normalized)
            preview_data = []
            import numpy as np
            for row in X_train_np[:3]:
                preview_data.append({str(k): (None if np.isnan(v) else float(v)) for k, v in zip(self._train_columns, row)})
            IPCClient.send_message("data_preview", {"rows": preview_data})
            
            X_train = torch.tensor(X_train_np, dtype=torch.float32)
            y_train = torch.tensor(y_train_np, dtype=torch.long if is_classification else torch.float32)
            X_val = torch.tensor(X_val_np, dtype=torch.float32)
            y_val = torch.tensor(y_val_np, dtype=torch.long if is_classification else torch.float32)
            
            batch_size = self.config.get("batch_size", 32)
            train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size)
            num_classes = int(y_train.max().item()) + 1 if is_classification else 1
            return train_loader, val_loader, X_train.shape[1], num_classes
        
        X_val_np, y_val_np = df_to_numpy(val_df, is_train=False)
        
        normalization = self.config.get("normalization", "none")
        self.normalization_params = {}
        normalize_mask = self._get_normalize_mask(getattr(self, "_train_columns", []), self.config.get("column_encodings", {}))
        
        if normalization == "standard" and normalize_mask.any():
            mean = X_train_np[:, normalize_mask].mean(axis=0, keepdims=True)
            std = X_train_np[:, normalize_mask].std(axis=0, keepdims=True) + 1e-8
            X_train_np[:, normalize_mask] = (X_train_np[:, normalize_mask] - mean) / std
            X_val_np[:, normalize_mask] = (X_val_np[:, normalize_mask] - mean) / std
            self.normalization_params = {"mean": mean.tolist(), "std": std.tolist()}
        elif normalization == "minmax" and normalize_mask.any():
            v_min = X_train_np[:, normalize_mask].min(axis=0, keepdims=True)
            v_max = X_train_np[:, normalize_mask].max(axis=0, keepdims=True)
            range_vals = v_max - v_min + 1e-8
            X_train_np[:, normalize_mask] = (X_train_np[:, normalize_mask] - v_min) / range_vals
            X_val_np[:, normalize_mask] = (X_val_np[:, normalize_mask] - v_min) / range_vals
            self.normalization_params = {"v_min": v_min.tolist(), "v_max": v_max.tolist(), "range_vals": range_vals.tolist()}
            
        # Emit data preview (normalized)
        preview_data = []
        train_cols = list(getattr(self, "_train_columns", []))
        import numpy as np
        for row in X_train_np[:3]:
            preview_data.append({str(k): (None if np.isnan(v) else float(v)) for k, v in zip(train_cols, row)})
        IPCClient.send_message("data_preview", {"rows": preview_data})
            
        X_train = torch.tensor(X_train_np, dtype=torch.float32)
        y_train = torch.tensor(y_train_np, dtype=torch.long if is_classification else torch.float32)
        X_val = torch.tensor(X_val_np, dtype=torch.float32)
        y_val = torch.tensor(y_val_np, dtype=torch.long if is_classification else torch.float32)
        
        batch_size = self.config.get("batch_size", 32)
        train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size)
        
        num_classes = int(max(y_train.max(), y_val.max()).item()) + 1 if is_classification else 1
        return train_loader, val_loader, X_train.shape[1], num_classes

    def _build_model(self, input_dim: int, num_classes: int):
        """Build the appropriate model architecture."""
        import torch.nn as nn
        
        template = self.config.get("model_template", "classification")
        
        # Expert settings
        activation_name = self.config.get("activation", "relu").lower()
        dropout_rate = float(self.config.get("dropout", 0.2))
        
        def get_activation():
            if activation_name == "gelu":
                return nn.GELU()
            elif activation_name == "tanh":
                return nn.Tanh()
            elif activation_name == "leaky_relu":
                return nn.LeakyReLU()
            elif activation_name == "sigmoid":
                return nn.Sigmoid()
            elif activation_name == "softmax":
                return nn.Softmax(dim=1)
            return nn.ReLU()
            
        if template in ["classification", "regression"]:
            hl_str = self.config.get("hidden_layers", "128, 64")
            try:
                hidden_layers = [int(x.strip()) for x in hl_str.split(",") if x.strip()]
            except ValueError:
                hidden_layers = [128, 64]
                
            layers = []
            current_dim = input_dim
            for h in hidden_layers:
                layers.append(nn.Linear(current_dim, h))
                layers.append(get_activation())
                if dropout_rate > 0:
                    layers.append(nn.Dropout(dropout_rate))
                current_dim = h
                
            out_dim = num_classes if template == "classification" else 1
            layers.append(nn.Linear(current_dim, out_dim))
            
            model = nn.Sequential(*layers)
            
        elif template == "image_cnn":
            cl_str = self.config.get("conv_layers", "32, 64")
            fc_str = self.config.get("fc_layers", "128")
            try:
                conv_channels = [int(x.strip()) for x in cl_str.split(",") if x.strip()]
            except ValueError:
                conv_channels = [32, 64]
                
            try:
                fc_sizes = [int(x.strip()) for x in fc_str.split(",") if x.strip()]
            except ValueError:
                fc_sizes = [128]
                
            layers = []
            # Default to 3 channels for RGB images
            current_channels = 3 
            for out_channels in conv_channels:
                layers.append(nn.Conv2d(current_channels, out_channels, kernel_size=3, padding=1))
                layers.append(get_activation())
                layers.append(nn.MaxPool2d(2))
                current_channels = out_channels
                
            # Adaptive pool ensures the output is always 1x1 spatially before flatten
            layers.append(nn.AdaptiveAvgPool2d((1, 1)))
            layers.append(nn.Flatten())
            
            current_dim = current_channels
            for h in fc_sizes:
                layers.append(nn.Linear(current_dim, h))
                layers.append(get_activation())
                if dropout_rate > 0:
                    layers.append(nn.Dropout(dropout_rate))
                current_dim = h
                
            layers.append(nn.Linear(current_dim, num_classes))
            model = nn.Sequential(*layers)
            
        else:
            # Default fallback
            model = nn.Sequential(
                nn.Linear(input_dim, 64),
                get_activation(),
                nn.Linear(64, num_classes)
            )
        
        return model

    def start(self):
        IPCClient.emit_status("running", "Initializing training runner...")
        
        try:
            import torch
            from torch.utils.data import DataLoader, TensorDataset
            from core.base_module import BaseTrainingModule
            
            # 1. Load dataset
            dataset_id = self.config.get("dataset_id", "")
            val_split = self.config.get("val_split", 0.2)
            
            if dataset_id:
                dataset_dir = self._resolve_dataset_path()
                meta_path = dataset_dir / "meta.json"
                
                if meta_path.exists():
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    structure = meta.get("structure", {})
                    
                    if structure.get("type") == "csv_splits":
                        train_loader, val_loader, input_dim, num_classes = self._load_presplit_csvs(dataset_dir, structure)
                    elif structure.get("type") == "single_csv":
                        csv_file = structure.get("file", "")
                        csv_path = dataset_dir / csv_file
                        if not csv_path.exists():
                            csv_path = dataset_dir / "extracted" / csv_file
                        train_loader, val_loader, input_dim, num_classes = self._load_csv_dataset(csv_path, val_split)
                    else:
                        # Fallback: find any CSV in the directory
                        csv_files = list(dataset_dir.glob("*.csv"))
                        if csv_files:
                            train_loader, val_loader, input_dim, num_classes = self._load_csv_dataset(csv_files[0], val_split)
                        else:
                            raise ValueError(f"No loadable data found in dataset '{dataset_id}'")
                else:
                    # No meta.json — try to find CSV directly
                    csv_files = list(dataset_dir.glob("*.csv"))
                    if csv_files:
                        train_loader, val_loader, input_dim, num_classes = self._load_csv_dataset(csv_files[0], val_split)
                    else:
                        raise ValueError(f"No loadable data found in dataset '{dataset_id}'")
            else:
                # No dataset specified — use demo data
                IPCClient.emit_status("running", "No dataset specified, using demo data")
                X = torch.randn(200, 10)
                y = torch.randint(0, 2, (200,))
                n_train = 160
                train_ds = TensorDataset(X[:n_train], y[:n_train])
                val_ds = TensorDataset(X[n_train:], y[n_train:])
                batch_size = self.config.get("batch_size", 32)
                train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
                val_loader = DataLoader(val_ds, batch_size=batch_size)
                input_dim = 10
                num_classes = 2
            
            # 2. Build Model
            model = self._build_model(input_dim, num_classes)
            pl_module = BaseTrainingModule(model, self.config)
            
            # 3. Callbacks
            from core.callbacks import MetricsCallback, HeartbeatCallback
            from core.checkpointing import CrashSafeCheckpoint
            from backend.core.paths import get_checkpoints_dir
            
            chk_dir = get_checkpoints_dir() / self.job_id
            
            callbacks = [
                MetricsCallback(self.job_id),
                HeartbeatCallback(interval_sec=2.0),
                CrashSafeCheckpoint(dirpath=str(chk_dir), save_every_n_epochs=1)
            ]
            
            if self.config.get("early_stopping", False):
                from pytorch_lightning.callbacks.early_stopping import EarlyStopping
                patience = self.config.get("early_stopping_patience", 3)
                min_delta = self.config.get("early_stopping_min_delta", 0.0)
                callbacks.append(EarlyStopping(monitor="val_loss", patience=patience, min_delta=min_delta, mode="min"))
            
            # 4. Trainer
            IPCClient.emit_status("running", "Beginning training loop")
            trainer = pl.Trainer(
                max_epochs=self.config.get("epochs", 10),
                callbacks=callbacks,
                logger=False,
                enable_progress_bar=False,
                enable_checkpointing=True,
            )
            
            trainer.fit(pl_module, train_dataloaders=train_loader, val_dataloaders=val_loader)
            
            # 5. Save final model for export
            from backend.core.paths import get_exports_dir
            models_dir = get_checkpoints_dir() / self.job_id
            models_dir.mkdir(parents=True, exist_ok=True)
            final_model_path = str(models_dir / "final_model.pth")
            torch.save({
                "model_state_dict": model.state_dict(),
                "config": self.config,
                "input_dim": input_dim,
                "num_classes": num_classes,
                "model_template": self.config.get("model_template", "classification"),
                "normalization_params": getattr(self, "normalization_params", {}),
            }, final_model_path)
            
            IPCClient.send_message("model_saved", {"path": final_model_path})
            IPCClient.emit_status("completed", "Training finished successfully")
            
        except Exception as e:
            error_details = traceback.format_exc()
            IPCClient.emit_status("failed", f"{str(e)}\n{error_details}")
            sys.exit(1)
