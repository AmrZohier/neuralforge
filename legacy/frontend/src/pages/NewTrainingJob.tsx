import React, { useState, useEffect } from 'react';
import { useMode } from '@/context/ModeContext';
import { Card, CardHeader, CardTitle, CardDescription, CardContent, CardFooter } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { api } from '@/lib/api';
import { useNavigate } from 'react-router-dom';
import { useAppState } from '@/context/AppStateContext';

export function NewTrainingJob() {
  const { mode } = useMode();
  const navigate = useNavigate();
  const { datasets, refreshJobs } = useAppState();
  const [loading, setLoading] = useState(false);
  const [datasetPeek, setDatasetPeek] = useState<any>(null);
  
  // Basic form state
  const [config, setConfig] = useState({
    model_template: 'classification',
    dataset_id: '',
    target_column: '',
    normalization: 'none',
    val_split: 0.2,
    batch_size: 32,
    epochs: 10,
    learning_rate: 0.001,
    optimizer: 'adam',
    // Expert fields
    scheduler: '',
    early_stopping: true,
    early_stopping_patience: 3,
    early_stopping_min_delta: 0.0,
    run_hpo: false,
    drop_columns: [] as string[],
    activation: 'relu',
    dropout: 0.2,
    hidden_layers: '128, 64',
    conv_layers: '32, 64',
    fc_layers: '128',
    column_encodings: {} as Record<string, string>,
    skip_normalization_cols: [] as string[],
    missing_values_strategy: 'drop_rows'
  });

  // Fetch target column default when dataset changes
  useEffect(() => {
    if (config.dataset_id) {
      api.get(`/datasets/${config.dataset_id}/peek`)
        .then(data => setDatasetPeek(data))
        .catch(err => console.error(err));
        
      const savedConfigStr = localStorage.getItem(`job_config_${config.dataset_id}`);
      if (savedConfigStr) {
        try {
          const savedConfig = JSON.parse(savedConfigStr);
          // Make sure dataset_id stays the same
          setConfig({ ...savedConfig, dataset_id: config.dataset_id });
        } catch (e) {
          console.error('Failed to parse saved config', e);
        }
      } else {
        const ds = datasets.find(d => d.id === config.dataset_id);
        if (ds && ds.columns && ds.columns.length > 0) {
          setConfig(c => ({ ...c, target_column: ds.columns![ds.columns!.length - 1] }));
        } else {
          setConfig(c => ({ ...c, target_column: '' }));
        }
      }
    } else {
      setDatasetPeek(null);
    }
  }, [config.dataset_id, datasets]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!config.dataset_id) {
      alert('Please select a dataset');
      return;
    }
    setLoading(true);
    try {
      const response = await api.post('/jobs/', config) as any;
      // Save configuration to local storage so it's remembered next time
      localStorage.setItem(`job_config_${config.dataset_id}`, JSON.stringify(config));
      await refreshJobs();
      navigate(`/train/${response.job_id}`);
    } catch (err) {
      console.error(err);
      alert('Failed to start training');
    } finally {
      setLoading(false);
    }
  };

  const selectedDataset = datasets.find(d => d.id === config.dataset_id);

  return (
    <div className="max-w-3xl mx-auto space-y-6">
      <div>
        <h1 className="text-3xl font-bold tracking-tight">New Training Job</h1>
        <p className="text-muted-foreground mt-2">
          {mode === 'beginner' 
            ? 'Configure your model with guided settings.' 
            : 'Full access to hyperparameter configuration.'}
        </p>
      </div>

      <Card>
        <form onSubmit={handleSubmit}>
          <CardHeader>
            <CardTitle>Configuration</CardTitle>
          </CardHeader>
          <CardContent className="space-y-6">
            
            <div className="space-y-2">
              <Label htmlFor="model_template">Model Template</Label>
              <Select 
                value={config.model_template} 
                onValueChange={(v) => setConfig({...config, model_template: v})}
              >
                <SelectTrigger id="model_template">
                  <SelectValue placeholder="Select a template" />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="classification">Basic Classification (MLP)</SelectItem>
                  <SelectItem value="image_cnn">Image Classification (CNN)</SelectItem>
                  <SelectItem value="regression">Regression</SelectItem>
                </SelectContent>
              </Select>
            </div>

            <div className="space-y-2">
              <Label htmlFor="dataset">Dataset</Label>
              <Select 
                value={config.dataset_id} 
                onValueChange={(v) => setConfig({...config, dataset_id: v})}
              >
                <SelectTrigger id="dataset">
                  <SelectValue placeholder="Select a dataset" />
                </SelectTrigger>
                <SelectContent>
                  {datasets.length > 0 ? (
                    datasets.map(ds => (
                      <SelectItem key={ds.id} value={ds.id}>{ds.name}</SelectItem>
                    ))
                  ) : (
                    <SelectItem value="none" disabled>No Datasets Uploaded</SelectItem>
                  )}
                </SelectContent>
              </Select>
            </div>

            {selectedDataset && selectedDataset.columns && (
              <div className="space-y-4 border-l-2 border-primary/20 pl-4 ml-2">
                <div className="space-y-2">
                  <Label htmlFor="target_column">Target Column (Label)</Label>
                  <Select 
                    value={config.target_column} 
                    onValueChange={(v) => setConfig({...config, target_column: v})}
                  >
                    <SelectTrigger id="target_column">
                      <SelectValue placeholder="Select target column" />
                    </SelectTrigger>
                    <SelectContent>
                      {selectedDataset.columns.map(col => (
                        <SelectItem key={col} value={col}>{col}</SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                  <p className="text-xs text-muted-foreground">Select the column you want the model to predict.</p>
                </div>

                {datasetPeek?.analysis?.target_distribution && (
                  <div className="space-y-2 pt-2 border-t border-border mt-2">
                    <Label>Target Class Balance</Label>
                    <div className="flex flex-col gap-1.5 mt-2">
                      {Object.entries(datasetPeek.analysis.target_distribution).map(([cls, pct]) => {
                        const percent = ((pct as number) * 100).toFixed(1);
                        const isDominant = (pct as number) > 0.8;
                        return (
                          <div key={cls} className="flex items-center gap-2 text-xs">
                            <span className="w-24 truncate">{cls}</span>
                            <div className="flex-1 h-2 bg-muted rounded overflow-hidden">
                              <div 
                                className={`h-full ${isDominant ? 'bg-orange-500' : 'bg-primary'}`}
                                style={{ width: `${percent}%` }}
                              />
                            </div>
                            <span className="w-12 text-right text-muted-foreground">{percent}%</span>
                          </div>
                        );
                      })}
                    </div>
                    {Object.values(datasetPeek.analysis.target_distribution).some((pct) => (pct as number) > 0.8) && (
                      <div className="p-2 mt-2 bg-orange-500/10 border border-orange-500/20 rounded text-xs text-orange-400">
                        <strong>Warning: High class imbalance detected.</strong> One class dominates the dataset. Consider enabling Early Stopping and monitoring Validation Loss closely, as Accuracy may be misleading.
                      </div>
                    )}
                  </div>
                )}

                <div className="grid grid-cols-2 gap-4">
                  <div className="space-y-2">
                    <Label htmlFor="normalization">Normalization</Label>
                    <Select 
                      value={config.normalization} 
                      onValueChange={(v) => setConfig({...config, normalization: v})}
                    >
                      <SelectTrigger id="normalization">
                        <SelectValue placeholder="Select technique" />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="none">None</SelectItem>
                        <SelectItem value="standard">Standard Scaling</SelectItem>
                        <SelectItem value="minmax">Min-Max Scaling</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                  <div className="space-y-2">
                    <Label htmlFor="missing_values_strategy">Missing Values</Label>
                    <Select 
                      value={config.missing_values_strategy} 
                      onValueChange={(v) => setConfig({...config, missing_values_strategy: v})}
                    >
                      <SelectTrigger id="missing_values_strategy">
                        <SelectValue placeholder="Select strategy" />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="drop_rows">Drop Rows</SelectItem>
                        <SelectItem value="fill_mean">Fill with Mean</SelectItem>
                        <SelectItem value="fill_median">Fill with Median</SelectItem>
                        <SelectItem value="fill_zero">Fill with Zero</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                </div>

                <div className="space-y-2 pt-2 border-t border-border mt-2">
                  <Label>Ignore Columns</Label>
                  <div className="flex flex-wrap gap-2">
                    {selectedDataset.columns.filter(c => c !== config.target_column).map(col => (
                      <label key={col} className="flex items-center gap-1.5 text-xs bg-muted/50 px-2 py-1 rounded cursor-pointer hover:bg-muted">
                        <input
                          type="checkbox"
                          className="w-3 h-3"
                          checked={config.drop_columns.includes(col)}
                          onChange={(e) => {
                            if (e.target.checked) {
                              setConfig({...config, drop_columns: [...config.drop_columns, col]});
                            } else {
                              setConfig({...config, drop_columns: config.drop_columns.filter(c => c !== col)});
                            }
                          }}
                        />
                        {col}
                      </label>
                    ))}
                  </div>
                  <p className="text-[10px] text-muted-foreground">Select columns to exclude from training (e.g., IDs, names).</p>
                  
                  {datasetPeek?.analysis?.target_type === 'classification' && datasetPeek.analysis.target_classes?.length > 2 ? (
                    <div className="mt-2 p-2 bg-muted/30 border rounded text-xs text-muted-foreground">
                      Feature correlation analysis is disabled for multi-class categorical targets because linear correlation against unordered classes is statistically invalid.
                    </div>
                  ) : datasetPeek?.analysis?.correlations && Object.keys(datasetPeek.analysis.correlations).length > 0 ? (
                    <div className="mt-2 flex flex-col gap-1">
                      {Object.entries(datasetPeek.analysis.correlations).map(([col, corr]) => {
                        const absCorr = Math.abs(corr as number);
                        if (absCorr > 0.95 && !config.drop_columns.includes(col)) {
                          return (
                            <div key={col} className="p-1.5 bg-red-500/10 border border-red-500/20 rounded text-[10px] text-red-400">
                              <strong>Data Leakage Warning:</strong> Feature `{col}` is highly correlated with the target ({((corr as number) * 100).toFixed(1)}%). Consider dropping it.
                            </div>
                          );
                        }
                        if (absCorr < 0.01 && !config.drop_columns.includes(col)) {
                          return (
                            <div key={col} className="p-1.5 bg-yellow-500/10 border border-yellow-500/20 rounded text-[10px] text-yellow-500">
                              <strong>Low Relevance:</strong> Feature `{col}` has near-zero correlation with the target. It might be noise.
                            </div>
                          );
                        }
                        return null;
                      })}
                      
                      {/* Always show a summary so the user knows the analysis ran */}
                      <div className="p-2 bg-muted/30 border rounded text-xs space-y-1">
                        <strong className="text-muted-foreground block border-b pb-1 mb-1">Top Feature Correlations:</strong>
                        <div className="grid grid-cols-2 gap-x-4 gap-y-1">
                          {Object.entries(datasetPeek.analysis.correlations)
                            .filter(([col]) => !config.drop_columns.includes(col))
                            .sort((a, b) => Math.abs(b[1] as number) - Math.abs(a[1] as number))
                            .slice(0, 4)
                            .map(([col, corr]) => (
                              <div key={col} className="flex justify-between items-center text-[10px]">
                                <span className="truncate max-w-[100px]">{col}</span>
                                <span className={Math.abs(corr as number) > 0.5 ? 'text-orange-400 font-medium' : 'text-muted-foreground'}>
                                  {((corr as number) * 100).toFixed(1)}%
                                </span>
                              </div>
                            ))}
                        </div>
                        {Object.entries(datasetPeek.analysis.correlations).filter(([col, corr]) => !config.drop_columns.includes(col) && (Math.abs(corr as number) > 0.95 || Math.abs(corr as number) < 0.01)).length === 0 && (
                          <div className="text-[10px] text-green-500 pt-1 mt-1 border-t border-green-500/20">
                            ✓ All included features have healthy correlation ranges.
                          </div>
                        )}
                      </div>
                    </div>
                  ) : null}
                </div>

                {datasetPeek?.analysis?.categorical_stats && Object.keys(datasetPeek.analysis.categorical_stats).length > 0 && (
                  <div className="space-y-2 pt-2 border-t border-border mt-2">
                    <Label>Categorical Encoding</Label>
                    <div className="space-y-3">
                      {Object.keys(datasetPeek.analysis.categorical_stats)
                        .filter(c => c !== config.target_column && !config.drop_columns.includes(c))
                        .map(col => (
                        <div key={col} className="flex flex-col bg-muted/30 p-2 rounded text-sm border gap-2">
                          <div className="flex items-center justify-between">
                            <span>{col}</span>
                            <Select 
                              value={config.column_encodings[col] || 'drop'}
                              onValueChange={(v) => {
                                const newConfig = {...config, column_encodings: {...config.column_encodings, [col]: v}};
                                if (v !== 'drop' && !newConfig.skip_normalization_cols.includes(col)) {
                                  newConfig.skip_normalization_cols = [...newConfig.skip_normalization_cols, col];
                                }
                                setConfig(newConfig);
                              }}
                            >
                              <SelectTrigger className="w-[180px] h-8 text-xs">
                                <SelectValue placeholder="Action" />
                              </SelectTrigger>
                              <SelectContent>
                                <SelectItem value="drop">Drop</SelectItem>
                                <SelectItem value="label">Label Encoding</SelectItem>
                                <SelectItem value="one_hot">One-Hot Encoding</SelectItem>
                              </SelectContent>
                            </Select>
                          </div>
                          {config.column_encodings[col] && config.column_encodings[col] !== 'drop' && (
                            <Label className="flex items-center gap-2 cursor-pointer font-normal text-[10px] text-muted-foreground justify-end">
                              <input 
                                type="checkbox" 
                                className="w-3 h-3" 
                                checked={config.skip_normalization_cols?.includes(col) ?? true}
                                onChange={(e) => {
                                  const skips = config.skip_normalization_cols || [];
                                  if (e.target.checked) setConfig({...config, skip_normalization_cols: [...skips, col]});
                                  else setConfig({...config, skip_normalization_cols: skips.filter(c => c !== col)});
                                }}
                              />
                              Skip normalization
                            </Label>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}

            <div className="space-y-2">
              <div className="flex justify-between">
                <Label htmlFor="val_split">Train / Validation Split</Label>
                <span className="text-sm text-muted-foreground">
                  {(1 - config.val_split) * 100}% Train / {config.val_split * 100}% Val
                </span>
              </div>
              <input 
                type="range" 
                min="0.05" 
                max="0.5" 
                step="0.05" 
                className="w-full"
                value={config.val_split}
                onChange={(e) => setConfig({...config, val_split: parseFloat(e.target.value)})}
              />
            </div>

            <div className="grid grid-cols-2 gap-4">
              <div className="space-y-2">
                <Label htmlFor="epochs">Epochs</Label>
                <Input 
                  id="epochs" 
                  type="number" 
                  value={config.epochs} 
                  onChange={(e) => setConfig({...config, epochs: parseInt(e.target.value)})}
                />
              </div>
              <div className="space-y-2">
                <Label htmlFor="batch_size">Batch Size</Label>
                <Input 
                  id="batch_size" 
                  type="number" 
                  value={config.batch_size}
                  onChange={(e) => setConfig({...config, batch_size: parseInt(e.target.value)})}
                />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-4">
              <div className="space-y-2">
                <Label htmlFor="learning_rate">Learning Rate</Label>
                <Input 
                  id="learning_rate" 
                  type="number" 
                  step="0.0001"
                  value={config.learning_rate}
                  onChange={(e) => setConfig({...config, learning_rate: parseFloat(e.target.value)})}
                />
              </div>
              <div className="space-y-2">
                <Label htmlFor="optimizer">Optimizer</Label>
                <Select 
                  value={config.optimizer} 
                  onValueChange={(v) => setConfig({...config, optimizer: v})}
                >
                  <SelectTrigger id="optimizer">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="adam">Adam</SelectItem>
                    <SelectItem value="sgd">SGD</SelectItem>
                  </SelectContent>
                </Select>
              </div>
            </div>

            {mode !== 'beginner' && (
              <div className="pt-4 border-t border-border mt-4 space-y-4">
                <h3 className="font-semibold text-chart-2">Expert Settings</h3>
                <div className="grid grid-cols-2 gap-4">
                  <div className="space-y-2">
                    <Label htmlFor="scheduler">LR Scheduler</Label>
                    <Select 
                      value={config.scheduler} 
                      onValueChange={(v) => setConfig({...config, scheduler: v})}
                    >
                      <SelectTrigger id="scheduler">
                        <SelectValue placeholder="None" />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="none">None</SelectItem>
                        <SelectItem value="cosine">Cosine Annealing</SelectItem>
                        <SelectItem value="step">StepLR</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                  <div className="space-y-2 flex flex-col justify-center gap-3 pt-6">
                     <Label className="flex items-center gap-2 cursor-pointer">
                        <input 
                          type="checkbox" 
                          className="w-4 h-4" 
                          checked={config.early_stopping}
                          onChange={(e) => setConfig({...config, early_stopping: e.target.checked})}
                        />
                        Enable Early Stopping
                     </Label>
                     {config.early_stopping && (
                       <div className="flex gap-2 pl-6">
                         <div className="space-y-1">
                           <Label className="text-[10px]">Patience (Epochs)</Label>
                           <Input 
                             type="number" 
                             className="h-7 text-xs" 
                             value={config.early_stopping_patience}
                             onChange={(e) => setConfig({...config, early_stopping_patience: parseInt(e.target.value)})}
                           />
                         </div>
                         <div className="space-y-1">
                           <Label className="text-[10px]">Min Delta</Label>
                           <Input 
                             type="number" 
                             step="0.001"
                             className="h-7 text-xs" 
                             value={config.early_stopping_min_delta}
                             onChange={(e) => setConfig({...config, early_stopping_min_delta: parseFloat(e.target.value)})}
                           />
                         </div>
                       </div>
                     )}
                     <Label className="flex items-center gap-2 cursor-pointer">
                        <input 
                          type="checkbox" 
                          className="w-4 h-4" 
                          checked={config.run_hpo}
                          onChange={(e) => setConfig({...config, run_hpo: e.target.checked})}
                        />
                        Run Hyperparameter Search (Optuna)
                     </Label>
                  </div>
                </div>

                <div className="pt-4 border-t border-border mt-4 space-y-4">
                  <h4 className="text-sm font-semibold">Network Architecture</h4>
                  
                  <div className="grid grid-cols-2 gap-4">
                    <div className="space-y-2">
                      <Label htmlFor="activation">Activation Function</Label>
                      <Select 
                        value={config.activation} 
                        onValueChange={(v) => setConfig({...config, activation: v})}
                      >
                        <SelectTrigger id="activation">
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value="relu">ReLU</SelectItem>
                          <SelectItem value="gelu">GELU</SelectItem>
                          <SelectItem value="tanh">Tanh</SelectItem>
                          <SelectItem value="leaky_relu">LeakyReLU</SelectItem>
                          <SelectItem value="sigmoid">Sigmoid</SelectItem>
                          <SelectItem value="softmax">Softmax</SelectItem>
                        </SelectContent>
                      </Select>
                    </div>
                    <div className="space-y-2">
                      <div className="flex items-center justify-between mb-2">
                        <Label htmlFor="dropout" className="flex items-center gap-2 cursor-pointer">
                          <input 
                            type="checkbox"
                            checked={config.dropout > 0}
                            onChange={(e) => setConfig({...config, dropout: e.target.checked ? 0.2 : 0})}
                            className="w-4 h-4"
                          />
                          Use Dropout
                        </Label>
                        {config.dropout > 0 && <span className="text-xs text-muted-foreground font-medium">{config.dropout}</span>}
                      </div>
                      {config.dropout > 0 ? (
                        <Input 
                          id="dropout" 
                          type="number" 
                          step="0.05"
                          min="0.05"
                          max="0.9"
                          value={config.dropout}
                          onChange={(e) => setConfig({...config, dropout: parseFloat(e.target.value)})}
                        />
                      ) : (
                        <p className="text-xs text-muted-foreground p-2 bg-muted/50 rounded border">
                          Dropout disabled. Model may overfit more easily.
                        </p>
                      )}
                    </div>
                  </div>

                  {config.model_template === 'classification' || config.model_template === 'regression' ? (
                    <div className="space-y-2">
                      <Label htmlFor="hidden_layers">Hidden Layers (Neurons)</Label>
                      <Input 
                        id="hidden_layers" 
                        type="text" 
                        placeholder="128, 64, 32"
                        value={config.hidden_layers}
                        onChange={(e) => setConfig({...config, hidden_layers: e.target.value})}
                      />
                      <p className="text-[10px] text-muted-foreground">Comma-separated list of neuron counts per layer.</p>
                    </div>
                  ) : (
                    <div className="grid grid-cols-2 gap-4">
                      <div className="space-y-2">
                        <Label htmlFor="conv_layers">Conv Layers (Channels)</Label>
                        <Input 
                          id="conv_layers" 
                          type="text" 
                          placeholder="32, 64"
                          value={config.conv_layers}
                          onChange={(e) => setConfig({...config, conv_layers: e.target.value})}
                        />
                      </div>
                      <div className="space-y-2">
                        <Label htmlFor="fc_layers">Fully Connected Layers</Label>
                        <Input 
                          id="fc_layers" 
                          type="text" 
                          placeholder="128"
                          value={config.fc_layers}
                          onChange={(e) => setConfig({...config, fc_layers: e.target.value})}
                        />
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}

          </CardContent>
          <CardFooter className="justify-end">
            <Button type="submit" disabled={loading || datasets.length === 0}>
              {loading ? 'Starting...' : 'Start Training'}
            </Button>
          </CardFooter>
        </form>
      </Card>
    </div>
  );
}
