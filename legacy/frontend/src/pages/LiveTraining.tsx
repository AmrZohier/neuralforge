import React, { useEffect, useState, useMemo } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { useWebSocket } from '@/lib/ws';
import { useMode } from '@/context/ModeContext';
import { useAppState } from '@/context/AppStateContext';
import { api } from '@/lib/api';
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Progress } from '@/components/ui/progress';
import { CrashNotice } from '@/components/shared/CrashNotice';
import { MentorCard } from '@/components/shared/MentorCard';
import { InsightsPanel } from '@/components/shared/InsightsPanel';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend } from 'recharts';
import { Download } from 'lucide-react';

export function LiveTraining() {
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();
  const { mode } = useMode();
  const { metricsHistory, updateMetricsHistory, fetchHistoricalMetrics, jobs } = useAppState();
  const { data: wsData, isConnected } = useWebSocket<any>(`/ws/${id}`);

  const [jobStatus, setJobStatus] = useState<string>('running');
  const [exporting, setExporting] = useState(false);
  const [diagnosticEvents, setDiagnosticEvents] = useState<any[]>([]);
  const [dataPreview, setDataPreview] = useState<any[] | null>(null);

  const job = useMemo(() => jobs.find(j => j.id === id), [jobs, id]);

  // Try to find job status from initial fetch, and fetch historical metrics
  useEffect(() => {
    if (id) {
      fetchHistoricalMetrics(id);
    }
    if (job) {
      setJobStatus(job.status);
    }
  }, [job, id, fetchHistoricalMetrics]);

  const history = id ? (metricsHistory[id] || []) : [];
  const latestMetric = history.length > 0 ? history[history.length - 1] : null;
  const latestTrainMetric = useMemo(() => {
    for (let i = history.length - 1; i >= 0; i--) {
      if (history[i].grad_norm !== undefined && history[i].grad_norm !== null) return history[i];
    }
    return null;
  }, [history]);
  
  const currentEpoch = latestMetric?.epoch || 0;
  const totalEpochs = latestMetric?.total_epochs || 0;
  const currentStep = latestMetric?.step || 0;
  
  const progressPercent = totalEpochs > 0 ? Math.min(100, Math.round((currentEpoch / totalEpochs) * 100)) : 0;

  useEffect(() => {
    if (wsData?.type === 'metrics') {
      const targetJobId = wsData.payload?.job_id || id;
      if (targetJobId) {
        updateMetricsHistory(targetJobId, wsData.payload);
      }
    } else if (wsData?.type === 'status') {
      setJobStatus(wsData.payload.status);
    } else if (wsData?.type === 'diagnostic') {
      setDiagnosticEvents(prev => {
        // Prevent exact duplicates
        if (prev.find(e => e.message === wsData.payload.message && e.step === wsData.payload.step)) return prev;
        return [...prev, wsData.payload];
      });
    } else if (wsData?.type === 'data_preview') {
      setDataPreview(wsData.payload.rows);
    }
  }, [wsData, id, updateMetricsHistory]);

  // Load persisted data preview if available
  useEffect(() => {
    if (job?.config?.data_preview && !dataPreview) {
      setDataPreview(job.config.data_preview);
    }
  }, [job?.config, dataPreview]);

  const crashed = wsData?.type === 'crash' || jobStatus === 'failed';

  // For a smooth curve, we only plot points that have val_loss (epoch ends),
  // OR we just plot the latest train_loss and val_loss grouped by epoch
  const chartData = useMemo(() => {
    // Group by epoch and average the training losses across all batches
    const byEpoch: Record<number, { epoch: number, train_losses: number[], val_loss?: number }> = {};
    for (const m of history) {
      if (!byEpoch[m.epoch]) {
        byEpoch[m.epoch] = { epoch: m.epoch, train_losses: [], val_loss: m.val_loss };
      } else {
        if (m.val_loss !== undefined && m.val_loss !== null) {
          byEpoch[m.epoch].val_loss = m.val_loss;
        }
      }
      
      if (m.train_loss !== undefined && m.train_loss !== null && !Number.isNaN(m.train_loss)) {
        byEpoch[m.epoch].train_losses.push(m.train_loss);
      }
    }
    
    return Object.values(byEpoch).map(epochData => {
      const avg_train_loss = epochData.train_losses.length > 0 
        ? epochData.train_losses.reduce((a, b) => a + b, 0) / epochData.train_losses.length 
        : undefined;
        
      return {
        epoch: epochData.epoch,
        train_loss: avg_train_loss,
        val_loss: epochData.val_loss
      };
    }).sort((a, b) => a.epoch - b.epoch);
  }, [history]);

  const bestTrainLoss = useMemo(() => {
    const vals = history.map((m: any) => m.train_loss).filter((v: any) => v !== undefined && v !== null);
    return vals.length > 0 ? Math.min(...vals) : null;
  }, [history]);

  const bestValLoss = useMemo(() => {
    const vals = history.map((m: any) => m.val_loss).filter((v: any) => v !== undefined && v !== null);
    return vals.length > 0 ? Math.min(...vals) : null;
  }, [history]);

  const timeElapsed = useMemo(() => {
    if (history.length < 2) return 0;
    const first = history[0].timestamp;
    const last = history[history.length - 1].timestamp;
    return Math.max(0, last - first);
  }, [history]);

  const avgTimePerEpoch = useMemo(() => {
    if (currentEpoch === 0 || timeElapsed === 0) return 0;
    return timeElapsed / currentEpoch;
  }, [timeElapsed, currentEpoch]);

  const formatTime = (seconds: number) => {
    if (seconds === 0) return '-';
    const h = Math.floor(seconds / 3600);
    const m = Math.floor((seconds % 3600) / 60);
    const s = Math.floor(seconds % 60);
    if (h > 0) return `${h}h ${m}m ${s}s`;
    return `${m}m ${s}s`;
  };

  const handleExport = async (format: string) => {
    setExporting(true);
    try {
      await api.post(`/exports/${id}?format=${format}`, {});
      navigate('/exports');
    } catch (e) {
      alert('Failed to export model');
    } finally {
      setExporting(false);
    }
  };

  const handleStop = async () => {
    if (!confirm('Are you sure you want to stop this training job?')) return;
    try {
      await api.post(`/jobs/${id}/stop`, {});
      setJobStatus('interrupted');
    } catch (e) {
      alert('Failed to stop job');
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-3xl font-bold tracking-tight flex items-center gap-3">
            Job: {id?.substring(0, 8)}
            <Badge variant={
              jobStatus === 'completed' ? 'default' :
              jobStatus === 'failed' ? 'destructive' :
              isConnected ? 'secondary' : 'outline'
            }>
              {jobStatus.toUpperCase()}
            </Badge>
            {latestMetric?.es_patience > 0 && latestMetric.es_wait_count > 0 && (
              <Badge variant="destructive" className="animate-pulse">
                Early Stopping: Patience {latestMetric.es_wait_count}/{latestMetric.es_patience}
              </Badge>
            )}
          </h1>
        </div>
        <div className="flex gap-2">
          {jobStatus === 'running' && (
            <Button variant="destructive" onClick={handleStop} className="gap-2">
              Stop Training
            </Button>
          )}
          {jobStatus === 'completed' && (
            <>
              <Button onClick={() => handleExport('pth')} disabled={exporting} className="gap-2">
                <Download className="w-4 h-4" />
                {exporting ? 'Exporting...' : 'Export (.pth)'}
              </Button>
              <Button onClick={() => handleExport('onnx')} disabled={exporting} variant="outline" className="gap-2">
                <Download className="w-4 h-4" />
                {exporting ? 'Exporting...' : 'Export (.onnx)'}
              </Button>
            </>
          )}
        </div>
      </div>

      {crashed && (
        <CrashNotice 
          jobId={id!} 
          errorMessage={wsData?.payload?.error_message || "Worker process crashed"} 
          lastCheckpoint={wsData?.payload?.last_checkpoint_path}
          onResume={() => alert("Resuming from checkpoint...")} 
        />
      )}

      <div className="grid gap-6 md:grid-cols-3">
        <Card className="col-span-2 flex flex-col">
          <CardHeader>
            <CardTitle>Training & Validation Loss</CardTitle>
          </CardHeader>
          <CardContent className="flex-1 border-t bg-muted/5 pt-4 min-h-[400px]">
            {chartData.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                  <XAxis dataKey="epoch" stroke="#888888" fontSize={12} tickLine={false} axisLine={false} />
                  <YAxis stroke="#888888" fontSize={12} tickLine={false} axisLine={false} tickFormatter={(v) => typeof v === 'number' ? v.toFixed(3) : String(v)} />
                  <Tooltip 
                    contentStyle={{ backgroundColor: 'hsl(var(--card))', borderColor: 'hsl(var(--border))', borderRadius: '0.5rem' }}
                    labelStyle={{ color: 'hsl(var(--foreground))', fontWeight: 'bold', marginBottom: '0.25rem' }}
                  />
                  <Legend />
                  <Line 
                    name="Train Loss"
                    type="monotone" 
                    dataKey="train_loss" 
                    stroke="hsl(var(--chart-1))" 
                    strokeWidth={2}
                    dot={true}
                    isAnimationActive={false}
                  />
                  <Line 
                    name="Validation Loss"
                    type="monotone" 
                    dataKey="val_loss" 
                    stroke="hsl(var(--chart-2))" 
                    strokeWidth={2}
                    dot={true}
                    isAnimationActive={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center">
                <p className="text-muted-foreground">Waiting for metrics stream...</p>
              </div>
            )}
          </CardContent>
        </Card>

        <div className="space-y-6">
          <Card>
            <CardHeader>
              <CardTitle>Progress</CardTitle>
            </CardHeader>
            <CardContent>
              <div className="space-y-4">
                <div className="space-y-2">
                  <div className="flex justify-between text-sm">
                    <span className="font-medium">Epoch {currentEpoch} / {totalEpochs > 0 ? totalEpochs : '?'}</span>
                    <span className="text-muted-foreground">{progressPercent}%</span>
                  </div>
                  <Progress value={progressPercent} className="h-2" />
                </div>
                
                <div className="space-y-2 pt-4 border-t text-sm">
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">Time Elapsed</span>
                    <span className="font-medium">{formatTime(timeElapsed)}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">Avg Time / Epoch</span>
                    <span className="font-medium">{formatTime(avgTimePerEpoch)}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">Step</span>
                    <span className="font-medium">{currentStep.toLocaleString()}</span>
                  </div>
                  
                  {latestTrainMetric?.learning_rate !== undefined && (
                    <div className="flex justify-between">
                      <span className="text-muted-foreground">Learning Rate</span>
                      <span className="font-medium text-blue-500">
                        {typeof latestTrainMetric.learning_rate === 'number' ? latestTrainMetric.learning_rate.toExponential(4) : 'NaN'}
                      </span>
                    </div>
                  )}
                  {latestTrainMetric?.grad_norm !== undefined && (
                    <div className="flex justify-between items-center">
                      <span className="text-muted-foreground">Gradient Health</span>
                      <span className={`font-medium ${typeof latestTrainMetric.grad_norm !== 'number' || latestTrainMetric.grad_norm > 100 || latestTrainMetric.grad_norm < 1e-4 ? 'text-red-500' : 'text-green-500'}`}>
                        {typeof latestTrainMetric.grad_norm === 'number' ? latestTrainMetric.grad_norm.toFixed(4) : (typeof latestTrainMetric.grad_norm === 'string' ? latestTrainMetric.grad_norm + ' (Exploded)' : 'NaN (Exploded)')}
                      </span>
                    </div>
                  )}
                  {typeof latestTrainMetric?.compute_time_ms === 'number' && (
                    <div className="flex justify-between">
                      <span className="text-muted-foreground">Compute / Data Load</span>
                      <span className="font-medium text-xs">
                        {latestTrainMetric.compute_time_ms.toFixed(0)}ms / {typeof latestTrainMetric.data_load_time_ms === 'number' ? latestTrainMetric.data_load_time_ms.toFixed(0) : '?'}ms
                      </span>
                    </div>
                  )}
                  
                  <div className="pt-2 mt-2 border-t space-y-2">
                    <div className="flex justify-between">
                      <span className="text-muted-foreground">Latest Train Loss</span>
                      <span className="font-semibold tabular-nums text-chart-1">
                        {typeof latestMetric?.train_loss === 'number' ? latestMetric.train_loss.toFixed(4) : (typeof latestMetric?.train_loss === 'string' ? latestMetric.train_loss : (latestMetric?.train_loss === null ? 'NaN' : '-'))}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-muted-foreground">Best Train Loss</span>
                      <span className="font-medium opacity-70">
                        {typeof bestTrainLoss === 'number' ? bestTrainLoss.toFixed(4) : '-'}
                      </span>
                    </div>
                  </div>

                  <div className="pt-2 mt-2 border-t space-y-2">
                    <div className="flex justify-between">
                      <span className="text-muted-foreground">Latest Val Loss</span>
                      <span className="font-semibold tabular-nums text-chart-2">
                        {typeof latestMetric?.val_loss === 'number' ? latestMetric.val_loss.toFixed(4) : (typeof latestMetric?.val_loss === 'string' ? latestMetric.val_loss : (latestMetric?.val_loss === null ? 'NaN' : '-'))}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-muted-foreground">Best Val Loss</span>
                      <span className="font-medium opacity-70">
                        {typeof bestValLoss === 'number' ? bestValLoss.toFixed(4) : '-'}
                      </span>
                    </div>
                  </div>
                </div>
              </div>
            </CardContent>
          </Card>

          {mode === 'beginner' ? (
            diagnosticEvents.length > 0 && (
              <MentorCard 
                jobId={id!} 
                ruleId={diagnosticEvents[diagnosticEvents.length - 1].rule_id}
                title={diagnosticEvents[diagnosticEvents.length - 1].message}
                explanation={diagnosticEvents[diagnosticEvents.length - 1].message}
                suggestion={diagnosticEvents[diagnosticEvents.length - 1].suggestion || "Try adjusting your hyperparameters."}
                onApplyFix={() => alert("Applying fix and restarting...")}
              />
            )
          ) : (
            <InsightsPanel events={diagnosticEvents} />
          )}
        </div>
      </div>

      {dataPreview && dataPreview.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle className="text-lg">What is the Model Actually Seeing? (Data Preview)</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="border rounded-lg overflow-hidden bg-background">
              <div className="overflow-x-auto w-full max-w-full block">
                <table className="w-full text-xs whitespace-nowrap">
                  <thead className="bg-muted">
                    <tr>
                      {Object.keys(dataPreview[0]).map((col: string) => (
                        <th key={col} className="px-3 py-2 text-left font-semibold text-muted-foreground border-b">{col}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y">
                    {dataPreview.map((row: any, i: number) => (
                      <tr key={i} className="hover:bg-muted/30">
                        {Object.values(row).map((cell: any, j: number) => (
                          <td key={j} className="px-3 py-2 max-w-[150px] truncate" title={String(cell)}>{String(cell)}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </CardContent>
        </Card>
      )}

      {job?.config && (
        <Card>
          <CardHeader>
            <CardTitle className="text-lg">Job Configuration</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-8">
              {/* General Settings */}
              <div className="space-y-4">
                <h4 className="font-semibold text-sm border-b pb-2 flex items-center gap-2 text-primary">
                  <div className="w-2 h-2 rounded-full bg-primary" />
                  General Settings
                </h4>
                <div className="grid grid-cols-2 gap-y-3 text-sm">
                  <span className="text-muted-foreground">Model Template</span>
                  <span className="font-medium capitalize">{job.config.model_template?.replace('_', ' ')}</span>
                  
                  <span className="text-muted-foreground">Target Column</span>
                  <span className="font-medium">{job.config.target_column}</span>
                  
                  <span className="text-muted-foreground">Epochs</span>
                  <span className="font-medium">{job.config.epochs}</span>
                  
                  <span className="text-muted-foreground">Batch Size</span>
                  <span className="font-medium">{job.config.batch_size}</span>
                  
                  <span className="text-muted-foreground">Val Split</span>
                  <span className="font-medium">{(job.config.val_split * 100).toFixed(0)}%</span>
                  
                  <span className="text-muted-foreground">Normalization</span>
                  <span className="font-medium capitalize">{job.config.normalization}</span>
                </div>
              </div>

              {/* Network & Optimizer */}
              <div className="space-y-4">
                <h4 className="font-semibold text-sm border-b pb-2 flex items-center gap-2 text-chart-1">
                  <div className="w-2 h-2 rounded-full bg-chart-1" />
                  Network & Optimizer
                </h4>
                <div className="grid grid-cols-2 gap-y-3 text-sm">
                  <span className="text-muted-foreground">Optimizer</span>
                  <span className="font-medium uppercase">{job.config.optimizer}</span>
                  
                  <span className="text-muted-foreground">Learning Rate</span>
                  <span className="font-medium">{job.config.learning_rate}</span>
                  
                  <span className="text-muted-foreground">LR Scheduler</span>
                  <span className="font-medium capitalize">{job.config.scheduler || 'None'}</span>
                  
                  <span className="text-muted-foreground">Early Stopping</span>
                  <span className="font-medium">{job.config.early_stopping ? 'Enabled' : 'Disabled'}</span>
                  
                  <span className="text-muted-foreground">Activation</span>
                  <span className="font-medium capitalize">{job.config.activation}</span>
                  
                  <span className="text-muted-foreground">Dropout Rate</span>
                  <span className="font-medium">{job.config.dropout}</span>
                  
                  {job.config.hidden_layers && (
                    <>
                      <span className="text-muted-foreground">Hidden Layers</span>
                      <span className="font-medium">{job.config.hidden_layers}</span>
                    </>
                  )}
                </div>
              </div>

              {/* Data Processing */}
              <div className="space-y-4">
                <h4 className="font-semibold text-sm border-b pb-2 flex items-center gap-2 text-chart-2">
                  <div className="w-2 h-2 rounded-full bg-chart-2" />
                  Data Processing
                </h4>
                
                {job.config.drop_columns?.length > 0 && (
                  <div className="space-y-1">
                    <span className="text-xs text-muted-foreground">Dropped Columns:</span>
                    <div className="flex flex-wrap gap-1">
                      {job.config.drop_columns.map((c: string) => (
                        <Badge key={c} variant="outline" className="text-[10px] bg-muted/50">{c}</Badge>
                      ))}
                    </div>
                  </div>
                )}

                {job.config.column_encodings && Object.keys(job.config.column_encodings).length > 0 && (
                  <div className="space-y-2 mt-4">
                    <span className="text-xs text-muted-foreground">Categorical Encodings:</span>
                    <div className="space-y-1.5">
                      {Object.entries(job.config.column_encodings).map(([col, enc]) => (
                        <div key={col} className="flex justify-between items-center text-xs bg-muted/30 px-2 py-1.5 rounded border">
                          <span className="font-medium">{col}</span>
                          <div className="flex gap-2 items-center">
                            <Badge variant="secondary" className="text-[10px] capitalize">
                              {String(enc).replace('_', ' ')}
                            </Badge>
                            {job.config.skip_normalization_cols?.includes(col) && (
                              <Badge variant="outline" className="text-[9px] text-orange-500 border-orange-500/20 bg-orange-500/5 px-1 rounded-sm">
                                NO NORM
                              </Badge>
                            )}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
                
                {(!job.config.drop_columns?.length && (!job.config.column_encodings || Object.keys(job.config.column_encodings).length === 0)) && (
                  <p className="text-sm text-muted-foreground italic">No specialized data preprocessing applied.</p>
                )}
              </div>
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  );
}
