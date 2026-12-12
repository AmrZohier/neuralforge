import React, { useState, useEffect } from 'react';
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Upload, FileText, Trash2, Eye, Archive, Image } from 'lucide-react';
import { useAppState, DatasetInfo } from '@/context/AppStateContext';
import { api } from '@/lib/api';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";

function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function StructureBadge({ structure }: { structure: any }) {
  if (!structure) return null;
  const type = structure.type;
  if (type === 'single_csv') return <span className="text-xs bg-blue-100 text-blue-800 px-2 py-0.5 rounded-full">CSV</span>;
  if (type === 'csv_splits') {
    const splits = Object.keys(structure.splits || {}).join(', ');
    return <span className="text-xs bg-green-100 text-green-800 px-2 py-0.5 rounded-full">Pre-split: {splits}</span>;
  }
  if (type === 'image_flat' || type === 'image_splits') return <span className="text-xs bg-purple-100 text-purple-800 px-2 py-0.5 rounded-full">Image Dataset</span>;
  return <span className="text-xs bg-gray-100 text-gray-800 px-2 py-0.5 rounded-full">{type}</span>;
}

function DatasetConfigDialog({ dataset }: { dataset: DatasetInfo }) {
  const [peek, setPeek] = useState<any>(null);
  const [loading, setLoading] = useState(false);

  const loadPeek = async () => {
    setLoading(true);
    try {
      const data = await api.get(`/datasets/${dataset.id}/peek`);
      setPeek(data);
    } catch (err) {
      console.error('Failed to peek dataset:', err);
    } finally {
      setLoading(false);
    }
  };

  return (
    <DialogContent className="sm:max-w-7xl w-[95vw] max-h-[90vh] flex flex-col">
      <DialogHeader>
        <DialogTitle>Dataset Configuration</DialogTitle>
        <DialogDescription>
          Inspect and configure <strong>{dataset.name}</strong>
        </DialogDescription>
      </DialogHeader>
      <div className="space-y-6 py-4 overflow-y-auto flex-1 pr-2">
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-sm bg-muted/30 p-4 rounded-lg">
          <div>
            <span className="text-muted-foreground block text-xs uppercase tracking-wider mb-1">Format</span>
            <span className="font-medium">{dataset.format?.toUpperCase()}</span>
          </div>
          <div>
            <span className="text-muted-foreground block text-xs uppercase tracking-wider mb-1">Size</span>
            <span className="font-medium">{formatSize(dataset.size)}</span>
          </div>
          {dataset.num_rows != null && (
            <div>
              <span className="text-muted-foreground block text-xs uppercase tracking-wider mb-1">Rows</span>
              <span className="font-medium">{dataset.num_rows.toLocaleString()}</span>
            </div>
          )}
          {dataset.columns && (
            <div>
              <span className="text-muted-foreground block text-xs uppercase tracking-wider mb-1">Columns</span>
              <span className="font-medium">{dataset.columns.length}</span>
            </div>
          )}
        </div>

        <StructureBadge structure={dataset.structure} />

        {dataset.columns && (
          <div>
            <Label className="text-sm font-semibold mb-2 block">Column Overview</Label>
            <div className="flex flex-wrap gap-2">
              {dataset.columns.map((col, i) => {
                const isTarget = i === dataset.columns!.length - 1;
                const dtype = peek?.analysis?.dtypes?.[col];
                return (
                  <div
                    key={col}
                    className={`flex flex-col text-xs px-2 py-1.5 rounded border ${
                      isTarget
                        ? 'bg-primary/10 border-primary/30 text-primary'
                        : 'bg-background border-border text-foreground'
                    }`}
                  >
                    <span className="font-medium flex items-center gap-1">
                      {col} {isTarget && <span className="opacity-70">(target)</span>}
                    </span>
                    {dtype && <span className="opacity-60 text-[10px] mt-0.5">{dtype}</span>}
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {!peek && (
          <Button variant="outline" onClick={loadPeek} disabled={loading} className="w-full">
            <Eye className="w-4 h-4 mr-2" />
            {loading ? 'Analyzing Dataset...' : 'Run Full Analysis & Preview'}
          </Button>
        )}

        {peek?.analysis && (
          <div className="grid grid-cols-2 gap-4">
            <div className="border rounded-lg p-4 bg-muted/10">
              <Label className="text-sm font-semibold mb-3 block">Data Quality</Label>
              <div className="space-y-2 text-sm">
                <div className="flex justify-between items-center pb-2 border-b">
                  <span className="text-muted-foreground">Missing Values (Nulls)</span>
                  <span className={`font-medium ${peek.analysis.total_nulls > 0 ? 'text-destructive' : 'text-green-600'}`}>
                    {peek.analysis.total_nulls.toLocaleString()}
                  </span>
                </div>
                {Object.entries(peek.analysis.null_counts).map(([col, count]: [string, any]) => (
                  <div key={col} className="flex justify-between items-center text-xs pl-2 border-l-2 border-destructive/20">
                    <span>{col}</span>
                    <span className="text-destructive">{count.toLocaleString()}</span>
                  </div>
                ))}
              </div>
            </div>

            <div className="border rounded-lg p-4 bg-muted/10">
              <Label className="text-sm font-semibold mb-3 block">Target Variable: {peek.target_column}</Label>
              <div className="space-y-2 text-sm">
                <div className="flex justify-between items-center pb-2 border-b">
                  <span className="text-muted-foreground">Unique Classes</span>
                  <span className="font-medium">{peek.analysis.target_classes.length}</span>
                </div>
                {!peek.analysis.target_distribution ? (
                  <div className="flex flex-wrap gap-1 mt-2">
                    {peek.analysis.target_classes.map((c: string, idx: number) => (
                      <span key={idx} className="bg-secondary text-secondary-foreground text-[10px] px-1.5 py-0.5 rounded">
                        {c}
                      </span>
                    ))}
                  </div>
                ) : (
                  <div className="mt-4 flex items-center gap-4">
                    <div 
                      className="w-20 h-20 rounded-full shrink-0 shadow-inner" 
                      style={{
                        background: `conic-gradient(${
                          Object.entries(peek.analysis.target_distribution).reduce((acc, [cls, pct], i) => {
                            const colors = ['#3b82f6', '#f97316', '#10b981', '#8b5cf6', '#ec4899', '#06b6d4', '#eab308'];
                            const color = colors[i % colors.length];
                            const start = acc.sum;
                            const end = start + (pct as number) * 100;
                            acc.sum = end;
                            acc.str += `${color} ${start}% ${end}%, `;
                            return acc;
                          }, { sum: 0, str: '' }).str.slice(0, -2)
                        })`
                      }}
                    />
                    <div className="flex-1 flex flex-col justify-center gap-1">
                      {Object.entries(peek.analysis.target_distribution).slice(0, 5).map(([cls, pct], i) => {
                        const colors = ['bg-blue-500', 'bg-orange-500', 'bg-emerald-500', 'bg-violet-500', 'bg-pink-500', 'bg-cyan-500', 'bg-yellow-500'];
                        return (
                          <div key={cls} className="flex items-center text-[10px]">
                            <span className={`w-2 h-2 rounded-full mr-2 ${colors[i % colors.length]}`} />
                            <span className="truncate flex-1 font-medium" title={cls}>{cls}</span>
                            <span className="text-muted-foreground ml-2">{((pct as number) * 100).toFixed(1)}%</span>
                          </div>
                        )
                      })}
                      {Object.keys(peek.analysis.target_distribution).length > 5 && (
                        <div className="text-[10px] text-muted-foreground pl-4 italic">+ more</div>
                      )}
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {peek?.analysis?.categorical_stats && Object.keys(peek.analysis.categorical_stats).length > 0 && (
          <div className="mb-6">
            <Label className="text-sm font-semibold mb-2 block">Categorical Feature Statistics</Label>
            <div className="border rounded-lg overflow-hidden bg-background">
              <div className="overflow-x-auto w-full max-w-full block">
                <table className="w-full text-xs whitespace-nowrap">
                  <thead className="bg-muted">
                    <tr>
                      <th className="px-3 py-2 text-left font-semibold text-muted-foreground border-b w-1/4">Feature</th>
                      <th className="px-3 py-2 text-left font-semibold text-muted-foreground border-b">Unique Classes</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y">
                    {Object.entries(peek.analysis.categorical_stats).map(([col, classes]: [string, any]) => (
                      <tr key={col} className="hover:bg-muted/30">
                        <td className="px-3 py-2 font-medium">{col}</td>
                        <td className="px-3 py-2 flex flex-wrap gap-1">
                          {classes.map((cls: string, i: number) => (
                            <span key={i} className="bg-primary/10 text-primary px-1.5 py-0.5 rounded text-[10px]">
                              {cls}
                            </span>
                          ))}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {peek?.analysis?.stats && Object.keys(peek.analysis.stats).length > 0 && (
          <div>
            <Label className="text-sm font-semibold mb-2 block">Numeric Feature Statistics</Label>
            <div className="border rounded-lg overflow-hidden bg-background">
              <div className="overflow-x-auto w-full max-w-full block">
                <table className="w-full text-xs whitespace-nowrap">
                  <thead className="bg-muted">
                    <tr>
                      <th className="px-3 py-2 text-left font-semibold text-muted-foreground border-b">Feature</th>
                      <th className="px-3 py-2 text-right font-semibold text-muted-foreground border-b">Mean</th>
                      <th className="px-3 py-2 text-right font-semibold text-muted-foreground border-b">Std Dev</th>
                      <th className="px-3 py-2 text-right font-semibold text-muted-foreground border-b">Min</th>
                      <th className="px-3 py-2 text-right font-semibold text-muted-foreground border-b">25%</th>
                      <th className="px-3 py-2 text-right font-semibold text-muted-foreground border-b">Median (50%)</th>
                      <th className="px-3 py-2 text-right font-semibold text-muted-foreground border-b">75%</th>
                      <th className="px-3 py-2 text-right font-semibold text-muted-foreground border-b">Max</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y">
                    {Object.entries(peek.analysis.stats).map(([col, stats]: [string, any]) => (
                      <tr key={col} className="hover:bg-muted/30">
                        <td className="px-3 py-2 font-medium">{col}</td>
                        <td className="px-3 py-2 text-right">{stats.mean?.toFixed(4)}</td>
                        <td className="px-3 py-2 text-right">{stats.std?.toFixed(4)}</td>
                        <td className="px-3 py-2 text-right">{stats.min?.toFixed(4)}</td>
                        <td className="px-3 py-2 text-right">{stats['25%']?.toFixed(4)}</td>
                        <td className="px-3 py-2 text-right">{stats['50%']?.toFixed(4)}</td>
                        <td className="px-3 py-2 text-right">{stats['75%']?.toFixed(4)}</td>
                        <td className="px-3 py-2 text-right">{stats.max?.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {peek?.preview && peek.preview.length > 0 && (
          <div>
            <Label className="text-sm font-semibold mb-2 block">Data Preview (first 5 rows)</Label>
            <div className="border rounded-lg overflow-hidden bg-background">
              <div className="overflow-x-auto w-full max-w-full block">
                <table className="w-full text-xs whitespace-nowrap">
                  <thead className="bg-muted">
                    <tr>
                      {peek.columns.map((col: string) => (
                        <th key={col} className="px-3 py-2 text-left font-semibold text-muted-foreground border-b">{col}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y">
                    {peek.preview.map((row: string[], i: number) => (
                      <tr key={i} className="hover:bg-muted/30">
                        {row.map((cell: string, j: number) => (
                          <td key={j} className="px-3 py-2 max-w-[200px] truncate" title={cell}>{cell}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}
      </div>
    </DialogContent>
  );
}

export function Datasets() {
  const { datasets, refreshDatasets } = useAppState();
  const fileInputRef = React.useRef<HTMLInputElement>(null);
  const [uploading, setUploading] = useState(false);

  const handleUploadClick = () => {
    fileInputRef.current?.click();
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0];
      setUploading(true);
      try {
        await api.upload('/datasets/upload', file);
        await refreshDatasets();
      } catch (err) {
        console.error('Upload failed:', err);
        alert('Failed to upload dataset');
      } finally {
        setUploading(false);
        // Reset input so the same file can be re-uploaded
        if (fileInputRef.current) fileInputRef.current.value = '';
      }
    }
  };

  const handleDelete = async (id: string) => {
    if (!confirm('Delete this dataset?')) return;
    try {
      await api.delete(`/datasets/${id}`);
      await refreshDatasets();
    } catch (err) {
      console.error('Delete failed:', err);
    }
  };

  const getIcon = (ds: DatasetInfo) => {
    if (ds.format === 'zip') {
      const sType = ds.structure?.type;
      if (sType === 'image_flat' || sType === 'image_splits') return <Image className="w-5 h-5 text-primary" />;
      return <Archive className="w-5 h-5 text-primary" />;
    }
    return <FileText className="w-5 h-5 text-primary" />;
  };

  return (
    <div className="space-y-6">
      <div className="flex justify-between items-center">
        <div>
          <h1 className="text-3xl font-bold tracking-tight">Datasets</h1>
          <p className="text-muted-foreground mt-2">Manage your training datasets.</p>
        </div>
        <input 
          type="file" 
          ref={fileInputRef} 
          style={{ display: 'none' }} 
          onChange={handleFileChange}
          accept=".csv,.json,.zip"
        />
        <Button className="gap-2" onClick={handleUploadClick} disabled={uploading}>
          <Upload className="w-4 h-4" />
          {uploading ? 'Uploading...' : 'Import Dataset'}
        </Button>
      </div>
      
      {datasets.length > 0 ? (
        <div className="space-y-3">
          {datasets.map(ds => (
            <Card key={ds.id}>
              <CardContent className="p-6 flex items-center justify-between">
                <div className="flex items-center gap-4">
                  <div className="w-10 h-10 rounded bg-primary/10 flex items-center justify-center">
                    {getIcon(ds)}
                  </div>
                  <div>
                    <h3 className="font-semibold text-lg">{ds.name}</h3>
                    <p className="text-sm text-muted-foreground flex items-center gap-2">
                      {formatSize(ds.size)}
                      {ds.num_rows != null && <span>• {ds.num_rows.toLocaleString()} rows</span>}
                      {ds.columns && <span>• {ds.columns.length} columns</span>}
                    </p>
                    <div className="mt-1">
                      <StructureBadge structure={ds.structure} />
                    </div>
                  </div>
                </div>
                <div className="flex gap-2">
                  <Dialog>
                    <DialogTrigger asChild>
                      <Button variant="outline" size="sm">Configure</Button>
                    </DialogTrigger>
                    <DatasetConfigDialog dataset={ds} />
                  </Dialog>
                  <Button variant="ghost" size="sm" onClick={() => handleDelete(ds.id)}>
                    <Trash2 className="w-4 h-4 text-destructive" />
                  </Button>
                </div>
              </CardContent>
            </Card>
          ))}
        </div>
      ) : (
        <Card>
          <CardContent className="p-8 text-center text-muted-foreground">
            No datasets imported yet. Click "Import Dataset" to upload your CSV, JSON, or ZIP file.
          </CardContent>
        </Card>
      )}
    </div>
  );
}
