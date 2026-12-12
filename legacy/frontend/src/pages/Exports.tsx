import React, { useState, useEffect } from 'react';
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Download, Trash2, Box } from 'lucide-react';
import { api } from '@/lib/api';

export function Exports() {
  const [exports, setExports] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);

  const fetchExports = async () => {
    try {
      const data = await api.get('/exports/');
      setExports(data as any[]);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchExports();
  }, []);

  const handleDownload = async (exportId: string, filename: string) => {
    try {
      const token = await api.getToken();
      const url = `${import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'}/exports/${exportId}/download`;
      
      // We have to fetch to pass the Auth header, then trigger browser download
      const response = await fetch(url, {
        headers: { 'Authorization': `Bearer ${token}` }
      });
      
      if (!response.ok) throw new Error("Failed to download");
      
      const blob = await response.blob();
      const downloadUrl = window.URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = downloadUrl;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.URL.revokeObjectURL(downloadUrl);
    } catch (err) {
      alert("Failed to download file");
    }
  };

  const handleDelete = async (exportId: string) => {
    if (!confirm("Delete this export?")) return;
    try {
      await api.delete(`/exports/${exportId}`);
      await fetchExports();
    } catch (err) {
      alert("Failed to delete export");
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-3xl font-bold tracking-tight">Exports</h1>
        <p className="text-muted-foreground mt-2">Compiled ONNX, TorchScript, and PyTorch models ready for deployment.</p>
      </div>
      
      {loading ? (
        <p className="text-muted-foreground">Loading exports...</p>
      ) : exports.length > 0 ? (
        <div className="grid gap-4 md:grid-cols-2">
          {exports.map(exp => (
            <Card key={exp.id}>
              <CardContent className="p-6 flex items-center justify-between">
                <div className="flex items-center gap-4">
                  <div className="w-10 h-10 rounded bg-chart-2/10 flex items-center justify-center">
                    <Box className="w-5 h-5 text-chart-2" />
                  </div>
                  <div>
                    <h3 className="font-semibold text-lg">{exp.job_name}</h3>
                    <p className="text-sm text-muted-foreground">
                      {exp.label} • {(exp.size / (1024 * 1024)).toFixed(2)} MB
                    </p>
                    <p className="text-xs text-muted-foreground mt-1">
                      {new Date(exp.created_at).toLocaleString()}
                    </p>
                  </div>
                </div>
                <div className="flex gap-2">
                  <Button variant="outline" size="sm" onClick={() => handleDownload(exp.id, exp.filename)}>
                    <Download className="w-4 h-4" />
                  </Button>
                  <Button variant="ghost" size="sm" onClick={() => handleDelete(exp.id)}>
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
            No exports available. Finish a training job and click "Export" to generate one.
          </CardContent>
        </Card>
      )}
    </div>
  );
}
