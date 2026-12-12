import React from 'react';
import { useNavigate } from 'react-router-dom';
import { Card, CardContent } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { useAppState } from '@/context/AppStateContext';

export function JobHistory() {
  const { jobs } = useAppState();
  const navigate = useNavigate();

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-3xl font-bold tracking-tight">Job History</h1>
        <p className="text-muted-foreground mt-2">Past training runs and their outcomes.</p>
      </div>

      {jobs.length > 0 ? (
        <Card>
          <div className="overflow-x-auto">
            <table className="w-full text-sm text-left">
              <thead className="text-xs text-muted-foreground uppercase bg-muted/50 border-b">
                <tr>
                  <th className="px-6 py-3">Job Name</th>
                  <th className="px-6 py-3">Status</th>
                  <th className="px-6 py-3">Created</th>
                  <th className="px-6 py-3">Configuration</th>
                  <th className="px-6 py-3">Final Loss</th>
                  <th className="px-6 py-3 text-right">Action</th>
                </tr>
              </thead>
              <tbody>
                {jobs.map(job => (
                  <tr key={job.id} className="border-b last:border-0 hover:bg-muted/30">
                    <td className="px-6 py-4 font-medium">{job.name}</td>
                    <td className="px-6 py-4">
                      <span className={`px-2 py-1 rounded-full text-xs font-medium ${
                        job.status === 'completed' ? 'bg-green-100 text-green-800' :
                        job.status === 'failed' ? 'bg-red-100 text-red-800' :
                        job.status === 'running' ? 'bg-blue-100 text-blue-800' :
                        'bg-gray-100 text-gray-800'
                      }`}>
                        {job.status.toUpperCase()}
                      </span>
                    </td>
                    <td className="px-6 py-4 whitespace-nowrap">
                      {new Date(job.created_at || '').toLocaleString()}
                    </td>
                    <td className="px-6 py-4">
                      <details className="cursor-pointer">
                        <summary className="text-xs text-blue-500 hover:text-blue-700 outline-none">Show Settings</summary>
                        <div className="mt-2 p-2 bg-muted/50 rounded border text-[10px] whitespace-pre-wrap max-w-xs overflow-x-auto max-h-32 overflow-y-auto">
                          {JSON.stringify(job.config, null, 2)}
                        </div>
                      </details>
                    </td>
                    <td className="px-6 py-4">
                      {job.metrics_summary?.final_val_loss !== undefined
                        ? (typeof job.metrics_summary.final_val_loss === 'number' 
                           ? job.metrics_summary.final_val_loss.toFixed(4) 
                           : job.metrics_summary.final_val_loss)
                        : "N/A"}
                    </td>
                    <td className="px-6 py-4 text-right">
                      <Button variant="ghost" size="sm" onClick={() => navigate(`/train/${job.id}`)}>
                        View Details
                      </Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      ) : (
        <Card>
          <CardContent className="p-8 text-center text-muted-foreground">
            No jobs found.
          </CardContent>
        </Card>
      )}
    </div>
  );
}
