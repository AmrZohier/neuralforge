import React, { useMemo } from 'react';
import { Card, CardHeader, CardTitle, CardDescription, CardContent } from '@/components/ui/card';
import { useAppState } from '@/context/AppStateContext';

export function Dashboard() {
  const { jobs, datasets } = useAppState();

  const activeJobs = useMemo(() => jobs.filter(j => j.status === 'running' || j.status === 'queued').length, [jobs]);
  const completedJobs = useMemo(() => jobs.filter(j => j.status === 'completed').length, [jobs]);

  return (
    <div className="space-y-6">
      <h1 className="text-3xl font-bold tracking-tight">Dashboard</h1>
      <div className="grid gap-4 md:grid-cols-3">
        <Card>
          <CardHeader>
            <CardTitle>Active Jobs</CardTitle>
            <CardDescription>Training models currently running</CardDescription>
          </CardHeader>
          <CardContent>
            <p className="text-4xl font-bold">{activeJobs}</p>
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle>Datasets</CardTitle>
            <CardDescription>Available for training</CardDescription>
          </CardHeader>
          <CardContent>
            <p className="text-4xl font-bold">{datasets.length}</p>
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle>Completed</CardTitle>
            <CardDescription>Successfully trained models</CardDescription>
          </CardHeader>
          <CardContent>
            <p className="text-4xl font-bold">{completedJobs}</p>
          </CardContent>
        </Card>
      </div>

      <h2 className="text-xl font-semibold mt-8 mb-4">Recent Activity</h2>
      {jobs.length > 0 ? (
        <div className="space-y-3">
          {jobs.slice(0, 5).map(job => (
            <Card key={job.id} className="p-4 flex justify-between items-center">
              <div>
                <p className="font-medium">{job.name}</p>
                <p className="text-xs text-muted-foreground">{new Date(job.created_at || '').toLocaleString()}</p>
              </div>
              <span className={`text-xs px-2 py-1 rounded-full ${
                job.status === 'completed' ? 'bg-green-100 text-green-800' :
                job.status === 'failed' ? 'bg-red-100 text-red-800' :
                job.status === 'running' ? 'bg-blue-100 text-blue-800' :
                'bg-gray-100 text-gray-800'
              }`}>
                {job.status.toUpperCase()}
              </span>
            </Card>
          ))}
        </div>
      ) : (
        <Card className="p-8 text-center text-muted-foreground">
          No recent activity. Start a new training job to see it here.
        </Card>
      )}
    </div>
  );
}
