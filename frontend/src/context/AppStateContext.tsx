import React, { createContext, useContext, useState, useEffect, useCallback, ReactNode } from 'react';
import { api } from '@/lib/api';

export interface Job {
  id: string;
  name: string;
  status: 'queued' | 'running' | 'completed' | 'failed' | 'interrupted';
  config?: any;
  created_at?: string;
  updated_at?: string;
  metrics_summary?: any;
  model_path?: string;
  error_msg?: string;
}

export interface DatasetInfo {
  id: string;
  name: string;
  format: string;
  size: number;
  columns?: string[];
  num_rows?: number;
  structure?: any;
  created_at?: string;
}

interface AppStateContextType {
  datasets: DatasetInfo[];
  refreshDatasets: () => Promise<void>;
  jobs: Job[];
  refreshJobs: () => Promise<void>;
  metricsHistory: Record<string, any[]>;
  updateMetricsHistory: (jobId: string, metric: any) => void;
  fetchHistoricalMetrics: (jobId: string) => Promise<void>;
}

const AppStateContext = createContext<AppStateContextType | undefined>(undefined);

export function AppStateProvider({ children }: { children: ReactNode }) {
  const [datasets, setDatasets] = useState<DatasetInfo[]>([]);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [metricsHistory, setMetricsHistory] = useState<Record<string, any[]>>({});

  const refreshDatasets = useCallback(async () => {
    try {
      const data = await api.get('/datasets/') as DatasetInfo[];
      setDatasets(data);
    } catch (err) {
      console.error('Failed to fetch datasets:', err);
    }
  }, []);

  const refreshJobs = useCallback(async () => {
    try {
      const data = await api.get('/jobs/') as Job[];
      setJobs(data);
    } catch (err) {
      console.error('Failed to fetch jobs:', err);
    }
  }, []);

  const updateMetricsHistory = useCallback((jobId: string, metric: any) => {
    setMetricsHistory(prev => {
      const currentHistory = prev[jobId] || [];
      return {
        ...prev,
        [jobId]: [...currentHistory, metric]
      };
    });
  }, []);

  const fetchHistoricalMetrics = useCallback(async (jobId: string) => {
    // Only fetch if we don't already have history (to prevent overwriting live data on mount)
    setMetricsHistory(prev => {
      if (prev[jobId] && prev[jobId].length > 0) return prev;
      
      // Fire-and-forget fetch
      api.get(`/jobs/${jobId}/metrics`).then(data => {
        setMetricsHistory(current => ({
          ...current,
          [jobId]: data as any[]
        }));
      }).catch(err => {
        console.error(`Failed to fetch historical metrics for job ${jobId}:`, err);
      });
      return prev;
    });
  }, []);

  // Load on mount
  useEffect(() => {
    refreshDatasets();
    refreshJobs();
  }, [refreshDatasets, refreshJobs]);

  return (
    <AppStateContext.Provider value={{ 
      datasets, refreshDatasets,
      jobs, refreshJobs,
      metricsHistory, updateMetricsHistory,
      fetchHistoricalMetrics
    }}>
      {children}
    </AppStateContext.Provider>
  );
}

export function useAppState() {
  const context = useContext(AppStateContext);
  if (context === undefined) {
    throw new Error('useAppState must be used within an AppStateProvider');
  }
  return context;
}
