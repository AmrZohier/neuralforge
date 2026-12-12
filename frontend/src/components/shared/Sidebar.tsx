import React from 'react';
import { BrowserRouter, Routes, Route, Link } from 'react-router-dom';
import { useMode } from '@/context/ModeContext';
import { useAppState } from '@/context/AppStateContext';
import { useTheme } from '@/context/ThemeProvider';
import { Button } from '@/components/ui/button';
import {
  Activity,
  Database,
  Play,
  Settings,
  History,
  Download,
  GraduationCap,
  Zap,
  Moon,
  Sun
} from 'lucide-react';

export function Sidebar() {
  const { mode } = useMode();
  const { jobs } = useAppState();
  const { theme, setTheme } = useTheme();
  
  return (
    <div className="w-64 border-r border-border bg-card flex flex-col h-screen">
      <div className="p-6">
        <h1 className="text-xl font-bold flex items-center gap-2">
          {mode === 'beginner' ? <GraduationCap className="text-primary" /> : <Zap className="text-chart-2" />}
          NeuralForge
        </h1>
        <p className="text-xs text-muted-foreground mt-1">
          {mode === 'beginner' ? 'Learning Ground' : 'Accelerator Mode'}
        </p>
      </div>
      
      <nav className="flex-1 px-4 space-y-2">
        <Link to="/">
          <Button variant="ghost" className="w-full justify-start gap-2">
            <Activity className="w-4 h-4" /> Dashboard
          </Button>
        </Link>
        <Link to="/datasets">
          <Button variant="ghost" className="w-full justify-start gap-2">
            <Database className="w-4 h-4" /> Datasets
          </Button>
        </Link>
        <Link to="/train/new">
          <Button variant="default" className="w-full justify-start gap-2 mt-4">
            <Play className="w-4 h-4" /> New Training
          </Button>
        </Link>
        <Link to="/jobs">
          <Button variant="ghost" className="w-full justify-start gap-2">
            <History className="w-4 h-4" /> History
          </Button>
        </Link>
        <Link to="/exports">
          <Button variant="ghost" className="w-full justify-start gap-2">
            <Download className="w-4 h-4" /> Exports
          </Button>
        </Link>
      </nav>
      
      {jobs.length > 0 && (
        <div className="flex-1 px-4 mt-6 overflow-y-auto">
          <p className="text-xs font-semibold text-muted-foreground uppercase tracking-wider mb-2">History</p>
          <div className="space-y-1">
            {jobs.map(job => (
              <Link key={job.id} to={`/train/${job.id}`}>
                <Button variant="ghost" className="w-full justify-start text-xs font-normal truncate">
                  {job.name} ({job.id.substring(0,6)})
                </Button>
              </Link>
            ))}
          </div>
        </div>
      )}

      <div className="p-4 border-t border-border mt-auto flex items-center justify-between">
        <Link to="/settings" className="flex-1">
          <Button variant="ghost" className="w-full justify-start gap-2">
            <Settings className="w-4 h-4" /> Settings
          </Button>
        </Link>
        <Button 
          variant="ghost" 
          size="icon" 
          onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
          title="Toggle Dark Mode"
        >
          <Sun className="h-[1.2rem] w-[1.2rem] rotate-0 scale-100 transition-all dark:-rotate-90 dark:scale-0" />
          <Moon className="absolute h-[1.2rem] w-[1.2rem] rotate-90 scale-0 transition-all dark:rotate-0 dark:scale-100" />
          <span className="sr-only">Toggle theme</span>
        </Button>
      </div>
    </div>
  );
}
