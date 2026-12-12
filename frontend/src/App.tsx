import { BrowserRouter, Routes, Route } from 'react-router-dom';
import { ModeProvider } from './context/ModeContext';
import { AppLayout } from './components/shared/AppLayout';
import { ErrorBoundary } from './components/shared/ErrorBoundary';
import { Dashboard } from './pages/Dashboard';

import { Datasets } from './pages/Datasets';
import { NewTrainingJob } from './pages/NewTrainingJob';
import { LiveTraining } from './pages/LiveTraining';
import { JobHistory } from './pages/JobHistory';
import { Exports } from './pages/Exports';
import { Settings } from './pages/Settings';

import { AppStateProvider } from './context/AppStateContext';
import { ThemeProvider } from './context/ThemeProvider';

export default function App() {
  return (
    <ErrorBoundary>
      <ThemeProvider defaultTheme="system" storageKey="neuralforge-theme">
        <ModeProvider>
          <AppStateProvider>
            <BrowserRouter>
              <AppLayout>
                <Routes>
                  <Route path="/" element={<Dashboard />} />
                  <Route path="/datasets" element={<Datasets />} />
                  <Route path="/train/new" element={<NewTrainingJob />} />
                  <Route path="/train/:id" element={<LiveTraining />} />
                  <Route path="/jobs" element={<JobHistory />} />
                  <Route path="/exports" element={<Exports />} />
                  <Route path="/settings" element={<Settings />} />
                </Routes>
              </AppLayout>
            </BrowserRouter>
          </AppStateProvider>
        </ModeProvider>
      </ThemeProvider>
    </ErrorBoundary>
  );
}

