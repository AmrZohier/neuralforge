import React, { createContext, useContext, useState, useEffect } from 'react';

type Mode = 'beginner' | 'expert';

interface ModeContextType {
  mode: Mode;
  setMode: (mode: Mode) => void;
  toggleMode: () => void;
}

const ModeContext = createContext<ModeContextType | undefined>(undefined);

export function ModeProvider({ children }: { children: React.ReactNode }) {
  const [mode, setModeState] = useState<Mode>(() => {
    const saved = localStorage.getItem('neuralforge-mode');
    return (saved as Mode) || 'beginner';
  });

  const setMode = (newMode: Mode) => {
    setModeState(newMode);
    localStorage.setItem('neuralforge-mode', newMode);
  };

  const toggleMode = () => {
    setModeState((prev: Mode) => {
      const next = prev === 'beginner' ? 'expert' : 'beginner';
      localStorage.setItem('neuralforge-mode', next);
      return next;
    });
  };

  // Listen for storage changes across tabs/windows
  useEffect(() => {
    const handleStorage = (e: StorageEvent) => {
      if (e.key === 'neuralforge-mode' && e.newValue) {
        setModeState(e.newValue as Mode);
      }
    };
    window.addEventListener('storage', handleStorage);
    return () => window.removeEventListener('storage', handleStorage);
  }, []);

  return (
    <ModeContext.Provider value={{ mode, setMode, toggleMode }}>
      <div className={mode === 'expert' ? 'expert-mode-active' : ''}>
        {children}
      </div>
    </ModeContext.Provider>
  );
}

export function useMode() {
  const context = useContext(ModeContext);
  if (context === undefined) {
    throw new Error('useMode must be used within a ModeProvider');
  }
  return context;
}
