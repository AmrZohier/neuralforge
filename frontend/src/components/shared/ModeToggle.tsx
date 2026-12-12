import React from 'react';
import { useMode } from '@/context/ModeContext';
import { Button } from '@/components/ui/button';
import { GraduationCap, Zap } from 'lucide-react';

export function ModeToggle() {
  const { mode, toggleMode } = useMode();

  return (
    <Button 
      variant="outline" 
      onClick={toggleMode}
      className={`gap-2 ${mode === 'expert' ? 'border-chart-2 text-chart-2 hover:bg-chart-2/10' : ''}`}
    >
      {mode === 'beginner' ? (
        <>
          <GraduationCap className="w-4 h-4" />
          Switch to Accelerator
        </>
      ) : (
        <>
          <Zap className="w-4 h-4" />
          Switch to Learning Ground
        </>
      )}
    </Button>
  );
}
