import React, { useState, useEffect } from 'react';
import { useMode } from '@/context/ModeContext';
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogDescription, DialogFooter } from '@/components/ui/dialog';
import { Button } from '@/components/ui/button';
import { Card } from '@/components/ui/card';
import { GraduationCap, Zap } from 'lucide-react';

export function Onboarding() {
  const [open, setOpen] = useState(false);
  const { setMode } = useMode();

  useEffect(() => {
    // Check if first run
    const hasRun = localStorage.getItem('neuralforge-first-run');
    if (!hasRun) {
      setOpen(true);
    }
  }, []);

  const handleSelect = (selectedMode: 'beginner' | 'expert') => {
    setMode(selectedMode);
    localStorage.setItem('neuralforge-first-run', 'true');
    setOpen(false);
  };

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogContent className="sm:max-w-[600px]">
        <DialogHeader>
          <DialogTitle className="text-2xl">Welcome to NeuralForge</DialogTitle>
          <DialogDescription>
            Choose how you want to experience the platform. You can always change this later in settings.
          </DialogDescription>
        </DialogHeader>
        
        <div className="grid grid-cols-2 gap-4 py-4">
          <Card 
            className="p-6 cursor-pointer hover:border-primary transition-colors flex flex-col items-center text-center space-y-4"
            onClick={() => handleSelect('beginner')}
          >
            <div className="p-4 rounded-full bg-primary/10">
              <GraduationCap className="w-8 h-8 text-primary" />
            </div>
            <div>
              <h3 className="font-semibold text-lg">Learning Ground</h3>
              <p className="text-sm text-muted-foreground mt-2">
                Guided experience with guardrails, simplified configurations, and an AI mentor to help you learn.
              </p>
            </div>
          </Card>
          
          <Card 
            className="p-6 cursor-pointer hover:border-chart-2 transition-colors flex flex-col items-center text-center space-y-4"
            onClick={() => handleSelect('expert')}
          >
            <div className="p-4 rounded-full bg-chart-2/10">
              <Zap className="w-8 h-8 text-chart-2" />
            </div>
            <div>
              <h3 className="font-semibold text-lg">Accelerator</h3>
              <p className="text-sm text-muted-foreground mt-2">
                Full control. Unrestricted PyTorch parameters, hyperparameter search, and raw data insights.
              </p>
            </div>
          </Card>
        </div>
      </DialogContent>
    </Dialog>
  );
}
