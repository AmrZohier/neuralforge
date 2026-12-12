import React from 'react';
import { useMode } from '@/context/ModeContext';
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card';
import { Label } from '@/components/ui/label';
import { ModeToggle } from '@/components/shared/ModeToggle';

export function Settings() {
  const { mode } = useMode();
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-3xl font-bold tracking-tight">Settings</h1>
      </div>
      
      <Card>
        <CardHeader>
          <CardTitle>Experience Mode</CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="flex items-center justify-between">
            <div className="space-y-1">
              <Label>Current Mode: {mode === 'expert' ? 'Accelerator' : 'Learning Ground'}</Label>
              <p className="text-sm text-muted-foreground">
                Switching modes changes the UI complexity and available options.
              </p>
            </div>
            <ModeToggle />
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
