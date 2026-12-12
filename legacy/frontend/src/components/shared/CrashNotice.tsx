import React from 'react';
import { Card, CardHeader, CardTitle, CardDescription, CardContent, CardFooter } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { AlertTriangle, RotateCcw } from 'lucide-react';

interface CrashNoticeProps {
  jobId: string;
  errorMessage: string;
  traceback?: string;
  lastCheckpoint?: string;
  onResume: () => void;
}

export function CrashNotice({ jobId, errorMessage, traceback, lastCheckpoint, onResume }: CrashNoticeProps) {
  return (
    <Card className="border-destructive/50 bg-destructive/5 mt-6">
      <CardHeader className="pb-2">
        <CardTitle className="text-destructive flex items-center gap-2 text-lg">
          <AlertTriangle className="w-5 h-5" />
          Training Process Crashed
        </CardTitle>
        <CardDescription>
          The background worker process died unexpectedly.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4 text-sm">
        <div className="p-3 bg-background rounded-md border text-muted-foreground font-mono overflow-x-auto">
          {errorMessage}
        </div>
        
        {lastCheckpoint ? (
          <p className="text-muted-foreground">
            A crash-safe checkpoint was recovered. You can safely resume training from the last saved epoch without losing progress.
          </p>
        ) : (
          <p className="text-muted-foreground">
            No checkpoint was found. Training will have to be restarted from the beginning.
          </p>
        )}
      </CardContent>
      <CardFooter>
        <Button variant="default" onClick={onResume} className="gap-2" disabled={!lastCheckpoint}>
          <RotateCcw className="w-4 h-4" />
          Resume from Checkpoint
        </Button>
      </CardFooter>
    </Card>
  );
}
