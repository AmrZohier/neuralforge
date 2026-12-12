import React from 'react';
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card';
import { Activity } from 'lucide-react';

interface DiagnosticEvent {
  step: number;
  rule_id: string;
  severity: string;
  message: string;
  timestamp: string;
}

interface InsightsPanelProps {
  events: DiagnosticEvent[];
}

export function InsightsPanel({ events }: InsightsPanelProps) {
  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="flex items-center gap-2 text-lg">
          <Activity className="w-5 h-5" />
          Diagnostic Stream
        </CardTitle>
      </CardHeader>
      <CardContent>
        {events.length === 0 ? (
          <p className="text-sm text-muted-foreground">No events detected.</p>
        ) : (
          <div className="space-y-3">
            {events.map((evt, i) => (
              <div key={i} className="flex flex-col gap-1 border-b pb-2 last:border-0">
                <div className="flex justify-between items-center">
                  <span className={`text-xs font-semibold uppercase ${
                    evt.severity === 'critical' ? 'text-destructive' : 
                    evt.severity === 'warning' ? 'text-chart-4' : 'text-primary'
                  }`}>
                    {evt.severity}
                  </span>
                  <span className="text-xs text-muted-foreground">Step {evt.step}</span>
                </div>
                <p className="text-sm">{evt.message}</p>
                <span className="text-xs text-muted-foreground font-mono">{evt.rule_id}</span>
              </div>
            ))}
          </div>
        )}
      </CardContent>
    </Card>
  );
}
