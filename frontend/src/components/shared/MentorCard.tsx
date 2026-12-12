import React, { useState } from 'react';
import { Card, CardHeader, CardTitle, CardContent, CardFooter } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { ThumbsDown, Wand2 } from 'lucide-react';
import { api } from '@/lib/api';

interface MentorCardProps {
  jobId: string;
  ruleId: string;
  title: string;
  explanation: string;
  suggestion: string;
  onApplyFix?: () => void;
}

export function MentorCard({ jobId, ruleId, title, explanation, suggestion, onApplyFix }: MentorCardProps) {
  const [feedbackSent, setFeedbackSent] = useState(false);

  const handleFeedback = async () => {
    try {
      await api.post('/diagnostics/feedback', {
        job_id: jobId,
        rule_id: ruleId,
        was_correct: false,
        context: {}
      });
      setFeedbackSent(true);
    } catch (e) {
      console.error(e);
    }
  };

  return (
    <Card className="border-primary/50 bg-primary/5 shadow-md">
      <CardHeader className="pb-2">
        <CardTitle className="text-primary flex items-center gap-2">
          <Wand2 className="w-5 h-5" />
          {title}
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-4">
        <p className="text-sm">{explanation}</p>
        <div className="bg-background rounded-md p-3 border text-sm">
          <strong>Suggestion:</strong> {suggestion}
        </div>
      </CardContent>
      <CardFooter className="flex justify-between items-center pt-2">
        <Button 
          variant="ghost" 
          size="sm" 
          onClick={handleFeedback}
          disabled={feedbackSent}
          className="text-muted-foreground hover:text-destructive"
        >
          <ThumbsDown className="w-4 h-4 mr-2" />
          {feedbackSent ? "Feedback recorded" : "This looks wrong"}
        </Button>
        
        {onApplyFix && (
          <Button onClick={onApplyFix} size="sm" className="gap-2">
            Apply Fix & Restart
          </Button>
        )}
      </CardFooter>
    </Card>
  );
}
