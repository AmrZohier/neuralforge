import React from 'react';
import { ModeToggle } from './ModeToggle';

export function Header() {
  return (
    <header className="h-16 border-b border-border flex items-center justify-end px-6 bg-background">
      <ModeToggle />
    </header>
  );
}
