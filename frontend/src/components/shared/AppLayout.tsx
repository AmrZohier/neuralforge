import React from 'react';
import { Sidebar } from './Sidebar';
import { Header } from './Header';
import { Onboarding } from './Onboarding';

export function AppLayout({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex h-screen w-full bg-background text-foreground overflow-hidden">
      <Sidebar />
      <div className="flex-1 flex flex-col min-w-0">
        <Header />
        <main className="flex-1 overflow-auto p-6">
          <Onboarding />
          {children}
        </main>
      </div>
    </div>
  );
}
