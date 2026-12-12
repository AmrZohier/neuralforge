import { useEffect, useState, useRef, useCallback } from 'react';
import { api } from './api';

const WS_BASE_URL = (import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000').replace(/^http/, 'ws');

export function useWebSocket<T>(path: string) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<Event | null>(null);
  const [isConnected, setIsConnected] = useState(false);
  const wsRef = useRef<WebSocket | null>(null);
  const retryCountRef = useRef(0);

  const connect = useCallback(async (isCancelled: () => boolean) => {
    // We append the auth token to the connection request
    // Since browser WebSockets can't send headers, we send it as a subprotocol or query param
    const token = await api.getToken();
    
    // If the component unmounted or path changed while we were waiting for the token, abort.
    if (isCancelled()) return;
    
    // Using query param for auth in WebSocket
    const url = new URL(`${WS_BASE_URL}${path}`);
    url.searchParams.append('token', token);
    
    const ws = new WebSocket(url.toString());
    wsRef.current = ws;

    ws.onopen = () => {
      setIsConnected(true);
      setError(null);
      retryCountRef.current = 0;
    };

    ws.onmessage = (event) => {
      try {
        const parsed = JSON.parse(event.data);
        setData(parsed);
      } catch (err) {
        console.error("Failed to parse WS message", err);
      }
    };

    ws.onerror = (e) => {
      setError(e);
    };

    ws.onclose = () => {
      setIsConnected(false);
      
      // Exponential backoff reconnection
      const backoff = Math.min(10000, 1000 * Math.pow(2, retryCountRef.current));
      retryCountRef.current += 1;
      
      setTimeout(() => {
        if (!isCancelled() && (!wsRef.current || wsRef.current.readyState === WebSocket.CLOSED)) {
          connect(isCancelled);
        }
      }, backoff);
    };

  }, [path]);

  useEffect(() => {
    let cancelled = false;
    const isCancelled = () => cancelled;
    
    connect(isCancelled);
    
    return () => {
      cancelled = true;
      if (wsRef.current) {
        // Prevent reconnect loop on unmount
        wsRef.current.onclose = null;
        wsRef.current.close();
      }
    };
  }, [connect]);

  return { data, isConnected, error };
}
