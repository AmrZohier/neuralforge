import asyncio
import json
import math
from fastapi import WebSocket, WebSocketDisconnect
from typing import Dict, Set

from backend.core.event_bus import bus
from schemas.events import MetricSnapshot, CrashEvent, DiagnosticEvent


def _sanitize_floats(obj):
    """Recursively replace NaN/Infinity floats with None.
    
    Python's json.dumps() outputs float('nan') as bare NaN and float('inf')
    as bare Infinity — both are INVALID JSON per RFC 8259. The browser's
    JSON.parse() throws SyntaxError on these, crashing the React app.
    """
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_floats(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_floats(v) for v in obj]
    return obj


class ConnectionManager:
    def __init__(self):
        # We can map job_id to a set of active connections
        self.active_connections: Dict[str, Set[WebSocket]] = {}
        
    def start(self):
        bus.subscribe(MetricSnapshot, self._handle_event)
        bus.subscribe(CrashEvent, self._handle_event)
        bus.subscribe(DiagnosticEvent, self._handle_event)
        
    def stop(self):
        bus.unsubscribe(MetricSnapshot, self._handle_event)
        bus.unsubscribe(CrashEvent, self._handle_event)
        bus.unsubscribe(DiagnosticEvent, self._handle_event)
        
    async def _handle_event(self, event):
        job_id = getattr(event, "job_id", None)
        if not job_id:
            return
            
        event_dict = event.model_dump()
        event_type = "metrics" if isinstance(event, MetricSnapshot) else \
                     "crash" if isinstance(event, CrashEvent) else \
                     "diagnostic" if isinstance(event, DiagnosticEvent) else "unknown"
                     
        message = {
            "type": event_type,
            "payload": event_dict
        }
        await self.broadcast(job_id, message)

    async def connect(self, websocket: WebSocket, job_id: str):
        if job_id not in self.active_connections:
            self.active_connections[job_id] = set()
        self.active_connections[job_id].add(websocket)

    def disconnect(self, websocket: WebSocket, job_id: str):
        if job_id in self.active_connections:
            self.active_connections[job_id].discard(websocket)
            if not self.active_connections[job_id]:
                del self.active_connections[job_id]

    async def broadcast(self, job_id: str, message: dict):
        if job_id in self.active_connections:
            # Sanitize BEFORE serializing — this is the critical fix.
            # send_json uses json.dumps internally which outputs bare NaN/Infinity.
            safe_text = json.dumps(_sanitize_floats(message))
            
            dead_connections = set()
            for connection in self.active_connections[job_id]:
                try:
                    await connection.send_text(safe_text)
                except Exception:
                    dead_connections.add(connection)
            
            for dead in dead_connections:
                self.disconnect(dead, job_id)

manager = ConnectionManager()

