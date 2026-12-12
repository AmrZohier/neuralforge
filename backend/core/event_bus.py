import asyncio
from typing import Callable, Awaitable, List, Dict, Type, Any

class EventBus:
    """Async pub/sub event bus for the backend."""
    def __init__(self):
        self.subscribers: Dict[Type, List[Callable[[Any], Awaitable[None]]]] = {}

    def subscribe(self, event_type: Type, callback: Callable[[Any], Awaitable[None]]):
        if event_type not in self.subscribers:
            self.subscribers[event_type] = []
        self.subscribers[event_type].append(callback)

    def unsubscribe(self, event_type: Type, callback: Callable[[Any], Awaitable[None]]):
        if event_type in self.subscribers:
            try:
                self.subscribers[event_type].remove(callback)
            except ValueError:
                pass

    async def publish(self, event: Any):
        event_type = type(event)
        if event_type in self.subscribers:
            # Create tasks for all subscribers to handle concurrently
            tasks = [
                asyncio.create_task(callback(event))
                for callback in self.subscribers[event_type]
            ]
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

# Global event bus instance
bus = EventBus()
