import pytest
import asyncio
from backend.core.event_bus import EventBus
from schemas.events import JobStateEvent
from schemas.core import JobState

@pytest.mark.asyncio
async def test_event_bus_pub_sub():
    bus = EventBus()
    received_events = []

    async def callback(event):
        received_events.append(event)

    bus.subscribe(JobStateEvent, callback)
    
    event = JobStateEvent(job_id="123", status=JobState.QUEUED, timestamp="2023-01-01T00:00:00Z")
    await bus.publish(event)
    
    # Wait for tasks to complete
    await asyncio.sleep(0.01)
    
    assert len(received_events) == 1
    assert received_events[0].job_id == "123"
    assert received_events[0].status == JobState.QUEUED
