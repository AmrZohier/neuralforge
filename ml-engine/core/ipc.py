import sys
import json
import math
from typing import Dict, Any


def _sanitize_floats(obj):
    """Recursively replace NaN/Infinity floats with None so json.dumps produces valid JSON."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_floats(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_floats(v) for v in obj]
    return obj


class IPCClient:
    """Handles communication with the job manager over stdin/stdout."""
    
    @staticmethod
    def send_message(msg_type: str, payload: Dict[str, Any]):
        """Send a JSON-line message to the parent job manager process."""
        message = {"type": msg_type, "payload": _sanitize_floats(payload)}
        sys.stdout.write(json.dumps(message) + "\n")
        sys.stdout.flush()

    @staticmethod
    def emit_metrics(metrics: Dict[str, Any]):
        IPCClient.send_message("metrics", metrics)

    @staticmethod
    def emit_status(status: str, detail: str = ""):
        IPCClient.send_message("status", {"status": status, "detail": detail})

    @staticmethod
    def emit_heartbeat():
        IPCClient.send_message("heartbeat", {})

    @staticmethod
    def receive_config() -> Dict[str, Any]:
        """Block and read the initial job configuration from stdin."""
        line = sys.stdin.readline()
        if not line:
            raise EOFError("No config received from job manager (stdin closed).")
        try:
            message = json.loads(line)
            if message.get("type") != "config":
                raise ValueError(f"Expected 'config' message, got {message.get('type')}")
            return message.get("payload", {})
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse config from stdin: {e}")
