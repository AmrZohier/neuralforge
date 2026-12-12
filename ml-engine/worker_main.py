"""
NeuralForge ML Engine — Worker Process Entry Point

This process is spawned by the backend job manager for each active training job.
It communicates with the job manager via local IPC over stdin/stdout.
"""
import sys
import os
from pathlib import Path

# Add project root to path so all absolute imports work
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from core.ipc import IPCClient
from core.runner import TrainingRunner

def main():
    try:
        # The job manager sends the config via stdin as the first line
        config = IPCClient.receive_config()
        
        # Initialize and start training
        runner = TrainingRunner(config)
        runner.start()
        
    except EOFError:
        print("Worker exiting: stdin closed (parent died?)", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Worker process failed to start: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
