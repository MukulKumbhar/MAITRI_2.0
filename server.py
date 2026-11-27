#!/usr/bin/env python3
"""
🛰️ Project MAITRI 2.0 — FastAPI Server Entry Point
Offline Astronaut Telemetry & Real-Time Intelligence

Usage:
    ./venv311/bin/python server.py [--port 8000] [--host 0.0.0.0] [--no-browser]
"""

import sys
from pathlib import Path

# Ensure root directory is on sys.path
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from run_maitri import main

if __name__ == "__main__":
    main()
