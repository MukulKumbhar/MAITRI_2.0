#!/usr/bin/env python3
"""
🛰️ Project MAITRI 2.0 — Module Run Entry Point (`python -m maitri.run`)
"""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from run_maitri import main

if __name__ == "__main__":
    main()
