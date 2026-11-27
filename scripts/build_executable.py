#!/usr/bin/env python3
"""
🛰️ Project MAITRI 2.0 — PyInstaller Standalone Packaging Script
Automates the build of the standalone single-binary MAITRI executable.

Steps:
  1. Verifies frontend build in frontend/dist.
  2. Runs PyInstaller with maitri.spec.
  3. Verifies standalone executable output in dist/maitri_cockpit.
"""

import os
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_SPEC_FILE = _ROOT / "maitri.spec"
_DIST_DIR = _ROOT / "dist"
_FRONTEND_DIST = _ROOT / "frontend" / "dist"


def main() -> int:
    print("=" * 65)
    print("🛰️  MAITRI 2.0 — PyInstaller Standalone Packaging")
    print("=" * 65)

    # 1. Check frontend build
    if not (_FRONTEND_DIST / "index.html").exists():
        print("📦 Frontend not built. Compiling React bundle...")
        res = subprocess.run(["npm", "run", "build"], cwd=str(_ROOT / "frontend"))
        if res.returncode != 0:
            print("❌ Frontend build failed.")
            return 1
        print("✅ Frontend build completed.")
    else:
        print("✅ Found existing frontend build in frontend/dist.")

    # 2. Check PyInstaller availability
    try:
        import PyInstaller
        print(f"✅ PyInstaller is available (version: {PyInstaller.__version__})")
    except ImportError:
        print("⚠️  PyInstaller is not installed in current Python environment.")
        print("💡 Install it via: pip install pyinstaller")
        print(f"   Spec file is ready at: {_SPEC_FILE}")
        return 0

    # 3. Run PyInstaller
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--clean",
        "--noconfirm",
        str(_SPEC_FILE),
    ]
    print(f"🚀 Executing: {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=str(_ROOT))
    if res.returncode != 0:
        print(f"❌ PyInstaller packaging failed with code {res.returncode}")
        return res.returncode

    exe_path = _DIST_DIR / "maitri_cockpit"
    if exe_path.exists():
        size_mb = exe_path.stat().st_size / (1024 * 1024)
        print(f"🎉 Standalone binary built successfully: {exe_path} ({size_mb:.1f} MB)")
    else:
        print(f"📦 Dist output generated in: {_DIST_DIR}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
