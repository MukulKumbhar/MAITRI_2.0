# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller Spec file for Project MAITRI 2.0
Builds a single standalone executable for air-gapped aerospace deployment.

Usage:
    pyinstaller maitri.spec
"""

import sys
import os
from pathlib import Path

block_cipher = None

ROOT_DIR = os.path.abspath(os.getcwd())

datas = [
    (os.path.join(ROOT_DIR, "frontend", "dist"), os.path.join("frontend", "dist")),
    (os.path.join(ROOT_DIR, "models"), "models"),
    (os.path.join(ROOT_DIR, "modules"), "modules"),
    (os.path.join(ROOT_DIR, "backend"), "backend"),
]

# Hidden imports required by FastAPI, Uvicorn, SQLite, and ML runtimes
hiddenimports = [
    "uvicorn",
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespans",
    "uvicorn.lifespans.on",
    "fastapi",
    "fastapi.staticfiles",
    "starlette",
    "starlette.routing",
    "pydantic",
    "sqlite3",
    "scipy",
    "scipy.signal",
    "scipy.stats",
    "numpy",
    "engineio.async_drivers.asgi",
    "websockets",
    "backend.main",
    "modules.vitals_module",
    "modules.fusion_module",
    "modules.alert_module",
    "modules.database_module",
    "modules.pvt_module",
    "modules.circadian_module",
    "modules.screener_module",
    "modules.medical_kb",
]

a = Analysis(
    ["run_maitri.py"],
    pathex=[ROOT_DIR],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib"],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name="maitri_cockpit",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
