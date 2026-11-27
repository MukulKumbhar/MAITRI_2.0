"""
Test Suite: Air-Gap Compliance & Packaging Verification
Validates the strict zero-cloud offline requirements, packaging specs, and entrypoints
from MAITRI_2.0_STEP0_SPECIFICATION.md.
"""

import ast
import os
import re
import sys
from pathlib import Path
import pytest

_ROOT = Path(__file__).resolve().parent.parent


class TestAirGapCompliance:
    """Verifies that MAITRI 2.0 has zero external cloud dependencies or CDN references."""

    def test_dist_index_html_has_no_external_urls(self):
        """frontend/dist/index.html must not load external scripts, styles, or fonts."""
        dist_index = _ROOT / "frontend" / "dist" / "index.html"
        assert dist_index.exists(), "frontend/dist/index.html must exist (run npm run build)"

        content = dist_index.read_text(encoding="utf-8")
        # Find all http:// and https:// links
        urls = re.findall(r'https?://[^\s"\'<>]+', content)
        # Filter out XML namespaces like http://www.w3.org/2000/svg
        external_requests = [u for u in urls if not u.startswith("http://www.w3.org/")]
        assert len(external_requests) == 0, f"Found external URLs in dist/index.html: {external_requests}"

    def test_dist_has_no_google_fonts(self):
        """All fonts must be self-hosted, zero requests to fonts.googleapis.com."""
        dist_dir = _ROOT / "frontend" / "dist"
        for ext in [".html", ".css", ".js"]:
            for f in dist_dir.rglob(f"*{ext}"):
                text = f.read_text(encoding="utf-8", errors="ignore")
                assert "fonts.googleapis.com" not in text, f"Found Google Fonts reference in {f}"
                assert "fonts.gstatic.com" not in text, f"Found Google Fonts reference in {f}"

    def test_local_wasm_and_models_present(self):
        """MediaPipe tasks and offline models must exist locally."""
        face_task = _ROOT / "models" / "face_landmarker.task"
        assert face_task.exists(), "models/face_landmarker.task must be present locally"

        # Check frontend/dist face_landmarker copy
        dist_task = _ROOT / "frontend" / "dist" / "face_landmarker.task"
        assert dist_task.exists(), "frontend/dist/face_landmarker.task must be bundled locally"


class TestPackagingAndEntrypoints:
    """Verifies entry points and packaging configuration from Section 2.6 of spec."""

    def test_server_py_entrypoint_exists(self):
        """server.py must exist as a valid root runner."""
        server_py = _ROOT / "server.py"
        assert server_py.exists(), "server.py must exist in root"
        # Validate syntax
        tree = ast.parse(server_py.read_text())
        assert tree is not None

    def test_maitri_run_module_entrypoint_exists(self):
        """python -m maitri.run must be supported via maitri/run.py."""
        maitri_init = _ROOT / "maitri" / "__init__.py"
        maitri_run = _ROOT / "maitri" / "run.py"
        assert maitri_init.exists(), "maitri/__init__.py must exist"
        assert maitri_run.exists(), "maitri/run.py must exist"
        tree = ast.parse(maitri_run.read_text())
        assert tree is not None

    def test_pyinstaller_spec_validity(self):
        """maitri.spec must exist, be valid Python, and reference existing data directories."""
        spec_path = _ROOT / "maitri.spec"
        assert spec_path.exists(), "maitri.spec must exist for PyInstaller builds"

        spec_content = spec_path.read_text()
        tree = ast.parse(spec_content)
        assert tree is not None

        # Verify bundled directories exist
        assert (_ROOT / "frontend" / "dist").exists()
        assert (_ROOT / "models").exists()
        assert (_ROOT / "modules").exists()
        assert (_ROOT / "backend").exists()

    def test_meipass_resolution_in_backend(self):
        """_MEIPASS resolution must be supported in state and main."""
        main_py = (_ROOT / "backend" / "main.py").read_text()
        state_py = (_ROOT / "backend" / "state.py").read_text()
        assert "_MEIPASS" in main_py, "backend/main.py must support sys._MEIPASS"
        assert "_MEIPASS" in state_py, "backend/state.py must support sys._MEIPASS"


class TestUIParityComponents:
    """Verifies the 6 design system components from Section 3.4 of the spec."""

    def test_ui_components_exist(self):
        """All 6 UI components in components/ui/ must exist."""
        ui_dir = _ROOT / "frontend" / "src" / "components" / "ui"
        assert ui_dir.exists(), "frontend/src/components/ui must exist"

        expected_files = [
            "glass-panel.tsx",
            "number-ticker.tsx",
            "radial-gauge.tsx",
            "space-background.tsx",
            "vision-reticle.tsx",
            "telemetry-chart.tsx",
            "index.ts",
        ]
        for fname in expected_files:
            p = ui_dir / fname
            assert p.exists(), f"Missing UI component: {fname}"
            assert p.stat().st_size > 50, f"Component {fname} appears empty"
