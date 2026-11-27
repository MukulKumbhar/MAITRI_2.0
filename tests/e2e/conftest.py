"""
Pytest fixtures and opaque-box helpers for MAITRI 2.0 E2E testing (`tests/e2e/`).

All server subprocesses run with `MAITRI_DB_PATH` isolated inside pytest `tmp_path`
and NEVER invoke `/api/clinical/bist/*` (whose AppState.get_db_path() hardcodes root
`maitri_logs.db`).
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import os
import socket
import struct
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple, TypeVar

import httpx
import numpy as np
import pytest
import websockets
from PIL import Image
from scipy.signal import resample

from tests.e2e.marionette_helper import MarionetteSession

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
TEST_FACE_PATH = PROJECT_ROOT / "tests" / "test_face.jpg"
PIPER_ONNX = PROJECT_ROOT / "models" / "piper_voice" / "en_US-lessac-medium.onnx"
PIPER_JSON = PROJECT_ROOT / "models" / "piper_voice" / "en_US-lessac-medium.onnx.json"
DIST_INDEX = PROJECT_ROOT / "frontend" / "dist" / "index.html"

T = TypeVar("T")


def pytest_configure(config: pytest.Config) -> None:
    """Register E2E markers locally without mutating root pytest.ini."""
    config.addinivalue_line(
        "markers",
        "foundational: baseline E2E tests using contracts already present on HEAD",
    )
    config.addinivalue_line(
        "markers",
        "slow_llm: tests that load real Phi-3 Mini GGUF via /api/psych/init (~10-40s)",
    )
    config.addinivalue_line(
        "markers",
        "requires_m1: tests gated on M1 frontend auto-startup & 24/7 sensor pipeline",
    )
    config.addinivalue_line(
        "markers",
        "requires_m2: tests gated on M2 backend health-aware Psych AI, neutral persona & anti-echo gate",
    )
    config.addinivalue_line(
        "markers",
        "requires_m3: tests gated on M3 frontend PsychContext continuity, neutral greeting & playback echo gate",
    )


def find_free_port() -> int:
    """Allocate an ephemeral localhost TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def ws_url(base_url: str, path: str) -> str:
    """Convert http://127.0.0.1:<port> + /ws/... into ws:// URL."""
    suffix = path if path.startswith("/") else f"/{path}"
    if base_url.startswith("https://"):
        return "wss://" + base_url[len("https://") :] + suffix
    if base_url.startswith("http://"):
        return "ws://" + base_url[len("http://") :] + suffix
    return f"ws://{base_url}{suffix}"


def wait_for_health(base_url: str, timeout: float = 45.0) -> Dict[str, Any]:
    """Poll GET /api/health until status == 'ok' or raise TimeoutError."""
    deadline = time.monotonic() + timeout
    last_err: Any = None
    url = f"{base_url.rstrip('/')}/api/health"
    while time.monotonic() < deadline:
        try:
            resp = httpx.get(url, timeout=2.0)
            if resp.status_code == 200:
                data = resp.json()
                if data.get("status") == "ok":
                    return data
                last_err = data
        except Exception as exc:
            last_err = exc
        time.sleep(0.2)
    raise TimeoutError(f"Server at {url} failed health check within {timeout}s: {last_err}")


def wait_until(
    predicate: Callable[[], T],
    timeout: float = 10.0,
    interval: float = 0.1,
    desc: str = "condition",
) -> T:
    """Poll predicate() until truthy or raise AssertionError."""
    deadline = time.monotonic() + timeout
    last_exc: Optional[Exception] = None
    while time.monotonic() < deadline:
        try:
            res = predicate()
            if res:
                return res
        except Exception as exc:
            last_exc = exc
        time.sleep(interval)
    raise AssertionError(f"Timed out after {timeout:.1f}s waiting for {desc} (last_exc={last_exc!r})")


def assert_dist_fresh() -> Path:
    """Verify frontend/dist/index.html is built and present for SPA E2E tests."""
    if not DIST_INDEX.is_file():
        raise AssertionError(f"Built frontend bundle missing: {DIST_INDEX}")
    return DIST_INDEX


def _root_db_snapshot() -> Optional[Tuple[int, int]]:
    root_db = PROJECT_ROOT / "maitri_logs.db"
    if not root_db.exists():
        return None
    st = root_db.stat()
    return (st.st_mtime_ns, st.st_size)


def _spawn_uvicorn(
    tmp_path: Path, db_name: str = "e2e.db"
) -> Generator[str, None, None]:
    """Start isolated uvicorn backend.main:app subprocess and verify DB isolation on teardown."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / db_name
    port = find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    before_root_db = _root_db_snapshot()

    env = os.environ.copy()
    env["MAITRI_DB_PATH"] = str(db_path)
    env["CI"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "backend.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--log-level",
        "warning",
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    try:
        try:
            wait_for_health(base_url, timeout=45.0)
        except Exception:
            out = ""
            if proc.poll() is not None and proc.stdout is not None:
                out = proc.stdout.read().decode("utf-8", errors="replace")[-1500:]
            raise RuntimeError(f"uvicorn failed to start on {base_url}. Output:\n{out}")
        yield base_url
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except Exception:
                pass

        after_root_db = _root_db_snapshot()
        assert db_path.exists(), f"Isolated MAITRI_DB_PATH was not initialized at {db_path}"
        assert after_root_db == before_root_db, (
            f"Root maitri_logs.db was unexpectedly modified by E2E server! "
            f"before={before_root_db}, after={after_root_db}"
        )


@pytest.fixture(scope="module")
def live_server(tmp_path_factory: pytest.TempPathFactory) -> Generator[str, None, None]:
    """Module-scoped uvicorn server (fast standby + Vosk + Piper + ONNX face)."""
    srv_dir = tmp_path_factory.mktemp("live_server")
    yield from _spawn_uvicorn(srv_dir, db_name="live_e2e.db")


@pytest.fixture(scope="function")
def fresh_server(tmp_path: Path) -> Generator[str, None, None]:
    """Function-scoped uvicorn server for cold-boot / DB-count / hash-chain isolation."""
    srv_dir = tmp_path / "fresh_server"
    yield from _spawn_uvicorn(srv_dir, db_name="fresh_e2e.db")


@pytest.fixture(scope="module")
def heavy_llm_server(tmp_path_factory: pytest.TempPathFactory) -> Generator[str, None, None]:
    """Module-scoped uvicorn server with real Phi-3 Mini GGUF + Whisper + Piper initialized."""
    srv_dir = tmp_path_factory.mktemp("heavy_llm_server")
    for base_url in _spawn_uvicorn(srv_dir, db_name="heavy_llm_e2e.db"):
        resp = httpx.post(f"{base_url}/api/psych/init", json={}, timeout=120.0)
        assert resp.status_code == 200, f"/api/psych/init failed: {resp.status_code} {resp.text}"
        data = resp.json()
        assert data.get("is_loaded") is True, f"Phase2 engine did not load: {data}"
        yield base_url


def reset_cockpit_state(base_url: str) -> None:
    """Restore nominal cockpit vitals, cabin environment, alarms, watchdog, and settings."""
    # Reset sensor mode & scenario
    httpx.post(f"{base_url}/api/clinical/sensors/mode", json={"mode": "manual"}, timeout=5.0)
    httpx.post(
        f"{base_url}/api/clinical/sensors/scenario",
        json={"scenario": "nominal_flight", "replay_speed": 1.0},
        timeout=5.0,
    )
    # Reset vitals via /ws/telemetry
    async def _reset_ws() -> None:
        async with websockets.connect(ws_url(base_url, "/ws/telemetry"), open_timeout=5.0) as ws:
            await ws.send(
                json.dumps(
                    {
                        "action": "update_vitals",
                        "heart_rate": 75.0,
                        "temperature": 36.6,
                        "spo2": 98.0,
                        "respiratory_rate": 14.0,
                        "rmssd": 42.0,
                        "sdnn": 55.0,
                        "baevsky_index": 95.0,
                    }
                )
            )
            await ws.send(
                json.dumps(
                    {
                        "action": "update_settings",
                        "manual_override": False,
                        "manual_face_ratio": 0.6,
                        "auto_log_enabled": False,
                        "mic_gain": 1.0,
                        "silence_threshold": 0.03,
                    }
                )
            )
            # Wait for 1 telemetry frame reflecting nominal vitals
            for _ in range(15):
                raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
                msg = json.loads(raw)
                if msg.get("vitals", {}).get("heart_rate") == 75.0:
                    break

    asyncio.run(_reset_ws())

    # Reset cabin environment
    httpx.post(
        f"{base_url}/api/clinical/environment",
        json={
            "cabin_co2": 3.0,
            "cabin_o2": 20.9,
            "cabin_pressure": 101.3,
            "cabin_temp": 22.0,
            "cabin_noise": 58.0,
        },
        timeout=5.0,
    )
    # Acknowledge watchdog
    httpx.post(f"{base_url}/api/watchdog/ack", json={}, timeout=5.0)
    # Resolve all active alarms
    alarms_resp = httpx.get(f"{base_url}/api/clinical/alarms", timeout=5.0)
    if alarms_resp.status_code == 200:
        for alarm in alarms_resp.json().get("active", []):
            code = alarm.get("code") or alarm.get("alarm_id")
            if code:
                httpx.post(
                    f"{base_url}/api/clinical/alarms/resolve",
                    json={"code_or_id": code},
                    timeout=5.0,
                )
    # Reset settings via REST
    httpx.post(
        f"{base_url}/api/settings",
        json={
            "mic_gain": 1.0,
            "silence_threshold": 0.03,
            "manual_override": False,
            "manual_face_ratio": 0.6,
            "auto_log_enabled": False,
        },
        timeout=5.0,
    )


@pytest.fixture(scope="function")
def clean_cockpit(live_server: str) -> Generator[str, None, None]:
    """Reset shared module-scoped live_server state before and after each test."""
    reset_cockpit_state(live_server)
    yield live_server
    reset_cockpit_state(live_server)


# ── Audio & Visual Stimulus Helpers ───────────────────────────────────────────


@pytest.fixture(scope="session")
def synth_pcm16() -> Callable[..., bytes]:
    """
    Session-scoped Piper TTS synthesizer returning 16 kHz mono int16 PCM bytes
    suitable for streaming directly to /ws/audio.
    """
    from piper import PiperVoice

    assert PIPER_ONNX.is_file(), f"Missing Piper model: {PIPER_ONNX}"
    assert PIPER_JSON.is_file(), f"Missing Piper config: {PIPER_JSON}"
    voice = PiperVoice.load(str(PIPER_ONNX), str(PIPER_JSON), use_cuda=False)
    native_sr = int(voice.config.sample_rate)

    def _synth(
        text: str,
        trailing_silence_ms: int = 600,
        gain: float = 1.0,
    ) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            voice.synthesize_wav(text, wf)
        buf.seek(0)
        with wave.open(buf, "rb") as wf:
            raw = wf.readframes(wf.getnframes())
            sr = wf.getframerate() or native_sr

        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
        if sr != 16000 and arr.size > 0:
            target_len = max(1, int(round(arr.size * 16000.0 / float(sr))))
            arr = resample(arr, target_len)
        if gain != 1.0:
            arr = arr * float(gain)
        arr = np.clip(np.round(arr), -32768, 32767).astype(np.int16)
        pcm = arr.tobytes()
        if trailing_silence_ms > 0:
            silence_samples = int(16000 * trailing_silence_ms / 1000)
            pcm += b"\x00\x00" * silence_samples
        return pcm

    return _synth


def make_sine_pcm16(
    duration_ms: int = 800,
    amplitude: float = 0.005,
    freq_hz: float = 440.0,
    sample_rate: int = 16000,
) -> bytes:
    """Generate deterministic 16 kHz mono int16 sine wave PCM bytes at a given amplitude."""
    n_samples = int(sample_rate * duration_ms / 1000)
    samples = [
        max(
            -32768,
            min(
                32767,
                int(round(amplitude * 32767.0 * math.sin(2.0 * math.pi * freq_hz * i / sample_rate))),
            ),
        )
        for i in range(n_samples)
    ]
    return struct.pack(f"<{n_samples}h", *samples)


def wav_duration_from_b64(audio_b64: str) -> Tuple[int, float]:
    """Decode base64 WAV and return (sample_rate, duration_sec)."""
    raw = base64.b64decode(audio_b64)
    assert raw[:4] == b"RIFF", f"Expected RIFF WAV header, got {raw[:12]!r}"
    with wave.open(io.BytesIO(raw), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        assert sr > 0 and n_frames > 0, f"Invalid WAV metadata: sr={sr}, frames={n_frames}"
        return sr, float(n_frames) / float(sr)


async def stream_pcm_over_ws(
    ws: Any,
    pcm_bytes: bytes,
    chunk_bytes: int = 3200,
    delay_s: float = 0.02,
    drain_timeout_s: float = 2.0,
    stop_on_final: bool = True,
) -> List[Dict[str, Any]]:
    """
    Stream 16 kHz mono int16 PCM bytes over an open /ws/audio WebSocket
    and collect all server JSON events emitted during/after streaming.
    """
    events: List[Dict[str, Any]] = []

    async def _drain(wait_s: float) -> None:
        while True:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=wait_s)
            except asyncio.TimeoutError:
                break
            if isinstance(raw, str):
                try:
                    ev = json.loads(raw)
                    events.append(ev)
                except json.JSONDecodeError:
                    pass

    for off in range(0, len(pcm_bytes), chunk_bytes):
        await ws.send(pcm_bytes[off : off + chunk_bytes])
        if delay_s > 0:
            await asyncio.sleep(delay_s)
        await _drain(0.002)

    deadline = time.monotonic() + drain_timeout_s
    while time.monotonic() < deadline:
        rem = max(0.05, min(0.25, deadline - time.monotonic()))
        try:
            raw = await asyncio.wait_for(ws.recv(), timeout=rem)
            if isinstance(raw, str):
                ev = json.loads(raw)
                events.append(ev)
                if stop_on_final and ev.get("type") == "asr_final_transcript":
                    # Drain briefly for follow-up voice_action_dispatched / tts_audio_response
                    await _drain(0.35)
                    break
        except asyncio.TimeoutError:
            if stop_on_final and any(e.get("type") == "asr_final_transcript" for e in events):
                break
            if not stop_on_final:
                continue

    return events


@pytest.fixture(scope="session")
def stream_pcm_ws() -> Callable[..., Any]:
    """Fixture exposing async stream_pcm_over_ws helper."""
    return stream_pcm_over_ws


@pytest.fixture(scope="session")
def face_jpeg_bytes() -> bytes:
    """Real human face JPEG fixture for /ws/video-crop EfficientNet ONNX inference."""
    assert TEST_FACE_PATH.is_file(), f"Missing face image fixture: {TEST_FACE_PATH}"
    return TEST_FACE_PATH.read_bytes()


def build_synthetic_jpeg(
    rgb: Tuple[int, int, int] = (0, 0, 0),
    size: Tuple[int, int] = (224, 224),
) -> bytes:
    """Create a valid in-memory JPEG image of solid RGB color."""
    img = Image.new("RGB", size, color=rgb)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


@pytest.fixture(scope="session")
def make_synthetic_jpeg() -> Callable[..., bytes]:
    """Fixture exposing build_synthetic_jpeg helper."""
    return build_synthetic_jpeg


# ── Headless Firefox Marionette Fixtures ──────────────────────────────────────


@pytest.fixture(scope="function")
def launch_firefox(tmp_path: Path) -> Callable[..., MarionetteSession]:
    """Factory fixture to launch an isolated MarionetteSession against any base_url."""
    def _launch(
        base_url: str,
        allow_media: bool = True,
        start_path: Optional[str] = "/#overview",
    ) -> MarionetteSession:
        assert_dist_fresh()
        return MarionetteSession(
            base_url=base_url,
            tmp_path=tmp_path,
            allow_media=allow_media,
            start_path=start_path,
        )

    return _launch


@pytest.fixture(scope="function")
def firefox_allowed(
    clean_cockpit: str, tmp_path: Path
) -> Generator[MarionetteSession, None, None]:
    """Headless Firefox with fake camera/mic enabled and permissions granted."""
    assert_dist_fresh()
    with MarionetteSession(
        base_url=clean_cockpit,
        tmp_path=tmp_path,
        allow_media=True,
        start_path="/#overview",
    ) as browser:
        browser.install_error_probes()
        yield browser


@pytest.fixture(scope="function")
def firefox_denied(
    clean_cockpit: str, tmp_path: Path
) -> Generator[MarionetteSession, None, None]:
    """Headless Firefox with camera and microphone permissions explicitly denied."""
    assert_dist_fresh()
    with MarionetteSession(
        base_url=clean_cockpit,
        tmp_path=tmp_path,
        allow_media=False,
        start_path="/#overview",
    ) as browser:
        browser.install_error_probes()
        yield browser
