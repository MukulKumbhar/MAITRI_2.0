"""
Tier 1: Category-Partition Functional E2E Tests (36 tests: 6 per R1–R6).

All tests run against real `uvicorn backend.main:app` with isolated `MAITRI_DB_PATH`,
real offline models (Piper, Vosk, EfficientNet ONNX, Phi-3 GGUF), and real headless
Mozilla Firefox (`--headless --marionette`).
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any, Dict, List

import httpx
import pytest
import websockets

from tests.e2e.conftest import (
    PROJECT_ROOT,
    stream_pcm_over_ws,
    wait_until,
    wav_duration_from_b64,
    ws_url,
)
from tests.e2e.marionette_helper import MarionetteSession

RANK_SURNAME_FORBIDDEN = ("sharma", "cdr", "commander")


def _assert_no_rank_surname(text: str) -> None:
    lowered = text.lower()
    for token in RANK_SURNAME_FORBIDDEN:
        assert not re.search(rf"\b{re.escape(token)}\b", lowered), (
            f"Forbidden rank/surname token '{token}' found in: {text!r}"
        )


def _header_cam_text(browser: MarionetteSession) -> str:
    el = browser.find_element("css selector", "[data-testid='header-camera-btn']")
    return browser.get_text(el).strip()


def _header_mic_text(browser: MarionetteSession) -> str:
    el = browser.find_element("css selector", "[data-testid='header-mic-btn']")
    return browser.get_text(el).strip()


def _install_ws_wiretap(browser: MarionetteSession) -> None:
    """Install a passive, non-mutating WebSocket.send observer in the page."""
    browser.exec_js(
        """
        if (!window.__e2e_ws_sent) {
            window.__e2e_ws_sent = [];
            const origSend = WebSocket.prototype.send;
            WebSocket.prototype.send = function(data) {
                if (typeof data === 'string') {
                    window.__e2e_ws_sent.push(data);
                }
                return origSend.apply(this, arguments);
            };
        }
        """
    )


# ═════════════════════════════════════════════════════════════════════════════
# R1 — Automatic Camera & Microphone Startup (6 tests)
# ═════════════════════════════════════════════════════════════════════════════


@pytest.mark.foundational
def test_t1_r1_01_spa_and_health_readiness(live_server: str) -> None:
    """GET / serves SPA HTML, dist assets return 200, and /api/health reports models ready."""
    root_resp = httpx.get(f"{live_server}/", timeout=5.0)
    assert root_resp.status_code == 200
    assert "MAITRI" in root_resp.text

    for asset_path in ("/audio-processor.js", "/face_landmarker.task"):
        r = httpx.get(f"{live_server}{asset_path}", timeout=5.0)
        assert r.status_code == 200, f"Asset {asset_path} returned {r.status_code}"

    # Verify bundled script/style assets referenced by index.html return 200
    asset_urls = re.findall(r'(?:src|href)="(/assets/[^"]+)"', root_resp.text)
    assert asset_urls, "Expected /assets/* references in SPA index.html"
    for url_path in asset_urls:
        r = httpx.get(f"{live_server}{url_path}", timeout=5.0)
        assert r.status_code == 200, f"Built bundle asset {url_path} returned {r.status_code}"

    health = httpx.get(f"{live_server}/api/health", timeout=5.0).json()
    assert health["status"] == "ok"
    assert health["models_loaded"]["vosk_asr"] is True
    assert health["models_loaded"]["face_onnx"] is True


@pytest.mark.requires_m1
def test_t1_r1_02_auto_camera_and_mic_startup_on_overview(
    firefox_allowed: MarionetteSession,
) -> None:
    """Cold boot on /#overview immediately starts camera & mic capture without clicking Sensors."""
    firefox_allowed.wait_until(
        lambda: "CAM ON" in _header_cam_text(firefox_allowed),
        timeout_s=10.0,
        desc="Header CAM ON after cold boot",
    )
    firefox_allowed.wait_until(
        lambda: _header_mic_text(firefox_allowed) in ("MIC ON", "TAP AUDIO"),
        timeout_s=10.0,
        desc="Header MIC ON or TAP AUDIO (armed) after cold boot",
    )
    assert firefox_allowed.current_hash() == "#overview"
    assert firefox_allowed.get_errors() == []


@pytest.mark.requires_m1
def test_t1_r1_03_auto_startup_on_deep_link_medical(
    clean_cockpit: str, launch_firefox: Any
) -> None:
    """Cold boot directly on #medical still initiates camera and mic at root shell startup."""
    with launch_firefox(clean_cockpit, allow_media=True, start_path="/#medical") as browser:
        browser.install_error_probes()
        browser.wait_until(
            lambda: "CAM ON" in _header_cam_text(browser),
            timeout_s=10.0,
            desc="Header CAM ON on #medical cold boot",
        )
        browser.wait_until(
            lambda: _header_mic_text(browser) in ("MIC ON", "TAP AUDIO"),
            timeout_s=10.0,
            desc="Header mic armed on #medical cold boot",
        )
        assert browser.current_hash() == "#medical"
        assert browser.get_errors() == []


@pytest.mark.requires_m1
def test_t1_r1_04_gesture_resume_non_blocking_on_trusted_click(
    firefox_allowed: MarionetteSession,
) -> None:
    """Trusted user click (tab switch / mic button) runs gesture resume cleanly without blocking."""
    firefox_allowed.wait_until(
        lambda: "CAM ON" in _header_cam_text(firefox_allowed),
        timeout_s=10.0,
        desc="initial CAM ON",
    )
    mic_btn = firefox_allowed.find_element("css selector", "[data-testid='header-mic-btn']")
    firefox_allowed.click(mic_btn)
    firefox_allowed.click_tab("Cardio")
    firefox_allowed.wait_until(
        lambda: firefox_allowed.current_hash() == "#cardio",
        timeout_s=5.0,
        desc="navigation to #cardio after click",
    )
    assert "CAM ON" in _header_cam_text(firefox_allowed)
    assert firefox_allowed.get_errors() == []


@pytest.mark.requires_m1
def test_t1_r1_05_permission_denied_graceful_fallback(
    firefox_denied: MarionetteSession,
) -> None:
    """Denied camera/mic permissions display non-blocking status banner and retry buttons without crashing."""
    firefox_denied.wait_until(
        lambda: "CAM DENIED" in _header_cam_text(firefox_denied)
        and "MIC DENIED" in _header_mic_text(firefox_denied),
        timeout_s=10.0,
        desc="CAM DENIED and MIC DENIED indicators",
    )
    banner = firefox_denied.find_element("css selector", "[data-testid='sensor-alert-banner']")
    banner_txt = firefox_denied.get_text(banner)
    assert "Camera permission denied" in banner_txt
    assert "Microphone permission denied" in banner_txt

    retry_cam = firefox_denied.find_element("xpath", "//button[contains(., 'Retry Camera')]")
    firefox_denied.click(retry_cam)
    assert firefox_denied.get_errors() == []


@pytest.mark.foundational
def test_t1_r1_06_ws_audio_and_video_crop_ready_handshake(clean_cockpit: str) -> None:
    """Connecting /ws/audio and /ws/video-crop immediately yields ready handshakes."""
    async def _run() -> None:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws_a:
            ready_a = json.loads(await asyncio.wait_for(ws_a.recv(), timeout=5.0))
            assert ready_a["type"] == "audio_ws_ready"
            assert ready_a["phase1_vad"] is True
            assert ready_a["vosk_ready"] is True

        async with websockets.connect(ws_url(clean_cockpit, "/ws/video-crop")) as ws_v:
            ready_v = json.loads(await asyncio.wait_for(ws_v.recv(), timeout=5.0))
            assert ready_v["type"] == "video_crop_ws_ready"
            assert ready_v["face_model_ready"] is True

    asyncio.run(_run())


# ═════════════════════════════════════════════════════════════════════════════
# R2 — Continuous 24/7 Sensor Pipeline Across Tabs (6 tests)
# ═════════════════════════════════════════════════════════════════════════════


@pytest.mark.requires_m1
def test_t1_r2_01_camera_and_mic_stay_active_across_all_tabs(
    firefox_allowed: MarionetteSession,
) -> None:
    """Camera & mic remain active across every cockpit tab transition."""
    firefox_allowed.wait_until(
        lambda: "CAM ON" in _header_cam_text(firefox_allowed),
        timeout_s=10.0,
        desc="initial CAM ON",
    )
    tabs = ["Sensors", "Overview", "Cardio", "Neuro", "Cabin", "Medical", "Logs", "DTN", "Psych", "Sensors"]
    for label in tabs:
        firefox_allowed.click_tab(label)
        assert "CAM ON" in _header_cam_text(firefox_allowed), f"Camera dropped on tab {label}"
        assert _header_mic_text(firefox_allowed) in ("MIC ON", "TAP AUDIO"), (
            f"Mic status unexpected on tab {label}"
        )

    # On Sensors tab, preview badge must be ACTIVE and Stop Camera visible
    firefox_allowed.wait_until(
        lambda: "ACTIVE" in firefox_allowed.main_text(),
        timeout_s=5.0,
        desc="Sensors ACTIVE badge",
    )
    stop_btns = firefox_allowed.find_elements("css selector", "[data-testid='live-stop-camera-btn']")
    assert len(stop_btns) == 1
    assert firefox_allowed.get_errors() == []


@pytest.mark.foundational
def test_t1_r2_02_off_sensors_vision_and_eye_propagate_to_overview(
    firefox_allowed: MarionetteSession, clean_cockpit: str, face_jpeg_bytes: bytes
) -> None:
    """Face crop + eye metrics pushed while on Overview propagate to live Overview DOM."""
    assert firefox_allowed.current_hash() == "#overview"

    async def _push_vision() -> Dict[str, Any]:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/video-crop")) as ws:
            await ws.recv()  # video_crop_ws_ready
            await ws.send(
                json.dumps(
                    {
                        "type": "eye_metrics",
                        "ear": 0.21,
                        "blink_rate": 24.0,
                        "fatigue_label": "Drowsy",
                        "fatigue_strain": 0.65,
                        "eye_available": True,
                    }
                )
            )
            await ws.send(face_jpeg_bytes)
            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
            return msg

    res = asyncio.run(_push_vision())
    assert res.get("face_inference_result") is True
    assert "emotion" in res

    firefox_allowed.wait_until(
        lambda: "Drowsy" in firefox_allowed.main_text() and "0.21" in firefox_allowed.main_text(),
        timeout_s=5.0,
        desc="OverviewTab updating with Drowsy and EAR 0.21",
    )


@pytest.mark.foundational
def test_t1_r2_03_off_sensors_voice_asr_propagates_while_on_neuro(
    firefox_allowed: MarionetteSession, clean_cockpit: str, synth_pcm16: Any
) -> None:
    """Streaming Piper audio over /ws/audio while browser is on Neuro tab propagates VAD & ASR."""
    firefox_allowed.click_tab("Neuro")
    firefox_allowed.wait_until(
        lambda: firefox_allowed.current_hash() == "#neuro",
        timeout_s=5.0,
        desc="#neuro route active",
    )

    pcm = synth_pcm16("show vitals", trailing_silence_ms=700)

    async def _stream() -> List[Dict[str, Any]]:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws:
            await ws.recv()  # audio_ws_ready
            return await stream_pcm_over_ws(ws, pcm)

    events = asyncio.run(_stream())
    types = [e.get("type") for e in events]
    assert "vad_speech_start" in types
    finals = [e for e in events if e.get("type") == "asr_final_transcript"]
    assert finals, f"Expected asr_final_transcript, got events={types}"


@pytest.mark.requires_m1
def test_t1_r2_04_returning_to_sensors_reattaches_preview_without_teardown(
    firefox_allowed: MarionetteSession,
) -> None:
    """Leaving and returning to Sensors preserves live MediaStream tracks without ending them."""
    firefox_allowed.click_tab("Sensors")
    firefox_allowed.wait_until(
        lambda: firefox_allowed.exec_js(
            """
            const v = document.querySelector('main video');
            if (!v || !v.srcObject) return false;
            const tracks = v.srcObject.getVideoTracks();
            return tracks.length > 0 && tracks[0].readyState === 'live';
            """
        ),
        timeout_s=8.0,
        desc="live video srcObject track on Sensors",
    )
    first_track_id = firefox_allowed.exec_js(
        "return document.querySelector('main video').srcObject.getVideoTracks()[0].id;"
    )

    firefox_allowed.click_tab("Cardio")
    firefox_allowed.wait_until(
        lambda: firefox_allowed.current_hash() == "#cardio",
        timeout_s=4.0,
        desc="#cardio active",
    )
    assert "CAM ON" in _header_cam_text(firefox_allowed)

    firefox_allowed.click_tab("Sensors")
    firefox_allowed.wait_until(
        lambda: firefox_allowed.exec_js(
            """
            const v = document.querySelector('main video');
            if (!v || !v.srcObject) return false;
            const tracks = v.srcObject.getVideoTracks();
            return tracks.length > 0 && tracks[0].readyState === 'live';
            """
        ),
        timeout_s=5.0,
        desc="re-attached live video srcObject track on Sensors",
    )
    second_track_id = firefox_allowed.exec_js(
        "return document.querySelector('main video').srcObject.getVideoTracks()[0].id;"
    )
    assert second_track_id == first_track_id, "MediaStream track was torn down and recreated across tabs"


@pytest.mark.foundational
def test_t1_r2_05_settings_persist_across_tabs_and_match_rest(
    firefox_allowed: MarionetteSession, clean_cockpit: str
) -> None:
    """Calibration settings persist across tab switches and match GET /api/settings."""
    r = httpx.post(
        f"{clean_cockpit}/api/settings",
        json={"mic_gain": 1.8, "silence_threshold": 0.045},
        timeout=5.0,
    )
    assert r.status_code == 200
    assert r.json()["updated"] == {"mic_gain": 1.8, "silence_threshold": 0.045}

    firefox_allowed.click_tab("Sensors")
    cal_btn = firefox_allowed.wait_until(
        lambda: firefox_allowed.find_element("xpath", "//main//button[contains(., 'Calibration')]"),
        timeout_s=5.0,
        desc="Calibration button on Sensors tab",
    )
    firefox_allowed.click(cal_btn)
    firefox_allowed.wait_until(
        lambda: "1.8x" in firefox_allowed.main_text() and "0.045" in firefox_allowed.main_text(),
        timeout_s=5.0,
        desc="1.8x and 0.045 synced in Sensors Calibration",
    )

    firefox_allowed.click_tab("Overview")
    firefox_allowed.click_tab("Sensors")
    firefox_allowed.wait_until(
        lambda: "1.8x" in firefox_allowed.main_text() and "0.045" in firefox_allowed.main_text(),
        timeout_s=5.0,
        desc="Calibration settings preserved after tab switch",
    )
    rest_settings = httpx.get(f"{clean_cockpit}/api/settings", timeout=5.0).json()
    assert rest_settings["mic_gain"] == pytest.approx(1.8)
    assert rest_settings["silence_threshold"] == pytest.approx(0.045)


@pytest.mark.foundational
def test_t1_r2_06_telemetry_10hz_continuous_under_concurrent_av_load(
    clean_cockpit: str, face_jpeg_bytes: bytes, synth_pcm16: Any
) -> None:
    """/ws/telemetry streams continuously (~10 Hz) while /ws/video-crop and /ws/audio ingest stimuli."""
    pcm = synth_pcm16("open logs", trailing_silence_ms=500)

    async def _run() -> int:
        frames = 0
        async with websockets.connect(ws_url(clean_cockpit, "/ws/telemetry")) as ws_t, \
                   websockets.connect(ws_url(clean_cockpit, "/ws/video-crop")) as ws_v, \
                   websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws_a:
            await ws_v.recv()
            await ws_a.recv()

            async def _count_telemetry() -> None:
                nonlocal frames
                deadline = time.monotonic() + 1.5
                while time.monotonic() < deadline:
                    raw = await asyncio.wait_for(ws_t.recv(), timeout=1.0)
                    msg = json.loads(raw)
                    if msg.get("type") == "telemetry_update":
                        frames += 1

            async def _push_av() -> None:
                for _ in range(3):
                    await ws_v.send(face_jpeg_bytes)
                    await asyncio.wait_for(ws_v.recv(), timeout=3.0)
                await stream_pcm_over_ws(ws_a, pcm, delay_s=0.015, drain_timeout_s=1.0)

            await asyncio.gather(_count_telemetry(), _push_av())
        return frames

    count = asyncio.run(_run())
    assert count >= 10, f"Expected >=10 telemetry frames in 1.5s, got {count}"


# ═════════════════════════════════════════════════════════════════════════════
# R3 — Health-Aware Psych AI Context & Speech Adaptation (6 tests)
# ═════════════════════════════════════════════════════════════════════════════


@pytest.mark.requires_m2
def test_t1_r3_01_live_vitals_spo2_co2_reflected_in_psych_health_context(
    clean_cockpit: str,
) -> None:
    """Elevated HR, low SpO2, high CO2, and IEC alarms populate Psych AI health_context & reply."""
    async def _set_vitals() -> None:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/telemetry")) as ws:
            await ws.send(
                json.dumps({"action": "update_vitals", "heart_rate": 135.0, "spo2": 89.0, "temperature": 38.2})
            )
            for _ in range(15):
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
                if msg.get("vitals", {}).get("heart_rate") == 135.0:
                    break

    httpx.post(f"{clean_cockpit}/api/clinical/environment", json={"cabin_co2": 7.5}, timeout=5.0)
    asyncio.run(_set_vitals())

    # Allow 10 Hz broadcast loop to evaluate IEC alarms for HR/SpO2/CO2
    wait_until(
        lambda: httpx.get(f"{clean_cockpit}/api/clinical/alarms", timeout=3.0).json()["summary"].get("high_count", 0) >= 2,
        timeout=5.0,
        desc="IEC HIGH alarms raised for HR/CO2",
    )

    resp = httpx.post(
        f"{clean_cockpit}/api/psych/chat",
        json={"query": "check my status", "channel": "text"},
        timeout=15.0,
    )
    assert resp.status_code == 200
    data = resp.json()
    hc = data.get("health_context", {})
    assert hc["vitals"]["heart_rate"] == pytest.approx(135.0)
    assert hc["vitals"]["spo2"] == pytest.approx(89.0)
    assert hc["cabin"]["co2_mmhg"] == pytest.approx(7.5)
    assert hc["alarms"]["high_count"] >= 2
    assert "135" in data["reply"]
    assert "7.5" in data["reply"]
    _assert_no_rank_surname(data["reply"])


@pytest.mark.slow_llm
@pytest.mark.requires_m2
def test_t1_r3_02_phi3_llm_discusses_live_health_and_co2_crisis(
    heavy_llm_server: str,
) -> None:
    """Real Phi-3 GGUF receives live HR=132 and CO2=7.8 and discusses them in its reply."""
    try:
        httpx.post(f"{heavy_llm_server}/api/clinical/environment", json={"cabin_co2": 7.8}, timeout=5.0)

        async def _set_hr() -> None:
            async with websockets.connect(ws_url(heavy_llm_server, "/ws/telemetry")) as ws:
                await ws.send(json.dumps({"action": "update_vitals", "heart_rate": 132.0, "spo2": 91.0}))
                for _ in range(15):
                    msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
                    if msg.get("vitals", {}).get("heart_rate") == 132.0:
                        break

        asyncio.run(_set_hr())

        resp = httpx.post(
            f"{heavy_llm_server}/api/psych/chat",
            json={"query": "Assess my current heart rate, oxygen, and cabin CO2 right now.", "channel": "text"},
            timeout=60.0,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data.get("engine_mode") == "phi3_live"
        hc = data.get("health_context", {})
        assert hc["vitals"]["heart_rate"] == pytest.approx(132.0)
        assert hc["cabin"]["co2_mmhg"] == pytest.approx(7.8)
        assert data.get("audio_base64")
        wav_duration_from_b64(data["audio_base64"])

        reply_low = data["reply"].lower()
        assert any(
            kw in reply_low for kw in ("132", "heart", "co2", "carbon", "7.8", "oxygen", "91", "cabin", "strain", "elevated")
        ), f"Phi-3 reply did not reference live health state: {data['reply']!r}"
        _assert_no_rank_surname(data["reply"])
    finally:
        httpx.post(f"{heavy_llm_server}/api/clinical/environment", json={"cabin_co2": 3.0}, timeout=5.0)


@pytest.mark.requires_m2
def test_t1_r3_03_tts_prosody_adapts_between_nominal_and_high_stress(
    clean_cockpit: str,
) -> None:
    """Speech adaptation switches from nominal (length_scale=1.0) to calm_slow (>1.0) under crisis."""
    r_nom = httpx.post(
        f"{clean_cockpit}/api/psych/chat",
        json={"query": "status check", "channel": "text"},
        timeout=15.0,
    ).json()
    pros_nom = r_nom["health_context"]["speech_adaptation"]
    assert pros_nom["pace"] == "nominal"
    assert pros_nom["length_scale"] == pytest.approx(1.0)
    assert r_nom.get("audio_base64")
    wav_duration_from_b64(r_nom["audio_base64"])

    # Trigger acute strain
    httpx.post(f"{clean_cockpit}/api/clinical/environment", json={"cabin_co2": 7.5}, timeout=5.0)

    async def _set_crisis() -> None:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/telemetry")) as ws:
            await ws.send(json.dumps({"action": "update_vitals", "heart_rate": 140.0, "spo2": 88.0}))
            for _ in range(15):
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
                if msg.get("vitals", {}).get("heart_rate") == 140.0:
                    break

    asyncio.run(_set_crisis())
    r_high = httpx.post(
        f"{clean_cockpit}/api/psych/chat",
        json={"query": "status check", "channel": "text"},
        timeout=15.0,
    ).json()
    pros_high = r_high["health_context"]["speech_adaptation"]
    assert pros_high["pace"] == "calm_slow"
    assert pros_high["length_scale"] > pros_nom["length_scale"]
    assert r_high.get("audio_base64")
    wav_duration_from_b64(r_high["audio_base64"])


@pytest.mark.requires_m2
def test_t1_r3_04_standby_psych_chat_returns_health_context_and_wav(
    clean_cockpit: str,
) -> None:
    """Standby mode (Phi-3 not loaded) returns health_context, live vitals reply, and valid WAV."""
    resp = httpx.post(
        f"{clean_cockpit}/api/psych/chat",
        json={"query": "how are things looking", "channel": "text"},
        timeout=15.0,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["engine_mode"] == "offline_standby"
    assert "health_context" in data
    assert "75" in data["reply"]
    assert data.get("audio_base64")
    wav_duration_from_b64(data["audio_base64"])


@pytest.mark.foundational
def test_t1_r3_05_psych_presets_return_valid_adaptive_chips(clean_cockpit: str) -> None:
    """GET /api/psych/presets returns 6 [label, prompt] chips reflecting mission/telemetry state."""
    resp = httpx.get(f"{clean_cockpit}/api/psych/presets", timeout=5.0)
    assert resp.status_code == 200
    presets = resp.json().get("presets", [])
    assert len(presets) == 6
    for pair in presets:
        assert isinstance(pair, list) and len(pair) == 2
        assert all(isinstance(s, str) and len(s.strip()) > 0 for s in pair)


@pytest.mark.requires_m3
def test_t1_r3_06_support_tab_renders_live_health_telemetry_pill(
    firefox_allowed: MarionetteSession, clean_cockpit: str
) -> None:
    """SupportTab displays live HR, SpO2, CO2, fatigue, stress, and affect in its context pill."""
    httpx.post(f"{clean_cockpit}/api/clinical/environment", json={"cabin_co2": 5.2}, timeout=5.0)

    async def _set_vitals() -> None:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/telemetry")) as ws:
            await ws.send(json.dumps({"action": "update_vitals", "heart_rate": 128.0, "spo2": 91.0}))
            for _ in range(15):
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
                if msg.get("vitals", {}).get("heart_rate") == 128.0:
                    break

    asyncio.run(_set_vitals())
    firefox_allowed.click_tab("Psych")
    firefox_allowed.wait_until(
        lambda: all(
            tok in firefox_allowed.main_text()
            for tok in ("128", "91", "5.2")
        ),
        timeout_s=8.0,
        desc="SupportTab live HR=128, SpO2=91, CO2=5.2 telemetry pill",
    )
    _assert_no_rank_surname(firefox_allowed.main_text())


# ═════════════════════════════════════════════════════════════════════════════
# R4 — Clean Neutral Psych Greeting (6 tests)
# ═════════════════════════════════════════════════════════════════════════════


@pytest.mark.requires_m3
def test_t1_r4_01_support_tab_initial_greeting_neutral_no_sharma_cdr(
    firefox_allowed: MarionetteSession,
) -> None:
    """Opening Psych tab shows neutral 'Hey buddy' greeting and zero Sharma/Cdr/Commander."""
    firefox_allowed.click_tab("Psych")
    firefox_allowed.wait_until(
        lambda: "buddy" in firefox_allowed.main_text().lower(),
        timeout_s=5.0,
        desc="neutral 'buddy' greeting in SupportTab",
    )
    txt = firefox_allowed.main_text()
    assert "namaste commander" not in txt.lower()
    _assert_no_rank_surname(txt)


@pytest.mark.requires_m2
def test_t1_r4_02_grounding_omitted_crew_defaults_to_buddy(clean_cockpit: str) -> None:
    """POST /api/psych/grounding with {} defaults to 'buddy' and returns {script, audio_base64}."""
    resp = httpx.post(f"{clean_cockpit}/api/psych/grounding", json={}, timeout=15.0)
    assert resp.status_code == 200
    data = resp.json()
    assert set(data.keys()) >= {"script", "audio_base64"}
    assert "buddy" in data["script"].lower()
    _assert_no_rank_surname(data["script"])
    assert data["audio_base64"]
    wav_duration_from_b64(data["audio_base64"])


@pytest.mark.foundational
def test_t1_r4_03_grounding_explicit_crew_preserves_schema(clean_cockpit: str) -> None:
    """POST /api/psych/grounding with explicit non-rank name preserves {script, audio_base64} schema."""
    resp = httpx.post(
        f"{clean_cockpit}/api/psych/grounding",
        json={"crew": "Alex", "stress": 55.0},
        timeout=15.0,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "script" in data and "audio_base64" in data
    assert "Alex" in data["script"]
    assert data["audio_base64"]
    wav_duration_from_b64(data["audio_base64"])


@pytest.mark.slow_llm
@pytest.mark.requires_m2
def test_t1_r4_04_phi3_initial_chat_greeting_neutral(heavy_llm_server: str) -> None:
    """Real Phi-3 initial chat reply greets neutrally without Sharma, Cdr, or Commander."""
    resp = httpx.post(
        f"{heavy_llm_server}/api/psych/chat",
        json={"query": "Hey buddy, how are you feeling today?", "channel": "text"},
        timeout=60.0,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data.get("engine_mode") == "phi3_live"
    _assert_no_rank_surname(data["reply"])


@pytest.mark.requires_m3
def test_t1_r4_05_support_tab_grounding_button_triggers_neutral_script(
    firefox_allowed: MarionetteSession, clean_cockpit: str
) -> None:
    """High-distress Grounding button in SupportTab emits neutral script without 'Cdr. A. Sharma'."""
    async def _set_distress() -> None:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/telemetry")) as ws:
            await ws.send(json.dumps({"action": "update_vitals", "heart_rate": 152.0, "spo2": 86.0}))
            for _ in range(15):
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
                if msg.get("vitals", {}).get("heart_rate") == 152.0:
                    break

    asyncio.run(_set_distress())
    firefox_allowed.click_tab("Psych")
    grounding_btn = firefox_allowed.wait_until(
        lambda: firefox_allowed.find_element(
            "xpath", "//main//button[contains(., 'Grounding') or contains(., '4-7-8')]"
        ),
        timeout_s=8.0,
        desc="4-7-8 Grounding button in SupportTab",
    )
    firefox_allowed.click(grounding_btn)
    firefox_allowed.wait_until(
        lambda: "Initiating 4-7-8 breathing protocol" in firefox_allowed.main_text(),
        timeout_s=10.0,
        desc="grounding protocol script rendered in chat DOM",
    )
    _assert_no_rank_surname(firefox_allowed.main_text())


@pytest.mark.foundational
def test_t1_r4_06_mission_api_backward_compatibility(clean_cockpit: str) -> None:
    """Mission crew API remains backward compatible with crew_list and profile updates."""
    status = httpx.get(f"{clean_cockpit}/api/mission/status", timeout=5.0)
    assert status.status_code == 200
    data = status.json()
    assert "crew_list" in data and len(data["crew_list"]) >= 1
    second_crew = data["crew_list"][-1]
    upd = httpx.post(
        f"{clean_cockpit}/api/mission/profile",
        json={"crew": second_crew},
        timeout=5.0,
    )
    assert upd.status_code == 200
    assert upd.json()["crew"] == second_crew


# ═════════════════════════════════════════════════════════════════════════════
# R5 — Prevent AI Self-Echo Talkback Loop (6 tests)
# ═════════════════════════════════════════════════════════════════════════════


@pytest.mark.requires_m2
def test_t1_r5_01_ws_tts_playback_state_true_gates_asr_echo(
    clean_cockpit: str, synth_pcm16: Any
) -> None:
    """While tts_playback_state(playing=true) is active, streamed PCM yields 0 ASR transcripts."""
    pcm = synth_pcm16("i had a strange dream about earth last night", trailing_silence_ms=600)

    async def _run() -> List[Dict[str, Any]]:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws:
            await ws.recv()
            await ws.send(
                json.dumps(
                    {
                        "type": "tts_playback_state",
                        "playing": True,
                        "duration_sec": 6.0,
                        "text": "hello buddy",
                    }
                )
            )
            return await stream_pcm_over_ws(
                ws, pcm, delay_s=0.015, drain_timeout_s=0.8, stop_on_final=False
            )

    events = asyncio.run(_run())
    finals = [e for e in events if e.get("type") == "asr_final_transcript"]
    assert finals == [], f"Expected 0 ASR finals while TTS playback active, got {finals}"


@pytest.mark.requires_m2
def test_t1_r5_02_ws_asr_recovers_after_playback_false_and_cooldown(
    clean_cockpit: str, synth_pcm16: Any
) -> None:
    """After tts_playback_state(playing=false) + cooldown, real user speech decodes normally."""
    pcm = synth_pcm16("i had a strange dream about earth last night", trailing_silence_ms=700)

    async def _run() -> List[Dict[str, Any]]:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws:
            await ws.recv()
            await ws.send(
                json.dumps({"type": "tts_playback_state", "playing": True, "duration_sec": 4.0, "text": "systems steady"})
            )
            await ws.send(
                json.dumps({"type": "tts_playback_state", "playing": False, "text": "systems steady"})
            )
            await asyncio.sleep(0.75)  # past 0.5s acoustic tail cooldown
            return await stream_pcm_over_ws(ws, pcm)

    events = asyncio.run(_run())
    finals = [e for e in events if e.get("type") == "asr_final_transcript"]
    assert finals, f"Expected ASR recovery after cooldown, got {[e.get('type') for e in events]}"
    assert "dream" in finals[0]["transcript"].lower()


@pytest.mark.requires_m2
def test_t1_r5_03_lexical_echo_filter_suppresses_recent_tts_substring(
    clean_cockpit: str, synth_pcm16: Any
) -> None:
    """Lexical echo filter suppresses late speaker bleed matching recent TTS utterance."""
    tts_text = "I had a strange dream about earth last night and all telemetry looks steady."
    pcm = synth_pcm16("i had a strange dream about earth last night", trailing_silence_ms=700)

    async def _run() -> List[Dict[str, Any]]:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws:
            await ws.recv()
            await ws.send(
                json.dumps({"type": "tts_playback_state", "playing": True, "duration_sec": 3.0, "text": tts_text})
            )
            await ws.send(
                json.dumps({"type": "tts_playback_state", "playing": False, "text": tts_text})
            )
            await asyncio.sleep(0.75)  # past time-window cooldown, testing lexical filter
            return await stream_pcm_over_ws(
                ws, pcm, delay_s=0.015, drain_timeout_s=1.0, stop_on_final=False
            )

    events = asyncio.run(_run())
    finals = [e for e in events if e.get("type") == "asr_final_transcript"]
    assert finals == [], f"Lexical echo filter should suppress TTS substring, got {finals}"


@pytest.mark.requires_m3
def test_t1_r5_04_browser_talkback_keeps_speaker_unmuted_and_gates_mic(
    firefox_allowed: MarionetteSession,
) -> None:
    """CabinAudioPlayer plays AI talkback unmuted while emitting tts_playback_state over /ws/audio."""
    _install_ws_wiretap(firefox_allowed)
    firefox_allowed.click_tab("Psych")

    chat_input = firefox_allowed.find_element("css selector", "input[placeholder*='type your message']")
    firefox_allowed.send_keys(chat_input, "Give me a quick check-in")
    send_btn = firefox_allowed.find_element("xpath", "//main//button[contains(., 'Send')]")
    firefox_allowed.click(send_btn)

    firefox_allowed.wait_until(
        lambda: "AI Talkback" in firefox_allowed.body_text()
        and firefox_allowed.exec_js(
            """
            const aud = document.querySelector('main audio');
            return Boolean(aud && aud.muted === false && aud.volume > 0);
            """
        ),
        timeout_s=12.0,
        desc="CabinAudioPlayer banner and unmuted <audio> element",
    )

    # Verify client sent tts_playback_state(playing: true) on /ws/audio
    sent_states = firefox_allowed.wait_until(
        lambda: [
            json.loads(raw)
            for raw in (firefox_allowed.exec_js("return window.__e2e_ws_sent || [];") or [])
            if "tts_playback_state" in raw
        ]
        or None,
        timeout_s=10.0,
        desc="tts_playback_state emitted over /ws/audio",
    )
    assert any(msg.get("playing") is True for msg in sent_states), f"Expected playing=True in {sent_states}"


@pytest.mark.requires_m3
def test_t1_r5_05_autoplay_blocked_clears_playback_gate_immediately(
    firefox_allowed: MarionetteSession,
) -> None:
    """If audio.play() rejects with NotAllowedError, client immediately clears playback gate."""
    _install_ws_wiretap(firefox_allowed)
    firefox_allowed.exec_js(
        """
        const origPlay = HTMLMediaElement.prototype.play;
        HTMLMediaElement.prototype.play = function() {
            HTMLMediaElement.prototype.play = origPlay;
            return Promise.reject(new DOMException('Autoplay blocked', 'NotAllowedError'));
        };
        """
    )
    firefox_allowed.click_tab("Psych")
    chat_input = firefox_allowed.find_element("css selector", "input[placeholder*='type your message']")
    firefox_allowed.send_keys(chat_input, "Test autoplay blocked recovery")
    send_btn = firefox_allowed.find_element("xpath", "//main//button[contains(., 'Send')]")
    firefox_allowed.click(send_btn)

    firefox_allowed.wait_until(
        lambda: "Click to Hear" in firefox_allowed.body_text(),
        timeout_s=12.0,
        desc="CabinAudioPlayer 'Click to Hear' fallback on NotAllowedError",
    )
    sent_states = firefox_allowed.wait_until(
        lambda: [
            json.loads(raw)
            for raw in (firefox_allowed.exec_js("return window.__e2e_ws_sent || [];") or [])
            if "tts_playback_state" in raw and "autoplay_blocked" in raw
        ]
        or None,
        timeout_s=8.0,
        desc="tts_playback_state(playing=false, reason='autoplay_blocked')",
    )
    assert any(
        m.get("playing") is False and m.get("reason") == "autoplay_blocked"
        for m in sent_states
    )


@pytest.mark.requires_m2
def test_t1_r5_06_rest_psych_chat_arms_server_anti_echo_window(
    clean_cockpit: str, synth_pcm16: Any
) -> None:
    """REST POST /api/psych/chat generating WAV arms VoiceService playback gate against immediate echo."""
    pcm = synth_pcm16("i had a strange dream about earth last night", trailing_silence_ms=500)

    async def _run() -> List[Dict[str, Any]]:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws:
            await ws.recv()
            # Trigger REST psych chat which synthesizes ~10s standby WAV and arms server anti-echo
            resp = await asyncio.to_thread(
                httpx.post,
                f"{clean_cockpit}/api/psych/chat",
                json={"query": "check status", "channel": "text"},
                timeout=15.0,
            )
            assert resp.status_code == 200
            assert resp.json().get("audio_base64")
            return await stream_pcm_over_ws(
                ws, pcm, delay_s=0.015, drain_timeout_s=0.8, stop_on_final=False
            )

    events = asyncio.run(_run())
    finals = [e for e in events if e.get("type") == "asr_final_transcript"]
    assert finals == [], f"REST TTS should arm server anti-echo gate, got {finals}"


# ═════════════════════════════════════════════════════════════════════════════
# R6 — Cross-Tab Navigation with Continuous Psych Chat & Talkback (6 tests)
# ═════════════════════════════════════════════════════════════════════════════


@pytest.mark.requires_m3
def test_t1_r6_01_psych_chat_history_persists_across_tab_navigation(
    firefox_allowed: MarionetteSession,
) -> None:
    """Sending a message in Psych and navigating across tabs preserves full chat history."""
    firefox_allowed.click_tab("Psych")
    chat_input = firefox_allowed.find_element("css selector", "input[placeholder*='type your message']")
    firefox_allowed.send_keys(chat_input, "Persisted orbital check in")
    send_btn = firefox_allowed.find_element("xpath", "//main//button[contains(., 'Send')]")
    firefox_allowed.click(send_btn)

    firefox_allowed.wait_until(
        lambda: "Persisted orbital check in" in firefox_allowed.main_text()
        and "live telemetry shows" in firefox_allowed.main_text().lower(),
        timeout_s=10.0,
        desc="user message and assistant reply rendered",
    )

    for tab in ("Overview", "Cardio", "Medical", "Psych"):
        firefox_allowed.click_tab(tab)

    main_txt = firefox_allowed.main_text()
    assert "Persisted orbital check in" in main_txt
    assert "live telemetry shows" in main_txt.lower()


@pytest.mark.requires_m2
def test_t1_r6_02_ws_command_tagged_handled_as_command_true(
    clean_cockpit: str, synth_pcm16: Any
) -> None:
    """Voice command 'open cabin' emits asr_final_transcript with intent and handled_as_command=True."""
    pcm = synth_pcm16("open cabin", trailing_silence_ms=700)

    async def _run() -> List[Dict[str, Any]]:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws:
            await ws.recv()
            return await stream_pcm_over_ws(ws, pcm)

    events = asyncio.run(_run())
    finals = [e for e in events if e.get("type") == "asr_final_transcript"]
    assert finals, f"Expected asr_final_transcript, got {[e.get('type') for e in events]}"
    assert finals[0]["intent"] == "navigate_cabin"
    assert finals[0]["handled_as_command"] is True
    dispatched = [e for e in events if e.get("type") == "voice_action_dispatched"]
    assert any(d.get("action") == "navigate" and d.get("target") == "cabin" for d in dispatched)


@pytest.mark.requires_m2
def test_t1_r6_03_ws_non_command_tagged_handled_as_command_false(
    clean_cockpit: str, synth_pcm16: Any
) -> None:
    """Conversational utterance emits intent=None and handled_as_command=False without command dispatch."""
    pcm = synth_pcm16("i had a strange dream about earth last night", trailing_silence_ms=700)

    async def _run() -> List[Dict[str, Any]]:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws:
            await ws.recv()
            return await stream_pcm_over_ws(ws, pcm)

    events = asyncio.run(_run())
    finals = [e for e in events if e.get("type") == "asr_final_transcript"]
    assert finals
    assert finals[0]["intent"] is None
    assert finals[0]["handled_as_command"] is False
    dispatched = [e for e in events if e.get("type") == "voice_action_dispatched"]
    assert dispatched == []


@pytest.mark.requires_m3
def test_t1_r6_04_off_psych_tab_non_command_speech_triggers_chat_and_talkback(
    firefox_allowed: MarionetteSession, clean_cockpit: str, synth_pcm16: Any
) -> None:
    """While on Cabin tab, non-command voice speech routes to Psych AI + plays talkback + updates history."""
    firefox_allowed.click_tab("Cabin")
    firefox_allowed.wait_until(
        lambda: firefox_allowed.current_hash() == "#cabin",
        timeout_s=5.0,
        desc="#cabin active",
    )

    pcm = synth_pcm16("i had a strange dream about earth last night", trailing_silence_ms=700)

    async def _stream() -> List[Dict[str, Any]]:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws:
            await ws.recv()
            return await stream_pcm_over_ws(ws, pcm)

    events = asyncio.run(_stream())
    assert any(
        e.get("type") == "asr_final_transcript" and e.get("handled_as_command") is False
        for e in events
    )

    # While still on Cabin tab, global CabinAudioPlayer plays the Psych talkback reply
    firefox_allowed.wait_until(
        lambda: "AI Talkback" in firefox_allowed.body_text() and firefox_allowed.current_hash() == "#cabin",
        timeout_s=12.0,
        desc="AI Talkback banner active on #cabin",
    )

    firefox_allowed.click_tab("Psych")
    firefox_allowed.wait_until(
        lambda: "strange dream about earth" in firefox_allowed.main_text().lower(),
        timeout_s=5.0,
        desc="voice utterance recorded in Psych chat history",
    )


@pytest.mark.requires_m3
def test_t1_r6_05_voice_command_navigates_without_polluting_psych_chat(
    firefox_allowed: MarionetteSession, clean_cockpit: str, synth_pcm16: Any
) -> None:
    """Voice navigation command switches tabs WITHOUT appending the command text to Psych chat."""
    firefox_allowed.click_tab("Overview")
    pcm = synth_pcm16("open cardio", trailing_silence_ms=700)

    async def _stream() -> List[Dict[str, Any]]:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws:
            await ws.recv()
            return await stream_pcm_over_ws(ws, pcm)

    events = asyncio.run(_stream())
    assert any(
        e.get("type") == "asr_final_transcript" and e.get("handled_as_command") is True
        for e in events
    )

    firefox_allowed.wait_until(
        lambda: firefox_allowed.current_hash() == "#cardio",
        timeout_s=8.0,
        desc="voice command switched browser to #cardio",
    )
    firefox_allowed.click_tab("Psych")
    assert "open cardio" not in firefox_allowed.main_text().lower()


@pytest.mark.foundational
def test_t1_r6_06_all_nine_tabs_route_cleanly_with_zero_errors(
    firefox_allowed: MarionetteSession,
) -> None:
    """All 9 cockpit tabs route via header navigation with matching URL hashes and zero errors."""
    expected = [
        ("Overview", "#overview"),
        ("Cardio", "#cardio"),
        ("Neuro", "#neuro"),
        ("Cabin", "#cabin"),
        ("Medical", "#medical"),
        ("Logs", "#logs"),
        ("DTN", "#mission"),
        ("Psych", "#support"),
        ("Sensors", "#live"),
    ]
    for label, expected_hash in expected:
        firefox_allowed.click_tab(label)
        firefox_allowed.wait_until(
            lambda h=expected_hash: firefox_allowed.current_hash() == h,
            timeout_s=5.0,
            desc=f"hash {expected_hash} after clicking {label}",
        )
    assert firefox_allowed.get_errors() == []
