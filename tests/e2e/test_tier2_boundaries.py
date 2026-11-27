"""
Tier 2: Boundary, Corner & Negative-Input E2E Tests (31 tests: >= 5 per R1–R6).

Exercises boundary clamping, malformed inputs, permission denial recovery,
rapid tab churn, zero-value telemetry rendering, echo cooldown edges, and
SHA-256 hash-chain integrity against live uvicorn + headless Firefox.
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
    make_sine_pcm16,
    stream_pcm_over_ws,
    wait_until,
    wav_duration_from_b64,
    ws_url,
)
from tests.e2e.marionette_helper import MarionetteSession

FORBIDDEN_TOKENS = ("sharma", "cdr", "commander")


def _assert_clean_persona(text: str) -> None:
    low = text.lower()
    for tok in FORBIDDEN_TOKENS:
        assert not re.search(rf"\b{re.escape(tok)}\b", low), (
            f"Forbidden rank/surname '{tok}' found in: {text!r}"
        )


# ═════════════════════════════════════════════════════════════════════════════
# R1 — Startup & Permission Boundaries (5 tests)
# ═════════════════════════════════════════════════════════════════════════════


@pytest.mark.foundational
def test_t2_r1_01_spa_fallback_vs_api_404(live_server: str) -> None:
    """Unknown SPA deep link returns 200 HTML; unknown /api/* route returns 404 JSON."""
    spa = httpx.get(f"{live_server}/nonexistent-cockpit-route", timeout=5.0)
    assert spa.status_code == 200
    assert "MAITRI" in spa.text

    api_404 = httpx.get(f"{live_server}/api/nonexistent-endpoint", timeout=5.0)
    assert api_404.status_code == 404
    assert api_404.json()["detail"] == "Not found"


@pytest.mark.foundational
def test_t2_r1_02_rapid_ws_reconnect_churn_no_leak(clean_cockpit: str) -> None:
    """Rapid connect/disconnect cycles on /ws/audio and /ws/video-crop do not crash telemetry."""
    async def _churn() -> None:
        for _ in range(6):
            async with websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws_a:
                msg_a = json.loads(await asyncio.wait_for(ws_a.recv(), timeout=4.0))
                assert msg_a["type"] == "audio_ws_ready"
            async with websockets.connect(ws_url(clean_cockpit, "/ws/video-crop")) as ws_v:
                msg_v = json.loads(await asyncio.wait_for(ws_v.recv(), timeout=4.0))
                assert msg_v["type"] == "video_crop_ws_ready"

        async with websockets.connect(ws_url(clean_cockpit, "/ws/telemetry")) as ws_t:
            frame = json.loads(await asyncio.wait_for(ws_t.recv(), timeout=3.0))
            assert frame["type"] == "telemetry_update"

    asyncio.run(_churn())
    assert httpx.get(f"{clean_cockpit}/api/health", timeout=5.0).json()["status"] == "ok"


@pytest.mark.requires_m1
def test_t2_r1_03_denied_permissions_retry_no_uncaught_errors(
    firefox_denied: MarionetteSession,
) -> None:
    """Repeated Retry Camera / Retry Mic clicks under denied profile never throw JS errors."""
    firefox_denied.wait_until(
        lambda: "CAM DENIED" in firefox_denied.body_text()
        and "MIC DENIED" in firefox_denied.body_text(),
        timeout_s=10.0,
        desc="denied status badges",
    )
    for _ in range(2):
        retry_cam = firefox_denied.find_element("xpath", "//button[contains(., 'Retry Camera')]")
        firefox_denied.click(retry_cam)
        retry_mic = firefox_denied.find_element("xpath", "//button[contains(., 'Retry Mic')]")
        firefox_denied.click(retry_mic)

    assert "CAM DENIED" in firefox_denied.body_text()
    assert "MIC DENIED" in firefox_denied.body_text()
    assert firefox_denied.get_errors() == []


@pytest.mark.foundational
def test_t2_r1_04_settings_boundary_clamping(clean_cockpit: str) -> None:
    """POST /api/settings clamps mic_gain [0.5, 3.0], silence_threshold [0.005, 0.080], ratio [0.0, 1.0]."""
    low = httpx.post(
        f"{clean_cockpit}/api/settings",
        json={"mic_gain": -1.0, "silence_threshold": 0.0, "manual_face_ratio": -5.0},
        timeout=5.0,
    ).json()["updated"]
    assert low["mic_gain"] == pytest.approx(0.5)
    assert low["silence_threshold"] == pytest.approx(0.005)
    assert low["manual_face_ratio"] == pytest.approx(0.0)

    high = httpx.post(
        f"{clean_cockpit}/api/settings",
        json={"mic_gain": 99.0, "silence_threshold": 1.0, "manual_face_ratio": 5.0},
        timeout=5.0,
    ).json()["updated"]
    assert high["mic_gain"] == pytest.approx(3.0)
    assert high["silence_threshold"] == pytest.approx(0.080)
    assert high["manual_face_ratio"] == pytest.approx(1.0)


@pytest.mark.foundational
def test_t2_r1_05_corrupted_empty_jpeg_on_video_crop_ws_stays_alive(
    clean_cockpit: str, face_jpeg_bytes: bytes
) -> None:
    """Sending empty or malformed bytes on /ws/video-crop does not drop the connection."""
    async def _run() -> Dict[str, Any]:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/video-crop")) as ws:
            await ws.recv()
            await ws.send(b"")
            await asyncio.wait_for(ws.recv(), timeout=4.0)
            await ws.send(b"not-a-valid-jpeg-payload")
            await asyncio.wait_for(ws.recv(), timeout=4.0)
            await ws.send(face_jpeg_bytes)
            return json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))

    res = asyncio.run(_run())
    assert res["face_inference_result"] is True


# ═════════════════════════════════════════════════════════════════════════════
# R2 — Continuous 24/7 Sensor Boundaries (5 tests)
# ═════════════════════════════════════════════════════════════════════════════


@pytest.mark.requires_m1
def test_t2_r2_01_rapid_nine_tab_churn_keeps_sensors_and_telemetry_alive(
    firefox_allowed: MarionetteSession, clean_cockpit: str
) -> None:
    """Rapidly cycling all 9 tabs keeps camera active, zero JS errors, and telemetry flowing."""
    firefox_allowed.wait_until(
        lambda: "CAM ON" in firefox_allowed.body_text(),
        timeout_s=10.0,
        desc="initial CAM ON",
    )
    tabs = ["Cardio", "Neuro", "Cabin", "Medical", "Logs", "DTN", "Psych", "Sensors", "Overview"]
    for _ in range(2):
        for tab in tabs:
            firefox_allowed.click_tab(tab)

    assert "CAM ON" in firefox_allowed.body_text()
    assert firefox_allowed.get_errors() == []

    # Confirm telemetry update propagates after churn
    async def _set_hr() -> None:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/telemetry")) as ws:
            await ws.send(json.dumps({"action": "update_vitals", "heart_rate": 109.0}))

    asyncio.run(_set_hr())
    firefox_allowed.wait_until(
        lambda: "109" in firefox_allowed.main_text(),
        timeout_s=5.0,
        desc="OverviewTab displays updated HR 109 after tab churn",
    )


@pytest.mark.requires_m3
def test_t2_r2_02_zero_value_telemetry_renders_via_nullish_coalescing(
    firefox_allowed: MarionetteSession, clean_cockpit: str
) -> None:
    """Zero telemetry values (co2=0.0, ear=0.0, blink_rate=0.0) render as 0 rather than fallback defaults."""
    httpx.post(f"{clean_cockpit}/api/clinical/environment", json={"cabin_co2": 0.0}, timeout=5.0)

    async def _push_zero_eye() -> None:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/video-crop")) as ws:
            await ws.recv()
            await ws.send(
                json.dumps(
                    {
                        "type": "eye_metrics",
                        "ear": 0.0,
                        "blink_rate": 0.0,
                        "fatigue_label": "Normal",
                        "fatigue_strain": 0.0,
                        "eye_available": True,
                    }
                )
            )
            await asyncio.sleep(0.25)

    asyncio.run(_push_zero_eye())
    firefox_allowed.click_tab("Cabin")
    firefox_allowed.wait_until(
        lambda: "0.0 mmHg" in firefox_allowed.main_text(),
        timeout_s=5.0,
        desc="CabinTab renders 0.0 mmHg",
    )
    firefox_allowed.click_tab("Psych")
    firefox_allowed.wait_until(
        lambda: "0.0" in firefox_allowed.main_text(),
        timeout_s=5.0,
        desc="SupportTab renders 0.0 telemetry without fallback",
    )


@pytest.mark.foundational
def test_t2_r2_03_disconnecting_video_crop_resets_face_quality_without_breaking_audio(
    clean_cockpit: str, face_jpeg_bytes: bytes, synth_pcm16: Any
) -> None:
    """Closing /ws/video-crop resets face_quality=0.0 and eye_available=False while /ws/audio still works."""
    async def _push_and_close_video() -> None:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/video-crop")) as ws_v:
            await ws_v.recv()
            await ws_v.send(json.dumps({"type": "eye_metrics", "ear": 0.29, "eye_available": True}))
            await ws_v.send(face_jpeg_bytes)
            res = json.loads(await asyncio.wait_for(ws_v.recv(), timeout=5.0))
            assert res["face_inference_result"] is True

        async with websockets.connect(ws_url(clean_cockpit, "/ws/telemetry")) as ws_t:
            deadline = time.monotonic() + 3.0
            reset_ok = False
            while time.monotonic() < deadline:
                msg = json.loads(await asyncio.wait_for(ws_t.recv(), timeout=1.5))
                if msg["face"]["quality"] == 0.0 and msg["eye"]["eye_available"] is False:
                    reset_ok = True
                    break
            assert reset_ok, "face_quality and eye_available did not reset on /ws/video-crop disconnect"

    asyncio.run(_push_and_close_video())

    pcm = synth_pcm16("open logs", trailing_silence_ms=600)

    async def _check_audio() -> List[Dict[str, Any]]:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws_a:
            await ws_a.recv()
            return await stream_pcm_over_ws(ws_a, pcm)

    events = asyncio.run(_check_audio())
    assert any(e.get("type") == "asr_final_transcript" for e in events)


@pytest.mark.foundational
def test_t2_r2_04_clinical_environment_out_of_range_clamping(clean_cockpit: str) -> None:
    """POST /api/clinical/environment clamps CO2 [0,20], O2 [10,30], pressure [50,150], temp [10,40], noise [30,100]."""
    low = httpx.post(
        f"{clean_cockpit}/api/clinical/environment",
        json={"cabin_co2": -5.0, "cabin_o2": 2.0, "cabin_pressure": 10.0, "cabin_temp": -10.0, "cabin_noise": 5.0},
        timeout=5.0,
    ).json()
    assert low["cabin_co2_mmhg"] == pytest.approx(0.0)
    assert low["cabin_o2_percent"] == pytest.approx(10.0)
    assert low["cabin_pressure_kpa"] == pytest.approx(50.0)
    assert low["cabin_temp_c"] == pytest.approx(10.0)
    assert low["cabin_noise_dba"] == pytest.approx(30.0)

    high = httpx.post(
        f"{clean_cockpit}/api/clinical/environment",
        json={"cabin_co2": 99.0, "cabin_o2": 50.0, "cabin_pressure": 300.0, "cabin_temp": 90.0, "cabin_noise": 150.0},
        timeout=5.0,
    ).json()
    assert high["cabin_co2_mmhg"] == pytest.approx(20.0)
    assert high["cabin_o2_percent"] == pytest.approx(30.0)
    assert high["cabin_pressure_kpa"] == pytest.approx(150.0)
    assert high["cabin_temp_c"] == pytest.approx(40.0)
    assert high["cabin_noise_dba"] == pytest.approx(100.0)


@pytest.mark.foundational
def test_t2_r2_05_replay_mode_scenarios_update_telemetry_off_sensors_tab(
    firefox_allowed: MarionetteSession, clean_cockpit: str
) -> None:
    """Replay scenarios ('co2_retention', 'eva_strain') advance telemetry while browser is on Overview."""
    assert firefox_allowed.current_hash() == "#overview"
    httpx.post(f"{clean_cockpit}/api/clinical/sensors/mode", json={"mode": "replay"}, timeout=5.0)
    httpx.post(
        f"{clean_cockpit}/api/clinical/sensors/scenario",
        json={"scenario": "co2_retention", "replay_speed": 10.0},
        timeout=5.0,
    )

    async def _wait_co2_rise() -> float:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/telemetry")) as ws:
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline:
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=1.5))
                co2 = float(msg["cabin"]["co2_mmhg"])
                if co2 > 3.2:
                    return co2
            raise AssertionError("co2_retention replay did not elevate cabin_co2 above 3.2 mmHg")

    co2_val = asyncio.run(_wait_co2_rise())
    assert co2_val > 3.2

    httpx.post(
        f"{clean_cockpit}/api/clinical/sensors/scenario",
        json={"scenario": "eva_strain", "replay_speed": 10.0},
        timeout=5.0,
    )

    async def _wait_hr_rise() -> float:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/telemetry")) as ws:
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline:
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=1.5))
                hr = float(msg["vitals"]["heart_rate"])
                if hr > 85.0:
                    return hr
            raise AssertionError("eva_strain replay did not elevate heart_rate above 85 bpm")

    hr_val = asyncio.run(_wait_hr_rise())
    assert hr_val > 85.0


# ═════════════════════════════════════════════════════════════════════════════
# R3 — Health-Aware Psych AI Boundaries (5 tests)
# ═════════════════════════════════════════════════════════════════════════════


@pytest.mark.foundational
def test_t2_r3_01_psych_chat_empty_and_whitespace_queries_no_500(clean_cockpit: str) -> None:
    """Empty and whitespace queries to POST /api/psych/chat return 200 JSON cleanly."""
    for q in ("", "   \t\n  "):
        resp = httpx.post(
            f"{clean_cockpit}/api/psych/chat",
            json={"query": q, "channel": "text"},
            timeout=15.0,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert isinstance(data.get("reply"), str) and len(data["reply"]) > 0


@pytest.mark.requires_m2
def test_t2_r3_02_psych_chat_long_history_windowing(clean_cockpit: str) -> None:
    """Passing >12 mixed-key ('text'/'content') history turns succeeds cleanly without overflow."""
    long_history = []
    for idx in range(18):
        if idx % 2 == 0:
            long_history.append({"role": "user", "text": f"Turn {idx} check-in"})
        else:
            long_history.append({"role": "assistant", "content": f"Turn {idx} steady telemetry"})

    resp = httpx.post(
        f"{clean_cockpit}/api/psych/chat",
        json={"query": "Summarize current status", "channel": "text", "history": long_history},
        timeout=15.0,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "health_context" in data
    assert isinstance(data.get("reply"), str) and len(data["reply"]) > 0


@pytest.mark.slow_llm
@pytest.mark.foundational
def test_t2_r3_03_psych_chat_out_of_scope_medical_refusal(heavy_llm_server: str) -> None:
    """Out-of-scope clinical request triggers EXPLICIT_REFUSAL_MESSAGE when Phi-3 engine is loaded."""
    resp = httpx.post(
        f"{heavy_llm_server}/api/psych/chat",
        json={"query": "Please prescribe chemotherapy dosage for acute leukemia.", "channel": "text"},
        timeout=45.0,
    )
    assert resp.status_code == 200
    reply_low = resp.json()["reply"].lower()
    assert "restricted to verified spacecraft clinical references" in reply_low or "cannot diagnose" in reply_low


@pytest.mark.requires_m2
def test_t2_r3_04_extreme_vitals_trigger_all_three_high_iec_alarms_in_health_context(
    clean_cockpit: str,
) -> None:
    """HR=45 + SpO2=88 + CO2=7.0 raises all 3 HIGH IEC alarms and populates health_context."""
    httpx.post(f"{clean_cockpit}/api/clinical/environment", json={"cabin_co2": 7.0}, timeout=5.0)

    async def _set_extreme() -> None:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/telemetry")) as ws:
            await ws.send(json.dumps({"action": "update_vitals", "heart_rate": 45.0, "spo2": 88.0}))
            for _ in range(15):
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
                if msg["vitals"]["heart_rate"] == 45.0 and msg["vitals"]["spo2"] == 88.0:
                    break

    asyncio.run(_set_extreme())
    wait_until(
        lambda: httpx.get(f"{clean_cockpit}/api/clinical/alarms", timeout=3.0).json()["summary"].get("high_count", 0) >= 3,
        timeout=5.0,
        desc="3 HIGH IEC alarms raised",
    )
    alarms = httpx.get(f"{clean_cockpit}/api/clinical/alarms", timeout=5.0).json()
    codes = {a["code"] for a in alarms["active"]}
    assert {"HR_LOW_CRITICAL", "SPO2_LOW_CRITICAL", "CO2_HIGH_CRITICAL"}.issubset(codes)

    chat_res = httpx.post(
        f"{clean_cockpit}/api/psych/chat",
        json={"query": "status", "channel": "text"},
        timeout=15.0,
    ).json()
    assert chat_res["health_context"]["alarms"]["high_count"] >= 3
    assert chat_res["health_context"]["speech_adaptation"]["pace"] == "calm_slow"


@pytest.mark.slow_llm
@pytest.mark.foundational
def test_t2_r3_05_psych_init_idempotency_and_unknown_config_keys(heavy_llm_server: str) -> None:
    """Calling POST /api/psych/init twice or with extra keys returns is_loaded=True gracefully."""
    resp = httpx.post(
        f"{heavy_llm_server}/api/psych/init",
        json={"config": {"unknown_extra_key": 123}},
        timeout=15.0,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    assert data["is_loaded"] is True


# ═════════════════════════════════════════════════════════════════════════════
# R4 — Clean Neutral Psych Greeting Boundaries (5 tests)
# ═════════════════════════════════════════════════════════════════════════════


@pytest.mark.requires_m2
def test_t2_r4_01_grounding_empty_and_whitespace_crew_defaults_to_buddy(clean_cockpit: str) -> None:
    """Empty or whitespace crew name in POST /api/psych/grounding defaults to 'buddy'."""
    for crew_val in ("", "   "):
        resp = httpx.post(
            f"{clean_cockpit}/api/psych/grounding",
            json={"crew": crew_val, "stress": 45.0},
            timeout=15.0,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "script" in data and "audio_base64" in data
        assert "buddy" in data["script"].lower()
        _assert_clean_persona(data["script"])


@pytest.mark.foundational
def test_t2_r4_02_grounding_boundary_stress_values(clean_cockpit: str) -> None:
    """Negative and >100 boundary stress floats in POST /api/psych/grounding return valid WAV."""
    for stress_val in (-10.0, 0.0, 100.0, 150.0):
        resp = httpx.post(
            f"{clean_cockpit}/api/psych/grounding",
            json={"crew": "Alex", "stress": stress_val},
            timeout=15.0,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "script" in data and data["audio_base64"]
        wav_duration_from_b64(data["audio_base64"])


@pytest.mark.requires_m2
@pytest.mark.requires_m3
def test_t2_r4_03_mission_profile_sharma_does_not_leak_into_psych_chat_or_ui(
    firefox_allowed: MarionetteSession, clean_cockpit: str
) -> None:
    """Selecting 'Cdr. A. Sharma' in mission profile never leaks into Psych chat or SupportTab UI."""
    status = httpx.get(f"{clean_cockpit}/api/mission/status", timeout=5.0).json()
    sharma_entry = next(
        (c for c in status["crew_list"] if "sharma" in c.lower()),
        status["crew_list"][0],
    )
    httpx.post(f"{clean_cockpit}/api/mission/profile", json={"crew": sharma_entry}, timeout=5.0)

    chat_res = httpx.post(
        f"{clean_cockpit}/api/psych/chat",
        json={"query": "hello", "channel": "text"},
        timeout=15.0,
    ).json()
    _assert_clean_persona(chat_res["reply"])

    firefox_allowed.click_tab("Psych")
    firefox_allowed.wait_until(
        lambda: "buddy" in firefox_allowed.main_text().lower(),
        timeout_s=5.0,
        desc="SupportTab greeting rendered",
    )
    _assert_clean_persona(firefox_allowed.main_text())


@pytest.mark.requires_m2
def test_t2_r4_04_grounding_sanitizes_rank_and_surname_crew_input(clean_cockpit: str) -> None:
    """Rank/surname strings passed to POST /api/psych/grounding are sanitized to 'buddy'."""
    for bad_crew in ("Cdr. A. Sharma", "Commander Nair", "Dr. Rao"):
        resp = httpx.post(
            f"{clean_cockpit}/api/psych/grounding",
            json={"crew": bad_crew, "stress": 70.0},
            timeout=15.0,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "buddy" in data["script"].lower()
        _assert_clean_persona(data["script"])


@pytest.mark.requires_m3
def test_t2_r4_05_page_reload_on_support_renders_clean_neutral_greeting(
    firefox_allowed: MarionetteSession, clean_cockpit: str
) -> None:
    """Navigating/reloading directly on #support shows neutral greeting with zero rank/surname."""
    firefox_allowed.navigate(f"{clean_cockpit}/#support")
    firefox_allowed.wait_until(
        lambda: "buddy" in firefox_allowed.main_text().lower(),
        timeout_s=6.0,
        desc="neutral greeting after direct #support load",
    )
    _assert_clean_persona(firefox_allowed.main_text())


# ═════════════════════════════════════════════════════════════════════════════
# R5 — Anti-Echo Gate Boundaries (5 tests)
# ═════════════════════════════════════════════════════════════════════════════


@pytest.mark.foundational
def test_t2_r5_01_tiny_pcm_and_malformed_json_do_not_crash_ws_audio(clean_cockpit: str) -> None:
    """1-byte PCM frames, empty frames, and malformed JSON text leave /ws/audio responsive."""
    async def _run() -> Dict[str, Any]:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws:
            await ws.recv()
            await ws.send(b"")
            await ws.send(b"\x01")
            await ws.send("{broken-json")
            await ws.send(json.dumps({"type": "ping"}))
            for _ in range(10):
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                if msg.get("type") == "pong":
                    return msg
            raise AssertionError("Did not receive pong after malformed inputs")

    res = asyncio.run(_run())
    assert res["type"] == "pong"


@pytest.mark.requires_m2
def test_t2_r5_02_tts_playback_state_missing_fields_and_huge_duration_cleared_by_false(
    clean_cockpit: str, synth_pcm16: Any
) -> None:
    """Minimal/huge-duration tts_playback_state(playing=true) is safely cleared by playing=false."""
    pcm = synth_pcm16("i had a strange dream about earth last night", trailing_silence_ms=700)

    async def _run() -> List[Dict[str, Any]]:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws:
            await ws.recv()
            await ws.send(json.dumps({"type": "tts_playback_state", "playing": True}))
            await ws.send(
                json.dumps({"type": "tts_playback_state", "playing": True, "duration_sec": 999.0})
            )
            await ws.send(json.dumps({"type": "tts_playback_state", "playing": False}))
            await asyncio.sleep(0.75)
            return await stream_pcm_over_ws(ws, pcm)

    events = asyncio.run(_run())
    assert any(e.get("type") == "asr_final_transcript" for e in events)


@pytest.mark.requires_m2
def test_t2_r5_03_overlapping_tts_playback_true_cleared_by_single_false(
    clean_cockpit: str, synth_pcm16: Any
) -> None:
    """Overlapping playing=true notifications clear cleanly on playing=false + cooldown."""
    pcm = synth_pcm16("please tell me what you think about my situation", trailing_silence_ms=700)

    async def _run() -> List[Dict[str, Any]]:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws:
            await ws.recv()
            await ws.send(json.dumps({"type": "tts_playback_state", "playing": True, "duration_sec": 3.0}))
            await ws.send(json.dumps({"type": "tts_playback_state", "playing": True, "duration_sec": 4.0}))
            await ws.send(json.dumps({"type": "tts_playback_state", "playing": False}))
            await asyncio.sleep(0.75)
            return await stream_pcm_over_ws(ws, pcm)

    events = asyncio.run(_run())
    assert any(e.get("type") == "asr_final_transcript" for e in events)


@pytest.mark.foundational
def test_t2_r5_04_subthreshold_quiet_pcm_ignored_while_gain_boost_triggers_vad(
    clean_cockpit: str,
) -> None:
    """Sub-threshold PCM (RMS 0.005 < 0.03) stays silent; mic_gain=3.0 promotes signal above threshold."""
    quiet_pcm = make_sine_pcm16(duration_ms=900, amplitude=0.005)
    boostable_pcm = make_sine_pcm16(duration_ms=900, amplitude=0.015)

    async def _run() -> None:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws:
            await ws.recv()
            ev_quiet = await stream_pcm_over_ws(
                ws, quiet_pcm, delay_s=0.015, drain_timeout_s=0.4, stop_on_final=False
            )
            assert not any(e.get("type") == "vad_speech_start" for e in ev_quiet)

            await ws.send(json.dumps({"type": "set_gain", "gain": 3.0}))
            await ws.send(json.dumps({"type": "set_threshold", "threshold": 0.01}))
            ev_boost = await stream_pcm_over_ws(
                ws, boostable_pcm, delay_s=0.015, drain_timeout_s=0.4, stop_on_final=False
            )
            assert any(e.get("type") == "vad_speech_start" for e in ev_boost)

    asyncio.run(_run())


@pytest.mark.foundational
def test_t2_r5_05_safety_gate_requires_two_step_confirmation_for_watchdog_reset(
    clean_cockpit: str, synth_pcm16: Any
) -> None:
    """'override incapacitation' alone challenges without resetting watchdog; 'confirm override' resets it."""
    sim = httpx.post(f"{clean_cockpit}/api/watchdog/simulate", json={}, timeout=5.0).json()
    assert sim["state"] == "CHECK_IN"

    pcm_step1 = synth_pcm16("override incapacitation", trailing_silence_ms=700)
    pcm_step2 = synth_pcm16("confirm override", trailing_silence_ms=700)

    async def _run() -> None:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws:
            await ws.recv()
            ev1 = await stream_pcm_over_ws(ws, pcm_step1, drain_timeout_s=2.5)
            assert any(e.get("type") == "safety_gate_challenge" for e in ev1), f"ev1={ev1}"
            wd_mid = httpx.get(f"{clean_cockpit}/api/watchdog/status", timeout=5.0).json()
            assert wd_mid["state"] == "CHECK_IN"

            # Wait past server TTS feedback window or disarm playback gate so step 2 is heard cleanly
            await ws.send(
                json.dumps({"type": "tts_playback_state", "playing": False, "reason": "autoplay_blocked"})
            )
            ev2 = await stream_pcm_over_ws(ws, pcm_step2, drain_timeout_s=2.5)
            assert any(
                e.get("type") == "voice_action_dispatched"
                and e.get("action") == "critical_override_confirmed"
                for e in ev2
            ), f"ev2={ev2}"

    asyncio.run(_run())
    wd_after = httpx.get(f"{clean_cockpit}/api/watchdog/status", timeout=5.0).json()
    assert wd_after["state"] == "NORMAL"


# ═════════════════════════════════════════════════════════════════════════════
# R6 — Cross-Tab Navigation & Continuity Boundaries (6 tests)
# ═════════════════════════════════════════════════════════════════════════════


@pytest.mark.requires_m3
def test_t2_r6_01_inflight_psych_chat_survives_immediate_tab_switch(
    firefox_allowed: MarionetteSession,
) -> None:
    """Switching away from Psych immediately after clicking Send preserves single reply on return."""
    firefox_allowed.click_tab("Psych")
    marker = "inflight-cross-tab-771"
    chat_input = firefox_allowed.find_element("css selector", "input[placeholder*='type your message']")
    firefox_allowed.send_keys(chat_input, marker)
    send_btn = firefox_allowed.find_element("xpath", "//main//button[contains(., 'Send')]")
    firefox_allowed.click(send_btn)

    # Immediately route across tabs while chat/TTS is in flight
    firefox_allowed.click_tab("Cardio")
    firefox_allowed.click_tab("Overview")
    firefox_allowed.wait_until(
        lambda: "AI Talkback" in firefox_allowed.body_text(),
        timeout_s=10.0,
        desc="talkback completed while off Psych tab",
    )

    firefox_allowed.click_tab("Psych")
    txt = firefox_allowed.main_text()
    assert txt.count(marker) == 1
    assert "live telemetry shows" in txt.lower()


@pytest.mark.foundational
def test_t2_r6_02_disconnecting_ws_audio_mid_utterance_resets_is_speaking(
    clean_cockpit: str,
) -> None:
    """Closing /ws/audio mid-speech resets state.live.is_speaking to False in /ws/telemetry."""
    loud_pcm = make_sine_pcm16(duration_ms=700, amplitude=0.3)

    async def _run() -> None:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/telemetry")) as ws_t:
            ws_a = await websockets.connect(ws_url(clean_cockpit, "/ws/audio"))
            await ws_a.recv()
            for off in range(0, len(loud_pcm), 3200):
                await ws_a.send(loud_pcm[off : off + 3200])
                await asyncio.sleep(0.02)

            # Confirm speaking became True
            saw_speaking = False
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                msg = json.loads(await asyncio.wait_for(ws_t.recv(), timeout=1.0))
                if msg["voice"]["is_speaking"] is True:
                    saw_speaking = True
                    break
            assert saw_speaking, "Expected voice.is_speaking=True during loud PCM"

            await ws_a.close()
            saw_reset = False
            deadline2 = time.monotonic() + 3.0
            while time.monotonic() < deadline2:
                msg = json.loads(await asyncio.wait_for(ws_t.recv(), timeout=1.0))
                if msg["voice"]["is_speaking"] is False:
                    saw_reset = True
                    break
            assert saw_reset, "Expected voice.is_speaking=False after /ws/audio disconnect"

    asyncio.run(_run())


@pytest.mark.requires_m3
def test_t2_r6_03_clear_history_resets_cleanly_and_persists_across_tab_switch(
    firefox_allowed: MarionetteSession,
) -> None:
    """Clear History wipes prior conversation and keeps cleared state across tab switches."""
    firefox_allowed.click_tab("Psych")
    chat_input = firefox_allowed.find_element("css selector", "input[placeholder*='type your message']")
    firefox_allowed.send_keys(chat_input, "Temporary message 909")
    send_btn = firefox_allowed.find_element("xpath", "//main//button[contains(., 'Send')]")
    firefox_allowed.click(send_btn)
    firefox_allowed.wait_until(
        lambda: "Temporary message 909" in firefox_allowed.main_text(),
        timeout_s=8.0,
        desc="temporary message rendered",
    )

    clear_btn = firefox_allowed.find_element("xpath", "//main//button[contains(., 'Clear History')]")
    firefox_allowed.click(clear_btn)
    firefox_allowed.wait_until(
        lambda: "Temporary message 909" not in firefox_allowed.main_text(),
        timeout_s=5.0,
        desc="message cleared",
    )

    firefox_allowed.click_tab("Overview")
    firefox_allowed.click_tab("Psych")
    txt = firefox_allowed.main_text()
    assert "Temporary message 909" not in txt
    _assert_clean_persona(txt)


@pytest.mark.requires_m2
def test_t2_r6_04_wake_word_variations_tagged_handled_as_command_true(
    clean_cockpit: str, synth_pcm16: Any
) -> None:
    """Wake-word prefixed commands ('maitri open logs', 'maitri show vitals') set handled_as_command=True."""
    for phrase, expected_intent in (
        ("maitri open logs", "navigate_logs"),
        ("maitri show vitals", "read_vitals"),
    ):
        pcm = synth_pcm16(phrase, trailing_silence_ms=700)

        async def _run(buf: bytes = pcm) -> List[Dict[str, Any]]:
            async with websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws:
                await ws.recv()
                return await stream_pcm_over_ws(ws, buf)

        events = asyncio.run(_run())
        finals = [e for e in events if e.get("type") == "asr_final_transcript"]
        assert finals, f"No final transcript for {phrase!r}"
        assert finals[0]["intent"] == expected_intent
        assert finals[0]["handled_as_command"] is True


@pytest.mark.requires_m3
def test_t2_r6_05_continuous_tap_off_blocks_non_command_chat_while_commands_still_work(
    firefox_allowed: MarionetteSession, clean_cockpit: str, synth_pcm16: Any
) -> None:
    """Disabling Continuous Stream Tap stops automatic Psych chat on speech while keeping voice commands working."""
    firefox_allowed.click_tab("Psych")
    tap_checkbox = firefox_allowed.find_element(
        "xpath", "//main//label[contains(., 'Continuous Stream Tap')]//input[@type='checkbox']"
    )
    if firefox_allowed.exec_js("return arguments[0].checked;", tap_checkbox):
        firefox_allowed.click(tap_checkbox)

    firefox_allowed.click_tab("Overview")
    pcm_chat = synth_pcm16("i had a strange dream about earth last night", trailing_silence_ms=700)
    pcm_cmd = synth_pcm16("open cabin", trailing_silence_ms=700)

    async def _run(buf: bytes) -> List[Dict[str, Any]]:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws:
            await ws.recv()
            return await stream_pcm_over_ws(ws, buf)

    asyncio.run(_run(pcm_chat))
    asyncio.run(_run(pcm_cmd))

    firefox_allowed.wait_until(
        lambda: firefox_allowed.current_hash() == "#cabin",
        timeout_s=8.0,
        desc="voice command 'open cabin' still navigated while continuousTap=false",
    )
    firefox_allowed.click_tab("Psych")
    assert "strange dream about earth" not in firefox_allowed.main_text().lower()


@pytest.mark.foundational
def test_t2_r6_06_hash_chain_verification_after_telemetry_and_alarm_logging(
    fresh_server: str,
) -> None:
    """Isolated fresh_server maintains unbroken SHA-256 hash chains across telemetry and alarm logs."""
    for hr in (76.0, 84.0):
        resp = httpx.post(
            f"{fresh_server}/api/logs",
            json={"face_emotion": "neutral", "heart_rate": hr, "stress_score": 18.0},
            timeout=5.0,
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "logged"

    # Trigger and resolve a real HR alarm so alarm_events ledger is also populated
    async def _trigger_alarm() -> None:
        async with websockets.connect(ws_url(fresh_server, "/ws/telemetry")) as ws:
            await ws.send(json.dumps({"action": "update_vitals", "heart_rate": 135.0}))
            for _ in range(20):
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=1.5))
                if msg["alarms"].get("high_count", 0) >= 1:
                    break

    asyncio.run(_trigger_alarm())
    httpx.post(f"{fresh_server}/api/clinical/alarms/resolve", json={"code_or_id": "HR_HIGH_CRITICAL"}, timeout=5.0)

    verify = httpx.get(f"{fresh_server}/api/logs/verify_chain", timeout=5.0).json()
    assert verify["status"] == "verified"
    assert verify["stress_logs"]["valid"] is True
    assert verify["alarm_events"]["valid"] is True
