"""
Tier 3: Pairwise Combinatorial E2E Tests (15 tests covering all C(6,2)=15 pairs of R1–R6).
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Dict, List

import httpx
import pytest
import websockets

from tests.e2e.conftest import (
    stream_pcm_over_ws,
    wait_until,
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


def _cam_text(browser: MarionetteSession) -> str:
    return browser.get_text(browser.find_element("css selector", "[data-testid='header-camera-btn']")).strip()


def _mic_text(browser: MarionetteSession) -> str:
    return browser.get_text(browser.find_element("css selector", "[data-testid='header-mic-btn']")).strip()


def _install_ws_wiretap(browser: MarionetteSession) -> None:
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


@pytest.mark.requires_m1
def test_t3_01_pair_r1_r2_auto_startup_survives_cross_tab_navigation(
    firefox_allowed: MarionetteSession,
) -> None:
    """(R1, R2): Auto-started camera & mic on cold boot stay active across Overview -> Cardio -> Medical -> Sensors."""
    firefox_allowed.wait_until(lambda: "CAM ON" in _cam_text(firefox_allowed), timeout_s=10.0, desc="CAM ON")
    for tab in ("Overview", "Cardio", "Medical", "Sensors"):
        firefox_allowed.click_tab(tab)
        assert "CAM ON" in _cam_text(firefox_allowed)
        assert _mic_text(firefox_allowed) in ("MIC ON", "TAP AUDIO")

    firefox_allowed.wait_until(
        lambda: firefox_allowed.exec_js(
            "const v = document.querySelector('main video'); return Boolean(v && v.srcObject && v.srcObject.getVideoTracks().length > 0);"
        ),
        timeout_s=5.0,
        desc="live video preview on Sensors",
    )


@pytest.mark.requires_m1
@pytest.mark.requires_m2
def test_t3_02_pair_r1_r3_auto_started_sensors_feed_psych_health_context(
    firefox_allowed: MarionetteSession, clean_cockpit: str, face_jpeg_bytes: bytes
) -> None:
    """(R1, R3): Immediately after cold boot, live face/eye signals feed POST /api/psych/chat health_context."""
    firefox_allowed.wait_until(lambda: "CAM ON" in _cam_text(firefox_allowed), timeout_s=10.0, desc="CAM ON")

    async def _feed() -> None:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/video-crop")) as ws:
            await ws.recv()
            await ws.send(
                json.dumps(
                    {
                        "type": "eye_metrics",
                        "ear": 0.20,
                        "blink_rate": 25.0,
                        "fatigue_label": "Drowsy",
                        "fatigue_strain": 0.70,
                        "eye_available": True,
                    }
                )
            )
            await ws.send(face_jpeg_bytes)
            await asyncio.wait_for(ws.recv(), timeout=5.0)

    asyncio.run(_feed())
    res = httpx.post(
        f"{clean_cockpit}/api/psych/chat",
        json={"query": "how is my fatigue right now", "channel": "text"},
        timeout=15.0,
    ).json()
    hc = res["health_context"]
    assert hc["eye"]["fatigue_label"] == "Drowsy"
    assert hc["eye"]["ear"] == pytest.approx(0.20, abs=0.01)
    assert "Drowsy" in res["reply"]


@pytest.mark.requires_m1
@pytest.mark.requires_m3
def test_t3_03_pair_r1_r4_cold_boot_support_starts_sensors_and_shows_neutral_greeting(
    clean_cockpit: str, launch_firefox: Any
) -> None:
    """(R1, R4): Cold boot directly on #support starts camera/mic AND renders neutral 'buddy' greeting."""
    with launch_firefox(clean_cockpit, allow_media=True, start_path="/#support") as browser:
        browser.install_error_probes()
        browser.wait_until(lambda: "CAM ON" in _cam_text(browser), timeout_s=10.0, desc="CAM ON on #support")
        browser.wait_until(
            lambda: _mic_text(browser) in ("MIC ON", "TAP AUDIO"),
            timeout_s=10.0,
            desc="mic armed on #support",
        )
        browser.wait_until(
            lambda: "buddy" in browser.main_text().lower(),
            timeout_s=5.0,
            desc="neutral buddy greeting",
        )
        _assert_clean_persona(browser.main_text())
        assert browser.get_errors() == []


@pytest.mark.requires_m1
@pytest.mark.requires_m3
def test_t3_04_pair_r1_r5_auto_boot_ws_gates_talkback_playback(
    firefox_allowed: MarionetteSession,
) -> None:
    """(R1, R5): Auto-booted cockpit plays Psych TTS unmuted while emitting tts_playback_state."""
    firefox_allowed.wait_until(lambda: "CAM ON" in _cam_text(firefox_allowed), timeout_s=10.0, desc="CAM ON")
    _install_ws_wiretap(firefox_allowed)
    firefox_allowed.click_tab("Psych")

    chat_input = firefox_allowed.find_element("css selector", "input[placeholder*='type your message']")
    firefox_allowed.send_keys(chat_input, "Startup talkback echo check")
    send_btn = firefox_allowed.find_element("xpath", "//main//button[contains(., 'Send')]")
    firefox_allowed.click(send_btn)

    firefox_allowed.wait_until(
        lambda: "AI Talkback" in firefox_allowed.body_text()
        and any("tts_playback_state" in raw for raw in (firefox_allowed.exec_js("return window.__e2e_ws_sent || [];") or [])),
        timeout_s=12.0,
        desc="talkback banner and tts_playback_state emission",
    )


@pytest.mark.requires_m1
@pytest.mark.requires_m3
def test_t3_05_pair_r1_r6_cold_boot_overview_supports_voice_nav_and_psych_talkback(
    firefox_allowed: MarionetteSession, clean_cockpit: str, synth_pcm16: Any
) -> None:
    """(R1, R6): From cold boot on #overview, voice command navigates to #cabin and non-command speech triggers Psych."""
    firefox_allowed.wait_until(lambda: "CAM ON" in _cam_text(firefox_allowed), timeout_s=10.0, desc="CAM ON")

    async def _send_pcm(phrase: str) -> None:
        pcm = synth_pcm16(phrase, trailing_silence_ms=700)
        async with websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws:
            await ws.recv()
            await stream_pcm_over_ws(ws, pcm)

    asyncio.run(_send_pcm("open cabin"))
    firefox_allowed.wait_until(
        lambda: firefox_allowed.current_hash() == "#cabin",
        timeout_s=8.0,
        desc="voice nav to #cabin after cold boot",
    )

    # Clear server TTS window from nav feedback before speaking non-command utterance
    async def _clear_and_speak() -> None:
        pcm = synth_pcm16("i had a strange dream about earth last night", trailing_silence_ms=700)
        async with websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws:
            await ws.recv()
            await ws.send(json.dumps({"type": "tts_playback_state", "playing": False, "reason": "autoplay_blocked"}))
            await stream_pcm_over_ws(ws, pcm)

    asyncio.run(_clear_and_speak())
    firefox_allowed.wait_until(
        lambda: "AI Talkback" in firefox_allowed.body_text() and firefox_allowed.current_hash() == "#cabin",
        timeout_s=12.0,
        desc="Psych talkback triggered while on #cabin",
    )


@pytest.mark.requires_m2
@pytest.mark.requires_m3
def test_t3_06_pair_r2_r3_off_sensors_vision_and_co2_reflected_in_psych_ai(
    firefox_allowed: MarionetteSession, clean_cockpit: str, face_jpeg_bytes: bytes
) -> None:
    """(R2, R3): Off-Sensors updates on Cabin tab (face crop, EAR, CO2=6.8) feed Psych AI & SupportTab."""
    firefox_allowed.click_tab("Cabin")
    httpx.post(f"{clean_cockpit}/api/clinical/environment", json={"cabin_co2": 6.8}, timeout=5.0)

    async def _push_vision() -> None:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/video-crop")) as ws:
            await ws.recv()
            await ws.send(
                json.dumps(
                    {
                        "type": "eye_metrics",
                        "ear": 0.19,
                        "blink_rate": 26.0,
                        "fatigue_label": "Fatigued",
                        "fatigue_strain": 0.78,
                        "eye_available": True,
                    }
                )
            )
            await ws.send(face_jpeg_bytes)
            await asyncio.wait_for(ws.recv(), timeout=5.0)

    asyncio.run(_push_vision())
    firefox_allowed.click_tab("Psych")
    firefox_allowed.wait_until(
        lambda: "6.8" in firefox_allowed.main_text() and "Fatigued" in firefox_allowed.main_text(),
        timeout_s=8.0,
        desc="SupportTab shows CO2 6.8 and Fatigued",
    )

    chat_input = firefox_allowed.find_element("css selector", "input[placeholder*='type your message']")
    firefox_allowed.send_keys(chat_input, "Check my cabin and fatigue")
    send_btn = firefox_allowed.find_element("xpath", "//main//button[contains(., 'Send')]")
    firefox_allowed.click(send_btn)
    firefox_allowed.wait_until(
        lambda: "6.8" in firefox_allowed.main_text() and "Fatigued" in firefox_allowed.main_text(),
        timeout_s=10.0,
        desc="Psych reply mentions 6.8 CO2 and Fatigued",
    )


@pytest.mark.requires_m1
@pytest.mark.requires_m2
@pytest.mark.requires_m3
def test_t3_07_pair_r2_r4_continuous_sensors_with_neutral_grounding(
    firefox_allowed: MarionetteSession, clean_cockpit: str
) -> None:
    """(R2, R4): Off-Sensors tab switching keeps CAM ON while grounding button uses neutral 'buddy'."""
    async def _raise_stress() -> None:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/telemetry")) as ws:
            await ws.send(json.dumps({"action": "update_vitals", "heart_rate": 150.0, "spo2": 87.0}))
            for _ in range(15):
                m = json.loads(await asyncio.wait_for(ws.recv(), timeout=1.5))
                if m["vitals"]["heart_rate"] == 150.0:
                    break

    asyncio.run(_raise_stress())
    firefox_allowed.click_tab("Sensors")
    firefox_allowed.click_tab("Psych")
    assert "CAM ON" in _cam_text(firefox_allowed)

    g_btn = firefox_allowed.wait_until(
        lambda: firefox_allowed.find_element("xpath", "//main//button[contains(., 'Grounding') or contains(., '4-7-8')]"),
        timeout_s=8.0,
        desc="Grounding button visible",
    )
    firefox_allowed.click(g_btn)
    firefox_allowed.wait_until(
        lambda: "buddy" in firefox_allowed.main_text().lower()
        and "4-7-8 breathing protocol" in firefox_allowed.main_text().lower(),
        timeout_s=10.0,
        desc="neutral buddy grounding script in DOM",
    )
    _assert_clean_persona(firefox_allowed.main_text())


@pytest.mark.requires_m1
@pytest.mark.requires_m3
def test_t3_08_pair_r2_r5_continuous_mic_on_cardio_gates_cabin_audio_echo(
    firefox_allowed: MarionetteSession, clean_cockpit: str, synth_pcm16: Any
) -> None:
    """(R2, R5): On Cardio tab with sensors active, voice command triggers unmuted AI talkback without dropping CAM ON."""
    firefox_allowed.click_tab("Cardio")
    _install_ws_wiretap(firefox_allowed)
    pcm = synth_pcm16("show vitals", trailing_silence_ms=700)

    async def _run() -> None:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws:
            await ws.recv()
            await stream_pcm_over_ws(ws, pcm)

    asyncio.run(_run())
    firefox_allowed.wait_until(
        lambda: "AI Talkback" in firefox_allowed.body_text()
        and any("tts_playback_state" in raw for raw in (firefox_allowed.exec_js("return window.__e2e_ws_sent || [];") or [])),
        timeout_s=10.0,
        desc="AI Talkback and playback state over Cardio tab",
    )
    assert "CAM ON" in _cam_text(firefox_allowed)


@pytest.mark.requires_m1
@pytest.mark.requires_m3
def test_t3_09_pair_r2_r6_vision_and_eye_stream_across_tab_hopping_with_psych_chat(
    firefox_allowed: MarionetteSession, clean_cockpit: str, face_jpeg_bytes: bytes
) -> None:
    """(R2, R6): Continuous sensor stream + Psych chat persist while hopping Neuro -> Logs -> Psych."""
    firefox_allowed.click_tab("Psych")
    chat_input = firefox_allowed.find_element("css selector", "input[placeholder*='type your message']")
    firefox_allowed.send_keys(chat_input, "Pair R2-R6 continuity marker")
    firefox_allowed.click(firefox_allowed.find_element("xpath", "//main//button[contains(., 'Send')]"))
    firefox_allowed.wait_until(
        lambda: "Pair R2-R6 continuity marker" in firefox_allowed.main_text(),
        timeout_s=8.0,
        desc="chat message rendered",
    )

    firefox_allowed.click_tab("Neuro")

    async def _push() -> None:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/video-crop")) as ws:
            await ws.recv()
            await ws.send(json.dumps({"type": "eye_metrics", "ear": 0.23, "fatigue_label": "Mild Strain", "eye_available": True}))
            await ws.send(face_jpeg_bytes)
            await asyncio.wait_for(ws.recv(), timeout=5.0)

    asyncio.run(_push())
    firefox_allowed.click_tab("Logs")
    firefox_allowed.click_tab("Psych")
    assert "Pair R2-R6 continuity marker" in firefox_allowed.main_text()
    assert "Mild Strain" in firefox_allowed.main_text()
    assert "CAM ON" in _cam_text(firefox_allowed)


@pytest.mark.slow_llm
@pytest.mark.requires_m2
def test_t3_10_pair_r3_r4_phi3_crisis_response_adapts_without_rank_or_surname(
    heavy_llm_server: str,
) -> None:
    """(R3, R4): Under HR=130 & CO2=7.2, Phi-3 adapts to crisis with zero Sharma/Cdr/Commander."""
    try:
        httpx.post(f"{heavy_llm_server}/api/clinical/environment", json={"cabin_co2": 7.2}, timeout=5.0)

        async def _set() -> None:
            async with websockets.connect(ws_url(heavy_llm_server, "/ws/telemetry")) as ws:
                await ws.send(json.dumps({"action": "update_vitals", "heart_rate": 130.0}))
                for _ in range(15):
                    m = json.loads(await asyncio.wait_for(ws.recv(), timeout=1.5))
                    if m["vitals"]["heart_rate"] == 130.0:
                        break

        asyncio.run(_set())
        res = httpx.post(
            f"{heavy_llm_server}/api/psych/chat",
            json={"query": "Hey buddy, how are my vitals and cabin CO2?", "channel": "text"},
            timeout=60.0,
        ).json()
        assert res["engine_mode"] == "phi3_live"
        assert res["health_context"]["speech_adaptation"]["pace"] == "calm_slow"
        _assert_clean_persona(res["reply"])
    finally:
        httpx.post(f"{heavy_llm_server}/api/clinical/environment", json={"cabin_co2": 3.0}, timeout=5.0)


@pytest.mark.requires_m2
@pytest.mark.requires_m3
def test_t3_11_pair_r3_r5_high_stress_adaptive_tts_does_not_echo_loop(
    firefox_allowed: MarionetteSession, clean_cockpit: str, synth_pcm16: Any
) -> None:
    """(R3, R5): High-stress adaptive TTS talkback suppresses speaker bleed without spawning echo turns."""
    httpx.post(f"{clean_cockpit}/api/clinical/environment", json={"cabin_co2": 7.4}, timeout=5.0)
    firefox_allowed.click_tab("Psych")

    chat_input = firefox_allowed.find_element("css selector", "input[placeholder*='type your message']")
    firefox_allowed.send_keys(chat_input, "Report my CO2 stress")
    firefox_allowed.click(firefox_allowed.find_element("xpath", "//main//button[contains(., 'Send')]"))
    firefox_allowed.wait_until(
        lambda: "7.4" in firefox_allowed.main_text() and "AI Talkback" in firefox_allowed.body_text(),
        timeout_s=12.0,
        desc="high-stress reply & talkback active",
    )

    # Simulate speaker bleed back into /ws/audio while adaptive TTS playback is active
    pcm_bleed = synth_pcm16("i had a strange dream about earth last night", trailing_silence_ms=500)

    async def _bleed() -> List[Dict[str, Any]]:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws:
            await ws.recv()
            return await stream_pcm_over_ws(
                ws, pcm_bleed, delay_s=0.015, drain_timeout_s=0.8, stop_on_final=False
            )

    events = asyncio.run(_bleed())
    finals = [e for e in events if e.get("type") == "asr_final_transcript"]
    assert finals == [], f"Bleed during adaptive TTS playback should be suppressed, got {finals}"


@pytest.mark.requires_m2
@pytest.mark.requires_m3
def test_t3_12_pair_r3_r6_health_updates_on_cabin_reflected_in_psych_from_medical(
    firefox_allowed: MarionetteSession, clean_cockpit: str, synth_pcm16: Any
) -> None:
    """(R3, R6): Health updates made on Cabin reflect in Psych reply generated while on Medical tab."""
    firefox_allowed.click_tab("Cabin")
    httpx.post(f"{clean_cockpit}/api/clinical/environment", json={"cabin_co2": 6.9}, timeout=5.0)

    async def _set_hr() -> None:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/telemetry")) as ws:
            await ws.send(json.dumps({"action": "update_vitals", "heart_rate": 134.0}))
            for _ in range(15):
                m = json.loads(await asyncio.wait_for(ws.recv(), timeout=1.5))
                if m["vitals"]["heart_rate"] == 134.0:
                    break

    asyncio.run(_set_hr())
    firefox_allowed.click_tab("Medical")

    pcm = synth_pcm16("please tell me what you think about my situation", trailing_silence_ms=700)

    async def _speak() -> None:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws:
            await ws.recv()
            await stream_pcm_over_ws(ws, pcm)

    asyncio.run(_speak())
    firefox_allowed.wait_until(
        lambda: "AI Talkback" in firefox_allowed.body_text() and firefox_allowed.current_hash() == "#medical",
        timeout_s=12.0,
        desc="Psych talkback generated while on Medical",
    )

    firefox_allowed.click_tab("Psych")
    firefox_allowed.wait_until(
        lambda: "134" in firefox_allowed.main_text() and "6.9" in firefox_allowed.main_text(),
        timeout_s=6.0,
        desc="Psych reply in history reflects HR=134 and CO2=6.9",
    )


@pytest.mark.requires_m2
@pytest.mark.requires_m3
def test_t3_13_pair_r4_r5_neutral_grounding_audio_does_not_echo_loop(
    clean_cockpit: str, synth_pcm16: Any
) -> None:
    """(R4, R5): Neutral grounding TTS arms echo suppression and lexical filter on its neutral script."""
    res = httpx.post(f"{clean_cockpit}/api/psych/grounding", json={}, timeout=15.0).json()
    assert "buddy" in res["script"].lower()
    _assert_clean_persona(res["script"])
    assert res["audio_base64"]

    pcm_echo = synth_pcm16("initiating four seven eight breathing protocol for buddy", trailing_silence_ms=700)

    async def _run() -> List[Dict[str, Any]]:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws:
            await ws.recv()
            # Even if playback ends right away, lexical filter blocks echo of grounding script
            await ws.send(json.dumps({"type": "tts_playback_state", "playing": False, "text": res["script"]}))
            await asyncio.sleep(0.7)
            return await stream_pcm_over_ws(
                ws, pcm_echo, delay_s=0.015, drain_timeout_s=0.9, stop_on_final=False
            )

    events = asyncio.run(_run())
    assert not any(e.get("type") == "asr_final_transcript" for e in events)


@pytest.mark.requires_m3
def test_t3_14_pair_r4_r6_neutral_greeting_persists_across_tabs_and_voice_speech(
    firefox_allowed: MarionetteSession, clean_cockpit: str, synth_pcm16: Any
) -> None:
    """(R4, R6): Clean neutral greeting stays intact across Psych -> Overview -> non-command voice -> Psych."""
    firefox_allowed.click_tab("Psych")
    firefox_allowed.wait_until(lambda: "buddy" in firefox_allowed.main_text().lower(), timeout_s=5.0, desc="buddy greeting")
    _assert_clean_persona(firefox_allowed.main_text())

    firefox_allowed.click_tab("Overview")
    pcm = synth_pcm16("i had a strange dream about earth last night", trailing_silence_ms=700)

    async def _speak() -> None:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws:
            await ws.recv()
            await stream_pcm_over_ws(ws, pcm)

    asyncio.run(_speak())
    firefox_allowed.wait_until(lambda: "AI Talkback" in firefox_allowed.body_text(), timeout_s=12.0, desc="talkback")

    firefox_allowed.click_tab("Psych")
    txt = firefox_allowed.main_text()
    assert "buddy" in txt.lower()
    assert "strange dream about earth" in txt.lower()
    _assert_clean_persona(txt)


@pytest.mark.requires_m2
@pytest.mark.requires_m3
def test_t3_15_pair_r5_r6_alternating_commands_and_psych_speech_on_medical_tab(
    firefox_allowed: MarionetteSession, clean_cockpit: str, synth_pcm16: Any
) -> None:
    """(R5, R6): Voice command ('open medical') is echo-gated & switches tab, then non-command speech routes to Psych."""
    pcm_cmd = synth_pcm16("open medical", trailing_silence_ms=700)
    pcm_chat = synth_pcm16("please tell me what you think about my situation", trailing_silence_ms=700)

    async def _run() -> None:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws:
            await ws.recv()
            ev1 = await stream_pcm_over_ws(ws, pcm_cmd)
            assert any(e.get("type") == "asr_final_transcript" and e.get("handled_as_command") is True for e in ev1)

            # Clear command TTS gate (simulating browser playback completion) and wait cooldown
            await ws.send(json.dumps({"type": "tts_playback_state", "playing": False}))
            await asyncio.sleep(0.75)

            ev2 = await stream_pcm_over_ws(ws, pcm_chat)
            assert any(e.get("type") == "asr_final_transcript" and e.get("handled_as_command") is False for e in ev2)

    asyncio.run(_run())
    firefox_allowed.wait_until(
        lambda: firefox_allowed.current_hash() == "#medical" and "AI Talkback" in firefox_allowed.body_text(),
        timeout_s=12.0,
        desc="browser on #medical with Psych AI Talkback",
    )
    firefox_allowed.click_tab("Psych")
    txt = firefox_allowed.main_text().lower()
    assert "open medical" not in txt
    assert "what you think about my situation" in txt
