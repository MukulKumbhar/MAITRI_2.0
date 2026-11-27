"""
Tier 4: Realistic Multi-Step Astronaut Cockpit E2E Scenarios (5 scenarios).

Each scenario exercises multiple requirements simultaneously across live `uvicorn`,
real offline models (Piper, Vosk, EfficientNet ONNX, Phi-3 GGUF), WebSockets,
SQLite hash chains, and real Headless Firefox Marionette.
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
@pytest.mark.requires_m2
@pytest.mark.requires_m3
def test_t4_scenario1_nominal_cold_boot_to_cockpit_checkin(
    fresh_server: str, launch_firefox: Any, synth_pcm16: Any
) -> None:
    """
    Scenario 1: Cold-boot cockpit -> auto camera/mic -> Psych neutral greeting
    -> grounding protocol -> voice 'show vitals' talkback with echo gate.
    """
    with launch_firefox(fresh_server, allow_media=True, start_path="/#overview") as browser:
        browser.install_error_probes()
        _install_ws_wiretap(browser)

        browser.wait_until(lambda: "CAM ON" in _cam_text(browser), timeout_s=10.0, desc="cold boot CAM ON")
        browser.wait_until(
            lambda: _mic_text(browser) in ("MIC ON", "TAP AUDIO"),
            timeout_s=10.0,
            desc="cold boot mic armed",
        )

        browser.click_tab("Psych")
        browser.wait_until(
            lambda: "buddy" in browser.main_text().lower(),
            timeout_s=6.0,
            desc="neutral buddy greeting",
        )
        _assert_clean_persona(browser.main_text())

        # REST grounding contract check + UI chat check-in
        g_resp = httpx.post(f"{fresh_server}/api/psych/grounding", json={}, timeout=15.0).json()
        assert set(g_resp.keys()) >= {"script", "audio_base64"}
        assert "buddy" in g_resp["script"].lower()
        _assert_clean_persona(g_resp["script"])
        wav_duration_from_b64(g_resp["audio_base64"])

        chat_input = browser.find_element("css selector", "input[placeholder*='type your message']")
        browser.send_keys(chat_input, "Cold boot check-in")
        browser.click(browser.find_element("xpath", "//main//button[contains(., 'Send')]"))
        browser.wait_until(
            lambda: "AI Talkback" in browser.body_text()
            and browser.exec_js(
                "const a = document.querySelector('main audio'); return Boolean(a && !a.muted && a.volume > 0);"
            ),
            timeout_s=12.0,
            desc="unmuted CabinAudioPlayer and inline <audio>",
        )

        # Voice command 'show vitals' after clearing gate
        pcm = synth_pcm16("show vitals", trailing_silence_ms=700)

        async def _cmd() -> List[Dict[str, Any]]:
            async with websockets.connect(ws_url(fresh_server, "/ws/audio")) as ws:
                await ws.recv()
                await ws.send(json.dumps({"type": "tts_playback_state", "playing": False, "reason": "autoplay_blocked"}))
                return await stream_pcm_over_ws(ws, pcm)

        events = asyncio.run(_cmd())
        assert any(
            e.get("type") == "asr_final_transcript"
            and e.get("intent") == "read_vitals"
            and e.get("handled_as_command") is True
            for e in events
        )
        assert browser.get_errors() == []


@pytest.mark.slow_llm
@pytest.mark.requires_m1
@pytest.mark.requires_m2
@pytest.mark.requires_m3
def test_t4_scenario2_hypercapnia_co2_crisis_across_tabs_with_phi3(
    heavy_llm_server: str, launch_firefox: Any
) -> None:
    """
    Scenario 2: Hypercapnia CO2=7.6 mmHg & HR=122 on Cabin -> IEC HIGH alarm ->
    Phi-3 Psych tab discusses CO2/HR neutrally & plays adapted TTS -> Medical alarm ack.
    """
    try:
        with launch_firefox(heavy_llm_server, allow_media=True, start_path="/#cabin") as browser:
            browser.install_error_probes()
            browser.wait_until(lambda: "CAM ON" in _cam_text(browser), timeout_s=10.0, desc="CAM ON")

            httpx.post(f"{heavy_llm_server}/api/clinical/environment", json={"cabin_co2": 7.6}, timeout=5.0)

            async def _set_hr() -> None:
                async with websockets.connect(ws_url(heavy_llm_server, "/ws/telemetry")) as ws:
                    await ws.send(json.dumps({"action": "update_vitals", "heart_rate": 122.0}))
                    for _ in range(15):
                        m = json.loads(await asyncio.wait_for(ws.recv(), timeout=1.5))
                        if m["vitals"]["heart_rate"] == 122.0:
                            break

            asyncio.run(_set_hr())

            wait_until(
                lambda: any(
                    a["code"] == "CO2_HIGH_CRITICAL"
                    for a in httpx.get(f"{heavy_llm_server}/api/clinical/alarms", timeout=3.0).json()["active"]
                ),
                timeout=5.0,
                desc="CO2_HIGH_CRITICAL alarm active",
            )
            browser.wait_until(
                lambda: "7.6 mmHg" in browser.main_text(),
                timeout_s=5.0,
                desc="CabinTab displays 7.6 mmHg CO2",
            )

            browser.click_tab("Psych")
            browser.wait_until(
                lambda: "7.6" in browser.main_text() and "122" in browser.main_text(),
                timeout_s=8.0,
                desc="SupportTab live pill displays CO2 7.6 and HR 122",
            )

            chat_input = browser.find_element("css selector", "input[placeholder*='type your message']")
            browser.send_keys(chat_input, "Please assess my cabin CO2 and heart rate right now.")
            browser.click(browser.find_element("xpath", "//main//button[contains(., 'Send')]"))

            browser.wait_until(
                lambda: len(browser.find_elements("css selector", "main audio")) >= 1
                and "AI Talkback" in browser.body_text(),
                timeout_s=45.0,
                desc="Phi-3 reply + audio rendered in SupportTab",
            )
            txt = browser.main_text()
            _assert_clean_persona(txt)
            assert any(kw in txt.lower() for kw in ("co2", "7.6", "122", "heart", "air", "cabin", "scrubber"))

            browser.click_tab("Medical")
            ack = httpx.post(
                f"{heavy_llm_server}/api/clinical/alarms/ack",
                json={"code_or_id": "CO2_HIGH_CRITICAL", "ack_by": "crew"},
                timeout=5.0,
            ).json()
            assert ack["status"] == "acknowledged"
            assert browser.get_errors() == []
    finally:
        httpx.post(f"{heavy_llm_server}/api/clinical/environment", json={"cabin_co2": 3.0}, timeout=5.0)
        for code in ("CO2_HIGH_CRITICAL", "HR_HIGH_WARN"):
            httpx.post(f"{heavy_llm_server}/api/clinical/alarms/resolve", json={"code_or_id": code}, timeout=3.0)


@pytest.mark.requires_m2
def test_t4_scenario3_eva_strain_watchdog_and_two_step_voice_override(
    firefox_allowed: MarionetteSession, clean_cockpit: str, face_jpeg_bytes: bytes, synth_pcm16: Any
) -> None:
    """
    Scenario 3: EVA strain replay + face inference -> watchdog CHECK_IN ->
    two-step voice override ('override incapacitation' -> 'confirm override') resets watchdog.
    """
    httpx.post(f"{clean_cockpit}/api/clinical/sensors/mode", json={"mode": "replay"}, timeout=5.0)
    httpx.post(
        f"{clean_cockpit}/api/clinical/sensors/scenario",
        json={"scenario": "eva_strain", "replay_speed": 8.0},
        timeout=5.0,
    )

    async def _push_face() -> None:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/video-crop")) as ws:
            await ws.recv()
            await ws.send(face_jpeg_bytes)
            res = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
            assert res["face_inference_result"] is True

    asyncio.run(_push_face())

    sim = httpx.post(f"{clean_cockpit}/api/watchdog/simulate", json={}, timeout=5.0).json()
    assert sim["state"] == "CHECK_IN"
    firefox_allowed.wait_until(
        lambda: "INACTIVITY" in firefox_allowed.body_text().upper() or "CHECK-IN" in firefox_allowed.body_text().upper(),
        timeout_s=5.0,
        desc="WatchdogBanner visible in Firefox",
    )

    pcm1 = synth_pcm16("override incapacitation", trailing_silence_ms=700)
    pcm2 = synth_pcm16("confirm override", trailing_silence_ms=700)

    async def _override() -> None:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws:
            await ws.recv()
            ev1 = await stream_pcm_over_ws(ws, pcm1, drain_timeout_s=2.5)
            assert any(e.get("type") == "safety_gate_challenge" for e in ev1)
            assert httpx.get(f"{clean_cockpit}/api/watchdog/status", timeout=5.0).json()["state"] == "CHECK_IN"

            await ws.send(json.dumps({"type": "tts_playback_state", "playing": False, "reason": "autoplay_blocked"}))
            ev2 = await stream_pcm_over_ws(ws, pcm2, drain_timeout_s=2.5)
            assert any(
                e.get("type") == "voice_action_dispatched" and e.get("action") == "critical_override_confirmed"
                for e in ev2
            )

    asyncio.run(_override())
    assert httpx.get(f"{clean_cockpit}/api/watchdog/status", timeout=5.0).json()["state"] == "NORMAL"


@pytest.mark.requires_m1
@pytest.mark.requires_m2
@pytest.mark.requires_m3
def test_t4_scenario4_continuous_voice_talkback_tab_hopping_workflow(
    firefox_allowed: MarionetteSession, clean_cockpit: str, synth_pcm16: Any
) -> None:
    """
    Scenario 4: Sensors -> voice 'open cognitive' (#neuro) -> voice 'open medical' (#medical)
    -> non-command speech triggers Psych talkback while staying on #medical -> voice 'open logs'
    -> verify SHA-256 log chain -> return to Psych with full history intact.
    """
    firefox_allowed.click_tab("Sensors")
    firefox_allowed.wait_until(
        lambda: "ACTIVE" in firefox_allowed.main_text() and "CAM ON" in _cam_text(firefox_allowed),
        timeout_s=8.0,
        desc="Sensors tab ACTIVE",
    )

    async def _voice_step(phrase: str, expect_cmd: bool) -> None:
        pcm = synth_pcm16(phrase, trailing_silence_ms=700)
        async with websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws:
            await ws.recv()
            await ws.send(json.dumps({"type": "tts_playback_state", "playing": False, "reason": "autoplay_blocked"}))
            ev = await stream_pcm_over_ws(ws, pcm, drain_timeout_s=2.5)
            finals = [e for e in ev if e.get("type") == "asr_final_transcript"]
            assert finals, f"No transcript for {phrase!r}"
            assert finals[0]["handled_as_command"] is expect_cmd

    asyncio.run(_voice_step("open cognitive", True))
    firefox_allowed.wait_until(lambda: firefox_allowed.current_hash() == "#neuro", timeout_s=8.0, desc="#neuro")

    asyncio.run(_voice_step("open medical", True))
    firefox_allowed.wait_until(lambda: firefox_allowed.current_hash() == "#medical", timeout_s=8.0, desc="#medical")

    asyncio.run(_voice_step("i had a strange dream about earth last night", False))
    firefox_allowed.wait_until(
        lambda: "AI Talkback" in firefox_allowed.body_text() and firefox_allowed.current_hash() == "#medical",
        timeout_s=12.0,
        desc="Psych AI Talkback played while staying on #medical",
    )

    asyncio.run(_voice_step("open logs", True))
    firefox_allowed.wait_until(lambda: firefox_allowed.current_hash() == "#logs", timeout_s=8.0, desc="#logs")

    log_res = httpx.post(
        f"{clean_cockpit}/api/logs",
        json={"face_emotion": "neutral", "heart_rate": 78.0, "stress_score": 21.0},
        timeout=5.0,
    ).json()
    assert log_res["status"] == "logged"
    chain = httpx.get(f"{clean_cockpit}/api/logs/verify_chain", timeout=5.0).json()
    assert chain["status"] == "verified"

    firefox_allowed.click_tab("Psych")
    txt = firefox_allowed.main_text().lower()
    assert "strange dream about earth" in txt
    assert "open cognitive" not in txt
    assert "open medical" not in txt
    assert "open logs" not in txt


@pytest.mark.requires_m2
@pytest.mark.requires_m3
def test_t4_scenario5_self_echo_storm_and_barge_in_recovery(
    firefox_allowed: MarionetteSession, clean_cockpit: str, synth_pcm16: Any
) -> None:
    """
    Scenario 5: Rapid 4-cycle TTS playback + speaker-bleed PCM storm emits 0 leaked
    echo transcripts and 0 spurious Psych turns, followed by clean recovery on real user speech.
    """
    firefox_allowed.click_tab("Psych")
    firefox_allowed.wait_until(
        lambda: "buddy" in firefox_allowed.main_text().lower(),
        timeout_s=6.0,
        desc="initial greeting ready",
    )

    pcm_bleed = synth_pcm16("i had a strange dream about earth last night", trailing_silence_ms=400)
    pcm_real = synth_pcm16("please tell me what you think about my situation", trailing_silence_ms=700)

    async def _storm_and_recover() -> List[Dict[str, Any]]:
        async with websockets.connect(ws_url(clean_cockpit, "/ws/audio")) as ws:
            await ws.recv()
            for cycle in range(4):
                await ws.send(
                    json.dumps(
                        {
                            "type": "tts_playback_state",
                            "playing": True,
                            "duration_sec": 3.0,
                            "text": f"Echo storm cycle {cycle}",
                        }
                    )
                )
                ev_storm = await stream_pcm_over_ws(
                    ws, pcm_bleed, delay_s=0.01, drain_timeout_s=0.35, stop_on_final=False
                )
                leaked = [e for e in ev_storm if e.get("type") == "asr_final_transcript"]
                assert leaked == [], f"Echo leaked in cycle {cycle}: {leaked}"

            # End playback and wait past 0.5s tail cooldown
            await ws.send(json.dumps({"type": "tts_playback_state", "playing": False}))
            await asyncio.sleep(0.75)

            # Real user utterance after storm
            return await stream_pcm_over_ws(ws, pcm_real, drain_timeout_s=2.5)

    recovery_events = asyncio.run(_storm_and_recover())
    finals = [e for e in recovery_events if e.get("type") == "asr_final_transcript"]
    assert len(finals) == 1
    assert finals[0]["handled_as_command"] is False

    firefox_allowed.wait_until(
        lambda: "what you think about my situation" in firefox_allowed.main_text().lower()
        and "AI Talkback" in firefox_allowed.body_text(),
        timeout_s=12.0,
        desc="clean single recovery utterance and talkback in SupportTab",
    )
    assert "strange dream about earth" not in firefox_allowed.main_text().lower()
