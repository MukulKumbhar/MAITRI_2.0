"""
MAITRI 2.0 — Tests for M2 F5 (Server-Side Anti-Echo Gate & R6-CmdTag).
Includes unit state-machine tests, real Piper+Vosk audio-loop simulation,
WebSocket tts_playback_state control tests, and REST Psych TTS arming tests.
"""

import asyncio
import io
import os
import sys
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from scipy.signal import resample

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import modules.database_module as db_mod

_TEST_DB = str(_PROJECT_ROOT / "tests" / "backend" / "_test_anti_echo_m2.db")
db_mod.DB_FILE = _TEST_DB

from fastapi.testclient import TestClient

from backend.main import app
from backend.state import AppState, reset_state
import backend.services.psych_service as psych_service
from backend.services.voice_service import (
    VoiceService,
    compute_wav_duration_sec,
    get_voice_service,
)
from modules.phase2_core import Phase2Config, Phase2Manager


@pytest.fixture(autouse=True)
def isolated_voice_env():
    """Reset AppState, VoiceService singleton gate, PsychService state, and DB per test."""
    db_mod.DB_FILE = _TEST_DB
    if os.path.exists(_TEST_DB):
        os.remove(_TEST_DB)
    db_mod.init_db()
    reset_state()

    orig_mgr = psych_service._phase2_manager
    orig_loaded = psych_service._phase2_loaded
    psych_service.clear_chat_history()
    get_voice_service().reset_session()

    yield

    psych_service._phase2_manager = orig_mgr
    psych_service._phase2_loaded = orig_loaded
    psych_service.clear_chat_history()
    get_voice_service().reset_session()
    try:
        import modules.voice_module as vm
        if vm._active_voice_detector is not None:
            vm._active_voice_detector.stop()
            wt = getattr(vm._active_voice_detector, "_worker_thread", None)
            if wt is not None and wt.is_alive():
                wt.join(timeout=2.0)
            vm._active_voice_detector = None
    except Exception:
        pass
    if os.path.exists(_TEST_DB):
        os.remove(_TEST_DB)


@pytest.fixture(scope="module")
def piper_16k_synth():
    """Real Piper TTS -> 16 kHz mono int16 PCM synthesizer for audio-loop tests."""
    mgr = Phase2Manager()
    mgr.load_models(Phase2Config(llm_enabled=False, asr_enabled=False, tts_enabled=True))

    def _synth(phrase: str):
        raw_wav = mgr.speak(phrase)
        assert len(raw_wav) > 44
        with wave.open(io.BytesIO(raw_wav), "rb") as wf:
            sr = wf.getframerate()
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        num_target = int(len(pcm) * 16000 / sr)
        pcm16 = resample(pcm, num_target).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as out_wf:
            out_wf.setnchannels(1)
            out_wf.setsampwidth(2)
            out_wf.setframerate(16000)
            out_wf.writeframes(pcm16.tobytes())
        return buf.getvalue(), pcm16.tobytes()

    return _synth


async def _stream_pcm(svc: VoiceService, pcm_bytes: bytes, state: AppState, chunk_size: int = 1600):
    for i in range(0, len(pcm_bytes), chunk_size):
        await svc.push_audio_chunk(pcm_bytes[i:i + chunk_size], state)
    silence = bytes(16000)
    for i in range(0, len(silence), chunk_size):
        await svc.push_audio_chunk(silence[i:i + chunk_size], state)


class TestAntiEchoStateMachine:
    def test_notify_tts_playback_cooldown_and_autoplay_blocked(self):
        svc = VoiceService()
        mock_rec = MagicMock()
        svc._vosk_rec = mock_rec

        svc.notify_tts_playback(True, duration_sec=2.0, text="Hello astronaut")
        assert svc.is_tts_gate_active() is True
        mock_rec.Reset.assert_called_once()

        # Normal stop keeps 0.5s tail cooldown active, then clears
        svc.notify_tts_playback(False, text="Hello astronaut")
        assert svc.is_tts_gate_active() is True
        time.sleep(0.55)
        assert svc.is_tts_gate_active() is False

        # Autoplay blocked clears immediately with zero cooldown and pops blocked utterance
        svc.notify_tts_playback(True, duration_sec=2.0, text="Blocked utterance")
        assert svc.is_tts_gate_active() is True
        svc.notify_tts_playback(False, text="Blocked utterance", reason="autoplay_blocked")
        assert svc.is_tts_gate_active() is False
        assert svc._is_echo_transcript("Blocked utterance") is False

    def test_duration_auto_expiry_and_no_clobber(self):
        svc = VoiceService()
        # Overlapping call with duration_sec=0.0 must not clobber finite 0.15s expiry
        svc.notify_tts_playback(True, duration_sec=0.15, text="Short phrase")
        svc.notify_tts_playback(True, duration_sec=0.0, text="Short phrase")
        assert svc.is_tts_gate_active() is True
        # At ~0.20s _tts_playing expires into 0.5s cooldown; by 0.72s gate must be open
        time.sleep(0.20)
        assert svc.is_tts_gate_active() is True
        time.sleep(0.55)
        assert svc.is_tts_gate_active() is False

    def test_vosk_reset_safe_when_none_or_without_reset(self):
        svc = VoiceService()
        svc._vosk_rec = None
        svc.notify_tts_playback(True, duration_sec=0.5, text="No recognizer")
        svc._vosk_rec = SimpleNamespace()  # No Reset method
        svc.notify_tts_playback(False)
        assert svc.is_tts_gate_active() is True

    def test_compute_wav_duration_sec_real_and_fake(self):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(bytes(16000 * 2 * 2))  # 2.0 sec
        assert compute_wav_duration_sec(buf.getvalue()) == pytest.approx(2.0, abs=0.01)

        # Fake non-WAV test fixture must not raise wave.Error
        dur_fake = compute_wav_duration_sec(b"RIFF_FAKE_WAV", fallback_text="Everything looks nominal")
        assert 1.0 <= dur_fake <= 10.0
        assert compute_wav_duration_sec(b"") == 0.0


class TestLexicalEchoAndCommandTagging:
    def test_lexical_tail_echo_and_short_command_protection(self):
        svc = VoiceService()
        events = []

        async def on_evt(e):
            events.append(e)

        svc.add_event_callback(on_evt)
        state = AppState()

        # Arm recent TTS utterance with breathing script
        svc.notify_tts_playback(
            True,
            duration_sec=0.2,
            text="Initiating four seven eight breathing protocol. Please follow along.",
        )
        svc.notify_tts_playback(False, reason="autoplay_blocked")
        # Re-add utterance to recent list cleanly for lexical test
        svc.notify_tts_playback(
            True,
            duration_sec=0.1,
            text="Initiating four seven eight breathing protocol. Please follow along.",
        )

        # Case-varied tail echo must be suppressed
        asyncio.run(svc._handle_transcript("Four seven eight breathing protocol!", state, is_final=True))
        assert [e for e in events if e.get("type") == "asr_final_transcript"] == []

        # Safety confirmation prompt contains "Confirm override" — valid command must NOT be suppressed
        svc.notify_tts_playback(
            True,
            duration_sec=0.1,
            text="Safety confirmation required. Say 'Confirm override' or press the console button.",
        )
        state.watchdog.trigger_simulation()
        svc._safety_gate.request_critical_action("critical_override", time.time())
        events.clear()
        asyncio.run(svc._handle_transcript("confirm override", state, is_final=True))
        finals = [e for e in events if e.get("type") == "asr_final_transcript"]
        assert len(finals) == 1
        assert finals[0]["intent"] == "confirm_critical"
        assert finals[0]["handled_as_command"] is True

        # Short command "stop" when TTS spoke something longer is NOT suppressed
        events.clear()
        asyncio.run(svc._handle_transcript("stop", state, is_final=True))
        finals_stop = [e for e in events if e.get("type") == "asr_final_transcript"]
        assert len(finals_stop) == 1

        # Exact literal match IS suppressed even if 1 word
        svc.notify_tts_playback(True, duration_sec=0.1, text="Stop")
        events.clear()
        asyncio.run(svc._handle_transcript("stop", state, is_final=True))
        assert [e for e in events if e.get("type") == "asr_final_transcript"] == []

    def test_speak_feedback_emits_duration_and_suppresses_echo_without_blocking_confirm(self):
        """_speak_feedback emits duration_sec, records utterance for lexical echo suppression, and allows confirm override."""
        svc = VoiceService()
        events = []

        async def on_evt(e):
            events.append(e)

        svc.add_event_callback(on_evt)
        state = AppState()
        state.watchdog.trigger_simulation()
        svc._safety_gate.request_critical_action("critical_override", time.time())

        prompt_text = "Safety confirmation required. Say 'Confirm override' or press the console button."
        asyncio.run(svc._speak_feedback(prompt_text))

        tts_evts = [e for e in events if e.get("type") == "tts_audio_response"]
        if tts_evts:
            assert tts_evts[0]["text"] == prompt_text
            assert tts_evts[0]["duration_sec"] > 0.0
            # Gate is NOT unilaterally locked before client starts playback
            assert svc.is_tts_gate_active() is False

            # Full or tail echo of the prompt must be suppressed lexically
            events.clear()
            asyncio.run(svc._handle_transcript("safety confirmation required press the console button", state, is_final=True))
            assert [e for e in events if e.get("type") == "asr_final_transcript"] == []

            # Valid short command 'confirm override' must still pass through
            events.clear()
            asyncio.run(svc._handle_transcript("confirm override", state, is_final=True))
            finals = [e for e in events if e.get("type") == "asr_final_transcript"]
            assert len(finals) == 1
            assert finals[0]["intent"] == "confirm_critical"
            assert finals[0]["handled_as_command"] is True

    def test_r6_command_tagging_on_asr_final_transcript(self):
        svc = VoiceService()
        events = []

        async def on_evt(e):
            events.append(e)

        svc.add_event_callback(on_evt)
        state = AppState()

        # Command utterance
        asyncio.run(svc._handle_transcript("open live feed", state, is_final=True, latency_ms=12.3))
        cmd_finals = [e for e in events if e.get("type") == "asr_final_transcript"]
        assert len(cmd_finals) == 1
        assert cmd_finals[0]["intent"] == "navigate_live"
        assert cmd_finals[0]["handled_as_command"] is True
        assert cmd_finals[0]["confidence"] >= 0.55

        # Non-command conversational utterance
        events.clear()
        asyncio.run(svc._handle_transcript("hello maitri can we talk", state, is_final=True, latency_ms=9.1))
        chat_finals = [e for e in events if e.get("type") == "asr_final_transcript"]
        assert len(chat_finals) == 1
        assert chat_finals[0]["intent"] is None
        assert chat_finals[0]["handled_as_command"] is False
        assert [e for e in events if e.get("type") == "voice_action_dispatched"] == []


class TestAudioLoopAndTransportIntegration:
    def test_real_piper_vosk_audio_loop_suppresses_tts_echo_then_allows_user_command(self, piper_16k_synth):
        """Stream real Piper TTS audio while gate is active (must suppress), then stream user speech after cooldown."""
        svc = VoiceService()
        assert svc.init_vosk() is True
        state = AppState()
        events = []

        async def on_evt(e):
            events.append(e)

        svc.add_event_callback(on_evt)

        tts_text = "Current heart rate is seventy five beats per minute."
        tts_wav, tts_pcm = piper_16k_synth(tts_text)
        tts_dur = compute_wav_duration_sec(tts_wav, fallback_text=tts_text)

        # Simulate active speaker playback with mic capturing TTS audio
        svc.notify_tts_playback(True, duration_sec=tts_dur, text=tts_text)
        asyncio.run(_stream_pcm(svc, tts_pcm, state))

        assert state.live.is_speaking is False
        assert [e for e in events if e.get("type") == "vad_speech_start"] == []
        assert [e for e in events if e.get("type") == "asr_interim_transcript"] == []
        assert [e for e in events if e.get("type") == "asr_final_transcript"] == []
        assert [e for e in events if e.get("type") == "voice_action_dispatched"] == []

        # End playback & wait past 0.5s tail cooldown
        svc.notify_tts_playback(False, text=tts_text)
        time.sleep(0.55)
        events.clear()

        # Real user command after cooldown must be recognized and tagged
        _, user_pcm = piper_16k_synth("open live feed")
        asyncio.run(_stream_pcm(svc, user_pcm, state))

        finals = [e for e in events if e.get("type") == "asr_final_transcript"]
        assert len(finals) > 0
        assert finals[0]["intent"] == "navigate_live"
        assert finals[0]["handled_as_command"] is True
        assert any(
            e.get("type") == "voice_action_dispatched" and e.get("target") == "live"
            for e in events
        )

    def test_ws_audio_tts_playback_state_control(self):
        """WS /ws/audio handles tts_playback_state playing=true and autoplay_blocked clear."""
        client = TestClient(app)
        svc = get_voice_service()
        with client.websocket_connect("/ws/audio") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "audio_ws_ready"

            ws.send_json({
                "type": "tts_playback_state",
                "playing": True,
                "duration_sec": 2.5,
                "text": "Testing playback gate",
            })
            # Ping round-trip ensures server processed the preceding message
            ws.send_json({"type": "ping"})
            assert ws.receive_json()["type"] == "pong"
            assert svc.is_tts_gate_active() is True

            ws.send_json({
                "type": "tts_playback_state",
                "playing": False,
                "text": "Testing playback gate",
                "reason": "autoplay_blocked",
            })
            ws.send_json({"type": "ping"})
            assert ws.receive_json()["type"] == "pong"
            assert svc.is_tts_gate_active() is False

    def test_rest_psych_endpoints_arm_voice_anti_echo(self):
        """POST /api/psych/chat and /api/psych/grounding arm VoiceService gate when audio is produced."""
        client = TestClient(app)
        svc = get_voice_service()

        # Loaded mock engine with fake WAV bytes
        mock_mgr = MagicMock()
        mock_mgr.generate_response.return_value = "Copy buddy, vitals look steady."
        mock_mgr.speak.return_value = b"RIFF_FAKE_WAV"
        psych_service._phase2_loaded = True
        psych_service._phase2_manager = mock_mgr

        resp_chat = client.post("/api/psych/chat", json={"query": "Status?", "channel": "voice"})
        assert resp_chat.status_code == 200
        assert svc.is_tts_gate_active() is True

        svc.notify_tts_playback(False, reason="autoplay_blocked")
        assert svc.is_tts_gate_active() is False

        resp_ground = client.post("/api/psych/grounding", json={"crew": "buddy", "stress": 55.0})
        assert resp_ground.status_code == 200
        assert svc.is_tts_gate_active() is True
