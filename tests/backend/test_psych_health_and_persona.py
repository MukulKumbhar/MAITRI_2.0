"""
MAITRI 2.0 — Tests for M2 F3 (Health-Aware Psych AI Context & Speech Adaptation)
and F4 (Clean Neutral Psych Greeting & Rank/Surname Sanitization).
"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import modules.database_module as db_mod

_TEST_DB = str(_PROJECT_ROOT / "tests" / "backend" / "_test_psych_m2.db")
db_mod.DB_FILE = _TEST_DB

from fastapi.testclient import TestClient

from backend.main import app
from backend.state import AppState, get_state, reset_state
import backend.services.psych_service as psych_service
from backend.services.voice_service import get_voice_service
from modules.phase2_core import Phase2Config, Phase2Manager


@pytest.fixture(autouse=True)
def isolated_psych_env():
    """Reset AppState, Psych rolling history, Phase2Manager, VoiceService gate, and test DB."""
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
    if os.path.exists(_TEST_DB):
        os.remove(_TEST_DB)


class TestHealthContextAndProsody:
    def test_build_health_context_recomputes_live_vitals_without_telemetry_loop(self):
        """Updating vitals/CO2/alarms/watchdog/CUSUM directly must reflect without stale cached HRV."""
        state = AppState()
        # Cached AppState HRV defaults are rmssd=42.0, sdnn=55.0, baevsky_index=95.0, respiratory_rate=14.0
        state.heart_rate = 135.0
        state.spo2 = 87.0
        state.temperature = 38.4
        state.manual_rmssd = 14.0
        state.manual_sdnn = 22.0
        state.manual_baevsky_index = 410.0
        state.manual_respiratory_rate = 24.0
        state.cabin_co2 = 6.5
        state.fusion.last_stress = 76.0
        state.fusion.last_emotion = "fear"
        state.fusion.baseline.is_calibrated = True
        state.fusion.baseline.cusum_drift["vitals_strain"] = True
        with state.live.face_lock:
            state.live.face_emotion = "fear"
            state.live.emotion_probs = {"fear": 0.8, "neutral": 0.2}
            state.live.face_confidence = 0.9
            state.live.face_quality = 0.85
            state.live.ear = 0.19
            state.live.blink_rate = 26.0
            state.live.fatigue_label = "Drowsy"
            state.live.fatigue_strain = 0.6
        state.alarm_manager.raise_alarm("HR_HIGH_CRITICAL", "HIGH", "Critical tachycardia", "cardiorespiratory")
        state.watchdog.trigger_simulation()

        ctx = psych_service.build_health_context(state)

        assert ctx["vitals"]["heart_rate"] == pytest.approx(135.0)
        assert ctx["vitals"]["spo2"] == pytest.approx(87.0)
        assert ctx["vitals"]["rmssd"] == pytest.approx(14.0)  # NOT stale 42.0
        assert ctx["vitals"]["sdnn"] == pytest.approx(22.0)  # NOT stale 55.0
        assert ctx["vitals"]["baevsky_index"] == pytest.approx(410.0)
        assert ctx["vitals"]["respiratory_rate"] == pytest.approx(24.0)
        assert ctx["vitals"]["status"] == "Critical"
        assert ctx["cabin"]["co2_mmhg"] == pytest.approx(6.5)
        assert ctx["cabin"]["co2_risk_level"] == "HIGH"
        assert ctx["eye"]["fatigue_label"] == "Drowsy"
        assert ctx["alarms"]["total_active"] >= 1
        assert ctx["alarms"]["high_count"] >= 1
        assert ctx["watchdog"]["state"] == "CHECK_IN"
        assert "vitals_strain" in ctx["cusum_drift"]["active_channels"]
        assert "135 bpm" in ctx["summary_text"]
        assert "6.5 mmHg" in ctx["summary_text"]
        assert "HR_HIGH_CRITICAL" in ctx["summary_text"]

    def test_build_health_context_guards_partial_mock_state(self):
        """Partial mock states missing live/fusion/alarm_manager/watchdog must not raise AttributeError."""
        partial = SimpleNamespace(heart_rate=75.0, spo2=98.0, temperature=36.6, cabin_co2=2.5)
        ctx = psych_service.build_health_context(partial)
        assert ctx["vitals"]["heart_rate"] == pytest.approx(75.0)
        assert ctx["vitals"]["spo2"] == pytest.approx(98.0)
        assert ctx["alarms"]["total_active"] == 0
        assert ctx["watchdog"]["state"] == "NORMAL"
        assert ctx["speech_adaptation"]["pace"] == "nominal"

    def test_speech_prosody_adaptation_and_piper_synthesis_config(self):
        """Prosody adapts length_scale across nominal, measured, calm_slow, and alert_crisp."""
        nominal = psych_service.compute_speech_prosody({
            "fusion": {"stress_pct": 15.0, "dominant_emotion": "neutral"},
            "vitals": {"status": "Normal"},
            "cabin": {"co2_risk_level": "NOMINAL"},
            "alarms": {"high_count": 0, "total_active": 0},
            "watchdog": {"state": "NORMAL"},
            "cusum_drift": {"active_channels": []},
            "eye": {"fatigue_label": "Normal"},
        })
        assert nominal["pace"] == "nominal"
        assert nominal["length_scale"] == pytest.approx(1.0)

        measured = psych_service.compute_speech_prosody({
            "fusion": {"stress_pct": 45.0, "dominant_emotion": "neutral"},
            "vitals": {"status": "Normal"},
            "cabin": {"co2_risk_level": "NOMINAL"},
            "alarms": {"high_count": 0, "total_active": 0},
            "watchdog": {"state": "NORMAL"},
            "cusum_drift": {"active_channels": []},
            "eye": {"fatigue_label": "Normal"},
        })
        assert measured["pace"] == "measured"
        assert measured["length_scale"] == pytest.approx(1.08)

        calm_slow = psych_service.compute_speech_prosody({
            "fusion": {"stress_pct": 72.0, "dominant_emotion": "fear"},
            "vitals": {"status": "Normal"},
            "cabin": {"co2_risk_level": "NOMINAL"},
            "alarms": {"high_count": 0, "total_active": 0},
            "watchdog": {"state": "NORMAL"},
            "cusum_drift": {"active_channels": []},
            "eye": {"fatigue_label": "Normal"},
        })
        assert calm_slow["pace"] == "calm_slow"
        assert calm_slow["length_scale"] == pytest.approx(1.18)

        alert_crisp = psych_service.compute_speech_prosody({
            "fusion": {"stress_pct": 18.0, "dominant_emotion": "neutral"},
            "vitals": {"status": "Normal"},
            "cabin": {"co2_risk_level": "NOMINAL"},
            "alarms": {"high_count": 0, "total_active": 0},
            "watchdog": {"state": "NORMAL"},
            "cusum_drift": {"active_channels": []},
            "eye": {"fatigue_label": "Drowsy"},
        })
        assert alert_crisp["pace"] == "alert_crisp"
        assert alert_crisp["length_scale"] == pytest.approx(0.95)

        # Verify Phase2Manager.speak forwards SynthesisConfig when length_scale is provided
        mgr = Phase2Manager()
        mock_piper = MagicMock()
        mgr._piper = mock_piper

        mgr.speak("Test nominal")
        assert "syn_config" not in mock_piper.synthesize_wav.call_args.kwargs

        mgr.speak("Test calm", length_scale=1.18)
        syn_cfg = mock_piper.synthesize_wav.call_args.kwargs["syn_config"]
        assert syn_cfg.length_scale == pytest.approx(1.18)

        # Verify real Piper ONNX produces slower (longer) WAV at 1.25 vs 0.85 when model exists
        onnx_path = _PROJECT_ROOT / "models" / "piper_voice" / "en_US-lessac-medium.onnx"
        if onnx_path.exists():
            real_mgr = Phase2Manager()
            real_mgr.load_models(Phase2Config(llm_enabled=False, asr_enabled=False, tts_enabled=True))
            wav_fast = real_mgr.speak("Breath steady and focus.", length_scale=0.85)
            wav_slow = real_mgr.speak("Breath steady and focus.", length_scale=1.25)
            assert len(wav_slow) > len(wav_fast)


class TestPsychChatAndNeutralPersona:
    def test_psych_chat_standby_health_aware_and_neutral(self):
        """Standby response preserves 'not initialized', reflects live health, and avoids ranks/surnames."""
        psych_service._phase2_loaded = False
        psych_service._phase2_manager = None

        state = get_state()
        state.heart_rate = 128.0
        state.spo2 = 91.0
        state.cabin_co2 = 5.4
        state.fusion.last_stress = 71.0
        state.fusion.last_emotion = "fear"
        state.alarm_manager.raise_alarm("CO2_HIGH", "HIGH", "CO2 elevated", "eclss")

        client = TestClient(app)
        resp = client.post("/api/psych/chat", json={"query": "How are my vitals right now?", "channel": "text"})
        assert resp.status_code == 200
        data = resp.json()

        assert data["engine_mode"] == "offline_standby"
        assert "not initialized" in data["reply"].lower()
        assert "128" in data["reply"]
        assert "91.0%" in data["reply"]
        assert "5.4" in data["reply"]
        assert "71.0%" in data["reply"]
        assert data["health_context"]["vitals"]["heart_rate"] == pytest.approx(128.0)
        assert data["health_context"]["cabin"]["co2_risk_level"] == "HIGH"
        assert data["health_context"]["speech_adaptation"]["length_scale"] == pytest.approx(1.18)
        low_reply = data["reply"].lower()
        for forbidden in ("sharma", "cdr", "commander", "nair", "rao"):
            assert forbidden not in low_reply

    def test_psych_chat_online_passes_vitals_history_and_neutral_name(self):
        """Loaded Psych chat forwards vitals_summary, normalized history, prosody, and neutral 'buddy'."""
        state = get_state()
        state.active_crew = "Cdr. A. Sharma (Pilot / CMO)"
        state.heart_rate = 112.0
        state.cabin_co2 = 4.5
        state.fusion.last_stress = 68.0
        state.fusion.last_emotion = "fear"

        mock_mgr = MagicMock()
        mock_mgr.generate_response.return_value = "Hey buddy, your heart rate is 112 bpm. Let us slow your breathing."
        mock_mgr.speak.return_value = b"RIFF_FAKE_WAV"
        psych_service._phase2_loaded = True
        psych_service._phase2_manager = mock_mgr

        client = TestClient(app)
        resp = client.post(
            "/api/psych/chat",
            json={
                "query": "Can you check my status?",
                "channel": "voice",
                "history": [
                    {"role": "user", "text": "I have a slight headache"},
                    {"role": "assistant", "text": "Checking cabin CO2 now."},
                ],
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["engine_mode"] == "phi3_live"
        assert data["emotion"] == "fear"
        assert data["stress_pct"] == pytest.approx(68.0)
        assert "health_context" in data

        gen_kwargs = mock_mgr.generate_response.call_args.kwargs
        assert gen_kwargs["astronaut_name"] == "buddy"
        assert "sharma" not in gen_kwargs["astronaut_name"].lower()
        assert "112 bpm" in gen_kwargs["vitals_summary"]
        assert "4.5 mmHg" in gen_kwargs["vitals_summary"]
        assert gen_kwargs["chat_history"] == [
            {"role": "user", "content": "I have a slight headache"},
            {"role": "assistant", "content": "Checking cabin CO2 now."},
        ]

        speak_kwargs = mock_mgr.speak.call_args.kwargs
        assert speak_kwargs["length_scale"] == pytest.approx(1.18)

    def test_psych_chat_1arg_speak_stub_backward_compatibility(self):
        """Custom 1-arg speak(text) callable without length_scale must still work cleanly."""
        mock_mgr = MagicMock()
        mock_mgr.generate_response = lambda **kw: "Copy, buddy, staying steady."
        mock_mgr.speak = lambda text: b"RIFF_1ARG"
        psych_service._phase2_loaded = True
        psych_service._phase2_manager = mock_mgr

        client = TestClient(app)
        resp = client.post("/api/psych/chat", json={"query": "Check in", "channel": "text"})
        assert resp.status_code == 200
        assert resp.json()["audio_base64"] is not None

    def test_phase2_core_prompt_neutral_and_accepts_text_or_content_history(self):
        """Phase2Manager.generate_response builds neutral prompt with vitals & both history formats."""
        mgr = Phase2Manager()
        mock_llm = MagicMock(return_value={"choices": [{"text": "Hey buddy, heart rate looks elevated."}]})
        mgr._llm = mock_llm

        reply = mgr.generate_response(
            user_text="How is my heart rate?",
            emotion="neutral",
            stress_pct=42.0,
            astronaut_name="Cdr. A. Sharma (Pilot / CMO)",
            vitals_summary="HR 118 bpm, SpO2 97.0%",
            chat_history=[
                {"role": "user", "text": "Earlier turn via text key"},
                {"role": "assistant", "content": "Earlier turn via content key"},
            ],
        )
        assert "buddy" in reply.lower()
        full_prompt = mock_llm.call_args.args[0]
        assert "HR 118 bpm" in full_prompt
        assert "Earlier turn via text key" in full_prompt
        assert "Earlier turn via content key" in full_prompt
        # Must sanitize Cdr. A. Sharma to buddy in system prompt (only anti-rank instruction mentions forbidden terms)
        system_header = full_prompt.split("Clinical Instructions:")[0]
        assert "speaking directly with buddy" in system_header
        assert "sharma" not in system_header.lower()
        assert "cdr" not in system_header.lower()
        assert "commander" not in system_header.lower()

        # Explicit neutral name like Alex should be preserved
        mgr.generate_response(user_text="Hi", astronaut_name="Alex")
        alex_header = mock_llm.call_args.args[0].split("Clinical Instructions:")[0]
        assert "speaking directly with Alex" in alex_header

    def test_grounding_neutral_default_and_rank_sanitization(self):
        """Grounding defaults to 'buddy', sanitizes ranks/surnames, preserves 'Alex', and leaves mission API intact."""
        client = TestClient(app)

        resp_default = client.post("/api/psych/grounding", json={})
        assert resp_default.status_code == 200
        assert "for buddy." in resp_default.json()["script"]
        assert set(resp_default.json().keys()) == {"script", "audio_base64"}

        resp_rank = client.post("/api/psych/grounding", json={"crew": "Cdr. A. Sharma", "stress": 70.0})
        assert resp_rank.status_code == 200
        assert "for buddy." in resp_rank.json()["script"]
        assert "sharma" not in resp_rank.json()["script"].lower()
        assert "cdr" not in resp_rank.json()["script"].lower()

        resp_alex = client.post("/api/psych/grounding", json={"crew": "Alex", "stress": 45.0})
        assert resp_alex.status_code == 200
        assert "for Alex." in resp_alex.json()["script"]

        # Mission status API still preserves state.active_crew for existing mission/clinical contracts
        mission_resp = client.get("/api/mission/status")
        assert mission_resp.status_code == 200
        assert "Sharma" in mission_resp.json()["crew"]

    def test_presets_uses_rolling_chat_history_and_mission_phase(self):
        """Rolling chat history from /api/psych/chat feeds into GET /api/psych/presets."""
        client = TestClient(app)
        client.post("/api/psych/chat", json={"query": "Cabin CO2 scrubber feels noisy and high", "channel": "text"})
        presets_resp = client.get("/api/psych/presets")
        assert presets_resp.status_code == 200
        labels = [p[0] for p in presets_resp.json()["presets"]]
        assert any("Hypercapnia" in lbl for lbl in labels)
