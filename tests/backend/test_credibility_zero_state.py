"""
MAITRI 2.0 — Credibility & Zero-State Gating Tests
Verifies:
1. Initial LiveState & telemetry payload emit STANDBY + 0% probs when camera & mic are off.
2. Covered camera / no-face state resets face emotion to NO_FACE + 0% probs (never 'neutral').
3. Mic mute / disconnect clears voice emotion to STANDBY + 0% probs.
4. Voice silence decay resets stale voice emotion after >= 3.0s of silence.
5. Fusion zeros behavioral weights & sets STANDBY when both face & voice inputs are off.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from backend.main import app
from backend.services.telemetry_service import _build_telemetry_payload
from backend.state import AppState, get_state, reset_state
from modules.face_module import analyze_frame
from modules.fusion_module import EMOTIONS, FusionState, fuse
from modules.live_state import LiveState


@pytest.fixture(autouse=True)
def fresh_app_state():
    reset_state()
    yield
    reset_state()


class TestZeroStateGating:
    def test_initial_live_state_is_standby_zero(self):
        ls = LiveState()
        snap = ls.snapshot()
        assert snap["voice_emotion"] == "STANDBY"
        assert snap["face_emotion"] == "STANDBY"
        assert snap["voice_active"] is False
        assert snap["mic_connected"] is False
        assert snap["face_active"] is False
        assert snap["camera_connected"] is False
        assert all(v == 0.0 for v in snap["voice_probs"].values())
        assert all(v == 0.0 for v in snap["emotion_probs"].values())

    def test_initial_telemetry_payload_zero_when_sensors_offline(self):
        state = AppState()
        payload = _build_telemetry_payload(state)

        voice = payload["voice"]
        assert voice["emotion"] == "STANDBY"
        assert voice["mic_active"] is False
        assert voice["confidence"] == 0.0
        assert all(v == 0.0 for v in voice["probs"].values())

        face = payload["face"]
        assert face["emotion"] == "STANDBY"
        assert face["face_detected"] is False
        assert face["confidence"] == 0.0
        assert all(v == 0.0 for v in face["probs"].values())

        fusion = payload["fusion"]
        assert fusion["dominant_emotion"] == "STANDBY"
        assert fusion["sensors_active"] is False
        assert fusion["weights"]["face"] == 0.0
        assert fusion["weights"]["voice"] == 0.0
        assert fusion["weights"]["eye"] == 0.0
        assert all(v == 0.0 for v in fusion["fused_probs"].values())

    def test_covered_camera_black_frame_returns_no_face_zero(self):
        black = np.zeros((240, 320, 3), dtype=np.uint8)
        res = analyze_frame(black)
        assert res.dominant_emotion == "NO_FACE"
        assert res.face_confidence == 0.0
        assert res.face_quality == 0.0
        assert all(v == 0.0 for v in res.emotion_probs.values())

    def test_voice_silence_decay_after_3_seconds(self):
        ls = LiveState()
        with ls.voice_lock:
            ls.voice_emotion = "happy"
            ls.voice_probs = {e: (0.9 if e == "happy" else 0.01) for e in EMOTIONS}
            ls.voice_confidence = 0.9
            ls.voice_quality = 0.8
            ls.is_speaking = False
            ls._last_spoke_at = time.monotonic() - 1.0  # only 1s silent

        ls.decay_voice_if_silent(decay_after_sec=3.0)
        assert ls.snapshot_voice()["voice_emotion"] == "happy"

        with ls.voice_lock:
            ls._last_spoke_at = time.monotonic() - 3.5  # > 3s silent
        ls.decay_voice_if_silent(decay_after_sec=3.0)
        snap = ls.snapshot_voice()
        assert snap["voice_emotion"] == "STANDBY"
        assert snap["voice_confidence"] == 0.0
        assert all(v == 0.0 for v in snap["voice_probs"].values())

    def test_video_crop_no_face_message_clears_state(self):
        with TestClient(app) as client:
            state = get_state()
            with state.live.face_lock:
                state.live.face_active = True
                state.live.camera_connected = True
                state.live.face_emotion = "happy"
                state.live.emotion_probs = {e: (0.9 if e == "happy" else 0.01) for e in EMOTIONS}
                state.live.face_confidence = 0.9
                state.live.face_quality = 0.85

            with client.websocket_connect("/ws/video-crop") as ws:
                _ = ws.receive_text()
                ws.send_text(json.dumps({"type": "no_face"}))
                # Wait briefly for async handler
                time.sleep(0.05)
                snap = state.live.snapshot_face()
                assert snap["face_emotion"] == "NO_FACE"
                assert snap["face_active"] is False
                assert snap["face_confidence"] == 0.0
                assert all(v == 0.0 for v in snap["emotion_probs"].values())

    def test_audio_ws_mic_status_false_and_disconnect_clears_voice(self):
        with TestClient(app) as client:
            state = get_state()
            with client.websocket_connect("/ws/audio") as ws:
                _ = ws.receive_text()
                assert state.live.mic_connected is True
                with state.live.voice_lock:
                    state.live.voice_emotion = "angry"
                    state.live.voice_probs = {e: (0.85 if e == "angry" else 0.02) for e in EMOTIONS}
                    state.live.is_speaking = True

                ws.send_text(json.dumps({"type": "mic_status", "active": False}))
                time.sleep(0.05)
                snap = state.live.snapshot_voice()
                assert snap["voice_emotion"] == "STANDBY"
                assert snap["voice_active"] is False
                assert snap["is_speaking"] is False
                assert all(v == 0.0 for v in snap["voice_probs"].values())

            snap_after = state.live.snapshot_voice()
            assert snap_after["mic_connected"] is False
            assert snap_after["voice_emotion"] == "STANDBY"

    def test_fusion_standby_when_both_behavioral_modalities_off(self):
        fs = FusionState()
        res = fuse(
            state=fs,
            face_probs=None,
            face_quality=0.0,
            vitals_strain=0.1,
            fatigue_strain=0.0,
            eye_quality=0.0,
            voice_probs=None,
            voice_quality=0.0,
            is_speaking=False,
            face_active=False,
            mic_active=False,
        )
        assert res.dominant_emotion == "STANDBY"
        assert res.face_weight == 0.0
        assert res.voice_weight == 0.0
        assert res.eye_weight == 0.0
        assert all(v == 0.0 for v in res.fused_probs.values())

    def test_replay_mode_telemetry_includes_sdnn_without_keyerror(self):
        state = AppState()
        state.sensor_adapter.set_mode("replay")
        for scenario in ("nominal_flight", "co2_retention", "eva_strain", "solar_flare"):
            state.sensor_adapter.set_scenario(scenario)
            payload = _build_telemetry_payload(state)
            assert payload["vitals"]["sdnn"] > 0.0
            assert payload["vitals"]["rmssd"] > 0.0
            assert payload["vitals"]["baevsky_index"] > 0.0
