"""
MAITRI 2.0 — Voice Emotion Recognition Test Harness
Automated pytest suite for SER pipeline with synthetic audio stimuli.

Validates:
1. Silence → no high-arousal spike (neutral/calm dominant)
2. Flat monotone speech → sad/neutral, NOT happy
3. High-cadence rhythmic bursts → happy (laughter)
4. Loud + bright spectral burst (shouting) → angry, NOT neutral
5. Rising-pitch cheerful speech → happy
6. Falling-pitch speech → sad, NOT happy
7. DAP prosodic prior injection correctness
8. Laughter reflex loosened thresholds (R_env=0.42, mod_depth=0.55)
"""

import math
import numpy as np
import pytest
from modules.dap_enhancer import (
    DAPProsody,
    apply_infrasonic_filter,
    compute_dap_prosody,
    compute_prosodic_logit_prior,
    calibrate_logits,
    evaluate_laughter_reflex,
    evaluate_crying_reflex,
    Z_IDLE_BASELINE,
)

SR = 16000  # 16 kHz


# ─── Synthetic Audio Generators ──────────────────────────────────────────────

def _silence(dur_s: float = 0.5) -> np.ndarray:
    """Pure silence."""
    return np.zeros(int(dur_s * SR), dtype=np.float32)


def _flat_tone(freq_hz: float = 180.0, dur_s: float = 0.5, amp: float = 0.3) -> np.ndarray:
    """Flat-pitch monotone sinusoid — neutral/sad voice proxy."""
    t = np.linspace(0, dur_s, int(dur_s * SR), endpoint=False)
    return (amp * np.sin(2 * math.pi * freq_hz * t)).astype(np.float32)


def _rising_tone(f_start: float = 150.0, f_end: float = 400.0,
                 dur_s: float = 0.5, amp: float = 0.4) -> np.ndarray:
    """Rising-pitch cheerful intonation — happy/excited voice proxy."""
    t = np.linspace(0, dur_s, int(dur_s * SR), endpoint=False)
    freq = np.linspace(f_start, f_end, len(t))
    phase = 2 * math.pi * np.cumsum(freq) / SR
    return (amp * np.sin(phase)).astype(np.float32)


def _rhythmic_bursts(burst_hz: float = 5.0, dur_s: float = 0.6,
                     amp: float = 0.5, carrier_hz: float = 2500.0) -> np.ndarray:
    """
    Rhythmic staccato envelope bursts at ~5 Hz modulation rate.
    Models laughter cadence: bright carrier + periodic amplitude modulation.
    R_env should be ~0.6+, mod_depth ~0.7+, centroid ~2500 Hz.
    """
    n = int(dur_s * SR)
    t = np.linspace(0, dur_s, n, endpoint=False)
    carrier = np.sin(2 * math.pi * carrier_hz * t)
    envelope = 0.5 * (1.0 + np.cos(2 * math.pi * burst_hz * t))
    return (amp * carrier * envelope).astype(np.float32)


def _loud_shout(dur_s: float = 0.4, amp: float = 0.9) -> np.ndarray:
    """
    High-amplitude, high-centroid broadband burst — shouting/angry proxy.
    Mixes many harmonics from 500 Hz to 5000 Hz with high energy.
    centroid ~ 3000+ Hz, pitch_spread > 30, R_env < 0.3.
    """
    n = int(dur_s * SR)
    t = np.linspace(0, dur_s, n, endpoint=False)
    sig = np.zeros(n, dtype=np.float32)
    # Many harmonics at high frequencies to push centroid up
    for freq in [500, 800, 1200, 1800, 2500, 3200, 4000, 4800]:
        # Add slight pitch variation per harmonic (simulates stressed vocal folds)
        variation = 1.0 + 0.08 * np.sin(2 * math.pi * 15.0 * t)
        sig += (amp / 8.0) * np.sin(2 * math.pi * freq * variation * t)
    return sig.astype(np.float32)


def _falling_tone(f_start: float = 350.0, f_end: float = 100.0,
                  dur_s: float = 0.5, amp: float = 0.3) -> np.ndarray:
    """Falling-pitch sadness/resignation proxy — sad label expected."""
    t = np.linspace(0, dur_s, int(dur_s * SR), endpoint=False)
    freq = np.linspace(f_start, f_end, len(t))
    phase = 2 * math.pi * np.cumsum(freq) / SR
    return (amp * np.sin(phase)).astype(np.float32)


# ─── DAP Unit Tests ───────────────────────────────────────────────────────────

class TestInfrasonicFilter:
    def test_silence_passthrough(self):
        sig = _silence(0.3)
        out = apply_infrasonic_filter(sig)
        assert np.max(np.abs(out)) < 0.01, "Silence should stay silent after filter"

    def test_removes_low_freq_rumble(self):
        # 20 Hz rumble should be attenuated to near zero
        t = np.linspace(0, 0.5, int(0.5 * SR), endpoint=False)
        rumble = (0.5 * np.sin(2 * math.pi * 20.0 * t)).astype(np.float32)
        out = apply_infrasonic_filter(rumble)
        rms_in = float(np.sqrt(np.mean(rumble ** 2)))
        rms_out = float(np.sqrt(np.mean(out ** 2)))
        assert rms_out < rms_in * 0.3, "20 Hz rumble should be attenuated by >70%"

    def test_preserves_vocal_frequencies(self):
        # 300 Hz vocal should mostly pass through
        t = np.linspace(0, 0.5, int(0.5 * SR), endpoint=False)
        vocal = (0.5 * np.sin(2 * math.pi * 300.0 * t)).astype(np.float32)
        out = apply_infrasonic_filter(vocal)
        rms_in = float(np.sqrt(np.mean(vocal ** 2)))
        rms_out = float(np.sqrt(np.mean(out ** 2)))
        assert rms_out > rms_in * 0.85, "300 Hz vocal formants should pass with <15% attenuation"


class TestDAPProsody:
    def test_silence_returns_zero_features(self):
        sig = _silence(0.5)
        dap = compute_dap_prosody(sig)
        assert dap.spectral_centroid < 500.0, "Silent signal should have near-zero centroid"
        assert dap.r_env < 0.3, "Silence should have low periodicity"

    def test_flat_tone_has_low_pitch_spread(self):
        sig = _flat_tone(freq_hz=180.0)
        dap = compute_dap_prosody(sig)
        # Flat tone should have very low pitch spread (monotone)
        assert dap.pitch_spread < 25.0, f"Flat tone pitch_spread should be < 25 Hz, got {dap.pitch_spread:.1f}"

    def test_rhythmic_bursts_have_high_r_env(self):
        sig = _rhythmic_bursts(burst_hz=5.0, dur_s=0.6)
        dap = compute_dap_prosody(sig)
        # Rhythmic laughter bursts should produce measurable periodicity
        assert dap.r_env >= 0.25, f"Rhythmic bursts should have r_env >= 0.25, got {dap.r_env:.3f}"

    def test_loud_shout_has_high_centroid(self):
        sig = _loud_shout(dur_s=0.4)
        dap = compute_dap_prosody(sig)
        # Shouting has energy in higher frequencies
        assert dap.spectral_centroid > 1500.0, f"Shout centroid should be > 1500 Hz, got {dap.spectral_centroid:.0f}"

    def test_rms_extraction_on_shout_and_silence(self):
        dap_shout = compute_dap_prosody(_loud_shout(dur_s=0.4, amp=0.9))
        dap_silence = compute_dap_prosody(_silence(0.5))
        assert hasattr(dap_shout, "rms")
        assert dap_shout["rms"] == dap_shout.rms
        assert dap_shout.rms > 0.15, f"Expected high RMS on _loud_shout, got {dap_shout.rms:.4f}"
        assert dap_silence.rms == 0.0, f"Expected 0.0 RMS on silence, got {dap_silence.rms}"

    def test_flat_tone_has_zero_spurious_r_env(self):
        dap = compute_dap_prosody(_flat_tone(freq_hz=130.0, dur_s=0.5))
        assert dap.r_env == 0.0, f"Steady unmodulated tone should have r_env=0.0, got {dap.r_env:.3f}"


class TestLaughterReflex:
    """Test the loosened laughter reflex thresholds (R_env=0.42, mod_depth=0.55)."""

    def test_loud_rhythmic_burst_triggers_laughter(self):
        # Simulate a clear laughter signal
        dap = DAPProsody(
            r_env=0.55, modulation_depth=0.68, spectral_centroid=1800.0,
            pitch_spread=40.0, f0_mean=250.0, pitch_slope=0.05
        )
        assert evaluate_laughter_reflex(dap), "Clear laughter DAP should trigger laughter reflex"

    def test_mid_intensity_laughter_now_triggers(self):
        # Previously would have failed with 0.50/0.70 thresholds — now should pass with 0.42/0.55
        dap = DAPProsody(
            r_env=0.44, modulation_depth=0.58, spectral_centroid=1300.0,
            pitch_spread=30.0, f0_mean=220.0, pitch_slope=0.02
        )
        assert evaluate_laughter_reflex(dap), "Mid-intensity laughter should now trigger (loosened thresholds)"

    def test_voiced_vowel_laughter_triggers(self):
        # ha-ha style vowel laughter (lower centroid but high modulation)
        dap = DAPProsody(
            r_env=0.50, modulation_depth=0.62, spectral_centroid=600.0,
            pitch_spread=25.0, f0_mean=200.0, pitch_slope=0.01
        )
        assert evaluate_laughter_reflex(dap), "Voiced vowel laughter (ha-ha) should trigger"

    def test_shouting_does_not_trigger_laughter(self):
        # Shouting has high energy but low R_env (not rhythmic) → NOT laughter
        dap = DAPProsody(
            r_env=0.18, modulation_depth=0.45, spectral_centroid=3200.0,
            pitch_spread=45.0, f0_mean=180.0, pitch_slope=0.10
        )
        assert not evaluate_laughter_reflex(dap), "Shouting (low R_env) should NOT trigger laughter reflex"

    def test_crying_does_not_trigger_laughter(self):
        # Crying has falling pitch slope → rejected by crying protection
        dap = DAPProsody(
            r_env=0.60, modulation_depth=0.70, spectral_centroid=1500.0,
            pitch_spread=20.0, f0_mean=240.0, pitch_slope=-0.25
        )
        assert not evaluate_laughter_reflex(dap), "Crying (falling pitch) should NOT trigger laughter reflex"

    def test_high_energy_laughter_third_trigger(self):
        # Loud belly laugh: lower periodicity but very bright centroid
        dap = DAPProsody(
            r_env=0.37, modulation_depth=0.52, spectral_centroid=2200.0,
            pitch_spread=35.0, f0_mean=260.0, pitch_slope=0.08
        )
        assert evaluate_laughter_reflex(dap), "High-energy bright laughter should trigger third trigger"


class TestProsodicLogitPrior:
    """Test the prosodic logit prior calibration."""

    def test_shouting_boosts_angry_prior(self):
        # Shouting signal: high centroid + high pitch spread + low R_env
        dap = DAPProsody(
            spectral_centroid=2800.0, pitch_spread=38.0, r_env=0.15,
            modulation_depth=0.3, f0_mean=180.0, pitch_slope=0.05
        )
        prior = compute_prosodic_logit_prior(dap)
        # angry is index 0, neutral is index 1
        assert prior[0] > 0.0, f"Shouting should boost angry prior, got {prior[0]:.2f}"
        assert prior[1] < 0.0, f"Shouting should penalise neutral prior, got {prior[1]:.2f}"
        assert prior[0] > prior[4], "Angry prior should exceed happy prior for shouting"

    def test_happy_voice_boosts_happy(self):
        dap = DAPProsody(
            pitch_spread=42.0, spectral_centroid=2200.0, r_env=0.6,
            modulation_depth=0.65, f0_mean=250.0, pitch_slope=0.1
        )
        prior = compute_prosodic_logit_prior(dap)
        assert prior[4] > 2.0, f"Cheerful voice should boost happy, got {prior[4]:.2f}"
        assert prior[5] < 0.0, f"Cheerful voice should penalise sad, got {prior[5]:.2f}"

    def test_somber_voice_boosts_sad(self):
        dap = DAPProsody(
            pitch_spread=8.0, spectral_centroid=900.0, r_env=0.15,
            modulation_depth=0.25, f0_mean=120.0, pitch_slope=-0.05
        )
        prior = compute_prosodic_logit_prior(dap)
        assert prior[5] > 0.0, f"Somber voice should boost sad, got {prior[5]:.2f}"

    def test_laughter_cadence_in_prior(self):
        dap = DAPProsody(
            r_env=0.55, modulation_depth=0.60, spectral_centroid=1600.0,
            pitch_spread=30.0, f0_mean=240.0, pitch_slope=0.0
        )
        prior = compute_prosodic_logit_prior(dap)
        assert prior[4] > 0.0, f"Laughter cadence should boost happy, got {prior[4]:.2f}"

    def test_silence_prior_is_zero(self):
        prior = compute_prosodic_logit_prior(None)
        assert np.all(prior == 0.0), "None DAP should return zero prior"

    def test_broadband_shout_without_f0_boosts_angry_prior(self):
        # Broadband shouting where harmonics > 400 Hz leave f0_mean=0 / pitch_spread=0
        dap = DAPProsody(
            spectral_centroid=3300.0, f0_mean=0.0, pitch_spread=0.0,
            modulation_depth=0.07, r_env=0.0, pitch_slope=0.0, rms=0.22,
        )
        prior = compute_prosodic_logit_prior(dap)
        assert prior[0] >= 3.5, f"Broadband shout should boost angry >= 3.5, got {prior[0]:.2f}"
        assert prior[6] >= 2.0, f"Broadband shout should boost surprise >= 2.0, got {prior[6]:.2f}"
        assert prior[1] < 0.0 and prior[5] < 0.0 and prior[4] < 0.0

    def test_falling_pitch_does_not_boost_happy(self):
        dap = DAPProsody(
            spectral_centroid=317.0, f0_mean=246.0, pitch_spread=61.0,
            modulation_depth=0.01, r_env=0.0, pitch_slope=-22.5, rms=0.21,
        )
        prior = compute_prosodic_logit_prior(dap)
        assert prior[4] < 0.0, f"Falling pitch contour must suppress happy, got {prior[4]:.2f}"
        assert prior[5] >= 3.0, f"Falling pitch contour must boost sad, got {prior[5]:.2f}"


class TestCalibrateLogits:
    def test_centering_reduces_idle_bias(self):
        raw = Z_IDLE_BASELINE.copy()
        calibrated = calibrate_logits(raw, dap=None, centering_factor=0.60)
        # sad logit (index 5) should be reduced significantly
        assert calibrated[5] < raw[5], "Centering should reduce the +5.49 idle sad logit"
        # The centered idle logit should be much closer to zero
        assert calibrated[5] < 3.0, f"Sad idle logit should drop below 3.0 after centering, got {calibrated[5]:.2f}"

    def test_shouting_prior_overrides_sad_bias(self):
        raw = Z_IDLE_BASELINE.copy()
        dap = DAPProsody(
            spectral_centroid=3000.0, pitch_spread=40.0, r_env=0.12,
            modulation_depth=0.3, f0_mean=200.0, pitch_slope=0.1
        )
        calibrated = calibrate_logits(raw, dap=dap)
        # After shouting prior, angry (0) should be higher than it was raw
        assert calibrated[0] > raw[0], "Shouting prior should boost angry logit above raw"

    def test_happy_prior_wins_over_sad_bias(self):
        raw = Z_IDLE_BASELINE.copy()
        dap = DAPProsody(
            pitch_spread=50.0, spectral_centroid=2500.0, r_env=0.65,
            modulation_depth=0.70, f0_mean=280.0, pitch_slope=0.15
        )
        calibrated = calibrate_logits(raw, dap=dap)
        # happy (4) should now beat sad (5)
        assert calibrated[4] > calibrated[5], \
            f"Happy prior should beat sad after calibration: happy={calibrated[4]:.2f}, sad={calibrated[5]:.2f}"


class TestIntentParserTabNavigation:
    """Test that all 9 tabs and theme commands are properly parsed."""

    def test_all_tabs_parseable(self):
        from backend.services.intent_parser import parse_intent
        tab_commands = {
            "navigate_overview": "switch to overview",
            "navigate_cardio": "open cardio",
            "navigate_neuro": "go to neuro",
            "navigate_cabin": "switch to cabin",
            "navigate_medical": "medical panel",
            "navigate_logs": "open logs",
            "navigate_live": "live feed",
            "navigate_mission": "mission control",
            "navigate_support": "psychological support",
        }
        for expected_intent, command in tab_commands.items():
            result = parse_intent(command, confidence_threshold=0.55)
            assert result["intent"] == expected_intent, \
                f"Command '{command}' should map to '{expected_intent}', got '{result['intent']}' (conf={result['confidence']:.2f})"

    def test_theme_commands_parseable(self):
        from backend.services.intent_parser import parse_intent
        theme_commands = {
            "theme_light": "switch to white",
            "theme_dark": "switch to dark",
            "theme_circadian": "circadian mode",
        }
        for expected_intent, command in theme_commands.items():
            result = parse_intent(command, confidence_threshold=0.55)
            assert result["intent"] == expected_intent, \
                f"Command '{command}' should map to '{expected_intent}', got '{result['intent']}'"

    def test_mic_toggle_parseable(self):
        from backend.services.intent_parser import parse_intent
        result = parse_intent("toggle microphone", confidence_threshold=0.55)
        assert result["intent"] == "toggle_mic", f"Got {result['intent']}"

    def test_bist_parseable(self):
        from backend.services.intent_parser import parse_intent
        result = parse_intent("run diagnostics", confidence_threshold=0.55)
        assert result["intent"] == "open_bist", f"Got {result['intent']}"

    def test_legacy_navigate_clinical_maps_to_medical(self):
        from backend.services.intent_parser import parse_intent
        # Legacy "open clinical" should still work
        result = parse_intent("open clinical", confidence_threshold=0.50)
        # May match either navigate_medical or navigate_clinical (alias)
        assert result["intent"] in ("navigate_medical", "navigate_clinical"), \
            f"'open clinical' should map to medical or clinical alias, got '{result['intent']}'"

    def test_wake_word_still_works(self):
        from backend.services.intent_parser import parse_intent
        result = parse_intent("maitri switch to overview", confidence_threshold=0.55)
        assert result["intent"] == "navigate_overview"
        assert result["has_wake_word"] is True


# ─── Full synthetic SER pipeline test (DAP-only mode, no ONNX needed) ────────

class TestSERPipelineIntegration:
    """
    End-to-end SER pipeline tests using synthetic audio and DAP calibration only.
    Does not require ONNX models to be present.
    """

    def _dap_classify(self, signal: np.ndarray) -> str:
        """Run DAP on signal and return dominant emotion using prior + idle baseline."""
        filtered = apply_infrasonic_filter(signal)
        dap = compute_dap_prosody(filtered)

        # Calibrate idle baseline with prosodic prior (no ONNX needed)
        calibrated = calibrate_logits(Z_IDLE_BASELINE, dap=dap)
        label_map = ["angry", "neutral", "disgust", "fear", "happy", "sad", "surprise"]
        dominant_idx = int(np.argmax(calibrated))
        return label_map[dominant_idx]

    def test_silence_not_happy(self):
        label = self._dap_classify(_silence(0.5))
        assert label != "happy", f"Silence should not be classified as happy, got '{label}'"

    def test_rising_pitch_happy(self):
        label = self._dap_classify(_rising_tone(f_start=150, f_end=450, dur_s=0.6))
        assert label == "happy", f"Rising-pitch cheerful voice should be happy, got '{label}'"

    def test_flat_tone_not_happy(self):
        label = self._dap_classify(_flat_tone(freq_hz=130, dur_s=0.5))
        assert label in ("sad", "neutral"), f"Flat monotone should be sad/neutral, got '{label}'"

    def test_laughter_happy(self):
        label = self._dap_classify(_rhythmic_bursts(burst_hz=5.0, carrier_hz=2500.0))
        assert label == "happy", f"Rhythmic laughter bursts should be happy, got '{label}'"

    def test_shout_angry(self):
        label = self._dap_classify(_loud_shout(dur_s=0.4, amp=0.9))
        assert label == "angry", f"Loud shout should be angry, got '{label}'"

    def test_falling_pitch_sad(self):
        label = self._dap_classify(_falling_tone(f_start=350, f_end=100, dur_s=0.5))
        assert label == "sad", f"Falling pitch should be sad, got '{label}'"


class TestPredictVoiceEmotionCalibration:
    """End-to-end tests of real predict_voice_emotion() across all 6 synthetic stimuli."""

    def test_predict_voice_emotion_all_six_stimuli(self):
        from modules.voice_module import predict_voice_emotion

        dom_sil, _, conf_sil, _, spk_sil = predict_voice_emotion(_silence(0.5))
        assert spk_sil is False
        assert dom_sil == "neutral"
        assert conf_sil == 0.0

        dom_flat, _, _, _, spk_flat = predict_voice_emotion(_flat_tone(freq_hz=130.0, dur_s=0.5))
        assert spk_flat is True
        assert dom_flat in ("neutral", "sad"), f"Flat 130 Hz tone should be neutral/sad, got '{dom_flat}'"

        dom_flat180, _, _, _, _ = predict_voice_emotion(_flat_tone(freq_hz=180.0, dur_s=0.5))
        assert dom_flat180 in ("neutral", "sad"), f"Flat 180 Hz tone should be neutral/sad, got '{dom_flat180}'"

        dom_rise, _, _, _, _ = predict_voice_emotion(_rising_tone(f_start=150, f_end=450, dur_s=0.6))
        assert dom_rise == "happy", f"Rising tone should be happy, got '{dom_rise}'"

        dom_laugh, _, conf_laugh, _, _ = predict_voice_emotion(_rhythmic_bursts(burst_hz=5.0, dur_s=0.6))
        assert dom_laugh == "happy", f"Rhythmic bursts should be happy, got '{dom_laugh}'"
        assert conf_laugh >= 0.90

        dom_shout, _, _, _, _ = predict_voice_emotion(_loud_shout(dur_s=0.4, amp=0.9))
        assert dom_shout == "angry", f"Loud shout should be angry, got '{dom_shout}'"

        dom_fall, _, _, _, _ = predict_voice_emotion(_falling_tone(f_start=350, f_end=100, dur_s=0.5))
        assert dom_fall == "sad", f"Falling tone should be sad, got '{dom_fall}'"


class TestVoiceDetectorBrowserOnlyContract:
    """Verify M1 <-> M2 non-blocking browser_only VoiceDetector contract."""

    def test_browser_only_start_nonblocking_and_no_hardware_stream(self, monkeypatch):
        import subprocess
        import time
        from modules.live_state import LiveState
        from modules.voice_module import VoiceDetector

        def _forbid_subprocess(*args, **kwargs):
            raise AssertionError("browser_only=True must not invoke amixer subprocess")

        monkeypatch.setattr(subprocess, "run", _forbid_subprocess)

        ls = LiveState()
        detector = VoiceDetector(live_state=ls, browser_only=True)
        t0 = time.perf_counter()
        detector.start()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        try:
            assert detector._running is True
            assert detector._sd_stream is None
            assert detector.restart_stream() is False
            assert elapsed_ms < 50.0, f"browser_only start() took {elapsed_ms:.2f} ms"
        finally:
            detector.stop()

    def test_push_audio_chunk_under_2ms_and_preserves_external_vad(self):
        import time
        from modules.live_state import LiveState
        from modules.voice_module import VoiceDetector

        ls = LiveState()
        ls.voice_rms = 0.42
        ls.is_speaking = True

        detector = VoiceDetector(live_state=ls, browser_only=True, hangover_sec=0.3)
        detector.sync_audio_params(gain=1.25, silence_threshold=0.025)
        assert detector.gain == pytest.approx(1.25)
        assert detector.silence_threshold == pytest.approx(0.025)

        detector.start()
        try:
            # Warm up once
            detector.push_audio_chunk(np.zeros(1600, dtype=np.float32))
            times = []
            chunk = _flat_tone(freq_hz=180.0, dur_s=0.1, amp=0.1)
            for _ in range(10):
                t0 = time.perf_counter()
                detector.push_audio_chunk(chunk)
                times.append((time.perf_counter() - t0) * 1000.0)
            assert max(times) < 2.0, f"push_audio_chunk max latency {max(times):.3f} ms >= 2.0 ms"

            # Wait >1 worker tick and verify browser_only does not overwrite live_state.voice_rms / is_speaking
            time.sleep(0.15)
            snap = ls.snapshot_voice()
            assert snap["voice_rms"] == pytest.approx(0.42)
            assert snap["is_speaking"] is True
        finally:
            detector.stop()

    def test_fast_attack_alpha_085_on_laughter_and_shouting(self):
        import time
        from modules.live_state import LiveState
        from modules.voice_module import VoiceDetector

        # Laughter fast attack from neutral=1.0 -> single frame should reach happy ~0.85 * 0.94 = 0.799
        ls_laugh = LiveState()
        det_laugh = VoiceDetector(live_state=ls_laugh, browser_only=True, silence_threshold=0.01)
        det_laugh.start()
        try:
            laugh_sig = np.concatenate([_rhythmic_bursts(burst_hz=5.0, dur_s=0.8), _silence(0.2)])
            det_laugh.push_audio_chunk(laugh_sig)
            for _ in range(30):
                time.sleep(0.05)
                if ls_laugh.snapshot_voice()["voice_confidence"] > 0.0:
                    break
            snap = ls_laugh.snapshot_voice()
            assert snap["voice_emotion"] == "happy", f"Expected immediate happy on laughter, got {snap['voice_emotion']}"
            assert snap["voice_probs"]["happy"] >= 0.70, f"Expected fast-attack happy >= 0.70, got {snap['voice_probs']['happy']:.3f}"
        finally:
            det_laugh.stop()

        # Shouting fast attack from neutral=1.0 -> single frame should shift immediately to angry
        ls_shout = LiveState()
        det_shout = VoiceDetector(live_state=ls_shout, browser_only=True, silence_threshold=0.01)
        det_shout.start()
        try:
            shout_sig = np.concatenate([_loud_shout(dur_s=0.6, amp=0.9), _silence(0.2)])
            det_shout.push_audio_chunk(shout_sig)
            for _ in range(30):
                time.sleep(0.05)
                if ls_shout.snapshot_voice()["voice_confidence"] > 0.0:
                    break
            snap = ls_shout.snapshot_voice()
            assert snap["voice_emotion"] == "angry", f"Expected immediate angry on shouting, got {snap['voice_emotion']}"
            assert snap["voice_probs"]["angry"] >= 0.50, f"Expected fast-attack angry >= 0.50, got {snap['voice_probs']['angry']:.3f}"
        finally:
            det_shout.stop()

    def test_get_or_create_voice_detector_browser_only_singleton_switch(self):
        import modules.voice_module as vm
        from modules.live_state import LiveState

        with vm._active_detector_lock:
            prev = vm._active_voice_detector
            vm._active_voice_detector = None

        try:
            ls = LiveState()
            det = vm.get_or_create_voice_detector(live_state=ls, browser_only=True)
            assert det.browser_only is True
            assert det._sd_stream is None
            assert det.restart_stream() is False

            # Simulate transitioning an existing non-browser_only detector to browser_only=True
            det.browser_only = False
            det2 = vm.get_or_create_voice_detector(live_state=ls, browser_only=True)
            assert det2 is det
            assert det2.browser_only is True
        finally:
            with vm._active_detector_lock:
                if vm._active_voice_detector is not None:
                    vm._active_voice_detector.stop()
                vm._active_voice_detector = prev
