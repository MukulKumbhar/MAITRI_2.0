"""
MAITRI 2.0 — Psych Service
Wraps Phase2Manager (Phi-3 LLM + Whisper ASR + Piper TTS) with lazy loading.
Keeps the heavyweight models out of the startup path.
"""

import asyncio
import base64
import inspect
import logging
import os
import re
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

logger = logging.getLogger("maitri.psych")

_HERE = Path(__file__).resolve().parent.parent.parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

NEUTRAL_PSYCH_NAME = "buddy"
_RANK_SURNAME_TOKENS = {
    "cdr",
    "commander",
    "lt",
    "dr",
    "capt",
    "captain",
    "col",
    "colonel",
    "maj",
    "major",
    "sgt",
    "pilot",
    "cmo",
    "sharma",
    "nair",
    "rao",
    "astronaut",
    "crew",
    "unknown",
}

_MAX_CHAT_HISTORY = 12
_chat_history: List[Dict[str, str]] = []
_chat_history_lock = threading.RLock()


def _sanitize_psych_name(name: Optional[str]) -> str:
    """Sanitize rank/surname strings to a clean neutral name ('buddy')."""
    if not name or not str(name).strip():
        return NEUTRAL_PSYCH_NAME
    cleaned = str(name).strip()
    tokens = [tok for tok in re.split(r"[^a-zA-Z0-9]+", cleaned.lower()) if tok]
    if not tokens or any(tok in _RANK_SURNAME_TOKENS for tok in tokens):
        return NEUTRAL_PSYCH_NAME
    return cleaned


def clear_chat_history() -> None:
    """Clear rolling Psych AI conversation history."""
    with _chat_history_lock:
        _chat_history.clear()


def get_chat_history() -> List[Dict[str, str]]:
    """Return a shallow copy of the rolling Psych AI conversation history."""
    with _chat_history_lock:
        return list(_chat_history)


def _normalize_history(history: Optional[List[Dict[str, Any]]]) -> List[Dict[str, str]]:
    """Normalize client/internal chat turns supporting both 'content' and 'text' keys."""
    if not history:
        return []
    normalized: List[Dict[str, str]] = []
    for turn in history:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("role", "")).strip().lower()
        if role not in ("user", "assistant"):
            continue
        raw_content = turn.get("content")
        if raw_content is None or str(raw_content).strip() == "":
            raw_content = turn.get("text")
        text = str(raw_content or "").strip()
        if text:
            normalized.append({"role": role, "content": text})
    return normalized[-_MAX_CHAT_HISTORY:]


def _append_chat_turn(user_query: str, assistant_reply: str) -> None:
    with _chat_history_lock:
        if user_query and str(user_query).strip():
            _chat_history.append({"role": "user", "content": str(user_query).strip()})
        if assistant_reply and str(assistant_reply).strip():
            _chat_history.append({"role": "assistant", "content": str(assistant_reply).strip()})
        if len(_chat_history) > _MAX_CHAT_HISTORY:
            del _chat_history[:-_MAX_CHAT_HISTORY]


def _safe_float(val: Any, default: float) -> float:
    try:
        if val is None:
            return default
        return float(val)
    except (TypeError, ValueError):
        return default


def compute_speech_prosody(health_context: Dict[str, Any]) -> Dict[str, Any]:
    """
    Adapt Piper TTS speech rate (length_scale) and expressiveness from live health state.
    length_scale > 1.0 is slower/calmer; < 1.0 is brisker/more alert.
    """
    fusion = health_context.get("fusion", {})
    vitals = health_context.get("vitals", {})
    cabin = health_context.get("cabin", {})
    alarms = health_context.get("alarms", {})
    watchdog = health_context.get("watchdog", {})
    cusum = health_context.get("cusum_drift", {})
    eye = health_context.get("eye", {})

    stress_pct = _safe_float(fusion.get("stress_pct"), 0.0)
    dominant_emotion = str(fusion.get("dominant_emotion", "neutral")).lower()
    vitals_status = str(vitals.get("status", "Normal"))
    co2_risk = str(cabin.get("co2_risk_level", "NOMINAL")).upper()
    high_alarm_count = int(alarms.get("high_count", 0) or 0)
    total_alarms = int(alarms.get("total_active", 0) or 0)
    watchdog_state = str(watchdog.get("state", "NORMAL")).upper()
    cusum_active = bool(cusum.get("active_channels"))
    fatigue_label = str(eye.get("fatigue_label", "Normal"))

    if (
        stress_pct >= 65.0
        or dominant_emotion in ("fear", "panic", "angry", "sad")
        or high_alarm_count > 0
        or vitals_status == "Critical"
        or co2_risk in ("HIGH", "CRITICAL")
        or watchdog_state != "NORMAL"
    ):
        return {
            "pace": "calm_slow",
            "length_scale": 1.18,
            "noise_scale": 0.55,
            "noise_w_scale": 0.70,
            "reason": "high_stress_or_critical_telemetry",
        }
    if (
        stress_pct >= 40.0
        or vitals_status == "Elevated"
        or co2_risk == "ELEVATED"
        or cusum_active
        or total_alarms > 0
    ):
        return {
            "pace": "measured",
            "length_scale": 1.08,
            "noise_scale": 0.62,
            "noise_w_scale": 0.75,
            "reason": "elevated_strain_or_drift",
        }
    if fatigue_label in ("Drowsy", "Fatigued", "Severe Fatigue") and stress_pct < 40.0:
        return {
            "pace": "alert_crisp",
            "length_scale": 0.95,
            "noise_scale": 0.68,
            "noise_w_scale": 0.80,
            "reason": "fatigue_countermeasure",
        }
    return {
        "pace": "nominal",
        "length_scale": 1.0,
        "noise_scale": 0.667,
        "noise_w_scale": 0.80,
        "reason": "nominal_baseline",
    }


def format_vitals_summary(ctx: Dict[str, Any]) -> str:
    """Format a concise live physiological, ocular, cabin, and alarm summary for LLM context."""
    vitals = ctx.get("vitals", {})
    eye = ctx.get("eye", {})
    face = ctx.get("face", {})
    voice = ctx.get("voice", {})
    fusion = ctx.get("fusion", {})
    cabin = ctx.get("cabin", {})
    alarms = ctx.get("alarms", {})
    watchdog = ctx.get("watchdog", {})
    cusum = ctx.get("cusum_drift", {})

    ear_val = eye.get("ear")
    ear_str = f"{float(ear_val):.2f}" if isinstance(ear_val, (int, float)) else "n/a"
    blink_val = eye.get("blink_rate")
    blink_str = f"{float(blink_val):.1f}/min" if isinstance(blink_val, (int, float)) else "n/a"

    active_list = alarms.get("active_alarms") or []
    alarm_codes = ", ".join(str(a.get("code", "")) for a in active_list[:3] if isinstance(a, dict) and a.get("code"))
    if alarms.get("total_active", 0) > 0:
        alarm_str = f"{alarms['total_active']} active ({alarms.get('high_count', 0)} HIGH" + (
            f": {alarm_codes})" if alarm_codes else ")"
        )
    else:
        alarm_str = "none"

    drift_channels = cusum.get("active_channels") or []
    drift_str = ", ".join(drift_channels) if drift_channels else "none"

    return (
        f"HR {vitals.get('heart_rate', 75.0):.0f} bpm, SpO2 {vitals.get('spo2', 98.0):.1f}%, "
        f"Temp {vitals.get('temperature', 36.6):.1f}C, RR {vitals.get('respiratory_rate', 14.0):.1f}/min, "
        f"HRV rMSSD {vitals.get('rmssd', 42.0):.1f} ms, SDNN {vitals.get('sdnn', 55.0):.1f} ms, "
        f"Baevsky SI {vitals.get('baevsky_index', 95.0):.0f} (Vitals {vitals.get('status', 'Normal')}); "
        f"Eye fatigue {eye.get('fatigue_label', 'Normal')} (EAR {ear_str}, blink {blink_str}); "
        f"Affect {fusion.get('dominant_emotion', 'neutral')} (face={face.get('emotion', 'neutral')}, "
        f"voice={voice.get('emotion', 'neutral')}), Stress {fusion.get('stress_pct', 0.0):.1f}%; "
        f"Cabin CO2 {cabin.get('co2_mmhg', 3.0):.1f} mmHg ({cabin.get('co2_risk_level', 'NOMINAL')}, "
        f"headache risk {cabin.get('headache_probability_pct', 5.0):.1f}%), O2 {cabin.get('o2_percent', 20.9):.1f}%, "
        f"Pressure {cabin.get('pressure_kpa', 101.3):.1f} kPa; "
        f"Alarms {alarm_str}; Watchdog {watchdog.get('state', 'NORMAL')}; "
        f"CUSUM drift {drift_str} (calibrated={cusum.get('is_calibrated', False)})"
    )


def build_health_context(state: Any) -> Dict[str, Any]:
    """
    Aggregate live vitals (freshly recomputed via compute_vitals_strain), eye/face/voice
    snapshots, fusion stress & CUSUM drift, cabin ECLSS + Law 2014 CO2 hazard, active alarms,
    and watchdog status. Safe on partial mock states.
    """
    from modules.vitals_module import compute_vitals_strain
    from backend.state import calculate_law2014_headache_odds

    heart_rate = _safe_float(getattr(state, "heart_rate", 75.0), 75.0)
    temperature = _safe_float(getattr(state, "temperature", 36.6), 36.6)
    spo2 = _safe_float(getattr(state, "spo2", 98.0), 98.0)

    manual_rr = getattr(state, "manual_respiratory_rate", None)
    manual_rmssd = getattr(state, "manual_rmssd", None)
    manual_sdnn = getattr(state, "manual_sdnn", None)
    manual_baevsky = getattr(state, "manual_baevsky_index", None)

    vitals_res = compute_vitals_strain(
        heart_rate=heart_rate,
        temperature=temperature,
        spo2=spo2,
        respiratory_rate=manual_rr,
        rmssd=manual_rmssd,
        sdnn=manual_sdnn,
        baevsky_index=manual_baevsky,
    )

    live = getattr(state, "live", None)
    face_snap: Dict[str, Any] = {}
    voice_snap: Dict[str, Any] = {}
    if live is not None:
        if hasattr(live, "snapshot_face") and callable(live.snapshot_face):
            try:
                res = live.snapshot_face()
                if isinstance(res, dict):
                    face_snap = res
            except Exception:
                pass
        if hasattr(live, "snapshot_voice") and callable(live.snapshot_voice):
            try:
                res = live.snapshot_voice()
                if isinstance(res, dict):
                    voice_snap = res
            except Exception:
                pass

    fusion = getattr(state, "fusion", None)
    stress_pct = _safe_float(getattr(fusion, "last_stress", 0.0), 0.0)
    dominant_emotion = str(getattr(fusion, "last_emotion", face_snap.get("face_emotion", "neutral")) or "neutral")
    baseline = getattr(fusion, "baseline", None)
    is_calibrated = bool(getattr(baseline, "is_calibrated", False))
    raw_drift = getattr(baseline, "cusum_drift", {})
    cusum_channels = dict(raw_drift) if isinstance(raw_drift, dict) else {}
    active_drifts = [k for k, v in cusum_channels.items() if v]

    co2_mmhg = _safe_float(getattr(state, "cabin_co2", 3.0), 3.0)
    o2_percent = _safe_float(getattr(state, "cabin_o2", 20.9), 20.9)
    pressure_kpa = _safe_float(getattr(state, "cabin_pressure", 101.3), 101.3)
    cabin_temp = _safe_float(getattr(state, "cabin_temp", 22.0), 22.0)
    cabin_noise = _safe_float(getattr(state, "cabin_noise", 58.0), 58.0)

    co2_hazard: Dict[str, Any] = {}
    if hasattr(state, "calculate_co2_headache_hazard") and callable(state.calculate_co2_headache_hazard):
        try:
            hz = state.calculate_co2_headache_hazard(co2_mmhg)
            if isinstance(hz, dict):
                co2_hazard = hz
        except Exception:
            pass
    if not co2_hazard:
        co2_hazard = calculate_law2014_headache_odds(co2_mmhg)

    alarm_summary: Dict[str, Any] = {
        "total_active": 0,
        "unacknowledged_count": 0,
        "high_count": 0,
        "medium_count": 0,
        "low_count": 0,
        "info_count": 0,
        "active_alarms": [],
    }
    alarm_mgr = getattr(state, "alarm_manager", None)
    if alarm_mgr is not None and hasattr(alarm_mgr, "get_summary") and callable(alarm_mgr.get_summary):
        try:
            res = alarm_mgr.get_summary()
            if isinstance(res, dict):
                alarm_summary = res
        except Exception:
            pass

    watchdog = getattr(state, "watchdog", None)
    watchdog_state = str(getattr(watchdog, "state", "NORMAL") or "NORMAL")
    mission_phase = str(getattr(state, "mission_name", "LEO Operations") or "LEO Operations")

    ctx: Dict[str, Any] = {
        "mission_phase": mission_phase,
        "vitals": {
            "heart_rate": round(float(vitals_res.heart_rate), 1),
            "temperature": round(float(vitals_res.temperature), 2),
            "spo2": round(float(vitals_res.spo2), 1),
            "respiratory_rate": round(float(vitals_res.respiratory_rate), 1),
            "rmssd": round(float(vitals_res.rmssd), 1),
            "sdnn": round(float(vitals_res.sdnn), 1),
            "baevsky_index": round(float(vitals_res.baevsky_index), 1),
            "vitals_strain": round(float(vitals_res.vitals_strain), 3),
            "hrv_strain": round(float(vitals_res.hrv_strain), 3),
            "status": str(vitals_res.status),
        },
        "eye": {
            "ear": face_snap.get("ear"),
            "blink_rate": face_snap.get("blink_rate"),
            "fatigue_label": str(face_snap.get("fatigue_label", "Normal") or "Normal"),
            "fatigue_strain": _safe_float(face_snap.get("fatigue_strain", 0.0), 0.0),
            "eye_available": bool(face_snap.get("eye_available", False)),
        },
        "face": {
            "emotion": str(face_snap.get("face_emotion", "neutral") or "neutral"),
            "confidence": _safe_float(face_snap.get("face_confidence", 0.0), 0.0),
            "quality": _safe_float(face_snap.get("face_quality", 0.0), 0.0),
        },
        "voice": {
            "emotion": str(voice_snap.get("voice_emotion", "neutral") or "neutral"),
            "confidence": _safe_float(voice_snap.get("voice_confidence", 0.0), 0.0),
            "quality": _safe_float(voice_snap.get("voice_quality", 0.0), 0.0),
            "is_speaking": bool(voice_snap.get("is_speaking", False)),
            "available": bool(voice_snap.get("voice_available", False)),
        },
        "fusion": {
            "stress_pct": round(stress_pct, 1),
            "dominant_emotion": dominant_emotion,
        },
        "cabin": {
            "co2_mmhg": round(co2_mmhg, 2),
            "o2_percent": round(o2_percent, 1),
            "pressure_kpa": round(pressure_kpa, 1),
            "ambient_temp_c": round(cabin_temp, 1),
            "noise_dba": round(cabin_noise, 1),
            "co2_risk_level": str(co2_hazard.get("risk_level", "NOMINAL")),
            "headache_probability_pct": _safe_float(co2_hazard.get("headache_probability_pct", 5.0), 5.0),
            "co2_recommendation": str(co2_hazard.get("recommendation", "")),
        },
        "alarms": {
            "total_active": int(alarm_summary.get("total_active", 0) or 0),
            "unacknowledged_count": int(alarm_summary.get("unacknowledged_count", 0) or 0),
            "high_count": int(alarm_summary.get("high_count", 0) or 0),
            "medium_count": int(alarm_summary.get("medium_count", 0) or 0),
            "low_count": int(alarm_summary.get("low_count", 0) or 0),
            "active_alarms": alarm_summary.get("active_alarms", []),
        },
        "watchdog": {
            "state": watchdog_state,
        },
        "cusum_drift": {
            "is_calibrated": is_calibrated,
            "channels": cusum_channels,
            "active_channels": active_drifts,
        },
    }
    ctx["speech_adaptation"] = compute_speech_prosody(ctx)
    ctx["summary_text"] = format_vitals_summary(ctx)
    return ctx


def _arm_voice_anti_echo(text: str, audio_bytes: Optional[bytes]) -> None:
    """Arm VoiceService anti-echo playback gate whenever REST Psych TTS generates audio."""
    if not audio_bytes:
        return
    try:
        from backend.services.voice_service import compute_wav_duration_sec, get_voice_service
        dur = compute_wav_duration_sec(audio_bytes, fallback_text=text)
        get_voice_service().notify_tts_playback(True, duration_sec=dur, text=text)
    except Exception as exc:
        logger.debug("Voice anti-echo notify skipped: %s", exc)


def _accepts_kwarg(fn: Any, kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == kwarg_name:
            return True
    return False


async def _call_speak_with_prosody(
    speak_fn: Any,
    text: str,
    length_scale: Optional[float] = None,
    noise_scale: Optional[float] = None,
    noise_w_scale: Optional[float] = None,
) -> Optional[bytes]:
    kwargs: Dict[str, Any] = {}
    if length_scale is not None and _accepts_kwarg(speak_fn, "length_scale"):
        kwargs["length_scale"] = length_scale
    if noise_scale is not None and _accepts_kwarg(speak_fn, "noise_scale"):
        kwargs["noise_scale"] = noise_scale
    if noise_w_scale is not None and _accepts_kwarg(speak_fn, "noise_w_scale"):
        kwargs["noise_w_scale"] = noise_w_scale
    if asyncio.iscoroutinefunction(speak_fn):
        return await speak_fn(text, **kwargs)
    return await asyncio.to_thread(speak_fn, text, **kwargs)


def _build_standby_reply(query: str, health_context: Dict[str, Any]) -> str:
    """Build a genuinely health-aware, neutral offline standby reply preserving 'not initialized'."""
    vitals = health_context["vitals"]
    cabin = health_context["cabin"]
    fusion = health_context["fusion"]
    eye = health_context["eye"]
    alarms = health_context["alarms"]
    watchdog = health_context["watchdog"]

    parts = [
        f"Clinical intelligence engine not initialized (offline standby). "
        f"Hey {NEUTRAL_PSYCH_NAME}, live telemetry shows HR {vitals['heart_rate']:.0f} bpm, "
        f"SpO2 {vitals['spo2']:.1f}%, Temp {vitals['temperature']:.1f} C, "
        f"rMSSD {vitals['rmssd']:.1f} ms ({vitals['status']}), "
        f"Cabin CO2 {cabin['co2_mmhg']:.1f} mmHg ({cabin['co2_risk_level']}), "
        f"Stress {fusion['stress_pct']:.1f}% ({fusion['dominant_emotion']}), "
        f"Fatigue {eye['fatigue_label']}."
    ]
    if alarms["total_active"] > 0:
        parts.append(f"Active alarms: {alarms['total_active']} ({alarms['high_count']} HIGH).")
    if watchdog["state"] != "NORMAL":
        parts.append(f"Watchdog status is {watchdog['state']}.")

    guidance = []
    if fusion["stress_pct"] >= 65.0 or fusion["dominant_emotion"] in ("fear", "panic", "angry", "sad"):
        guidance.append("Start a slow 4-7-8 breathing cycle to bring down acute strain.")
    if cabin["co2_risk_level"] in ("ELEVATED", "HIGH", "CRITICAL"):
        guidance.append("Increase cabin airflow and verify CO2 scrubbers.")
    if vitals["status"] in ("Elevated", "Critical") or alarms["high_count"] > 0:
        guidance.append("Review cardiorespiratory alerts on the Medical console.")
    if eye["fatigue_label"] in ("Drowsy", "Fatigued", "Severe Fatigue"):
        guidance.append("Take a brief hydration and ocular rest break.")
    if not guidance:
        guidance.append("All monitored readings look steady; click Initialize Support Engine for full dialogue.")

    return " ".join(parts + guidance)

# ── Lazy Phase2Manager ────────────────────────────────────────────────────────
_phase2_manager = None
_phase2_loaded: bool = False
_phase2_error: Optional[str] = None


def get_phase2_manager():
    return _phase2_manager


def is_loaded() -> bool:
    return _phase2_loaded


def get_load_error() -> Optional[str]:
    return _phase2_error


def initialize_engine(config: Optional[Union[dict, Any]] = None) -> Tuple[bool, str]:
    """
    Load Phi-3 Mini + Whisper + Piper TTS models.
    This is called on demand when the user clicks "Initialize Support Engine".
    Returns (success, message).
    """
    global _phase2_manager, _phase2_loaded, _phase2_error

    if _phase2_loaded:
        return True, "Engine already initialized."

    try:
        from modules.phase2_core import Phase2Manager, Phase2Config
        mgr = Phase2Manager()
        if isinstance(config, Phase2Config):
            cfg = config
        elif isinstance(config, dict):
            import dataclasses
            valid_fields = {f.name for f in dataclasses.fields(Phase2Config)}
            known_args = {k: v for k, v in config.items() if k in valid_fields}
            cfg = Phase2Config(**known_args)
        else:
            cfg = Phase2Config()

        mgr.load_models(cfg)
        _phase2_manager = mgr
        _phase2_loaded = True
        _phase2_error = None
        logger.info("Phase2Manager loaded successfully")
        return True, "🟢 Phi-3 Mini + Whisper + Piper TTS loaded successfully."
    except Exception as exc:
        _phase2_error = str(exc)
        _phase2_loaded = False
        logger.error("Phase2Manager load error: %s", exc)
        return False, f"Failed to initialize: {exc}"


async def chat(
    query: str,
    channel: str,
    state,
    history: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Submit a text query to the LLM with live health context and get a text + TTS audio response.
    """
    health_context = build_health_context(state)
    stress_pct = health_context["fusion"]["stress_pct"]
    emotion = health_context["fusion"]["dominant_emotion"]
    prosody = health_context["speech_adaptation"]
    length_scale = prosody["length_scale"]
    noise_scale = prosody["noise_scale"]
    noise_w_scale = prosody["noise_w_scale"]

    effective_history = _normalize_history(history) if history is not None else get_chat_history()

    if not _phase2_loaded or _phase2_manager is None:
        standby_msg = _build_standby_reply(query, health_context)
        audio_bytes: Optional[bytes] = None
        try:
            from backend.services.voice_service import _synthesize_standalone_wav
            audio_bytes = await _call_speak_with_prosody(
                _synthesize_standalone_wav,
                standby_msg,
                length_scale=length_scale,
                noise_scale=noise_scale,
                noise_w_scale=noise_w_scale,
            )
            _arm_voice_anti_echo(standby_msg, audio_bytes)
            audio_b64 = base64.b64encode(audio_bytes).decode() if audio_bytes else None
        except Exception:
            audio_b64 = None
        _append_chat_turn(query, standby_msg)
        return {
            "reply": standby_msg,
            "emotion": emotion,
            "stress_pct": stress_pct,
            "engine_mode": "offline_standby",
            "audio_base64": audio_b64,
            "health_context": health_context,
        }

    try:
        from modules.database_module import log_psych_event

        mission = health_context["mission_phase"]
        vitals_summary = health_context["summary_text"]
        gen_kwargs: Dict[str, Any] = {
            "user_text": query,
            "emotion": emotion,
            "stress_pct": stress_pct,
            "astronaut_name": NEUTRAL_PSYCH_NAME,
            "mission_phase": mission,
        }
        if _accepts_kwarg(_phase2_manager.generate_response, "vitals_summary"):
            gen_kwargs["vitals_summary"] = vitals_summary
        if _accepts_kwarg(_phase2_manager.generate_response, "chat_history"):
            gen_kwargs["chat_history"] = effective_history

        # Generate LLM response off the event loop
        if asyncio.iscoroutinefunction(_phase2_manager.generate_response):
            reply = await _phase2_manager.generate_response(**gen_kwargs)
        else:
            reply = await asyncio.to_thread(_phase2_manager.generate_response, **gen_kwargs)

        # Synthesize TTS off the event loop with prosody adaptation
        audio_bytes = None
        try:
            audio_bytes = await _call_speak_with_prosody(
                _phase2_manager.speak,
                reply,
                length_scale=length_scale,
                noise_scale=noise_scale,
                noise_w_scale=noise_w_scale,
            )
        except Exception as tts_exc:
            logger.warning("TTS synthesis error: %s", tts_exc)

        if not audio_bytes:
            try:
                from backend.services.voice_service import _synthesize_standalone_wav
                audio_bytes = await _call_speak_with_prosody(
                    _synthesize_standalone_wav,
                    reply,
                    length_scale=length_scale,
                    noise_scale=noise_scale,
                    noise_w_scale=noise_w_scale,
                )
            except Exception as fb_exc:
                logger.debug("Standalone fallback TTS error: %s", fb_exc)

        _arm_voice_anti_echo(reply, audio_bytes)
        audio_b64 = base64.b64encode(audio_bytes).decode() if audio_bytes else None
        _append_chat_turn(query, reply)

        # Log to DB
        try:
            log_psych_event(
                crew_member=getattr(state, "active_crew", NEUTRAL_PSYCH_NAME),
                mission_phase=mission,
                input_channel=channel,
                astronaut_query=query,
                detected_emotion=emotion,
                stress_pct=stress_pct,
                ai_response=reply,
                has_audio=audio_bytes is not None,
            )
        except Exception as db_exc:
            logger.debug("Psych log error: %s", db_exc)

        return {
            "reply": reply,
            "emotion": emotion,
            "stress_pct": stress_pct,
            "engine_mode": "phi3_live",
            "audio_base64": audio_b64,
            "health_context": health_context,
        }

    except Exception as exc:
        logger.error("Chat error: %s", exc)
        return {
            "reply": f"Error: {exc}",
            "emotion": emotion,
            "stress_pct": stress_pct,
            "engine_mode": "phi3_live",
            "audio_base64": None,
            "health_context": health_context,
        }


async def grounding(crew: str = NEUTRAL_PSYCH_NAME, stress: float = 0.0) -> Dict:
    """
    Trigger immediate 4-7-8 guided grounding protocol.
    Returns {"script": str, "audio_base64": str | None}.
    """
    safe_crew = _sanitize_psych_name(crew)
    script = (
        f"Initiating 4-7-8 breathing protocol for {safe_crew}. "
        "Please follow along. Inhale through your nose for 4 counts. "
        "Hold your breath for 7 counts. "
        "Exhale completely through your mouth for 8 counts. "
        "Repeat this cycle 4 times. You are doing well."
    )

    audio_bytes: Optional[bytes] = None
    if _phase2_loaded and _phase2_manager is not None:
        try:
            audio_bytes = await _call_speak_with_prosody(
                _phase2_manager.speak,
                script,
                length_scale=1.18,
                noise_scale=0.55,
                noise_w_scale=0.70,
            )
        except Exception as exc:
            logger.warning("Grounding TTS error: %s", exc)

    if not audio_bytes:
        try:
            from backend.services.voice_service import _synthesize_standalone_wav
            audio_bytes = await _call_speak_with_prosody(
                _synthesize_standalone_wav,
                script,
                length_scale=1.18,
                noise_scale=0.55,
                noise_w_scale=0.70,
            )
        except Exception as exc:
            logger.debug("Grounding fallback TTS error: %s", exc)

    _arm_voice_anti_echo(script, audio_bytes)

    return {
        "script": script,
        "audio_base64": base64.b64encode(audio_bytes).decode() if audio_bytes else None,
    }


def get_evolved_presets(
    stress_pct: float,
    emotion: str,
    mission_phase: str = "LEO Operations",
    chat_history: Optional[List[Dict[str, Any]]] = None,
) -> List[Tuple[str, str]]:
    """
    Returns the 6 contextual preset chips (2 permanent + 4 adaptive) as [label, prompt] pairs,
    matching the Step 0 specification REST contract and app.py logic.
    """
    effective_history = _normalize_history(chat_history) if chat_history is not None else get_chat_history()
    try:
        from modules.phase2_core import get_evolved_presets as core_presets
        return core_presets(
            chat_history=effective_history,
            cur_emotion=emotion,
            stress_pct=stress_pct,
            mission_phase=mission_phase,
        )
    except Exception as exc:
        logger.debug("Core presets fallback: %s", exc)
        return [
            ("🧘 4-7-8 Grounding", "Guide me through a 4-7-8 sensory grounding exercise."),
            ("📊 Full Telemetry Check", "Assess my current fatigue and stress telemetry across all sensors."),
            ("🫁 Box Breathing", "Guide me through a four-stage box breathing routine."),
            ("🚀 Docking Stress", "I am feeling high anxiety during this docking phase."),
            ("💤 Sleep Reset", "Provide sleep and circadian rest guidance for spaceflight insomnia."),
            ("🎯 60s Focus Primer", "Guide me through a 60-second operational focus and presence check."),
        ]
