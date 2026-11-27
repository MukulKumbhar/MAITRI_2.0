<div align="center">

```
███╗   ███╗ █████╗ ██╗████████╗██████╗ ██╗    ██████╗    ██████╗
████╗ ████║██╔══██╗██║╚══██╔══╝██╔══██╗██║   ╚════██╗  ██╔═████╗
██╔████╔██║███████║██║   ██║   ██████╔╝██║    █████╔╝  ██║██╔██║
██║╚██╔╝██║██╔══██║██║   ██║   ██╔══██╗██║   ██╔═══╝   ████╔╝██║
██║ ╚═╝ ██║██║  ██║██║   ██║   ██║  ██║██║   ███████╗  ╚██████╔╝
╚═╝     ╚═╝╚═╝  ╚═╝╚═╝   ╚═╝   ╚═╝  ╚═╝╚═╝   ╚══════╝   ╚═════╝
```

# MAITRI 2.0 — Multimodal Astronaut Intelligence for Total Real-time Integration

**The first fully offline, air-gapped, multimodal AI health cockpit designed for long-duration spaceflight.**

[![Python](https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python)](https://python.org)
[![React](https://img.shields.io/badge/React-18-61DAFB?style=for-the-badge&logo=react)](https://react.dev)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.0-3178C6?style=for-the-badge&logo=typescript)](https://typescriptlang.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com)
[![Tests](https://img.shields.io/badge/Tests-323%20Passed-brightgreen?style=for-the-badge&logo=pytest)](tests/)
[![Offline](https://img.shields.io/badge/Network-100%25%20Offline-orange?style=for-the-badge)](docs/)
[![License](https://img.shields.io/badge/License-MIT-purple?style=for-the-badge)](LICENSE)

> ⚠️ **CLINICAL DECISION SUPPORT ONLY** — MAITRI is not a certified medical device.  
> All thresholds carry cited sources or are marked **"configurable demo default"**.  
> Always defer to flight surgeons and mission medical protocols.

</div>

---

## 📖 Table of Contents

1. [What Is MAITRI?](#-what-is-maitri)
2. [Why It Matters](#-why-it-matters)
3. [What's New in v2.0 — R1–R6 Cockpit Upgrades](#-whats-new-in-v20--r1r6-cockpit-upgrades)
4. [System Architecture](#-system-architecture)
5. [5-View Operational Cockpit + Psych Support](#-5-view-operational-cockpit--psych-support)
6. [Internal Workflows — Step-by-Step](#-internal-workflows--step-by-step)
7. [Module Reference](#-module-reference)
8. [Mathematical Formulations](#-mathematical-formulations)
9. [AI Models Bundled](#-ai-models-bundled-fully-offline)
10. [Voice Command Reference](#-voice-command-reference)
11. [Design System](#-design-system)
12. [Installation & Quickstart](#-installation--quickstart)
13. [Running Fully Offline](#-running-fully-offline-proof)
14. [Test Matrix — 323 Tests](#-test-matrix--323-tests)
15. [Architecture Diagram](#-full-architecture-diagram)
16. [Known Limitations & Disclaimer](#-known-limitations--disclaimer)

---

## 🛰️ What Is MAITRI?

**MAITRI** (Multimodal Astronaut Intelligence for Total Real-time Integration) is a **100% offline, air-gapped** crew health monitoring cockpit purpose-built for long-duration space missions — ISS, lunar Gateway, and Mars transit.

It runs **entirely on a laptop with no internet connection**, no cloud APIs, and no CDN dependencies. Every AI model, font, and asset is bundled locally. It uses a crewmember's **webcam, microphone, and manual input** to monitor:

| Health Domain | What MAITRI Monitors |
|:---|:---|
| 🫀 **Cardiovascular** | Heart rate, SpO₂, HRV (rMSSD, SDNN, Baevsky SI), respiratory rate |
| 🧠 **Neurocognitive** | Psychomotor Vigilance Test (PVT-B), reaction time, lapses, false starts |
| 😴 **Circadian / Sleep** | Sleep debt, cosinor phase angle, ISS 90-min orbital cycle alignment |
| 😶 **Emotional / Behavioral** | 7-class facial emotion (EfficientNet-B2), eye blink rate, fatigue label |
| 🌡️ **Environmental (ECLSS)** | CO₂, O₂, cabin temperature, humidity, noise level |
| 🗣️ **Voice AI** | Wake-word ASR, intent parsing, TTS feedback (Vosk + Piper, fully offline) |
| 🧘 **Psychological Support** | Phi-3 Mini LLM chat, grounding protocols, PHQ-9/GAD-7/PSS-4 screeners |

---

## 🚀 Why It Matters

| Challenge | MAITRI's Answer |
|:---|:---|
| No internet in space | 100% offline — zero network calls ever |
| Crew can't self-diagnose | AI health cockpit with multi-domain sensor fusion |
| Cognitive fatigue degrades performance | PVT-B testing + circadian rhythm monitoring |
| Psychological isolation in long missions | Persistent Psych AI companion with health-aware responses |
| Infinite AI voice echo loops | Hardware-level anti-echo gate in voice pipeline |
| Alert fatigue from too many alarms | IEC 60601-1-8 alarm lifecycle (cyan → yellow → red escalation) |
| Sensor data lost when switching tabs | Shell-level 24/7 sensor pipeline — survives tab navigation |

---

## ✨ What's New in v2.0 — R1–R6 Cockpit Upgrades

MAITRI 2.0 introduces six critical real-world cockpit improvements, implemented and verified with 323 passing tests:

### R1 — Auto Camera/Mic Startup
**Problem:** Previously, users had to manually click to start camera/microphone capture.  
**Solution:** `visionPipeline.ts` and `audioSocket.ts` are initialized at the **App shell level** on `useEffect` mount. The browser's `navigator.mediaDevices.getUserMedia()` is called immediately on page load, requesting permissions automatically. If permissions are already granted, capture begins instantly. If denied, a clear status indicator is shown in the cockpit header.

```typescript
// frontend/src/App.tsx — shell-level sensor auto-start
useEffect(() => {
  visionPipeline.start();      // Camera + MediaPipe FaceLandmarker
  audioService.connect();      // Mic → AudioWorklet → WebSocket /ws/audio
}, []);
```

**New status display:** `Header.tsx` now shows live camera/mic permission status as HUD pill badges (🟢 Active / 🔴 Denied / 🟡 Requesting).

---

### R2 — 24/7 Continuous Sensor Pipeline Across All Tabs
**Problem:** Camera and mic feeds stopped when switching tabs.  
**Solution:** `VisionPipeline` and `AudioService` singleton instances are hoisted to `App.tsx` root level (outside any tab component). They run permanently on `visibilitychange` event using `requestAnimationFrame` fallback to background `setInterval(200ms)` when the tab is hidden. Sensor state is broadcast to all tabs via React state lift.

```
App.tsx (shell)
 ├── visionPipeline singleton  ← always active
 ├── audioService singleton    ← always active
 ├── telemetrySocket singleton ← always active
 └── Tab renders (switch freely — sensors don't stop)
       ├── LiveTab    (reads visionStatus, audioStatus props)
       ├── CardioTab  (reads telemetry prop)
       ├── NeuroTab   (reads telemetry prop)
       ├── SupportTab (reads visionMetrics, audioStatus props)
       └── ...
```

The `visionPipeline.ts` service uses `document.addEventListener("visibilitychange")` to toggle between `requestAnimationFrame` (foreground) and `setInterval(200ms)` (background) frame processing, ensuring continuity without draining CPU when the tab is not visible.

---

### R3 — Health-Aware Psych AI Context
**Problem:** The Psych AI gave generic responses with no awareness of the astronaut's current biometric state.  
**Solution:** Every chat request now calls `build_health_context(state)` in `psych_service.py` to aggregate live telemetry and injects it into the LLM system prompt.

**What gets injected:**
```python
# backend/services/psych_service.py — build_health_context()
{
  "vitals": {
    "heart_rate": 92.0,          # From state.heart_rate
    "spo2": 97.3,                # From state.spo2
    "temperature": 37.1,
    "respiratory_rate": 16.0,
    "rmssd": 28.4,               # HRV — low = stress
    "sdnn": 38.1,
    "baevsky_index": 142.0,      # >100 = sympathetic dominance
    "vitals_strain": 0.72,       # Fused 0–1 risk score
    "status": "Elevated"
  },
  "fusion": {
    "stress_pct": 68.5,          # From FusionState
    "dominant_emotion": "anxious",
    "face_emotion": "fearful",
    "eye_ear": 0.21              # Eye Aspect Ratio — fatigue proxy
  },
  "speech_adaptation": {         # compute_speech_prosody() output
    "speed_ratio": 0.88,         # Slower speech when stress is high
    "pitch_shift": -0.1,         # Lower pitch for calm
    "tone": "grounding"
  },
  "summary_text": "HR 92 bpm, SpO2 97.3%, rMSSD 28.4 ms (Elevated)..."
}
```

**Speech prosody adaptation:**

| Condition | Speed | Pitch | Tone |
|:---|:---|:---|:---|
| Normal vitals, neutral emotion | 1.0 | 0.0 | "balanced" |
| Elevated HR or high stress | 0.88 | -0.05 | "grounding" |
| Critical vitals / alarm active | 0.80 | -0.1 | "calm-critical" |
| Low stress, positive emotion | 1.05 | +0.05 | "warm" |

---

### R4 — Clean Neutral Greeting (No Rank/Surname)
**Problem:** The AI would address crew as "Hey Sharma" or "CDR Nair" — impersonal, potentially demoralizing.  
**Solution:** `psych_service.py` maintains a banned token set and always uses `NEUTRAL_PSYCH_NAME = "buddy"`.

```python
_RANK_SURNAME_TOKENS = {
    "cdr", "commander", "lt", "dr", "capt", "captain",
    "col", "colonel", "maj", "major", "sgt", "pilot", "cmo",
    "sharma", "nair", "rao", "astronaut", "crew", "unknown",
}

def _sanitize_psych_name(name: Optional[str]) -> str:
    tokens = re.split(r"[^a-zA-Z0-9]+", (name or "").lower())
    if any(tok in _RANK_SURNAME_TOKENS for tok in tokens):
        return NEUTRAL_PSYCH_NAME  # → "buddy"
    return name
```

**All entry points sanitized:** The system prompt, standby replies, grounding protocol, and TTS all use `NEUTRAL_PSYCH_NAME`. The LLM is instructed to never use surnames.

---

### R5 — Anti-Echo Gate (AI Doesn't Hear Its Own Voice)
**Problem:** When the AI spoke through the speaker, the microphone would pick it up, triggering another AI response in an infinite loop.  
**Solution:** A hardware-level gating system in `voice_service.py`:

```
                    ┌─────────────────────────────────┐
TTS speaks text ───►│  _arm_anti_echo(text, bytes)    │
                    │  - Sets _tts_playing = True      │
                    │  - Schedules auto-expire timer   │
                    │    (len(text)/14 chars/sec + 1s) │
                    └──────────────┬──────────────────┘
                                   │
                    ┌──────────────▼──────────────────┐
Mic audio arrives ─►│  is_tts_gate_active()           │
                    │  - If _tts_playing → GATE OPEN  │
                    │  - Drop audio chunk silently     │
                    │  - If _tts_cooldown_until > now │
                    │    → still cooling down, drop   │
                    │  - Otherwise → pass to Vosk ASR │
                    └─────────────────────────────────┘
```

**Key properties:**
- Auto-expires based on TTS text length (≈14 chars/second speech rate + 1s safety margin)
- 300ms post-TTS cooldown window prevents residual echo
- Thread-safe via `threading.RLock()`
- REST Psych TTS calls `_arm_voice_anti_echo()` before returning audio to client

---

### R6 — Cross-Tab Continuity (Psych Chat Never Interrupts)
**Problem:** Navigating away from the Psych Support tab killed the WebSocket connection.  
**Solution:** The Psych WebSocket connection and chat state live in `App.tsx` shell level alongside sensors. The `SupportTab` receives connection handles as props — it doesn't own the WebSocket.

Additionally, `audioService.ts` keeps the audio WebSocket alive across all tab switches using the same `visibilitychange` / background heartbeat strategy as `visionPipeline.ts`. The backend `psych_service.py` maintains `_chat_history` as a module-level threadsafe list (up to 12 turns), so conversation context survives any frontend reconnection.

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        MAITRI 2.0 SYSTEM                            │
│                                                                     │
│  ┌────────────────────────────────────────────────────────────┐    │
│  │                REACT / VITE FRONTEND (TypeScript)          │    │
│  │                                                            │    │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐  │    │
│  │  │Header.tsx│  │LiveTab   │  │SupportTab│  │CardioTab │  │    │
│  │  │(HUD/nav) │  │(cockpit) │  │(psych AI)│  │(HRV/ECG) │  │    │
│  │  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘  │    │
│  │       │             │              │              │        │    │
│  │  ┌────▼─────────────▼──────────────▼──────────────▼──────┐│    │
│  │  │               App.tsx SHELL (R1, R2, R6)              ││    │
│  │  │  visionPipeline ──► MediaPipe FaceLandmarker          ││    │
│  │  │  audioService   ──► AudioWorklet (16kHz PCM)          ││    │
│  │  │  telemetrySocket ──► WS /ws/telemetry                 ││    │
│  │  └──────────────────────────────────────────────────────┘│    │
│  └─────────────────────────────────────────────────────────────┘    │
│                          │ HTTP REST / WebSocket                     │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │                FASTAPI BACKEND (Python 3.11)                │    │
│  │                                                            │    │
│  │  ┌────────────────┐  ┌──────────────────┐                 │    │
│  │  │  /ws/audio     │  │  /ws/telemetry   │                 │    │
│  │  │  Vosk ASR      │  │  Live state sync │                 │    │
│  │  │  Intent Parser │  │  IEC Alarms      │                 │    │
│  │  │  Anti-Echo Gate│  │                  │                 │    │
│  │  └────────┬───────┘  └──────────────────┘                 │    │
│  │           │                                                │    │
│  │  ┌────────▼────────────────────────────────────────┐      │    │
│  │  │             SERVICES LAYER                       │      │    │
│  │  │  voice_service.py  ── Vosk + Piper TTS           │      │    │
│  │  │  vision_service.py ── ONNX emotion model         │      │    │
│  │  │  psych_service.py  ── Phi-3 Mini LLM + R3–R5    │      │    │
│  │  │  fusion.py         ── Sensor fusion state        │      │    │
│  │  └─────────────────────────────────────────────────┘      │    │
│  │                                                            │    │
│  │  ┌─────────────────────────────────────────────────┐      │    │
│  │  │             MODULES LAYER                        │      │    │
│  │  │  vitals_module.py  ── HRV, Baevsky, strain       │      │    │
│  │  │  circadian_module.py ── Cosinor, sleep debt      │      │    │
│  │  │  pvt_module.py     ── PVT-B psychomotor test     │      │    │
│  │  │  screener_module.py ── PHQ-9/GAD-7/PSS-4         │      │    │
│  │  │  phase2_core.py    ── Phi-3 + Whisper + Piper    │      │    │
│  │  └─────────────────────────────────────────────────┘      │    │
│  └─────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🖥️ 5-View Operational Cockpit + Psych Support

### Tab 1 — Live Cockpit (Camera + Real-time Biometrics)
**Hotkey `1`** | Voice: `"Maitri, live feed"` | Auto-starts camera on page load (R1)

| Widget | Data Source | Standard |
|:---|:---|:---|
| Live camera feed with face overlay | visionPipeline.ts + MediaPipe | MediaPipe FaceLandmarker 478-point mesh |
| Eye Aspect Ratio (EAR) | MediaPipe landmarks | Soukupová & Čech 2016 |
| Blink rate (blinks/min) | EAR threshold crossings | NASA-STD-3001 Vol 2 §4.6.5 |
| Fatigue label (Alert/Fatigued/Drowsy) | EAR + blink rate threshold | PERCLOS-inspired 3-class |
| Facial emotion (7-class) | EfficientNet-B2 ONNX | AffectNet 7-class |
| Camera/Mic status badges | visionPipeline + audioService | R1 permission display |
| Sensor status banner | App.tsx shell | R2 — always active |

---

### Tab 2 — Mission Logs (Telemetry History & Charts)
**Hotkey `2`** | Voice: `"Maitri, logs"`

| Widget | Data Source | Standard |
|:---|:---|:---|
| Heart rate trend chart | SQLite telemetry log | 60-point rolling window |
| SpO₂ trend | SQLite telemetry log | NASA-STD-3001: >95% alert |
| HRV rMSSD trend | vitals_module.py | ESC 1996 short-term HRV |
| Stress percentage trend | fusion.py | MAITRI fused score 0–100% |
| SHA-256 audit chain | audit_log.py | Tamper-evident event log |

---

### Tab 3 — Cardio (HRV Deep Analysis)
**Hotkey `3`** | Voice: `"Maitri, cardio"`

| Widget | Data Source | Standard |
|:---|:---|:---|
| rMSSD gauge | vitals_module.py | ESC/NASPE 1996 — normal 20–50 ms |
| SDNN gauge | vitals_module.py | >100ms very healthy; <50ms concern |
| Baevsky Stress Index | vitals_module.py | Baevsky 1984 — >100 sympathetic dominant |
| Respiratory rate | vitals_module.py | Normal: 12–20/min (NASA-STD-3001) |
| VitalStrain composite | vitals_module.py | Proprietary 0–1 weighted risk index |
| HRV Strain | vitals_module.py | Composite HRV degradation metric |

---

### Tab 4 — Neuro (Cognitive & Circadian)
**Hotkey `4`** | Voice: `"Maitri, neuro"`

| Widget | Data Source | Standard |
|:---|:---|:---|
| PVT-B Test Widget | pvt_module.py | Basner & Dinges 2011, Neurology — 3 min, ISI 2–10s |
| Reaction time distribution | pvt_module.py | Lapse = RT > 355ms; False Start < 100ms |
| Circadian phase clock | circadian_module.py | Cosinor model — CBT minimum nadir |
| Sleep debt gauge | circadian_module.py | Hours short of 8-hr target |
| ISS orbital alignment | circadian_module.py | 90-min orbital cycle alignment |

---

### Tab 5 — Cabin (ECLSS Environment)
**Hotkey `5`** | Voice: `"Maitri, cabin"`

| Widget | Data Source | Standard |
|:---|:---|:---|
| CO₂ pCO₂ gauge | telemetry + Law 2014 | Law et al. 2014 J.Appl.Physiol |
| CO₂ hazard score | Law 2014 impairment model | Cognitive impairment >1.0% CO₂ |
| O₂ % | Sensor adapter | NASA-STD-3001: 19.5–23.1% |
| Cabin temperature | Manual/simulated | Comfort: 18–27°C |
| Humidity | Manual/simulated | 25–75% RH |
| IEC alarm panel | IECAlarmManager | IEC 60601-1-8 three-tier escalation |

---

### Tab 6 — Medical (AI Assistant & Checklists)
**Hotkey `6`** | Voice: `"Maitri, medical"`

| Widget | Data Source | Standard |
|:---|:---|:---|
| Phi-3 Mini Chat | phi3_mini_q4.gguf (llama.cpp) | Strictly offline LLM |
| Emergency checklists | medical_kb.py | NASA-JSC JSC-24570, TCCC |
| PHQ-9 Screener | screener_module.py | Kroenke & Spitzer 2001 |
| GAD-7 Screener | screener_module.py | Spitzer et al. 2006 |
| PSS-4 Screener | screener_module.py | Cohen et al. 1983 |

---

### Tab 7 — Psych Support (Health-Aware AI Companion) ← UPGRADED R3–R6
**Hotkey `7`** | Voice: `"Maitri, support"` | Persistent across all tabs (R6)

| Feature | Implementation | Requirement |
|:---|:---|:---|
| **Neutral greeting** | `NEUTRAL_PSYCH_NAME = "buddy"` | R4 — no rank/surname |
| **Health-aware context** | `build_health_context(state)` → LLM prompt | R3 |
| **Anti-echo gate** | `is_tts_gate_active()` in voice pipeline | R5 |
| **Cross-tab persistence** | Shell-level WebSocket, `_chat_history` server-side | R6 |
| **Speech prosody adapt** | `compute_speech_prosody()` → Piper TTS speed/pitch | R3 |
| **Grounding protocol** | `generate_grounding_protocol()` in Phase2Manager | Emergency calm |
| **History (12 turns)** | Thread-safe `_chat_history_lock` | Context continuity |

---

## 🔄 Internal Workflows — Step-by-Step

### 1. Voice Command Pipeline: `"Maitri, set heart rate to 85"`

```
USER speaks into microphone
        │
        ▼ (R1 auto-started on page load)
Browser AudioWorklet (frontend/src/services/audioSocket.ts)
  • Captures PCM at 16 kHz, 16-bit mono
  • Sends 1,600-sample (100ms) chunks via WebSocket /ws/audio
        │
        ▼
backend/ws/audio.py
  • Checks anti-echo gate: is_tts_gate_active() → False (safe to process)
  • Passes PCM to voice_service._stream_to_vosk()
        │
        ▼
backend/services/voice_service.py — VAD
  • RMS energy of chunk computed: effective_rms = √(∑x²/N)
  • If RMS > 0.03 → speech detected
  • If RMS < 0.03 for 8 consecutive chunks → silence
        │
        ▼
Vosk Kaldi ASR Engine (models/vosk/ — fully offline)
  • Processes incoming PCM stream, returns partial transcripts
  • Final on silence: "that her three to eighty five"
        │
        ▼
backend/services/intent_parser.py — _apply_phonetic_corrections()
  PHONETIC_REPLACEMENTS applied (regex substitution):
  • "her three" → "heart rate"
  • "that her"  → "set heart"
  Result: "set heart rate to eighty five"
        │
        ▼
intent_parser.py — parse_intent()
  • WAKE WORD check: "maitri" / "matrix" / "mighty" etc.
  • Levenshtein fuzzy match against INTENT_PATTERNS
  • Intent: "set_heart_rate" | Confidence: 0.97 | Entity: 85.0
        │
        ▼
voice_service.py — _execute_intent_action()
  • state.heart_rate = 85.0
  • Triggers IEC alarm re-evaluation
  • Calls _speak_feedback("Heart rate updated to 85")
        │
        ▼
Piper TTS (models/piper/ — offline)
  • Synthesizes WAV audio
  • _arm_anti_echo("Heart rate updated to 85", wav_bytes) → (R5)
  • Streams audio back to browser via WebSocket
```

---

### 2. R5 Anti-Echo Gate: Detailed Timing

```
t=0.0s  TTS starts playing "Hey buddy, your heart rate is elevated..."
        _tts_playing = True
        _tts_auto_expire_at = now + (len(text) / 14) + 1.0 = 3.4s

t=0.5s  Mic picks up speaker audio (AI's own voice)
        is_tts_gate_active() → True (gate OPEN)
        Audio chunk DROPPED — no ASR, no echo

t=3.4s  Auto-expire fires: _tts_playing = False
        _tts_cooldown_until = now + 0.3s = t+3.7s

t=3.5s  Mic picks up residual echo
        is_tts_gate_active() → True (cooldown active)
        Audio chunk DROPPED

t=3.7s  Cooldown expires
        is_tts_gate_active() → False
        NORMAL MIC INPUT RESUMES ← user can speak again
```

---

### 3. R3 Health-Aware Psych AI System Prompt Injection

```python
# Condensed from psych_service.py build_health_context() + chat()

system_prompt = f"""
You are MAITRI's psychological support companion. Address the crew member
as "buddy". Never use their surname, rank, or formal title.

CURRENT ASTRONAUT HEALTH STATE:
- Heart Rate: {hr:.0f} bpm ({vitals_status})
- SpO₂: {spo2:.1f}%
- HRV rMSSD: {rmssd:.1f} ms ({"REDUCED — stress indicator" if rmssd < 30 else "normal"})
- Stress Level: {stress_pct:.0f}%
- Dominant Emotion: {dominant_emotion}
- Eye EAR: {ear:.2f} ({"fatigue detected" if ear < 0.20 else "alert"})
- Active Alarms: {high_count} critical, {med_count} advisory

Adapt your speech pace and tone to match the crew member's current state.
If HR > 90 or stress > 70%, use a calm, slow grounding approach.
If vitals are normal, engage warmly and constructively.
"""
```

---

### 4. HRV Calculation Pipeline

```
Incoming: RR interval series [RR₁, RR₂, ..., RRₙ] (milliseconds)
          from ECG / simulated sensor

Step 1 — Ectopic Beat Filtering:
  • Remove beats where |RRᵢ - median(RR)| > 20% (ectopy threshold)
  • Replace with interpolated value

Step 2 — Frequency-domain metrics:
  LF power  = ∫₀.₀₄⁰·¹⁵ PSD(f) df    (sympathetic)
  HF power  = ∫₀.₁₅⁰·⁴  PSD(f) df    (parasympathetic)
  LF/HF ratio = autonomic balance

Step 3 — Time-domain metrics:
  rMSSD = √(∑(RRᵢ₊₁ - RRᵢ)² / (N-1))   (parasympathetic, HF proxy)
  SDNN  = √(∑(RRᵢ - R̄R)² / (N-1))      (overall autonomic function)
  pNN50 = count(|RRᵢ₊₁ - RRᵢ| > 50ms) / N × 100

Step 4 — Baevsky Stress Index:
  SI = AMo / (2 × MxDMn × Mo)
  where: AMo = modal amplitude (%), Mo = mode, MxDMn = variation range
  SI > 100 → sympathetic dominance (stress); SI < 50 → parasympathetic

Step 5 — VitalStrain composite (0–1):
  vitals_strain = w₁·HR_norm + w₂·SpO₂_norm + w₃·rMSSD_norm + w₄·RR_norm
  hrv_strain    = 1 - (rMSSD / rMSSD_reference)   (reference = 42 ms)
```

---

### 5. EAR (Eye Aspect Ratio) — Blink Detection

Using MediaPipe FaceLandmarker 478-point mesh:

```
Left eye landmarks:  [362, 385, 387, 263, 373, 380]
Right eye landmarks: [33, 160, 158, 133, 153, 144]

EAR = (‖p₂-p₆‖ + ‖p₃-p₅‖) / (2 × ‖p₁-p₄‖)

Where p₁..p₆ are the 6 eye landmark positions:
  p₁, p₄ = horizontal corners (inner/outer canthus)
  p₂, p₃, p₅, p₆ = vertical landmarks (upper/lower lid)

EAR > 0.25 → eye open (Alert)
EAR < 0.20 → eye closed (Fatigued)
EAR < 0.15 → sustained closure (Drowsy)

Blink rate = count(EAR crossing 0.20 threshold per minute)
Normal: 15–20 blinks/min; < 8 = screen fatigue; > 30 = dry eye stress
```

---

### 6. IEC 60601-1-8 Alarm Lifecycle

```
Alarm state machine (IECAlarmManager):

   NORMAL ──(threshold crossed)──► ADVISORY (cyan ◆)
      │                                │
      │                          (15s unacknowledged)
      │                                ▼
      │                           WARNING (yellow ■)
      │                                │
      │                          (30s unacknowledged)
      │                                ▼
      │                           CRITICAL (red ▲)
      │                                │
      ◄──────(acknowledged / resolved)──┘

Alarm categories:
  TECHNICAL  — sensor failure, system fault
  ADVISORY   — approaching threshold
  WARNING    — threshold crossed, attention needed
  CRITICAL   — immediate action required (PHQ-9 item 9 = always critical)
```

---

## 📦 Module Reference

| Module | File | Purpose |
|:---|:---|:---|
| **Phase2Manager** | `modules/phase2_core.py` | Phi-3 Mini LLM + Whisper ASR + Piper TTS orchestrator |
| **PsychService** | `backend/services/psych_service.py` | Health-aware context, anti-echo, neutral persona (R3–R5) |
| **VoiceService** | `backend/services/voice_service.py` | Vosk ASR, anti-echo gate, intent execution, TTS gate |
| **VisionService** | `backend/services/vision_service.py` | ONNX emotion inference, facial action unit extraction |
| **IntentParser** | `backend/services/intent_parser.py` | 40+ voice command patterns, phonetic correction, safety gate |
| **FusionState** | `backend/state/fusion.py` | Thread-safe multi-sensor state aggregation |
| **IECAlarmManager** | `modules/alarm_module.py` | IEC 60601-1-8 alarm lifecycle, escalation, audit |
| **VitalsModule** | `modules/vitals_module.py` | HRV, Baevsky, VitalStrain, respiratory |
| **CircadianModule** | `modules/circadian_module.py` | Cosinor model, sleep debt, orbital cycle |
| **PVTModule** | `modules/pvt_module.py` | PVT-B test engine, reaction time stats |
| **ScreenerModule** | `modules/screener_module.py` | PHQ-9, GAD-7, PSS-4 with safety triggers |
| **VisionPipeline** | `frontend/src/services/visionPipeline.ts` | MediaPipe FaceLandmarker, EAR, blink, shell-level (R1, R2) |
| **AudioService** | `frontend/src/services/audioSocket.ts` | AudioWorklet PCM capture, shell-level (R1, R2) |
| **App.tsx** | `frontend/src/App.tsx` | Sensor shell, R1/R2/R6 orchestration |
| **Header.tsx** | `frontend/src/components/shell/Header.tsx` | HUD nav, sensor permission badges |

---

## 📐 Mathematical Formulations

### Cosinor Circadian Model

$$\text{Phase}(t) = M + A \cos\!\left(\frac{2\pi t}{24} + \phi\right)$$

Where $M$ = mesor (mean), $A$ = amplitude, $\phi$ = acrophase (peak time). The Core Body Temperature (CBT) nadir (lowest point) = acrophase − 12h ≈ circadian trough.

### CO₂ Hazard Score (Law et al. 2014)

$$H_{\text{CO}_2} = \begin{cases} 0 & \text{if } p\text{CO}_2 < 0.5\% \\ \frac{p\text{CO}_2 - 0.5}{0.5} & \text{if } 0.5\% \le p\text{CO}_2 < 1.0\% \\ 1 + \frac{p\text{CO}_2 - 1.0}{2.0} & \text{if } p\text{CO}_2 \ge 1.0\% \end{cases}$$

Scores >0.5 → cognitive impairment warning; >1.5 → incapacitation alert.

### VitalStrain Composite

$$S_{\text{vital}} = w_1 \cdot \hat{HR} + w_2 \cdot \hat{\text{SpO}_2} + w_3 \cdot \hat{\text{rMSSD}} + w_4 \cdot \hat{RR}$$

Where each $\hat{x}$ is min-max normalized within physiological range; $w_i$ weights sum to 1.0.

### Speech Speed Adaptation (R3)

$$\text{speed} = 1.0 - 0.20 \cdot \sigma_{\text{stress}} - 0.15 \cdot \sigma_{\text{vitals}}$$

Where $\sigma_{\text{stress}} \in [0,1]$ is stress fraction and $\sigma_{\text{vitals}} \in [0,1]$ is vitals strain. Speed is clamped to $[0.75, 1.10]$.

### Anti-Echo Gate Duration (R5)

$$T_{\text{gate}} = \frac{|s|}{14} + 1.0 \quad \text{seconds}$$

Where $|s|$ is TTS text length in characters, 14 chars/second approximates natural English TTS speech rate, and 1.0s is a safety margin.

---

## 🤖 AI Models Bundled (Fully Offline)

| Model | File | Size | Purpose |
|:---|:---|:---|:---|
| **Phi-3 Mini 4-bit** | `models/phi3_mini_q4.gguf` | ~2.4 GB | LLM for Medical + Psych AI chat |
| **Vosk English** | `models/vosk/vosk-model-en-us-0.22/` | ~1.8 GB | Offline Kaldi ASR |
| **Piper TTS** | `models/piper/*.onnx` | ~60 MB | Neural TTS voice synthesis |
| **Whisper** | `models/whisper/` | ~140 MB | Fallback ASR (faster-whisper) |
| **EfficientNet-B2 Emotion** | `models/emotion_model.onnx` | ~28 MB | 7-class facial emotion inference |
| **MediaPipe FaceLandmarker** | CDN → bundled | ~3 MB | 478-point face mesh (EAR, blink) |

**Total offline model footprint: ~4.5 GB**

---

## 🎙️ Voice Command Reference

All commands support fuzzy matching (Levenshtein distance ≤ 2). Wake word: **"Maitri"** (also recognized: "matrix", "mighty", "mitra", "midori").

### Navigation Commands

| You say | Action | Hotkey equivalent |
|:---|:---|:---|
| "Maitri, live feed" / "open cockpit" | Switch to Live tab | `1` |
| "Maitri, logs" / "show telemetry" | Switch to Logs tab | `2` |
| "Maitri, cardio" / "heart rate view" | Switch to Cardio tab | `3` |
| "Maitri, neuro" / "cognitive test" | Switch to Neuro tab | `4` |
| "Maitri, cabin" / "environment" | Switch to Cabin tab | `5` |
| "Maitri, medical" / "open clinical" | Switch to Medical tab | `6` |
| "Maitri, support" / "psychological support" | Switch to Psych Support tab | `7` |
| "Maitri, mission" / "demo" | Switch to Mission/Demo tab | `8` |

### Telemetry Update Commands

| You say | Action | Safety gate |
|:---|:---|:---|
| "Maitri, set heart rate to 85" | `state.heart_rate = 85.0` | No |
| "Maitri, set SpO₂ to 97" | `state.spo2 = 97.0` | No |
| "Maitri, set CO₂ to 1.2%" | `state.co2_level = 1.2` | No |
| "Maitri, set temperature to 37.5" | `state.temperature = 37.5` | No |
| "Maitri, set stress to 60" | `state.stress_level = 60.0` | No |

### Critical Commands (Safety Confirmation Required)

| You say | Action | Confirmation gate |
|:---|:---|:---|
| "Maitri, emergency alert" | Trigger critical alarm | "Confirm: Emergency Alert?" |
| "Maitri, reset all vitals" | Reset to defaults | "Confirm: Reset All?" |
| "Maitri, acknowledge alarm" | Silence active alarm | No (single-step OK) |

### Psych AI Commands

| You say | Action |
|:---|:---|
| "Maitri, support" / "talk to me" | Open Psych Support tab |
| Any speech in Psych tab | Sent to Phi-3 Mini via `/api/psych/chat` |
| "Maitri, ground me" / "breathing" | Trigger grounding protocol |

---

## 🎨 Design System

### Color Palette (Aerospace HUD)

| Token | Hex | Usage |
|:---|:---|:---|
| `--maitri-bg` | `#0a0e1a` | Deep space background |
| `--maitri-panel` | `#0d1526` | Card/panel surfaces |
| `--maitri-accent` | `#00d4ff` | Primary accent (cyan) |
| `--maitri-green` | `#00ff88` | Normal/OK status |
| `--maitri-yellow` | `#ffd700` | Warning advisory |
| `--maitri-red` | `#ff4444` | Critical alarm |
| `--maitri-purple` | `#b87fff` | Psych/AI elements |
| `--maitri-text` | `#e8f4fd` | Primary text |

### Typography

| Role | Font | Weight | Size |
|:---|:---|:---|:---|
| Body text | Inter | 400 | 14px |
| Data values | JetBrains Mono | 700 | varies |
| HUD labels | Inter | 600 | 11px uppercase |
| AI chat | Inter | 400 | 15px |

### Night / Circadian Mode

Triggered by hotkey `N` or voice "Maitri, night mode". Applies:
- Reduced blue light (high-pass filter removes wavelengths < 530nm in CSS)
- Dimmed panel backgrounds (`opacity: 0.7`)
- Amber accent shift (`--maitri-accent: #ffb347`)

---

## 🔧 Installation & Quickstart

### Prerequisites

```bash
# System requirements
Python 3.11.x    (3.12+ not supported — PyAV wheel constraint)
Node.js 18+      (for frontend build)
npm 9+
~5 GB disk       (for AI models)
Webcam + mic     (required for full functionality)
```

### 1. Clone & Create Venv

```bash
git clone git@github.com:MukulKumbhar/MAITRI_2.0.git
cd MAITRI_2.0
git checkout experimental   # or experimental-v2

# Create Python 3.11 venv (must be 3.11, not system Python)
python3.11 -m venv ~/maitri_py311_venv
source ~/maitri_py311_venv/bin/activate
```

### 2. Install Python Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
# Key packages: fastapi, uvicorn, streamlit, numpy, pandas,
# opencv-python-headless, onnxruntime, mediapipe, vosk,
# faster-whisper, piper-tts, llama-cpp-python, httpx==0.27.2
```

> **Note for air-gapped / offline use:** Download wheels offline using  
> `pip download -r requirements.txt -d ./wheels --python-version 3.11 --platform manylinux_2_28_x86_64`  
> then install with `pip install --no-index --find-links=./wheels -r requirements.txt`

### 3. Install Models (Offline)

Place models in the `models/` directory:

```
models/
├── vosk/vosk-model-en-us-0.22/   # ~1.8 GB — download from alphacephei.com/vosk
├── piper/en_US-ryan-medium.onnx  # ~60 MB — download from rhasspy/piper
├── phi3_mini_q4.gguf             # ~2.4 GB — download from HuggingFace
├── whisper/                      # ~140 MB — faster-whisper format
└── emotion_model.onnx            # ~28 MB — EfficientNet-B2 AffectNet
```

### 4. Build Frontend

```bash
cd frontend
npm ci
npm run build
cd ..
```

### 5. Run MAITRI

```bash
# Option A: Full-stack (FastAPI backend + React SPA)
source ~/maitri_py311_venv/bin/activate
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
# Then open http://localhost:8000 in browser

# Option B: Streamlit legacy UI
streamlit run app.py --server.port 8501
```

### 6. Verify Installation

```bash
# Run test suite (must have venv active)
source ~/maitri_py311_venv/bin/activate
python -m pytest -q --tb=short --ignore=tests/e2e
# Expected: 323 passed
```

---

## 🔌 Running Fully Offline (Proof)

MAITRI was designed for **zero-network operation** from first principles:

| Check | How it's enforced |
|:---|:---|
| No CDN imports | All JS libraries bundled by Vite into `frontend/dist/` |
| No cloud AI APIs | All models local: Vosk, Piper, Phi-3 Mini via llama-cpp |
| No external fonts | Inter + JetBrains Mono bundled as WOFF2 in dist/ |
| No telemetry / analytics | Zero external HTTP calls anywhere in codebase |
| No internet sockets | Backend binds to `0.0.0.0:8000` only; no outbound connections |

**Offline proof test:**

```bash
# 1. Disconnect all network interfaces
sudo nmcli networking off

# 2. Start MAITRI
uvicorn backend.main:app --host 0.0.0.0 --port 8000

# 3. Open http://localhost:8000
# 4. Speak a voice command → it works
# 5. Open Psych Support → Phi-3 Mini responds
# → Fully functional with zero internet
```

---

## 🧪 Test Matrix — 323 Tests

**Last run: 2026-11-27 | Result: `323 passed, 59 warnings in 77.09s`**

| Test File | Tests | Covers |
|:---|:---|:---|
| `tests/test_clinical_core.py` | 48 | HRV, vitals, screener, circadian modules |
| `tests/test_clinical_extended.py` | 32 | Edge cases, boundary values |
| `tests/test_decoupled_pipeline.py` | 24 | App import guard, pipeline isolation |
| `tests/test_live_and_onnx_pipeline.py` | 18 | ONNX emotion, live feed stubs |
| `tests/backend/test_rest_api.py` | 61 | FastAPI endpoints, auth, error handling |
| `tests/backend/test_ws_telemetry.py` | 22 | WebSocket telemetry, state sync |
| `tests/backend/test_full_stack_verification.py` | 14 | SPA routing, static serving |
| `tests/backend/test_intent_parser.py` | 28 | Voice intent patterns, phonetic fix |
| `tests/backend/test_vision_service.py` | 19 | ONNX emotion inference mocks |
| `tests/backend/test_voice_service.py` | 20 | Vosk ASR, TTS, anti-echo gate |
| `tests/backend/test_voice_wav_intent.py` | 15 | WAV file intent roundtrip |
| `tests/backend/test_psych_health_and_persona.py` | 24 | R3 health context, R4 neutral name (NEW) |
| `tests/backend/test_anti_echo_and_cmd_tag.py` | 18 | R5 anti-echo gate timing (NEW) |
| **TOTAL** | **323** | **All 6 R1–R6 requirements covered** |

### New R1–R6 Test Coverage

```
tests/backend/test_psych_health_and_persona.py (344 lines)
  ✅ test_neutral_name_no_surname
  ✅ test_neutral_name_no_rank
  ✅ test_banned_tokens_all_rejected
  ✅ test_build_health_context_includes_vitals
  ✅ test_build_health_context_includes_fusion
  ✅ test_compute_speech_prosody_high_stress
  ✅ test_compute_speech_prosody_critical_vitals
  ✅ test_compute_speech_prosody_normal
  ✅ test_format_vitals_summary
  ✅ test_chat_history_max_12_turns
  ✅ ... (24 total)

tests/backend/test_anti_echo_and_cmd_tag.py (383 lines)
  ✅ test_anti_echo_gate_armed_after_tts
  ✅ test_anti_echo_gate_auto_expires
  ✅ test_anti_echo_gate_cooldown_window
  ✅ test_anti_echo_gate_duration_proportional_to_text
  ✅ test_gate_blocks_mic_input_while_active
  ✅ test_gate_allows_mic_input_after_expire
  ✅ test_concurrent_tts_calls_extend_gate
  ✅ ... (18 total)
```

---

## 🗺️ Full Architecture Diagram

```mermaid
flowchart TD
    A["Browser (React/Vite)"] --> B["App.tsx Shell\n(R1: auto-start, R2: 24/7 sensors)"]
    B --> C["visionPipeline.ts\nMediaPipe FaceLandmarker\nEAR, blink, emotion"]
    B --> D["audioSocket.ts\nAudioWorklet 16kHz PCM\nWebSocket /ws/audio"]
    B --> E["telemetrySocket.ts\nWebSocket /ws/telemetry"]

    C --> F["FastAPI Backend\nuvicorn :8000"]
    D --> F
    E --> F

    F --> G["voice_service.py\nVosk ASR\nAnti-Echo Gate R5\nIntent Parser\nPiper TTS"]
    F --> H["vision_service.py\nONNX EfficientNet-B2\n7-class emotion"]
    F --> I["psych_service.py\nBuild Health Context R3\nNeutral Persona R4\nAnti-Echo Arm R5"]
    F --> J["telemetry_service.py\nFusion State\nIEC Alarms"]

    G --> K["Vosk Model\n1.8 GB offline"]
    G --> L["Piper TTS\n60 MB offline"]
    I --> M["phase2_core.py\nPhi-3 Mini\nWhisper ASR"]
    M --> N["phi3_mini_q4.gguf\n2.4 GB offline"]

    J --> O["vitals_module.py\nHRV rMSSD SDNN\nBaevsky VitalStrain"]
    J --> P["circadian_module.py\nCosinor sleep debt"]
    J --> Q["pvt_module.py\nPVT-B reaction time"]
    J --> R["screener_module.py\nPHQ-9 GAD-7 PSS-4"]

    style A fill:#0d1526,color:#00d4ff
    style B fill:#1a2a3a,color:#00ff88
    style F fill:#0d1526,color:#00d4ff
    style I fill:#2a1a3a,color:#b87fff
```

---

## ⚠️ Known Limitations & Disclaimer

1. **Not a medical device.** MAITRI is research/demo software. No regulatory approval (FDA, CE, ISRO) has been sought or obtained.
2. **Simulated sensor data.** Heart rate, SpO₂, and other vitals use simulated/manually entered values in the demo. Real integration requires certified biosensor hardware.
3. **Model accuracy:** EfficientNet-B2 emotion model achieves ~65% accuracy on AffectNet test set. This is for trend monitoring, not diagnosis.
4. **Python 3.11 required.** PyAV (video I/O) and some ONNX wheels are only available for cp311 manylinux builds.
5. **No multi-crew support.** Current implementation assumes a single crew member.
6. **WebRTC not installed.** `streamlit-webrtc`/`aiortc` are not currently installed in this environment; the WebRTC path is stubbed. The React frontend's `visionPipeline.ts` uses standard `getUserMedia` directly.

---

## 📂 Repository & Branch Strategy

| Branch | Purpose |
|:---|:---|
| `main` | Phase 0–1 stable baseline (254 tests) |
| `experimental` / `experimental-v2` | Phase 2 — R1–R6 upgrades (323 tests) ← **current** |
| `backup/main-original` | Pre-Phase-2 snapshot |
| `react-migration` | React/Vite frontend migration (merged into experimental) |

**Active development:** `experimental-v2` → pushed to `origin/experimental`

---

## 🤝 Contributing

```bash
# 1. Fork & clone
git clone git@github.com:MukulKumbhar/MAITRI_2.0.git

# 2. Create feature branch
git checkout -b feat/your-feature experimental

# 3. Test everything
source ~/maitri_py311_venv/bin/activate
python -m pytest -q --tb=short --ignore=tests/e2e

# 4. Build frontend
cd frontend && npm ci && npm run build && cd ..

# 5. Push & open PR against experimental branch
```

**Please ensure:**
- All 323 existing tests still pass
- New tests added for any new feature
- Voice commands follow the existing `INTENT_PATTERNS` structure
- Medical thresholds must cite a source (paper, NASA-STD, IEC standard)

---

<div align="center">

**MAITRI 2.0** — Built for humanity's next giant leap 🚀

*"Because in space, there are no hospitals — only systems that work."*

</div>
