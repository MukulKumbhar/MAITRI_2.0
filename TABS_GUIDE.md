# 🛰️ MAITRI 2.0 — Complete Tabs & Features Guide

> Every screen, every button, every number — explained simply.

---

## 📋 Quick Tab Index

| # | Tab | What it's for | Hotkey |
|---|-----|---------------|--------|
| — | [**Header (Always Visible)**](#-header--always-visible) | Navigation, sensor status, system controls | — |
| 1 | [**Overview**](#1-overview-tab) | Full-system health snapshot at a glance | `1` |
| 2 | [**Cardio**](#2-cardio-tab) | Deep heart & cardiovascular analysis | `2` |
| 3 | [**Neuro**](#3-neuro-tab) | Brain performance, sleep & mental screeners | `3` |
| 4 | [**Cabin**](#4-cabin-tab) | Air quality & spacecraft environment | `4` |
| 5 | [**Medical**](#5-medical-tab) | Emergency checklists & offline AI doctor | `5` |
| 6 | [**Mission Logs**](#6-mission-logs-tab) | History charts, trends & session data | `6` |
| 7 | [**Live**](#7-live-tab) | Live camera feed, face analysis & vitals entry | `7` |
| 8 | [**Mission / Demo**](#8-mission--demo-tab) | Ground comms, DTN relay & medical dossier | `8` |
| 9 | [**Psych Support**](#9-psych-support-tab) | AI mental health companion | `9` |

---

## 📌 Header — Always Visible

The header stays stuck to the top no matter which tab you're on. It's your cockpit control bar.

### 🛰️ MAITRI Title & Offline Badge
- Shows **"Project MAITRI 2.0"** with a green **"OFFLINE AIR-GAPPED"** badge.
- The badge confirms no data is leaving your device — everything runs locally.

### 📡 Tab Navigation Bar
- Buttons for all 9 tabs. The active tab is highlighted in cyan.
- Keyboard shortcuts `1`–`9` switch tabs instantly without touching the mouse.
- Voice commands also work: *"Maitri, live feed"*, *"Maitri, medical"*, etc.

### 📷 Camera Status Badge
- Shows whether your webcam is **active** (green camera icon) or **off/denied** (red).
- Click it to toggle the camera on/off.
- If access was denied, a **Retry** prompt appears to re-request permission.

### 🎙️ Mic Status Badge
- Shows whether microphone capture is **active** (green mic icon) or **off** (red).
- Click to toggle. If the browser's AudioContext was auto-suspended, a **Resume** button appears.
- When mic is live → voice commands are always listening.

### 🔊 AI Speaking Indicator
- A pulsing **"AI Speaking"** indicator appears whenever MAITRI's voice is playing TTS audio.
- During this time the mic is automatically **gated shut** (anti-echo) so the AI can't hear itself.

### 🚨 Alarm Counter Badge
- If there are active alarms, a red badge shows the count (e.g. `2 HIGH`).
- Click the **🔇 Pause Audio** button to silence alarm sounds for 2 minutes without dismissing them.

### 🌙 Theme Toggle
- Switch between **Dark** (space black), **Light** (high-contrast white), and **Circadian** (amber/orange, low blue light for night shifts).
- Circadian mode reduces eye strain during the sleep-schedule portion of a mission.

### 🔬 BIST Button
- Opens the **Built-In Self Test** modal — runs a full system diagnostic on all backend modules, camera, mic, database, and AI models.
- Shows PASSED / FAILED for each subsystem with the SHA-256 audit hash.

### 📚 Study Mode Button
- Opens the **Hands-Free Study Modal** — lets the astronaut practice medical procedures using only voice so their hands stay free.

### 🐛 Voice Debug Button
- Opens a drawer showing the raw live voice transcript, detected intent, confidence score, and phonetic corrections applied. Useful for tuning the voice commands.

### 🔒 Audit Hash
- A short SHA-256 fingerprint of the latest tamper-evident log entry, shown in the header corner.
- Proves no log entry was deleted or modified since it was written.

---

## 1. Overview Tab

**Purpose:** One-stop health dashboard. See everything important in a single glance. Jump to details if something looks off.

---

### 🚨 Active Alarm Banner
- If any clinical alarm is firing, a colored banner appears at the very top of this tab.
- **Red** = Critical (immediate action needed), **Yellow** = Warning, **Cyan** = Advisory.
- Shows the alarm name, what triggered it, and how long it's been active.
- **Acknowledge** button dismisses the visual alert (but keeps it in the log).
- **Pause Audio** button silences the alarm beep for 2 minutes.

---

### 🕸️ 5-System Health Radar
- A pentagon-shaped radar chart scoring 5 body systems on a 0–100% scale.
- **Cardio** — heart rate, SpO₂, HRV strain
- **Neuro** — eye fatigue, blink rate
- **Affect** — emotional stress percentage
- **Cabin** — CO₂ level in the air
- **Vigilance** — watchdog check-in status
- A perfect crew member scores near the outer edge on all 5 axes. Scores collapsing inward = something needs attention.
- Color of each axis point changes green → yellow → red as it degrades.

---

### 📊 Fused Stress Index
- A single number (0–100%) combining face emotion, voice tone, eye metrics, and vital signs.
- Color-coded: **Green** = Nominal, **Amber** = Mild, **Orange** = Elevated, **Red** = Critical.
- Shows the **dominant emotion** detected (Neutral / Happy / Anxious / Fearful / etc.) as a colored badge.
- A horizontal bar fills up as stress increases — instant visual read.
- Below the bar, a **weight breakdown** shows how much each sensor contributed: Face 35%, Voice 25%, Vitals 25%, Eye 15%.

---

### 🧠 Explainable Baseline & CUSUM Change Detection
- **Primary Stress Contributor** — which sensor domain is driving the stress score right now (e.g. "Cardio-Respiratory Vitals").
- **Baseline Z-Score Delta** — how far the current reading is from this astronaut's own pre-mission resting baseline, measured in standard deviations. Z = 0.00 means exactly normal for them.
- **Automated Clinical Rationale** — a one-sentence AI-generated explanation of what the data means and whether it needs attention.
- This section makes the AI's reasoning transparent — you can see *why* it flagged something, not just *that* it did.

---

### 🔗 Quick-Jump Links
- Colored cards for each health domain (Cardio, Neuro, etc.) showing their current score.
- Click any card to jump straight to that tab for more detail.

---

## 2. Cardio Tab

**Purpose:** Deep-dive cardiovascular monitoring. Understand the heart, oxygen levels, HRV, and stress from the cardiovascular angle. Also where you control sensor data input mode.

---

### ❤️ Live ECG Waveform (Lead-II Style)
- A continuously scrolling **ECG strip** rendered on canvas, showing the classic PQRST heartbeat wave.
- The wave speed adapts to the current heart rate — faster when HR is high, slower when low.
- Pure visual — no actual ECG electrodes, it's synthesized from the HR value to give you a visual rhythm feel.
- Useful to quickly see if the heart rate looks "normal shaped" or is running fast/slow.

---

### 💓 Vitals Summary Cards
Four live metric cards shown side by side:
- **Heart Rate** — beats per minute with a colored status pill (Normal / Elevated / Tachycardia / Bradycardia)
- **SpO₂** — blood oxygen saturation %. Below 95% = alert. Below 90% = critical.
- **Temperature** — body temp in °C. Normal: 36.1–37.2°C.
- **Respiratory Rate** — breaths per minute. Normal: 12–20/min.

Each card shows the exact number + a color-coded status label.

---

### 📉 HRV Deep Analysis Panel
Heart Rate Variability — the most sensitive indicator of stress and recovery.
- **rMSSD** — the main short-term HRV metric. High = relaxed/recovered. Low = stressed. Normal range: 20–50 ms.
- **SDNN** — overall HRV. Reflects total autonomic function. >100 ms = very healthy.
- **Baevsky Stress Index** — a formula that combines HRV time-domain stats into one stress score. >100 = sympathetic nervous system dominant (stressed); <50 = parasympathetic (relaxed).
- **HRV Strain** — how far your HRV has degraded from your personal reference baseline (0 = no degradation, 1 = fully degraded).
- **VitalStrain** — a composite 0–1 score fusing HR, SpO₂, temp, respiratory rate, and rMSSD into one number.

---

### 🎛️ Sensor Adapter Control
Lets you choose how vitals data enters the system. Three modes:

**🔁 Replay Mode** (default for demo)
- Plays back pre-recorded physiological scenario data at adjustable speed.
- Choose from scenario presets:
  - *Nominal Flight* — relaxed baseline, everything normal
  - *Sleep Deprivation* — elevated stress, reduced HRV
  - *Cardiovascular Stress* — tachycardia, low HRV, high strain
  - *CO₂ Accumulation* — ECLSS hazard building
  - *EVA Heavy Exertion* — spacewalk metabolic load
  - *Solar Particle Event* — radiation stress response

**✋ Manual Mode**
- Sliders let you directly enter heart rate, SpO₂, temperature, respiratory rate, and rMSSD.
- Changes take effect immediately and push to all tabs in real time.
- Good for practicing alarm responses or demonstrating specific health states.

**📡 Live Mode**
- Connects to real hardware (USB pulse oximeter or optical rPPG camera).
- When active: shows "Live Hardware Adapter Active" confirmation.

---

## 3. Neuro Tab

**Purpose:** Cognitive performance, sleep health, circadian rhythm tracking, and psychological screeners. The brain's tab.

---

### ⚡ PVT-B Psychomotor Vigilance Test
The gold-standard test for detecting cognitive fatigue from sleep deprivation and mission stress.

**How it works:**
1. Press **Start Test** — the screen goes dark.
2. Wait for a random stimulus to appear (a flashing target, random 2–10 second delay).
3. Hit **Spacebar** (or tap the button) the instant you see it.
4. It records your reaction time in milliseconds.
5. After ~3 minutes, it ends and shows your results.

**What the results mean:**
- **Mean RT** — your average reaction time. Normal: 200–280 ms. Fatigued: >300 ms.
- **Lapses** — times you took >355 ms (too slow). More than 1–2 lapses = significant fatigue.
- **False Starts** — times you responded before the stimulus (<100 ms). Shows impulsiveness.
- **Fastest 10%** — your best reaction times (shows your potential when alert).
- **Slowest 10%** — your worst (shows how bad your fatigue lapses are).

Past test history is stored and shown as a trend — so you can see if you're getting worse over the mission.

---

### 🌙 Sleep Pod & Circadian Clock
- **Sleep debt gauge** — shows hours of sleep missed versus an 8-hour target. Yellow >1h, Red >2h behind.
- **Log sleep** — enter hours slept, ambient light level (lux), and date. This feeds the circadian model.
- **Circadian phase clock** — a visual clock showing where your body's internal rhythm currently sits relative to your sleep schedule. Based on the cosinor mathematical model of core body temperature cycles.
- **ISS Orbital Alignment** — compares your sleep schedule to the 90-minute orbital day/night cycle the ISS passes through.
- **Third-Quarter Effect alert** — if you're at mission midpoint, warns about the documented psychological slump that affects long-duration crew members.

---

### 📋 Validated Psychological Screeners
Three clinically validated questionnaires run directly in the tab (no data leaves the device):

**PHQ-9 — Depression Screen**
- 9 questions, 0–3 scale each (0 = Not at all, 3 = Nearly every day).
- Total 0–27. Score ≥10 = moderate depression. Item 9 (suicidal ideation) triggers an immediate critical safety alarm.

**GAD-7 — Anxiety Screen**
- 7 questions about anxiety symptoms over the past 2 weeks.
- Total 0–21. Score ≥10 = moderate anxiety warranting attention.

**PSS-4 — Perceived Stress Scale**
- 4 questions about feelings of stress and control.
- Quick 4-question version of the validated Cohen stress scale.

After submitting, results show a score, severity label, and recommended clinical response. All results are stored with timestamps so trends can be seen over the mission.

---

## 4. Cabin Tab

**Purpose:** Monitor the spacecraft's air and environment — CO₂, O₂, temperature, humidity, and noise. Keeps the crew safe from invisible atmospheric hazards.

---

### 🌬️ CO₂ Monitor (ECLSS Critical)
CO₂ buildup is one of the biggest silent killers in a closed spacecraft cabin.

- **CO₂ in mmHg (pCO₂)** — the partial pressure of carbon dioxide in the air. NASA's normal target: 2–4 mmHg. Above 5 = headaches begin.
- **CO₂ % concentration** — same reading as a percentage. >0.5% = advisory. >1.0% = cognitive impairment risk. >3.0% = incapacitation.
- **CO₂ Hazard Score** (Law 2014 model) — a 0–2+ risk number calculated using the Law et al. 2014 aerospace medicine formula. 0 = safe, 0.5 = headache onset, 1.0 = impairment, 1.5 = incapacitation.
- **Headache probability %** — estimated probability the crew member is experiencing CO₂ headache right now.
- **Risk category badge** — NOMINAL / ADVISORY / ELEVATED / HIGH_RISK in color.
- **Clinical countermeasure** — specific action recommendation (e.g. "Switch CDRA to high desorption mode if pCO₂ exceeds 4.0 mmHg").

---

### 🌡️ Environmental Vitals Panel
Four environmental sensor cards:
- **O₂ percentage** — oxygen in the cabin air. NASA standard: 19.5–23.1%. ISS normal: ~20.9%. Below 19.5% = hypoxia risk.
- **Temperature** — cabin air temperature in °C. Comfort zone: 18–27°C per NASA-STD-3001.
- **Humidity** — relative humidity. Below 25% = mucous membrane dryness. Above 75% = mold/condensation risk.
- **Noise level** — dB. NASA limit: <72 dBA continuous; <60 dBA in sleep areas.

Each card has a color-coded status border that goes green → yellow → red as it departs from safe range.

---

### ☢️ Spaceflight Symptom Triage Matrix
An interactive clinical decision support tool for common spaceflight health problems.

Click any symptom to see:
- **Root causes** — which spaceflight factors typically cause this (microgravity fluid shift, CO₂, radiation, sleep disruption, etc.)
- **Mitigations** — specific operational actions the crew can take right now
- **Medical kit intervention** — which drug or kit item to reach for

Symptoms covered include: Headache, Vision changes (SANS - spaceflight-associated neuro-ocular syndrome), Space motion sickness, Orthostatic intolerance, Fatigue, Back pain, Skin issues, and more.

---

### 🚨 IEC 60601-1-8 Alarm Panel
Shows all active environmental alarms with their escalation stage:
- **Cyan ◆ Advisory** — approaching a threshold, monitor it
- **Yellow ■ Warning** — threshold crossed, take action soon
- **Red ▲ Critical** — requires immediate action

Alarms automatically escalate if unacknowledged (Advisory → Warning after 15s, Warning → Critical after 30s).

---

## 5. Medical Tab

**Purpose:** Your offline emergency medicine resource. Includes guided emergency checklists, a curated aerospace medicine knowledge base, and an AI clinical assistant — all without internet.

---

### 🚑 Emergency Checklists
Pre-loaded step-by-step procedures for life-threatening emergencies:

**Ammonia Leak Response** — based on NASA-JSC JSC-24570
- Steps: Don PPE, isolate source, activate ECLSS emergency ventilation, emergency egress procedures.

**Trauma / Injury Response** — adapted from TCCC (Tactical Combat Casualty Care)
- Steps: Scene safety, hemorrhage control, airway management, shock treatment.

**Ocular Debris Emergency** — NASA spaceflight eye protocol
- Steps: Eye irrigation procedure, visual acuity check, patch application, ground consult.

**How to use:**
- Each step has a **checkbox** — tap it to mark it done. Steps are crossed off so you never lose your place.
- 🔊 **Speak Step** button reads the step out loud via browser TTS — so your eyes stay on the patient, not the screen.
- **Reset** button clears all checkboxes to restart the checklist from scratch.

---

### 📚 Aerospace Medicine Knowledge Base
A curated offline reference library of aerospace medicine articles and protocols.

- **Search box** — type any symptom, drug, or procedure to filter the article list.
- Click an article to read it in full. Sources include NASA-STD-3001, ISS Flight Operations Manual, ESA MedKit references, and cited peer-reviewed papers.
- No internet required — all articles are stored locally in the backend database.

---

### 🤖 Clinical AI Assistant (Phi-3 Mini)
A local AI assistant running the Phi-3 Mini 4-bit quantized model on-device.

- Ask any aerospace medicine question in plain English.
- The AI is **strictly grounded** in local references — it will cite its sources or refuse to answer rather than guess.
- Pre-loaded quick questions: "CO₂ symptoms and treatment?", "PHQ-9 score interpretation?", "EVA dehydration protocol?" etc.
- Responses include **citation tags** showing which reference document was used.
- The AI introduces itself as "MAITRI Clinical AI" — not a general chatbot, specifically tuned for aerospace medical decision support.
- **Important:** This is decision support only. Always defer to flight surgeons.

---

## 6. Mission Logs Tab

**Purpose:** Everything that happened, stored and visualized. The black box of the mission's health data.

---

### 📈 Emotion Trajectory Chart
A multi-line time-series chart showing all 7 emotion probabilities over the last 60 readings:
- **Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise** — each as a separate colored line.
- Shows how the crew member's emotional state has evolved over the session.
- Lines spike when a strong emotion is detected and return to baseline when neutral.

---

### 📊 Stress Index Trend Chart
A line chart showing the **combined stress index** (0–100%) over time.
- Each data point is color-coded (green → red gradient) based on stress level.
- Useful for identifying stress spikes during specific mission activities.

---

### 🎭 Emotion Distribution Bar Chart
A bar chart showing the **total proportion** of time spent in each emotion category over the whole session.
- Quickly see: "Was this mostly a neutral session, or did anxiety dominate?"
- Bars are colored to match each emotion.

---

### 📊 Session Statistics Cards
Quick-glance metrics calculated from the whole log:
- **Total Readings** — number of sensor snapshots recorded
- **Average Stress** — mean stress % across the session
- **Peak Stress** — the worst single stress reading recorded
- **Critical Events** — count of readings that hit the CRITICAL threshold
- **Dominant Affect** — the most common emotion detected during the session
- **Affect Switches** — how many times the emotion changed (high = emotionally volatile session)
- **Peak Confidence** — the highest single-reading AI confidence score

---

### 📋 Raw Log Table
A filterable table of every individual reading stored in the database.
- **Search box** — filter by emotion name, timestamp, or alert type.
- **Emotion filter dropdown** — show only readings where a specific emotion was dominant.
- Each row shows: timestamp, face emotion, voice emotion, fused emotion, stress score, stress level label, and alert triggered (if any).
- Up to 250 most recent readings shown at once.
- Auto-refreshes every 5 seconds with new readings.

---

### 💬 Psych AI Session Logs
A separate log of all conversations with the Psych Support AI.
- Shows each question asked and the AI's response, with timestamps.
- Useful for reviewing what support was given during a difficult period of the mission.

---

## 7. Live Tab

**Purpose:** The real-time sensor cockpit. Watch your face being analyzed live, see your vitals update instantly, and control all sensor settings. This is the most active monitoring screen.

---

### 📷 Live Camera Feed
- Shows your webcam video in real time with an overlay drawn on your face.
- **Green face rectangle** — bounding box drawn around detected face.
- **Eye markers** — dots on the left and right eye positions used for EAR calculation.
- The feed updates at ~60 FPS when active, drops to background 5 FPS when you switch to another tab (R2 — sensors keep running).

---

### 👁️ Eye Metrics Panel
Computed from the MediaPipe 478-point face landmark mesh:
- **EAR (Eye Aspect Ratio)** — a 0–0.4 number measuring eye openness. >0.25 = open, <0.20 = closed. Drops to near-zero during blinks.
- **Blink Rate** — blinks per minute, counted by tracking EAR crossing the threshold. Normal: 15–20/min.
- **Fatigue Label** — **Alert** / **Fatigued** / **Drowsy** based on EAR and blink pattern.
- **Frame Count** — total camera frames analyzed since start.
- **Face Detected** — green tick when a face is in frame, red warning when not.

---

### 🎭 Emotion Detection Display
- **Detected Emotion** — the top emotion from EfficientNet-B2 ONNX model (7 classes: Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise).
- **Emotion Confidence** — how confident the model is in that emotion (0–100%).
- **Emotion Probability Bars** — a mini bar chart showing probabilities for all 7 emotions simultaneously, so you can see the runner-up emotions too.
- Updates every 125 ms for smooth real-time animation.

---

### 🎙️ Mic & Voice Activity Panel
- **Mic Active** / **Mic Inactive** status badge.
- **RMS Energy** — real-time microphone volume level (0.00–0.10+ range).
- **Is Speaking** — green indicator when voice activity is detected above the silence threshold.
- **Silence Threshold slider** — adjust how loud you need to speak before it counts as "talking" (default 0.03 RMS). Increase in noisy environments.
- **Mic Gain slider** — amplify the mic signal if it's too quiet (0.1× to 5.0×).
- **Show/Hide Calibration Panel** — toggle these two sliders.

---

### 💓 Vitals Quick-Entry Sliders
Three sliders let you manually set biometric values that immediately sync across all tabs:
- **Heart Rate** — 40 to 180 BPM
- **Temperature** — 35.0 to 40.0 °C
- **SpO₂** — 80 to 100%

Useful when no hardware sensor is connected — enter values from a manual pulse check.

---

### 🔀 Fusion Mode Control
Controls how face and voice signals are combined into the stress index:
- **Dynamic Mode (Auto)** — the system automatically weights face vs. voice based on which sensor is more confident right now.
- **Manual Split Mode** — you set the exact ratio (e.g. "60% face, 40% voice"). A slider adjusts the split.

---

### 💾 Mission Log Controls
- **Log Reading to Mission Database** — saves a snapshot of the current face emotion, vitals, and stress level to the SQLite database with a timestamp.
- **Auto-Log checkbox** — when enabled, automatically saves a snapshot every 6 seconds without manual clicks.
- A green **"Snapshot logged!"** confirmation flashes after each save.

---

### 🤖 Autonomous Psychological Support Panel
Appears below the main sensors, based on current stress:
- **Stress Level Badge** — NOMINAL / MILD / ELEVATED / CRITICAL with matching color glow.
- **Alert Clinical Response** — a contextual one-paragraph recommendation appropriate to the current stress level.
- **Recommended Countermeasure** — a specific CBT (Cognitive Behavioral Therapy) or grounding technique, written out step by step.
- For example: at ELEVATED stress → "Try 4-7-8 breathing: inhale 4s, hold 7s, exhale 8s, repeat 4 cycles."

---

## 8. Mission / Demo Tab

**Purpose:** Ground communications interface. Simulates the mission control data relay, DTN (Delay-Tolerant Networking) packet queue, and lets you compile a formal medical dossier to send to the flight surgeon.

---

### 🛰️ Mission Selector
- Choose the current mission scenario (ISS, Lunar Gateway, Mars Transit).
- The selected mission affects how the system frames clinical recommendations and what communication delay to simulate.

---

### 📡 DTN Ground Communication Relay
DTN (Delay-Tolerant Networking) is the actual protocol NASA uses to send data across interplanetary distances where the connection keeps dropping.

- **Communication Latency Display** — shows current simulated Earth-link delay (seconds to 20+ minutes for Mars).
- **DTN Queue** — a list of medical telemetry "bundles" waiting to be transmitted during the next ground pass.
- Each bundle shows: Packet ID, status (QUEUED/SENT), priority (ROUTINE/URGENT/EMERGENCY), and a summary of what health data it contains.
- **Queue depth** — how many bundles are waiting.

---

### 📄 Force Compile Medical Dossier
When you click this button, MAITRI:
1. Pulls all recent vitals, emotion readings, screener results, and alarm history from the database.
2. Formats it into a structured **Markdown medical report** signed with the SHA-256 audit hash.
3. Adds it to the DTN queue as a priority medical bundle.
4. Shows a **Preview** of the dossier in a scrollable code block.
5. Offers a **Download (.md)** button to save it locally.

The dossier is designed to be readable by flight surgeons on the ground as a complete health status report.

---

### 🎮 Demo Scenarios (Replay Control)
Quick-launch buttons for the same medical scenarios available in the Cardio tab:
- Nominal Flight, Sleep Deprivation, Cardiovascular Stress, CO₂ Accumulation, EVA Exertion, Solar Particle Event.
- Clicking a scenario immediately changes all sensor readings to simulate that condition across all tabs.
- This is how you demonstrate MAITRI responding to a health crisis without actually having one.

---

## 9. Psych Support Tab

**Purpose:** Your AI mental health companion. Talk about how you're feeling. The AI knows your current biometric state and responds in a way suited to it. Stays connected even when you switch to other tabs.

---

### 🤖 AI Companion (Phi-3 Mini)
- An offline LLM (Phi-3 Mini, 2.4 GB model, runs entirely on-device) acting as a psychological support companion.
- Addresses you as **"buddy"** — no ranks, no surnames, no formality.
- It knows your current heart rate, stress level, dominant emotion, HRV, and eye fatigue from the live sensors.
- It adapts its responses based on your state: calmer and slower when you're stressed, warmer and more conversational when you're relaxed.

---

### 💬 Conversation Interface
- A chat window styled like a messaging app — your messages on the right (cyan), AI responses on the left.
- Each message shows a timestamp and speaker label ("Astronaut" / "MAITRI Psych AI").
- **Text input box** — type your message and press Enter or click Send.
- **Clear History** button — wipes the conversation and starts fresh.
- Keeps the last **12 conversation turns** in memory so the AI remembers context from earlier in the chat.

---

### 🎙️ Voice Chat
- Speak directly — your voice is captured, transcribed by Whisper ASR, and sent to the AI.
- The AI's response is synthesized by Piper TTS and played through your speakers.
- **Anti-echo gate** — while the AI is speaking, the microphone is automatically muted so the AI can't hear its own voice and loop infinitely.

---

### 🧘 Suggested Prompts
Quick-tap prompts appear as buttons above the input box:
- *"How am I doing based on my current readings?"*
- *"I'm feeling overwhelmed"*
- *"Walk me through a breathing exercise"*
- *"I'm having trouble sleeping"*
- *"Am I stressed right now?"*

Tapping any of them instantly sends that message.

---

### 🌊 Grounding Protocol
If stress is very high, the AI automatically offers or you can manually trigger a **grounding protocol**:
- A structured breathing and mindfulness exercise spoken aloud by the TTS.
- Adapts to your current stress level — more intensive at Critical, gentler at Mild.

---

### 📊 Health Context the AI Sees
The AI reads all of this before every response:
| Data | What it tells the AI |
|------|----------------------|
| Heart rate | Physical arousal level |
| SpO₂ | Whether hypoxia might be affecting mood |
| rMSSD | Nervous system recovery state |
| Stress % | Overall combined stress score |
| Dominant emotion | What your face/voice is expressing |
| Eye EAR | Whether you're fatigued |
| Active alarms | Whether there's a clinical crisis happening |
| Mission phase | Context for the current operational situation |

---

## 🛡️ Always-On System Features (Behind the Scenes)

These run continuously regardless of which tab you're viewing:

| Feature | What it does |
|---------|-------------|
| **Sensor Pipeline** | Camera + mic keep capturing 24/7 — switching tabs doesn't interrupt them |
| **Telemetry WebSocket** | Live health data streams to all tabs simultaneously |
| **IEC Alarm Manager** | Monitors all thresholds and escalates alarms automatically |
| **Watchdog Monitor** | If you stop interacting for too long, it shows a safety check-in banner. If you still don't respond, it triggers incapacitation protocol and queues an emergency DTN packet |
| **SHA-256 Audit Log** | Every event is hashed into a tamper-evident chain — no one can alter the medical record |
| **Anti-Echo Gate** | Mic auto-mutes whenever the AI is speaking to prevent feedback loops |

---

> *Built for missions where there are no hospitals — only the system and the crew.*
