# MAITRI 2.0 — Deep-Voice & Aerospace Cockpit

Offline, air-gapped astronaut health, emotion, and clinical support system combining real-time facial/eye/voice telemetry, multimodal fusion, and local conversational AI.

## Features
- **Multimodal Telemetry**: Face FER (HSEmotion ONNX + MediaPipe FaceLandmarker), Eye/Blink/PERCLOS tracking, and quantized Wav2Vec2 ONNX voice emotion recognition.
- **Voice-Controlled Cockpit**: Offline Vosk ASR intent parser with hands-free tab navigation, vitals updates, and safety confirmation flows.
- **Phase 2 Conversational AI**: Local Whisper ASR, Phi-3-Mini GGUF clinical reasoning (`llama-cpp-python`), and Piper neural TTS.
- **Aerospace Cockpit UI**: React/Vite frontend with light/dark circadian theme toggle, BIST diagnostics, and WebRTC/WebSocket live telemetry.

## Quick Start

### 1. Python Environment (Python 3.11)
```bash
python3.11 -m venv ~/maitri_py311_venv
source ~/maitri_py311_venv/bin/activate
pip install -r requirements.txt
```

### 2. Frontend Build
```bash
cd frontend
npm ci
npm run build
cd ..
```

### 3. Run Tests
```bash
python -m pytest -q
```

### 4. Launch Application
```bash
streamlit run app.py
```

## Branch Strategy
- `main` — Original baseline (kept untouched).
- `backup/main-original` — Clean backup snapshot of original `main`.
- `experimental-v2` — Active MAITRI 2.0 deep-voice & cockpit enhancements.
