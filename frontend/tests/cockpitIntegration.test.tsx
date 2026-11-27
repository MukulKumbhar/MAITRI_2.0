import assert from "node:assert/strict";
import React, { act } from "react";
import { createRoot } from "react-dom/client";
import {
  installBrowserMock,
  MockMediaStream,
  MockMediaStreamTrack,
  MockWebSocket,
  MockAudioWorkletNode,
  MockEvent,
  audioContextConfig,
  findButtonsByText,
  findByTestId,
} from "./helpers/mockBrowser";
import { resetMediapipeMock, detectCalls } from "./mocks/mediapipe";

// Note: installBrowserMock MUST run before importing App/singletons if anything touches globals at import time
const browser = installBrowserMock();

import { App } from "../src/App";
import { visionPipeline } from "../src/services/visionPipeline";
import { audioService } from "../src/services/audioSocket";
import { resetLiveTabControls } from "../src/components/tabs/LiveTab";

function makeTelemetry(overrides: Record<string, any> = {}) {
  return {
    type: "telemetry_update",
    timestamp: Date.now() / 1000,
    face: {
      emotion: "neutral",
      confidence: 0.88,
      quality: 0.9,
      is_blurry: false,
      blur_score: 140.0,
      probs: { angry: 0.02, disgust: 0.01, fear: 0.02, happy: 0.1, neutral: 0.8, sad: 0.03, surprise: 0.02 },
    },
    eye: {
      ear: 0.285,
      blink_rate: 15,
      fatigue_label: "Normal",
      fatigue_strain: 0.1,
      frame_count: 100,
      eye_available: true,
    },
    voice: {
      emotion: "neutral",
      confidence: 0.85,
      is_speaking: false,
      rms: 0.002,
      db: -54,
      probs: { angry: 0.02, disgust: 0.01, fear: 0.02, happy: 0.05, neutral: 0.85, sad: 0.03, surprise: 0.02 },
    },
    vitals: {
      heart_rate: 76,
      temperature: 36.7,
      spo2: 98,
      hr_strain: 0.08,
      temp_strain: 0.0,
      spo2_strain: 0.0,
      composite_strain: 0.08,
      status: "Normal",
      respiratory_rate: 15,
      rmssd: 42,
      sdnn: 54,
      baevsky_index: 95,
    },
    fusion: {
      stress_pct: 21.5,
      stress_level: "NOMINAL",
      dominant_emotion: "neutral",
      weights: { face: 0.35, voice: 0.25, vitals: 0.25, eye: 0.15 },
      fused_probs: { angry: 0.02, disgust: 0.01, fear: 0.02, happy: 0.12, neutral: 0.78, sad: 0.03, surprise: 0.02 },
      manual_override: false,
      manual_face_ratio: 0.6,
    },
    alert: {
      level: "NOMINAL",
      icon: "✅",
      color: "#2ecc71",
      header: "All Systems Nominal",
      body: "Optimal parameters.",
      technique: "Box Breathing",
    },
    watchdog: { state: "NORMAL", countdown: 0, message: "" },
    cabin: { co2_mmhg: 3.0, o2_percent: 20.9, pressure_kpa: 101.3, ambient_temp_c: 22.0, noise_dba: 58.0 },
    alarms: {
      total_active: 0,
      unacknowledged_count: 0,
      audio_paused: false,
      audio_pause_remaining_sec: 0,
      high_count: 0,
      medium_count: 0,
      low_count: 0,
      info_count: 0,
      active_alarms: [],
    },
    settings: { mic_gain: 1.0, silence_threshold: 0.03 },
    ...overrides,
  };
}

async function flushEffects(ms = 15): Promise<void> {
  await act(async () => {
    await new Promise((r) => setTimeout(r, ms));
  });
}

function teardownServices(): void {
  visionPipeline.stopCamera();
  visionPipeline.disconnect();
  audioService.stopMicrophoneCapture();
  audioService.disconnect();
}

async function runTests(): Promise<void> {
  // I1: StrictMode App mount auto-starts camera and microphone (deduplicated)
  {
    browser.reset();
    resetMediapipeMock();
    resetLiveTabControls();

    const container = browser.document.createElement("div");
    browser.document.body.appendChild(container);
    const root = createRoot(container as any);

    await act(async () => {
      root.render(
        <React.StrictMode>
          <App />
        </React.StrictMode>
      );
    });
    await flushEffects(30);

    const videoCalls = browser.getUserMediaCalls.filter((c) => Boolean(c.video));
    const audioCalls = browser.getUserMediaCalls.filter((c) => Boolean(c.audio));
    assert.equal(videoCalls.length, 1, "StrictMode must only start camera once");
    assert.equal(audioCalls.length, 1, "StrictMode must only start mic once");
    assert.equal(visionPipeline.getStatus().active, true);
    assert.equal(audioService.getIsCapturing(), true);

    const camBtn = findByTestId(container, "header-camera-btn");
    const micBtn = findByTestId(container, "header-mic-btn");
    assert.ok(camBtn?.textContent.includes("CAM ON"), `Expected CAM ON, got ${camBtn?.textContent}`);
    assert.ok(micBtn?.textContent.includes("MIC ON"), `Expected MIC ON, got ${micBtn?.textContent}`);

    await act(async () => {
      root.unmount();
    });
    // Unmounting shell (StrictMode cleanup) must not stop sensors via cleanup
    assert.equal(visionPipeline.getStatus().active, true);
    assert.equal(audioService.getIsCapturing(), true);
    teardownServices();
  }

  // I2: Permission-denied + retry UI in Header
  {
    browser.reset();
    resetMediapipeMock();
    resetLiveTabControls();

    browser.setVideoBehavior(async () => {
      const e: any = new Error("Camera blocked");
      e.name = "NotAllowedError";
      throw e;
    });
    browser.setAudioBehavior(async () => {
      const e: any = new Error("Mic blocked");
      e.name = "NotAllowedError";
      throw e;
    });

    const container = browser.document.createElement("div");
    browser.document.body.appendChild(container);
    const root = createRoot(container as any);

    await act(async () => {
      root.render(<App />);
    });
    await flushEffects(25);

    const camBtn = findByTestId(container, "header-camera-btn");
    const micBtn = findByTestId(container, "header-mic-btn");
    const banner = findByTestId(container, "sensor-alert-banner");
    assert.ok(camBtn?.textContent.includes("CAM DENIED"));
    assert.ok(micBtn?.textContent.includes("MIC DENIED"));
    assert.ok(banner, "Non-blocking sensor alert banner should appear");

    // Grant permissions and click Retry buttons
    browser.setVideoBehavior(async () => new MockMediaStream([new MockMediaStreamTrack("video")]));
    browser.setAudioBehavior(async () => new MockMediaStream([new MockMediaStreamTrack("audio")]));

    const retryCam = findButtonsByText(container, "Retry Camera")[0];
    const retryMic = findButtonsByText(container, "Retry Mic")[0];
    assert.ok(retryCam && retryMic);

    await act(async () => {
      retryCam.click();
      retryMic.click();
    });
    await flushEffects(25);

    assert.ok(findByTestId(container, "header-camera-btn")?.textContent.includes("CAM ON"));
    assert.ok(findByTestId(container, "header-mic-btn")?.textContent.includes("MIC ON"));
    assert.equal(findByTestId(container, "sensor-alert-banner"), null);

    await act(async () => {
      root.unmount();
    });
    teardownServices();
  }

  // I3: Suspended AudioContext renders TAP AUDIO + Resume Audio UI
  {
    browser.reset();
    resetMediapipeMock();
    resetLiveTabControls();
    audioContextConfig.initialState = "suspended";

    const container = browser.document.createElement("div");
    browser.document.body.appendChild(container);
    const root = createRoot(container as any);

    await act(async () => {
      root.render(<App />);
    });
    await flushEffects(25);

    const micBtn = findByTestId(container, "header-mic-btn");
    assert.ok(micBtn?.textContent.includes("TAP AUDIO"), `Expected TAP AUDIO, got ${micBtn?.textContent}`);
    const resumeBtn = findButtonsByText(container, "Resume Audio")[0];
    assert.ok(resumeBtn, "Resume Audio button should be visible");

    await act(async () => {
      resumeBtn.click();
    });
    await flushEffects(20);

    assert.equal(audioService.getIsCapturing(), true);
    assert.ok(findByTestId(container, "header-mic-btn")?.textContent.includes("MIC ON"));

    await act(async () => {
      root.unmount();
    });
    teardownServices();
  }

  // I4: Cross-tab navigation overview -> live -> cardio -> neuro -> cabin -> support -> live
  //     keeps tracks active, continues frame + audio streaming, and reattaches preview
  {
    browser.reset();
    resetMediapipeMock();
    resetLiveTabControls();

    const videoTrack = new MockMediaStreamTrack("video");
    const audioTrack = new MockMediaStreamTrack("audio");
    browser.setVideoBehavior(async () => new MockMediaStream([videoTrack]));
    browser.setAudioBehavior(async () => new MockMediaStream([audioTrack]));

    const container = browser.document.createElement("div");
    browser.document.body.appendChild(container);
    const root = createRoot(container as any);

    await act(async () => {
      root.render(<App />);
    });
    await flushEffects(25);

    const cropWs = MockWebSocket.findLatest("/ws/video-crop")!;
    const audioWs = MockWebSocket.findLatest("/ws/audio")!;
    const telemetryWs = MockWebSocket.findLatest("/ws/telemetry")!;
    cropWs.simulateOpen();
    audioWs.simulateOpen();
    telemetryWs.simulateOpen();

    const navLabels = ["Sensors", "Cardio", "Neuro", "Cabin", "Psych"];
    for (const label of navLabels) {
      const btn = findButtonsByText(container, label)[0];
      assert.ok(btn, `Tab button ${label} must exist`);
      await act(async () => {
        btn.click();
      });
      await flushEffects(10);

      assert.equal(videoTrack.readyState, "live", `Video track must remain live on ${label}`);
      assert.equal(audioTrack.readyState, "live", `Audio track must remain live on ${label}`);
      assert.equal(visionPipeline.getStatus().active, true);
      assert.equal(audioService.getIsCapturing(), true);
    }

    // While unmounted from LiveTab (currently on Psych/Support), verify frames + audio still stream
    const detectBefore = detectCalls.length;
    const origPerfNow = performance.now;
    let fakeNow = origPerfNow.call(performance) + 400;
    performance.now = () => fakeNow;
    try {
      browser.stepRaf();
    } finally {
      performance.now = origPerfNow;
    }
    assert.ok(detectCalls.length > detectBefore, "Vision pipeline must process frames while LiveTab is unmounted");

    const worklet = MockAudioWorkletNode.instances[0];
    const pcmChunk = new Int16Array([42, 84, -42]).buffer;
    worklet.emitPcm(pcmChunk);
    assert.ok(audioWs.sentMessages.includes(pcmChunk), "Audio PCM must stream while LiveTab is unmounted");

    // Navigate back to Sensors (LiveTab) and confirm preview reattaches
    await act(async () => {
      findButtonsByText(container, "Sensors")[0].click();
    });
    await flushEffects(15);

    const videoEl = container.querySelector("video") as any;
    assert.ok(videoEl?.srcObject, "Returning to LiveTab must reattach MediaStream to preview <video>");

    // Explicit Stop Camera stops tracks
    const stopCamBtn = findByTestId(container, "live-stop-camera-btn");
    assert.ok(stopCamBtn, "Stop Camera button must be visible on LiveTab when active");
    await act(async () => {
      stopCamBtn.click();
    });
    await flushEffects(10);
    assert.equal(videoTrack.readyState, "ended");
    assert.equal(visionPipeline.getStatus().active, false);

    await act(async () => {
      root.unmount();
    });
    teardownServices();
  }

  // I5: Cross-tab telemetry propagation + LiveTab control persistence + autoLog 6000ms timer bug fix
  {
    browser.reset();
    resetMediapipeMock();
    resetLiveTabControls();

    const container = browser.document.createElement("div");
    browser.document.body.appendChild(container);
    const root = createRoot(container as any);

    // Intercept setInterval/clearInterval for deterministic 6000ms autoLog testing
    const realSetInterval = globalThis.setInterval;
    const realClearInterval = globalThis.clearInterval;
    const intervalMap = new Map<number, { fn: Function; ms: number }>();
    let nextIntId = 9000;
    (globalThis as any).setInterval = (fn: Function, ms: number) => {
      // Let short system/mock timers pass through if < 5000ms, capture 6000ms autoLog timer
      if (ms === 6000) {
        const id = nextIntId++;
        intervalMap.set(id, { fn, ms });
        return id as any;
      }
      return realSetInterval(fn as any, ms);
    };
    (globalThis as any).clearInterval = (id: any) => {
      if (intervalMap.has(id)) {
        intervalMap.delete(id);
        return;
      }
      realClearInterval(id);
    };

    try {
      await act(async () => {
        root.render(<App />);
      });
      await flushEffects(25);

      const telemetryWs = MockWebSocket.findLatest("/ws/telemetry")!;
      telemetryWs.simulateOpen();

      // Switch to Sensors (LiveTab), toggle Manual Override, adjust calibration, enable Auto-Log
      await act(async () => {
        findButtonsByText(container, "Sensors")[0].click();
      });
      await flushEffects(15);

      await act(async () => {
        findButtonsByText(container, "Manual Override")[0].click();
      });
      await flushEffects(10);
      assert.ok(container.textContent.includes("Behavioral Split (Face vs Voice)"));

      // Open Calibration expander and adjust micGain & silenceThreshold to verify persistence
      await act(async () => {
        findButtonsByText(container, "Calibration")[0].click();
      });
      await flushEffects(10);
      assert.ok(container.textContent.includes("Mic Digital Pre-Gain"), "Calibration panel should open");

      // Enable Auto-Log checkbox
      const checkboxes = container.querySelectorAll("input") as any[];
      const autoLogCheckbox = checkboxes.find((inp) => inp.type === "checkbox" && inp !== checkboxes[0]);
      assert.ok(autoLogCheckbox, "Auto-Log checkbox must exist");
      await act(async () => {
        autoLogCheckbox.click();
      });
      await flushEffects(10);
      assert.equal(intervalMap.size, 1, "Auto-Log 6000ms interval should be registered");
      const registeredId = Array.from(intervalMap.keys())[0];

      // Send 10 Hz telemetry updates with changing HR/SpO2 while staying on LiveTab —
      // interval ID must NOT be cleared/recreated!
      for (let i = 0; i < 5; i++) {
        await act(async () => {
          telemetryWs.simulateMessage(
            makeTelemetry({
              timestamp: 1000 + i * 0.1,
              vitals: {
                heart_rate: 112 + i,
                temperature: 37.2,
                spo2: 94,
                hr_strain: 0.4,
                temp_strain: 0.1,
                spo2_strain: 0.2,
                composite_strain: 0.35,
                status: "Elevated",
                respiratory_rate: 20,
                rmssd: 28,
                sdnn: 38,
                baevsky_index: 185,
              },
            })
          );
        });
      }

      assert.equal(intervalMap.size, 1);
      assert.ok(intervalMap.has(registeredId), "10 Hz telemetry updates must NOT reset the 6000ms autoLog timer!");

      // Fire the 6000ms autoLog tick and confirm POST /api/logs runs with latest telemetry HR=116
      const logsBefore = browser.fetchCalls.filter((c) => c.url.includes("/api/logs")).length;
      await act(async () => {
        await intervalMap.get(registeredId)!.fn();
      });
      const logCallsAfter = browser.fetchCalls.filter((c) => c.url.includes("/api/logs"));
      assert.equal(logCallsAfter.length, logsBefore + 1, "Auto-Log tick should POST to /api/logs");
      const postedBody = JSON.parse(logCallsAfter.at(-1)!.init.body);
      assert.equal(postedBody.heart_rate, 116, "Auto-Log must use latest telemetry HR, not stale closure");

      // Navigate away to Overview & Cardio and verify real-time telemetry propagates across tabs while LiveTab is unmounted
      await act(async () => {
        findButtonsByText(container, "Overview")[0].click();
      });
      await flushEffects(15);

      await act(async () => {
        telemetryWs.simulateMessage(
          makeTelemetry({
            timestamp: 2000,
            vitals: {
              heart_rate: 129,
              temperature: 37.5,
              spo2: 92,
              hr_strain: 0.55,
              temp_strain: 0.2,
              spo2_strain: 0.35,
              composite_strain: 0.5,
              status: "Elevated",
              respiratory_rate: 22,
              rmssd: 21,
              sdnn: 30,
              baevsky_index: 240,
            },
            eye: { ear: 0.19, blink_rate: 6, fatigue_label: "Drowsy", fatigue_strain: 0.8 },
          })
        );
      });
      assert.ok(container.textContent.includes("129"), "OverviewTab must show updated HR 129");
      assert.ok(container.textContent.includes("Drowsy"), "OverviewTab must show updated Drowsy label");

      await act(async () => {
        findButtonsByText(container, "Cardio")[0].click();
      });
      await flushEffects(15);
      assert.ok(container.textContent.includes("129 BPM"), "CardioTab must show updated 129 BPM");

      // Navigate back to Sensors (LiveTab) and confirm Manual Override, Calibration, & Auto-Log stayed persisted
      await act(async () => {
        findButtonsByText(container, "Sensors")[0].click();
      });
      await flushEffects(15);
      assert.ok(
        container.textContent.includes("Behavioral Split (Face vs Voice)"),
        "Manual Override control state must persist across tab switches"
      );
      assert.ok(
        container.textContent.includes("Mic Digital Pre-Gain"),
        "Calibration panel state must persist across tab switches"
      );
      const restoredCheckboxes = container.querySelectorAll("input") as any[];
      const restoredAutoLog = restoredCheckboxes.find(
        (inp) => inp.type === "checkbox" && inp !== restoredCheckboxes[0]
      );
      assert.equal(restoredAutoLog?.checked, true, "autoLog checkbox must stay checked across tab switches");

      await act(async () => {
        root.unmount();
      });
    } finally {
      globalThis.setInterval = realSetInterval;
      globalThis.clearInterval = realClearInterval;
      teardownServices();
    }
  }

  console.log("PASS cockpitIntegration.test.tsx (5/5 scenarios I1-I5)");
}

runTests()
  .then(() => {
    process.exit(0);
  })
  .catch((err) => {
    console.error(err);
    process.exit(1);
  });
