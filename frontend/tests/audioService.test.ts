import assert from "node:assert/strict";
import {
  installBrowserMock,
  MockMediaStream,
  MockMediaStreamTrack,
  MockWebSocket,
  MockAudioContext,
  MockAudioWorkletNode,
  MockEvent,
  audioContextConfig,
} from "./helpers/mockBrowser";
import { AudioService, AudioCaptureStatus } from "../src/services/audioSocket";

async function runTests(): Promise<void> {
  const browser = installBrowserMock();

  // A1: Capture + AudioWorklet + PCM streaming over /ws/audio
  {
    browser.reset();
    const service = new AudioService();
    service.connect();

    const ws = MockWebSocket.instances.find((w) => w.url.includes("/ws/audio"));
    assert.ok(ws, "Audio WebSocket should be created");
    ws.simulateOpen();

    const ok = await service.startMicrophoneCapture();
    assert.equal(ok, true);
    assert.equal(service.getIsCapturing(), true);
    assert.equal(service.getCaptureStatus().state, "active");

    const worklet = MockAudioWorkletNode.instances[0];
    assert.ok(worklet, "AudioWorkletNode should be instantiated");
    assert.equal(worklet.processorName, "maitri-audio-processor");

    const pcm = new Int16Array([100, -200, 300]).buffer;
    worklet.emitPcm(pcm);
    assert.equal(ws.sentMessages.length, 1);
    assert.equal(ws.sentMessages[0], pcm);

    service.stopMicrophoneCapture();
    service.disconnect();
  }

  // A2: StrictMode / concurrent startMicrophoneCapture deduplication
  {
    browser.reset();
    const service = new AudioService();

    let resolveStream!: (s: MockMediaStream) => void;
    browser.setAudioBehavior(
      () =>
        new Promise((resolve) => {
          resolveStream = resolve;
        })
    );

    const p1 = service.startMicrophoneCapture();
    const p2 = service.startMicrophoneCapture();
    assert.equal(browser.getUserMediaCalls.length, 1, "Concurrent calls must share one getUserMedia");

    resolveStream(new MockMediaStream([new MockMediaStreamTrack("audio")]));
    const [ok1, ok2] = await Promise.all([p1, p2]);
    assert.equal(ok1, true);
    assert.equal(ok2, true);
    assert.equal(MockAudioContext.instances.length, 1, "Only one AudioContext should be created");

    service.stopMicrophoneCapture();
    service.disconnect();
  }

  // A3: Mid-flight stopMicrophoneCapture cancellation cleans up late stream & context
  {
    browser.reset();
    const service = new AudioService();

    let resolveStream!: (s: MockMediaStream) => void;
    browser.setAudioBehavior(
      () =>
        new Promise((resolve) => {
          resolveStream = resolve;
        })
    );

    const pending = service.startMicrophoneCapture();
    service.stopMicrophoneCapture();

    const lateTrack = new MockMediaStreamTrack("audio");
    resolveStream(new MockMediaStream([lateTrack]));
    const ok = await pending;

    assert.equal(ok, false);
    assert.equal(lateTrack.readyState, "ended", "Mid-flight cancel must stop late audio track");
    assert.equal(service.getIsCapturing(), false);

    // Also test cancellation during addModule await
    browser.reset();
    const service2 = new AudioService();
    const track2 = new MockMediaStreamTrack("audio");
    browser.setAudioBehavior(async () => new MockMediaStream([track2]));
    audioContextConfig.addModuleDelayMs = 40;

    const pending2 = service2.startMicrophoneCapture();
    await new Promise((r) => setTimeout(r, 5));
    service2.stopMicrophoneCapture();
    const ok2 = await pending2;

    assert.equal(ok2, false);
    assert.equal(track2.readyState, "ended", "Cancel during addModule must stop audio track");
    assert.ok(MockAudioContext.instances[0].closeCalls >= 1, "AudioContext must be closed on cancel");

    service.disconnect();
    service2.disconnect();
  }

  // A4: Error classification & zero track leaks on addModule failure
  {
    browser.reset();
    const service = new AudioService();

    // NotAllowedError -> denied
    browser.setAudioBehavior(async () => {
      const err: any = new Error("Microphone denied");
      err.name = "NotAllowedError";
      throw err;
    });
    assert.equal(await service.startMicrophoneCapture(), false);
    assert.equal(service.getCaptureStatus().state, "denied");
    assert.equal(service.getCaptureStatus().permissionDenied, true);

    // NotFoundError -> unavailable
    browser.setAudioBehavior(async () => {
      const err: any = new Error("No microphone");
      err.name = "NotFoundError";
      throw err;
    });
    assert.equal(await service.startMicrophoneCapture(), false);
    assert.equal(service.getCaptureStatus().state, "unavailable");
    assert.equal(service.getCaptureStatus().permissionDenied, false);

    // addModule failure -> stops acquired track + closes AudioContext
    const leakedCandidateTrack = new MockMediaStreamTrack("audio");
    browser.setAudioBehavior(async () => new MockMediaStream([leakedCandidateTrack]));
    audioContextConfig.addModuleError = new Error("Worklet load failed");

    assert.equal(await service.startMicrophoneCapture(), false);
    assert.equal(service.getCaptureStatus().state, "error");
    assert.equal(leakedCandidateTrack.readyState, "ended", "Failed addModule must stop media track");
    assert.ok(MockAudioContext.instances.at(-1)!.closeCalls >= 1, "Failed addModule must close AudioContext");

    service.disconnect();
  }

  // A5: Suspended AudioContext non-blocking + one-time gesture resume
  {
    browser.reset();
    audioContextConfig.initialState = "suspended";
    const service = new AudioService();

    const res = await service.startMicrophoneCapture();
    assert.equal(res, false, "Suspended AudioContext must resolve immediately without blocking");
    const suspendedStatus = service.getCaptureStatus();
    assert.equal(suspendedStatus.state, "suspended");
    assert.equal(suspendedStatus.suspended, true);
    assert.equal(suspendedStatus.needsUserGesture, true);
    assert.equal(suspendedStatus.isCapturing, false);

    // Simulate user gesture (pointerdown) on window
    browser.window.dispatchEvent(new MockEvent("pointerdown"));
    await new Promise((r) => setTimeout(r, 10));

    const resumedStatus = service.getCaptureStatus();
    assert.equal(resumedStatus.state, "active");
    assert.equal(resumedStatus.suspended, false);
    assert.equal(resumedStatus.needsUserGesture, false);
    assert.equal(resumedStatus.isCapturing, true);
    assert.equal(MockAudioContext.instances[0].resumeCalls, 1);

    // Verify one-time gesture listeners were removed
    assert.equal(browser.window.listenerCount("click"), 0);
    assert.equal(browser.window.listenerCount("keydown"), 0);

    service.stopMicrophoneCapture();
    service.disconnect();
  }

  // A6: subscribeCaptureState & subscribeCaptureStatus notifications
  {
    browser.reset();
    const service = new AudioService();
    const stateEvents: boolean[] = [];
    const statusEvents: AudioCaptureStatus[] = [];

    const unsubState = service.subscribeCaptureState((v) => stateEvents.push(v));
    const unsubStatus = service.subscribeCaptureStatus((s) => statusEvents.push(s));

    await service.startMicrophoneCapture();
    service.stopMicrophoneCapture();

    unsubState();
    unsubStatus();

    assert.equal(stateEvents[0], false);
    assert.ok(stateEvents.includes(true));
    assert.equal(stateEvents.at(-1), false);
    assert.ok(statusEvents.some((s) => s.state === "starting"));
    assert.ok(statusEvents.some((s) => s.state === "active"));
    assert.equal(statusEvents.at(-1)!.state, "idle");

    service.disconnect();
  }

  console.log("PASS audioService.test.ts (6/6 scenarios A1-A6)");
}

runTests().catch((err) => {
  console.error(err);
  process.exit(1);
});
