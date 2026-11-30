import assert from "node:assert/strict";
import {
  installBrowserMock,
  MockMediaStream,
  MockMediaStreamTrack,
  MockWebSocket,
  MockVideoElement,
  MockCanvasElement,
} from "./helpers/mockBrowser";
import {
  resetMediapipeMock,
  detectCalls,
  createCalls,
  setMediapipeMockMode,
  setMediapipeFaceOptions,
} from "./mocks/mediapipe";
import { VisionPipeline } from "../src/services/visionPipeline";

async function runTests(): Promise<void> {
  const browser = installBrowserMock();

  // V1: Concurrent / StrictMode startCamera() deduplication
  {
    browser.reset();
    resetMediapipeMock();
    const pipeline = new VisionPipeline();

    let resolveStream!: (s: MockMediaStream) => void;
    browser.setVideoBehavior(
      () =>
        new Promise((resolve) => {
          resolveStream = resolve;
        })
    );

    const p1 = pipeline.startCamera();
    const p2 = pipeline.startCamera();
    assert.equal(browser.getUserMediaCalls.length, 1, "Concurrent startCamera calls must deduplicate");

    const track = new MockMediaStreamTrack("video");
    resolveStream(new MockMediaStream([track]));

    const [r1, r2] = await Promise.all([p1, p2]);
    assert.equal(r1.ok, true);
    assert.equal(r2.ok, true);
    assert.equal(pipeline.getStatus().active, true);
    assert.equal(createCalls.length, 1, "MediaPipe FaceLandmarker init should run once");

    // Verify camera_status: true sent over /ws/video-crop once open
    const cropWs = MockWebSocket.instances.find((w) => w.url.includes("/ws/video-crop"));
    assert.ok(cropWs, "Crop WebSocket should be created");
    cropWs.simulateOpen();
    const statusMsgs = cropWs.sentMessages
      .filter((m) => typeof m === "string")
      .map((m) => JSON.parse(m))
      .filter((m) => m.type === "camera_status");
    assert.ok(statusMsgs.some((m) => m.available === true), "Should send camera_status available: true");

    pipeline.stopCamera();
    pipeline.disconnect();
  }

  // V2: Mid-flight stopCamera() cancellation stops resolved tracks immediately
  {
    browser.reset();
    resetMediapipeMock();
    const pipeline = new VisionPipeline();

    let resolveStream!: (s: MockMediaStream) => void;
    browser.setVideoBehavior(
      () =>
        new Promise((resolve) => {
          resolveStream = resolve;
        })
    );

    const pendingStart = pipeline.startCamera();
    pipeline.stopCamera();

    const lateTrack = new MockMediaStreamTrack("video");
    resolveStream(new MockMediaStream([lateTrack]));
    const res = await pendingStart;

    assert.equal(res.ok, false);
    assert.equal(lateTrack.readyState, "ended", "Late-arriving track must be stopped on mid-flight cancel");
    assert.equal(pipeline.getStatus().active, false);
    pipeline.disconnect();
  }

  // V3: NotAllowedError sets permissionDenied: true, error populated, and retry recovers
  {
    browser.reset();
    resetMediapipeMock();
    const pipeline = new VisionPipeline();

    browser.setVideoBehavior(async () => {
      const err: any = new Error("Permission denied by user");
      err.name = "NotAllowedError";
      throw err;
    });

    const failRes = await pipeline.startCamera();
    assert.equal(failRes.ok, false);
    assert.equal(pipeline.getStatus().active, false);
    assert.equal(pipeline.getStatus().permissionDenied, true);
    assert.match(pipeline.getStatus().error || "", /Permission denied/i);

    // Retry succeeds when permission granted
    browser.setVideoBehavior(async () => new MockMediaStream([new MockMediaStreamTrack("video")]));
    const okRes = await pipeline.startCamera();
    assert.equal(okRes.ok, true);
    assert.equal(pipeline.getStatus().active, true);
    assert.equal(pipeline.getStatus().permissionDenied, false);
    assert.equal(pipeline.getStatus().error, null);

    pipeline.stopCamera();
    pipeline.disconnect();
  }

  // V4: attachPreview / detachPreview preserves tracks, loop, and WS streaming; stopCamera stops tracks + sends false
  {
    browser.reset();
    resetMediapipeMock();
    const pipeline = new VisionPipeline();

    const track = new MockMediaStreamTrack("video");
    browser.setVideoBehavior(async () => new MockMediaStream([track]));

    const res = await pipeline.startCamera();
    assert.equal(res.ok, true);
    const cropWs = MockWebSocket.instances.find((w) => w.url.includes("/ws/video-crop"))!;
    cropWs.simulateOpen();

    const previewVideo = new MockVideoElement("video", browser.document);
    const previewCanvas = new MockCanvasElement("canvas", browser.document);
    pipeline.attachPreview(previewVideo as any, previewCanvas as any);
    assert.ok(previewVideo.srcObject, "Preview video should receive MediaStream");

    // Step one rAF with preview attached
    browser.stepRaf();
    const countWithPreview = detectCalls.length;
    assert.ok(countWithPreview >= 1, "detectForVideo should run with preview attached");

    // Detach preview (simulating LiveTab unmount)
    pipeline.detachPreview();
    assert.equal(track.readyState, "live", "detachPreview must NOT stop camera tracks");
    assert.equal(pipeline.getStatus().active, true, "detachPreview must keep camera active");

    // Advance performance.now past 160ms crop throttle and step rAF while detached
    const realPerfNow = performance.now;
    let fakeNow = realPerfNow.call(performance) + 500;
    performance.now = () => fakeNow;
    try {
      browser.stepRaf();
    } finally {
      performance.now = realPerfNow;
    }

    assert.ok(
      detectCalls.length > countWithPreview,
      "detectForVideo must keep running after detachPreview"
    );
    const eyeMetricMsgs = cropWs.sentMessages
      .filter((m) => typeof m === "string")
      .map((m) => JSON.parse(m))
      .filter((m) => m.type === "eye_metrics");
    assert.ok(eyeMetricMsgs.length >= 1, "eye_metrics must stream over WS while preview is detached");

    // Explicit stopCamera stops tracks and sends camera_status: false
    pipeline.stopCamera();
    assert.equal(track.readyState, "ended", "Explicit stopCamera must stop tracks");
    assert.equal(pipeline.getStatus().active, false);
    const stopStatus = cropWs.sentMessages
      .filter((m) => typeof m === "string")
      .map((m) => JSON.parse(m))
      .filter((m) => m.type === "camera_status" && m.available === false);
    assert.ok(stopStatus.length >= 1, "stopCamera must send camera_status available: false");
    pipeline.disconnect();
  }

  // V5: document.hidden switches between rAF and 200ms background interval
  {
    browser.reset();
    resetMediapipeMock();
    const pipeline = new VisionPipeline();
    await pipeline.startCamera();

    assert.ok(browser.rafCount() >= 1, "Visible mode should schedule requestAnimationFrame");
    const callsBeforeHide = detectCalls.length;

    browser.setDocumentHidden(true);
    assert.equal(browser.rafCount(), 0, "Hidden mode should cancel rAF");

    await new Promise((r) => setTimeout(r, 260));
    assert.ok(
      detectCalls.length > callsBeforeHide,
      "Hidden mode 200ms interval should continue processing frames"
    );

    browser.setDocumentHidden(false);
    assert.ok(browser.rafCount() >= 1, "Visible mode should resume requestAnimationFrame");

    pipeline.stopCamera();
    pipeline.disconnect();
  }

  // V6: Monotonic detectForVideo timestamps and readyState/videoWidth/videoHeight guards
  {
    browser.reset();
    resetMediapipeMock();
    const pipeline = new VisionPipeline();
    await pipeline.init();

    const canvas = new MockCanvasElement("canvas", browser.document);
    const unreadyVideo = new MockVideoElement("video", browser.document);
    unreadyVideo.readyState = 1;
    unreadyVideo.videoWidth = 0;
    unreadyVideo.videoHeight = 0;

    pipeline.processVideoFrame(unreadyVideo as any, canvas as any);
    assert.equal(detectCalls.length, 0, "Should skip detectForVideo when readyState < 2 or dimensions 0");

    const readyVideo = new MockVideoElement("video", browser.document);
    readyVideo.readyState = 4;
    readyVideo.videoWidth = 640;
    readyVideo.videoHeight = 480;

    const origNow = performance.now;
    performance.now = () => 1000;
    try {
      pipeline.processVideoFrame(readyVideo as any, canvas as any);
      pipeline.processVideoFrame(readyVideo as any, canvas as any);
      performance.now = () => 500; // simulate clock regression
      pipeline.processVideoFrame(readyVideo as any, canvas as any);
    } finally {
      performance.now = origNow;
    }

    assert.equal(detectCalls.length, 3);
    assert.ok(detectCalls[1].timestamp > detectCalls[0].timestamp, "Timestamps must be strictly increasing");
    assert.ok(detectCalls[2].timestamp > detectCalls[1].timestamp, "Timestamps must remain monotonic even if clock regresses");
    pipeline.disconnect();
  }

  // V7: MediaPipe GPU->CPU fallback and non-fatal init failure
  {
    browser.reset();
    resetMediapipeMock();
    setMediapipeMockMode("gpu-fail-cpu-ok");
    const p1 = new VisionPipeline();
    const ok = await p1.init();
    assert.equal(ok, true);
    assert.deepEqual(
      createCalls.map((c) => c.delegate),
      ["GPU", "CPU"]
    );
    p1.disconnect();

    resetMediapipeMock();
    setMediapipeMockMode("all-fail");
    const p2 = new VisionPipeline();
    const startRes = await p2.startCamera();
    assert.equal(startRes.ok, true, "Camera stream stays active even if MediaPipe fails to load");
    assert.equal(p2.getStatus().active, true);
    p2.stopCamera();
    p2.disconnect();
  }

  // V8: Covered camera / no face emits NO_FACE, zeros metrics, and sends no_face over WS
  {
    browser.reset();
    resetMediapipeMock();
    const pipeline = new VisionPipeline();
    await pipeline.startCamera();
    const cropWs = MockWebSocket.instances.find((w) => w.url.includes("/ws/video-crop"))!;
    cropWs.simulateOpen();

    // Simulate face detected first, then covered camera
    const canvas = new MockCanvasElement("canvas", browser.document);
    const video = new MockVideoElement("video", browser.document);
    video.readyState = 4;
    video.videoWidth = 640;
    video.videoHeight = 480;

    setMediapipeFaceOptions({ detected: true });
    pipeline.processVideoFrame(video as any, canvas as any, "happy", 0.9);
    assert.equal(pipeline.metrics.face_detected, true);

    setMediapipeFaceOptions({ detected: false });
    pipeline.processVideoFrame(video as any, canvas as any);
    assert.equal(pipeline.metrics.face_detected, false);
    assert.equal(pipeline.metrics.emotion_tag, "NO_FACE");
    assert.equal(pipeline.metrics.confidence, 0.0);
    assert.equal(pipeline.metrics.ear, 0.0);
    assert.equal(pipeline.metrics.fatigue_label, "NO FACE");

    const noFaceMsgs = cropWs.sentMessages
      .filter((m) => typeof m === "string")
      .map((m) => JSON.parse(m))
      .filter((m) => m.type === "no_face");
    assert.ok(noFaceMsgs.length >= 1, "Covered camera must emit explicit no_face message over WS");

    pipeline.stopCamera();
    pipeline.disconnect();
  }

  console.log("PASS visionPipeline.test.ts (8/8 scenarios)");
}

runTests().catch((err) => {
  console.error(err);
  process.exit(1);
});
