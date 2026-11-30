import { VoiceDebugInfo } from "../types";

export type AudioEventHandler = (event: any) => void;

export type AudioCaptureState =
  | "idle"
  | "starting"
  | "active"
  | "suspended"
  | "denied"
  | "unavailable"
  | "error";

export interface AudioCaptureStatus {
  isCapturing: boolean;
  state: AudioCaptureState;
  permissionDenied: boolean;
  suspended: boolean;
  needsUserGesture: boolean;
  error: string | null;
}

const GESTURE_EVENTS = ["pointerdown", "keydown", "touchstart", "click"] as const;

export class AudioService {
  private ws: WebSocket | null = null;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private manuallyDisconnected: boolean = false;

  private audioContext: AudioContext | null = null;
  private mediaStream: MediaStream | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private eventListeners: Set<AudioEventHandler> = new Set();
  private captureStateListeners: Set<(capturing: boolean) => void> = new Set();
  private captureStatusListeners: Set<(status: AudioCaptureStatus) => void> = new Set();

  private isCapturing: boolean = false;
  private startPromise: Promise<boolean> | null = null;
  private captureEpoch: number = 0;
  private gestureHandler: (() => void) | null = null;

  private captureStatus: AudioCaptureStatus = {
    isCapturing: false,
    state: "idle",
    permissionDenied: false,
    suspended: false,
    needsUserGesture: false,
    error: null,
  };

  public debugState: VoiceDebugInfo = {
    rms: 0.0,
    db: -90.0,
    is_speaking: false,
    vosk_ready: false,
    gain: 1.0,
    threshold: 0.03,
    last_transcript: "",
    last_interim: "",
    last_intent: null,
    last_confidence: 0.0,
    last_latency_ms: 0.0,
    safety_awaiting: false,
    last_status: "IDLE",
  };

  private updateCaptureStatus(next: AudioCaptureStatus): void {
    this.captureStatus = { ...next };
    this.isCapturing = next.isCapturing;
    const statusSnapshot = { ...this.captureStatus };
    this.captureStateListeners.forEach((cb) => {
      try {
        cb(this.isCapturing);
      } catch (e) {
        console.error(e);
      }
    });
    this.captureStatusListeners.forEach((cb) => {
      try {
        cb(statusSnapshot);
      } catch (e) {
        console.error(e);
      }
    });
  }

  public getCaptureStatus(): AudioCaptureStatus {
    return { ...this.captureStatus };
  }

  public subscribeCaptureState(cb: (capturing: boolean) => void): () => void {
    this.captureStateListeners.add(cb);
    try {
      cb(this.isCapturing);
    } catch (e) {
      console.error(e);
    }
    return () => this.captureStateListeners.delete(cb);
  }

  public subscribeCaptureStatus(cb: (status: AudioCaptureStatus) => void): () => void {
    this.captureStatusListeners.add(cb);
    try {
      cb({ ...this.captureStatus });
    } catch (e) {
      console.error(e);
    }
    return () => this.captureStatusListeners.delete(cb);
  }

  public connect(): void {
    if (typeof window === "undefined" || typeof WebSocket === "undefined") {
      return;
    }
    this.manuallyDisconnected = false;
    if (
      this.ws &&
      (this.ws.readyState === WebSocket.OPEN ||
        this.ws.readyState === WebSocket.CONNECTING)
    ) {
      return;
    }

    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const host = window.location.host;
    const wsUrl = `${protocol}//${host}/ws/audio`;

    try {
      this.ws = new WebSocket(wsUrl);
      this.ws.binaryType = "arraybuffer";

      this.ws.onopen = () => {
        console.log("🎙️ Audio WS connected");
        if (this.captureStatus.state !== "idle") {
          this.sendControl({ type: "mic_status", active: this.isCapturing });
        }
      };

      this.ws.onmessage = (event) => {
        if (typeof event.data === "string") {
          try {
            const data = JSON.parse(event.data);
            this.handleServerEvent(data);
          } catch (e) {
            console.error("Audio WS message error", e);
          }
        }
      };

      this.ws.onclose = () => {
        if (!this.manuallyDisconnected) {
          if (this.reconnectTimer) clearTimeout(this.reconnectTimer);
          this.reconnectTimer = setTimeout(() => this.connect(), 3000);
        }
      };

      this.ws.onerror = (err) => {
        console.error("Audio WS error", err);
      };
    } catch (e) {
      console.error("Audio WS connect failed", e);
    }
  }

  public disconnect(): void {
    this.manuallyDisconnected = true;
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.ws) {
      try {
        this.ws.onclose = null;
        this.ws.close();
      } catch {}
      this.ws = null;
    }
  }

  public addEventListener(listener: AudioEventHandler): () => void {
    this.eventListeners.add(listener);
    return () => this.eventListeners.delete(listener);
  }

  private handleServerEvent(event: any): void {
    const nextDebug: VoiceDebugInfo = { ...this.debugState };
    if (event.type === "audio_level") {
      nextDebug.rms = event.rms;
      nextDebug.db = event.db;
      nextDebug.is_speaking = event.is_speaking;
      if (event.debug) {
        nextDebug.gain = event.debug.gain ?? nextDebug.gain;
        nextDebug.threshold = event.debug.threshold ?? nextDebug.threshold;
        nextDebug.vosk_ready = event.debug.vosk_ready ?? nextDebug.vosk_ready;
        nextDebug.last_intent = event.debug.last_intent;
        nextDebug.last_confidence = event.debug.last_confidence ?? 0;
        nextDebug.safety_awaiting = !!event.debug.safety_awaiting;
      }
    } else if (event.type === "asr_interim_transcript") {
      nextDebug.last_interim = event.transcript;
    } else if (event.type === "asr_final_transcript") {
      nextDebug.last_transcript = event.transcript;
      nextDebug.last_latency_ms = event.latency_ms ?? 0;
      nextDebug.last_status = "TRANSCRIPT";
    } else if (event.type === "voice_action_dispatched") {
      nextDebug.last_status = `ACTION: ${event.action}`;
    }
    this.debugState = nextDebug;

    // Broadcast event to all listeners
    this.eventListeners.forEach((listener) => {
      try {
        listener(event);
      } catch (e) {
        console.error(e);
      }
    });
  }

  public broadcast(event: any): void {
    this.handleServerEvent(event);
  }

  private removeGestureListeners(): void {
    if (!this.gestureHandler || typeof window === "undefined") return;
    const handler = this.gestureHandler;
    this.gestureHandler = null;
    GESTURE_EVENTS.forEach((evt) => {
      try {
        window.removeEventListener(evt, handler, true);
      } catch {}
    });
  }

  private attachGestureListeners(): void {
    if (this.gestureHandler || typeof window === "undefined") return;
    const handler = () => {
      this.removeGestureListeners();
      void this.resumeAudioContext();
    };
    this.gestureHandler = handler;
    GESTURE_EVENTS.forEach((evt) => {
      try {
        window.addEventListener(evt, handler, { capture: true, once: true });
      } catch {}
    });
  }

  private cleanupMediaResources(
    worklet: AudioWorkletNode | null,
    stream: MediaStream | null,
    ctx: AudioContext | null
  ): void {
    if (worklet) {
      try {
        worklet.port.onmessage = null;
        worklet.disconnect();
      } catch {}
    }
    if (stream) {
      try {
        stream.getTracks().forEach((track) => {
          try {
            track.onended = null;
            track.stop();
          } catch {}
        });
      } catch {}
    }
    if (ctx) {
      try {
        ctx.onstatechange = null;
        void Promise.resolve(ctx.close?.()).catch(() => {});
      } catch {}
    }
  }

  public async resumeAudioContext(): Promise<boolean> {
    const ctx = this.audioContext;
    if (!ctx) return false;

    try {
      if (ctx.state === "suspended" && typeof ctx.resume === "function") {
        await ctx.resume();
      }
      if (this.audioContext === ctx && ctx.state === "running") {
        this.removeGestureListeners();
        this.updateCaptureStatus({
          isCapturing: true,
          state: "active",
          permissionDenied: false,
          suspended: false,
          needsUserGesture: false,
          error: null,
        });
        console.log("🎙️ AudioContext resumed — microphone capture active");
        return true;
      }
    } catch (err: any) {
      console.warn("⚠️ AudioContext resume failed:", err);
    }
    return false;
  }

  public async startMicrophoneCapture(): Promise<boolean> {
    if (this.isCapturing && this.captureStatus.state === "active") {
      return true;
    }

    if (
      this.captureStatus.state === "suspended" &&
      this.audioContext &&
      this.mediaStream
    ) {
      return this.resumeAudioContext();
    }

    if (this.startPromise) {
      return this.startPromise;
    }

    const epoch = this.captureEpoch;
    this.startPromise = (async () => {
      if (
        typeof navigator === "undefined" ||
        !navigator.mediaDevices ||
        typeof navigator.mediaDevices.getUserMedia !== "function"
      ) {
        this.updateCaptureStatus({
          isCapturing: false,
          state: "unavailable",
          permissionDenied: false,
          suspended: false,
          needsUserGesture: false,
          error: "Microphone API unavailable",
        });
        return false;
      }

      const AudioContextClass =
        typeof window !== "undefined"
          ? window.AudioContext || (window as any).webkitAudioContext
          : (globalThis as any).AudioContext;
      if (!AudioContextClass) {
        this.updateCaptureStatus({
          isCapturing: false,
          state: "unavailable",
          permissionDenied: false,
          suspended: false,
          needsUserGesture: false,
          error: "AudioContext unavailable",
        });
        return false;
      }

      this.updateCaptureStatus({
        isCapturing: false,
        state: "starting",
        permissionDenied: false,
        suspended: false,
        needsUserGesture: false,
        error: null,
      });

      let localStream: MediaStream | null = null;
      let localCtx: AudioContext | null = null;
      let localWorklet: AudioWorkletNode | null = null;

      try {
        localStream = await navigator.mediaDevices.getUserMedia({
          audio: {
            channelCount: 1,
            sampleRate: 16000,
            echoCancellation: true,
            noiseSuppression: true,
          },
          video: false,
        });

        if (epoch !== this.captureEpoch) {
          this.cleanupMediaResources(null, localStream, null);
          return false;
        }

        try {
          localCtx = new AudioContextClass({ sampleRate: 16000 });
        } catch {
          localCtx = new AudioContextClass();
        }

        const source = localCtx!.createMediaStreamSource(localStream);

        await localCtx!.audioWorklet.addModule("/audio-processor.js");

        if (epoch !== this.captureEpoch) {
          this.cleanupMediaResources(null, localStream, localCtx);
          return false;
        }

        const WorkletCtor =
          typeof AudioWorkletNode !== "undefined"
            ? AudioWorkletNode
            : (globalThis as any).AudioWorkletNode;
        localWorklet = new WorkletCtor(localCtx!, "maitri-audio-processor");

        localWorklet!.port.onmessage = (event: MessageEvent) => {
          const pcmBuffer = event.data as ArrayBuffer;
          if (
            typeof WebSocket !== "undefined" &&
            this.ws &&
            this.ws.readyState === WebSocket.OPEN
          ) {
            this.ws.send(pcmBuffer);
          }
        };

        source.connect(localWorklet!);
        // Connect to destination via zero gain so audio is processed without feedback
        const gainNode = localCtx!.createGain();
        gainNode.gain.value = 0;
        localWorklet!.connect(gainNode);
        gainNode.connect(localCtx!.destination);

        this.mediaStream = localStream;
        this.audioContext = localCtx;
        this.workletNode = localWorklet;

        const audioTracks = localStream.getAudioTracks
          ? localStream.getAudioTracks()
          : localStream.getTracks();
        audioTracks.forEach((track) => {
          track.onended = () => {
            if (epoch !== this.captureEpoch) return;
            const anyLive = (this.mediaStream?.getTracks() || []).some(
              (t) => t.readyState !== "ended"
            );
            if (!anyLive) {
              this.stopMicrophoneCapture();
            }
          };
        });

        localCtx!.onstatechange = () => {
          if (epoch !== this.captureEpoch || this.audioContext !== localCtx) return;
          if (localCtx!.state === "running") {
            this.removeGestureListeners();
            this.updateCaptureStatus({
              isCapturing: true,
              state: "active",
              permissionDenied: false,
              suspended: false,
              needsUserGesture: false,
              error: null,
            });
          } else if (localCtx!.state === "suspended") {
            this.attachGestureListeners();
            this.updateCaptureStatus({
              isCapturing: false,
              state: "suspended",
              permissionDenied: false,
              suspended: true,
              needsUserGesture: true,
              error: null,
            });
          }
        };

        if (localCtx!.state === "suspended") {
          this.attachGestureListeners();
          this.updateCaptureStatus({
            isCapturing: false,
            state: "suspended",
            permissionDenied: false,
            suspended: true,
            needsUserGesture: true,
            error: null,
          });
          console.log("🎙️ Microphone armed; AudioContext suspended pending user gesture");
          return false;
        }

        this.updateCaptureStatus({
          isCapturing: true,
          state: "active",
          permissionDenied: false,
          suspended: false,
          needsUserGesture: false,
          error: null,
        });
        console.log("🎙️ Microphone capture started via AudioWorklet");
        return true;
      } catch (err: any) {
        this.cleanupMediaResources(localWorklet, localStream, localCtx);
        if (epoch !== this.captureEpoch) {
          return false;
        }

        const errName = err?.name || "";
        const permissionDenied =
          errName === "NotAllowedError" ||
          errName === "PermissionDeniedError" ||
          errName === "SecurityError";
        const unavailable =
          errName === "NotFoundError" || errName === "DevicesNotFoundError";
        const nextState: AudioCaptureState = permissionDenied
          ? "denied"
          : unavailable
          ? "unavailable"
          : "error";

        console.warn("⚠️ AudioWorklet initialization fallback:", err);
        this.updateCaptureStatus({
          isCapturing: false,
          state: nextState,
          permissionDenied,
          suspended: false,
          needsUserGesture: false,
          error: err?.message || String(err) || "Microphone error",
        });
        this.sendControl({ type: "mic_status", active: false });
        return false;
      } finally {
        this.startPromise = null;
      }
    })();

    return this.startPromise;
  }

  public stopMicrophoneCapture(): void {
    this.captureEpoch++;
    this.removeGestureListeners();
    this.cleanupMediaResources(this.workletNode, this.mediaStream, this.audioContext);
    this.workletNode = null;
    this.mediaStream = null;
    this.audioContext = null;
    this.updateCaptureStatus({
      isCapturing: false,
      state: "idle",
      permissionDenied: false,
      suspended: false,
      needsUserGesture: false,
      error: null,
    });
    this.sendControl({ type: "mic_status", active: false });
  }

  public getIsCapturing(): boolean {
    return this.isCapturing;
  }

  public sendControl(msg: any): void {
    if (
      typeof WebSocket !== "undefined" &&
      this.ws &&
      this.ws.readyState === WebSocket.OPEN
    ) {
      this.ws.send(JSON.stringify(msg));
    }
  }
}

export const audioService = new AudioService();
