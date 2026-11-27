import { TelemetryPayload } from "../types";

export type TelemetryCallback = (data: TelemetryPayload) => void;

class TelemetrySocketService {
  private ws: WebSocket | null = null;
  private listeners: Set<TelemetryCallback> = new Set();
  private lastPayload: TelemetryPayload | null = null;
  private pendingPayload: TelemetryPayload | null = null;
  private visibilityBound: boolean = false;

  private bindVisibilityListener(): void {
    if (this.visibilityBound || typeof document === "undefined") {
      return;
    }
    this.visibilityBound = true;
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden && this.pendingPayload) {
        const latest = this.pendingPayload;
        this.pendingPayload = null;
        this.notifyListeners(latest);
      }
    });
  }

  private notifyListeners(payload: TelemetryPayload): void {
    this.listeners.forEach((listener) => {
      try {
        listener(payload);
      } catch (e) {
        console.error(e);
      }
    });
  }

  public connect(): void {
    this.bindVisibilityListener();
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }

    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const host = window.location.host;
    const wsUrl = `${protocol}//${host}/ws/telemetry`;

    try {
      this.ws = new WebSocket(wsUrl);

      this.ws.onopen = () => {
        console.log("⚡ Telemetry WS connected");
      };

      this.ws.onmessage = (event) => {
        try {
          const payload = JSON.parse(event.data) as TelemetryPayload;
          const prev = this.lastPayload;
          const isCriticalTransition =
            Boolean(
              payload.watchdog?.state &&
                payload.watchdog.state !== "NORMAL" &&
                payload.watchdog.state !== prev?.watchdog?.state
            ) ||
            (payload.alarms?.high_count ?? 0) > (prev?.alarms?.high_count ?? 0) ||
            (payload.alarms?.unacknowledged_count ?? 0) > (prev?.alarms?.unacknowledged_count ?? 0);

          this.lastPayload = payload;
          if (typeof document !== "undefined" && document.hidden && !isCriticalTransition) {
            this.pendingPayload = payload;
            return;
          }
          this.pendingPayload = null;
          this.notifyListeners(payload);
        } catch (e) {
          console.error("Telemetry JSON parse error", e);
        }
      };

      this.ws.onclose = () => {
        setTimeout(() => this.connect(), 2000);
      };

      this.ws.onerror = (err) => {
        console.error("Telemetry WS error", err);
      };
    } catch (e) {
      console.error("Telemetry WS connect failed", e);
    }
  }

  public subscribe(cb: TelemetryCallback): () => void {
    this.listeners.add(cb);
    if (this.lastPayload) {
      cb(this.lastPayload);
    }
    return () => this.listeners.delete(cb);
  }

  public sendVitalsUpdate(
    heart_rate: number,
    temperature: number,
    spo2: number,
    respiratory_rate?: number,
    rmssd?: number
  ): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(
        JSON.stringify({
          action: "update_vitals",
          heart_rate,
          temperature,
          spo2,
          ...(respiratory_rate !== undefined ? { respiratory_rate } : {}),
          ...(rmssd !== undefined ? { rmssd } : {}),
        })
      );
    }
  }

  public sendWatchdogAck(): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ action: "watchdog_ack" }));
    }
  }

  public getLastPayload(): TelemetryPayload | null {
    return this.lastPayload;
  }
}

export const telemetrySocketService = new TelemetrySocketService();
