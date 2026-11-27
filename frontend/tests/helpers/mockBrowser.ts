// Lightweight offline browser & DOM shim for Node v22 + React 18 tests

export class MockEvent {
  public type: string;
  public bubbles: boolean;
  public cancelable: boolean;
  public defaultPrevented: boolean = false;
  public target: any = null;
  public currentTarget: any = null;
  public propagationStopped: boolean = false;

  constructor(type: string, init: { bubbles?: boolean; cancelable?: boolean } = {}) {
    this.type = type;
    this.bubbles = init.bubbles ?? false;
    this.cancelable = init.cancelable ?? false;
  }

  preventDefault(): void {
    if (this.cancelable) this.defaultPrevented = true;
  }

  stopPropagation(): void {
    this.propagationStopped = true;
  }
}

export class MockMouseEvent extends MockEvent {
  constructor(type: string, init: any = {}) {
    super(type, { bubbles: init.bubbles ?? true, cancelable: init.cancelable ?? true });
  }
}

export class MockKeyboardEvent extends MockEvent {
  public key: string;
  public code: string;
  constructor(type: string, init: any = {}) {
    super(type, { bubbles: init.bubbles ?? true, cancelable: init.cancelable ?? true });
    this.key = init.key || "";
    this.code = init.code || "";
  }
}

export class MockMessageEvent extends MockEvent {
  public data: any;
  constructor(type: string, init: { data?: any } = {}) {
    super(type);
    this.data = init.data;
  }
}

type ListenerEntry = { fn: Function; capture: boolean; once: boolean };

class EventTargetMixin {
  private _listeners: Map<string, ListenerEntry[]> = new Map();

  addEventListener(type: string, fn: any, options?: boolean | { capture?: boolean; once?: boolean }): void {
    if (typeof fn !== "function") return;
    const capture = typeof options === "boolean" ? options : Boolean(options?.capture);
    const once = typeof options === "object" ? Boolean(options?.once) : false;
    const list = this._listeners.get(type) || [];
    if (!list.some((e) => e.fn === fn && e.capture === capture)) {
      list.push({ fn, capture, once });
      this._listeners.set(type, list);
    }
  }

  removeEventListener(type: string, fn: any, options?: boolean | { capture?: boolean }): void {
    const capture = typeof options === "boolean" ? options : Boolean(options?.capture);
    const list = this._listeners.get(type);
    if (!list) return;
    this._listeners.set(
      type,
      list.filter((e) => !(e.fn === fn && e.capture === capture))
    );
  }

  dispatchEvent(event: any): boolean {
    if (!event.target) event.target = this;
    const path: any[] = [];
    let cur: any = this;
    while (cur) {
      path.push(cur);
      cur = cur.parentNode || null;
    }
    if (this === (globalThis as any).document && (globalThis as any).window) {
      path.push((globalThis as any).window);
    }

    // Capture phase
    for (let i = path.length - 1; i >= 0; i--) {
      if (event.propagationStopped) break;
      const node = path[i];
      const list = [...(node._listeners?.get(event.type) || [])];
      for (const entry of list) {
        if (!entry.capture) continue;
        if (entry.once) node.removeEventListener(event.type, entry.fn, { capture: entry.capture });
        event.currentTarget = node;
        entry.fn.call(node, event);
      }
    }

    // Bubble / target phase
    for (let i = 0; i < path.length; i++) {
      if (event.propagationStopped) break;
      if (i > 0 && !event.bubbles) break;
      const node = path[i];
      const list = [...(node._listeners?.get(event.type) || [])];
      for (const entry of list) {
        if (entry.capture) continue;
        if (entry.once) node.removeEventListener(event.type, entry.fn, { capture: entry.capture });
        event.currentTarget = node;
        entry.fn.call(node, event);
      }
    }

    return !event.defaultPrevented;
  }

  listenerCount(type: string): number {
    return (this._listeners.get(type) || []).length;
  }
}

export class MockNode extends EventTargetMixin {
  public nodeType: number;
  public nodeName: string;
  public childNodes: MockNode[] = [];
  public parentNode: MockNode | null = null;
  public ownerDocument: MockDocument | null = null;
  public nodeValue: string | null = null;

  constructor(nodeType: number, nodeName: string, ownerDocument: MockDocument | null = null) {
    super();
    this.nodeType = nodeType;
    this.nodeName = nodeName;
    this.ownerDocument = ownerDocument;
  }

  get firstChild(): MockNode | null {
    return this.childNodes[0] || null;
  }

  get lastChild(): MockNode | null {
    return this.childNodes[this.childNodes.length - 1] || null;
  }

  get nextSibling(): MockNode | null {
    if (!this.parentNode) return null;
    const idx = this.parentNode.childNodes.indexOf(this);
    return idx >= 0 && idx + 1 < this.parentNode.childNodes.length
      ? this.parentNode.childNodes[idx + 1]
      : null;
  }

  get previousSibling(): MockNode | null {
    if (!this.parentNode) return null;
    const idx = this.parentNode.childNodes.indexOf(this);
    return idx > 0 ? this.parentNode.childNodes[idx - 1] : null;
  }

  get textContent(): string {
    if (this.nodeType === 3 || this.nodeType === 8) {
      return this.nodeValue || "";
    }
    return this.childNodes.map((c) => c.textContent).join("");
  }

  set textContent(val: string) {
    if (this.nodeType === 3 || this.nodeType === 8) {
      this.nodeValue = String(val ?? "");
      return;
    }
    this.childNodes.forEach((c) => (c.parentNode = null));
    this.childNodes = [];
    if (val !== undefined && val !== null && val !== "") {
      const text = new MockText(String(val), this.ownerDocument);
      this.appendChild(text);
    }
  }

  appendChild(child: MockNode): MockNode {
    return this.insertBefore(child, null);
  }

  insertBefore(child: MockNode, refNode: MockNode | null): MockNode {
    if (child.nodeType === 11) {
      const fragChildren = [...child.childNodes];
      fragChildren.forEach((c) => this.insertBefore(c, refNode));
      return child;
    }
    if (child.parentNode) {
      child.parentNode.removeChild(child);
    }
    child.parentNode = this;
    if (!refNode) {
      this.childNodes.push(child);
    } else {
      const idx = this.childNodes.indexOf(refNode);
      if (idx === -1) this.childNodes.push(child);
      else this.childNodes.splice(idx, 0, child);
    }
    return child;
  }

  removeChild(child: MockNode): MockNode {
    const idx = this.childNodes.indexOf(child);
    if (idx !== -1) {
      this.childNodes.splice(idx, 1);
      child.parentNode = null;
    }
    return child;
  }

  replaceChild(newChild: MockNode, oldChild: MockNode): MockNode {
    this.insertBefore(newChild, oldChild);
    this.removeChild(oldChild);
    return oldChild;
  }

  contains(other: any): boolean {
    if (other === this) return true;
    return this.childNodes.some((c) => c.contains(other));
  }
}

export class MockText extends MockNode {
  constructor(data: string, ownerDocument: MockDocument | null) {
    super(3, "#text", ownerDocument);
    this.nodeValue = data;
  }
  get data(): string {
    return this.nodeValue || "";
  }
  set data(v: string) {
    this.nodeValue = String(v);
  }
}

export class MockComment extends MockNode {
  constructor(data: string, ownerDocument: MockDocument | null) {
    super(8, "#comment", ownerDocument);
    this.nodeValue = data;
  }
}

export class MockDocumentFragment extends MockNode {
  constructor(ownerDocument: MockDocument | null) {
    super(11, "#document-fragment", ownerDocument);
  }
}

class MockClassList {
  private el: MockElement;
  constructor(el: MockElement) {
    this.el = el;
  }
  private getSet(): Set<string> {
    const raw = this.el.getAttribute("class") || "";
    return new Set(raw.split(/\s+/).filter(Boolean));
  }
  private save(set: Set<string>): void {
    this.el.setAttribute("class", Array.from(set).join(" "));
  }
  add(...tokens: string[]): void {
    const s = this.getSet();
    tokens.forEach((t) => s.add(t));
    this.save(s);
  }
  remove(...tokens: string[]): void {
    const s = this.getSet();
    tokens.forEach((t) => s.delete(t));
    this.save(s);
  }
  contains(token: string): boolean {
    return this.getSet().has(token);
  }
}

export class MockElement extends MockNode {
  public tagName: string;
  public attributes: Map<string, string> = new Map();
  public style: Record<string, any> = {};
  public classList: MockClassList;
  public namespaceURI: string = "http://www.w3.org/1999/xhtml";
  public disabled: boolean = false;
  public tabIndex: number = 0;

  constructor(tagName: string, ownerDocument: MockDocument | null) {
    super(1, tagName.toUpperCase(), ownerDocument);
    this.tagName = tagName.toUpperCase();
    this.classList = new MockClassList(this);
  }

  get className(): string {
    return this.getAttribute("class") || "";
  }
  set className(val: string) {
    this.setAttribute("class", val || "");
  }

  get id(): string {
    return this.getAttribute("id") || "";
  }
  set id(val: string) {
    this.setAttribute("id", val || "");
  }

  get children(): MockElement[] {
    return this.childNodes.filter((n): n is MockElement => n.nodeType === 1);
  }

  setAttribute(name: string, value: string): void {
    this.attributes.set(name, String(value));
    if (name === "disabled") this.disabled = true;
  }

  getAttribute(name: string): string | null {
    return this.attributes.has(name) ? this.attributes.get(name)! : null;
  }

  hasAttribute(name: string): boolean {
    return this.attributes.has(name);
  }

  removeAttribute(name: string): void {
    this.attributes.delete(name);
    if (name === "disabled") this.disabled = false;
  }

  focus(): void {
    if (this.ownerDocument) {
      this.ownerDocument.activeElement = this;
    }
  }

  scrollIntoView(): void {}

  getBoundingClientRect() {
    return { top: 0, left: 0, bottom: 0, right: 0, width: 640, height: 480 };
  }

  click(): void {
    if (this.disabled) return;
    this.dispatchEvent(new MockMouseEvent("click", { bubbles: true, cancelable: true }));
  }

  get innerHTML(): string {
    return this.textContent;
  }
  set innerHTML(val: string) {
    this.childNodes.forEach((c) => (c.parentNode = null));
    this.childNodes = [];
    if (val) {
      this.appendChild(new MockText(String(val), this.ownerDocument));
    }
  }

  querySelector(selector: string): MockElement | null {
    return this.querySelectorAll(selector)[0] || null;
  }

  querySelectorAll(selector: string): MockElement[] {
    const results: MockElement[] = [];
    const matchAttr = selector.match(/^\[([^=\]]+)="([^"]*)"\]$/);
    const matchTag = /^[a-zA-Z0-9_-]+$/.test(selector) ? selector.toUpperCase() : null;
    const matchId = selector.startsWith("#") ? selector.slice(1) : null;
    const matchClass = selector.startsWith(".") ? selector.slice(1) : null;

    const visit = (node: MockNode) => {
      for (const child of node.childNodes) {
        if (child instanceof MockElement) {
          let matched = false;
          if (matchAttr && child.getAttribute(matchAttr[1]) === matchAttr[2]) matched = true;
          else if (matchTag && child.tagName === matchTag) matched = true;
          else if (matchId && child.id === matchId) matched = true;
          else if (matchClass && child.classList.contains(matchClass)) matched = true;
          if (matched) results.push(child);
          visit(child);
        }
      }
    };
    visit(this);
    return results;
  }

  getElementsByTagName(tag: string): MockElement[] {
    return this.querySelectorAll(tag);
  }
}

export class MockInputElement extends MockElement {
  public _value: string = "";
  public _checked: boolean = false;
  public type: string = "text";

  get value(): string {
    return this._value;
  }
  set value(v: string) {
    this._value = String(v ?? "");
  }

  get checked(): boolean {
    return this._checked;
  }
  set checked(v: boolean) {
    this._checked = Boolean(v);
  }

  setAttribute(name: string, value: string): void {
    super.setAttribute(name, value);
    if (name === "type") this.type = value;
    if (name === "value") this._value = String(value);
    if (name === "checked") this._checked = value !== "false";
  }

  click(): void {
    if (this.disabled) return;
    if (this.type === "checkbox") {
      this._checked = !this._checked;
    }
    super.click();
  }
}

export class MockVideoElement extends MockElement {
  public srcObject: any = null;
  public playsInline: boolean = false;
  public muted: boolean = false;
  public autoplay: boolean = false;
  public readyState: number = 4;
  public videoWidth: number = 640;
  public videoHeight: number = 480;
  public playCalls: number = 0;

  async play(): Promise<void> {
    this.playCalls++;
  }
}

export class MockCanvasContext2D {
  public calls: Array<{ op: string; args: any[] }> = [];
  public font: string = "";
  public fillStyle: string = "";
  public strokeStyle: string = "";
  public lineWidth: number = 1;
  public shadowColor: string = "";
  public shadowBlur: number = 0;

  clearRect(...args: any[]): void {
    this.calls.push({ op: "clearRect", args });
  }
  fillRect(...args: any[]): void {
    this.calls.push({ op: "fillRect", args });
  }
  fillText(...args: any[]): void {
    this.calls.push({ op: "fillText", args });
  }
  beginPath(): void {}
  moveTo(..._args: any[]): void {}
  lineTo(..._args: any[]): void {}
  stroke(): void {}
  drawImage(...args: any[]): void {
    this.calls.push({ op: "drawImage", args });
  }
}

export class MockCanvasElement extends MockElement {
  public width: number = 640;
  public height: number = 480;
  public ctx: MockCanvasContext2D = new MockCanvasContext2D();

  getContext(kind: string): MockCanvasContext2D | null {
    if (kind === "2d") return this.ctx;
    return null;
  }

  toBlob(cb: (blob: any) => void, _type?: string, _quality?: number): void {
    const bytes = new Uint8Array([0xff, 0xd8, 0xff, 0xd9]);
    cb({
      size: bytes.byteLength,
      async arrayBuffer() {
        return bytes.buffer;
      },
    });
  }
}

export class MockDocument extends MockNode {
  public documentElement: MockElement;
  public body: MockElement;
  public hidden: boolean = false;
  public activeElement: MockElement | null = null;
  public defaultView: any = null;

  constructor() {
    super(9, "#document", null);
    this.ownerDocument = this;
    this.documentElement = new MockElement("html", this);
    this.body = new MockElement("body", this);
    this.documentElement.appendChild(this.body);
    this.appendChild(this.documentElement);
  }

  createElement(tagName: string): MockElement {
    const lower = tagName.toLowerCase();
    if (lower === "video") return new MockVideoElement(lower, this);
    if (lower === "canvas") return new MockCanvasElement(lower, this);
    if (lower === "input" || lower === "textarea" || lower === "select") {
      return new MockInputElement(lower, this);
    }
    return new MockElement(lower, this);
  }

  createElementNS(_ns: string, tagName: string): MockElement {
    return this.createElement(tagName);
  }

  createTextNode(data: string): MockText {
    return new MockText(data, this);
  }

  createComment(data: string): MockComment {
    return new MockComment(data, this);
  }

  createDocumentFragment(): MockDocumentFragment {
    return new MockDocumentFragment(this);
  }

  querySelector(selector: string): MockElement | null {
    return this.documentElement.querySelector(selector);
  }

  querySelectorAll(selector: string): MockElement[] {
    return this.documentElement.querySelectorAll(selector);
  }
}

// ── Media / Audio / WebSocket Mocks ────────────────────────────────────────────

export class MockMediaStreamTrack {
  public kind: string;
  public readyState: "live" | "ended" = "live";
  public stoppedCount: number = 0;
  public onended: (() => void) | null = null;

  constructor(kind: "video" | "audio") {
    this.kind = kind;
  }

  stop(): void {
    this.readyState = "ended";
    this.stoppedCount++;
  }

  triggerEnded(): void {
    this.readyState = "ended";
    this.onended?.();
  }
}

export class MockMediaStream {
  private tracks: MockMediaStreamTrack[];
  constructor(tracks: MockMediaStreamTrack[]) {
    this.tracks = tracks;
  }
  getTracks(): MockMediaStreamTrack[] {
    return [...this.tracks];
  }
  getVideoTracks(): MockMediaStreamTrack[] {
    return this.tracks.filter((t) => t.kind === "video");
  }
  getAudioTracks(): MockMediaStreamTrack[] {
    return this.tracks.filter((t) => t.kind === "audio");
  }
}

export class MockWebSocket {
  static CONNECTING = 0;
  static OPEN = 1;
  static CLOSING = 2;
  static CLOSED = 3;
  static instances: MockWebSocket[] = [];
  static latestByUrl: Map<string, MockWebSocket> = new Map();

  public url: string;
  public readyState: number = MockWebSocket.CONNECTING;
  public binaryType: string = "blob";
  public sentMessages: any[] = [];
  public onopen: ((ev?: any) => void) | null = null;
  public onmessage: ((ev: { data: any }) => void) | null = null;
  public onclose: ((ev?: any) => void) | null = null;
  public onerror: ((ev?: any) => void) | null = null;
  public closedCount: number = 0;

  constructor(url: string) {
    this.url = url;
    MockWebSocket.instances.push(this);
    MockWebSocket.latestByUrl.set(url, this);
  }

  static findLatest(urlSubstr: string): MockWebSocket | undefined {
    const fromInstances = [...MockWebSocket.instances]
      .reverse()
      .find((w) => w.url.includes(urlSubstr));
    if (fromInstances) return fromInstances;
    for (const [u, ws] of MockWebSocket.latestByUrl.entries()) {
      if (u.includes(urlSubstr)) return ws;
    }
    return undefined;
  }

  send(data: any): void {
    this.sentMessages.push(data);
  }

  close(): void {
    this.closedCount++;
    this.readyState = MockWebSocket.CLOSED;
  }

  simulateOpen(): void {
    this.readyState = MockWebSocket.OPEN;
    this.onopen?.({});
  }

  simulateMessage(data: any): void {
    const payload = typeof data === "string" ? data : JSON.stringify(data);
    this.onmessage?.({ data: payload });
  }

  simulateClose(): void {
    this.readyState = MockWebSocket.CLOSED;
    this.onclose?.({});
  }
}

export class MockAudioWorkletNode {
  static instances: MockAudioWorkletNode[] = [];
  public context: any;
  public processorName: string;
  public port: { onmessage: ((ev: { data: any }) => void) | null } = { onmessage: null };
  public disconnected: boolean = false;
  public connectedTargets: any[] = [];

  constructor(context: any, name: string) {
    this.context = context;
    this.processorName = name;
    MockAudioWorkletNode.instances.push(this);
  }

  connect(target: any): void {
    this.connectedTargets.push(target);
  }

  disconnect(): void {
    this.disconnected = true;
  }

  emitPcm(buffer: ArrayBuffer): void {
    this.port.onmessage?.({ data: buffer });
  }
}

export interface AudioContextConfig {
  initialState: "running" | "suspended";
  addModuleError: Error | null;
  addModuleDelayMs: number;
  resumeSucceeds: boolean;
}

export const audioContextConfig: AudioContextConfig = {
  initialState: "running",
  addModuleError: null,
  addModuleDelayMs: 0,
  resumeSucceeds: true,
};

export class MockAudioContext {
  static instances: MockAudioContext[] = [];
  public state: "running" | "suspended" | "closed";
  public onstatechange: (() => void) | null = null;
  public destination: any = { kind: "destination" };
  public resumeCalls: number = 0;
  public closeCalls: number = 0;
  public addedModules: string[] = [];
  public audioWorklet: { addModule: (url: string) => Promise<void> };

  constructor(_opts?: any) {
    this.state = audioContextConfig.initialState;
    MockAudioContext.instances.push(this);
    this.audioWorklet = {
      addModule: async (url: string) => {
        if (audioContextConfig.addModuleDelayMs > 0) {
          await new Promise((r) => setTimeout(r, audioContextConfig.addModuleDelayMs));
        }
        if (audioContextConfig.addModuleError) {
          throw audioContextConfig.addModuleError;
        }
        this.addedModules.push(url);
      },
    };
  }

  createMediaStreamSource(_stream: any) {
    return {
      connect: (_dest: any) => {},
    };
  }

  createGain() {
    return {
      gain: { value: 1 },
      connect: (_dest: any) => {},
    };
  }

  async resume(): Promise<void> {
    this.resumeCalls++;
    if (audioContextConfig.resumeSucceeds) {
      this.state = "running";
      this.onstatechange?.();
    }
  }

  async close(): Promise<void> {
    this.closeCalls++;
    this.state = "closed";
  }
}

export interface BrowserMockController {
  document: MockDocument;
  window: any;
  getUserMediaCalls: any[];
  createdVideoStreams: MockMediaStream[];
  createdAudioStreams: MockMediaStream[];
  fetchCalls: Array<{ url: string; init?: any }>;
  setVideoBehavior(fn: (constraints: any) => Promise<MockMediaStream>): void;
  setAudioBehavior(fn: (constraints: any) => Promise<MockMediaStream>): void;
  setDocumentHidden(hidden: boolean): void;
  stepRaf(): number;
  rafCount(): number;
  reset(): void;
}

export function installBrowserMock(): BrowserMockController {
  const doc = new MockDocument();
  const winListeners = new EventTargetMixin();
  const storage = new Map<string, string>();
  const rafQueue = new Map<number, (ts: number) => void>();
  let rafSeq = 1;
  let rafTimestamp = 100;

  const getUserMediaCalls: any[] = [];
  const createdVideoStreams: MockMediaStream[] = [];
  const createdAudioStreams: MockMediaStream[] = [];
  const fetchCalls: Array<{ url: string; init?: any }> = [];

  let videoHandler: (constraints: any) => Promise<MockMediaStream> = async () => {
    const stream = new MockMediaStream([new MockMediaStreamTrack("video")]);
    createdVideoStreams.push(stream);
    return stream;
  };
  let audioHandler: (constraints: any) => Promise<MockMediaStream> = async () => {
    const stream = new MockMediaStream([new MockMediaStreamTrack("audio")]);
    createdAudioStreams.push(stream);
    return stream;
  };

  const win: any = {
    document: doc,
    location: {
      protocol: "http:",
      host: "127.0.0.1:8000",
      hash: "",
      search: "",
    },
    localStorage: {
      getItem: (k: string) => (storage.has(k) ? storage.get(k)! : null),
      setItem: (k: string, v: string) => storage.set(k, String(v)),
      removeItem: (k: string) => storage.delete(k),
      clear: () => storage.clear(),
    },
    matchMedia: () => ({
      matches: false,
      addEventListener: () => {},
      removeEventListener: () => {},
    }),
    addEventListener: (t: string, fn: any, opts?: any) => winListeners.addEventListener(t, fn, opts),
    removeEventListener: (t: string, fn: any, opts?: any) =>
      winListeners.removeEventListener(t, fn, opts),
    dispatchEvent: (ev: any) => winListeners.dispatchEvent(ev),
    listenerCount: (t: string) => winListeners.listenerCount(t),
    AudioContext: MockAudioContext,
    AudioWorkletNode: MockAudioWorkletNode,
    HTMLInputElement: MockInputElement,
    HTMLTextAreaElement: MockInputElement,
    HTMLSelectElement: MockInputElement,
    HTMLElement: MockElement,
    Element: MockElement,
    Node: MockNode,
    requestAnimationFrame: (cb: (ts: number) => void) => {
      const id = rafSeq++;
      rafQueue.set(id, cb);
      return id;
    },
    cancelAnimationFrame: (id: number) => {
      rafQueue.delete(id);
    },
  };
  doc.defaultView = win;

  const mockNav: any = {
    mediaDevices: {
      getUserMedia: async (constraints: any) => {
        getUserMediaCalls.push(constraints);
        if (constraints?.video) return videoHandler(constraints);
        return audioHandler(constraints);
      },
    },
  };

  const mockFetch = async (url: string, init?: any) => {
    fetchCalls.push({ url, init });
    return {
      ok: true,
      status: 200,
      async json() {
        if (url.includes("/api/clinical/sleep")) {
          return {
            sleep_debt: { cumulative_debt_hours: 1.5, clinical_status: "NOMINAL" },
            melatonin_suppression: { melatonin_suppression_pct: 12, light_lux: 120 },
            orbital_cycle: { current_phase: "DAYLIGHT", cycle_elapsed_min: 20 },
          };
        }
        if (url.includes("/api/clinical/environment")) {
          return { co2_mmhg: 3.0, o2_percent: 20.9, pressure_kpa: 101.3, ambient_temp_c: 22.0, noise_dba: 58.0 };
        }
        if (url.includes("/api/clinical/sensors")) {
          return { mode: "replay", scenario: "nominal_flight", replay_speed: 1.0 };
        }
        return { status: "ok", records: [], presets: [] };
      },
    };
  };

  (globalThis as any).IS_REACT_ACT_ENVIRONMENT = true;
  (globalThis as any).window = win;
  (globalThis as any).document = doc;
  try {
    Object.defineProperty(globalThis, "navigator", {
      value: mockNav,
      configurable: true,
      writable: true,
    });
  } catch {
    (globalThis as any).navigator = mockNav;
  }
  (globalThis as any).WebSocket = MockWebSocket;
  (globalThis as any).AudioContext = MockAudioContext;
  (globalThis as any).AudioWorkletNode = MockAudioWorkletNode;
  (globalThis as any).Event = MockEvent;
  (globalThis as any).MouseEvent = MockMouseEvent;
  (globalThis as any).KeyboardEvent = MockKeyboardEvent;
  (globalThis as any).MessageEvent = MockMessageEvent;
  (globalThis as any).HTMLInputElement = MockInputElement;
  (globalThis as any).HTMLTextAreaElement = MockInputElement;
  (globalThis as any).HTMLSelectElement = MockInputElement;
  (globalThis as any).HTMLIFrameElement = class MockIFrameElement extends MockElement {};
  (globalThis as any).HTMLVideoElement = MockVideoElement;
  (globalThis as any).HTMLCanvasElement = MockCanvasElement;
  (globalThis as any).HTMLButtonElement = MockElement;
  (globalThis as any).HTMLDivElement = MockElement;
  (globalThis as any).SVGElement = MockElement;
  (globalThis as any).HTMLElement = MockElement;
  (globalThis as any).Element = MockElement;
  (globalThis as any).Node = MockNode;
  win.HTMLIFrameElement = (globalThis as any).HTMLIFrameElement;
  win.HTMLVideoElement = MockVideoElement;
  win.HTMLCanvasElement = MockCanvasElement;
  win.SVGElement = MockElement;
  (globalThis as any).requestAnimationFrame = win.requestAnimationFrame;
  (globalThis as any).cancelAnimationFrame = win.cancelAnimationFrame;
  (globalThis as any).fetch = mockFetch;
  (globalThis as any).Audio = class {
    pause() {}
    play() {
      return Promise.resolve();
    }
  };
  (globalThis as any).MutationObserver = class {
    observe() {}
    disconnect() {}
  };

  return {
    document: doc,
    window: win,
    getUserMediaCalls,
    createdVideoStreams,
    createdAudioStreams,
    fetchCalls,
    setVideoBehavior(fn) {
      videoHandler = fn;
    },
    setAudioBehavior(fn) {
      audioHandler = fn;
    },
    setDocumentHidden(hidden: boolean) {
      doc.hidden = hidden;
      doc.dispatchEvent(new MockEvent("visibilitychange"));
    },
    stepRaf(): number {
      const entries = Array.from(rafQueue.entries());
      rafQueue.clear();
      rafTimestamp += 16;
      for (const [, cb] of entries) {
        cb(rafTimestamp);
      }
      return entries.length;
    },
    rafCount(): number {
      return rafQueue.size;
    },
    reset() {
      getUserMediaCalls.length = 0;
      createdVideoStreams.length = 0;
      createdAudioStreams.length = 0;
      fetchCalls.length = 0;
      MockWebSocket.instances.length = 0;
      MockAudioContext.instances.length = 0;
      MockAudioWorkletNode.instances.length = 0;
      rafQueue.clear();
      doc.hidden = false;
      doc.body.childNodes = [];
      storage.clear();
      audioContextConfig.initialState = "running";
      audioContextConfig.addModuleError = null;
      audioContextConfig.addModuleDelayMs = 0;
      audioContextConfig.resumeSucceeds = true;
    },
  };
}

export function findButtonsByText(root: MockElement, textSubstr: string): MockElement[] {
  const buttons = root.querySelectorAll("button");
  return buttons.filter((b) => (b.textContent || "").includes(textSubstr));
}

export function findByTestId(root: MockElement, testId: string): MockElement | null {
  return root.querySelector(`[data-testid="${testId}"]`);
}
