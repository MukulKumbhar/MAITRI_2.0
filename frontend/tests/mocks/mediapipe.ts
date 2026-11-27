export interface MockLandmark {
  x: number;
  y: number;
  z?: number;
}

let mockMode: "ok" | "gpu-fail-cpu-ok" | "all-fail" = "ok";
let mockFaceDetected = true;
let mockEyeOpen = true;
let mockSmileScore = 0.05;
export const detectCalls: Array<{ video: any; timestamp: number }> = [];
export const createCalls: Array<{ delegate: string }> = [];

export function resetMediapipeMock(): void {
  mockMode = "ok";
  mockFaceDetected = true;
  mockEyeOpen = true;
  mockSmileScore = 0.05;
  detectCalls.length = 0;
  createCalls.length = 0;
}

export function setMediapipeMockMode(mode: "ok" | "gpu-fail-cpu-ok" | "all-fail"): void {
  mockMode = mode;
}

export function setMediapipeFaceOptions(opts: {
  detected?: boolean;
  eyeOpen?: boolean;
  smileScore?: number;
}): void {
  if (opts.detected !== undefined) mockFaceDetected = opts.detected;
  if (opts.eyeOpen !== undefined) mockEyeOpen = opts.eyeOpen;
  if (opts.smileScore !== undefined) mockSmileScore = opts.smileScore;
}

function build478Landmarks(eyeOpen: boolean): MockLandmark[] {
  const landmarks: MockLandmark[] = Array.from({ length: 478 }, () => ({
    x: 0.5,
    y: 0.5,
    z: 0,
  }));

  // Bounding box bounds
  landmarks[0] = { x: 0.3, y: 0.25 };
  landmarks[1] = { x: 0.7, y: 0.75 };

  // Left eye [362, 385, 387, 263, 373, 380]
  const dy = eyeOpen ? 0.04 : 0.004;
  landmarks[362] = { x: 0.55, y: 0.42 };
  landmarks[263] = { x: 0.65, y: 0.42 };
  landmarks[385] = { x: 0.58, y: 0.42 - dy };
  landmarks[387] = { x: 0.62, y: 0.42 - dy };
  landmarks[380] = { x: 0.58, y: 0.42 + dy };
  landmarks[373] = { x: 0.62, y: 0.42 + dy };

  // Right eye [33, 160, 158, 133, 153, 144]
  landmarks[33] = { x: 0.35, y: 0.42 };
  landmarks[133] = { x: 0.45, y: 0.42 };
  landmarks[160] = { x: 0.38, y: 0.42 - dy };
  landmarks[158] = { x: 0.42, y: 0.42 - dy };
  landmarks[144] = { x: 0.38, y: 0.42 + dy };
  landmarks[153] = { x: 0.42, y: 0.42 + dy };

  return landmarks;
}

export const FilesetResolver = {
  async forVisionTasks(_wasmPath: string) {
    return { wasmPath: _wasmPath };
  },
};

export class FaceLandmarker {
  static async createFromOptions(_vision: any, options: any): Promise<FaceLandmarker> {
    const delegate = options?.baseOptions?.delegate || "GPU";
    createCalls.push({ delegate });
    if (mockMode === "all-fail") {
      throw new Error(`Mock MediaPipe failure (${delegate})`);
    }
    if (mockMode === "gpu-fail-cpu-ok" && delegate === "GPU") {
      throw new Error("Mock GPU delegate unavailable");
    }
    return new FaceLandmarker();
  }

  detectForVideo(video: any, timestamp: number) {
    detectCalls.push({ video, timestamp });
    if (!mockFaceDetected) {
      return { faceLandmarks: [], faceBlendshapes: [] };
    }
    return {
      faceLandmarks: [build478Landmarks(mockEyeOpen)],
      faceBlendshapes: [
        {
          categories: [
            { categoryName: "mouthSmileLeft", score: mockSmileScore },
            { categoryName: "mouthSmileRight", score: mockSmileScore },
          ],
        },
      ],
    };
  }
}
