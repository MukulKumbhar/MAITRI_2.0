import React, { useState, useEffect, useLayoutEffect, useRef } from "react";
import { TabId, TelemetryPayload, ThemeMode, VoiceDebugInfo } from "./types";
import { Header } from "./components/shell/Header";
import { WatchdogBanner } from "./components/shell/WatchdogBanner";
import { HandsFreeStudyModal } from "./components/shell/HandsFreeStudyModal";
import { VoiceDebugDrawer } from "./components/shell/VoiceDebugDrawer";
import { CabinAudioPlayer } from "./components/shell/CabinAudioPlayer";
import { BistModal } from "./components/shell/BistModal";

import { OverviewTab } from "./components/tabs/OverviewTab";
import { CardioTab } from "./components/tabs/CardioTab";
import { NeuroTab } from "./components/tabs/NeuroTab";
import { CabinTab } from "./components/tabs/CabinTab";
import { MedicalTab } from "./components/tabs/MedicalTab";
import { LiveTab } from "./components/tabs/LiveTab";
import { LogsTab } from "./components/tabs/LogsTab";
import { DemoTab } from "./components/tabs/DemoTab";
import { SupportTab } from "./components/tabs/SupportTab";

import { telemetrySocketService } from "./services/telemetrySocket";
import { audioService, AudioCaptureStatus } from "./services/audioSocket";
import { visionPipeline, VisionStatus } from "./services/visionPipeline";
import { acknowledgeWatchdog, pauseAlarmAudio } from "./services/api";

const ALL_TABS: TabId[] = [
  "overview",
  "cardio",
  "neuro",
  "cabin",
  "medical",
  "logs",
  "live",
  "mission",
  "support",
];

export const App: React.FC = () => {
  const getInitialTab = (): TabId => {
    try {
      const hash = window.location.hash.replace("#", "") as TabId;
      if (ALL_TABS.includes(hash)) return hash;
      const params = new URLSearchParams(window.location.search);
      const tab = params.get("tab") as TabId;
      if (ALL_TABS.includes(tab)) return tab;
    } catch {
      // fallback
    }
    return "overview";
  };

  const getInitialStudy = (): boolean => {
    try {
      const params = new URLSearchParams(window.location.search);
      return params.get("study") === "1" || params.get("modal") === "study";
    } catch {
      return false;
    }
  };

  const getInitialVoiceDebug = (): boolean => {
    try {
      const params = new URLSearchParams(window.location.search);
      return params.get("debug") === "1" || params.get("drawer") === "voice";
    } catch {
      return false;
    }
  };

  const getInitialBist = (): boolean => {
    try {
      const params = new URLSearchParams(window.location.search);
      return params.get("bist") === "1";
    } catch {
      return false;
    }
  };

  const getInitialTheme = (): ThemeMode => {
    try {
      const params = new URLSearchParams(window.location.search);
      const qTheme = params.get("theme");
      if (qTheme === "light" || qTheme === "dark" || qTheme === "circadian") {
        return qTheme;
      }
      if (params.get("night") === "1") return "circadian";
      const saved = localStorage.getItem("maitri_theme");
      if (saved === "light" || saved === "dark" || saved === "circadian") {
        return saved;
      }
    } catch {
      // fallback
    }
    return "dark";
  };

  const [activeTab, setActiveTab] = useState<TabId>(getInitialTab());
  const [telemetry, setTelemetry] = useState<TelemetryPayload | null>(null);
  const [isStudyOpen, setIsStudyOpen] = useState<boolean>(getInitialStudy());
  const [isVoiceDebugOpen, setIsVoiceDebugOpen] = useState<boolean>(getInitialVoiceDebug());
  const [isBistOpen, setIsBistOpen] = useState<boolean>(getInitialBist());
  const [theme, setTheme] = useState<ThemeMode>(getInitialTheme);
  const [voiceDebugState, setVoiceDebugState] = useState<VoiceDebugInfo>(() => ({ ...audioService.debugState }));
  const [isMicCapturing, setIsMicCapturing] = useState<boolean>(() => audioService.getIsCapturing());
  const [audioStatus, setAudioStatus] = useState<AudioCaptureStatus>(() => audioService.getCaptureStatus());
  const [visionStatus, setVisionStatus] = useState<VisionStatus>(() => visionPipeline.getStatus());
  const isVoiceDebugOpenRef = useRef<boolean>(isVoiceDebugOpen);

  useLayoutEffect(() => {
    const root = document.documentElement;
    root.classList.remove("dark", "theme-light", "night-circadian");
    if (theme === "light") {
      root.classList.add("theme-light");
      root.style.colorScheme = "light";
    } else if (theme === "circadian") {
      root.classList.add("dark", "night-circadian");
      root.style.colorScheme = "dark";
    } else {
      root.classList.add("dark");
      root.style.colorScheme = "dark";
    }
    try {
      localStorage.setItem("maitri_theme", theme);
    } catch {}
  }, [theme]);

  useEffect(() => {
    isVoiceDebugOpenRef.current = isVoiceDebugOpen;
    if (isVoiceDebugOpen) {
      setVoiceDebugState({ ...audioService.debugState });
    }
  }, [isVoiceDebugOpen]);

  // Keep URL hash in sync with activeTab
  useEffect(() => {
    try {
      window.location.hash = activeTab;
    } catch {}
  }, [activeTab]);

  // Initialize WebSockets and persistent 24/7 Camera + Microphone pipelines on mount
  useEffect(() => {
    telemetrySocketService.connect();
    audioService.connect();

    // Subscribe to telemetry state
    const unsubTelemetry = telemetrySocketService.subscribe((payload) => {
      setTelemetry(payload);
    });

    // Subscribe to persistent vision & audio capture status
    const unsubVisionStatus = visionPipeline.subscribeStatus((status) => {
      setVisionStatus(status);
    });
    const unsubCaptureState = audioService.subscribeCaptureState((capturing) => {
      setIsMicCapturing((prev) => (prev === capturing ? prev : capturing));
    });
    const unsubCaptureStatus = audioService.subscribeCaptureStatus((status) => {
      setAudioStatus(status);
    });

    // Automatically request permissions and start camera + microphone at cockpit startup
    void visionPipeline.startCamera();
    void audioService.startMicrophoneCapture();

    // Subscribe to audio / voice events
    const unsubAudio = audioService.addEventListener((event) => {
      const nextDebug = audioService.debugState;
      setVoiceDebugState((prev) => {
        if (
          !isVoiceDebugOpenRef.current &&
          prev.is_speaking === nextDebug.is_speaking &&
          prev.vosk_ready === nextDebug.vosk_ready
        ) {
          return prev;
        }
        return { ...nextDebug };
      });
      const capturing = audioService.getIsCapturing();
      setIsMicCapturing((prev) => (prev === capturing ? prev : capturing));

      // Autonomous Voice Director Action Execution
      if (event.type === "voice_action_dispatched") {
        if (event.action === "navigate" && event.target) {
          const targetTab = event.target as TabId;
          if (ALL_TABS.includes(targetTab)) {
            setActiveTab(targetTab);
          }
        } else if (event.action === "circadian_night" || event.action === "night_mode") {
          setTheme("circadian");
        } else if (event.action === "day_mode") {
          setTheme("light");
        } else if (event.action === "set_theme") {
          const nextTheme = (event as Record<string, unknown>).theme as string;
          if (nextTheme === "light" || nextTheme === "dark" || nextTheme === "circadian") {
            setTheme(nextTheme);
          }
        } else if (event.action === "open_bist") {
          setIsBistOpen(true);
        } else if (event.action === "open_study") {
          setIsStudyOpen(true);
        } else if (event.action === "open_voice_debug") {
          setIsVoiceDebugOpen(true);
        } else if (event.action === "toggle_mic") {
          const status = audioService.getCaptureStatus();
          if (status.suspended || status.needsUserGesture) {
            void audioService.resumeAudioContext();
          } else if (audioService.getIsCapturing()) {
            audioService.stopMicrophoneCapture();
          } else {
            void audioService.startMicrophoneCapture();
          }
        } else if (
          event.action === "watchdog_ack" ||
          event.action === "critical_override_confirmed"
        ) {
          acknowledgeWatchdog();
        }
      }
    });

    return () => {
      unsubTelemetry();
      unsubVisionStatus();
      unsubCaptureState();
      unsubCaptureStatus();
      unsubAudio();
    };
  }, []);

  // Hotkey Listener (Keys 1-5 for instant view switching)
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      // Ignore if user is currently typing inside an input or textarea
      const target = e.target as HTMLElement;
      if (
        target.tagName === "INPUT" ||
        target.tagName === "TEXTAREA" ||
        target.isContentEditable
      ) {
        return;
      }

      if (e.key === "1") {
        e.preventDefault();
        setActiveTab("overview");
      } else if (e.key === "2") {
        e.preventDefault();
        setActiveTab("cardio");
      } else if (e.key === "3") {
        e.preventDefault();
        setActiveTab("neuro");
      } else if (e.key === "4") {
        e.preventDefault();
        setActiveTab("cabin");
      } else if (e.key === "5") {
        e.preventDefault();
        setActiveTab("medical");
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, []);

  // Watchdog handlers
  const handleWatchdogAck = async () => {
    await acknowledgeWatchdog();
    telemetrySocketService.sendWatchdogAck();
  };

  const handleWatchdogReset = async () => {
    await acknowledgeWatchdog();
    telemetrySocketService.sendWatchdogAck();
  };

  const handleToggleMic = async () => {
    const status = audioService.getCaptureStatus();
    if (status.suspended || status.needsUserGesture) {
      await audioService.resumeAudioContext();
      return;
    }
    if (!audioService.getIsCapturing()) {
      await audioService.startMicrophoneCapture();
    } else {
      audioService.stopMicrophoneCapture();
    }
  };

  const handleResumeAudio = async () => {
    await audioService.resumeAudioContext();
  };

  const handleToggleCamera = async () => {
    if (visionPipeline.getStatus().active) {
      visionPipeline.stopCamera();
    } else {
      await visionPipeline.startCamera();
    }
  };

  const handleRetryCamera = async () => {
    await visionPipeline.startCamera();
  };

  const handlePauseAlarmAudio = async () => {
    try {
      await pauseAlarmAudio(120.0);
    } catch {}
  };

  return (
    <div className="min-h-screen bg-space-950 text-space-100 flex flex-col font-sans transition-colors duration-300">
      {/* Shell Header */}
      <Header
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        theme={theme}
        onSetTheme={setTheme}
        onOpenBist={() => setIsBistOpen(true)}
        alarms={telemetry?.alarms}
        onPauseAlarmAudio={handlePauseAlarmAudio}
        onOpenStudy={() => setIsStudyOpen(true)}
        onOpenVoiceDebug={() => setIsVoiceDebugOpen(true)}
        isVoiceSpeaking={voiceDebugState.is_speaking}
        isVoskReady={voiceDebugState.vosk_ready}
        isMicCapturing={isMicCapturing}
        onToggleMic={handleToggleMic}
        auditHash={telemetry?.security?.audit_hash}
        isCameraActive={visionStatus.active}
        cameraPermissionDenied={visionStatus.permissionDenied}
        cameraError={visionStatus.error}
        onToggleCamera={handleToggleCamera}
        onRetryCamera={handleRetryCamera}
        micPermissionDenied={audioStatus.permissionDenied}
        isAudioSuspended={audioStatus.suspended || audioStatus.needsUserGesture}
        micError={audioStatus.error}
        onResumeAudio={handleResumeAudio}
      />

      {/* Global Watchdog Banner */}
      {telemetry?.watchdog && (
        <WatchdogBanner
          watchdog={telemetry.watchdog}
          onAcknowledge={handleWatchdogAck}
          onReset={handleWatchdogReset}
        />
      )}

      {/* Main Tab Content */}
      <main className="flex-1 p-4 lg:p-6 max-w-7xl w-full mx-auto">
        {activeTab === "overview" && (
          <OverviewTab telemetry={telemetry} onNavigateTab={setActiveTab} />
        )}
        {activeTab === "cardio" && <CardioTab telemetry={telemetry} />}
        {activeTab === "neuro" && <NeuroTab telemetry={telemetry} />}
        {activeTab === "cabin" && <CabinTab telemetry={telemetry} />}
        {activeTab === "medical" && <MedicalTab />}
        {activeTab === "live" && (
          <LiveTab telemetry={telemetry} onNavigateTab={setActiveTab} />
        )}
        {activeTab === "logs" && <LogsTab />}
        {activeTab === "mission" && (
          <DemoTab onSimulateWatchdogSuccess={() => {}} />
        )}
        {activeTab === "support" && <SupportTab telemetry={telemetry} />}
      </main>

      {/* Built-In Self-Test & Cryptographic Ledger Modal */}
      <BistModal
        isOpen={isBistOpen}
        onClose={() => setIsBistOpen(false)}
        auditHash={telemetry?.security?.audit_hash}
        auditCount={telemetry?.security?.entry_count}
      />

      {/* Astronaut Hands-Free Navigation Study Modal */}
      <HandsFreeStudyModal
        isOpen={isStudyOpen}
        onClose={() => setIsStudyOpen(false)}
      />

      {/* Voice Debug HUD Drawer */}
      <VoiceDebugDrawer
        isOpen={isVoiceDebugOpen}
        onClose={() => setIsVoiceDebugOpen(false)}
        debugState={voiceDebugState}
        isCapturing={isMicCapturing}
        onToggleMic={handleToggleMic}
      />

      {/* Global Cabin Audio Autoplay */}
      <CabinAudioPlayer />
    </div>
  );
};

export default App;
