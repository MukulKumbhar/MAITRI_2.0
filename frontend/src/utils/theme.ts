import { useEffect, useState } from "react";
import { ThemeMode } from "../types";

export interface ThemePalette {
  // Chart.js
  gridColor: string;
  tickColor: string;
  legendColor: string;
  tooltipBg: string;
  tooltipBorder: string;
  tooltipTitle: string;
  tooltipBody: string;

  // Lead-II ECG Canvas (CardioTab)
  ecgBg: string;
  ecgMinorGrid: string;
  ecgMajorGrid: string;
  ecgNominal: string;
  ecgTachy: string;
  ecgBrady: string;
  ecgShadowBlur: number;

  // Law 2014 SVG (CabinTab)
  axisStroke: string;
  labelFill: string;
  curveStroke: string;
  nominalLine: string;
  hazardLine: string;
  pointFill: string;
  pointStroke: string;

  // Overview 5-System Radar SVG & Legend
  radarGuideStroke: string;
  radarPolyFill: string;
  radarPolyStroke: string;
  radarVertexStroke: string;
  radarLabelFill: string;
  radarSeriesColors: [string, string, string, string, string];

  // 7-Class Emotion Colors
  emotionColors: Record<string, string>;
}

const DARK_PALETTE: ThemePalette = {
  gridColor: "rgba(30, 43, 66, 0.45)",
  tickColor: "#64748b",
  legendColor: "#94a3b8",
  tooltipBg: "#0e1420",
  tooltipBorder: "#1e2b42",
  tooltipTitle: "#f1f5f9",
  tooltipBody: "#cbd5e1",

  ecgBg: "#070c14",
  ecgMinorGrid: "rgba(14, 30, 48, 0.7)",
  ecgMajorGrid: "rgba(0, 229, 255, 0.08)",
  ecgNominal: "#00e5ff",
  ecgTachy: "#f87171",
  ecgBrady: "#facc15",
  ecgShadowBlur: 8,

  axisStroke: "#1e2b42",
  labelFill: "#64748b",
  curveStroke: "#f59e0b",
  nominalLine: "rgba(46, 204, 113, 0.45)",
  hazardLine: "rgba(231, 76, 60, 0.45)",
  pointFill: "#ef4444",
  pointStroke: "#ffffff",

  radarGuideStroke: "#1e2b42",
  radarPolyFill: "rgba(0, 229, 255, 0.22)",
  radarPolyStroke: "#00e5ff",
  radarVertexStroke: "#05070a",
  radarLabelFill: "#94a3b8",
  radarSeriesColors: ["#00e5ff", "#d500f9", "#ffd600", "#2ecc71", "#2979ff"],

  emotionColors: {
    happy: "#ffd600",
    neutral: "#94a3b8",
    surprise: "#00e5ff",
    sad: "#2979ff",
    fear: "#d500f9",
    angry: "#e74c3c",
    disgust: "#2ecc71",
  },
};

const LIGHT_PALETTE: ThemePalette = {
  gridColor: "rgba(148, 163, 184, 0.35)",
  tickColor: "#475569",
  legendColor: "#334155",
  tooltipBg: "#ffffff",
  tooltipBorder: "#cbd5e1",
  tooltipTitle: "#0f172a",
  tooltipBody: "#334155",

  ecgBg: "#f8fafc",
  ecgMinorGrid: "rgba(203, 213, 225, 0.65)",
  ecgMajorGrid: "rgba(2, 132, 199, 0.16)",
  ecgNominal: "#0284c7",
  ecgTachy: "#dc2626",
  ecgBrady: "#d97706",
  ecgShadowBlur: 0,

  axisStroke: "#cbd5e1",
  labelFill: "#475569",
  curveStroke: "#d97706",
  nominalLine: "rgba(22, 163, 74, 0.55)",
  hazardLine: "rgba(220, 38, 38, 0.55)",
  pointFill: "#dc2626",
  pointStroke: "#ffffff",

  radarGuideStroke: "#cbd5e1",
  radarPolyFill: "rgba(2, 132, 199, 0.18)",
  radarPolyStroke: "#0284c7",
  radarVertexStroke: "#ffffff",
  radarLabelFill: "#334155",
  radarSeriesColors: ["#0284c7", "#9333ea", "#b45309", "#16a34a", "#1d4ed8"],

  emotionColors: {
    happy: "#ca8a04",
    neutral: "#475569",
    surprise: "#0284c7",
    sad: "#2563eb",
    fear: "#9333ea",
    angry: "#dc2626",
    disgust: "#16a34a",
  },
};

const CIRCADIAN_PALETTE: ThemePalette = {
  gridColor: "rgba(127, 29, 29, 0.45)",
  tickColor: "#fca5a5",
  legendColor: "#fecaca",
  tooltipBg: "#1a0808",
  tooltipBorder: "#7f1d1d",
  tooltipTitle: "#fee2e2",
  tooltipBody: "#fecaca",

  ecgBg: "#080202",
  ecgMinorGrid: "rgba(69, 26, 26, 0.6)",
  ecgMajorGrid: "rgba(245, 158, 11, 0.14)",
  ecgNominal: "#f59e0b",
  ecgTachy: "#ef4444",
  ecgBrady: "#fbbf24",
  ecgShadowBlur: 6,

  axisStroke: "#451a1a",
  labelFill: "#fca5a5",
  curveStroke: "#f59e0b",
  nominalLine: "rgba(245, 158, 11, 0.45)",
  hazardLine: "rgba(239, 68, 68, 0.55)",
  pointFill: "#ef4444",
  pointStroke: "#fee2e2",

  radarGuideStroke: "#451a1a",
  radarPolyFill: "rgba(245, 158, 11, 0.22)",
  radarPolyStroke: "#f59e0b",
  radarVertexStroke: "#080202",
  radarLabelFill: "#fecaca",
  radarSeriesColors: ["#f59e0b", "#fb7185", "#fbbf24", "#f97316", "#f87171"],

  emotionColors: {
    happy: "#fbbf24",
    neutral: "#fca5a5",
    surprise: "#f59e0b",
    sad: "#fb7185",
    fear: "#f43f5e",
    angry: "#ef4444",
    disgust: "#fb923c",
  },
};

export function readActiveTheme(): ThemeMode {
  if (typeof document === "undefined") {
    return "dark";
  }
  const classList = document.documentElement.classList;
  if (classList.contains("theme-light")) {
    return "light";
  }
  if (classList.contains("night-circadian")) {
    return "circadian";
  }
  return "dark";
}

export function useActiveTheme(): ThemeMode {
  const [theme, setTheme] = useState<ThemeMode>(readActiveTheme);

  useEffect(() => {
    setTheme(readActiveTheme());
    if (typeof document === "undefined" || typeof MutationObserver === "undefined") {
      return;
    }

    const observer = new MutationObserver(() => {
      setTheme((prev) => {
        const next = readActiveTheme();
        return prev === next ? prev : next;
      });
    });

    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["class"],
    });

    return () => observer.disconnect();
  }, []);

  return theme;
}

export function getThemePalette(theme: ThemeMode): ThemePalette {
  if (theme === "light") return LIGHT_PALETTE;
  if (theme === "circadian") return CIRCADIAN_PALETTE;
  return DARK_PALETTE;
}
