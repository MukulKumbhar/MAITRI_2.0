import React from "react";

export interface VisionReticleProps {
  box?: [number, number, number, number]; // [ymin, xmin, ymax, xmax] normalized (0-1)
  emotion?: string;
  confidence?: number;
  color?: string;
  className?: string;
}

export const VisionReticle: React.FC<VisionReticleProps> = ({
  box,
  emotion = "NEUTRAL",
  confidence = 0.95,
  color = "#2ecc71",
  className = "",
}) => {
  if (!box) return null;

  const [ymin, xmin, ymax, xmax] = box;
  const top = `${ymin * 100}%`;
  const left = `${xmin * 100}%`;
  const width = `${(xmax - xmin) * 100}%`;
  const height = `${(ymax - ymin) * 100}%`;

  return (
    <div
      className={`absolute pointer-events-none transition-all duration-75 ${className}`}
      style={{ top, left, width, height }}
    >
      {/* 4 Corner brackets */}
      {/* Top Left */}
      <div
        className="absolute top-0 left-0 w-4 h-4 border-t-2 border-l-2"
        style={{ borderColor: color }}
      />
      {/* Top Right */}
      <div
        className="absolute top-0 right-0 w-4 h-4 border-t-2 border-r-2"
        style={{ borderColor: color }}
      />
      {/* Bottom Left */}
      <div
        className="absolute bottom-0 left-0 w-4 h-4 border-b-2 border-l-2"
        style={{ borderColor: color }}
      />
      {/* Bottom Right */}
      <div
        className="absolute bottom-0 right-0 w-4 h-4 border-b-2 border-r-2"
        style={{ borderColor: color }}
      />

      {/* Floating Tag */}
      <div
        className="absolute -top-6 left-0 px-1.5 py-0.5 rounded text-[10px] font-mono font-bold uppercase tracking-wider text-space-950 flex items-center gap-1 shadow-sm"
        style={{ backgroundColor: color }}
      >
        <span>{emotion}</span>
        <span>{Math.round(confidence * 100)}%</span>
      </div>
    </div>
  );
};

export default VisionReticle;
