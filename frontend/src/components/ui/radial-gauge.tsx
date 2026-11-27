import React from "react";

export interface RadialGaugeProps {
  value: number; // 0 to 100 or min to max
  min?: number;
  max?: number;
  size?: number;
  strokeWidth?: number;
  label?: string;
  unit?: string;
  color?: string;
  statusLevel?: "nominal" | "mild" | "elevated" | "critical";
  className?: string;
}

export const RadialGauge: React.FC<RadialGaugeProps> = ({
  value,
  min = 0,
  max = 100,
  size = 120,
  strokeWidth = 10,
  label = "",
  unit = "%",
  color,
  statusLevel = "nominal",
  className = "",
}) => {
  const radius = (size - strokeWidth) / 2;
  const circumference = 2 * Math.PI * radius;
  // Arc spans 260 degrees (leaving gap at bottom)
  const arcLength = circumference * 0.72;
  const clamped = Math.max(min, Math.min(max, value));
  const ratio = (clamped - min) / (max - min);
  const strokeDashoffset = arcLength * (1 - ratio);

  const statusColors = {
    nominal: "#2ecc71",
    mild: "#f1c40f",
    elevated: "#e67e22",
    critical: "#e74c3c",
  };

  const activeColor = color || statusColors[statusLevel];

  return (
    <div className={`relative flex flex-col items-center justify-center ${className}`}>
      <svg width={size} height={size} className="transform -rotate-90">
        {/* Background track */}
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke="currentColor"
          className="text-space-800"
          strokeWidth={strokeWidth}
          strokeDasharray={`${arcLength} ${circumference}`}
          strokeLinecap="round"
        />
        {/* Active gauge progress */}
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke={activeColor}
          strokeWidth={strokeWidth}
          strokeDasharray={`${arcLength} ${circumference}`}
          strokeDashoffset={strokeDashoffset}
          strokeLinecap="round"
          className="transition-all duration-500 ease-out"
        />
      </svg>
      {/* Center readout */}
      <div className="absolute inset-0 flex flex-col items-center justify-center text-center pointer-events-none">
        <span className="font-mono text-xl font-bold text-space-100 tabular-nums">
          {Math.round(clamped)}
          <span className="text-xs text-space-400 font-sans ml-0.5">{unit}</span>
        </span>
        {label && (
          <span className="text-[10px] uppercase font-mono tracking-wider text-space-400 mt-0.5">
            {label}
          </span>
        )}
      </div>
    </div>
  );
};

export default RadialGauge;
