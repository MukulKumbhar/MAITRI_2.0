import React from "react";

export interface GlassPanelProps extends React.HTMLAttributes<HTMLDivElement> {
  children: React.ReactNode;
  className?: string;
  glow?: "none" | "nominal" | "mild" | "elevated" | "critical";
  variant?: "default" | "elevated" | "flat";
}

export const GlassPanel: React.FC<GlassPanelProps> = ({
  children,
  className = "",
  glow = "none",
  variant = "default",
  ...props
}) => {
  const glowClasses = {
    none: "",
    nominal: "shadow-glow-nominal border-emerald-500/40",
    mild: "shadow-glow-mild border-amber-500/40",
    elevated: "shadow-glow-elevated border-orange-500/40",
    critical: "shadow-glow-critical border-red-500/50",
  }[glow];

  const variantClasses = {
    default: "bg-space-900/80 border-space-700/60 backdrop-blur-md",
    elevated: "bg-space-850/90 border-space-700 backdrop-blur-lg",
    flat: "bg-space-900 border-space-800",
  }[variant];

  return (
    <div
      className={`rounded-xl border shadow-glass-panel transition-all duration-300 ${variantClasses} ${glowClasses} ${className}`}
      {...props}
    >
      {children}
    </div>
  );
};

export default GlassPanel;
