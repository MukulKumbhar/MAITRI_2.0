import React, { useEffect, useRef } from "react";

export interface SpaceBackgroundProps {
  starCount?: number;
  speed?: number;
  className?: string;
}

interface Star {
  x: number;
  y: number;
  size: number;
  baseAlpha: number;
  alpha: number;
  twinkleSpeed: number;
  dx: number;
  dy: number;
}

export const SpaceBackground: React.FC<SpaceBackgroundProps> = ({
  starCount = 120,
  speed = 0.2,
  className = "",
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
    let animId: number | null = null;
    let width = (canvas.width = window.innerWidth);
    let height = (canvas.height = window.innerHeight);

    // Initialize stars
    const stars: Star[] = Array.from({ length: starCount }, () => ({
      x: Math.random() * width,
      y: Math.random() * height,
      size: Math.random() * 1.5 + 0.5,
      baseAlpha: Math.random() * 0.6 + 0.2,
      alpha: Math.random() * 0.6 + 0.2,
      twinkleSpeed: (Math.random() * 0.02 + 0.005) * (Math.random() > 0.5 ? 1 : -1),
      dx: (Math.random() - 0.5) * speed * 0.3,
      dy: speed * (Math.random() * 0.5 + 0.5),
    }));

    const drawFrame = (advance: boolean) => {
      ctx.clearRect(0, 0, width, height);

      for (const star of stars) {
        if (advance) {
          star.y += star.dy;
          star.x += star.dx;

          if (star.y > height) {
            star.y = 0;
            star.x = Math.random() * width;
          }
          if (star.x > width) star.x = 0;
          if (star.x < 0) star.x = width;

          star.alpha += star.twinkleSpeed;
          if (star.alpha > 0.85 || star.alpha < 0.15) {
            star.twinkleSpeed = -star.twinkleSpeed;
          }
        }

        ctx.fillStyle = `rgba(148, 163, 184, ${Math.max(0.1, star.alpha)})`;
        ctx.beginPath();
        ctx.arc(star.x, star.y, star.size, 0, Math.PI * 2);
        ctx.fill();
      }
    };

    const stopLoop = () => {
      if (animId !== null) {
        cancelAnimationFrame(animId);
        animId = null;
      }
    };

    const render = () => {
      if (document.hidden || motionQuery.matches) {
        animId = null;
        return;
      }
      drawFrame(true);
      animId = requestAnimationFrame(render);
    };

    const startLoop = () => {
      if (animId === null && !document.hidden && !motionQuery.matches) {
        animId = requestAnimationFrame(render);
      }
    };

    const handleResize = () => {
      if (!canvas) return;
      width = canvas.width = window.innerWidth;
      height = canvas.height = window.innerHeight;
      if (motionQuery.matches) {
        drawFrame(false);
      }
    };

    const handleVisibility = () => {
      if (document.hidden) {
        stopLoop();
      } else if (motionQuery.matches) {
        drawFrame(false);
      } else {
        startLoop();
      }
    };

    const handleMotionChange = () => {
      if (motionQuery.matches) {
        stopLoop();
        drawFrame(false);
      } else if (!document.hidden) {
        startLoop();
      }
    };

    window.addEventListener("resize", handleResize);
    document.addEventListener("visibilitychange", handleVisibility);
    motionQuery.addEventListener("change", handleMotionChange);

    if (motionQuery.matches) {
      drawFrame(false);
    } else if (!document.hidden) {
      startLoop();
    }

    return () => {
      stopLoop();
      window.removeEventListener("resize", handleResize);
      document.removeEventListener("visibilitychange", handleVisibility);
      motionQuery.removeEventListener("change", handleMotionChange);
    };
  }, [starCount, speed]);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className={`fixed inset-0 pointer-events-none z-0 opacity-40 ${className}`}
    />
  );
};

export default SpaceBackground;
