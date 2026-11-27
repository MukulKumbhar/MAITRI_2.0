import React from "react";
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend,
  Filler,
} from "chart.js";
import { Line } from "react-chartjs-2";
import { getThemePalette, useActiveTheme } from "../../utils/theme";

ChartJS.register(
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend,
  Filler
);

export interface TelemetryChartProps {
  labels: string[];
  data: number[];
  label?: string;
  color?: string;
  height?: number;
  min?: number;
  max?: number;
  unit?: string;
  fill?: boolean;
  className?: string;
}

export const TelemetryChart: React.FC<TelemetryChartProps> = ({
  labels,
  data,
  label = "Telemetry",
  color = "#06b6d4",
  height = 160,
  min,
  max,
  unit = "",
  fill = true,
  className = "",
}) => {
  const theme = useActiveTheme();
  const palette = getThemePalette(theme);

  const chartData = {
    labels,
    datasets: [
      {
        label,
        data,
        borderColor: color,
        backgroundColor: fill ? `${color}20` : "transparent",
        borderWidth: 2,
        pointRadius: 0,
        pointHoverRadius: 4,
        tension: 0.35,
        fill,
      },
    ],
  };

  const options: any = {
    responsive: true,
    maintainAspectRatio: false,
    animation: false,
    plugins: {
      legend: {
        display: false,
      },
      tooltip: {
        backgroundColor: palette.tooltipBg,
        borderColor: palette.tooltipBorder,
        borderWidth: 1,
        titleColor: palette.tooltipTitle,
        bodyColor: palette.tooltipBody,
        titleFont: { family: "JetBrains Mono", size: 11 },
        bodyFont: { family: "JetBrains Mono", size: 12 },
        callbacks: {
          label: (context: any) => ` ${context.parsed.y} ${unit}`.trim(),
        },
      },
    },
    scales: {
      x: {
        display: true,
        grid: { color: palette.gridColor },
        ticks: {
          color: palette.tickColor,
          font: { family: "JetBrains Mono", size: 9 },
          maxTicksLimit: 6,
        },
      },
      y: {
        display: true,
        min,
        max,
        grid: { color: palette.gridColor },
        ticks: {
          color: palette.tickColor,
          font: { family: "JetBrains Mono", size: 9 },
          maxTicksLimit: 5,
        },
      },
    },
  };

  return (
    <div className={`w-full ${className}`} style={{ height }}>
      <Line data={chartData} options={options} />
    </div>
  );
};

export default TelemetryChart;
