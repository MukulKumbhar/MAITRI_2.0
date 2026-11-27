import React from "react";

export const Chart = {
  register: () => {},
};
export const CategoryScale = {};
export const LinearScale = {};
export const PointElement = {};
export const LineElement = {};
export const BarElement = {};
export const ArcElement = {};
export const RadialLinearScale = {};
export const Filler = {};
export const Tooltip = {};
export const Legend = {};
export const Title = {};

const DummyChart: React.FC<any> = () =>
  React.createElement("div", { "data-mock-chart": "true" });

export const Line = DummyChart;
export const Bar = DummyChart;
export const Doughnut = DummyChart;
export const Pie = DummyChart;
export const Radar = DummyChart;
