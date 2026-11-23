import type { Shape } from "./api";

export const SHAPES: Shape[] = ["pyramid", "column", "diamond", "contract_hollow"];

export const SHAPE_NAME: Record<Shape, string> = {
  pyramid: "Pyramid",
  column: "Column",
  diamond: "Diamond",
  contract_hollow: "Contract-hollow",
};

export const SHAPE_HINT: Record<Shape, string> = {
  pyramid: "wide base of production workers",
  column: "balanced layers",
  diamond: "thicker supervisory, technical and support middle",
  contract_hollow: "base made up largely of contract workers",
};

// Okabe-Ito colours: distinguishable with colour-vision deficiency, in light and dark themes
export const SHAPE_COLOR: Record<Shape, string> = {
  pyramid: "#E69F00",
  column: "#56B4E9",
  diamond: "#009E73",
  contract_hollow: "#CC79A7",
};

/** log difference -> percentage change */
export const logPct = (x: number | null | undefined) => (x == null ? null : (Math.exp(x) - 1) * 100);

export const pct = (x: number | null | undefined, digits = 0) =>
  x == null || !Number.isFinite(x) ? "–" : `${(x * 100).toFixed(digits)}%`;

export const signedPct = (p: number | null | undefined, digits = 1) =>
  p == null || !Number.isFinite(p) ? "–" : `${p > 0 ? "+" : p < 0 ? "−" : ""}${Math.abs(p).toFixed(digits)}%`;

export const lakh = (x: number | null | undefined) => (x == null ? "–" : `₹${x.toFixed(2)} lakh`);

export const fy = (y: number) => `${y}-${String((y + 1) % 100).padStart(2, "0")}`;

export function adviceText(a: string | null | undefined): { label: string; tone: "move" | "stay" | "none"; target?: Shape } {
  if (!a) return { label: "No advice yet", tone: "none" };
  if (a.startsWith("MOVE_TO:")) {
    const t = a.split(":")[1] as Shape;
    return { label: `Move toward ${SHAPE_NAME[t]}`, tone: "move", target: t };
  }
  return { label: "Stay", tone: "stay" };
}
