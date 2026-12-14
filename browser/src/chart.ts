/**
 * Minimal zero-dependency SVG chart for forecasts (history + median + q10/q90 band)
 * and retrospective anomaly detection (observed + expected + band + flagged spikes).
 */

import type { ChartData } from "./sqlOrchestrator";

const PALETTE = [
  { line: "#38bdf8", forecast: "#fbbf24", band: "rgba(251, 191, 36, 0.22)" },
  { line: "#a78bfa", forecast: "#34d399", band: "rgba(52, 211, 153, 0.22)" },
  { line: "#f472b6", forecast: "#fb7185", band: "rgba(251, 113, 133, 0.22)" },
];

export function renderChartSvg(data: ChartData): string {
  const W = 780;
  const H = 260;
  const padL = 54;
  const padR = 18;
  const padT = 22;
  const padB = 30;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const allY: number[] = [];
  for (const s of data.history) for (const v of s) if (Number.isFinite(v)) allY.push(v);

  let totalSteps = data.history[0]?.length ?? 1;
  if (data.forecast) {
    totalSteps += data.forecast[0]?.length ?? 0;
    for (const ch of data.forecast) {
      for (const p of ch) {
        allY.push(p.expected, p.lower_bound, p.upper_bound);
      }
    }
  }
  if (data.anomalies) {
    for (const a of data.anomalies) {
      if (a.expected !== null) allY.push(a.expected);
      if (a.lower_bound !== null) allY.push(a.lower_bound);
      if (a.upper_bound !== null) allY.push(a.upper_bound);
    }
  }

  let yMin = Math.min(...allY);
  let yMax = Math.max(...allY);
  if (yMin === yMax) {
    yMin -= 1;
    yMax += 1;
  }
  const yPad = (yMax - yMin) * 0.08;
  yMin -= yPad;
  yMax += yPad;

  const xOf = (t: number) => padL + (t / Math.max(totalSteps - 1, 1)) * plotW;
  const yOf = (y: number) => padT + (1 - (y - yMin) / (yMax - yMin)) * plotH;

  const parts: string[] = [];
  parts.push(`<svg viewBox="0 0 ${W} ${H}" class="ts-svg" xmlns="http://www.w3.org/2000/svg">`);

  // Horizontal grid + Y labels
  for (let i = 0; i <= 4; i++) {
    const frac = i / 4;
    const val = yMax - frac * (yMax - yMin);
    const y = padT + frac * plotH;
    parts.push(`<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#263043" stroke-width="1" />`);
    parts.push(`<text x="${padL - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="#94a3b8" font-size="11">${val.toFixed(1)}</text>`);
  }

  // X ticks
  const tickCount = 6;
  for (let i = 0; i <= tickCount; i++) {
    const step = Math.round((i / tickCount) * (totalSteps - 1));
    const x = xOf(step);
    parts.push(`<text x="${x.toFixed(1)}" y="${H - 8}" text-anchor="middle" fill="#94a3b8" font-size="11">${step}</text>`);
  }

  if (data.kind === "anomalies" && data.anomalies) {
    const hist = data.history[0];
    const anoms = data.anomalies;

    // Scored interval polygon (contiguous segments)
    const upperPts: string[] = [];
    const lowerPts: string[] = [];
    const expPts: string[] = [];
    for (let t = 0; t < anoms.length; t++) {
      const a = anoms[t];
      if (a.expected !== null && a.lower_bound !== null && a.upper_bound !== null) {
        upperPts.push(`${xOf(t).toFixed(1)},${yOf(a.upper_bound).toFixed(1)}`);
        lowerPts.unshift(`${xOf(t).toFixed(1)},${yOf(a.lower_bound).toFixed(1)}`);
        expPts.push(`${xOf(t).toFixed(1)},${yOf(a.expected).toFixed(1)}`);
      }
    }
    if (upperPts.length > 1) {
      parts.push(`<polygon points="${[...upperPts, ...lowerPts].join(" ")}" fill="rgba(56, 189, 248, 0.18)" />`);
      parts.push(`<polyline points="${expPts.join(" ")}" fill="none" stroke="#38bdf8" stroke-width="1.8" stroke-dasharray="4 3" />`);
    }

    // Observed series
    const obsPts = hist.map((v, t) => `${xOf(t).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
    parts.push(`<polyline points="${obsPts}" fill="none" stroke="#e2e8f0" stroke-width="1.8" />`);

    // Highlight flagged anomalies
    for (let t = 0; t < anoms.length; t++) {
      if (anoms[t].is_anomaly === 1) {
        parts.push(
          `<circle cx="${xOf(t).toFixed(1)}" cy="${yOf(hist[t]).toFixed(1)}" r="5" fill="#f43f5e" stroke="#fff" stroke-width="1.5"><title>Step ${t}: observed=${hist[t].toFixed(2)}, score=${anoms[t].anomaly_score?.toFixed(2)}</title></circle>`,
        );
      }
    }
  } else if (data.forecast) {
    const histLen = data.history[0].length;
    // Forecast horizon divider
    const splitX = xOf(histLen - 1);
    parts.push(`<line x1="${splitX.toFixed(1)}" y1="${padT}" x2="${splitX.toFixed(1)}" y2="${H - padB}" stroke="#475569" stroke-dasharray="3 3" />`);

    data.history.forEach((series, c) => {
      const style = PALETTE[c % PALETTE.length];
      const fc = data.forecast![c];
      const histPts = series.map((v, t) => `${xOf(t).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
      parts.push(`<polyline points="${histPts}" fill="none" stroke="${style.line}" stroke-width="2" />`);

      // q10-q90 band
      const up = fc.map((p, i) => `${xOf(histLen + i).toFixed(1)},${yOf(p.upper_bound).toFixed(1)}`);
      const lo = fc.map((p, i) => `${xOf(histLen + i).toFixed(1)},${yOf(p.lower_bound).toFixed(1)}`).reverse();
      if (fc.length === 1) {
        const x = xOf(histLen);
        parts.push(`<line x1="${x.toFixed(1)}" y1="${yOf(fc[0].lower_bound).toFixed(1)}" x2="${x.toFixed(1)}" y2="${yOf(fc[0].upper_bound).toFixed(1)}" stroke="${style.forecast}" stroke-width="6" opacity="0.35" />`);
      } else {
        parts.push(`<polygon points="${[...up, ...lo].join(" ")}" fill="${style.band}" />`);
      }

      // Bridge last history point -> forecast median
      const fcPts = [
        `${xOf(histLen - 1).toFixed(1)},${yOf(series[histLen - 1]).toFixed(1)}`,
        ...fc.map((p, i) => `${xOf(histLen + i).toFixed(1)},${yOf(p.expected).toFixed(1)}`),
      ].join(" ");
      parts.push(`<polyline points="${fcPts}" fill="none" stroke="${style.forecast}" stroke-width="2.2" />`);
    });
  }

  parts.push("</svg>");
  return parts.join("");
}
