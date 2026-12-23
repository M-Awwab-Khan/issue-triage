import { useState } from "react";
import { ChartFrame, col, useWidth } from "./kit";

// Toy example: a reference histogram over 5 bins (equal shares, as reference-quantile bins give)
// and a current window whose mass is pushed toward the higher bins by a slider. PSI is computed
// exactly as in src/triage/monitor/drift.py: sum over bins of (c - r) * ln(c / r).
const REF = [0.2, 0.2, 0.2, 0.2, 0.2];
const EPS = 1e-4;

function current(shift: number): number[] {
  // tilt the shares linearly toward the last bin, then renormalise
  const raw = REF.map((r, i) => Math.max(EPS, r * (1 + shift * (i - 2))));
  const s = raw.reduce((a, b) => a + b, 0);
  return raw.map((v) => v / s);
}

const psi = (r: number[], c: number[]) => r.reduce((acc, ri, i) => acc + (c[i] - ri) * Math.log(c[i] / ri), 0);

export default function PsiCalc() {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [shift, setShift] = useState(0.3);
  const cur = current(shift);
  const value = psi(REF, cur);
  const verdict = value >= 0.2 ? "flagged (≥ 0.2, this project's per-feature bar)" : value >= 0.1 ? "moderate shift" : "stable";
  const h = 170, top = 10, bottom = 26, left = 30;
  const pw = Math.max(120, width - left - 10), ph = h - top - bottom;
  const band = pw / REF.length, bw = Math.min(22, band * 0.3);
  const max = 0.5;
  const Y = (v: number) => top + ph - (Math.min(v, max) / max) * ph;

  return (
    <ChartFrame
      title="PSI calculator (toy example)"
      subtitle="Reference: 5 bins with 20% each. Drag to move the current window's mass toward the higher bins."
      legend={[{ label: "reference share", color: "base" }, { label: "current share", color: "s1" }]}
      table={{ columns: ["Bin", "Reference", "Current", "(c − r)·ln(c/r)"], rows: REF.map((r, i) => [String(i + 1), r.toFixed(3), cur[i].toFixed(3), ((cur[i] - r) * Math.log(cur[i] / r)).toFixed(4)]) }}
      note="Toy numbers only. In the project each numeric feature uses 10 reference-decile bins and a feature counts as drifted at PSI ≥ 0.2."
    >
      <div ref={ref} className="chart-body">
        <label className="small" style={{ display: "flex", gap: "0.6rem", alignItems: "center", marginBottom: "0.4rem" }}>
          <span className="mono">shift = {shift.toFixed(2)}</span>
          <input type="range" min={0} max={0.45} step={0.01} value={shift} onChange={(e) => setShift(Number(e.target.value))} style={{ flex: 1, accentColor: "var(--accent)" }} aria-label="Shift of the current window" />
        </label>
        <svg width="100%" viewBox={`0 0 ${width} ${h}`} style={{ height: "auto" }} role="img" aria-label="Reference and current shares per bin">
          {[0, 0.25, 0.5].map((t) => (
            <g key={t}>
              <line x1={left} x2={left + pw} y1={Y(t)} y2={Y(t)} stroke="var(--grid)" />
              <text x={left - 6} y={Y(t) + 4} textAnchor="end" className="axis">{t}</text>
            </g>
          ))}
          {REF.map((r, i) => {
            const cx = left + band * i + band / 2;
            return (
              <g key={i}>
                <rect x={cx - bw - 1} y={Y(r)} width={bw} height={top + ph - Y(r)} rx={3} fill={col("base")} />
                <rect x={cx + 1} y={Y(cur[i])} width={bw} height={top + ph - Y(cur[i])} rx={3} fill={col("s1")} />
                <text x={cx} y={h - 8} textAnchor="middle" className="axis">bin {i + 1}</text>
              </g>
            );
          })}
        </svg>
        <p className="mono small" style={{ margin: "0.4rem 0 0" }}>
          PSI = {value.toFixed(3)} → {verdict}
        </p>
      </div>
    </ChartFrame>
  );
}
