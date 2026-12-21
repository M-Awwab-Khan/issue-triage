import { useState } from "react";
import { useWidth } from "./kit";

/** Learning-rate multiplier: linear warm-up for a fraction of the steps, then linear decay to 0. */
export default function ScheduleToy() {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [frac, setFrac] = useState(0.1);
  const total = 1000; // toy number of steps
  const warm = Math.round(total * frac);
  const f = (s: number) => (s < warm ? s / Math.max(1, warm) : Math.max(0, (total - s) / Math.max(1, total - warm)));
  const h = 180, l = 40, r = 12, t = 12, b = 28;
  const pw = Math.max(80, width - l - r), ph = h - t - b;
  const X = (s: number) => l + (s / total) * pw;
  const Y = (v: number) => t + ph - v * ph;
  const pts = Array.from({ length: 101 }, (_, i) => (i / 100) * total);
  const d = pts.map((s, i) => `${i ? "L" : "M"}${X(s)},${Y(f(s))}`).join(" ");
  return (
    <figure className="chart">
      <div className="chart-head">
        <div>
          <div className="chart-title">Warm-up then linear decay (learning-rate multiplier)</div>
          <div className="chart-sub">Toy run of 1,000 steps. The project used 10% warm-up. Peak = the base rate (3e-5 encoder, 1e-3 heads).</div>
        </div>
      </div>
      <label className="sch-ctl"><span className="mono small">warm-up = {(frac * 100).toFixed(0)}%</span>
        <input type="range" min={0} max={0.5} step={0.01} value={frac} onChange={(e) => setFrac(Number(e.target.value))} aria-label="Warm-up fraction" />
      </label>
      <div ref={ref} className="chart-body">
        <svg width="100%" viewBox={`0 0 ${width} ${h}`} style={{ height: "auto" }} role="img" aria-label="Learning rate schedule">
          {[0, 0.5, 1].map((v) => (
            <g key={v}><line x1={l} x2={l + pw} y1={Y(v)} y2={Y(v)} stroke="var(--grid)" /><text x={l - 6} y={Y(v) + 4} textAnchor="end" className="axis">{v}×</text></g>
          ))}
          <line x1={X(warm)} x2={X(warm)} y1={t} y2={t + ph} stroke="var(--accent)" strokeDasharray="4 3" />
          <path d={d} fill="none" stroke="var(--s1)" strokeWidth={2} />
          <text x={l} y={h - 8} className="axis">step 0</text>
          <text x={l + pw} y={h - 8} textAnchor="end" className="axis">step {total}</text>
        </svg>
      </div>
      <style>{`.sch-ctl{display:flex;gap:.8rem;align-items:center;margin:.5rem 0}.sch-ctl input{flex:1;accent-color:var(--accent)}`}</style>
    </figure>
  );
}
