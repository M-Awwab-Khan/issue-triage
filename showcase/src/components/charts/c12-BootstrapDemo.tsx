import { useMemo, useState } from "react";
import { ChartFrame, useWidth } from "./kit";

// Toy data: 12 "weeks", each with (correct, total) answers of a classifier. Made up.
const WEEKS: [number, number][] = [
  [18, 25], [22, 30], [15, 24], [30, 36], [12, 20], [25, 31],
  [19, 28], [27, 33], [14, 22], [21, 26], [16, 27], [24, 29],
];

function mulberry32(seed: number) {
  return () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Toy demo of a cluster (week) bootstrap: resample whole weeks, recompute accuracy, read the 2.5th and 97.5th percentiles. */
export default function BootstrapDemo() {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [seed, setSeed] = useState(42);
  const B = 1000;
  const { draws, last, lo, hi, point } = useMemo(() => {
    const rnd = mulberry32(seed);
    const draws: number[] = [];
    let last: number[] = [];
    for (let r = 0; r < B; r++) {
      let c = 0, t = 0; const pick: number[] = [];
      for (let i = 0; i < WEEKS.length; i++) { const j = Math.floor(rnd() * WEEKS.length); pick.push(j); c += WEEKS[j][0]; t += WEEKS[j][1]; }
      draws.push(c / t); if (r === B - 1) last = pick;
    }
    const s = [...draws].sort((a, b) => a - b);
    const c0 = WEEKS.reduce((a, w) => a + w[0], 0), t0 = WEEKS.reduce((a, w) => a + w[1], 0);
    return { draws, last, lo: s[Math.floor(0.025 * B)], hi: s[Math.ceil(0.975 * B) - 1], point: c0 / t0 };
  }, [seed]);
  const h = 190, left = 30, right = 16, top = 10, bottom = 34;
  const pw = Math.max(80, width - left - right), ph = h - top - bottom;
  const x0 = 0.6, x1 = 0.9, bins = 30;
  const counts = new Array(bins).fill(0);
  draws.forEach((d) => { const k = Math.floor(((d - x0) / (x1 - x0)) * bins); if (k >= 0 && k < bins) counts[k]++; });
  const cmax = Math.max(...counts);
  const X = (v: number) => left + ((v - x0) / (x1 - x0)) * pw;
  const bw = pw / bins;
  const tally = new Array(WEEKS.length).fill(0); last.forEach((j) => tally[j]++);
  return (
    <ChartFrame title="Toy demo: the week bootstrap" subtitle={`12 made-up weeks of predictions. Each resample draws 12 weeks with replacement and recomputes accuracy; ${B.toLocaleString("en-US")} resamples.`}>
      <div className="bs-weeks" aria-label="How often each week was drawn in the last resample">
        {WEEKS.map((w, i) => (
          <span key={i} className="bs-week" style={{ opacity: tally[i] ? 1 : 0.35 }} title={`week ${i + 1}: ${w[0]}/${w[1]} correct`}>
            W{i + 1}<b>×{tally[i]}</b>
          </span>
        ))}
      </div>
      <div ref={ref} className="chart-body">
        <svg width="100%" viewBox={`0 0 ${width} ${h}`} style={{ height: "auto" }} role="img" aria-label="Histogram of bootstrap accuracies">
          <rect x={X(lo)} y={top} width={X(hi) - X(lo)} height={ph} fill="var(--s1)" opacity={0.08} />
          {counts.map((c, i) => {
            const hh = (c / cmax) * ph;
            return hh > 0 ? <rect key={i} x={left + i * bw + 1} y={top + ph - hh} width={Math.max(1, bw - 2)} height={hh} rx={2} fill="var(--s1)" /> : null;
          })}
          <line x1={X(point)} x2={X(point)} y1={top} y2={top + ph} stroke="var(--ink)" strokeWidth={1.5} />
          <line x1={left} x2={left + pw} y1={top + ph} y2={top + ph} stroke="var(--rule-strong)" />
          {[0.6, 0.7, 0.8, 0.9].map((t) => <text key={t} x={X(t)} y={h - 16} textAnchor="middle" className="axis">{(t * 100).toFixed(0)}%</text>)}
          <text x={left + pw / 2} y={h - 2} textAnchor="middle" className="axis">accuracy of one resample</text>
        </svg>
      </div>
      <p className="small" style={{ margin: "0.4rem 0 0" }}>
        Point estimate <b className="mono">{(point * 100).toFixed(1)}%</b> · 95% interval <b className="mono">[{(lo * 100).toFixed(1)}%, {(hi * 100).toFixed(1)}%]</b> (shaded){" "}
        <button className="chart-toggle" onClick={() => setSeed((s) => s + 1)}>Resample with a new seed</button>
      </p>
      <style>{`
        .bs-weeks { display: flex; flex-wrap: wrap; gap: 0.3rem; margin-top: 0.6rem; }
        .bs-week { font-family: var(--font-mono); font-size: 0.7rem; padding: 0.1rem 0.4rem; border: 1px solid var(--rule); border-radius: 5px; background: var(--surface-2); }
        .bs-week b { color: var(--accent); margin-left: 0.2rem; font-weight: 500; }
      `}</style>
    </ChartFrame>
  );
}
