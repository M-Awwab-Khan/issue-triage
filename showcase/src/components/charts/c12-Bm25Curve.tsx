import { useState } from "react";
import { ChartFrame, useWidth } from "./kit";

/**
 * Toy explorer of the BM25 term-frequency part: how much the score grows as a word repeats,
 * for a short, an average and a long document. Shapes only; no project data.
 */
export default function Bm25Curve() {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [k1, setK1] = useState(12); // tenths
  const [b, setB] = useState(75); // hundredths
  const K1 = k1 / 10, B = b / 100;
  const h = 240, left = 44, right = 110, top = 12, bottom = 34;
  const pw = Math.max(80, width - left - right), ph = h - top - bottom;
  const maxTf = 12;
  const yMax = K1 + 1;
  const X = (tf: number) => left + (tf / maxTf) * pw;
  const Y = (v: number) => top + ph - (v / yMax) * ph;
  const curve = (lenRatio: number) => {
    const pts: string[] = [];
    for (let i = 0; i <= 60; i++) {
      const tf = (i / 60) * maxTf;
      const v = (tf * (K1 + 1)) / (tf + K1 * (1 - B + B * lenRatio));
      pts.push(`${i ? "L" : "M"}${X(tf)},${Y(v)}`);
    }
    return pts.join(" ");
  };
  const lines: { name: string; ratio: number; color: string; dash?: string }[] = [
    { name: "short doc (½ avg)", ratio: 0.5, color: "var(--s3)" },
    { name: "average doc", ratio: 1, color: "var(--s1)" },
    { name: "long doc (3× avg)", ratio: 3, color: "var(--s2)" },
  ];
  const endY = (ratio: number) => Y((maxTf * (K1 + 1)) / (maxTf + K1 * (1 - B + B * ratio)));
  const ends = lines.map((l) => ({ ...l, y: endY(l.ratio) })).sort((a, c) => a.y - c.y);
  for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 14) ends[i].y = ends[i - 1].y + 14;
  return (
    <ChartFrame
      title="Toy explorer: BM25 term-frequency saturation"
      subtitle="Contribution of one query word as it repeats in a document (multiplied by the word's IDF in the full score)."
      legend={lines.map((l, i) => ({ label: l.name, color: (["s3", "s1", "s2"] as const)[i] }))}
    >
      <div className="bm-controls">
        <label>k1 = <span className="mono">{K1.toFixed(1)}</span>
          <input type="range" min={0} max={30} value={k1} onChange={(e) => setK1(Number(e.target.value))} aria-label="k1" /></label>
        <label>b = <span className="mono">{B.toFixed(2)}</span>
          <input type="range" min={0} max={100} value={b} onChange={(e) => setB(Number(e.target.value))} aria-label="b" /></label>
      </div>
      <div ref={ref} className="chart-body">
        <svg width="100%" viewBox={`0 0 ${width} ${h}`} style={{ height: "auto" }} role="img" aria-label="BM25 saturation curves">
          {[0, 0.25, 0.5, 0.75, 1].map((f) => (
            <g key={f}>
              <line x1={left} x2={left + pw} y1={Y(f * yMax)} y2={Y(f * yMax)} stroke="var(--grid)" />
              <text x={left - 6} y={Y(f * yMax) + 4} textAnchor="end" className="axis">{(f * yMax).toFixed(1)}</text>
            </g>
          ))}
          {[0, 2, 4, 6, 8, 10, 12].map((t) => <text key={t} x={X(t)} y={h - 16} textAnchor="middle" className="axis">{t}</text>)}
          <text x={left + pw / 2} y={h - 2} textAnchor="middle" className="axis">times the word appears in the document (tf)</text>
          <line x1={left} x2={left + pw} y1={Y(K1 + 1)} y2={Y(K1 + 1)} stroke="var(--accent)" strokeDasharray="4 3" />
          <text x={left + 4} y={Y(K1 + 1) + 12} className="ref-label">ceiling k1 + 1</text>
          {lines.map((l) => <path key={l.name} d={curve(l.ratio)} fill="none" stroke={l.color} strokeWidth={2} />)}
          {ends.map((l) => <text key={l.name} x={X(maxTf) + 6} y={l.y + 4} className="end-label">{l.name}</text>)}
        </svg>
      </div>
      <style>{`
        .bm-controls { display: flex; flex-wrap: wrap; gap: 0.4rem 1.4rem; font-size: 0.84rem; margin-top: 0.5rem; }
        .bm-controls label { display: flex; align-items: center; gap: 0.5rem; }
        .bm-controls input { accent-color: var(--accent); width: 9rem; }
      `}</style>
    </ChartFrame>
  );
}
