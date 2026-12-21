import { useState } from "react";
import { ChartFrame, Tip, col, fmt, niceTicks, useWidth, type ColorKey } from "./kit";

export type Series = { name: string; color: ColorKey; points: { x: number; y: number }[]; dashed?: boolean };

type Props = {
  title: string;
  subtitle?: string;
  series: Series[];
  xLabels?: Record<number, string>;  // optional tick labels for categorical x
  xTicks?: number[];
  yDomain?: [number, number];
  yDigits?: number;
  xFormat?: (v: number) => string;
  yFormat?: (v: number) => string;
  hline?: { y: number; label: string };
  xLabel?: string;
  yLabel?: string;
  note?: string;
  height?: number;
};

/** Multi-series line chart with a crosshair tooltip. */
export default function Lines({ title, subtitle, series, xLabels, xTicks, yDomain, yDigits = 3, xFormat, yFormat, hline, xLabel, yLabel, note, height = 280 }: Props) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hx, setHx] = useState<number | null>(null);
  const yf = yFormat ?? fmt(yDigits);
  const xf = xFormat ?? ((v: number) => xLabels?.[v] ?? String(v));
  const all = series.flatMap((s) => s.points);
  const xs = [...new Set(all.map((p) => p.x))].sort((a, b) => a - b);
  const left = 52, right = 92, top = 14, bottom = xLabel ? 44 : 30;
  const [y0, y1] = yDomain ?? [Math.min(0, ...all.map((p) => p.y)), Math.max(...all.map((p) => p.y)) * 1.06];
  const x0 = xs[0], x1 = xs[xs.length - 1];
  const pw = Math.max(60, width - left - right), ph = height - top - bottom;
  const X = (v: number) => left + ((v - x0) / (x1 - x0 || 1)) * pw;
  const Y = (v: number) => top + ph - ((v - y0) / (y1 - y0 || 1)) * ph;
  const yt = niceTicks(y0, y1, 4);
  const xt = xTicks ?? (xs.length <= 12 ? xs : niceTicks(x0, x1, width < 520 ? 4 : 7));

  // End labels: one per series (<= 4), pushed apart so they never overlap (leader line when moved).
  const endLabels = series.length > 4 ? [] : series
    .map((s) => { const last = [...s.points].sort((a, b) => a.x - b.x).at(-1)!; return { name: s.name, x: X(last.x), y0: Y(last.y) + 4, y: Y(last.y) + 4 }; })
    .sort((a, b) => a.y0 - b.y0);
  for (let i = 1; i < endLabels.length; i++) if (endLabels[i].y - endLabels[i - 1].y < 14) endLabels[i].y = endLabels[i - 1].y + 14;
  const overflow = endLabels.length ? endLabels[endLabels.length - 1].y - (top + ph + 4) : 0;
  if (overflow > 0) endLabels.forEach((l) => (l.y -= overflow));

  function onMove(e: React.MouseEvent<SVGSVGElement>) {
    const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
    const mx = e.clientX - r.left;
    let best = xs[0];
    for (const v of xs) if (Math.abs(X(v) - mx) < Math.abs(X(best) - mx)) best = v;
    setHx(best);
  }

  return (
    <ChartFrame
      title={title}
      subtitle={subtitle}
      note={note}
      legend={series.map((s) => ({ label: s.name, color: s.color, dashed: s.dashed }))}
      table={{ columns: [xLabel ?? "x", ...series.map((s) => s.name)], rows: xs.map((v) => [xf(v), ...series.map((s) => { const p = s.points.find((q) => q.x === v); return p ? yf(p.y) : "–"; })]) }}
    >
      <div ref={ref} className="chart-body">
        <svg width="100%" viewBox={`0 0 ${width} ${height}`} style={{ height: "auto" }} role="img" aria-label={title} onMouseMove={onMove} onMouseLeave={() => setHx(null)}>
          {yt.map((t) => (
            <g key={t}>
              <line x1={left} x2={left + pw} y1={Y(t)} y2={Y(t)} stroke="var(--grid)" />
              <text x={left - 8} y={Y(t) + 4} textAnchor="end" className="axis">{yf(t)}</text>
            </g>
          ))}
          <line x1={left} x2={left + pw} y1={top + ph} y2={top + ph} stroke="var(--rule-strong)" />
          {xt.map((t) => (
            <text key={t} x={X(t)} y={top + ph + 18} textAnchor="middle" className="axis">{xf(t)}</text>
          ))}
          {xLabel && <text x={left + pw / 2} y={height - 6} textAnchor="middle" className="axis">{xLabel}</text>}
          {yLabel && <text x={12} y={top + ph / 2} textAnchor="middle" className="axis" transform={`rotate(-90 12 ${top + ph / 2})`}>{yLabel}</text>}
          {hline && (
            <g>
              <line x1={left} x2={left + pw} y1={Y(hline.y)} y2={Y(hline.y)} stroke="var(--accent)" strokeDasharray="4 3" strokeWidth={1.5} />
              <text x={left + 4} y={Y(hline.y) - 5} className="ref-label">{hline.label}</text>
            </g>
          )}
          {series.map((s) => {
            const pts = [...s.points].sort((a, b) => a.x - b.x);
            const d = pts.map((p, i) => `${i ? "L" : "M"}${X(p.x)},${Y(p.y)}`).join(" ");
            return (
              <g key={s.name}>
                <path d={d} fill="none" stroke={col(s.color)} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" strokeDasharray={s.dashed ? "5 4" : undefined} />
                {pts.length <= 14 && pts.map((p) => <circle key={p.x} cx={X(p.x)} cy={Y(p.y)} r={3.5} fill={col(s.color)} stroke="var(--surface)" strokeWidth={1.5} />)}
              </g>
            );
          })}
          {endLabels.map((l) => (
            <g key={l.name}>
              {Math.abs(l.y - l.y0) > 2 && <line x1={l.x + 2} y1={l.y0} x2={l.x + 12} y2={l.y - 4} stroke="var(--rule-strong)" strokeWidth={1} />}
              <text x={l.x + 14} y={l.y} className="end-label">{l.name.length > 12 ? l.name.slice(0, 11) + "…" : l.name}</text>
            </g>
          ))}
          {hx != null && <line x1={X(hx)} x2={X(hx)} y1={top} y2={top + ph} stroke="var(--ink-2)" strokeWidth={1} opacity={0.5} />}
          {hx != null && series.map((s) => { const p = s.points.find((q) => q.x === hx); return p ? <circle key={s.name} cx={X(p.x)} cy={Y(p.y)} r={5} fill={col(s.color)} stroke="var(--surface)" strokeWidth={2} /> : null; })}
        </svg>
        {hx != null && (
          <Tip x={X(hx)} y={top} w={width}>
            <strong>{xf(hx)}</strong>
            {series.map((s) => { const p = s.points.find((q) => q.x === hx); return p ? <div key={s.name} className="tip-row"><span className="key" style={{ background: col(s.color) }} />{s.name}: <span className="mono">{yf(p.y)}</span></div> : null; })}
          </Tip>
        )}
      </div>
    </ChartFrame>
  );
}
