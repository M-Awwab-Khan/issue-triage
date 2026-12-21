import { useState } from "react";
import { ChartFrame, Tip, col, fmt, fmtInt, niceTicks, useWidth, type ColorKey } from "./kit";

type Props = {
  title: string;
  subtitle?: string;
  categories: string[];
  series: { name: string; color: ColorKey; values: number[] }[];
  digits?: number;
  yFormat?: (v: number) => string;
  hline?: { y: number; label: string };
  note?: string;
  height?: number;
  labelEvery?: number;
};

/** Vertical columns, grouped when there is more than one series. */
export default function Columns({ title, subtitle, categories, series, digits = 0, yFormat, hline, note, height = 260, labelEvery }: Props) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const f = yFormat ?? (digits === 0 ? fmtInt : fmt(digits));
  const left = 52, right = 12, top = 16, bottom = 34;
  const pw = Math.max(60, width - left - right), ph = height - top - bottom;
  const maxV = Math.max(...series.flatMap((s) => s.values), hline?.y ?? 0) * 1.08;
  const Y = (v: number) => top + ph - (v / maxV) * ph;
  const band = pw / categories.length;
  const gap = 2;
  const bw = Math.min(24, (band * 0.72 - gap * (series.length - 1)) / series.length);
  const every = labelEvery ?? Math.ceil(categories.length / Math.max(3, Math.floor(pw / 46)));
  const yt = niceTicks(0, maxV, 4);

  return (
    <ChartFrame
      title={title}
      subtitle={subtitle}
      note={note}
      legend={series.map((s) => ({ label: s.name, color: s.color }))}
      table={{ columns: ["", ...series.map((s) => s.name)], rows: categories.map((c, i) => [c, ...series.map((s) => f(s.values[i]))]) }}
    >
      <div ref={ref} className="chart-body" onMouseLeave={() => setHover(null)}>
        <svg width="100%" viewBox={`0 0 ${width} ${height}`} style={{ height: "auto" }} role="img" aria-label={title}>
          {yt.map((t) => (
            <g key={t}>
              <line x1={left} x2={left + pw} y1={Y(t)} y2={Y(t)} stroke="var(--grid)" />
              <text x={left - 8} y={Y(t) + 4} textAnchor="end" className="axis">{f(t)}</text>
            </g>
          ))}
          {categories.map((c, i) => {
            const cx = left + band * i + band / 2;
            const groupW = series.length * bw + (series.length - 1) * gap;
            return (
              <g key={c} onMouseEnter={() => setHover(i)} opacity={hover == null || hover === i ? 1 : 0.55}>
                <rect x={left + band * i} y={top} width={band} height={ph} fill="transparent" />
                {series.map((s, j) => {
                  const v = s.values[i] ?? 0;
                  const x = cx - groupW / 2 + j * (bw + gap);
                  const y = Y(v);
                  const hh = top + ph - y;
                  const r = Math.min(4, bw / 2, hh);
                  return hh > 0 ? <path key={s.name} d={`M${x},${top + ph} v${-(hh - r)} q0,${-r} ${r},${-r} h${bw - 2 * r} q${r},0 ${r},${r} v${hh - r} z`} fill={col(s.color)} /> : null;
                })}
                {i % every === 0 && <text x={cx} y={top + ph + 18} textAnchor="middle" className="axis">{c}</text>}
              </g>
            );
          })}
          <line x1={left} x2={left + pw} y1={top + ph} y2={top + ph} stroke="var(--rule-strong)" />
          {hline && (
            <g>
              <line x1={left} x2={left + pw} y1={Y(hline.y)} y2={Y(hline.y)} stroke="var(--accent)" strokeDasharray="4 3" strokeWidth={1.5} />
              <text x={left + 4} y={Y(hline.y) - 5} className="ref-label">{hline.label}</text>
            </g>
          )}
        </svg>
        {hover != null && (
          <Tip x={left + band * hover + band / 2} y={Y(Math.max(...series.map((s) => s.values[hover] ?? 0))) - 10} w={width}>
            <strong>{categories[hover]}</strong>
            {series.map((s) => (
              <div key={s.name} className="tip-row">{series.length > 1 && <span className="key" style={{ background: col(s.color) }} />}{series.length > 1 ? s.name + ": " : ""}<span className="mono">{f(s.values[hover])}</span></div>
            ))}
          </Tip>
        )}
      </div>
    </ChartFrame>
  );
}
