import { useState } from "react";
import { ChartFrame, Tip, fmt, niceTicks, useWidth } from "./kit";

export type ForestRow = { label: string; diff: number; lo: number; hi: number; note?: string; group?: string };

type Props = { title: string; subtitle?: string; rows: ForestRow[]; digits?: number; note?: string; xLabel?: string };

/**
 * Paired differences with 95% intervals around zero: the project's core evidence plot.
 * Green = interval entirely above 0, red = entirely below 0, gray = includes 0.
 */
export default function Forest({ title, subtitle, rows, digits = 3, note, xLabel = "difference (paired, 95% bootstrap interval)" }: Props) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const f = fmt(digits);
  const sign = (v: number) => (v > 0 ? "+" : "") + f(v);
  const narrow = width < 520;
  const lw = narrow ? 130 : 230;
  const rowH = 32, top = 10, bottom = 40, right = narrow ? 16 : 120;
  const h = top + rows.length * rowH + bottom;
  const lo = Math.min(0, ...rows.map((r) => r.lo));
  const hi = Math.max(0, ...rows.map((r) => r.hi));
  const pad = (hi - lo) * 0.08 || 0.01;
  const d0 = lo - pad, d1 = hi + pad;
  const plotW = Math.max(80, width - lw - right);
  const x = (v: number) => lw + ((v - d0) / (d1 - d0)) * plotW;
  const ticks = niceTicks(d0, d1, narrow ? 3 : 5);
  const tone = (r: ForestRow) => (r.lo > 0 ? "var(--good)" : r.hi < 0 ? "var(--bad)" : "var(--muted)");

  return (
    <ChartFrame
      title={title}
      subtitle={subtitle}
      note={note}
      legend={[
        { label: "Interval above 0 (better)", color: "good" },
        { label: "Includes 0 (no evidence)", color: "base" },
        { label: "Interval below 0 (worse)", color: "bad" },
      ]}
      table={{ columns: ["Comparison", "Difference", "95% interval"], rows: rows.map((r) => [r.label, sign(r.diff), `[${sign(r.lo)}, ${sign(r.hi)}]`]) }}
    >
      <div ref={ref} className="chart-body" onMouseLeave={() => setHover(null)}>
        <svg width="100%" viewBox={`0 0 ${width} ${h}`} style={{ height: "auto" }} role="img" aria-label={title}>
          <rect x={x(Math.max(0, d0))} y={top} width={Math.max(0, x(d1) - x(Math.max(0, d0)))} height={h - top - bottom} fill="var(--good)" opacity={0.05} />
          {ticks.map((t) => (
            <g key={t}>
              <line x1={x(t)} x2={x(t)} y1={top} y2={h - bottom} stroke="var(--grid)" />
              <text x={x(t)} y={h - bottom + 16} textAnchor="middle" className="axis">{t > 0 ? "+" + t : t}</text>
            </g>
          ))}
          <line x1={x(0)} x2={x(0)} y1={top - 4} y2={h - bottom} stroke="var(--ink)" strokeWidth={1.3} />
          <text x={lw + plotW / 2} y={h - 6} textAnchor="middle" className="axis">{xLabel}</text>
          {rows.map((r, i) => {
            const y = top + i * rowH + rowH / 2;
            const c = tone(r);
            return (
              <g key={i} onMouseEnter={() => setHover(i)} tabIndex={0} onFocus={() => setHover(i)} opacity={hover == null || hover === i ? 1 : 0.5}>
                <rect x={0} y={y - rowH / 2} width={width} height={rowH} fill="transparent" />
                <text x={lw - 10} y={y + 4} textAnchor="end" className="row-label">{r.label.length > (narrow ? 18 : 32) ? r.label.slice(0, narrow ? 17 : 31) + "…" : r.label}</text>
                <line x1={x(r.lo)} x2={x(r.hi)} y1={y} y2={y} stroke={c} strokeWidth={2.5} strokeLinecap="round" />
                <circle cx={x(r.diff)} cy={y} r={5.5} fill={c} stroke="var(--surface)" strokeWidth={2} />
                {!narrow && <text x={width - right + 10} y={y + 4} className="value-label mono">{sign(r.diff)}</text>}
              </g>
            );
          })}
        </svg>
        {hover != null && (
          <Tip x={x(rows[hover].diff)} y={top + hover * rowH} w={width}>
            <strong>{rows[hover].label}</strong>
            <div className="mono">{sign(rows[hover].diff)} [{sign(rows[hover].lo)}, {sign(rows[hover].hi)}]</div>
            {rows[hover].note && <div className="tip-note">{rows[hover].note}</div>}
          </Tip>
        )}
      </div>
    </ChartFrame>
  );
}
