import { useState } from "react";
import { ChartFrame, Tip, col, fmt, niceTicks, useWidth, type ColorKey, type LegendItem } from "./kit";

export type BarRow = {
  label: string;
  value: number;
  lo?: number;
  hi?: number;
  color?: ColorKey;
  note?: string;     // shown in tooltip and after the label
  group?: string;    // optional group heading
};

type Props = {
  title: string;
  subtitle?: string;
  rows: BarRow[];
  domain?: [number, number];
  digits?: number;
  unit?: string;
  ref1?: { value: number; label: string };
  legend?: LegendItem[];
  note?: string;
  labelWidth?: number;
};

/** Horizontal bars with optional 95% interval whiskers and a reference line. */
export default function Bars({ title, subtitle, rows, domain, digits = 3, unit = "", ref1, legend, note, labelWidth }: Props) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const f = fmt(digits);
  const narrow = width < 520;
  const lw = labelWidth ?? (narrow ? 118 : 190);
  const rowH = 34;
  const top = 8, bottom = 26, right = 64;
  const groups = rows.map((r, i) => (r.group && r.group !== rows[i - 1]?.group ? r.group : null));
  const extra = groups.filter(Boolean).length * 22;
  const h = top + rows.length * rowH + extra + bottom;
  const maxV = Math.max(...rows.map((r) => r.hi ?? r.value), ref1?.value ?? 0);
  const minV = Math.min(0, ...rows.map((r) => r.lo ?? r.value));
  const [d0, d1] = domain ?? [minV, maxV * 1.05];
  const plotW = Math.max(80, width - lw - right);
  const x = (v: number) => lw + ((v - d0) / (d1 - d0)) * plotW;
  const ticks = niceTicks(d0, d1, narrow ? 3 : 5);
  let yCursor = top;
  const ys = rows.map((_, i) => {
    if (groups[i]) yCursor += 22;
    const y = yCursor + rowH / 2;
    yCursor += rowH;
    return y;
  });

  return (
    <ChartFrame
      title={title}
      subtitle={subtitle}
      legend={legend}
      note={note}
      table={{
        columns: ["", "Value", ...(rows.some((r) => r.lo != null) ? ["95% interval"] : []), ...(rows.some((r) => r.note) ? ["Note"] : [])],
        rows: rows.map((r) => [
          (r.group ? r.group + " · " : "") + r.label,
          f(r.value) + unit,
          ...(rows.some((q) => q.lo != null) ? [r.lo != null ? `[${f(r.lo)}, ${f(r.hi!)}]` : "–"] : []),
          ...(rows.some((q) => q.note) ? [r.note ?? ""] : []),
        ]),
      }}
    >
      <div ref={ref} className="chart-body" onMouseLeave={() => setHover(null)}>
        <svg width="100%" viewBox={`0 0 ${width} ${h}`} style={{ height: "auto" }} role="img" aria-label={title}>
          {ticks.map((t) => (
            <g key={t}>
              <line x1={x(t)} x2={x(t)} y1={top} y2={h - bottom} stroke="var(--grid)" />
              <text x={x(t)} y={h - 8} textAnchor="middle" className="axis">{Math.abs(t) >= 1000 ? t.toLocaleString("en-US") : t}{unit}</text>
            </g>
          ))}
          {d0 < 0 && <line x1={x(0)} x2={x(0)} y1={top} y2={h - bottom} stroke="var(--rule-strong)" />}
          {groups.map((g, i) => g && (
            <text key={"g" + i} x={0} y={ys[i] - rowH / 2 - 6} className="group-label">{g}</text>
          ))}
          {rows.map((r, i) => {
            const y = ys[i];
            const x0 = x(Math.max(d0, Math.min(0, r.value)));
            const x1 = x(r.value);
            const bw = Math.max(1, Math.abs(x1 - x0));
            const bh = 16;
            const c = col(r.color ?? "s1");
            const end = Math.max(x1, r.hi != null ? x(r.hi) : x1);
            return (
              <g key={i} onMouseEnter={() => setHover(i)} onFocus={() => setHover(i)} tabIndex={0} opacity={hover == null || hover === i ? 1 : 0.55}>
                <rect x={0} y={y - rowH / 2} width={width} height={rowH} fill="transparent" />
                <text x={lw - 10} y={y + 4} textAnchor="end" className="row-label">{truncate(r.label, narrow ? 16 : 28)}</text>
                <path d={roundedBar(Math.min(x0, x1), y - bh / 2, bw, bh, r.value >= 0)} fill={c} />
                {r.lo != null && r.hi != null && (
                  <g stroke="var(--ink)" strokeWidth={1.4} opacity={0.75}>
                    <line x1={x(r.lo)} x2={x(r.hi)} y1={y} y2={y} />
                    <line x1={x(r.lo)} x2={x(r.lo)} y1={y - 5} y2={y + 5} />
                    <line x1={x(r.hi)} x2={x(r.hi)} y1={y - 5} y2={y + 5} />
                  </g>
                )}
                <text x={end + 6} y={y + 4} className="value-label">{f(r.value)}{unit}</text>
              </g>
            );
          })}
          {ref1 && (
            <g>
              <line x1={x(ref1.value)} x2={x(ref1.value)} y1={top - 4} y2={h - bottom} stroke="var(--accent)" strokeDasharray="4 3" strokeWidth={1.5} />
              <text x={x(ref1.value) + 4} y={top + 6} className="ref-label">{ref1.label}</text>
            </g>
          )}
        </svg>
        {hover != null && (
          <Tip x={x(rows[hover].value)} y={ys[hover] - 14} w={width}>
            <strong>{rows[hover].label}</strong>
            <div className="mono">{f(rows[hover].value)}{unit}{rows[hover].lo != null && ` [${f(rows[hover].lo!)}, ${f(rows[hover].hi!)}]`}</div>
            {rows[hover].note && <div className="tip-note">{rows[hover].note}</div>}
          </Tip>
        )}
      </div>
    </ChartFrame>
  );
}

const truncate = (s: string, n: number) => (s.length > n ? s.slice(0, n - 1) + "…" : s);

/** Bar with 4px rounded data end, square at the baseline. */
function roundedBar(x: number, y: number, w: number, h: number, positive: boolean) {
  const r = Math.min(4, w / 2, h / 2);
  if (positive) return `M${x},${y} h${w - r} q${r},0 ${r},${r} v${h - 2 * r} q0,${r} ${-r},${r} h${-(w - r)} z`;
  return `M${x + w},${y} h${-(w - r)} q${-r},0 ${-r},${r} v${h - 2 * r} q0,${r} ${r},${r} h${w - r} z`;
}
