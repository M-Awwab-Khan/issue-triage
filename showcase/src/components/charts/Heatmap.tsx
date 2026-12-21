import { useState } from "react";
import { ChartFrame, useWidth } from "./kit";

type Props = {
  title: string;
  subtitle?: string;
  rows: string[];      // true labels
  cols: string[];      // predicted labels
  values: number[][];
  rowTitle?: string;
  colTitle?: string;
  normalize?: "row" | "none";
  note?: string;
};

// sequential blue ramp (dataviz reference ramp, steps 100 -> 650)
const RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281"];

/** Confusion matrix; color is the row share (recall view), the count is printed. */
export default function Heatmap({ title, subtitle, rows, cols, values, rowTitle = "true", colTitle = "predicted", normalize = "row", note }: Props) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<[number, number] | null>(null);
  const lw = width < 520 ? 92 : 130;
  const size = Math.min(86, (width - lw - 10) / cols.length);
  const top = 40;
  const h = top + rows.length * size + 10;
  const share = values.map((r) => { const s = r.reduce((a, b) => a + b, 0) || 1; return r.map((v) => (normalize === "row" ? v / s : v)); });
  const maxS = normalize === "row" ? 1 : Math.max(...values.flat());
  return (
    <ChartFrame
      title={title}
      subtitle={subtitle}
      note={note}
      table={{ columns: [`${rowTitle} \\ ${colTitle}`, ...cols], rows: rows.map((r, i) => [r, ...values[i].map((v) => v.toLocaleString("en-US"))]) }}
    >
      <div ref={ref} className="chart-body">
        <svg width="100%" viewBox={`0 0 ${width} ${h}`} style={{ height: "auto" }} role="img" aria-label={title} onMouseLeave={() => setHover(null)}>
          <text x={lw + (cols.length * size) / 2} y={12} textAnchor="middle" className="axis">{colTitle} →</text>
          {cols.map((c, j) => <text key={c} x={lw + j * size + size / 2} y={top - 8} textAnchor="middle" className="axis">{c.length > 9 ? c.slice(0, 8) + "…" : c}</text>)}
          {rows.map((r, i) => (
            <g key={r}>
              <text x={lw - 8} y={top + i * size + size / 2 + 4} textAnchor="end" className="row-label">{r}</text>
              {cols.map((_, j) => {
                const s = share[i][j] / maxS;
                const k = Math.min(RAMP.length - 1, Math.floor(s * (RAMP.length - 1) + 0.0001));
                const fill = values[i][j] === 0 ? "var(--surface-2)" : RAMP[k];
                const dark = k >= 6;
                const on = hover && hover[0] === i && hover[1] === j;
                return (
                  <g key={j} onMouseEnter={() => setHover([i, j])}>
                    <rect x={lw + j * size + 1} y={top + i * size + 1} width={size - 2} height={size - 2} rx={4} fill={fill} stroke={on ? "var(--ink)" : i === j ? "var(--ink-2)" : "none"} strokeWidth={on ? 2 : i === j ? 1 : 0} />
                    <text x={lw + j * size + size / 2} y={top + i * size + size / 2 - 2} textAnchor="middle" className="cell-val" fill={values[i][j] === 0 ? "var(--muted)" : dark ? "#fff" : "#0b0b0b"}>{values[i][j].toLocaleString("en-US")}</text>
                    {normalize === "row" && size > 50 && <text x={lw + j * size + size / 2} y={top + i * size + size / 2 + 13} textAnchor="middle" className="cell-sub" fill={values[i][j] === 0 ? "var(--muted)" : dark ? "#fff" : "#0b0b0b"}>{(share[i][j] * 100).toFixed(0)}%</text>}
                  </g>
                );
              })}
            </g>
          ))}
        </svg>
        {hover && (
          <div className="chart-caption-live mono small">
            {rowTitle} <strong>{rows[hover[0]]}</strong> → {colTitle} <strong>{cols[hover[1]]}</strong>: {values[hover[0]][hover[1]].toLocaleString("en-US")} ({(share[hover[0]][hover[1]] * 100).toFixed(1)}% of the row)
          </div>
        )}
      </div>
    </ChartFrame>
  );
}
