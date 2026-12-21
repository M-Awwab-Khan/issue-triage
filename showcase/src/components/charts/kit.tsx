import { useLayoutEffect, useRef, useState, type ReactNode } from "react";

export type ColorKey = "s1" | "s2" | "s3" | "s4" | "s5" | "base" | "good" | "bad" | "warn";
export const col = (c: ColorKey = "s1") => (c === "base" ? "var(--s-base)" : c === "good" || c === "bad" || c === "warn" ? `var(--${c})` : `var(--${c})`);

export function useWidth<T extends HTMLElement>(initial = 640) {
  const ref = useRef<T>(null);
  const [w, setW] = useState(initial);
  useLayoutEffect(() => {
    if (!ref.current) return;
    // measure synchronously on mount (no waiting for the first observer callback), then track resizes
    const first = ref.current.clientWidth;
    if (first > 0) setW(Math.max(260, Math.floor(first)));
    const ro = new ResizeObserver(([e]) => setW(Math.max(260, Math.floor(e.contentRect.width))));
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, []);
  return [ref, w] as const;
}

export const fmt = (d = 3) => (v: number) => (!Number.isFinite(v) ? "–" : d === 0 ? Math.round(v).toLocaleString("en-US") : v.toFixed(d));
export const fmtInt = (v: number) => Math.round(v).toLocaleString("en-US");
export const fmtPct = (d = 0) => (v: number) => `${(v * 100).toFixed(d)}%`;

export function niceTicks(min: number, max: number, count = 5): number[] {
  const span = max - min || 1;
  const step0 = span / count;
  const mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= count + 0.5) ?? mag * 10;
  const out: number[] = [];
  for (let v = Math.ceil(min / step - 1e-9) * step; v <= max + 1e-9; v += step) out.push(Number(v.toFixed(10)));
  return out;
}

export type LegendItem = { label: string; color: ColorKey; dashed?: boolean };

export function ChartFrame(props: {
  title: string;
  subtitle?: string;
  legend?: LegendItem[];
  table?: { columns: string[]; rows: (string | number)[][] };
  note?: ReactNode;
  children: ReactNode;
}) {
  const [showTable, setShowTable] = useState(false);
  const { title, subtitle, legend, table, note, children } = props;
  return (
    <figure className="chart">
      <div className="chart-head">
        <div>
          <div className="chart-title">{title}</div>
          {subtitle && <div className="chart-sub">{subtitle}</div>}
        </div>
        {table && (
          <button className="chart-toggle" onClick={() => setShowTable((s) => !s)} aria-pressed={showTable}>
            {showTable ? "Chart" : "Table"}
          </button>
        )}
      </div>
      {legend && legend.length > 1 && (
        <ul className="chart-legend" aria-label="Legend">
          {legend.map((l) => (
            <li key={l.label}>
              <span className="key" style={{ background: l.dashed ? "transparent" : col(l.color), borderColor: col(l.color), borderStyle: l.dashed ? "dashed" : "solid" }} />
              {l.label}
            </li>
          ))}
        </ul>
      )}
      {showTable && table ? (
        <div className="table-wrap chart-table">
          <table>
            <thead><tr>{table.columns.map((c, i) => <th key={c} className={i ? "num" : ""}>{c}</th>)}</tr></thead>
            <tbody>
              {table.rows.map((r, i) => (
                <tr key={i}>{r.map((c, j) => <td key={j} className={j ? "num" : ""}>{c}</td>)}</tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        children
      )}
      {note && <figcaption className="chart-note">{note}</figcaption>}
    </figure>
  );
}

/** Floating tooltip positioned inside a relatively positioned wrapper. */
export function Tip({ x, y, w, children }: { x: number; y: number; w: number; children: ReactNode }) {
  const left = Math.min(Math.max(x, 90), w - 90);
  return (
    <div className="chart-tip" style={{ left, top: y }} role="status">
      {children}
    </div>
  );
}
