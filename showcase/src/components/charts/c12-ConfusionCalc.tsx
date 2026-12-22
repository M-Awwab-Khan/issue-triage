import { useState } from "react";
import { ChartFrame } from "./kit";

type Cells = { tp: number; fp: number; fn: number; tn: number };

const PRESETS: Record<string, { label: string; cells: Cells }> = {
  balanced: { label: "Balanced classes", cells: { tp: 40, fp: 10, fn: 10, tn: 40 } },
  imbalanced: { label: "Rare class, decent model", cells: { tp: 6, fp: 14, fn: 4, tn: 176 } },
  always: { label: "Rare class, always say 'no'", cells: { tp: 0, fp: 0, fn: 10, tn: 190 } },
};

const pct = (v: number) => (Number.isFinite(v) ? `${(v * 100).toFixed(1)}%` : "undefined (0/0)");

/** Toy calculator: edit a 2×2 confusion matrix and watch accuracy, precision, recall, F1 move. */
export default function ConfusionCalc() {
  const [c, setC] = useState<Cells>(PRESETS.imbalanced.cells);
  const set = (k: keyof Cells) => (e: React.ChangeEvent<HTMLInputElement>) =>
    setC({ ...c, [k]: Math.max(0, Math.min(9999, Math.round(Number(e.target.value) || 0))) });
  const n = c.tp + c.fp + c.fn + c.tn;
  const acc = (c.tp + c.tn) / n;
  const prec = c.tp / (c.tp + c.fp);
  const rec = c.tp / (c.tp + c.fn);
  const f1 = (2 * c.tp) / (2 * c.tp + c.fp + c.fn);
  const spec = c.tn / (c.tn + c.fp);
  const bal = (rec + spec) / 2;
  const cell = (k: keyof Cells, label: string, tone: string) => (
    <label className="cc-cell" style={{ borderColor: tone }}>
      <span className="cc-k">{label}</span>
      <input type="number" min={0} value={c[k]} onChange={set(k)} aria-label={label} />
    </label>
  );
  const metrics: [string, number, string][] = [
    ["Accuracy", acc, "(TP+TN) / all"],
    ["Precision", prec, "TP / (TP+FP)"],
    ["Recall", rec, "TP / (TP+FN)"],
    ["F1", f1, "2TP / (2TP+FP+FN)"],
    ["Balanced accuracy", bal, "(recall + specificity) / 2"],
  ];
  return (
    <ChartFrame title="Toy example: a confusion-matrix calculator" subtitle="Type counts into the four cells (positive = the class we care about). The numbers are made up.">
      <div className="cc">
        <div className="cc-presets">
          {Object.entries(PRESETS).map(([k, p]) => (
            <button key={k} className="chart-toggle" onClick={() => setC(p.cells)}>{p.label}</button>
          ))}
        </div>
        <div className="cc-grid">
          <span />
          <span className="cc-h">predicted yes</span>
          <span className="cc-h">predicted no</span>
          <span className="cc-h cc-row">truly yes</span>
          {cell("tp", "TP · true positive", "var(--good)")}
          {cell("fn", "FN · missed", "var(--bad)")}
          <span className="cc-h cc-row">truly no</span>
          {cell("fp", "FP · false alarm", "var(--bad)")}
          {cell("tn", "TN · true negative", "var(--good)")}
        </div>
        <table className="cc-out">
          <tbody>
            {metrics.map(([name, v, f]) => (
              <tr key={name}>
                <td>{name}</td>
                <td className="mono"><span className="cc-bar" style={{ width: `${Number.isFinite(v) ? v * 100 : 0}%` }} />{pct(v)}</td>
                <td className="muted mono small">{f}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="small muted" style={{ margin: 0 }}>Try "always say no": accuracy is 95% while recall and F1 are 0. That is the trap macro-F1 avoids.</p>
      </div>
      <style>{`
        .cc { display: grid; gap: 0.8rem; margin-top: 0.6rem; }
        .cc-presets { display: flex; flex-wrap: wrap; gap: 0.4rem; }
        .cc-grid { display: grid; grid-template-columns: 6rem 1fr 1fr; gap: 0.4rem; max-width: 30rem; }
        .cc-h { font-family: var(--font-mono); font-size: 0.7rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; align-self: end; }
        .cc-row { align-self: center; }
        .cc-cell { display: flex; flex-direction: column; gap: 0.2rem; border: 1px solid; border-left-width: 3px; border-radius: 8px; padding: 0.35rem 0.5rem; background: var(--surface-2); }
        .cc-k { font-size: 0.7rem; color: var(--ink-2); }
        .cc-cell input { font: inherit; font-family: var(--font-mono); font-size: 1rem; width: 100%; background: transparent; border: 0; color: var(--ink); padding: 0; }
        .cc-cell input:focus { outline: 2px solid var(--accent); outline-offset: 2px; }
        .cc-out { width: 100%; font-size: 0.86rem; }
        .cc-out td { padding: 0.3rem 0.5rem; border-bottom: 1px solid var(--rule); }
        .cc-out td:nth-child(2) { position: relative; width: 40%; }
        .cc-bar { position: absolute; left: 0; top: 20%; bottom: 20%; background: color-mix(in srgb, var(--s1) 22%, transparent); border-radius: 3px; z-index: 0; }
      `}</style>
    </ChartFrame>
  );
}
