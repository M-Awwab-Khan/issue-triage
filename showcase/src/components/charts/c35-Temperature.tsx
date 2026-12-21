import { useState } from "react";

/**
 * Toy temperature-scaling widget: four made-up type logits, a slider for T, the softmax bars.
 * Shows that dividing logits by T > 1 flattens the distribution but never changes the argmax.
 */
const LABELS = ["bug", "discussion", "documentation", "enhancement"];
const TOY_LOGITS = [4.2, 1.1, -0.6, 0.3]; // toy example, not model output

export default function TemperatureToy() {
  const [t, setT] = useState(1);
  const z = TOY_LOGITS.map((v) => v / t);
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  const p = e.map((v) => v / s);
  const top = p.indexOf(Math.max(...p));
  return (
    <figure className="chart">
      <div className="chart-head">
        <div>
          <div className="chart-title">Toy example: temperature scaling on one prediction</div>
          <div className="chart-sub">Made-up logits for one issue. Move T: confidence changes, the chosen class never does.</div>
        </div>
      </div>
      <label className="toy-ctl">
        <span className="mono">T = {t.toFixed(2)}</span>
        <input type="range" min={0.5} max={6} step={0.05} value={t} onChange={(ev) => setT(Number(ev.target.value))} aria-label="Temperature" />
      </label>
      <div className="toy-bars">
        {LABELS.map((l, i) => (
          <div key={l} className="toy-row">
            <span className="toy-lab">{l}</span>
            <span className="toy-track"><span className="toy-fill" style={{ width: `${(p[i] * 100).toFixed(1)}%`, background: i === top ? "var(--s1)" : "var(--s-base)" }} /></span>
            <span className="mono toy-val">{(p[i] * 100).toFixed(1)}%</span>
          </div>
        ))}
      </div>
      <figcaption className="chart-note">
        logits / T → softmax. At T = 1 the toy model is {(p[top] * 100).toFixed(0)}% sure of “{LABELS[top]}”. The project fitted T ≈ 4 for the real type head
        because its raw confidence was much higher than its accuracy.
      </figcaption>
      <style>{`
        .toy-ctl{display:flex;gap:.8rem;align-items:center;margin:.6rem 0;font-size:.85rem}
        .toy-ctl input{flex:1;accent-color:var(--accent)}
        .toy-bars{display:grid;gap:.35rem}
        .toy-row{display:grid;grid-template-columns:7.5rem 1fr 3.6rem;gap:.6rem;align-items:center;font-size:.82rem}
        .toy-track{height:14px;background:var(--surface-2);border-radius:4px;overflow:hidden}
        .toy-fill{display:block;height:100%;border-radius:0 4px 4px 0;transition:width .15s}
        .toy-val{text-align:right;font-size:.78rem}
      `}</style>
    </figure>
  );
}
