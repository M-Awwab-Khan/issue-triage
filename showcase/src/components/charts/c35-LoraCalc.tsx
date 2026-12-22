import { useState } from "react";

/** Toy LoRA calculator: trainable parameters of a full d×k update versus a rank-r update B·A. */
export default function LoraCalc() {
  const [d, setD] = useState(768); // toy matrix size
  const [k, setK] = useState(768);
  const [r, setR] = useState(16);
  const full = d * k;
  const lora = r * (d + k);
  const n = (v: number) => v.toLocaleString("en-US");
  const W = 150, cell = W / Math.max(d, k);
  const bw = Math.max(6, r * cell * 3), ah = Math.max(6, r * cell * 3);
  return (
    <figure className="chart">
      <div className="chart-head">
        <div>
          <div className="chart-title">Toy calculator: how many numbers does LoRA train?</div>
          <div className="chart-sub">One weight matrix W (d × k). Full fine-tuning updates all of it; LoRA trains B (d × r) and A (r × k) and adds B·A.</div>
        </div>
      </div>
      <div className="lora-grid">
        <div className="lora-ctls">
          {[["d (rows)", d, setD, 64, 4096, 64], ["k (columns)", k, setK, 64, 4096, 64], ["r (rank)", r, setR, 1, 64, 1]].map(([lab, v, set, mn, mx, st]) => (
            <label key={lab as string}>
              <span className="mono small">{lab as string} = {v as number}</span>
              <input type="range" min={mn as number} max={mx as number} step={st as number} value={v as number} onChange={(e) => (set as (x: number) => void)(Number(e.target.value))} />
            </label>
          ))}
        </div>
        <svg viewBox="0 0 360 170" className="lora-svg" role="img" aria-label="W plus B times A">
          <rect x="4" y="10" width={W} height={W} fill="var(--surface-2)" stroke="var(--ink-2)" />
          <text x={4 + W / 2} y={10 + W / 2 + 4} textAnchor="middle" className="lsv">W (frozen)</text>
          <text x={W + 16} y="90" className="lsv">+</text>
          <rect x={W + 34} y="10" width={bw} height={W} fill="var(--s2)" opacity="0.75" />
          <text x={W + 34 + bw / 2} y="166" textAnchor="middle" className="lsv">B</text>
          <rect x={W + 44 + bw} y="10" width={W} height={ah} fill="var(--s1)" opacity="0.75" />
          <text x={W + 44 + bw + W / 2} y={ah + 26} textAnchor="middle" className="lsv">A</text>
        </svg>
      </div>
      <div className="lora-out">
        <div><span className="muted small">Full update</span><span className="mono">{n(full)}</span></div>
        <div><span className="muted small">LoRA r({d}+{k})</span><span className="mono">{n(lora)}</span></div>
        <div><span className="muted small">Share trained</span><span className="mono">{((lora / full) * 100).toFixed(2)}%</span></div>
      </div>
      <figcaption className="chart-note">Toy sizes; move the sliders. In the project, LoRA r16 on ModernBERT trained 3,406,884 parameters against 149,041,956 for the full fine-tune.</figcaption>
      <style>{`
        .lora-grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.2fr);gap:1rem;align-items:center;margin-top:.6rem}
        .lora-ctls{display:grid;gap:.4rem}.lora-ctls label{display:grid;gap:.1rem}.lora-ctls input{accent-color:var(--accent)}
        .lora-svg{width:100%;height:auto}.lsv{font-size:11px;fill:var(--ink-2);font-family:var(--font-mono)}
        .lora-out{display:grid;grid-template-columns:repeat(3,1fr);gap:.6rem;margin-top:.6rem}
        .lora-out div{display:flex;flex-direction:column;background:var(--surface-2);border-radius:8px;padding:.4rem .6rem}
        @media(max-width:560px){.lora-grid{grid-template-columns:1fr}.lora-out{grid-template-columns:1fr}}
      `}</style>
    </figure>
  );
}
