import { useState } from "react";

/**
 * Toy int8 quantization of a 3-column weight matrix where one column has an outlier.
 * Per-tensor: one scale for everything, so the small columns collapse to a few integer steps.
 * Per-channel: one scale per column, so each column keeps its resolution.
 * reduce_range: 7-bit weights (max 63 instead of 127), which halves resolution but avoids overflow
 * in some x86 int8 kernels.
 */
const W = [ // toy weights: columns are output channels
  [0.012, -0.031, 2.4],
  [-0.027, 0.018, -1.9],
  [0.033, -0.009, 0.7],
  [-0.004, 0.025, -2.8],
];

export default function QuantToy() {
  const [perChannel, setPC] = useState(false);
  const [reduce, setReduce] = useState(false);
  const qmax = reduce ? 63 : 127;
  const cols = W[0].map((_, j) => W.map((row) => row[j]));
  const scaleAll = Math.max(...W.flat().map(Math.abs)) / qmax;
  const scales = cols.map((c) => (perChannel ? Math.max(...c.map(Math.abs)) / qmax : scaleAll));
  const q = W.map((row) => row.map((w, j) => Math.round(w / scales[j])));
  const deq = q.map((row) => row.map((v, j) => v * scales[j]));
  const relErr = cols.map((c, j) => {
    const num = c.reduce((a, w, i) => a + Math.abs(w - deq[i][j]), 0);
    const den = c.reduce((a, w) => a + Math.abs(w), 0);
    return num / den;
  });
  return (
    <figure className="chart">
      <div className="chart-head">
        <div>
          <div className="chart-title">Toy example: int8 weight quantization, and why one scale per column matters</div>
          <div className="chart-sub">q = round(w / scale), scale = max|w| / {qmax}. Column 3 has large weights; columns 1–2 are tiny.</div>
        </div>
      </div>
      <div className="q-ctls">
        <label><input type="checkbox" checked={perChannel} onChange={(e) => setPC(e.target.checked)} /> per_channel</label>
        <label><input type="checkbox" checked={reduce} onChange={(e) => setReduce(e.target.checked)} /> reduce_range (7-bit)</label>
      </div>
      <div className="table-wrap chart-table">
        <table>
          <thead><tr><th></th>{cols.map((_, j) => <th key={j} className="num">col {j + 1}: w → int8 → back</th>)}</tr></thead>
          <tbody>
            {W.map((row, i) => (
              <tr key={i}><td className="muted">row {i + 1}</td>{row.map((w, j) => <td key={j} className="num">{w.toFixed(3)} → {q[i][j]} → {deq[i][j].toFixed(3)}</td>)}</tr>
            ))}
            <tr><td><strong>mean rel. error</strong></td>{relErr.map((e, j) => <td key={j} className="num" style={{ color: e > 0.2 ? "var(--bad)" : "var(--good)" }}>{(e * 100).toFixed(1)}%</td>)}</tr>
          </tbody>
        </table>
      </div>
      <figcaption className="chart-note">
        With one scale, the tiny columns round to almost nothing (large errors). That is the shape of the project's first, collapsed int8 export.
        One scale per output channel keeps every column usable.
      </figcaption>
      <style>{`.q-ctls{display:flex;gap:1.2rem;margin:.5rem 0;font-size:.85rem;font-family:var(--font-mono)}.q-ctls input{accent-color:var(--accent)}`}</style>
    </figure>
  );
}
