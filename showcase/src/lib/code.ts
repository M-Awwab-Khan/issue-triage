import fs from "node:fs";
import path from "node:path";

/** Repository root: the nearest parent of the working directory that holds docs/results.md.
 *  (import.meta.url is not usable here: it points into the bundle at build time.) */
function findRoot(): string {
  let dir = process.cwd();
  for (let i = 0; i < 6; i++) {
    if (fs.existsSync(path.join(dir, "docs", "results.md"))) return dir;
    dir = path.dirname(dir);
  }
  throw new Error("showcase: could not find the repository root (docs/results.md) above " + process.cwd());
}
export const REPO_ROOT = findRoot();

const indentOf = (s: string) => s.length - s.trimStart().length;

/**
 * Find a Python `def`/`class` by name (dotted for methods, e.g. "Cls.method") and
 * return its 1-based inclusive line range, decorators included.
 */
export function extractSymbol(lines: string[], symbol: string): [number, number] | null {
  const parts = symbol.split(".");
  let lo = 0, hi = lines.length; // search window (0-based, exclusive hi)
  let found: [number, number] | null = null;
  for (const name of parts) {
    const re = new RegExp(`^(\\s*)(async\\s+)?(def|class)\\s+${name}\\b`);
    let s = -1;
    for (let i = lo; i < hi; i++) if (re.test(lines[i])) { s = i; break; }
    if (s < 0) return null;
    const ind = indentOf(lines[s]);
    // the signature may span lines; the body ends at the first non-blank line at <= indent
    let e = s + 1;
    let inSignature = !/:\s*(#.*)?$/.test(lines[s]);
    while (e < hi) {
      const l = lines[e];
      if (inSignature) { if (/:\s*(#.*)?$/.test(l)) inSignature = false; e++; continue; }
      if (l.trim() !== "" && indentOf(l) <= ind) break;
      e++;
    }
    while (e > s + 1 && lines[e - 1].trim() === "") e--;
    let d = s;
    while (d > 0 && /^\s*@/.test(lines[d - 1])) d--;
    found = [d + 1, e];
    lo = s + 1; hi = e;
  }
  return found;
}
