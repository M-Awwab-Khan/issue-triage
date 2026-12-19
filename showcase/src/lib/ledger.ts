import fs from "node:fs";
import path from "node:path";
import { marked } from "marked";
import { REPO_ROOT } from "./code";

export type Entry = { date: string; title: string; phase: string; html: string; text: string; slug: string };

function phaseOf(date: string, title: string, body: string): string {
  const m = title.match(/Phase\s*(\d)/i);
  if (m) return `P${m[1]}`;
  const t = (title + " " + body.slice(0, 400)).toLowerCase();
  if (/\b(ner|duplicate|dedup|rerank|summar|judge|injection|wiro|bi-encoder|minilm)\b/.test(t)) return "P3";
  if (/\b(modernbert|lora|d1|system one|onnx|calibration|threshold|replay|kaggle|e5)\b/.test(t)) return "P2";
  if (/\b(baseline|split|logistic|blas|label scheme|area becomes)\b/.test(t)) return "P1";
  if (date <= "2026-12-13") return "P0";
  return "—";
}

/** Split a results.md / decisions.md file into entries at `## YYYY-MM-DD · …` headings. */
export function readLedger(file: "results" | "decisions"): Entry[] {
  const src = fs.readFileSync(path.join(REPO_ROOT, "docs", `${file}.md`), "utf-8").replace(/\r\n/g, "\n");
  const parts = src.split(/^## /m).slice(1);
  const out: Entry[] = [];
  for (const part of parts) {
    const nl = part.indexOf("\n");
    const head = part.slice(0, nl).trim();
    const body = part.slice(nl + 1).replace(/\n---\s*$/m, "").trim();
    const m = head.match(/^(\d{4}-\d{2}-\d{2})\s*·\s*(.*)$/);
    if (!m) continue; // format template, "Open decisions" etc.
    const [, date, title] = m;
    const html = marked.parse(body, { async: false }) as string;
    out.push({
      date,
      title,
      phase: phaseOf(date, title, body),
      html,
      text: (title + " " + body).toLowerCase(),
      slug: `${date}-${title.toLowerCase().replace(/[^a-z0-9]+/g, "-").slice(0, 60)}`,
    });
  }
  return out;
}
