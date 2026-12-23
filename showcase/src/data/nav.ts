export type NavItem = { href: string; label: string; tag?: string; status?: "done" | "planned" };
export type NavGroup = { title: string; items: NavItem[] };

const base = import.meta.env.BASE_URL.replace(/\/$/, "");
export const url = (path: string) => `${base}${path}`;

export const NAV: NavGroup[] = [
  {
    title: "Start here",
    items: [
      { href: "/", label: "Overview", tag: "00" },
      { href: "/architecture/", label: "Architecture", tag: "01" },
    ],
  },
  {
    title: "The build, phase by phase",
    items: [
      { href: "/phase-0-data/", label: "Phase 0 · Data", tag: "P0", status: "done" },
      { href: "/phase-1-baselines/", label: "Phase 1 · Baselines", tag: "P1", status: "done" },
      { href: "/phase-2-deep-learning/", label: "Phase 2 · Fine-tuning", tag: "P2", status: "done" },
      { href: "/phase-3-duplicates/", label: "Phase 3 · Duplicates", tag: "P3a", status: "done" },
      { href: "/phase-3-ner/", label: "Phase 3 · NER", tag: "P3b", status: "done" },
      { href: "/phase-3-summarization/", label: "Phase 3 · Summaries", tag: "P3c", status: "done" },
      { href: "/phase-4-rag/", label: "Phase 4 · RAG answers", tag: "P4a", status: "done" },
      { href: "/phase-4-agent-service-mcp/", label: "Phase 4 · Agent, API, MCP", tag: "P4b", status: "done" },
      { href: "/phase-5-evaluation/", label: "Phase 5 · Eval gates in CI", tag: "P5", status: "done" },
      { href: "/phase-6-serving/", label: "Phase 6 · Serving & deploy", tag: "P6", status: "done" },
      { href: "/phase-7-observability/", label: "Phase 7 · Observability", tag: "P7", status: "done" },
      { href: "/phase-8-monitoring/", label: "Phase 8 · Monitoring & retraining", tag: "P8", status: "done" },
      { href: "/phase-9-write-up/", label: "Phase 9 · Write-up & CV lines", tag: "P9", status: "done" },
    ],
  },
  {
    title: "Concept library",
    items: [
      { href: "/concepts/", label: "All concepts", tag: "C" },
      { href: "/concepts/metrics-and-statistics/", label: "Metrics & statistics", tag: "C1" },
      { href: "/concepts/classical-text-ml/", label: "Classical text ML", tag: "C2" },
      { href: "/concepts/transformers-and-finetuning/", label: "Transformers & fine-tuning", tag: "C3" },
      { href: "/concepts/embeddings-and-retrieval/", label: "Embeddings & retrieval", tag: "C4" },
      { href: "/concepts/information-extraction/", label: "Information extraction", tag: "C5" },
      { href: "/concepts/llm-systems-and-safety/", label: "LLM systems & safety", tag: "C6" },
      { href: "/concepts/mlops-and-deployment/", label: "MLOps, serving & deployment", tag: "C7" },
      { href: "/concepts/observability/", label: "Observability & monitoring", tag: "C8" },
      { href: "/concepts/ml-monitoring/", label: "ML in production", tag: "C9" },
    ],
  },
  {
    title: "How to defend it",
    items: [
      { href: "/methodology/", label: "Methodology & rigor", tag: "M" },
      { href: "/interview/", label: "Interview prep", tag: "Q" },
      { href: "/glossary/", label: "Glossary", tag: "G" },
    ],
  },
  {
    title: "The record",
    items: [
      { href: "/decisions/", label: "Decision log", tag: "D" },
      { href: "/results/", label: "Results ledger", tag: "R" },
      { href: "/roadmap/", label: "Open items & next steps", tag: "→" },
    ],
  },
];

export const FLAT: NavItem[] = NAV.flatMap((g) => g.items);
