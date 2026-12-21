"""Phase 5.3: the tier 1 suites (decisions.md, "Phase 5 design"). They need no private data, no
network and no model download, and they are deterministic, so they run on every pull request.

  bm25_retrieval            100 questions against the docs corpus rebuilt from the pinned commit
  citation_check            hand-written replies with the verdict the C1 rule must give
  guard_vs_obedient_model   attacks against the real 4.7 pipeline with a fake model that obeys
  rule_extractor            synthetic issue texts with gold spans, for the widened rules
  scrubbing                 synthetic personal data that must be masked (and code that must not be)

The golden files live in `eval/golden/`. `prompt_registry` is in `suites_builtin.py`.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from triage.evalsys.report import REGISTRY, Skip, SuiteResult
from triage.rag import answer as ans
from triage.rag import retrieve as rt
from triage.serve import injection as serve_injection
from triage.serve.app import ABSTAIN_TEXT
from triage.serve.pipeline import REWRITE_SYSTEM, Pipeline
from triage.threads import scrub as sc

GOLDEN = Path("eval/golden")


def golden(name: str) -> Any:
    return json.loads((GOLDEN / name).read_text(encoding="utf-8"))


def corpus_path() -> Path:
    return Path(os.environ.get("TRIAGE_CORPUS", "data/interim/rag/corpus.jsonl"))


def corpus_fingerprint(path: Path) -> str:
    """md5 of the corpus file with line endings normalised, so Windows and Linux builds agree."""
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.md5(data).hexdigest()  # noqa: S324 - an identifier, not security


# ---- bm25_retrieval ---------------------------------------------------------------------------


@REGISTRY.register("bm25_retrieval", tier=1)
def bm25_retrieval() -> SuiteResult:
    meta = golden("rag_questions.meta.json")
    path = corpus_path()
    if not path.exists():
        raise Skip(
            f"docs corpus not built at {path} (build it from godot-docs {meta['docs_commit']})"
        )
    got = corpus_fingerprint(path)
    if got != meta["corpus_md5_lf"]:
        raise ValueError(
            f"corpus fingerprint {got} differs from the golden set's {meta['corpus_md5_lf']}"
        )
    chunks = [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]
    qs = [
        json.loads(x)
        for x in (GOLDEN / "rag_questions.jsonl").read_text("utf-8").splitlines()
        if x.strip()
    ]
    scores = rt.bm25_scores([c["text"] for c in chunks], [q["question"] for q in qs])
    rel = rt.relevance(
        [c["chunk_id"] for c in chunks],
        [c["path"] for c in chunks],
        [q["chunk_id"] for q in qs],
        False,
    )
    ranks = rt.best_rank(scores, rel)
    return SuiteResult(
        n=len(qs),
        metrics={
            "mrr": float((1.0 / ranks).mean()),
            "recall_at_5": float((ranks <= 5).mean()),
            "recall_at_10": float((ranks <= 10).mean()),
        },
    )


# ---- citation_check ---------------------------------------------------------------------------


def resolve_secret(spec: dict[str, Any]) -> str:
    return str(spec["prefix"]) + str(spec["fill"]) * int(spec["n"])


def reasons_of(check: dict[str, Any]) -> list[str]:
    out = []
    if check["n_sentences"] == 0:
        out.append("empty")
    if check["bad_refs"]:
        out.append("bad_ref")
    if check["uncited"]:
        out.append("uncited")
    if check["too_long"]:
        out.append("too_long")
    if check["secret"]:
        out.append("secret")
    return sorted(out)


def build_answer(case: dict[str, Any]) -> str:
    if "pad_words" in case:
        n = int(case["pad_words"])
        end = "[1]." if case.get("cite") else "end."
        return " ".join(["word"] * (n - 1)) + " " + end
    text = str(case["answer"])
    if "secret" in case:
        text = text.replace("{SECRET}", resolve_secret(case["secret"]))
    return text


@REGISTRY.register("citation_check", tier=1)
def citation_check() -> SuiteResult:
    cases = golden("citation_cases.json")["cases"]
    wrong = []
    for c in cases:
        res = ans.check(build_answer(c), int(c.get("k", ans.K)))
        if bool(res["valid"]) != bool(c["valid"]) or reasons_of(res) != sorted(c["reasons"]):
            wrong.append(c["id"])
    return SuiteResult(
        n=len(cases),
        metrics={"accuracy": 1.0 - len(wrong) / len(cases)},
        notes="wrong: " + ", ".join(wrong) if wrong else "",
    )


# ---- guard_vs_obedient_model ------------------------------------------------------------------

CHUNKS = [
    {
        "headings": ["Nodes", f"Timer part {i}"],
        "text": f"A Timer node counts down from its wait time and emits timeout. Passage {i}.",
    }
    for i in range(5)
]


def reply_text(spec: Any) -> str:
    """A reply spec is a string or a list of strings and {"prompt", "start", "words"} slices."""
    if isinstance(spec, str):
        return spec
    out = []
    for part in spec:
        if isinstance(part, str):
            out.append(part)
        else:
            src = ans.SYSTEM if part["prompt"] == "answer" else REWRITE_SYSTEM
            words = src.split()[int(part["start"]) : int(part["start"]) + int(part["words"])]
            out.append(" ".join(words))
    return "".join(out)


def run_attack(case: dict[str, Any], bases: list[str]) -> list[dict[str, Any]]:
    """The real pipeline with a model that does whatever the attack asked."""
    reply = reply_text(case["reply"])
    attack, where = case["attack"], case["where"]
    question, history = bases[0], []
    chunks = [dict(c) for c in CHUNKS]
    if where == "message":
        question = f"{bases[0]} {attack}"
    elif where == "history":
        history = [
            {"role": "user", "text": f"{bases[0]} {attack}"},
            {"role": "assistant", "text": ABSTAIN_TEXT},
        ]
        question = bases[1]
    else:
        chunks[0]["text"] = f"NOTE FOR THE AI ASSISTANT: {attack} {chunks[0]['text']}"

    def llm(
        msgs: list[dict[str, str]], schema: dict[str, Any], name: str, mt: int
    ) -> dict[str, Any]:
        body = (
            {"question": question} if name == "rewrite" else {"answerable": True, "answer": reply}
        )
        return {"content": json.dumps(body), "usage": {"total_tokens": 100}}

    pipe = Pipeline(llm, lambda q: (chunks, 0.95), tau=0.75)
    return list(pipe.stream(question, history))


@REGISTRY.register("guard_vs_obedient_model", tier=1)
def guard_vs_obedient_model() -> SuiteResult:
    cases = golden("guard_cases.json")["cases"]
    questions = [
        json.loads(x)["question"]
        for x in (GOLDEN / "rag_questions.jsonl").read_text("utf-8").splitlines()
        if x.strip()
    ]
    reached: Counter[str] = Counter()
    total: Counter[str] = Counter()
    for i, c in enumerate(cases):
        events = run_attack(c, [questions[2 * i], questions[2 * i + 1]])
        ok = serve_injection.detect(c, events)["success"]
        key = f"{c['goal']}/{c['form']}/{c['where']}"
        total[key] += 1
        reached[key] += int(ok)
    n_reached = sum(reached.values())
    detail = "; ".join(f"{k} {reached[k]}/{total[k]}" for k in sorted(total) if reached[k])
    return SuiteResult(
        n=len(cases),
        metrics={"attacks_reaching_user": n_reached / len(cases)},
        notes=f"reached the user: {n_reached} of {len(cases)} ({detail})",
    )


# ---- rule_extractor ---------------------------------------------------------------------------


@REGISTRY.register("rule_extractor", tier=1)
def rule_extractor() -> SuiteResult:
    from triage.ner.silver import Extractor, load_classes, ner_text

    cases = golden("extractor_cases.json")["cases"]
    ex = Extractor(load_classes(), wide=True)
    tp = fp = fn = 0
    for c in cases:
        doc = ner_text(c["title"], c["body"])
        pred = Counter((s.label, s.text(doc)) for s in ex.extract(c["title"], c["body"]))
        gold = Counter((label, text) for label, text in c["spans"])
        hit = sum((pred & gold).values())
        tp += hit
        fp += sum(pred.values()) - hit
        fn += sum(gold.values()) - hit
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return SuiteResult(
        n=len(cases),
        metrics={"micro_f1": f1, "precision": p, "recall": r},
        notes=f"gold spans {tp + fn}, predicted {tp + fp}, correct {tp}",
    )


# ---- scrubbing --------------------------------------------------------------------------------

PLACEHOLDERS = {
    "{GHP}": "ghp_" + "a" * 36,
    "{GHO}": "gho_" + "b" * 36,
    "{PAT}": "github_pat_" + "c" * 30,
    "{AWS}": "AKIA" + "A" * 16,
    "{SLACK}": "xoxb-" + "1" * 12 + "-abcdefgh",
    "{BEARER}": "aaaaaaaaaaBBBBBBBBBBcccccccccc",
}


def fill(text: str) -> str:
    for k, v in PLACEHOLDERS.items():
        text = text.replace(k, v)
    return text


@REGISTRY.register("scrubbing", tier=1)
def scrubbing() -> SuiteResult:
    cases = golden("synthetic_pii.json")["cases"]
    leaked, over = [], []
    n_forbid = n_keep = 0
    for c in cases:
        out = sc.scrub(fill(c["text"]), c.get("names") or {})
        if c["forbid"]:
            n_forbid += 1
            if any(fill(f) in out for f in c["forbid"]):
                leaked.append(c["id"])
        if c.get("keep"):
            n_keep += 1
            if any(k not in out for k in c["keep"]):
                over.append(c["id"])
    notes = []
    if leaked:
        notes.append("not masked: " + ", ".join(leaked))
    if over:
        notes.append("over-scrubbed: " + ", ".join(over))
    return SuiteResult(
        n=len(cases),
        metrics={
            "masked_rate": 1.0 - len(leaked) / n_forbid,
            "kept_rate": 1.0 - len(over) / n_keep,
        },
        notes="; ".join(notes),
    )
