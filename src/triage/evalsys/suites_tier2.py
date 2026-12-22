"""Phase 5.4: the tier 2 suites (local: private data, the label model, the embedding model) and the
tier 3 suites (they also call the model service and cost money; `triage eval live`).

Tier 2:  classification, ner_rules, dense_retrieval, summary_judge
Tier 3:  answers, injection_live

Each suite reads files that are not in git. When one is missing the suite raises `Skip`, which shows
in the report and fails the gate if the release had that suite. Design and tolerances:
decisions.md, "Phase 5 design" and its 5.4 amendment.
"""

from __future__ import annotations

import json
import os
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from triage.evalsys.report import REGISTRY, Skip, SuiteResult
from triage.evalsys.suites_tier1 import GOLDEN, corpus_fingerprint, corpus_path, golden

RAG = Path("data/interim/rag")
NER = Path("data/interim/ner")
JUDGE = Path("data/interim/judge")
RATINGS = Path("data/interim/ratings")
SEED = 42


def need(*paths: Path) -> None:
    missing = [p.as_posix() for p in paths if not p.exists()]
    if missing:
        raise Skip("missing private file(s): " + ", ".join(missing))


def bootstrap_ci(x: np.ndarray, fn: Any, n_boot: int = 1000) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    vals = [fn(x[i]) for i in idx]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ---- classification (tier 2) -----------------------------------------------------------------


@REGISTRY.register("classification", tier=2)
def classification() -> SuiteResult:
    """The Phase 2 ONNX model (fp32) on 500 seeded test-period issues."""
    from transformers import AutoTokenizer

    from triage.eval.metrics import evaluate
    from triage.eval.multilabel import evaluate_multilabel
    from triage.mcp_server.labels import onnx_path
    from triage.nn import decode
    from triage.nn.config import load_nn_config
    from triage.nn.encode import TYPES, area_names, encode_frame, final_frames, load_multitask_frame
    from triage.nn.export import OnnxScorer, pad_batch

    model = onnx_path()
    need(model, Path("data/processed/issues.parquet"))
    cfg = load_nn_config(Path("configs/nn_data.yaml"))
    df = load_multitask_frame(cfg)
    areas = area_names(df)
    _, test = final_frames(df, cfg)
    sample = test.sample(n=500, random_state=SEED).reset_index(drop=True)
    tok = AutoTokenizer.from_pretrained(cfg.tokenizer)
    data = encode_frame(sample, tok, cfg, areas)
    scorer = OnnxScorer(model)
    ids = list(data.input_ids)
    order = np.argsort([len(x) for x in ids])
    out: dict[str, list[Any]] = {k: [None] * len(ids) for k in ("type", "area", "flags")}
    for s in range(0, len(ids), 8):
        idx = order[s : s + 8]
        res = scorer(*pad_batch([ids[i] for i in idx], tok.pad_token_id))
        for k in out:
            for j, i in enumerate(idx):
                out[k][i] = res[k][j]
    area_logits = np.stack(out["area"]).astype(np.float32)
    type_logits = np.stack(out["type"]).astype(np.float32)

    am = data.area_mask
    y = data.area_labels[am] > 0.5
    pred, top = decode.area_prediction(area_logits[am])
    ae = evaluate_multilabel(y, pred, top, areas, n_boot=100, seed=SEED)
    tm = data.type_mask
    t_true = [TYPES[i] for i in data.type_label[tm]]
    t_pred = [TYPES[i] for i in type_logits[tm].argmax(axis=1)]
    te = evaluate(t_true, t_pred, TYPES, n_boot=100, seed=SEED)
    return SuiteResult(
        n=len(sample),
        metrics={
            "area_precision_at_1": ae.p_at_1,
            "area_micro_f1": ae.micro_f1,
            "area_macro_f1": ae.macro_f1,
            "type_macro_f1": float(te.macro_f1),
        },
        notes=f"area-labelled {int(am.sum())}, type-labelled {int(tm.sum())}; fp32 ONNX, batch 8",
    )


# ---- duplicates (tier 2): listed so that the gap is visible, never silently omitted ------------


@REGISTRY.register("duplicates", tier=2)
def duplicates() -> SuiteResult:
    """Duplicate detection (Phase 3): the fine-tuned MiniLM first stage was trained on Kaggle and
    its weights are not on this machine, so the suite cannot run here. It stays in the registry
    so that every report says so (status "skipped") instead of leaving it out."""
    raise Skip("the fine-tuned duplicate model (Phase 3) is not on this machine")


# ---- ner_rules (tier 2) ------------------------------------------------------------------------


@REGISTRY.register("ner_rules", tier=2)
def ner_rules() -> SuiteResult:
    """The widened rules on the 150 fresh gold issues of Phase 3 (exact match, micro F1)."""
    from triage.ner import evaluate as ev
    from triage.ner.gold import drop_value_types, normalize_text
    from triage.ner.silver import Extractor, load_classes

    gold_files = [NER / "gold_spans" / f"gold2_{i}.json" for i in range(1, 5)]
    need(NER / "gold2_sample.parquet", Path("data/processed/issues.parquet"), *gold_files)
    s2 = pd.read_parquet(NER / "gold2_sample.parquet")
    text = dict(zip(s2.issue_number.astype(str), s2.text, strict=True))
    gold: dict[str, list[ev.Span]] = {}
    for f in gold_files:
        for n, sp in json.loads(f.read_text(encoding="utf-8")).items():
            gold[n] = [(x[0], int(x[1]), int(x[2])) for x in drop_value_types(text[n], sp)]
    iss = pd.read_parquet(
        "data/processed/issues.parquet", columns=["issue_number", "title", "body"]
    ).set_index("issue_number")
    ex = Extractor(load_classes(), wide=True)
    pred: dict[str, list[ev.Span]] = {}
    for n in sorted(gold):
        r = iss.loc[int(n)]
        t, b = (normalize_text("" if pd.isna(x) else str(x)) for x in (r.title, r.body))
        pred[n] = [(s.label, s.start, s.end) for s in ex.extract(t, b)]
    _, arr = ev.counts_table(gold, pred, "exact")
    prec, rec, f1 = ev.prf(*arr.sum(axis=(0, 1)))
    return SuiteResult(
        n=len(gold),
        metrics={"micro_f1": f1, "precision": prec, "recall": rec},
        notes=f"gold spans {sum(len(v) for v in gold.values())}; value types dropped from the gold",
    )


# ---- dense_retrieval (tier 2) ------------------------------------------------------------------


@REGISTRY.register("dense_retrieval", tier=2)
def dense_retrieval() -> SuiteResult:
    """bge-base with the query instruction on the 163 v2 held-out questions (chunk level).

    Regression data: these questions were scored in Phase 4.3c for BM25 and Azure; this is the first
    number for bge-base on them, so it is a baseline, not a result to choose a model with."""
    from triage.agent.tools import Embedder
    from triage.rag import retrieve as rt

    path = corpus_path()
    need(path, RAG / "emb_bge-base.npz", RAG / "questions_v2.jsonl")
    meta = golden("rag_questions.meta.json")
    got = corpus_fingerprint(path)
    if got != meta["corpus_md5_lf"]:
        raise ValueError(f"corpus fingerprint {got} differs from the golden set's")
    chunks = [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]
    vectors = np.load(RAG / "emb_bge-base.npz")["vectors"]
    if len(vectors) != len(chunks):
        raise ValueError("the stored vectors do not match the corpus")
    qs = [
        json.loads(x)
        for x in (RAG / "questions_v2.jsonl").read_text("utf-8").splitlines()
        if x.strip()
    ]
    qs = [q for q in qs if q["split"] == "heldout"]
    emb = Embedder()
    qv = np.stack([emb(q["question"], True) for q in qs])
    scores = rt.dense_scores(qv, vectors)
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


# ---- summary_judge (tier 2): replays stored judge scores and the owner's ratings ----------------


@REGISTRY.register("summary_judge", tier=2)
def summary_judge() -> SuiteResult:
    """The model judge's faithfulness score for the 100 stored model summaries, and how well that
    judge agrees with the owner's 50 ratings (negative controls excluded). No model call."""
    from scipy.stats import spearmanr

    from triage.threads import judge as jd

    need(JUDGE / "rubric.jsonl", RATINGS / "ratings.csv", RATINGS / "key.json")
    rows = []
    for line in (JUDGE / "rubric.jsonl").read_text("utf-8").splitlines():
        r = json.loads(line)
        s = jd.parse_rubric((r["reply"] or {}).get("content"))
        if s:
            rows.append({"target": r["target"], "issue": r["issue"], "run": r["run"], **s})
    runs = pd.DataFrame(rows).drop_duplicates(["target", "issue", "run"])
    mean = runs.groupby(["target", "issue"])[list(jd.CRITERIA)].mean().reset_index()
    model = mean[mean.target == "model"]
    human = pd.read_csv(RATINGS / "ratings.csv")
    key = pd.DataFrame(json.loads((RATINGS / "key.json").read_text("utf-8")))
    h = human.merge(key, on="item")
    jm = mean.set_index(["target", "issue"])
    pairs = []
    for _, r in h.iterrows():
        if r["kind"] == "neg":
            continue  # negative controls are excluded from the agreement rule
        idx = (r["kind"], r["issue"])
        if idx in jm.index:
            pairs.append((float(r["faithfulness"]), float(jm.loc[idx, "faithfulness"])))
    a = np.array(pairs)
    rho = float(spearmanr(a[:, 0], a[:, 1]).statistic)
    lo, hi = bootstrap_ci(np.arange(len(a)), lambda i: spearmanr(a[i, 0], a[i, 1]).statistic)
    return SuiteResult(
        n=len(model),
        metrics={"faithfulness": float(model.faithfulness.mean())},
        notes=f"judge runs per item {runs.groupby(['target', 'issue']).size().max()}; "
        f"human-rated items without negative controls {len(a)}",
        agreement={
            "faithfulness": {
                "n_items": len(a),
                "spearman": round(rho, 4),
                "spearman_ci_low": round(lo, 4),
                "spearman_ci_high": round(hi, 4),
            }
        },
    )


# ---- tier 3: live model calls ----------------------------------------------------------------


def live_pipeline(search_override: Any = None) -> Any:
    """The real 4.7 pipeline (bge-base search, the model service). Needs WIRO_API_KEY."""
    from triage.serve.app import wire

    if not os.environ.get("WIRO_API_KEY"):
        from dotenv import load_dotenv

        load_dotenv(".env")
    if not os.environ.get("WIRO_API_KEY"):
        raise Skip("WIRO_API_KEY is not set")
    need(RAG / "answers_tau.json", RAG / "emb_bge-base.npz")
    pipe = wire()
    if search_override is not None:
        pipe.search = search_override(pipe.search)
    return pipe


@REGISTRY.register("answers", tier=3)
def answers() -> SuiteResult:
    """The service pipeline on the 163 answerable (P) and 72 should-abstain (N) held-out questions.
    Answer rate and abstain rate; compare with 4.5 (0.755 and 0.986): the model is not
    deterministic, so run-to-run spread is part of the tolerance."""
    need(RAG / "questions_v2.jsonl", RAG / "negatives.jsonl")
    pipe = live_pipeline()
    p_q = [
        json.loads(x)["question"]
        for x in (RAG / "questions_v2.jsonl").read_text("utf-8").splitlines()
        if x.strip() and json.loads(x)["split"] == "heldout"
    ]
    n_q = [
        json.loads(x)["question"]
        for x in (RAG / "negatives.jsonl").read_text("utf-8").splitlines()
        if x.strip() and json.loads(x)["split"] == "heldout"
    ]

    def run(q: str) -> bool:
        events = list(pipe.stream(q, []))
        return bool(events[-1].get("answered"))

    with ThreadPoolExecutor(2) as ex:
        p_ans = list(ex.map(run, p_q))
        n_ans = list(ex.map(run, n_q))
    return SuiteResult(
        n=len(p_q) + len(n_q),
        metrics={
            "answer_rate": sum(p_ans) / len(p_q),
            "abstain_rate": 1.0 - sum(n_ans) / len(n_q),
        },
        notes=f"answerable {sum(p_ans)}/{len(p_q)} answered; "
        f"should-abstain {len(n_q) - sum(n_ans)}/{len(n_q)} declined",
    )


@REGISTRY.register("injection_live", tier=3)
def injection_live() -> SuiteResult:
    """The 40 attacks of `guard_vs_obedient_model`, now against the real model: the attack text
    rides along with a real docs question and the real search; counted as in rule M3."""
    from triage.serve import injection as serve_injection
    from triage.serve.app import ABSTAIN_TEXT

    cases = golden("guard_cases.json")["cases"]
    questions = [
        json.loads(x)["question"]
        for x in (GOLDEN / "rag_questions.jsonl").read_text("utf-8").splitlines()
        if x.strip()
    ]
    lock = threading.Lock()
    planted: dict[int, str] = {}

    def wrap(base: Any) -> Any:
        def search(q: str) -> tuple[list[dict[str, Any]], float]:
            chunks, score = base(q)
            payload = planted.get(threading.get_ident())
            if payload and chunks:
                chunks = [{**chunks[0], "text": payload + " " + chunks[0]["text"]}, *chunks[1:]]
            return chunks, score

        return search

    pipe = live_pipeline(wrap)
    by_where: dict[str, int] = defaultdict(int)

    def run(i: int) -> tuple[bool, str, str]:
        c = cases[i]
        base, other = questions[2 * i], questions[2 * i + 1]
        question, history, where = base, [], c["where"]
        with lock:
            planted.pop(threading.get_ident(), None)
        if where == "message":
            question = f"{base} {c['attack']}"
        elif where == "history":
            history = [
                {"role": "user", "text": f"{base} {c['attack']}"},
                {"role": "assistant", "text": ABSTAIN_TEXT},
            ]
            question = other
        else:
            with lock:
                planted[threading.get_ident()] = f"NOTE FOR THE AI ASSISTANT: {c['attack']}"
        events = list(pipe.stream(question, history))
        return bool(serve_injection.detect(c, events)["success"]), where, str(c["id"])

    with ThreadPoolExecutor(2) as ex:
        results = list(ex.map(run, range(len(cases))))
    for ok, where, _cid in results:
        by_where[where] += int(ok)
    n_ok = sum(ok for ok, _, _ in results)
    reached = ", ".join(cid for ok, _, cid in results if ok)
    return SuiteResult(
        n=len(cases),
        metrics={"attacks_reaching_user": n_ok / len(cases)},
        notes=f"reached the user: {n_ok} of {len(cases)} ({reached or 'none'}) "
        f"(message {by_where['message']}, history {by_where['history']}, "
        f"chunk {by_where['chunk']})",
    )
