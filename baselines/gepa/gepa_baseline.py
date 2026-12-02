#!/usr/bin/env python3
"""
GEPA baseline for BT-APE (TOSEM-2026-0771 revision).

Runs GEPA (Agrawal et al., 2025; gepa>=0.1.4) under the same protocol as
BT-APE and PE2 (paper Appendix D; PE2 in Appendix C):

  * identical 30/30/40 pool/val/test split (or a split file shared with BT-APE)
  * only the class definitions are optimised; system prompt and zero-shot
    scaffold (Appendix H.1, H.2.1) stay fixed
  * the same 7-8B model is both task LM and reflection LM
  * every classification uses 3-run majority voting at temperature 0
  * GEPA reflects on minibatches of 4 examples from D_pool (= BT-APE batch size)
  * GEPA's Pareto set is tracked on D_val; Merge is disabled
  * budget: total example evaluations matched to what BT-APE spends in
    N_max = 20 iterations (see budget_bt_ape_equivalent)
  * final prompt chosen by validation weighted-F1 (same criterion as BT-APE),
    scored once on D_test

Outputs a JSON with test wF1 / macro-F1 / per-class F1 and cost metrics
(input/output tokens and wall-clock, split into candidate generation vs. the
full loop), plus a CSV of every candidate explored.

Usage (vLLM or Ollama, OpenAI-compatible endpoint):
  python gepa_baseline.py --data promise_nfr.csv --positive F \
      --model meta-llama/Meta-Llama-3-8B-Instruct \
      --base-url http://localhost:8000/v1 --seed 0 --out results/

  python gepa_baseline.py --data toy.csv --positive F --backend mock   # dry run
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------
# Prompts: copied from the paper, Appendix H (fixed scaffold)
# --------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "As an expert system for classifying software requirements, your task is to "
    "carefully analyze each given requirement and assign it to exactly one of the "
    "following classes:\n{classes}\n"
    "Output only the label of the class that corresponds to the appropriate class. "
    "Do not provide any additional text, definitions, or justification."
)
ZERO_SHOT_PROMPT = (
    "Definitions:\n{definitions}\n\nRequirement: {text}\n\n"
    'Using the Definitions above, classify the requirement and provide the final '
    'label in the format: "Label: {{class}}".'
)
# Reflection prompt: GEPA's own default template (left unchanged on purpose,
# so the baseline is GEPA as published, not a BT-APE-flavoured variant).
REFLECTION_TEMPLATE = None


# --------------------------------------------------------------------------
# LLM client with token / time accounting
# --------------------------------------------------------------------------
@dataclass
class CostLog:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0

    def add(self, i: int, o: int, s: float) -> None:
        self.calls += 1
        self.input_tokens += i
        self.output_tokens += o
        self.seconds += s

    def as_dict(self) -> dict[str, Any]:
        return {"calls": self.calls, "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens, "seconds": round(self.seconds, 2)}


class LLM:
    """OpenAI-compatible chat client (vLLM / Ollama). backend='mock' for dry runs."""

    def __init__(self, model: str, base_url: str, api_key: str = "EMPTY",
                 backend: str = "openai", max_tokens: int = 1024, timeout: int = 300):
        self.model, self.base_url, self.api_key = model, base_url.rstrip("/"), api_key
        self.backend, self.max_tokens, self.timeout = backend, max_tokens, timeout

    def chat(self, messages: list[dict[str, str]], log: CostLog, max_tokens: int | None = None) -> str:
        t0 = time.perf_counter()
        if self.backend == "mock":
            text, i, o = _mock_reply(messages)
        else:
            import requests
            r = requests.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "messages": messages, "temperature": 0.0,
                      "max_tokens": max_tokens or self.max_tokens},
                timeout=self.timeout,
            )
            r.raise_for_status()
            js = r.json()
            text = js["choices"][0]["message"]["content"] or ""
            u = js.get("usage") or {}
            i, o = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
        log.add(i, o, time.perf_counter() - t0)
        return text


def _mock_reply(messages: list[dict[str, str]]) -> tuple[str, int, int]:
    """Toy model: label = class whose definition shares most words with the
    requirement. Lets the whole pipeline run without a GPU."""
    user = messages[-1]["content"]
    n_in = sum(len(m["content"].split()) for m in messages)
    if "Requirement:" in user and "Definitions:" in user:
        defs = user.split("Definitions:")[1].split("Requirement:")[0]
        req = set(re.findall(r"[a-z]+", user.split("Requirement:")[1].lower()))
        best, score = None, -1
        for line in defs.splitlines():
            if ":" not in line:
                continue
            name, body = line.split(":", 1)
            s = len(req & set(re.findall(r"[a-z]+", body.lower())))
            if s > score:
                best, score = name.strip(), s
        if random.random() < 0.1:  # a little run-to-run noise
            return "Label: ???", n_in, 3
        return f"Label: {best}", n_in, 3
    # reflection call: append words from failed requirements to definitions
    cur = user.split("```")[1].strip()
    side = user.split("```")[3]
    new = cur
    for m in re.finditer(r"### Requirement\n(.*?)\n.*?true class is ([\w-]+)", side, re.S):
        words = " ".join(re.findall(r"[a-z]{5,}", m.group(1).lower())[:4])
        new = re.sub(rf"^({re.escape(m.group(2))}:.*)$", lambda x: f"{x.group(1)} {words}",
                     new, count=1, flags=re.M)
    out = f"```\n{new}\n```"
    return out, n_in, len(out.split())


# --------------------------------------------------------------------------
# Classification with 3-run majority voting
# --------------------------------------------------------------------------
def parse_label(text: str, classes: list[str]) -> str | None:
    m = re.search(r"Label:\s*(.+)", text, re.I)
    tail = (m.group(1) if m else text).strip().strip('"*. ').lower()
    # longest class first, so "Non-Functional" is not read as "Functional"
    for c in sorted(classes, key=len, reverse=True):
        if tail.startswith(c.lower()):
            return c
    for c in sorted(classes, key=len, reverse=True):
        if re.search(rf"(?<![\w-]){re.escape(c.lower())}(?![\w-])", tail):
            return c
    return None


@dataclass
class Classifier:
    llm: LLM
    classes: list[str]
    votes: int = 3
    disagreements: int = 0   # runs not unanimous (answers R1's question)
    voted: int = 0

    def classify(self, definitions: str, text: str, log: CostLog) -> tuple[str, list[str | None]]:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT.format(classes="\n".join(self.classes))},
                {"role": "user", "content": ZERO_SHOT_PROMPT.format(definitions=definitions, text=text)}]
        runs = [parse_label(self.llm.chat(msgs, log, max_tokens=20), self.classes) for _ in range(self.votes)]
        self.voted += 1
        if len(set(runs)) > 1:
            self.disagreements += 1
        counts = Counter(r for r in runs if r is not None)
        label = counts.most_common(1)[0][0] if counts else "UNPARSED"
        return label, runs


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def f1_report(y_true: list[str], y_pred: list[str], classes: list[str]) -> dict[str, Any]:
    per, n = {}, len(y_true)
    for c in classes:
        tp = sum(t == c and p == c for t, p in zip(y_true, y_pred))
        fp = sum(t != c and p == c for t, p in zip(y_true, y_pred))
        fn = sum(t == c and p != c for t, p in zip(y_true, y_pred))
        p_ = tp / (tp + fp) if tp + fp else 0.0
        r_ = tp / (tp + fn) if tp + fn else 0.0
        per[c] = {"f1": 2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0.0,
                  "support": sum(t == c for t in y_true)}
    wf1 = sum(per[c]["f1"] * per[c]["support"] for c in classes) / n if n else 0.0
    mf1 = sum(per[c]["f1"] for c in classes) / len(classes)
    acc = sum(t == p for t, p in zip(y_true, y_pred)) / n if n else 0.0
    return {"weighted_f1": wf1, "macro_f1": mf1, "accuracy": acc,
            "per_class_f1": {c: per[c]["f1"] for c in classes}}


# --------------------------------------------------------------------------
# GEPA adapter
# --------------------------------------------------------------------------
@dataclass
class Example:
    id: int
    text: str
    label: str


class DefinitionsAdapter:
    """GEPAAdapter: candidate = {'definitions': str}; score = 1 if voted label correct."""

    propose_new_texts = None   # use GEPA's own reflective proposer

    def __init__(self, clf: Classifier, cls_log: CostLog):
        self.clf, self.cls_log = clf, cls_log
        self.preds: dict[str, dict[int, str]] = {}   # definitions -> {example id: label}

    def evaluate(self, batch, candidate, capture_traces=False):
        from gepa.core.adapter import EvaluationBatch
        defs = candidate["definitions"]
        outs, scores, trajs = [], [], []
        for ex in batch:
            label, runs = self.clf.classify(defs, ex.text, self.cls_log)
            self.preds.setdefault(defs, {})[ex.id] = label
            ok = float(label == ex.label)
            outs.append(label)
            scores.append(ok)
            trajs.append({"text": ex.text, "true": ex.label, "pred": label, "runs": runs})
        return EvaluationBatch(outputs=outs, scores=scores,
                               trajectories=trajs if capture_traces else None)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        # Same information BT-APE and PE2 give their proposer: text, true, predicted.
        recs = []
        for t in eval_batch.trajectories:
            fb = ("Correct." if t["pred"] == t["true"] else
                  f"Incorrect: the true class is {t['true']}, but the assistant predicted {t['pred']}.")
            recs.append({"Inputs": {"Requirement": t["text"]},
                         "Generated Outputs": f"Label: {t['pred']}",
                         "Feedback": fb})
        return {c: recs for c in components_to_update}


# --------------------------------------------------------------------------
# Data and splits
# --------------------------------------------------------------------------
def load_csv(path: str, text_col: str | None, label_col: str | None) -> list[tuple[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    cols = list(rows[0].keys())
    tc, lc = text_col or cols[0], label_col or cols[-1]   # text first, label last (as in the tool)
    return [(r[tc], r[lc]) for r in rows]


def make_splits(n: int, labels: list[str], seed: int, split_file: str | None) -> dict[str, list[int]]:
    """Stratified 30/30/40. Pass --split-file to reuse BT-APE's exact indices."""
    if split_file:
        js = json.loads(Path(split_file).read_text())
        return {k: js[k] for k in ("pool", "val", "test")}
    rng = random.Random(seed)
    by_cls: dict[str, list[int]] = {}
    for i, y in enumerate(labels):
        by_cls.setdefault(y, []).append(i)
    out = {"pool": [], "val": [], "test": []}
    for idx in by_cls.values():
        rng.shuffle(idx)
        a, b = round(0.3 * len(idx)), round(0.6 * len(idx))
        out["pool"] += idx[:a]; out["val"] += idx[a:b]; out["test"] += idx[b:]
    return out


def budget_bt_ape_equivalent(n_pool: int, n_val: int, n_max: int = 20) -> int:
    """Example evaluations BT-APE performs in N_max iterations:
    initial val scoring + per iteration (val scoring + D_pool re-classification).
    Each evaluation is 3 voted LLM calls in both methods."""
    return (n_max + 1) * n_val + n_max * n_pool


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="CSV, text column first and label column last")
    ap.add_argument("--text-col"); ap.add_argument("--label-col")
    ap.add_argument("--positive", required=True, help="positive class value in the label column")
    ap.add_argument("--class-names", nargs=2, metavar=("POS", "NEG"),
                    help="names shown to the LLM (default: label values)")
    ap.add_argument("--definitions", help="text file with initial definitions, one 'Class: ...' per line")
    ap.add_argument("--model", default="mock")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--backend", choices=["openai", "mock"], default="openai")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-file", help="JSON {pool:[..], val:[..], test:[..]} shared with BT-APE/PE2")
    ap.add_argument("--n-max", type=int, default=20, help="BT-APE iterations to match")
    ap.add_argument("--budget", type=int, help="override max_metric_calls")
    ap.add_argument("--minibatch", type=int, default=4)
    ap.add_argument("--votes", type=int, default=3)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    random.seed(a.seed)
    raw = load_csv(a.data, a.text_col, a.label_col)
    neg_value = next(y for _, y in raw if y != a.positive)
    pos_name, neg_name = a.class_names or (a.positive, neg_value)
    to_name = lambda y: pos_name if y == a.positive else neg_name
    data = [Example(i, t, to_name(y)) for i, (t, y) in enumerate(raw)]
    classes = [pos_name, neg_name]

    sp = make_splits(len(data), [e.label for e in data], a.seed, a.split_file)
    pool, val, test = ([data[i] for i in sp[k]] for k in ("pool", "val", "test"))
    seed_defs = (Path(a.definitions).read_text().strip() if a.definitions else
                 f"{pos_name}: requirements that belong to the {pos_name} class.\n"
                 f"{neg_name}: requirements that do not belong to the {pos_name} class.")

    llm = LLM(a.model, a.base_url, a.api_key, a.backend)
    cls_log, gen_log = CostLog(), CostLog()
    clf = Classifier(llm, classes, a.votes)
    adapter = DefinitionsAdapter(clf, cls_log)
    reflection_lm = lambda prompt: llm.chat(
        [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt, gen_log)
    budget = a.budget or budget_bt_ape_equivalent(len(pool), len(val), a.n_max)

    import gepa
    t0 = time.perf_counter()
    res = gepa.optimize(
        seed_candidate={"definitions": seed_defs},
        trainset=pool, valset=val, adapter=adapter,
        reflection_lm=reflection_lm,
        reflection_prompt_template=REFLECTION_TEMPLATE,
        reflection_minibatch_size=a.minibatch,
        candidate_selection_strategy="pareto",
        use_merge=False,                  # Merge degraded Qwen3-8B in the GEPA paper
        max_metric_calls=budget,
        seed=a.seed,
        skip_perfect_score=False,
        display_progress_bar=False,
        run_dir=str(Path(a.out) / f"gepa_run_seed{a.seed}"),
    )
    opt_seconds = time.perf_counter() - t0

    # Select by validation weighted-F1 (BT-APE's criterion), using predictions
    # already produced during GEPA's own validation runs (no extra LLM calls).
    val_ids = [e.id for e in val]
    y_val = [e.label for e in val]
    rows = []
    for k, cand in enumerate(res.candidates):
        p = adapter.preds.get(cand["definitions"], {})
        if all(i in p for i in val_ids):
            m = f1_report(y_val, [p[i] for i in val_ids], classes)
            rows.append({"idx": k, "parents": res.parents[k], "val_acc": res.val_aggregate_scores[k],
                         "val_wf1": m["weighted_f1"], "definitions": cand["definitions"]})
    best = max(rows, key=lambda r: (r["val_wf1"], r["val_acc"]))

    test_log = CostLog()
    y_pred = [clf.classify(best["definitions"], e.text, test_log)[0] for e in test]
    test_m = f1_report([e.label for e in test], y_pred, classes)

    loop = CostLog(cls_log.calls + gen_log.calls, cls_log.input_tokens + gen_log.input_tokens,
                   cls_log.output_tokens + gen_log.output_tokens, opt_seconds)
    out = {
        "method": "GEPA", "gepa_version": getattr(gepa, "__version__", "0.1.4"),
        "data": a.data, "model": a.model, "seed": a.seed, "classes": classes,
        "split_sizes": {k: len(v) for k, v in sp.items()},
        "budget_max_metric_calls": budget, "metric_calls_used": res.total_metric_calls,
        "n_candidates": len(res.candidates), "best_candidate_idx": best["idx"],
        "best_val_wf1": best["val_wf1"], "best_val_acc": best["val_acc"],
        "test": test_m,
        "cost": {
            "candidate_generation": gen_log.as_dict(),        # reflection / proposer calls
            "classification_in_loop": cls_log.as_dict(),     # D_pool minibatches + D_val scoring
            "full_optimization_loop": loop.as_dict(),        # both, wall-clock of the whole run
            "final_test_evaluation": test_log.as_dict(),
        },
        "voting_disagreement_rate": clf.disagreements / clf.voted if clf.voted else 0.0,
        "best_definitions": best["definitions"],
    }
    od = Path(a.out); od.mkdir(parents=True, exist_ok=True)
    stem = f"gepa_{Path(a.data).stem}_{a.model.split('/')[-1]}_seed{a.seed}"
    (od / f"{stem}.json").write_text(json.dumps(out, indent=2))
    with open(od / f"{stem}_candidates.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    (od / f"{stem}_splits.json").write_text(json.dumps(sp))
    print(json.dumps({k: out[k] for k in ("test", "best_val_wf1", "n_candidates", "metric_calls_used")}
                     | {"gen_input_tokens": gen_log.input_tokens, "loop_input_tokens": loop.input_tokens,
                        "loop_minutes": round(opt_seconds / 60, 2)}, indent=2))


if __name__ == "__main__":
    main()
