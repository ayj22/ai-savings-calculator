"""Scores the ledger: how questions are sorted, and how its suggestions compare with generated agents whose true value is known.

    python -m roi.evaluate            replays the recorded replies of the model: free, and the same every time
    python -m roi.evaluate --live     asks the model again (needs OPENAI_API_KEY, 3 requests)"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd

from roi import assumptions, classify, decide, decision, shell
from roi.config import ROOT
from roi.llm import OpenAIModel, ReplayModel

EVALS = ROOT / "evals"
KINDS = [k for k in classify.CATEGORIES if k != "other"]


def labelled() -> list[dict]:
    with open(EVALS / "labelled.csv", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def score_sorting(model) -> dict:
    cases, kinds = labelled(), {}
    classify.classify([c["question"] for c in cases], model, kinds)
    misses = [(c["question"], c["category"], kinds[classify.key_of(c["question"])]) for c in cases if kinds[classify.key_of(c["question"])] != c["category"]]
    ruled = [classify.by_rules(c["question"]) for c in cases]
    return {"cases": len(cases), "model": len(cases) - len(misses), "misses": misses, "rules": sum(r == c["category"] for r, c in zip(ruled, cases)), "left": ruled.count(classify.UNCLASSIFIED)}


def world(seed: int, thin: bool = False) -> tuple[pd.DataFrame, float]:
    """Usage of one agent, and the true share of its answers that help."""
    rng = np.random.default_rng(seed)
    truth = float(rng.uniform(0.4, 0.95))
    days = int(rng.integers(3, 12)) if thin else int(rng.integers(30, 180))
    n = int(rng.integers(1, 25)) if thin else int(rng.integers(60, 3000))
    answered = rng.random(n) < rng.uniform(0.7, 0.98)
    rated = answered & (rng.random(n) < rng.uniform(0.05, 0.5))
    rating = pd.array(np.where(rng.random(n) < truth, 1, 0), dtype="Int64")
    rating[~rated] = pd.NA
    start = pd.Timestamp(date(2026, 1, 1), tz="UTC")
    asked = start + pd.to_timedelta(np.sort(rng.random(n)) * days, unit="D")
    mix = rng.dirichlet(np.ones(len(KINDS)))
    return pd.DataFrame({"agent": "Agent", "event_id": [str(i) for i in range(n)], "asked_at": asked, "question": "", "status": np.where(answered, "answered", "refused"), "follow_up": rng.random(n) < 0.2,
                         "input_tokens": 2000, "output_tokens": 200, "helpful": rating, "category": rng.choice(KINDS, n, p=mix)}), truth


def one(seed: int) -> tuple[bool, bool, bool, bool]:
    """Range known, truth inside it, "Act now", and whether acting was truly better. In every world the other inputs take a true value inside or outside their likely range, as often as the ranges claim."""
    frame, truth = world(seed)
    rng = np.random.default_rng(10_000 + seed)
    a = assumptions.load(EVALS / "assumptions.yaml").changed(default_costs=assumptions.Costs(float(rng.uniform(2_000, 40_000)), float(rng.uniform(100, 3_000))))
    d = decision.build(frame, a, "Agent")
    rate, x = d.inputs[0], decide.solve(d)
    real = SimpleNamespace(**{i.key: truth if i.key == "helpful" else float(i.at(rng.standard_normal())) for i in d.inputs})
    acted = x.verdict == "Act now"
    return rate.strength > 1, rate.strength > 1 and rate.low <= truth <= rate.high, acted, acted and float(x.best.choice.value(real)) > 0


def little(seed: int) -> bool:
    frame, _ = world(100_000 + seed, thin=True)
    return decide.solve(decision.build(frame, assumptions.load(EVALS / "assumptions.yaml"), "Agent")).verdict not in ("Act now", "Lean this way")


def score_suggestions(runs: int, thin: int = 100) -> dict:
    with ProcessPoolExecutor(max_workers=min(6, os.cpu_count() or 1)) as pool:
        known, held, acted, right = np.sum(list(pool.map(one, range(runs), chunksize=20)), axis=0)
        quiet = sum(pool.map(little, range(thin), chunksize=20))
    return {"held": held, "known": known, "acted": acted, "right": right, "quiet": quiet, "thin": thin, "runs": runs}


def report(name: str, s: dict, g: dict) -> str:
    lines = ["# Scorecard", "", f"Model: `{name}`. {s['cases']} labelled questions and {g['runs']} generated agents.", "", "| Measure | Result |", "|---|---|",
             f"| Questions sorted right by the model | {s['model']} of {s['cases']} |", f"| Questions sorted right by the built-in rules | {s['rules']} of {s['cases']}, {s['left']} left without value |",
             f"| True share of helpful answers inside its likely range (8 in 10 expected) | {g['held']} of {g['known']} |", f"| “Act now” suggestions that truly beat changing nothing | {g['right']} of {g['acted']} |",
             f"| Agents with too little data that got no firm suggestion | {g['quiet']} of {g['thin']} |", "",
             "The generated agents take their true minutes, reuse and uptake from the same ranges the app assumes. The score shows that the arithmetic and the verdicts hold under these assumptions, not that the assumptions are right.", "",
             "## Questions the model sorted wrong", ""]
    return "\n".join(lines + [f"- “{q}”: expected {want}, got {got}" for q, want, got in s["misses"]]) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--live", action="store_true")
    p.add_argument("--runs", type=int, default=1000)
    a = p.parse_args(argv)
    recordings, latest = EVALS / "recordings" / "replies.json", EVALS / "results" / "latest.json"
    if a.live:
        shell.load_env()
        model = OpenAIModel(shell.model_name(), record_to=recordings)
        latest.write_text(json.dumps({"model": model.model}, indent=1))
    else:
        model = ReplayModel(recordings, json.loads(latest.read_text())["model"])
    s, g = score_sorting(model), score_suggestions(a.runs)
    text = report(model.model, s, g)
    (EVALS / "SCORECARD.md").write_text(text, encoding="utf-8")
    print(text)
    return 0 if s["model"] >= 0.85 * s["cases"] else 1


if __name__ == "__main__":
    sys.exit(main())
