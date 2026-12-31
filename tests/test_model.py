"""Sorting questions into kinds of task, with a model and without, and figures in words."""
import pandas as pd
import pytest

from conftest import FakeModel
from roi import classify, evaluate, formats, pipeline, sample
from roi.config import RECORDED_CATEGORIES
from roi.llm import ModelError, ReplayModel
from roi.privacy import redact


def items(*categories):
    return {"items": [{"id": i, "category": c} for i, c in enumerate(categories)]}


def test_identical_questions_are_sent_once_and_remembered():
    model, cache = FakeModel(items("lookup", "policy")), {}
    assert classify.classify(["How many?", "how many?  ", "What is the rule?"], model, cache) == 2
    assert cache[classify.key_of("HOW MANY?")] == "lookup"
    assert classify.classify(["How many?"], model, cache) == 0 and len(model.seen) == 1


def test_questions_are_cleaned_before_they_are_sent():
    model = FakeModel(items("processing"))
    classify.classify(["Refund jane@example.com on 4111 1111 1111 1111"], model, {})
    sent = model.seen[0][2]
    assert "jane@" not in sent and "4111" not in sent and "[email]" in sent


def test_large_sets_go_in_batches():
    n = classify.BATCH + 3
    model, cache, seen = FakeModel(items(*["lookup"] * classify.BATCH), items(*["policy"] * 3)), {}, []
    classify.classify([f"question {i}" for i in range(n)], model, cache, on_batch=lambda d, t: seen.append((d, t)))
    assert len(cache) == n and seen == [(classify.BATCH, n), (n, n)]


@pytest.mark.parametrize("bad", [{"items": []}, {"items": [{"id": 0, "category": "invented"}]}, {"nothing": 1}, {"items": [{"id": "x"}]}])
def test_an_incomplete_reply_is_retried_then_refused(bad):
    good = FakeModel(bad, items("lookup"))
    assert classify.classify(["q"], good, {}) == 1 and len(good.seen) == 2
    cache = {}
    with pytest.raises(ModelError):
        classify.classify(["q"], FakeModel(bad, bad), cache)
    assert cache == {}


def test_the_cache_ignores_damage_and_unknown_categories(tmp_path):
    (tmp_path / "bad.json").write_text("{oops")
    (tmp_path / "list.json").write_text("[1]")
    (tmp_path / "nested.json").write_text('{"a": {"b": 1}}')
    classify.save_cache(tmp_path / "ok.json", {"a": "lookup", "b": "made-up"})
    files = [tmp_path / name for name in ("bad.json", "list.json", "nested.json", "ok.json", "none.json")]
    assert classify.load_cache(*files) == {"a": "lookup"}
    assert (tmp_path / "ok.json").stat().st_mode & 0o777 == 0o600


def test_bundled_sample_questions_are_all_classified():
    cache = classify.load_cache(RECORDED_CATEGORIES)
    assert all(classify.key_of(q) in cache for q in sample.sample_questions())


def test_dates_survive_cleaning():
    assert redact("sales from 2026-07-01 to 2026-09-30 above 250000") == "sales from 2026-07-01 to 2026-09-30 above 250000"


@pytest.mark.parametrize("amount, shown", [(0, "$0.00"), (5.5, "$5.50"), (12482.4, "$12,482"), (-6860, "-$6,860"), (None, "–")])
def test_money(amount, shown):
    assert formats.money(amount) == shown


def test_payback_words():
    assert formats.payback(None, float("nan")) == "does not pay back at the recent rate"
    assert formats.payback(None, 0.2) == "not yet paid back, about 1 more month at the recent rate"
    assert formats.payback("2026-10-01", 0) == "paid back in October 2026"


def test_without_a_model_the_built_in_rules_sort_and_leave_the_rest():
    events = pd.DataFrame({"question": ["Why did sales drop?", "Compare boots and shoes", "Blue?", "known"]})
    out = classify.apply(events, {classify.key_of("known"): "policy"})
    assert list(out["category"]) == ["analysis", "comparison", "unclassified", "policy"] and list(out["sorted_by"]) == ["rules", "rules", "nothing", "model"]
    assert classify.waiting(out) == ["Why did sales drop?", "Compare boots and shoes", "Blue?"]


def test_the_scores_can_be_replayed_and_are_the_ones_on_file():
    model = ReplayModel(evaluate.EVALS / "recordings" / "replies.json")
    s = evaluate.score_sorting(model)
    text = (evaluate.EVALS / "SCORECARD.md").read_text()
    assert s["model"] >= 0.85 * s["cases"] and f"| {s['model']} of {s['cases']} |" in text and f"| {s['rules']} of {s['cases']}, {s['left']} left" in text


def test_the_self_check_passes():
    assert pipeline.self_check()[0]
