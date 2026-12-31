import pandas as pd
import pytest

from roi import assumptions, classify, events
from roi.config import ASSUMPTIONS_PATH


@pytest.fixture(autouse=True)
def private_cache(tmp_path, monkeypatch):
    """No test writes to the real category cache or reaches the model."""
    monkeypatch.setenv("ROI_CATEGORY_CACHE", str(tmp_path / "categories.json"))
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    return tmp_path / "categories.json"


@pytest.fixture
def plain():
    """Assumptions with round numbers, so expected figures can be worked out by hand."""
    return assumptions.parse({
        "hourly_cost": 60, "realization": 0.5, "review_minutes": 2, "follow_up_share": 0.5, "helpful_rate_if_unrated": 0.8,
        "minutes_by_hand": {**{c: 0 for c in classify.CATEGORIES}, "unclassified": 0, "lookup": 20, "analysis": 100},
        "model_price_per_million_tokens": {"input": 10, "output": 100},
        "agents": {"A": {"build_cost": 100, "monthly_run_cost": 30}}, "default_agent": {"build_cost": 0, "monthly_run_cost": 0},
        "scenarios": {"low": {"minutes": 0.5, "realization": 0.5}, "base": {"minutes": 1, "realization": 1},
                      "high": {"minutes": 2, "realization": 4}}})


@pytest.fixture
def shipped():
    return assumptions.load(ASSUMPTIONS_PATH)


def make_events(*rows) -> pd.DataFrame:
    """Rows as dicts; anything left out gets an ordinary value. `category` is kept if given."""
    full = [{"agent": "A", "event_id": str(i), "asked_at": "2026-04-01T10:00:00+00:00", "question": f"q{i}", "status": "answered",
             "follow_up": "0", "input_tokens": "0", "output_tokens": "0", "helpful": "", **row} for i, row in enumerate(rows)]
    frame = events.clean(pd.DataFrame(full)).frame
    categories = {r["event_id"]: r.get("category", "lookup") for r in full}
    return frame.assign(category=frame["event_id"].map(categories))


class FakeModel:
    model = "fake"

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def ask_json(self, name, system, user, schema):
        self.seen.append((name, system, user))
        return self.replies.pop(0)
