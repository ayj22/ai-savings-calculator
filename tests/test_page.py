"""What only this page does: assumptions, several agents, sorting with a model, and files that say little."""
import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from conftest import FakeModel
from roi import board, pipeline, shell
from roi.assumptions import load, to_yaml
from roi.notes import own
from roi.sample import sample_events

APP = str(Path(__file__).resolve().parent.parent / "roi" / "app.py")
FEW = "agent,event_id,asked_at,question,status\n"


def start(tab="Decide"):
    at = AppTest.from_file(APP, default_timeout=60).run()
    if tab:
        at.session_state["tab"] = tab
        at.run()
    assert not at.exception
    return at


def field(at, label):
    return next(n for n in [*at.number_input, *at.slider] if n.label.startswith(label))


def card(at, label):
    return next(m.value for m in at.metric if m.label == label)


def test_an_assumption_changes_every_figure_and_can_be_taken_back():
    at = start("Assumptions")
    before = card(at, "Estimated net value")
    field(at, "Cost of an hour").set_value(10.0).run()
    at.session_state["tab"] = "Decide"
    at.run()
    assert not at.exception and card(at, "Estimated net value") != before and field(at, "Cost of an hour").value == 10
    at.button(key="start-again").click().run()
    assert card(at, "Estimated net value") == before and field(at, "Cost of an hour").value == 65


def test_every_agent_can_be_decided_about():
    at = start()
    for name in list(at.selectbox(key="subject").options):
        at.selectbox(key="subject").set_value(name.split(" (")[0]).run()
        assert not at.exception and not at.error


def test_your_own_assumptions_file_is_used_and_a_bad_one_is_explained():
    at = start()
    at.file_uploader(key="assumptions").upload("mine.yaml", to_yaml(load().changed(hourly_cost=99.0)).encode(), "text/yaml")
    at.run()
    assert field(at, "Cost of an hour").value == 99 and not at.exception
    at.file_uploader(key="assumptions").upload("bad.yaml", b"hourly_cost: lots", "text/yaml")
    at.run()
    assert not at.exception and not at.metric and any("assumptions file is incomplete" in w.value for w in at.warning)


@pytest.mark.parametrize("tab", ["The story", "Decide", "Assumptions", "Explore the data"])
@pytest.mark.parametrize("rows", ["A,1,2026-01-05,q,refused\n", "A,1,2026-01-05,,answered\n", "".join(f"Agent {i},{i},2026-01-05,Why?,answered\n" for i in range(15))])
def test_a_file_that_says_little_still_draws_the_page(rows, tab):
    at = start(tab)
    at.file_uploader(key="upload").upload("few.csv", (FEW + rows).encode(), "text/csv")
    at.run()
    assert not at.exception and not at.error and not any("Act now" in h.value and "verdict" in h.value for h in at.html)


def test_questions_are_sorted_with_a_model_only_on_a_click(monkeypatch):
    model = FakeModel({"items": [{"id": 0, "category": "policy"}]})
    monkeypatch.setattr(shell, "model", lambda: model)
    monkeypatch.setattr(board, "shared_copy", lambda: True)
    at = start("Explore the data")
    at.file_uploader(key="upload").upload("one.csv", (FEW + "A,1,2026-01-05,Blue?,answered\n").encode(), "text/csv")
    at.run()
    assert not model.seen and any("Not sorted, so without value: 1" in c.value for c in at.caption)
    at.button(key="sort").click().run()
    assert not at.exception and len(model.seen) == 1 and any("Sorted by the model: 1" in c.value for c in at.caption)
    assert not [b for b in at.button if b.key == "sort"]


@pytest.mark.parametrize("question, said", [("which agent loses money?", "Meeting notes writer made a loss"), ("what is the best agent?", "made a gain"), ("when do they pay back?", "Invoice checker: "), ("what moves the answer most?", "moves the result most"),
                                            ("how is the invoice checker doing?", "Invoice checker made"), ("how many hours were saved?", "hours were saved"), ("how much did they cost?", "the agents cost"), ("which tasks bring value?", "The most value comes from")])
def test_questions_about_the_ledger(question, said):
    from datetime import date
    answers = own(pipeline.run(sample_events(date(2026, 11, 27)), load()))
    assert said in next(a for a in ((say(question) if callable(say) else say) for pattern, say in answers if re.search(pattern, question)) if a)
