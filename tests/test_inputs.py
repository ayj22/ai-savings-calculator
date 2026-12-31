"""Reading usage files and assumptions: what works, and what is refused with a reason."""
from datetime import datetime, timedelta, timezone

import pytest

from roi import assumptions, events, intake
from roi.config import ASSUMPTIONS_PATH, ROOT

HEADER = "agent,event_id,asked_at,question,status,follow_up,input_tokens,output_tokens,helpful"
# the columns and formats of the “Ask Your Sales Data” adoption download
SEQUEL = ("agent,event_id,asked_at,session,source,question,status,follow_up,seconds,input_tokens,output_tokens,model,helpful,reason\n"
          "Sales data assistant,a1,2026-11-20T14:05:00+00:00,s1,app,Revenue by region,answered,0,1.4,1900,150,m,1.0,\n"
          "Sales data assistant,a2,2026-11-20T14:06:00+00:00,s1,app,Only outlets,answered,1,1.2,2100,160,m,0.0,Wrong numbers\n"
          "Sales data assistant,a3,2026-11-21T09:00:00+00:00,s2,api,Weather?,refused,0,0.9,1900,20,m,,\n")


def read(text):
    return events.clean(intake.read(text if isinstance(text, bytes) else text.encode()).frame)


def test_the_sequelagent_download_loads_as_it_is():
    frame = read(SEQUEL).frame
    assert list(frame["agent"].unique()) == ["Sales data assistant"] and len(frame) == 3
    assert list(frame["follow_up"]) == [False, True, False] and list(frame["helpful"].fillna(-1)) == [1, 0, -1]


def test_only_the_required_columns_are_needed():
    frame = read("agent,event_id,asked_at,question,status\nA,1,2026-01-05,hello,ANSWERED\n").frame
    assert frame.loc[0, "status"] == "answered" and frame.loc[0, "input_tokens"] == 0 and not frame.loc[0, "follow_up"]


def test_a_repeated_question_counts_once_and_the_later_row_wins():
    done = read(f"{HEADER}\nA,1,2026-01-05,q,answered,0,1,1,\nA,1,2026-01-05,q,answered,0,1,1,1\n")
    assert len(done.frame) == 1 and done.frame.loc[0, "helpful"] == 1 and "repeated a question" in done.remarks[0]


def test_windows_letters_semicolons_and_an_empty_question_are_read():
    frame = read("Agent;ID;Date;Prompt;Status\nCafé;1;2026-01-05;;success\n".encode("cp1252")).frame
    assert frame.loc[0, "agent"] == "Café" and frame.loc[0, "question"] == "" and frame.loc[0, "status"] == "answered"


TOMORROW = (datetime.now(timezone.utc) + timedelta(days=3)).date().isoformat()


@pytest.mark.parametrize("text, message", [
    ("agent,question\nA,q\n", "Missing columns"), (f"{HEADER}\n", "At least 1 rows"), (f"{HEADER}\n,1,2026-01-05,q,answered,0,1,1,\n", "agent.*row 2"), (f"{HEADER}\nA,,2026-01-05,q,answered,0,1,1,\n", "event_id"),
    (f"{HEADER}\nA,1,yesterday,q,answered,0,1,1,\n", "asked_at.*not a date"), (f"{HEADER}\nA,1,1900-01-05,q,answered,0,1,1,\n", "before the year 2000"), (f"{HEADER}\nA,1,{TOMORROW},q,answered,0,1,1,\n", "in the future"),
    (f"{HEADER}\nA,1,2026-01-05,q,done,0,1,1,\n", "status"), (f"{HEADER}\nA,1,2026-01-05,q,answered,maybe,1,1,\n", "follow_up"), (f"{HEADER}\nA,1,2026-01-05,q,answered,0,-5,1,\n", "input_tokens"),
    (f"{HEADER}\nA,1,2026-01-05,q,answered,0,1,lots,\n", "output_tokens"), (f"{HEADER}\nA,1,2026-01-05,q,answered,0,1,1,7\n", "helpful"),
    (f"{HEADER}\nA,1,2026-01-05,q,answered,0,1,1,\nA,2,bad,q,answered,0,1,1,\n", "row 3"), ("agent,Agent,event_id,asked_at,question,status\nA,A,1,2026-01-05,q,answered\n", "more than once")])
def test_unusable_files_say_why(text, message):
    with pytest.raises(intake.DataError, match=message):
        read(text)


def test_too_many_rows_are_refused(monkeypatch):
    monkeypatch.setattr(events, "MAX_ROWS", 2)
    with pytest.raises(intake.DataError, match="more than 2 rows"):
        read("agent,event_id,asked_at,question,status\n" + "".join(f"A,{i},2026-01-05,q,answered\n" for i in range(3)))


def test_shipped_and_evaluation_assumptions_load_and_survive_a_download():
    for path in (ASSUMPTIONS_PATH, ROOT / "evals" / "assumptions.yaml"):
        a = assumptions.load(path)
        assert a.prices_are_examples and assumptions.load(assumptions.to_yaml(a)) == a == assumptions.load(path.read_bytes())


@pytest.mark.parametrize("old, new, message", [
    ("hourly_cost: 65", "hourly_cost: -1", "hourly_cost"), ("realization: 0.5 ", "realization: 1.5 ", "realization"), ("review_minutes: 2", "review_minutes: .nan", "review_minutes"), ("hourly_cost: 65", "hourly_cost: true", "hourly_cost"),
    ("hourly_cost: 65", "hourly_cost: lots", "hourly_cost"), ("  lookup: 10\n", "", "minutes_by_hand is missing"), ("default_agent:", "other_agent:", "incomplete")])
def test_bad_assumptions_say_why(old, new, message):
    text = ASSUMPTIONS_PATH.read_text()
    assert old in text
    with pytest.raises(assumptions.AssumptionError, match=message):
        assumptions.load(text.replace(old, new, 1))


@pytest.mark.parametrize("text", ["- a\n- b\n", "just words", "a: [", "!!python/object/apply:os.system ['true']", b"\xff\xfe\x00", "a: 1\n" * 60_000, "[" * 5_000])
def test_hostile_or_broken_yaml_is_refused(text):
    with pytest.raises(assumptions.AssumptionError):
        assumptions.load(text)
