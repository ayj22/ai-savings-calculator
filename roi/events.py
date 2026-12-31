"""Usage events from any CSV with these columns: the adoption download of Sales data assistant works as it is."""
from __future__ import annotations

import pandas as pd

from roi.intake import Clean, Column, DataError, many, tidy

STATUSES = ("answered", "refused", "blocked", "failed")
MAX_ROWS = 200_000
COLUMNS = (
    Column("agent", what="Name of the AI agent", other=("agent_name", "assistant", "bot")),
    Column("event_id", what="A different code for each question", other=("id", "message_id", "request_id")),
    Column("asked_at", "date", "When it was asked", other=("date", "time", "timestamp", "created_at")),
    Column("question", what="What the person asked. It decides which kind of task it is", other=("prompt", "text"), empty=True),
    Column("status", "choice", "What came of it", options=STATUSES, words={"success": "answered", "ok": "answered", "error": "failed", "declined": "refused"}),
    Column("follow_up", "yesno", "Yes, if it continues the question before", needed=False, empty=True),
    Column("input_tokens", "whole", "Tokens sent to the model", most=10_000_000, other=("prompt_tokens",), needed=False, empty=True),
    Column("output_tokens", "whole", "Tokens the model wrote", most=10_000_000, other=("completion_tokens",), needed=False, empty=True),
    Column("helpful", "yesno", "The person's rating of the answer. Leave it empty when there is none", other=("rating",), needed=False, empty=True))


def clean(frame: pd.DataFrame) -> Clean:
    """One row for each question, in order of time."""
    if len(frame) > MAX_ROWS:
        raise DataError(f"The file has more than {MAX_ROWS:,} rows. Split it into shorter periods.")
    done = tidy(frame, COLUMNS)
    f = done.frame
    for name in ("follow_up", "input_tokens", "output_tokens"):
        f[name] = (f[name] if name in f else pd.Series(0, index=f.index)).astype(float).fillna(0).astype("int64")
    f["follow_up"] = f["follow_up"] == 1
    f["helpful"] = (f["helpful"] if "helpful" in f else pd.Series(pd.NA, index=f.index)).astype("Int64")
    f["agent"], f["question"] = f["agent"].astype(str).str.slice(0, 60), f["question"].astype(str).str.slice(0, 500)
    f["event_id"], f["status"] = f["event_id"].astype(str), f["status"].astype(str)
    again = f.duplicated(["agent", "event_id"], keep="last")          # the later row wins, because it may carry the rating
    remarks = list(done.remarks)
    if again.any():
        remarks.append(f"{many(int(again.sum()), 'row')} repeated a question that is in the file already. The last row of each counts.")
    return Clean(f.loc[~again, [c.name for c in COLUMNS]].sort_values("asked_at", kind="stable").reset_index(drop=True), remarks)
