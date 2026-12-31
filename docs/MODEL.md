##### For each question

| Term | Definition |
|---|---|
| Success | 1 if rated helpful; 0 if rated not helpful or not answered. An unrated answer counts as the agent's own helpful rate, or the assumed rate when it has fewer than 10 ratings |
| Minutes by hand | The assumption for its kind of task. A follow-up counts only the follow-up share |
| Net minutes | Success × minutes by hand × share reused − minutes to check the answer (answered questions only) |
| Value | Net minutes ÷ 60 × cost of an hour |

Only saved time is discounted by the share reused. Time spent checking an answer is charged in full, so a poor answer has a
negative value. A kind of task that takes no time by hand (such as "other" or an unclassified question) adds and costs nothing.

##### Costs

| Cost | How it is counted |
|---|---|
| Model | Input and output tokens × your prices per million |
| Running | The agent's monthly cost, from its first question to the end of the data; part months pro rata |
| Build | Once, in the month of the agent's first question |

##### Results

| Result | Definition |
|---|---|
| Net value | Value − model, running and build cost |
| Return on investment | Net value ÷ total cost |
| Payback | The first month from which the running total stays at or above zero. If not yet reached: the shortfall ÷ the average monthly value less model and running cost over the last 3 months |
| Cost per successful answer | Total cost ÷ the sum of success |
| Scenarios | Low and high multiply minutes by hand and the share reused (never above 100%) |
| What moves the answer | Net value with one assumption at a time lowered and raised by a quarter |

##### Limits

- Time saved is assumed, not measured. Time a sample of tasks by hand before relying on it.
- Counting a kind of task by a single number of minutes ignores that some are much longer than others.
- The sum covers the period in the data only. It does not forecast future use.
- Benefits other than time (better decisions, fewer errors) and costs such as risk review are not counted.
