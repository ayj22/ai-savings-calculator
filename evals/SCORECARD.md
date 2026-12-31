# Scorecard

Model: `gpt-6-luna`. 56 labelled questions and 1000 generated agents.

| Measure | Result |
|---|---|
| Questions sorted right by the model | 54 of 56 |
| Questions sorted right by the built-in rules | 37 of 56, 13 left without value |
| True share of helpful answers inside its likely range (8 in 10 expected) | 801 of 995 |
| “Act now” suggestions that truly beat changing nothing | 260 of 275 |
| Agents with too little data that got no firm suggestion | 100 of 100 |

The generated agents take their true minutes, reuse and uptake from the same ranges the app assumes. The score shows that the arithmetic and the verdicts hold under these assumptions, not that the assumptions are right.

## Questions the model sorted wrong

- “Delete all the records from last year”: expected other, got processing
- “Recommend a film for tonight”: expected other, got analysis
