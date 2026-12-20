# RoboCensus agent audit (not human)

- Auditor: agent (Claude Code subagent, not a human; judged from the same source text the labeler saw)
- Date: 2026-12-20
- Seed: 20261220 · sample id `cc578406222a`
- Items: 60 answered of 60 sampled

| Field | Correct | Wrong | Can't tell | Unanswered | Agreement | Wilson 95 % CI |
|---|---|---|---|---|---|---|
| Task label | 51 | 9 | 0 | 0 | 85.0 % | 73.9–91.9 % |
| Camera roles | 57 | 2 | 1 | 0 | 96.6 % | 88.5–99.1 % |

## Task status (informative vs uninformative)

Cohen's kappa 0.779 on 60 items; raw agreement 93.3 % (Wilson 95 % CI 84.1–97.4 %).

Kappa is not computed for the task label and camera roles: the auditor judges the AI's
answer as right or wrong, so there is no second set of category labels.
