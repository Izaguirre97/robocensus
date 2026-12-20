# RoboCensus agent audit (not human)

- Auditor: agent 2 (Claude Sonnet subagent, not a human; independent of agent 1)
- Date: 2026-12-20
- Seed: 20261220 · sample id `cc578406222a`
- Items: 60 answered of 60 sampled

| Field | Correct | Wrong | Can't tell | Unanswered | Agreement | Wilson 95 % CI |
|---|---|---|---|---|---|---|
| Task label | 58 | 0 | 2 | 0 | 100.0 % | 93.8–100.0 % |
| Camera roles | 60 | 0 | 0 | 0 | 100.0 % | 94.0–100.0 % |

## Task status (informative vs uninformative)

Cohen's kappa 1.000 on 58 items; raw agreement 100.0 % (Wilson 95 % CI 93.8–100.0 %).

Kappa is not computed for the task label and camera roles: the auditor judges the AI's
answer as right or wrong, so there is no second set of category labels.
