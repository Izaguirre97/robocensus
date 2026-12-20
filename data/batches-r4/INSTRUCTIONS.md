# RoboCensus labeling instructions (for the Nexus agent)

You label robot-learning datasets. Work only with the files in this folder and `../answers-r4/`.

## Loop

1. List `batches-r4/batch-*.json`. Skip a batch if `answers-r4/<same name>` already exists.
2. Open the batch. It has `batch_id`, `instructions`, `answer_schema`, `answer_path` and `datasets`.
3. Read every dataset's facts **yourself** and label it following `instructions` exactly.
   Do not write a script, regex or keyword rule that produces labels: the labels must come from your reading.
4. Write ONE JSON file to `answer_path` (relative to the data folder, e.g. `answers-r4/batch-001.json`) that
   matches `answer_schema`:
   `{"batch_id": "...", "served_model": "...", "records": [...]}`, one record per dataset, same `repo_id`.
5. Next batch.

## Rules

- Use only the facts in the batch. Do not browse the web, open other files or guess.
- If the text does not support a task label ("Up", "test", "task desc", an empty card), answer
  `"task_status": "uninformative"` and `"task_canonical": null`. Abstaining is correct and expected.
- `camera_roles`: only the camera keys listed in that dataset's `cameras`, spelled exactly.
- Never output a license. Never add datasets that are not in the batch.
- `served_model`: the model your session reports (e.g. from `nexus claude usage` or the session header) if you
  know it; otherwise exactly `"nexus-auto (not reported)"`. Never invent a model name.
- Valid JSON only (no comments, no trailing commas). Do not edit batch files or anything else.

Every answer is re-checked by deterministic code; contradictions with the facts are rejected and counted.

This is an independent second labeling. Do not open `answers/` or any other answer folder: label from the batch alone and write only to `answers-r4/`.
