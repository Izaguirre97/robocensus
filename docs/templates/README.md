# RoboCensus

<!--if:audit.n_answered-->**The open, audited census of robot data.**

RoboCensus is an open, audited census of robot data on Hugging Face.<!--end--><!--ifnot:audit.n_answered-->**The open census of robot data.**

RoboCensus is an open census of robot data on Hugging Face; the seeded human audit of its labels is in progress.<!--end--> A stratified slice of the LeRobot datasets on the Hub gets a machine-readable record: whether its metadata loads, which robot and camera roles it has, whether its task text is usable, and which other datasets it can be merged with. Ask in plain English for a same-robot training mix whose features match, so `lerobot-edit-dataset` can merge it. A Fireworks Nexus coding agent proposes the semantic labels; code checks them, and a seeded human audit measures how often they are right.

Coverage on {{state.generated_from.harvested_at}}: {{state.listing.listed}} LeRobot datasets listed · {{state.harvested}} with facts<!--if:index.normalized--> · {{index.normalized}} labeled<!--end--> · {{loadable.checked}} opened with lerobot {{loadable.lerobot_version}}.

<!--if:audit.n_answered-->Audited, not asserted · <!--end-->Same robot, merge-checked · Open data, code and audit

## The problem

Robot datasets on the Hub look alike but do not combine. lerobot 0.7.1 trains on one dataset at a time, and merging two datasets needs the same fps, robot type and identical features. You find out at training time.

- **{{state.camera_naming.same_robot_pairs_differ.pct}} %** of same-robot dataset pairs use different camera keys ({{state.camera_naming.same_robot_pairs_differ.k}} of {{state.camera_naming.same_robot_pairs_differ.n}} pairs, [state.json](data/state.json)). Same arm, same task, and still no merge.
- RoboCensus records the merge key of every readable dataset: **{{state.merge.with_merge_partner.pct}} %** ({{state.merge.with_merge_partner.k}} of {{state.merge.with_merge_partner.n}}) have at least one merge partner in the census. `robocensus partners <your dataset>` lists them and prints the merge recipe.

![Bar chart, top 8 robot types by dataset count, datasets vs distinct camera-key sets: {{state.camera_naming.same_robot_pairs_differ.pct|percent}} of same-robot dataset pairs ({{state.camera_naming.same_robot_pairs_differ.k}} of {{state.camera_naming.same_robot_pairs_differ.n}}) use different camera keys](docs/img/camera-fragmentation.svg)

- **{{state.hub_estimate.readable_with_stats_and_usable_task.pct}} %** (95 % CI {{state.hub_estimate.readable_with_stats_and_usable_task.ci95|cip}}) of LeRobot datasets on the Hub have readable metadata, a stats file and a task string that says what the robot does ([method](data/state.json): census strata counted exactly, the rest estimated from a seeded random sample). The rest fail at least one of the three.
- **{{state.tasks.all_tasks_uninformative.pct}} %** of harvested datasets with task text declare only placeholders such as `test`, single words or text with no letters ([rule](data/state.json)).

![Bar chart, Hub-wide estimate over the {{state.hub_estimate.listed}} LeRobot datasets listed: readable metadata {{state.hub_estimate.meta_readable.pct|percent}} (95 % CI {{state.hub_estimate.meta_readable.ci95|cip}}), with a stats file {{state.hub_estimate.readable_with_stats.pct|percent}} (95 % CI {{state.hub_estimate.readable_with_stats.ci95|cip}}), with a usable task {{state.hub_estimate.readable_with_stats_and_usable_task.pct|percent}} (95 % CI {{state.hub_estimate.readable_with_stats_and_usable_task.ci95|cip}})](docs/img/hub-usable.svg)

For: people who build pre-training or co-training mixes, and SO-100/SO-101 owners who want more data from the same robot and camera layout. RoboCensus complements the Hub and `lerobot-annotate`: it hosts no data and reads no video. Datasets it marks `uninformative` are candidates for video-based relabelling with `lerobot-annotate`.

## 60-second quickstart

```bash
git clone {{links.repo_url}} robocensus && cd robocensus
uv sync
uv run robocensus partners YOUR_HF_USER/your-dataset   # any public LeRobot dataset
uv run robocensus ask "so101, wrist camera, pick and place, commercial license"
uv run robocensus mix --user YOUR_HF_USER --name so101-pick \
    --robot-type so101_follower --skill pick_place --loadable data/loadable.json
```

- `partners` reads your dataset's `meta/info.json` from the Hub (no token), computes its merge key and lists the census datasets lerobot 0.7.1 could merge with it, plus the merge and train commands. `--offline` works for datasets already in the census.
- `ask` runs offline on the committed index (`data/census.jsonl`): keyword parser, deterministic filter and ranking, no key, no network. With `--llm live` the question goes to Fireworks (`model="auto"`, needs `FIREWORKS_API_KEY`); code checks the filter it proposes, and the LLM never adds a dataset.
- `mix` prints the datasets it includes (each stamped `verified loadable on <date> (lerobot 0.7.1)` when it was opened with lerobot, else `not verified`), the datasets it excludes with a reason, the recipe (merge, task rewrite, train) and `Training utility: not measured.` Add `--json plan.json` to save the plan.
- Browse everything: `uv run robocensus site build && python -m http.server -d site 8000`, then open <http://localhost:8000>.

## How it works

```text
Hugging Face Hub          public API, no token; every dataset tagged LeRobot
      │
      ▼
facts (code)              meta/info.json, tasks file, README, stats file
      │                   robot_type, fps, cameras, dims, episodes, declared license
      ▼
batches                   10 datasets per file + INSTRUCTIONS.md      data/batches/
      │
      ▼
Nexus agent labels        `nexus claude` (Auto router) reads each batch, writes one answer file
      │                   task, task_status, skill, objects, camera roles     data/answers/
      ▼
validator (code)          rejects what contradicts the facts and counts it
      │
      ▼
index                     data/census.jsonl + data/index_stats.json
      │
      ├──► Ask            plain English → closed filter → deterministic ranking
      ├──► Mix            largest identical-feature group → lerobot-edit-dataset merge → lerobot-train
      └──► site           static explorer, before → after wall, trust panel      site/
```

Who decides what:

- **Code decides facts.** Robot type, cameras, dims, fps, episodes and the declared license come from the dataset files. A license proposed by the LLM is always rejected.
- **The LLM proposes semantic fields only:** canonical task (`verb object [destination]`), `task_status` (`usable`, `multi`, `uninformative`), skill from a closed list, objects, camera role per key (`wrist`, `scene`, `unknown`).
- **The LLM abstains.** If the text cannot support a label ("Up", "test", an empty card), the answer is `uninformative`. Abstaining is the expected answer, and the rate is published.
- **Contradictions are rejected.** A camera key that is not in `info.json`, an embodiment that differs from `robot_type`, a task label with no text behind it, a value outside the vocabulary: the field is replaced by a safe value and its name goes into `rejected_fields`.
- **Loadability is tested, not inferred.** `scripts/verify_loadable.py` opens each dataset with lerobot 0.7.1 (`LeRobotDatasetMetadata` plus one frame, streaming, else episode 0) and writes `data/loadable.json`.
- **Mix follows lerobot 0.7.1 as it is.** `lerobot-train` takes one `repo_id` (a list raises `NotImplementedError`). A Mix is the largest group with the same robot type, fps, cameras and shapes, dims and joint names, merged with `lerobot-edit-dataset` into one repo, then trained with `lerobot-train`. Codebase v2.x datasets (lerobot 0.7.1 reads v3.x only), evaluation rollouts and uninformative tasks are excluded, each with its reason. Every flag in the recipe was read in the lerobot 0.7.1 source: [docs/lerobot-0.7.1-notes.md](docs/lerobot-0.7.1-notes.md).

## Trust

| Check | Result | Source |
|---|---|---|
<!--if:audit.n_answered-->| Human audit: task label correct | {{audit.fields.task_label.raw_agreement|pct}} (Wilson 95 % CI {{audit.fields.task_label.ci95|ci}}), {{audit.fields.task_label.n_decided}} decided items | [audit.json](data/audit/audit.json) |<!--end-->
<!--if:audit.n_answered-->| Human audit: camera roles correct | {{audit.fields.camera_roles.raw_agreement|pct}} (Wilson 95 % CI {{audit.fields.camera_roles.ci95|ci}}), {{audit.fields.camera_roles.n_decided}} decided items | [audit.json](data/audit/audit.json) |<!--end-->
<!--if:audit.n_answered-->| Informative vs uninformative: Cohen's kappa | {{audit.fields.task_status.kappa.value}} on {{audit.fields.task_status.kappa.n}} items | [audit.json](data/audit/audit.json) |<!--end-->
<!--if:audit.n_answered-->| Audit sample | {{audit.n_answered}} answered of {{audit.n_sampled}}, seed {{audit.seed}}, auditor: the builder, {{audit.date}} | [audit.json](data/audit/audit.json) |<!--end-->
<!--ifnot:audit.n_answered-->| Human audit | in progress: a seeded sample is being judged by hand; results land in `data/audit/audit.json` | [audit.py](src/robocensus/audit.py) |
<!--end-->| Abstentions (`uninformative`) | {{index.task_status.uninformative}} of {{index.normalized}} records ({{index.validation.abstention_rate|pct}}) | [index_stats.json](data/index_stats.json) |
| Records with a rejected field | {{index.validation.records_with_rejections}}; per field: {{index.validation.rejections}} | [index_stats.json](data/index_stats.json) |
| Camera role vs key-name heuristic | {{index.validation.role_disagreements}} disagreements (flagged, kept) | [index_stats.json](data/index_stats.json) |
| Served models, as reported | {{index.served_models_records}} | [index_stats.json](data/index_stats.json) |
| Opened with lerobot 0.7.1 | {{loadable.passed}} of {{loadable.checked}} on {{loadable.date}}; the one failure is a codebase v2.1 dataset included on purpose (lerobot 0.7.1 reads v3.x only) | [loadable.json](data/loadable.json) |
| Merge key vs lerobot's own merge check | {{loadable_parity.pairs_agree}} of {{loadable_parity.pairs_checked}} dataset pairs agree | [merge_key_parity.json](data/merge_key_parity.json) |

The auditor judges each label as correct, wrong or can't tell, so task label and camera roles report raw agreement with a Wilson interval. Kappa needs two sets of category labels; it is computed only for informative vs uninformative. Every record keeps its `served_model` and `rejected_fields`, so you can filter by either.

## Built with Fireworks Nexus

- **Labels.** The semantic fields of {{index.normalized}} datasets were written by a Fireworks Nexus coding agent: `nexus claude` with the Auto router, working through batch files of 10 datasets each. `INSTRUCTIONS.md` tells it to label by reading and forbids keyword scripts. Its answers pass through the same validator as an API answer.
- **Served model.** Each record stores the model the session reported, or `nexus-auto (not reported)` when it reported none. RoboCensus never invents a model name.
- **The cap.** Nexus's monthly open-model cap was reached during the event. From then on the Auto router served Claude models through the builder's own subscription (the "open + closed" option). So these labels say nothing about open-model quality or speed, and RoboCensus makes no speed claim.
- **API path.** `robocensus index --llm live` calls Fireworks chat completions with `model="auto"` and logs the served model, tokens and latency of each call to `data/llm_calls.jsonl` (no prompts, no key); `ask --llm live` prints them. The published index was labeled through the agent path.

## Limits

- **Coverage.** Facts for a stratified slice, not for all {{state.listing.listed}} listed datasets: every dataset of the `lerobot` and `HuggingFaceVLA` orgs, the top {{state.generated_from.slice.top_n_by_downloads}} by downloads, SO-100/SO-101/Koch/LeKiwi datasets until the slice reaches {{state.generated_from.slice.target}}, and a seeded random sample of {{state.generated_from.slice.random_n}} for Hub-wide estimates. Labels for {{index.normalized}}.
- **Metadata only.** No video and no data files are read, so still frames, action spikes and what the cameras see are not measured.
- **Two meanings of "loads".** In the index, `loads_meta` means `meta/info.json` was readable. "Verified loadable" means opened with lerobot 0.7.1, and only {{loadable.checked}} datasets were opened, chosen, not random: {{loadable.list}}.
- **Merge check is a mirror, not lerobot itself.** Each record carries `features_merge_key`, a hash of the features exactly as lerobot 0.7.1's merge compares them. On 80 real datasets it agreed with lerobot's own `features_equal_for_merge` on all 3,160 pairs ([merge_key_parity.json](data/merge_key_parity.json), [script](scripts/check_merge_key_parity.py)), and one merge plus two training steps were run end to end ([mix-proof.json](data/mix-proof.json)). Larger mixes were not merged.
- **Licenses are declared** in the dataset card, not checked.
<!--if:audit.n_answered-->- **One auditor** (the builder), {{audit.n_sampled}} items.
<!--end--><!--ifnot:audit.n_answered-->- **Audit in progress.** Until `data/audit/audit.json` exists, label accuracy is not measured.
<!--end-->
- **Training utility of any mix: not measured.** RoboCensus does not claim that a mix improves a policy.
- No robot hardware and no simulation were used.

## Reproduce

```bash
uv sync --extra dev
uv run pytest -q

# 1. Facts from the public Hub API (no token)
uv run robocensus harvest --target {{state.generated_from.slice.target}} \
    --top-n {{state.generated_from.slice.top_n_by_downloads}} --random {{state.generated_from.slice.random_n}}

# 2. Labels from the Nexus agent
uv run robocensus normalize export-batches
#    open `nexus claude` in data/ and ask it to follow batches/INSTRUCTIONS.md
uv run robocensus normalize import-answers
uv run robocensus index --llm agent
uv run robocensus state            # data/state.json + docs/state-of-open-robot-data.md

# 3. Loadability with lerobot 0.7.1 (separate venv; downloads episode 0 of each dataset)
uv venv .venv-lerobot --python 3.12
uv pip install --python .venv-lerobot "lerobot[dataset]==0.7.1"
.venv-lerobot/bin/python scripts/verify_loadable.py --repo-ids-file scripts/verify_repos.txt --out data/loadable.json

# 4. Seeded human audit, then the site
uv run robocensus audit sheet      # open data/audit/sheet.html; save audit_answers.json to data/audit/
uv run robocensus audit score      # data/audit/audit.json + audit.md
uv run robocensus site build

# 5. Hugging Face dataset folder and the README charts (nothing is uploaded)
uv run robocensus export-hf --out hf/     # hf/data/census.parquet + hf/README.md
uv run robocensus charts --out docs/img/
```

## License

Apache-2.0. Dataset licenses are those declared by each dataset's authors.
