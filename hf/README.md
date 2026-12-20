---
license: apache-2.0
pretty_name: RoboCensus
task_categories:
- robotics
tags:
- lerobot
- robotics
- dataset-census
- metadata
size_categories:
- 10K<n<100K
configs:
- config_name: default
  data_files:
  - split: train
    path: data/census.parquet
- config_name: hub
  data_files:
  - split: train
    path: data/hub.parquet
---

# RoboCensus

**The open census of robot data.**
RoboCensus is a machine-readable census of LeRobot datasets on the Hugging Face Hub. Each row describes one dataset: whether its metadata loads, which robot and cameras it declares, how many episodes and frames it has, whether it ships a stats file, its task text, its declared license, and a merge key that says which other datasets lerobot 0.7.1 can merge it with. Semantic labels (task status, canonical task, skill, camera roles) are proposed by an agent and checked by code; no human audit was done.

This table has 4,000 rows and 36 columns in one file, `data/census.parquet`. It holds metadata only: no video, no episodes, no robot data.

```python
import pyarrow.parquet as pq

census = pq.read_table("data/census.parquet")
```

With the `datasets` library: `load_dataset("parquet", data_files="data/census.parquet", split="train")`.

A second config, `hub`, holds the whole Hub: one row per LeRobot dataset listed (90,884 rows, `data/hub.parquet`), read from `meta/info.json` alone, with no labels. `loads_meta` is true for 88,584 of them. Columns: `repo_id`, `revision`, `loads_meta`, `error`, `codebase_version`, `robot_type`, `fps`, `total_episodes`, `total_frames`, `cameras`, `state_dim`, `action_dim`, `features_merge_key`, `feature_hashes`, `downloads`, `license`, `last_modified`. `cameras` and `feature_hashes` are JSON strings. Load it with `load_dataset("parquet", data_files="data/hub.parquet", split="train")`.

## How it was built

1. **Listing, public Hub API.** Every dataset tagged `LeRobot` was listed without a token: 90,884 datasets on 2026-12-20T12:30:07Z.
2. **Facts, decided by code.** For each dataset in the census, code read `meta/info.json`, the tasks file, the README and whether a stats file exists, at the commit stored in `revision`. Robot type, fps, cameras, dimensions, episodes, frames, the declared license and `features_merge_key` come from those files. No language model touches these columns.
3. **Labels, proposed by an agent and checked by a validator.** A Fireworks Nexus coding agent (`nexus claude` with the Auto router) reads batches of 10 datasets and proposes the semantic fields only: `task_canonical`, `task_status`, `skill`, `objects`, `camera_roles`. The agent abstains with `uninformative` when the text cannot support a label. A validator rejects any field that contradicts the facts (a camera key that is not in `info.json`, an embodiment that differs from `robot_type`, a value outside the vocabulary, a task label with no text behind it) and records the field name in `rejected_fields`. 3,658 of 4,000 records have agent-proposed labels (multi 397, uninformative 341, usable 2,920); the label columns are null in the other 342.
4. **Human audit.** Not done. The seeded sample is in the RoboCensus repository, so anyone can run one. Two agent audits (not human) of the same sample are in the repository; they disagree with each other (see Limitations). Label accuracy against a human: not measured.

Two checks against lerobot itself:

- **Merge key.** On 80 real datasets, `features_merge_key` agreed with lerobot 0.7.1's own `features_equal_for_merge` on 3,160 of 3,160 pairs (2026-12-20T12:48:19Z).
- **Loading.** 24 of 25 datasets opened with lerobot 0.7.1 on 2026-12-20. Only those were opened: in this table, `loads_meta` means that `meta/info.json` was readable, not that lerobot loaded the dataset.

## Columns

| column | type | source | filled | description |
|---|---|---|---|---|
| `repo_id` | string | code | 4,000 | Hugging Face dataset id, `owner/name`. |
| `revision` | string | code | 4,000 | Git commit of the dataset repo the facts were read from. |
| `stratum` | string | slice | 4,000 | How the dataset entered the census: `org`, `top`, `family` or `random`. `random` rows are a uniform sample of the datasets outside the other strata. |
| `loads_meta` | bool | code | 4,000 | `meta/info.json` was readable. |
| `error` | string | code | 429 | Why a file could not be read (gated, missing, malformed), else null. |
| `codebase_version` | string | code | 3,658 | LeRobot format version from `meta/info.json`. |
| `robot_type` | string | code | 3,563 | `robot_type` from `meta/info.json`, as declared. |
| `fps` | double | code | 3,658 | Frames per second from `meta/info.json`. |
| `total_episodes` | int64 | code | 3,658 | Episodes, from `meta/info.json`. |
| `total_frames` | int64 | code | 3,658 | Frames, from `meta/info.json`. |
| `action_dim` | int64 | code | 3,357 | Length of the `action` feature. |
| `state_dim` | int64 | code | 3,361 | Length of the `observation.state` feature. |
| `joint_names` | list<string> | code | 3,298 | Dimension names of `action` (else `observation.state`), if declared. |
| `cameras` | JSON string | code | 4,000 | JSON object: camera feature key -> shape `[h, w, c]`. |
| `features_dtype_names` | JSON string | code | 3,658 | JSON object: every feature's `dtype` and `names` from `meta/info.json`. |
| `features_merge_key` | string | code | 3,658 | Hash of the features as lerobot 0.7.1's merge compares them. Same key, `robot_type` and `fps`: the merge check passes. |
| `feature_hashes` | JSON string | code | 3,658 | JSON object: feature key -> hash of that feature as lerobot 0.7.1's merge compares it, without its key name. Two cameras with the same hash differ only in their key. |
| `has_stats` | bool | code | 4,000 | A stats file exists (`meta/stats.json`, or `episodes_stats.jsonl` in v2.1). |
| `n_tasks` | int64 | code | 4,000 | Number of task strings the dataset declares. |
| `tasks` | list<string> | code | 4,000 | Task strings as written by the dataset authors (at most 20). |
| `license_declared` | string | code | 3,663 | License as declared by the dataset authors in the card. Not checked. |
| `card_excerpt` | string | code | 4,000 | First 1,500 characters of the dataset README, written by its authors. |
| `downloads` | int64 | Hub listing | 4,000 | Downloads reported by the Hub listing. |
| `likes` | int64 | Hub listing | 4,000 | Likes reported by the Hub listing. |
| `last_modified` | string | Hub listing | 4,000 | Last modification time reported by the Hub listing. |
| `tags` | list<string> | Hub listing | 4,000 | Hub tags of the dataset. |
| `normalized` | bool | pipeline | 4,000 | True once the record carries agent-proposed labels. |
| `task_status` | string | agent label | 3,658 | `usable`, `multi` or `uninformative` (the agent abstained). |
| `task_canonical` | string | agent label | 3,317 | Canonical task, `verb object [destination]`. |
| `skill` | string | agent label | 3,658 | One of `pick_place`, `push`, `open_close`, `insert`, `fold`, `pour`, `stack`, `wipe`, `handover`, `navigate`, `other`. |
| `objects` | list<string> | agent label | 3,658 | Objects named in the task text. |
| `camera_roles` | JSON string | agent label | 3,658 | JSON object: camera key -> `wrist`, `scene` or `unknown`. |
| `embodiment` | string | agent label | 3,523 | Embodiment; rejected if it contradicts `robot_type`. |
| `flags` | list<string> | agent label | 3,658 | Free-text warnings the agent raised about the record. |
| `served_model` | string | agent label | 3,658 | Model the labeling session reported, or `nexus-auto (not reported)`. |
| `rejected_fields` | list<string> | agent label | 3,658 | Label fields the validator rejected and replaced with a safe value. |

Sources: **code** = read by code from the dataset's own files; **slice** = how the dataset entered the census; **Hub listing** = the public Hub listing; **pipeline** = bookkeeping; **agent label** = proposed by the agent and checked by the validator, null until the record is labeled. `filled` counts the rows with a value. JSON columns parse with `json.loads`.

## Coverage

This is a stratified slice of 4,000 of the 90,884 LeRobot datasets listed on the Hub on 2026-12-20T12:30:07Z, not the whole Hub. The `stratum` column says how each dataset entered:

| stratum | rule | datasets |
|---|---|---|
| `org` | every dataset of the orgs lerobot, HuggingFaceVLA | 132 |
| `top` | the top 1,000 datasets by downloads | 1,000 |
| `family` | SO-100, SO-101, Koch and LeKiwi datasets by downloads, until the slice reaches 3,000 | 1,868 |
| `random` | a seeded uniform sample (seed 42) of the 87,884 datasets outside the other strata | 1,000 |

The `family` stratum matches the regular expression `so[-_ ]?10[01]|koch|lekiwi` on the repo id, tags or `robot_type`. Read outcomes: gated_or_private: 269, info_json_missing: 73, ok: 3,658. Rows that could not be read keep their `error` and have null facts.

**Hub-wide estimates.** The `org`, `top` and `family` strata are counted exactly; the rest of the Hub is estimated from the `random` stratum, with a 95 % Wilson interval on the sample share.

| indicator | Hub-wide estimate | 95 % CI |
|---|---|---|
| readable metadata (`meta/info.json` loads) | 97.8 % | 96.8–98.5 % |
| readable, with a stats file | 89.4 % | 87.4–91.1 % |
| readable, with a usable task string | 83.3 % | 80.9–85.4 % |
| readable, with stats and a usable task string | 82.9 % | 80.5–85.0 % |
| `robot_type` declared | 93.9 % | 92.3–95.1 % |
| license declared | 97.1 % | 96.0–97.9 % |

Measured later over the whole Hub (the `hub` config): `meta/info.json` was readable for 88,584 of 90,884 listed datasets. The other rows of the table stay estimates from the slice. A task string is usable when it has at least two words (`pick_cube` counts as two) and is not a placeholder such as `test` or `task desc`, and has letters (a code rule, not an agent label; full text in `state.json`, `tasks.rule`). The raw rows over-represent popular and SO-100/SO-101 datasets. The `random` rows are a uniform sample of the 87,884 datasets outside the other strata, not of the whole Hub; for Hub-wide shares, use the estimates above.

## Limitations

- **A slice, not the Hub.** 4,000 of 90,884 listed datasets, chosen by the strata above.
- **A snapshot.** Facts were read on 2026-12-20T12:30:07Z at the commit in `revision`. Datasets change after that.
- **Empty columns.** Facts are null for the 342 rows whose `meta/info.json` could not be read (see `error`). `robot_type`, the dimensions, `joint_names` and `license_declared` are also null wherever the dataset does not declare them. `filled` in the column table counts the values.
- **Metadata only.** No video and no data files were read, so image content, action quality and episode quality are not measured.
- **The merge key mirrors lerobot's check; it is not lerobot itself.** It was compared with lerobot on 3,160 pairs, and larger merges were not run. lerobot 0.7.1 reads codebase v3.x only, so v2.x datasets must be converted first.
- **Licenses are as declared by the dataset authors.** RoboCensus does not check them.
- **Labels.** 3,658 of 4,000 records have agent-proposed labels (multi 397, uninformative 341, usable 2,920); the label columns are null in the other 342. Two agent audits (not human) of the same seeded sample disagree with each other: task label right 85.0 % vs 100.0 %, Cohen's kappa 0.159. No human audit was done, so label accuracy is not measured. Agent labels can be wrong.
- **Author text.** `tasks` keeps at most 20 strings per dataset (`n_tasks` has the full count). `card_excerpt` is the first 1,500 characters of the README, without HTML comments.
- **No training claim.** Whether a mix of these datasets improves a policy is not measured.

## License

The census records in this table (the facts, keys and labels RoboCensus produced) are released under Apache-2.0. Each dataset's own license applies to its data, and to the text quoted from it here (`tasks`, `card_excerpt`). `license_declared` is the license as declared by the dataset authors.

Built with `robocensus export-hf` from the RoboCensus repository: https://github.com/izaguirre97/robocensus.
