# RoboCensus

<!--if:audit.n_answered-->**The open, audited census of robot data.**<!--end--><!--ifnot:audit.n_answered-->**The open census of robot data.**<!--end-->

RoboCensus is a machine-readable census of LeRobot datasets on the Hugging Face Hub. Each row describes one dataset: whether its metadata loads, which robot and cameras it declares, how many episodes and frames it has, whether it ships a stats file, its task text, its declared license, and a merge key that says which other datasets lerobot 0.7.1 can merge it with. Semantic labels (task status, canonical task, skill, camera roles) are proposed by an agent and checked by code<!--if:audit.n_answered-->, and audited by a human on a seeded sample<!--end--><!--ifnot:audit.n_answered-->; no human audit was done<!--end-->.

This table has {{card.rows}} rows and {{card.n_columns}} columns in one file, `{{card.file}}`. It holds metadata only: no video, no episodes, no robot data.

```python
import pyarrow.parquet as pq

census = pq.read_table("{{card.file}}")
```

With the `datasets` library: `load_dataset("parquet", data_files="{{card.file}}", split="train")`.

<!--if:card.hub_rows-->A second config, `hub`, holds the whole Hub: one row per LeRobot dataset listed ({{card.hub_rows}} rows, `{{card.hub_file}}`), read from `meta/info.json` alone, with no labels. `loads_meta` is true for {{card.hub_loads}} of them. Columns: {{card.hub_columns}}. `cameras` and `feature_hashes` are JSON strings. Load it with `load_dataset("parquet", data_files="{{card.hub_file}}", split="train")`.

<!--end-->## How it was built

1. **Listing, public Hub API.** Every dataset tagged `LeRobot` was listed without a token: {{state.listing.listed}} datasets on {{state.generated_from.harvested_at}}.
2. **Facts, decided by code.** For each dataset in the census, code read `meta/info.json`, the tasks file, the README and whether a stats file exists, at the commit stored in `revision`. Robot type, fps, cameras, dimensions, episodes, frames, the declared license and `features_merge_key` come from those files. No language model touches these columns.
3. **Labels, proposed by an agent and checked by a validator.** A Fireworks Nexus coding agent (`nexus claude` with the Auto router) reads batches of 10 datasets and proposes the semantic fields only: `task_canonical`, `task_status`, `skill`, `objects`, `camera_roles`. The agent abstains with `uninformative` when the text cannot support a label. A validator rejects any field that contradicts the facts (a camera key that is not in `info.json`, an embodiment that differs from `robot_type`, a value outside the vocabulary, a task label with no text behind it) and records the field name in `rejected_fields`. {{card.labels_note}}
4. **Human audit.** <!--if:audit.n_answered-->A human judged a seeded random sample of labeled records as correct, wrong or can't tell. <!--end--><!--ifnot:audit.n_answered-->Not done. The seeded sample is in the RoboCensus repository, so anyone can run one. <!--end--><!--if:agent_audit.n_answered-->Two agent audits (not human) of the same sample are in the repository; they disagree with each other (see Limitations). <!--end-->{{card.audit_note}}

Two checks against lerobot itself:

- **Merge key.** On {{card.parity_datasets}} real datasets, `features_merge_key` agreed with lerobot {{parity.lerobot_version}}'s own `features_equal_for_merge` on {{parity.pairs_agree}} of {{parity.pairs_checked}} pairs ({{parity.date}}).
- **Loading.** {{loadable.passed}} of {{loadable.checked}} datasets opened with lerobot {{loadable.lerobot_version}} on {{loadable.date}}. Only those were opened: in this table, `loads_meta` means that `meta/info.json` was readable, not that lerobot loaded the dataset.

## Columns

{{card.columns}}

Sources: **code** = read by code from the dataset's own files; **slice** = how the dataset entered the census; **Hub listing** = the public Hub listing; **pipeline** = bookkeeping; **agent label** = proposed by the agent and checked by the validator, null until the record is labeled. `filled` counts the rows with a value. JSON columns parse with `json.loads`.

## Coverage

This is a stratified slice of {{state.harvested}} of the {{state.listing.listed}} LeRobot datasets listed on the Hub on {{state.generated_from.harvested_at}}, not the whole Hub. The `stratum` column says how each dataset entered:

| stratum | rule | datasets |
|---|---|---|
| `org` | every dataset of the orgs {{state.generated_from.slice.orgs}} | {{state.generated_from.slice.strata.org}} |
| `top` | the top {{state.generated_from.slice.top_n_by_downloads}} datasets by downloads | {{state.generated_from.slice.strata.top}} |
| `family` | SO-100, SO-101, Koch and LeKiwi datasets by downloads, until the slice reaches {{state.generated_from.slice.target}} | {{state.generated_from.slice.strata.family}} |
| `random` | a seeded uniform sample (seed {{state.generated_from.slice.random_seed}}) of the {{state.generated_from.slice.rest_size}} datasets outside the other strata | {{state.generated_from.slice.strata.random}} |

The `family` stratum matches the regular expression `{{state.generated_from.slice.family_regex}}` on the repo id, tags or `robot_type`. Read outcomes: {{state.outcomes}}. Rows that could not be read keep their `error` and have null facts.

**Hub-wide estimates.** The `org`, `top` and `family` strata are counted exactly; the rest of the Hub is estimated from the `random` stratum, with a 95 % Wilson interval on the sample share.

| indicator | Hub-wide estimate | 95 % CI |
|---|---|---|
| readable metadata (`meta/info.json` loads) | {{state.hub_estimate.meta_readable.pct|percent}} | {{state.hub_estimate.meta_readable.ci95|cip}} |
| readable, with a stats file | {{state.hub_estimate.readable_with_stats.pct|percent}} | {{state.hub_estimate.readable_with_stats.ci95|cip}} |
| readable, with a usable task string | {{state.hub_estimate.readable_with_usable_task.pct|percent}} | {{state.hub_estimate.readable_with_usable_task.ci95|cip}} |
| readable, with stats and a usable task string | {{state.hub_estimate.readable_with_stats_and_usable_task.pct|percent}} | {{state.hub_estimate.readable_with_stats_and_usable_task.ci95|cip}} |
| `robot_type` declared | {{state.hub_estimate.robot_type_declared.pct|percent}} | {{state.hub_estimate.robot_type_declared.ci95|cip}} |
| license declared | {{state.hub_estimate.license_declared.pct|percent}} | {{state.hub_estimate.license_declared.ci95|cip}} |

<!--if:card.hub_rows-->Measured later over the whole Hub (the `hub` config): `meta/info.json` was readable for {{card.hub_loads}} of {{card.hub_rows}} listed datasets. The other rows of the table stay estimates from the slice. <!--end-->A task string is usable when it has at least two words (`pick_cube` counts as two) and is not a placeholder such as `test` or `task desc`, and has letters (a code rule, not an agent label; full text in `state.json`, `tasks.rule`). The raw rows over-represent popular and SO-100/SO-101 datasets. The `random` rows are a uniform sample of the {{state.generated_from.slice.rest_size}} datasets outside the other strata, not of the whole Hub; for Hub-wide shares, use the estimates above.

## Limitations

- **A slice, not the Hub.** {{state.harvested}} of {{state.listing.listed}} listed datasets, chosen by the strata above.
- **A snapshot.** Facts were read on {{state.generated_from.harvested_at}} at the commit in `revision`. Datasets change after that.
- **Empty columns.** {{card.empty_columns_note}}
- **Metadata only.** No video and no data files were read, so image content, action quality and episode quality are not measured.
- **The merge key mirrors lerobot's check; it is not lerobot itself.** It was compared with lerobot on {{parity.pairs_checked}} pairs, and larger merges were not run. lerobot 0.7.1 reads codebase v3.x only, so v2.x datasets must be converted first.
- **Licenses are as declared by the dataset authors.** RoboCensus does not check them.
- **Labels.** {{card.labels_note}}<!--if:agent_audit.n_answered--> Two agent audits (not human) of the same seeded sample disagree with each other: task label right {{agent_audit.fields.task_label.raw_agreement|pct}} vs {{agent_audit_b.fields.task_label.raw_agreement|pct}}, Cohen's kappa {{agent_compare.fields.task_label.kappa}}.<!--end--><!--if:audit.n_answered--> The human audit above says how often labels are right.<!--end--><!--ifnot:audit.n_answered--> No human audit was done, so label accuracy is not measured.<!--end--> Agent labels can be wrong.
- **Author text.** `tasks` keeps at most {{card.max_tasks}} strings per dataset (`n_tasks` has the full count). `card_excerpt` is the first {{card.max_excerpt}} characters of the README, without HTML comments.
- **No training claim.** Whether a mix of these datasets improves a policy is not measured.

## License

The census records in this table (the facts, keys and labels RoboCensus produced) are released under Apache-2.0. Each dataset's own license applies to its data, and to the text quoted from it here (`tasks`, `card_excerpt`). `license_declared` is the license as declared by the dataset authors.

Built with `robocensus export-hf` from the RoboCensus repository: {{links.repo_url}}.
