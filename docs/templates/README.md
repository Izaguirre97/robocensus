# RoboCensus

<!--if:audit.n_answered-->**The open, audited census of robot data.**

<!--end--><!--ifnot:audit.n_answered-->**The open census of robot data.**

<!--end-->RoboCensus reads the metadata of the LeRobot datasets and policy checkpoints on Hugging Face (no token, no video, no weights) and answers the questions you would otherwise check by hand before you record, merge or train. One command line, an MCP server for coding agents and a static explorer, all over committed data files. A Fireworks Nexus coding agent proposes the semantic labels; code checks them<!--if:audit.n_answered-->, and a seeded human audit measures how often they are right<!--end--><!--ifnot:audit.n_answered-->; a seeded human audit of those labels is in progress<!--end-->.

Coverage: {{state.listing.listed}} LeRobot datasets listed<!--if:hub.scope.rows--> · {{hub.scope.rows}} read Hub-wide ({{hub.totals.lerobot_071_readable.n}} readable by lerobot {{loadable.lerobot_version}})<!--end--> · {{state.harvested}} with full facts<!--if:index.normalized--> · {{index.normalized}} labeled<!--end--><!--if:models.totals.listed--> · {{models.totals.listed}} policy checkpoints listed, {{models.totals.config_read.n}} configs read<!--end--> · {{loadable.checked}} opened with lerobot {{loadable.lerobot_version}}.

## What it answers

Every answer below is a real run on the committed data; the link holds the full output.

| You want to know | Run | What it said |
|---|---|---|
| How should I record so my data merges with other people's? | `robocensus robot so101_follower` | {{ex_robot.record_like.fps}} fps, {{ex_robot.record_like.camera_text}}: joins {{ex_robot.record_like.joins_datasets}} datasets from {{ex_robot.record_like.joins_owners}} owners ([output](data/examples/robot-so101_follower.json)) |
| Which public datasets can I merge mine with? | `robocensus partners you/your-dataset` | the datasets with identical features, plus the merge and train commands |
| Can these two datasets be merged? | `robocensus diff A B` | MERGEABLE, FIXABLE (with the steps) or BLOCKED, with every difference ([output](data/examples/diff-mergeable.json)) |
| Mine almost matches. How do I fix it? | `robocensus fix plan` / `fix apply` | camera renames on a local copy; {{fix_proof.totals.merged_and_reopened}} of {{fix_proof.totals.cases}} real cases then merged with lerobot ([proof](data/fix-proof.json)) |
| Is my dataset ready to share? | `robocensus check you/your-dataset` | a report card: format, metadata, stats, task text, merge, camera keys |
| Did this dataset change between versions? | `robocensus drift lerobot/svla_so100_pickplace` | `{{drift.examples.0.verdict}}`: two joints fit one linear map each, same {{drift.examples.0.counts.total_frames.1}} frames ([examples](data/drift-examples.json)) |
| Which checkpoints take my dataset? | `robocensus models-for lerobot/svla_so101_pickplace` | {{ex_models_for.by_verdict.ready}} as is, {{ex_models_for.by_verdict.ready_with_renames}} with camera renames, {{ex_models_for.by_verdict.fine_tune_only}} by fine-tuning ([output](data/examples/models-for-svla_so101_pickplace.json)) |
| Will this checkpoint fit my data or my robot? | `robocensus fit --policy smolvla lerobot/svla_so101_pickplace` | `{{ex_fit.verdict}}`, with the exact `lerobot-train` flags ([output](data/examples/fit-smolvla-svla_so101_pickplace.json)) |
| What was this model fine-tuned from, and what was fine-tuned from it? | `robocensus lineage lerobot/smolvla_base` | {{ex_lineage.fine_tunes_total}} fine-tunes in the scan ([output](data/examples/lineage-smolvla_base.json)) |
| Find datasets in plain English | `robocensus ask "so101, wrist camera, pick and place"` | ranked datasets from the labeled index, offline |
| Build one training set from many | `robocensus mix --robot-type so101_follower --skill pick_place` | the merge recipe, what it excludes and why |

Each output says what it read, when, and what it did not measure. Nothing here loads weights or runs a policy: model answers are interface compatibility only, and policy performance is not measured.

## The whole Hub, read

<!--if:hub.scope.complete-->RoboCensus read `meta/info.json` of all {{hub.scope.listed}} LeRobot datasets listed on the Hub ([hub.json](data/hub/hub.json), generated {{hub.generated_at}}).<!--end--><!--ifnot:hub.scope.complete-->RoboCensus read `meta/info.json` of {{hub.scope.rows}} of the {{hub.scope.listed}} LeRobot datasets listed on the Hub, most downloaded first ({{hub.scope.downloads_covered_pct}} % of all downloads; [hub.json](data/hub/hub.json), generated {{hub.generated_at}}).<!--end--> Metadata only, no token, no video.

- lerobot 0.7.1 can read **{{hub.totals.lerobot_071_readable.n}}** of them (codebase v3.x). {{hub.totals.not_read.gated_or_private}} are gated or private and {{hub.totals.not_read.no_info_json}} have no `meta/info.json`.
- **{{hub.totals.merge_now.with_partner.pct}} %** of the readable ones share robot type, fps and features with at least one other dataset, so lerobot could merge them. Only **{{hub.totals.merge_now.with_partner_other_owner.pct}} %** have such a partner from another owner: many groups are one lab's bulk uploads.
- The most common robot, `{{hub.totals.fragmentation.0.robot_type}}`: {{hub.totals.fragmentation.0.datasets}} readable datasets from {{hub.totals.fragmentation.0.owners}} owners, split into **{{hub.totals.fragmentation.0.merge_groups}}** feature layouts. The largest layout holds {{hub.totals.fragmentation.0.largest_group_pct}} % of them.
- `robocensus robot <robot_type>` shows a robot's layouts and the one to record with; `robocensus partners` and `robocensus diff` search these rows too.

<!--if:models.totals.listed-->## The models on the Hub, read

RoboCensus read `config.json` and `train_config.json` of the {{models.totals.config_read.of}} most downloaded of the {{models.totals.listed}} LeRobot policy checkpoints listed on the Hub ({{models.totals.scope_downloads.pct}} % of all their downloads; [models.json](data/hub/models.json), generated {{models.generated_at}}). Configs only, no weights.

- **What people train.** Of the {{models.totals.config_read.n}} configs read: act {{models.totals.policy_types.act}}, smolvla {{models.totals.policy_types.smolvla}}, pi05 {{models.totals.policy_types.pi05}}, diffusion {{models.totals.policy_types.diffusion}}, groot {{models.totals.policy_types.groot}}.
- **What they start from.** {{models.totals.fine_tune_share.from_hub_checkpoint.pct}} % fine-tune a checkpoint on the Hub, most often `{{models.totals.top_base_checkpoints.0.checkpoint}}` ({{models.totals.top_base_checkpoints.0.fine_tunes}} fine-tunes) and `{{models.totals.top_base_checkpoints.1.checkpoint}}` ({{models.totals.top_base_checkpoints.1.fine_tunes}}). {{models.totals.fine_tune_share.from_scratch.pct}} % name no pretrained checkpoint.
- **What they train on.** {{models.totals.training_datasets.strong_train_config.models}} models ({{models.totals.training_datasets.strong_train_config.pct_of_scope}} % of the scope) name their training dataset in `train_config.json`; {{models.totals.training_datasets.weak_card_only.models}} more name one only on their card. The most trained-on: `{{models.totals.top_train_datasets.0.dataset}}` ({{models.totals.top_train_datasets.0.models}} models), `{{models.totals.top_train_datasets.1.dataset}}` ({{models.totals.top_train_datasets.1.models}}), `{{models.totals.top_train_datasets.2.dataset}}` ({{models.totals.top_train_datasets.2.models}}).
- **Lineage gaps.** {{models.totals.training_datasets.strong_train_config.models_without_a_known_dataset.n}} of those {{models.totals.training_datasets.strong_train_config.models}} ({{models.totals.training_datasets.strong_train_config.models_without_a_known_dataset.pct}} %) name a training dataset RoboCensus did not find among the {{models.known_datasets.known_datasets}} datasets it has read: private, deleted, renamed or not tagged LeRobot. Their training data cannot be checked from the Hub.
- `robocensus models-for`, `fit` and `lineage` answer the same questions for one dataset, robot or checkpoint.

<!--end-->## The problem

Robot datasets on the Hub look alike but do not combine. lerobot 0.7.1 trains on one dataset at a time, and merging two datasets needs the same fps, robot type and identical features. You find out at training time.

- **{{state.camera_naming.same_robot_pairs_differ.pct}} %** of same-robot dataset pairs use different camera keys ({{state.camera_naming.same_robot_pairs_differ.k}} of {{state.camera_naming.same_robot_pairs_differ.n}} pairs, [state.json](data/state.json)). Same arm, same task, and still no merge.
- RoboCensus records the merge key of every dataset lerobot can read: across the whole Hub, **{{hub.totals.merge_now.with_partner.pct}} %** ({{hub.totals.merge_now.with_partner.n}} of {{hub.totals.merge_now.datasets}}) have at least one merge partner, but only **{{hub.totals.merge_now.with_partner_other_owner.pct}} %** have one from another owner. `robocensus partners <your dataset>` lists them and prints the merge recipe.
- Of the readable v3.x datasets with no merge partner, **{{state.merge.rename_only.no_partner_rename_only_of_no_partner.pct}} %** ({{state.merge.rename_only.no_partner_rename_only_of_no_partner.k}} of {{state.merge.rename_only.no_partner_rename_only_of_no_partner.n}}) differ from a group of at least {{state.merge.rename_only.min_group}} datasets only in their camera key names ([rule](data/state.json)). lerobot 0.7.1 has no rename operation; `robocensus fix` renames the camera keys on a local copy ([Fix a dataset so it merges](#fix-a-dataset-so-it-merges)).
<!--if:duplicates.totals.redundant_copies-->- Some of it is the same data uploaded twice. At least **{{duplicates.totals.redundant_copies}}** readable datasets are byte-identical copies of another one ({{duplicates.totals.identical_groups}} groups, {{duplicates.totals.cross_owner_groups}} of them across different owners; same data file hashes on the Hub, [duplicates.json](data/duplicates.json)). `partners` and `mix` keep one copy, so a mix does not count the same episodes twice.
<!--end-->

![Bar chart, top 8 robot types by dataset count, datasets vs distinct camera-key sets: {{state.camera_naming.same_robot_pairs_differ.pct|percent}} of same-robot dataset pairs ({{state.camera_naming.same_robot_pairs_differ.k}} of {{state.camera_naming.same_robot_pairs_differ.n}}) use different camera keys](docs/img/camera-fragmentation.svg)

- **{{state.hub_estimate.readable_with_stats_and_usable_task.pct}} %** (95 % CI {{state.hub_estimate.readable_with_stats_and_usable_task.ci95|cip}}) of LeRobot datasets on the Hub have readable metadata, a stats file and a task string that says what the robot does ([method](data/state.json): census strata counted exactly, the rest estimated from a seeded random sample). The rest fail at least one of the three.
- **{{state.tasks.all_tasks_uninformative.pct}} %** of harvested datasets with task text declare only placeholders such as `test`, single words or text with no letters ([rule](data/state.json)).

![Bar chart, Hub-wide estimate over the {{state.hub_estimate.listed}} LeRobot datasets listed: readable metadata {{state.hub_estimate.meta_readable.pct|percent}} (95 % CI {{state.hub_estimate.meta_readable.ci95|cip}}), with a stats file {{state.hub_estimate.readable_with_stats.pct|percent}} (95 % CI {{state.hub_estimate.readable_with_stats.ci95|cip}}), with a usable task {{state.hub_estimate.readable_with_stats_and_usable_task.pct|percent}} (95 % CI {{state.hub_estimate.readable_with_stats_and_usable_task.ci95|cip}})](docs/img/hub-usable.svg)

For: people who build pre-training or co-training mixes, and SO-100/SO-101 owners who want more data from the same robot and camera layout. RoboCensus complements the Hub and `lerobot-annotate`: it hosts no data and reads no video. Datasets it marks `uninformative` are candidates for video-based relabelling with `lerobot-annotate`.

## Quickstart

```bash
git clone {{links.repo_url}} robocensus && cd robocensus
uv sync
uv run robocensus partners YOUR_HF_USER/your-dataset   # any public LeRobot dataset
uv run robocensus check YOUR_HF_USER/your-dataset
uv run robocensus fix plan YOUR_HF_USER/your-dataset
uv run robocensus ask "so101, wrist camera, pick and place, commercial license"
uv run robocensus mix --user YOUR_HF_USER --name so101-pick \
    --robot-type so101_follower --skill pick_place --loadable data/loadable.json
```

- `partners` reads your dataset's `meta/info.json` from the Hub (no token), computes its merge key and lists the census datasets lerobot 0.7.1 could merge with it, plus the merge and train commands. `--offline` works for datasets already in the census.
- `check` gives your dataset a report card (format, metadata, stats file, task text, merge, camera keys), each PASS, FIX or INFO, with the lerobot 0.7.1 command where one exists; `--badge` prints a badge for your dataset card.
- `ask` runs offline on the committed index (`data/census.jsonl`): keyword parser, deterministic filter and ranking, no key, no network. With `--llm live` the question goes to Fireworks (`model="auto"`, needs `FIREWORKS_API_KEY`); code checks the filter it proposes, and the LLM never adds a dataset.
- `mix` prints the datasets it includes (each stamped `verified loadable on <date> (lerobot 0.7.1)` when it was opened with lerobot, else `not verified`), the datasets it excludes with a reason, the recipe (merge, task rewrite, train) and `Training utility: not measured.` Add `--json plan.json` to save the plan.
- Browse everything: `uv run robocensus site build && python -m http.server -d site 8000`, then open <http://localhost:8000>.

### Fix a dataset so it merges

lerobot 0.7.1 merges datasets only when their features are identical, and it has no operation to rename a feature. Many datasets differ from a merge group only in their camera key names. `fix` closes that gap.

```bash
uv run robocensus fix plan YOUR_HF_USER/your-dataset   # offline: the steps and the exact commands
uv run robocensus fix apply --root ./your-dataset --out ./your-dataset-fixed \
    --rename observation.images.laptop=observation.images.front
```

- `fix plan` reads the census and picks the largest group your dataset can join by camera renames only, or the dataset you give with `--target`. It prints the commands: download, convert (codebase v2.1), rename, then lerobot's own merge. It refuses when renames are not enough (other fps, robot type, state or action dims, camera resolution) and says why.
- `fix apply` renames camera keys in a local LeRobot v3.0 copy: `meta/info.json`, `meta/stats.json`, the episode metadata columns, image columns in `data/` and the `videos/<key>/` folders. It never uses the network and never pushes. Check that each renamed camera shows the same view as the group's camera: the census compares camera formats, not pixels.
- Run with lerobot 0.7.1 on public Hub datasets ([fix-proof.json](data/fix-proof.json)): lerobot's merge rejected the unfixed copy in all {{fix_proof.totals.merge_rejected_before_fix}} cases. After `fix apply`, {{fix_proof.totals.merged_and_reopened}} of {{fix_proof.totals.cases}} merged and reopened with `LeRobotDataset`, {{fix_proof.totals.convert_plus_rename_merged}} of them converted from v2.1 first. The other {{fix_proof.totals.failed_after_fix}} failed later in the merge: their parquet files store float64 where the partner stores float32, and lerobot's merge check does not compare that. Training utility: not measured.

### How should I record so my data merges?

```bash
uv run robocensus robot so101_follower
```

- Reads the Hub-wide scan offline: datasets, codebase versions, fps, camera layouts, merge groups with their owner counts, and licenses.
- It recommends the layout shared by the most owners, not the largest single-lab upload. For `so101_follower`: {{ex_robot.record_like.fps}} fps, {{ex_robot.record_like.camera_text}}, state {{ex_robot.record_like.state_dim}}, action {{ex_robot.record_like.action_dim}}. That joins {{ex_robot.record_like.joins_datasets}} datasets from {{ex_robot.record_like.joins_owners}} owners ({{ex_robot.record_like.joins_episodes}} episodes). Copy `features` and `fps` from `{{ex_robot.record_like.copy_features_from}}`'s `meta/info.json` before you record.
- The same robot type is split into {{ex_robot.merge.groups}} feature layouts; {{ex_robot.merge.with_partner.pct}} % of its readable datasets have at least one merge partner ([output](data/examples/robot-so101_follower.json)).

### Can these two be merged?

```bash
uv run robocensus diff lerobot/svla_so101_pickplace dreamscale-labs/so101-pick-place
```

- MERGEABLE, FIXABLE or BLOCKED under lerobot 0.7.1's rules (one robot type, one fps, identical features), with each difference and its fix. A v2.1 dataset is compared as it will be after lerobot's converter. `--offline` uses the scan only; otherwise a dataset the scan lacks is read live.
- That pair: `{{ex_diff.verdict}}` ([output](data/examples/diff-mergeable.json)).

### Did this dataset change between versions?

```bash
uv run robocensus drift lerobot/svla_so100_pickplace          # its v2.1 tag vs main
uv run robocensus drift lerobot/svla_so101_pickplace --vs dreamscale-labs/so101-pick-place
```

- Compares two revisions, or two copies, through `meta/info.json` and the stats files only (no data download). Verdicts: `same`, `format_only`, `data_changed`, `calibration_changed`, `incomparable`.
- `lerobot/svla_so100_pickplace`, v2.1 tag vs main: `{{drift.examples.0.verdict}}`. `{{drift.examples.0.flagged.0.name}}` fits x → 90 − x (a mirror) and `{{drift.examples.0.flagged.1.name}}` fits x → x − 90 (an offset), in `observation.state` and `action` alike, over the same {{drift.examples.0.counts.total_episodes.1}} episodes and {{drift.examples.0.counts.total_frames.1}} frames. The other joints did not move. That is consistent with a recalibration: a model trained on one revision sees those two joints in a different frame from the other. A forum post had found it by hand ([post]({{drift.source_post}})).
- The {{drift.verdicts.format_only}} other v2.1 → v3.0 conversions checked kept their statistics (`format_only`) ([examples](data/drift-examples.json)).

<!--if:train_utility.verdict-->### Does merging help training? One pre-registered proxy

lerobot can merge a group, but does the extra data help a model? RoboCensus ran one proxy test. Its [design](data/train-utility-design.json) was committed before any model was fit, in the development history; the [results](data/train-utility-proof.json) record the design file's sha256, so the design here is the one the run read.

- **Setup.** 5 datasets of one `so101_follower` merge group. A small MLP predicts actions from robot state (no images) on each dataset's held-out episodes, trained on the dataset alone or on the dataset plus the rest of the group, with the same number of steps. Episodes copied from a held-out episode into another dataset were dropped first.
- **Result.** With the group, held-out action error was lower in {{train_utility.primary_test.pairs_lower}} of {{train_utility.primary_test.pairs}} seed pairs (exact Wilcoxon p = {{train_utility.primary_test.wilcoxon_exact.p_two_sided|sci}}; the pairs share data, so this overstates the evidence). Pre-registered verdict: `{{train_utility.verdict}}`, for this proxy.
- **Against it.** A linear model shows the opposite for most of the 5 datasets; the gain grows with training length (the dataset-alone runs overfit); and the group without the dataset also beat the dataset alone in {{train_utility.transfer_test.pairs_lower}} of {{train_utility.transfer_test.pairs}} pairs.
- **Not measured:** images, a real LeRobot policy (ACT, diffusion, SmolVLA), success rates, closed-loop control, other robots. It is {{train_utility.wording}}.

<!--end-->### Does this checkpoint fit my data?

```bash
uv run robocensus fit WY1007/act_so101_red_cube YOUR_HF_USER/your-dataset
uv run robocensus fit --policy smolvla YOUR_HF_USER/your-dataset   # also pi05, pi0; act = train from scratch
uv run robocensus fit WY1007/act_so101_red_cube --robot so101_follower
uv run robocensus models-for YOUR_HF_USER/your-dataset --top 10
uv run robocensus lineage lerobot/smolvla_base
```

- `fit` compares the checkpoint's `config.json` and `train_config.json` with the dataset's `meta/info.json`. It checks camera keys, count and shape, state and action dims, fps against the training dataset, the dataset format and, for language policies, the census task label. The robot type is the training dataset's `robot_type`; a different one warns and never blocks.
- Verdicts: `ready`; `ready_with_renames`, with the exact `--rename_map`; `fine_tune_only` for base checkpoints such as `smolvla_base` and `pi05_base`, with padding, `--policy.empty_cameras` and normalization stats explained; `incompatible`, each reason with a one-line fix when one exists. Every flag was read in the lerobot 0.7.1 source ([notes §9](docs/lerobot-0.7.1-notes.md)).
- `models-for` ranks the checkpoints in the model scan (`data/hub/models.jsonl.gz`) by verdict, then by link to your dataset or a merge partner, then by downloads. It keeps the strong link ("trained on", from `train_config.json`) apart from the weak one ("the card declares").
- `lineage` follows `pretrained_path`, then the card's `base_model`, up to 8 hops, and lists the fine-tunes found in the scan.
- Live reads are anonymous Hub requests; `--offline` uses the committed rows only. Nine real pairs, run on 2026-12-20: [data/fit-examples.json](data/fit-examples.json).
- **Interface compatibility only.** `ready` means the checkpoint's declared inputs match the dataset's features as lerobot 0.7.1 reads them. Nothing is loaded or run, and it does not mean the policy works on your robot. Policy performance: not measured.

## Use it from a coding agent

RoboCensus speaks MCP (stdio), so any coding agent can query the census while it works. Install the extra (`uv sync --extra mcp`) in your clone (`<repo>` below: the folder with `pyproject.toml` and `data/`) and add the server to your MCP client:

```json
{
  "mcpServers": {
    "robocensus": {
      "command": "uv",
      "args": ["run", "--directory", "<repo>", "robocensus", "mcp"]
    }
  }
}
```

Then ask it, for example: "which so101 datasets have a wrist camera, pick and place, and a commercial license?" The eleven tools are `census_ask`, `census_record`, `census_partners`, `census_mix`, `census_state`, `census_fix_plan`, `census_robot`, `census_diff`, `census_drift`, `census_fit` and `census_models_for`. They run offline on the committed `data/` files; only `census_partners` and `census_fit` with `offline=false`, and `census_drift`, read the public Hub.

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
- **Copies are checked, not guessed.** `robocensus dupes` takes datasets with the same robot type, fps, merge key, episode and frame counts, lists their `data/` files on the Hub and compares the file hashes. Equal sets mean the same data. `mix` keeps the most downloaded copy; `partners` keeps your dataset and leaves its copies out of the recipe.
- **Loadability is tested, not inferred.** `scripts/verify_loadable.py` opens each dataset with lerobot 0.7.1 (`LeRobotDatasetMetadata` plus one frame, streaming, else episode 0) and writes `data/loadable.json`.
- **Mix follows lerobot 0.7.1 as it is.** `lerobot-train` takes one `repo_id` (a list raises `NotImplementedError`). A Mix is the largest group with the same robot type, fps, cameras and shapes, dims and joint names, merged with `lerobot-edit-dataset` into one repo, then trained with `lerobot-train`. Codebase v2.x datasets (lerobot 0.7.1 reads v3.x only), evaluation rollouts and uninformative tasks are excluded, each with its reason. Every flag in the recipe was read in the lerobot 0.7.1 source: [docs/lerobot-0.7.1-notes.md](docs/lerobot-0.7.1-notes.md).

## Trust

| Check | Result | Source |
|---|---|---|
<!--if:audit.n_answered-->| Human audit: task label correct | {{audit.fields.task_label.raw_agreement|pct}} (Wilson 95 % CI {{audit.fields.task_label.ci95|ci}}), {{audit.fields.task_label.n_decided}} decided items | [audit.json](data/audit/audit.json) |<!--end-->
<!--if:audit.n_answered-->| Human audit: camera roles correct | {{audit.fields.camera_roles.raw_agreement|pct}} (Wilson 95 % CI {{audit.fields.camera_roles.ci95|ci}}), {{audit.fields.camera_roles.n_decided}} decided items | [audit.json](data/audit/audit.json) |<!--end-->
<!--if:audit.n_answered-->| Informative vs uninformative: Cohen's kappa | {{audit.fields.task_status.kappa.value}} on {{audit.fields.task_status.kappa.n}} items | [audit.json](data/audit/audit.json) |<!--end-->
<!--if:audit.n_answered-->| Audit sample | {{audit.n_answered}} answered of {{audit.n_sampled}}, seed {{audit.seed}}, auditor: the builder, {{audit.date}} | [audit.json](data/audit/audit.json) |<!--end-->
<!--if:agent_audit.n_answered-->| Agent audit 1, **not human** (a Claude Code subagent read the same source text the labeler saw), same seeded sample: task label right | {{agent_audit.fields.task_label.raw_agreement|pct}} of {{agent_audit.fields.task_label.n_decided}} decided (Wilson 95 % CI {{agent_audit.fields.task_label.ci95|ci}}); camera roles {{agent_audit.fields.camera_roles.raw_agreement|pct}} of {{agent_audit.fields.camera_roles.n_decided}} | [audit.json](data/audit-agent/audit.json), [answers](data/audit-agent/answers.json) |
| Agent audit 2, **not human** (a different model, blind to audit 1), same sample: task label right | {{agent_audit_b.fields.task_label.raw_agreement|pct}} of {{agent_audit_b.fields.task_label.n_decided}} decided; camera roles {{agent_audit_b.fields.camera_roles.raw_agreement|pct}} | [audit.json](data/audit-agent-2/audit.json), [answers](data/audit-agent-2/answers.json) |
| The two agent audits agree with each other | same task verdict on {{agent_compare.fields.task_label.same}} of {{agent_compare.fields.task_label.n}} items, Cohen's kappa {{agent_compare.fields.task_label.kappa}}. Audit 1 called {{agent_audit.fields.task_label.wrong}} task labels wrong, audit 2 called {{agent_audit_b.fields.task_label.wrong}}. Agent audits are not a stand-in for a human one | [compare.json](data/audit-agent/compare.json) |
<!--end--><!--ifnot:audit.n_answered-->| Human audit | in progress: a seeded sample is being judged by hand; results land in `data/audit/audit.json` | [audit.py](src/robocensus/audit.py) |
<!--end--><!--if:agreement.n_compared-->| Second, independent Nexus run ({{agreement.run_b}}) on {{agreement.n_compared}} seeded datasets: task status agrees | {{agreement.task_status.raw_agreement|pct}} (Wilson 95 % CI {{agreement.task_status.ci95|ci}}), Cohen's kappa {{agreement.task_status.kappa}}; skill {{agreement.skill_when_both_informative.raw_agreement|pct}}; camera role per key {{agreement.camera_role_per_key.raw_agreement|pct}}. Consistency between two agent runs, not correctness | [agreement.json](data/agreement/agreement.json) |
<!--end-->| Abstentions (`uninformative`) | {{index.task_status.uninformative}} of {{index.normalized}} records ({{index.validation.abstention_rate|pct}}) | [index_stats.json](data/index_stats.json) |
| Records with a rejected field | {{index.validation.records_with_rejections}}; per field: {{index.validation.rejections}} | [index_stats.json](data/index_stats.json) |
| Camera role vs key-name heuristic | {{index.validation.role_disagreements}} disagreements (flagged, kept) | [index_stats.json](data/index_stats.json) |
| Served models, as reported | {{index.served_models_records}} | [index_stats.json](data/index_stats.json) |
| Opened with lerobot 0.7.1 | {{loadable.passed}} of {{loadable.checked}} on {{loadable.date}}; the one failure is a codebase v2.1 dataset included on purpose (lerobot 0.7.1 reads v3.x only) | [loadable.json](data/loadable.json) |
| Merge key vs lerobot's own merge check | {{loadable_parity.pairs_agree}} of {{loadable_parity.pairs_checked}} dataset pairs agree | [merge_key_parity.json](data/merge_key_parity.json) |

The auditor judges each label as correct, wrong or can't tell, so task label and camera roles report raw agreement with a Wilson interval. Kappa needs two sets of category labels; it is computed only for informative vs uninformative. Every record keeps its `served_model` and `rejected_fields`, so you can filter by either.

## Built with Fireworks Nexus

- **Labels.** The semantic fields of {{index.normalized}} datasets were written by a Fireworks Nexus coding agent: `nexus claude` with the Auto router, working through batch files of 10 datasets each. Each run was one session launched from a task queue on a small server ([labeling_runs.json](data/labeling_runs.json)): run {{index.labeling_runs.0.id}} labeled {{index.labeling_runs.0.records}} datasets in {{index.labeling_runs.0.calls}} model calls (served: {{index.labeling_runs.0.served_models}}); run {{index.labeling_runs.1.id}} labeled {{index.labeling_runs.1.records}} in {{index.labeling_runs.1.calls}} calls (served: {{index.labeling_runs.1.served_models}}). The Auto router chose the model per call; the shares are counted from each session's own logs (calls only). `INSTRUCTIONS.md` tells it to label by reading and forbids keyword scripts. Its answers pass through the same validator as an API answer.
- **Served model.** Each record stores the model the session reported, or `nexus-auto (not reported)` when it reported none. RoboCensus never invents a model name.
- **No speed or cost claim.** RoboCensus reports calls and served-model shares only; it makes no speed claim and publishes no amounts.
- **API path.** `robocensus index --llm live` calls Fireworks chat completions with `model="auto"` and logs the served model, tokens and latency of each call to `data/llm_calls.jsonl` (no prompts, no key); `ask --llm live` prints them. The published index was labeled through the agent path.

## Limits

- **Coverage.** Facts for a stratified slice, not for all {{state.listing.listed}} listed datasets: every dataset of the `lerobot` and `HuggingFaceVLA` orgs, the top {{state.generated_from.slice.top_n_by_downloads}} by downloads, SO-100/SO-101/Koch/LeKiwi datasets until the slice reaches {{state.generated_from.slice.target}}, and a seeded random sample of {{state.generated_from.slice.random_n}} for Hub-wide estimates. Labels for {{index.normalized}}.
- **Metadata only.** No video and no data files are read, so still frames, action spikes and what the cameras see are not measured.
- **Two meanings of "loads".** In the index, `loads_meta` means `meta/info.json` was readable. "Verified loadable" means opened with lerobot 0.7.1, and only {{loadable.checked}} datasets were opened, chosen, not random: {{loadable.list}}.
- **Merge check is a mirror, not lerobot itself.** Each record carries `features_merge_key`, a hash of the features exactly as lerobot 0.7.1's merge compares them. On 80 real datasets it agreed with lerobot's own `features_equal_for_merge` on all 3,160 pairs ([merge_key_parity.json](data/merge_key_parity.json), [script](scripts/check_merge_key_parity.py)), and one merge plus two training steps were run end to end ([mix-proof.json](data/mix-proof.json)). Larger mixes were not merged.
- **Licenses are declared** in the dataset card, not checked.
- **Card excerpts are quotes.** Each record keeps up to 1,500 characters of its dataset card (`card_excerpt`) so every label can be checked against the text the agent read. That text stays under its authors' license; e-mail addresses and home-directory user names are removed at harvest.
<!--if:audit.n_answered-->- **One auditor** (the builder), {{audit.n_sampled}} items.
<!--end--><!--ifnot:audit.n_answered-->- **Audit in progress.** Until `data/audit/audit.json` exists, label accuracy is not measured.
<!--end-->
- **Training utility of a policy: not measured.** RoboCensus does not claim that a mix improves a policy. One proxy (state-only action prediction, one group) is reported above with its limits.
- **`task_canonical` on multi-task datasets is one of the tasks, not a summary.** `task_status` says `multi`, but with hundreds of distinct task strings the one named can be arbitrary (agent audit 1 flagged `IPEC-COMMUNITY/bridge_orig_lerobot` and `IPEC-COMMUNITY/droid_lerobot`). Filter on `task_status`, not on the canonical task, for those.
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
uv run robocensus export-hf --out hf/     # hf/data/census.parquet (labeled slice), hf/data/hub.parquet (whole Hub) + hf/README.md
uv run robocensus charts --out docs/img/
```

## License

Apache-2.0. Dataset licenses are those declared by each dataset's authors.
