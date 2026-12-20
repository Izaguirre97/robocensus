# RoboCensus

**Pre-flight checks for LeRobot: before you merge datasets and before you fine-tune a checkpoint.**

Both steps fail late today.

- **Merging.** lerobot merges datasets only when fps, robot type and features are identical, and you find out when its merge rejects them. Renaming features so that two datasets merge is an open request ([lerobot#2326](https://github.com/huggingface/lerobot/issues/2326)). lerobot's own `community_dataset_v3` card warns that using its datasets as they are "will likely result in random collate errors and warnings during training" ([card](https://huggingface.co/datasets/lerobot/community_dataset_v3)).
- **Fine-tuning.** When a camera is missing and it is not the last one, PI0, PI05 and SmolVLA put the other cameras in the wrong input slots, and "nothing warns about it" ([lerobot#5118](https://github.com/huggingface/lerobot/issues/5118), open on 2026-12-20). A fine-tune keeps the checkpoint's input features, so a camera the checkpoint does not read is ignored without a warning ([lerobot#4517](https://github.com/huggingface/lerobot/issues/4517)).

RoboCensus answers before you start, from metadata only: no token, no video, no weights.

- **Before you merge.** `diff A B` says `MERGEABLE`, `FIXABLE` or `BLOCKED`, and why. `partners` lists the public datasets that merge with yours. `fix apply` renames camera keys on a local copy, in every place lerobot 0.7.1 stores them (`meta/info.json`, stats, episode and data parquet files, video folders): the camera part of the rename that #2326 asks for. `check` is a report card for one dataset.
- **Before you fine-tune.** `fit` says whether a checkpoint's declared inputs match your dataset or your robot, prints the `lerobot-train` flags, and flags the two silent cases above. `models-for` lists the checkpoints that take your data.

To know which datasets merge with yours, RoboCensus scanned all {{hub.scope.listed}} LeRobot datasets listed on Hugging Face ({{hub.totals.info_read.n}} with a readable `meta/info.json`) and {{models.totals.config_read.n}} checkpoint configs. One robot type, `{{hub.totals.fragmentation.0.robot_type}}` (lerobot's name for SO-100 and SO-101 arms), is split into **{{hub.totals.fragmentation.0.merge_groups}}** feature layouts across {{hub.totals.fragmentation.0.datasets}} readable Hub datasets.

For SO-100/SO-101 owners who want more data for their arm, anyone building a training mix, and anyone fine-tuning SmolVLA or PI0 on their own data. A command line, an MCP server for coding agents and a static explorer, all over committed data files. Each number comes from a committed data file, linked in its section; [Trust](#trust) and [Limits](#limits) say what was checked and what was not.

<!--if:links.site_url-->**[Open the explorer]({{links.site_url}})**<!--end--><!--if:links.hf_dataset_url--> · **[The census on Hugging Face]({{links.hf_dataset_url}})**<!--end--><!--if:links.site_url-->

<!--end-->## Quickstart

```bash
git clone {{links.repo_url}} robocensus && cd robocensus
uv sync
uv run robocensus partners YOUR_HF_USER/your-dataset   # any public LeRobot dataset
uv run robocensus partners YOUR_HF_USER/your-dataset --user YOUR_HF_USER --name my-mix   # adds the merge and train recipe
uv run robocensus fix plan YOUR_HF_USER/your-dataset
uv run robocensus fit --policy smolvla YOUR_HF_USER/your-dataset
uv run robocensus check YOUR_HF_USER/your-dataset
uv run robocensus ask "so101, wrist camera, pick and place, commercial license"
```

- `partners` searches the {{state.harvested}} census records and the Hub scan for datasets lerobot 0.7.1 could merge with yours (same robot type, fps and merge key). It reads your dataset's row from the Hub scan, or its `meta/info.json` live (no token) when the scan does not have it; `--offline` uses the committed rows only. The merge and train commands print only with `--user` and `--name` (the repo the merge would create). A partner with the same data-file hashes as another one is marked `[copy]` and left out of the recipe and the totals. A partner with the same episode and frame counts as yours or as a higher-ranked partner is marked `[dup?]` (possibly the same data uploaded again; tasks compared when both are known), and a second totals line counts without them.
- `fix plan` picks the largest group your dataset can join by camera renames only and prints the steps ([Fix a dataset so it merges](#fix-a-dataset-so-it-merges)).
- `fit --policy smolvla` prints the verdict and the exact `lerobot-train` flags ([Does this checkpoint fit my data?](#does-this-checkpoint-fit-my-data)).
- `check` gives your dataset a report card (format, metadata, stats file, task text, merge, camera keys), each PASS, FIX or INFO, with the lerobot 0.7.1 command where one exists. Its merge section searches the census and the Hub scan, like `partners`, flags `[dup?]` the same way and says how many datasets it searched. `--badge` prints a badge for your dataset card.
- `ask` runs offline on the committed index (`data/census.jsonl`): keyword parser, deterministic filter and ranking, no key, no network. With `--llm live` the question goes to Fireworks (`model="auto"`, needs `FIREWORKS_API_KEY`); code checks the filter it proposes, and the LLM never adds a dataset.
- Browse everything: `uv run robocensus site build && python -m http.server -d site 8000`, then open <http://localhost:8000>.

### Requirements and settings

- **Requirements.** Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). CI runs Python 3.11 and 3.12 on Linux. No GPU, no Hugging Face token, no API key for any check.
- **Dependencies.** `uv sync` installs the base: `httpx`, `jsonschema`, `pyarrow` (pinned in `uv.lock`). Extras: `uv sync --extra mcp` for the MCP server, `uv sync --extra dev` for tests and lint (`pytest`, `ruff`). `lerobot` is not a dependency; it was only used, in a separate venv, for the proofs in [Reproduce](#reproduce).
- **Model settings.** The checks (`check`, `diff`, `partners`, `fix`, `robot`, `fit`, `models-for`, `drift`) use no model. Two places use one:
  - the labels in the census were written by a Fireworks Nexus coding agent (`nexus claude`, Auto router: the model is picked per call; [Built with Fireworks Nexus](#built-with-fireworks-nexus));
  - `index --llm live` and `ask --llm live` call `https://api.fireworks.ai/inference/v1/chat/completions` with `model="auto"`, the key from the `FIREWORKS_API_KEY` environment variable, and log the served model of each call. Without `--llm live` nothing calls a model.

## What it answers

Each answer with a link is a real run on the committed data; the link holds the full output.

| You want to know | Run | What it said |
|---|---|---|
| Which public datasets can I merge mine with? | `robocensus partners YOUR_HF_USER/your-dataset` | the datasets with identical features, from the census and the Hub scan; with `--user YOUR_HF_USER --name my-mix`, the merge and train commands |
| Can these two datasets be merged? | `robocensus diff A B` | `MERGEABLE`, `FIXABLE` (with the steps) or `BLOCKED`, with each side's episodes and frames and every difference ([output](data/examples/diff-mergeable.json)) |
| Mine almost matches. How do I fix it? | `robocensus fix plan` / `fix apply` | camera renames on a local copy; {{fix_proof.totals.merged_and_reopened}} of {{fix_proof.totals.cases}} real cases then merged with lerobot ([proof](data/fix-proof.json)) |
| Will this checkpoint fit my data or my robot? | `robocensus fit --policy smolvla lerobot/svla_so101_pickplace` | `{{ex_fit.verdict}}`, with the exact `lerobot-train` flags ([output](data/examples/fit-smolvla-svla_so101_pickplace.json)) |
| Which checkpoints take my dataset? | `robocensus models-for lerobot/svla_so101_pickplace` | of {{ex_models_for.configs_readable}} readable configs: {{ex_models_for.by_verdict.ready}} as is, {{ex_models_for.by_verdict.ready_with_renames}} with camera renames, {{ex_models_for.by_verdict.fine_tune_only}} by fine-tuning ([output](data/examples/models-for-svla_so101_pickplace.json)) |
| Did this dataset change between versions? | `robocensus drift lerobot/svla_so100_pickplace` | `{{drift.examples.0.verdict}}`: two joints fit one linear map each, same {{drift.examples.0.counts.total_frames.1}} frames ([examples](data/drift-examples.json)) |
| How should I record so my data merges with other people's? | `robocensus robot so101_follower` | the layout most owners share: {{ex_robot.record_like.fps}} fps, {{ex_robot.record_like.camera_text}}, joins {{ex_robot.record_like.joins_datasets}} datasets from {{ex_robot.record_like.joins_owners}} owners; with {{ex_robot.record_like_by_camera_count.1.camera_text}}, {{ex_robot.record_like_by_camera_count.1.joins_datasets}} datasets from {{ex_robot.record_like_by_camera_count.1.joins_owners}} owners ([output](data/examples/robot-so101_follower.json)) |
| Is my dataset ready to share? | `robocensus check YOUR_HF_USER/your-dataset` | a report card: format, metadata, stats, task text, merge partners, camera keys |
| What was this model fine-tuned from, and what was fine-tuned from it? | `robocensus lineage lerobot/smolvla_base` | {{ex_lineage.fine_tunes_total}} of the {{ex_lineage.models_scanned}} listed models name it as their parent (by link: {{ex_lineage.fine_tunes_by_via}}) ([output](data/examples/lineage-smolvla_base.json)) |
| Find datasets in plain English | `robocensus ask "so101, wrist camera, pick and place"` | ranked datasets from the labeled index, offline |
| Build one training set from many | `robocensus mix --user YOUR_HF_USER --name my-mix --robot-type so101_follower --skill pick_place` | the merge recipe, what it excludes and why |

Each output says what it read, when, and what it did not measure. Nothing here loads weights or runs a policy: model answers are interface compatibility only, and policy performance is not measured.

## The problem

Robot datasets on the Hub look alike but do not combine. lerobot 0.7.1 trains on one dataset at a time, and merging two datasets needs the same fps, robot type and identical features. You find out when lerobot's merge rejects them.

- **Across the whole Hub**, RoboCensus records the merge key of every dataset lerobot can read: **{{hub.totals.merge_now.with_partner.pct}} %** ({{hub.totals.merge_now.with_partner.n}} of {{hub.totals.merge_now.datasets}}) have at least one merge partner, but only **{{hub.totals.merge_now.with_partner_other_owner.pct}} %** have one from another owner: many groups are one lab's bulk uploads ([hub.json](data/hub/hub.json)).
- **The most common robot**, `{{hub.totals.fragmentation.0.robot_type}}`: {{hub.totals.fragmentation.0.datasets}} readable datasets from {{hub.totals.fragmentation.0.owners}} owners, split into **{{hub.totals.fragmentation.0.merge_groups}}** feature layouts. The largest layout holds {{hub.totals.fragmentation.0.largest_group_pct}} % of them.
- **In the census slice** ({{state.read_ok.k}} readable datasets), **{{state.camera_naming.same_robot_pairs_differ.pct}} %** of same-robot dataset pairs use different camera keys ({{state.camera_naming.same_robot_pairs_differ.k}} of {{state.camera_naming.same_robot_pairs_differ.n}} pairs, [state.json](data/state.json)). Same arm, same task, and still no merge.
- **In the census slice**, of the readable v3.x datasets with no merge partner, **{{state.merge.rename_only.no_partner_rename_only_of_no_partner.pct}} %** ({{state.merge.rename_only.no_partner_rename_only_of_no_partner.k}} of {{state.merge.rename_only.no_partner_rename_only_of_no_partner.n}}) differ from a group of at least {{state.merge.rename_only.min_group}} datasets only in their camera key names ([rule](data/state.json)). lerobot 0.7.1 has no rename operation; `robocensus fix` renames the camera keys on a local copy.
<!--if:duplicates.totals.redundant_copies-->- **Some of it is the same data uploaded twice.** In the census slice, at least **{{duplicates.totals.redundant_copies}}** readable datasets have the same data-file hashes on the Hub as another one ({{duplicates.totals.identical_groups}} groups, {{duplicates.totals.cross_owner_groups}} of them across different owners; [duplicates.json](data/duplicates.json)). `partners` and `mix` keep one of those copies. Beyond the slice, `partners` and `check` only flag possible re-uploads (`[dup?]`, same counts, data files not compared).
<!--end-->

![Bar chart, top 8 robot types by dataset count, datasets vs distinct camera-key sets: {{state.camera_naming.same_robot_pairs_differ.pct|percent}} of same-robot dataset pairs ({{state.camera_naming.same_robot_pairs_differ.k}} of {{state.camera_naming.same_robot_pairs_differ.n}}) use different camera keys](docs/img/camera-fragmentation.svg)

## What RoboCensus read

Coverage: {{hub.scope.listed}} LeRobot datasets listed and scanned · {{state.harvested}} harvested for the census slice ({{state.read_ok.k}} with facts)<!--if:index.normalized--> · {{index.normalized}} labeled<!--end--><!--if:models.totals.listed--> · {{models.totals.listed}} LeRobot model repos listed, {{models.totals.config_read.n}} checkpoint configs read<!--end--> · {{loadable.passed}} of {{loadable.checked}} datasets opened with lerobot {{loadable.lerobot_version}}.

### Every LeRobot dataset listed on the Hub

<!--if:hub.scope.complete-->RoboCensus requested `meta/info.json` of all {{hub.scope.listed}} LeRobot datasets listed on the Hub and read {{hub.totals.info_read.n}} ({{hub.totals.info_read.pct}} %; [hub.json](data/hub/hub.json), generated {{hub.generated_at}}).<!--end--><!--ifnot:hub.scope.complete-->RoboCensus read `meta/info.json` of {{hub.scope.rows}} of the {{hub.scope.listed}} LeRobot datasets listed on the Hub, most downloaded first ({{hub.scope.downloads_covered_pct}} % of all downloads; [hub.json](data/hub/hub.json), generated {{hub.generated_at}}).<!--end--> Metadata only, no token, no video.

- {{hub.totals.not_read.gated_or_private}} are gated or private, {{hub.totals.not_read.no_info_json}} have no `meta/info.json` and {{hub.totals.not_read.malformed_info_json}} have a malformed one.
- lerobot 0.7.1 can read **{{hub.totals.lerobot_071_readable.n}}** of them (codebase v3.x).
- `robocensus robot <robot_type>` shows a robot's layouts and the one to record with; `partners`, `check`, `fix plan` and `diff` search these rows too.

### The census slice

{{state.harvested}} datasets were harvested (`meta/info.json`, tasks file, card, stats file; see [Limits](#limits) for how they were chosen). {{state.read_ok.k}} could be read, and {{index.normalized}} were labeled by a Fireworks Nexus agent ([How it works](#how-it-works)).

- **{{state.hub_estimate.readable_with_stats_and_usable_task.pct}} %** (95 % CI {{state.hub_estimate.readable_with_stats_and_usable_task.ci95|cip}}) of LeRobot datasets on the Hub have readable metadata, a stats file and a task string that passes a fixed rule (not empty, not one word, not a placeholder such as `test`) ([method](data/state.json): census strata counted exactly, the rest estimated from a seeded random sample). The rest fail at least one of the three.
- **{{state.tasks.all_tasks_uninformative.pct}} %** of harvested datasets with task text declare only placeholders such as `test`, single words or text with no letters ([rule](data/state.json)). The ones the agent marks `uninformative` are candidates for video-based annotation (for example `lerobot-annotate`, which adds language columns; it does not rewrite the task text).
- Readable metadata, estimated from the slice: {{state.hub_estimate.meta_readable.pct|percent}}. Measured later over the whole Hub: {{hub.totals.info_read.pct}} % ({{hub.totals.info_read.n}} of {{hub.scope.listed}}, [hub.json](data/hub/hub.json)). Stats files and task text were read for the slice only, so those two shares stay estimates.

![Bar chart, Hub-wide estimate over the {{state.hub_estimate.listed}} LeRobot datasets listed: readable metadata {{state.hub_estimate.meta_readable.pct|percent}} (95 % CI {{state.hub_estimate.meta_readable.ci95|cip}}), with a stats file {{state.hub_estimate.readable_with_stats.pct|percent}} (95 % CI {{state.hub_estimate.readable_with_stats.ci95|cip}}), with a usable task {{state.hub_estimate.readable_with_stats_and_usable_task.pct|percent}} (95 % CI {{state.hub_estimate.readable_with_stats_and_usable_task.ci95|cip}})](docs/img/hub-usable.svg)

<!--if:models.totals.listed-->### The models on the Hub

RoboCensus read `config.json` and `train_config.json` of the {{models.totals.config_read.of}} most downloaded of the {{models.totals.listed}} LeRobot model repos listed on the Hub ({{models.totals.scope_downloads.pct}} % of all their downloads; [models.json](data/hub/models.json), generated {{models.generated_at}}). Configs only, no weights. {{models.totals.config_read.n}} configs were readable.

- **What people train.** Of the {{models.totals.config_read.n}} configs read: act {{models.totals.policy_types.act}}, smolvla {{models.totals.policy_types.smolvla}}, pi05 {{models.totals.policy_types.pi05}}, diffusion {{models.totals.policy_types.diffusion}}, groot {{models.totals.policy_types.groot}}.
- **What they start from.** {{models.totals.fine_tune_share.from_hub_checkpoint.pct}} % fine-tune a checkpoint on the Hub. Counting `pretrained_path` in the {{models.totals.config_read.n}} configs read, the most common are `{{models.totals.top_base_checkpoints.0.checkpoint}}` ({{models.totals.top_base_checkpoints.0.fine_tunes}}) and `{{models.totals.top_base_checkpoints.1.checkpoint}}` ({{models.totals.top_base_checkpoints.1.fine_tunes}}). {{models.totals.fine_tune_share.from_scratch.pct}} % name no pretrained checkpoint. `lineage` counts wider: over all {{ex_lineage.models_scanned}} listed models, card `base_model` included, {{ex_lineage.fine_tunes_total}} name `lerobot/smolvla_base` as their parent.
- **What they train on.** {{models.totals.training_datasets.strong_train_config.models}} models ({{models.totals.training_datasets.strong_train_config.pct_of_scope}} % of the scope) name their training dataset in `train_config.json`; {{models.totals.training_datasets.weak_card_only.models}} more name one only on their card. The most trained-on: `{{models.totals.top_train_datasets.0.dataset}}` ({{models.totals.top_train_datasets.0.models}} models), `{{models.totals.top_train_datasets.1.dataset}}` ({{models.totals.top_train_datasets.1.models}}), `{{models.totals.top_train_datasets.2.dataset}}` ({{models.totals.top_train_datasets.2.models}}).
- **Lineage gaps.** {{models.totals.training_datasets.strong_train_config.models_without_a_known_dataset.n}} of those {{models.totals.training_datasets.strong_train_config.models}} ({{models.totals.training_datasets.strong_train_config.models_without_a_known_dataset.pct}} %) name a training dataset that is not among the {{models.known_datasets.known_datasets}} LeRobot datasets listed: private, deleted, renamed or not tagged LeRobot. Their training data cannot be checked from the Hub.
- `robocensus models-for`, `fit` and `lineage` answer the same questions for one dataset, robot or checkpoint.

<!--end-->## Commands

### Fix a dataset so it merges

lerobot 0.7.1 merges datasets only when their features are identical, and it has no operation to rename a feature. Many datasets differ from a merge group only in their camera key names. `fix` closes that gap.

```bash
uv run robocensus fix plan YOUR_HF_USER/your-dataset   # the steps and the exact commands
uv run robocensus fix apply --root ./your-dataset --out ./your-dataset-fixed \
    --rename observation.images.laptop=observation.images.front
```

- `fix plan` searches the census and the Hub scan and picks the largest group your dataset can join by camera renames only, or the dataset you give with `--target`. It prints the commands: download, convert (codebase v2.1), rename, then lerobot's own merge. It refuses when renames are not enough (other fps, robot type, state or action dims, camera resolution) and says why.
- `fix apply` renames camera keys in a local LeRobot v3.0 copy: `meta/info.json`, `meta/stats.json`, the episode metadata columns, image columns in `data/` and the `videos/<key>/` folders. It never uses the network and never pushes. Check that each renamed camera shows the same view as the group's camera: the census compares camera formats, not pixels.
- Run with lerobot 0.7.1 on public Hub datasets ([fix-proof.json](data/fix-proof.json)): lerobot's merge rejected the unfixed copy in all {{fix_proof.totals.merge_rejected_before_fix}} cases. After `fix apply`, {{fix_proof.totals.merged_and_reopened}} of {{fix_proof.totals.cases}} merged and reopened with `LeRobotDataset`, {{fix_proof.totals.convert_plus_rename_merged}} of them converted from v2.1 first. The other {{fix_proof.totals.failed_after_fix}} failed later in the merge on float64 vs float32 parquet dtypes: in one dataset's data (case 1) and in the episode stats that lerobot's own v2.1 converter wrote (case 5). lerobot's merge check does not compare that. Training utility: not measured.

### How should I record so my data merges?

```bash
uv run robocensus robot so101_follower
```

- Reads the Hub-wide scan offline: datasets, codebase versions, fps, camera layouts, merge groups with their owner counts, and licenses.
- It recommends the layout shared by the most owners, not the largest single-lab upload. For `so101_follower`: {{ex_robot.record_like.fps}} fps, {{ex_robot.record_like.camera_text}}, state {{ex_robot.record_like.state_dim}}, action {{ex_robot.record_like.action_dim}}. That joins {{ex_robot.record_like.joins_datasets}} datasets from {{ex_robot.record_like.joins_owners}} owners ({{ex_robot.record_like.joins_episodes}} episodes). Copy `features` and `fps` from `{{ex_robot.record_like.copy_features_from}}`'s `meta/info.json` before you record.
- It also gives the most-owners layout for each number of cameras. With two cameras: {{ex_robot.record_like_by_camera_count.1.camera_text}} at {{ex_robot.record_like_by_camera_count.1.fps}} fps joins {{ex_robot.record_like_by_camera_count.1.joins_datasets}} datasets from {{ex_robot.record_like_by_camera_count.1.joins_owners}} owners ({{ex_robot.record_like_by_camera_count.1.joins_episodes}} episodes; copy from `{{ex_robot.record_like_by_camera_count.1.copy_features_from}}`). Pick the row that matches the cameras you have.
- The same robot type is split into {{ex_robot.merge.groups}} feature layouts; {{ex_robot.merge.with_partner.pct}} % of its readable datasets have at least one merge partner ([output](data/examples/robot-so101_follower.json)).

### Can these two be merged?

```bash
uv run robocensus diff lerobot/aloha_sim_transfer_cube_human Mar1988/aloha_sim_insertion_human
```

- Prints `MERGEABLE`, `FIXABLE` or `BLOCKED` under lerobot 0.7.1's rules (one robot type, one fps, identical features), each side's episodes and frames, and each difference with its fix. A v2.1 dataset is compared as it will be after lerobot's converter. `--offline` uses the scan only; otherwise a dataset the scan lacks is read live.
- That pair, two tasks from two owners: `{{ex_diff.a.repo_id}}` ({{ex_diff.a.total_episodes}} episodes, {{ex_diff.a.total_frames}} frames) and `{{ex_diff.b.repo_id}}` ({{ex_diff.b.total_episodes}} episodes, {{ex_diff.b.total_frames}} frames). Verdict `{{ex_diff.verdict}}`: it prints `MERGEABLE: lerobot can merge them as they are.` ([output](data/examples/diff-mergeable.json)).

### Did this dataset change between versions?

```bash
uv run robocensus drift lerobot/svla_so100_pickplace          # its v2.1 tag vs main
uv run robocensus drift lerobot/svla_so101_pickplace --vs dreamscale-labs/so101-pick-place
```

- Compares two revisions, or two copies, through `meta/info.json` and the stats files only (no data download). Verdicts: `same`, `format_only`, `data_changed`, `calibration_changed`, `incomparable`.
- `lerobot/svla_so100_pickplace`, v2.1 tag vs main: `{{drift.examples.0.verdict}}`. `{{drift.examples.0.flagged.0.name}}` fits x → 90 − x (a mirror) and `{{drift.examples.0.flagged.1.name}}` fits x → x − 90 (an offset), in `observation.state` and `action` alike, over the same {{drift.examples.0.counts.total_episodes.1}} episodes and {{drift.examples.0.counts.total_frames.1}} frames. The other joints did not move. That is consistent with a recalibration: a model trained on one revision sees those two joints in a different frame from the other. A forum post had found it by hand ([post]({{drift.source_post}})).
- The {{drift.verdicts.format_only}} other v2.1 → v3.0 conversions checked kept their statistics (`format_only`) ([examples](data/drift-examples.json)).

### Does this checkpoint fit my data?

```bash
uv run robocensus fit WY1007/act_so101_red_cube YOUR_HF_USER/your-dataset
uv run robocensus fit --policy smolvla YOUR_HF_USER/your-dataset   # also pi05, pi0; act = train from scratch
uv run robocensus fit WY1007/act_so101_red_cube --robot so101_follower
uv run robocensus models-for YOUR_HF_USER/your-dataset --top 10
uv run robocensus lineage lerobot/smolvla_base
```

- `fit` compares the checkpoint's `config.json` and `train_config.json` with the dataset's `meta/info.json`. It checks camera keys, count and shape, state and action dims, fps against the training dataset, the dataset format and, for language policies, the census task label. The robot type is the training dataset's `robot_type`; a different one warns and never blocks.
- Verdicts: `ready`; `ready_with_renames`, with the exact `--rename_map`; `fine_tune_only` for base checkpoints such as `smolvla_base` and `pi05_base`, with padding, `--policy.empty_cameras` and normalization stats explained; `incompatible`, each reason with a one-line fix when one exists. Every flag was read in the lerobot 0.7.1 source ([notes §9](docs/lerobot-0.7.1-notes.md)).
- Two failures that lerobot does not report are flagged. For SmolVLA, PI0 and PI05, an empty camera slot before a filled one is a warning, because the remaining images have been reported to land in the wrong slots without a warning ([lerobot#5118](https://github.com/huggingface/lerobot/issues/5118)); for example, `fit --policy pi05 235210zx/nero_grab4` (a wrist-only dataset) prints `empty slot base_0_rgb comes before filled slot left_wrist_0_rgb` ([runbook](docs/demo-runbook.md)). A dataset camera the checkpoint does not read is reported too: fine-tuning keeps the checkpoint's input features and ignores it without a warning ([lerobot#4517](https://github.com/huggingface/lerobot/issues/4517)).
- `models-for` ranks the checkpoints in the model scan (`data/hub/models.jsonl.gz`) by verdict, then by link to your dataset or a merge partner, then by downloads. It keeps the strong link ("trained on", from `train_config.json`) apart from the weak one ("the card declares"). Camera renames it had to guess are marked `(guessed)`.
- `lineage` follows `pretrained_path`, then the card's `base_model`, up to 8 hops, and lists the fine-tunes found among the listed models, with the link each one uses.
- Live reads are anonymous Hub requests; `--offline` uses the committed rows only. Nine real runs, recorded on 2026-12-20 as printed then: [data/fit-examples.json](data/fit-examples.json).
- **Interface compatibility only.** `ready` means the checkpoint's declared inputs match the dataset's features as lerobot 0.7.1 reads them. Nothing is loaded or run, and it does not mean the policy works on your robot. Policy performance: not measured.

### Build one training set from many

```bash
uv run robocensus mix --user YOUR_HF_USER --name my-mix \
    --robot-type so101_follower --skill pick_place --loadable data/loadable.json
```

- `mix` prints the datasets it includes (each stamped `verified loadable on <date> (lerobot 0.7.1)` when it was opened with lerobot, else `not verified`), the datasets it excludes with a reason, the recipe (merge, task rewrite, train) and `Training utility: not measured.` `--user` and `--name` name the merged repo. Add `--json plan.json` to save the plan.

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

Then ask it, for example: "which so101 datasets have a wrist camera, pick and place, and a commercial license?" The eleven tools are `census_ask`, `census_record`, `census_partners`, `census_mix`, `census_state`, `census_fix_plan`, `census_robot`, `census_diff`, `census_drift`, `census_fit` and `census_models_for`. They run offline on the committed `data/` files; only `census_partners`, `census_fix_plan` and `census_fit` with `offline=false`, and `census_drift`, read the public Hub.

## Related tools

- **lerobot's own tools.** The dataset visualizer plays one dataset's episodes, with stats and filters for problematic episodes. `lerobot-edit-dataset` merges, splits and edits datasets; it runs no compatibility report before a merge, and 0.7.1 has no rename operation ([lerobot docs](https://huggingface.co/docs/lerobot/main/using_dataset_tools)). The [recording guidance](https://huggingface.co/blog/lerobot-datasets) says how to name cameras and write tasks; nothing checks a dataset against it.
- **Community tools.** `lerobot-doctor` (offered in [lerobot#2680](https://github.com/huggingface/lerobot/issues/2680)), an [offline merge CLI](https://discuss.huggingface.co/t/cli-tool-for-merging-lerobot-datasets-offline-supported/174058), [robot-data-gate](https://github.com/akshit9162/robot-data-gate), trajlens ([forum](https://discuss.huggingface.co/t/177276)), Calibra ([forum](https://discuss.huggingface.co/t/178258)) and rdq ([forum](https://discuss.huggingface.co/t/190422)) merge, lint or score datasets one at a time or over a sample. [lerobot-dataset-robocensus](https://github.com/ravediamond/lerobot-dataset-robocensus) also reads each dataset's `meta/info.json`.
- **What RoboCensus adds.** A merge key for every listed LeRobot dataset, so "which datasets merge with mine" has an answer across the Hub; the camera-key rename lerobot lacks, checked by merging with lerobot afterwards ([proof](data/fix-proof.json)); and a check of a checkpoint's declared inputs against your data before you fine-tune.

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
- **Copies are checked, not guessed.** `robocensus dupes` takes census datasets with the same robot type, fps, merge key, episode and frame counts, lists their `data/` files on the Hub and compares the file hashes (git-LFS sha256, else path and size). Equal sets are treated as the same data. `mix` keeps the most downloaded copy; `partners` marks the others `[copy]` and leaves them out of the recipe and the totals. Same counts without compared files are only flagged `[dup?]`.
- **Loadability is tested, not inferred.** `scripts/verify_loadable.py` opens each dataset in its list ({{loadable.checked}} so far) with lerobot 0.7.1 (`LeRobotDatasetMetadata` plus one frame, streaming, else episode 0) and writes `data/loadable.json`.
- **Mix follows lerobot 0.7.1 as it is.** `lerobot-train` takes one `repo_id` (a list raises `NotImplementedError`). A Mix is the largest group with the same robot type, fps, cameras and shapes, dims and joint names, merged with `lerobot-edit-dataset` into one repo, then trained with `lerobot-train`. Codebase v2.x datasets (lerobot 0.7.1 reads v3.x only), evaluation rollouts and uninformative tasks are excluded, each with its reason. Every flag in the recipe was read in the lerobot 0.7.1 source: [docs/lerobot-0.7.1-notes.md](docs/lerobot-0.7.1-notes.md).
- RoboCensus complements the Hub and `lerobot-annotate`: it hosts no data and reads no video.

## Built with Fireworks Nexus

- **Labels.** The semantic fields of {{index.normalized}} datasets were written by a Fireworks Nexus coding agent: `nexus claude` with the Auto router, working through batch files of 10 datasets each. Each run was one session launched from a task queue on a small server ([labeling_runs.json](data/labeling_runs.json)). Run {{index.labeling_runs.0.id}} labeled {{index.labeling_runs.0.records}} datasets in {{index.labeling_runs.0.calls}} model calls, {{index.labeling_runs.0.date}}, {{index.labeling_runs.0.window_utc}} UTC (served: {{index.labeling_runs.0.served_models}}). Run {{index.labeling_runs.1.id}} labeled {{index.labeling_runs.1.records}} in {{index.labeling_runs.1.calls}} calls, {{index.labeling_runs.1.window_utc}} UTC (served: {{index.labeling_runs.1.served_models}}). The Auto router chose the model per call; the shares are counted from each session's own logs (calls only). `INSTRUCTIONS.md` tells it to label by reading and forbids keyword scripts. Its answers pass through the same validator as an API answer.
- **Served model.** Each record stores the model the session reported for it. The agent sessions did not report one per record, so the records say `nexus-auto (not reported)` and the per-run shares above are what is known. RoboCensus never invents a model name.
- **Recorded sessions.** Two later sessions are in the repo as cleaned transcripts (event type, model and message content only): [nexus-label.jsonl](video/real/sessions/nexus-label.jsonl) labels one batch, and [nexus-mcp.jsonl](video/real/sessions/nexus-mcp.jsonl) is Claude Code on Fireworks Nexus calling the RoboCensus MCP tools (`census_diff`, `census_fit`) to answer whether a new dataset merges with another and fits SmolVLA. Both asked for `model: auto`; every turn records the model that served it.
- **Calls and shares only.** RoboCensus publishes call counts, served-model shares and session windows; no amounts and no token counts.
- **API path.** `robocensus index --llm live` and `ask --llm live` call Fireworks chat completions with `model="auto"` and log the served model, tokens and latency of each call to `data/llm_calls.jsonl` (no prompts, no key). That path is tested offline with recorded responses. It was not used for the published data: the index was labeled through the agent path, and `data/llm_calls.jsonl` holds only the agent-import rows.

## Trust

| Check | Result | Source |
|---|---|---|
<!--if:audit.n_answered-->| Human audit: task label correct | {{audit.fields.task_label.raw_agreement|pct}} (Wilson 95 % CI {{audit.fields.task_label.ci95|ci}}), {{audit.fields.task_label.n_decided}} decided items | [audit.json](data/audit/audit.json) |<!--end-->
<!--if:audit.n_answered-->| Human audit: camera roles correct | {{audit.fields.camera_roles.raw_agreement|pct}} (Wilson 95 % CI {{audit.fields.camera_roles.ci95|ci}}), {{audit.fields.camera_roles.n_decided}} decided items | [audit.json](data/audit/audit.json) |<!--end-->
<!--if:audit.n_answered-->| Informative vs uninformative: Cohen's kappa | {{audit.fields.task_status.kappa.value}} on {{audit.fields.task_status.kappa.n}} items | [audit.json](data/audit/audit.json) |<!--end-->
<!--if:audit.n_answered-->| Audit sample | {{audit.n_answered}} answered of {{audit.n_sampled}}, seed {{audit.seed}}, auditor: the builder, {{audit.date}} | [audit.json](data/audit/audit.json) |<!--end-->
<!--if:agent_audit.n_answered-->| Agent audit 1, **not human** (a Claude Code subagent read the same source text the labeler saw), same seeded sample: task label right | {{agent_audit.fields.task_label.raw_agreement|pct}} of {{agent_audit.fields.task_label.n_decided}} decided (Wilson 95 % CI {{agent_audit.fields.task_label.ci95|ci}}); camera roles {{agent_audit.fields.camera_roles.raw_agreement|pct}} of {{agent_audit.fields.camera_roles.n_decided}} | [audit.json](data/audit-agent/audit.json), [answers](data/audit-agent/answers.json) |
| Agent audit 2, **not human** (a Claude Sonnet subagent, blind to audit 1), same sample: task label right | {{agent_audit_b.fields.task_label.raw_agreement|pct}} of {{agent_audit_b.fields.task_label.n_decided}} decided; camera roles {{agent_audit_b.fields.camera_roles.raw_agreement|pct}} | [audit.json](data/audit-agent-2/audit.json), [answers](data/audit-agent-2/answers.json) |
| The two agent audits agree with each other | same task verdict on {{agent_compare.fields.task_label.same}} of {{agent_compare.fields.task_label.n}} items, Cohen's kappa {{agent_compare.fields.task_label.kappa}}. Audit 1 called {{agent_audit.fields.task_label.wrong}} task labels wrong, audit 2 called {{agent_audit_b.fields.task_label.wrong}}. Agent audits are not a stand-in for a human one | [compare.json](data/audit-agent/compare.json) |
<!--end--><!--ifnot:audit.n_answered-->| Human audit | not done. The seeded sample is committed ([sample.json](data/audit/sample.json)); `robocensus audit sheet` writes the sheet and `robocensus audit score` scores it, so anyone can run one | [audit.py](src/robocensus/audit.py) |
<!--end--><!--if:agreement.n_compared-->| Second, independent Nexus run ({{agreement.run_b}}) on {{agreement.n_compared}} seeded datasets: task status agrees | {{agreement.task_status.raw_agreement|pct}} (Wilson 95 % CI {{agreement.task_status.ci95|ci}}), Cohen's kappa {{agreement.task_status.kappa}}; skill {{agreement.skill_when_both_informative.raw_agreement|pct}}; camera role per key {{agreement.camera_role_per_key.raw_agreement|pct}}. Consistency between two agent runs, not correctness | [agreement.json](data/agreement/agreement.json) |
<!--end-->| Abstentions (`uninformative`) | {{index.task_status.uninformative}} of {{index.normalized}} records ({{index.validation.abstention_rate|pct}}) | [index_stats.json](data/index_stats.json) |
| Records with a rejected field | {{index.validation.records_with_rejections}}; per field: {{index.validation.rejections}} | [index_stats.json](data/index_stats.json) |
| Camera role vs key-name heuristic | {{index.validation.role_disagreements}} disagreements (flagged, kept) | [index_stats.json](data/index_stats.json) |
| Opened with lerobot 0.7.1 | {{loadable.passed}} of {{loadable.checked}} on {{loadable.date}}; the one failure is a codebase v2.1 dataset included on purpose (lerobot 0.7.1 reads v3.x only) | [loadable.json](data/loadable.json) |
| Merge key vs lerobot's own merge check | {{loadable_parity.pairs_agree}} of {{loadable_parity.pairs_checked}} dataset pairs agree | [merge_key_parity.json](data/merge_key_parity.json) |

Within one audit, the auditor judges each label as correct, wrong or can't tell, so task label and camera roles report raw agreement with a Wilson interval, and kappa is computed only for informative vs uninformative. Between the two agent audits, and between the two agent runs, kappa compares their category labels directly. Every record keeps its `served_model` and `rejected_fields`, so you can filter by either.

<!--if:train_utility.verdict-->## Does merging help training? One proxy, designed before the run

lerobot can merge a group, but does the extra data help a model? RoboCensus ran one proxy test. Its [design](data/train-utility-design.json) was committed before any model was fit, in the private development repository (commit `{{train_utility.seal.design_commit}}`, not published). The [results](data/train-utility-proof.json) record the design file's sha256 (`{{train_utility.design_sha256}}`), so the design here is the one the run read.

- **Setup.** 5 datasets of one `so101_follower` merge group. A small MLP predicts actions from robot state (no images) on each dataset's held-out episodes, trained on the dataset alone or on the dataset plus the rest of the group, with the same number of steps. Episodes copied from a held-out episode into another dataset were dropped first.
- **Result.** With the group, held-out action error was lower in {{train_utility.primary_test.pairs_lower}} of {{train_utility.primary_test.pairs}} seed pairs (exact Wilcoxon p = {{train_utility.primary_test.wilcoxon_exact.p_two_sided|sci}}; the pairs share data, so this overstates the evidence). Verdict set by the design: `{{train_utility.verdict}}`, for this proxy.
- **Against it.** A linear model shows the opposite for most of the 5 datasets; the gain grows with training length (the dataset-alone runs overfit); and the group without the dataset also beat the dataset alone in {{train_utility.transfer_test.pairs_lower}} of {{train_utility.transfer_test.pairs}} pairs.
- **Not measured:** images, a real LeRobot policy (ACT, diffusion, SmolVLA), success rates, closed-loop control, other robots. It is {{train_utility.wording}}.

<!--end-->## Limits

- **Coverage.** Facts for a stratified slice, not for all {{state.listing.listed}} listed datasets: every dataset of the `lerobot` and `HuggingFaceVLA` orgs, the top {{state.generated_from.slice.top_n_by_downloads}} by downloads, SO-100/SO-101/Koch/LeKiwi datasets until the slice reaches {{state.generated_from.slice.target}}, and a seeded random sample of {{state.generated_from.slice.random_n}} for Hub-wide estimates. {{state.read_ok.k}} of the {{state.harvested}} could be read. Labels for {{index.normalized}}. The whole-Hub scan reads `meta/info.json` only.
- **Metadata only.** No video and no data files are read, so still frames, action spikes and what the cameras see are not measured.
- **Two meanings of "loads".** In the index, `loads_meta` means `meta/info.json` was readable. "Verified loadable" means opened with lerobot 0.7.1, and only {{loadable.checked}} datasets were opened, chosen, not random: {{loadable.list}}.
- **Merge check is a mirror, not lerobot itself.** Each record carries `features_merge_key`, a hash of the features exactly as lerobot 0.7.1's merge compares them. On 80 real datasets it agreed with lerobot's own `features_equal_for_merge` on all {{loadable_parity.pairs_checked}} pairs ([merge_key_parity.json](data/merge_key_parity.json), [script](scripts/check_merge_key_parity.py)), and one merge plus two training steps were run end to end ([mix-proof.json](data/mix-proof.json)). Larger mixes were not merged.
- **`[dup?]` is a guess, `[copy]` is not.** Same merge key, episode and frame counts can still be different data; only the census pairs in `duplicates.json` had their file hashes compared.
- **Licenses are declared** in the dataset card, not checked.
- **Card excerpts are quotes.** Each record keeps up to 1,500 characters of its dataset card (`card_excerpt`) so every label can be checked against the text the agent read. That text stays under its authors' license; e-mail addresses and home-directory user names are removed at harvest.
<!--if:audit.n_answered-->- **One auditor** (the builder), {{audit.n_sampled}} items.
<!--end--><!--ifnot:audit.n_answered-->- **No human audit.** Label accuracy against a human is not measured; the two agent audits in Trust (not human) disagree with each other.
<!--end-->
- **Training utility of a policy: not measured.** RoboCensus does not claim that a mix improves a policy. One proxy (state-only action prediction, one group) is reported above with its limits.
- **`task_canonical` on multi-task datasets is one of the tasks, not a summary.** `task_status` says `multi`, but with hundreds of distinct task strings the one named can be arbitrary (agent audit 1 flagged `IPEC-COMMUNITY/bridge_orig_lerobot` and `IPEC-COMMUNITY/droid_lerobot`). Filter on `task_status`, not on the canonical task, for those.
- No robot hardware and no simulation were used.

## Reproduce

```bash
uv sync --extra dev
uv run pytest -q

# 1. Facts from the public Hub API (no token)
uv run robocensus harvest --target 3000 --top-n 1000 --random 1000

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

The harvest flags are the ones the committed slice used ([state.json](data/state.json), `generated_from.slice`).

## Credits

- **Fireworks Nexus.** The census labels were written by a Fireworks Nexus coding agent (`nexus claude` with the Auto router), and the live LLM path calls Fireworks with `model="auto"`. Built during the Fireworks Ultra-fast Buildathon.
- **Hugging Face.** Every fact comes from the public Hugging Face Hub API. The datasets and checkpoints belong to their authors, under the licenses they declare.
- **LeRobot.** The merge rule, the v3.0 format and every training flag were read in the LeRobot 0.7.1 source (Apache-2.0); the merge key mirrors its `features_equal_for_merge`.
- **Fonts.** Inter and JetBrains Mono (SIL Open Font License), loaded from the system, not bundled.

RoboCensus is an independent open-source project, not affiliated with or endorsed by Fireworks AI or Hugging Face.

## License

Apache-2.0. Dataset licenses are those declared by each dataset's authors.
