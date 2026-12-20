# RoboCensus

**The open census of robot data.**

RoboCensus reads the metadata of the LeRobot datasets and policy checkpoints on Hugging Face (no token, no video, no weights) and answers the questions you would otherwise check by hand before you record, merge or train. One command line, an MCP server for coding agents and a static explorer, all over committed data files. A Fireworks Nexus coding agent proposes the semantic labels; code checks them; a seeded human audit of those labels is in progress.

Coverage: 90,884 LeRobot datasets listed · 90,884 read Hub-wide (65,794 readable by lerobot 0.7.1) · 4,000 with full facts · 3,658 labeled · 33,748 policy checkpoints listed, 5,763 configs read · 25 opened with lerobot 0.7.1.

## What it answers

Every answer below is a real run on the committed data; the link holds the full output.

| You want to know | Run | What it said |
|---|---|---|
| How should I record so my data merges with other people's? | `robocensus robot so101_follower` | 30 fps, front 480x640x3: joins 497 datasets from 203 owners ([output](data/examples/robot-so101_follower.json)) |
| Which public datasets can I merge mine with? | `robocensus partners you/your-dataset` | the datasets with identical features, plus the merge and train commands |
| Can these two datasets be merged? | `robocensus diff A B` | MERGEABLE, FIXABLE (with the steps) or BLOCKED, with every difference ([output](data/examples/diff-mergeable.json)) |
| Mine almost matches. How do I fix it? | `robocensus fix plan` / `fix apply` | camera renames on a local copy; 4 of 6 real cases then merged with lerobot ([proof](data/fix-proof.json)) |
| Is my dataset ready to share? | `robocensus check you/your-dataset` | a report card: format, metadata, stats, task text, merge, camera keys |
| Did this dataset change between versions? | `robocensus drift lerobot/svla_so100_pickplace` | `calibration_changed`: two joints fit one linear map each, same 19,631 frames ([examples](data/drift-examples.json)) |
| Which checkpoints take my dataset? | `robocensus models-for lerobot/svla_so101_pickplace` | 25 as is, 1,598 with camera renames, 1,817 by fine-tuning ([output](data/examples/models-for-svla_so101_pickplace.json)) |
| Will this checkpoint fit my data or my robot? | `robocensus fit --policy smolvla lerobot/svla_so101_pickplace` | `fine_tune_only`, with the exact `lerobot-train` flags ([output](data/examples/fit-smolvla-svla_so101_pickplace.json)) |
| What was this model fine-tuned from, and what was fine-tuned from it? | `robocensus lineage lerobot/smolvla_base` | 8,615 fine-tunes in the scan ([output](data/examples/lineage-smolvla_base.json)) |
| Find datasets in plain English | `robocensus ask "so101, wrist camera, pick and place"` | ranked datasets from the labeled index, offline |
| Build one training set from many | `robocensus mix --robot-type so101_follower --skill pick_place` | the merge recipe, what it excludes and why |

Each output says what it read, when, and what it did not measure. Nothing here loads weights or runs a policy: model answers are interface compatibility only, and policy performance is not measured.

## The whole Hub, read

RoboCensus read `meta/info.json` of all 90,884 LeRobot datasets listed on the Hub ([hub.json](data/hub/hub.json), generated 2026-12-20T15:14:25Z). Metadata only, no token, no video.

- lerobot 0.7.1 can read **65,794** of them (codebase v3.x). 899 are gated or private and 1,365 have no `meta/info.json`.
- **93.2 %** of the readable ones share robot type, fps and features with at least one other dataset, so lerobot could merge them. Only **58.4 %** have such a partner from another owner: many groups are one lab's bulk uploads.
- The most common robot, `so_follower`: 28,130 readable datasets from 3,385 owners, split into **2,254** feature layouts. The largest layout holds 8.1 % of them.
- `robocensus robot <robot_type>` shows a robot's layouts and the one to record with; `robocensus partners` and `robocensus diff` search these rows too.

## The models on the Hub, read

RoboCensus read `config.json` and `train_config.json` of the 6,000 most downloaded of the 33,748 LeRobot policy checkpoints listed on the Hub (80.0 % of all their downloads; [models.json](data/hub/models.json), generated 2026-12-20T15:14:40Z). Configs only, no weights.

- **What people train.** Of the 5,763 configs read: act 2,498, smolvla 1,441, pi05 518, diffusion 349, groot 128.
- **What they start from.** 28.2 % fine-tune a checkpoint on the Hub, most often `lerobot/smolvla_base` (887 fine-tunes) and `lerobot/pi05_base` (351). 58.4 % name no pretrained checkpoint.
- **What they train on.** 4,913 models (81.9 % of the scope) name their training dataset in `train_config.json`; 526 more name one only on their card. The most trained-on: `lerobot/libero` (78 models), `HuggingFaceVLA/libero` (64), `lerobot/pusht` (57).
- **Lineage gaps.** 1,471 of those 4,913 (29.9 %) name a training dataset RoboCensus did not find among the 90,884 datasets it has read: private, deleted, renamed or not tagged LeRobot. Their training data cannot be checked from the Hub.
- `robocensus models-for`, `fit` and `lineage` answer the same questions for one dataset, robot or checkpoint.

## The problem

Robot datasets on the Hub look alike but do not combine. lerobot 0.7.1 trains on one dataset at a time, and merging two datasets needs the same fps, robot type and identical features. You find out at training time.

- **89.6 %** of same-robot dataset pairs use different camera keys (580,043 of 647,127 pairs, [state.json](data/state.json)). Same arm, same task, and still no merge.
- RoboCensus records the merge key of every dataset lerobot can read: across the whole Hub, **93.2 %** (61,340 of 65,794) have at least one merge partner, but only **58.4 %** have one from another owner. `robocensus partners <your dataset>` lists them and prints the merge recipe.
- Of the readable v3.x datasets with no merge partner, **21.6 %** (96 of 445) differ from a group of at least 5 datasets only in their camera key names ([rule](data/state.json)). lerobot 0.7.1 has no rename operation; `robocensus fix` renames the camera keys on a local copy ([Fix a dataset so it merges](#fix-a-dataset-so-it-merges)).
- Some of it is the same data uploaded twice. At least **44** readable datasets are byte-identical copies of another one (40 groups, 26 of them across different owners; same data file hashes on the Hub, [duplicates.json](data/duplicates.json)). `partners` and `mix` keep one copy, so a mix does not count the same episodes twice.

![Bar chart, top 8 robot types by dataset count, datasets vs distinct camera-key sets: 89.6 % of same-robot dataset pairs (580,043 of 647,127) use different camera keys](docs/img/camera-fragmentation.svg)

- **82.9 %** (95 % CI 80.5–85.0 %) of LeRobot datasets on the Hub have readable metadata, a stats file and a task string that says what the robot does ([method](data/state.json): census strata counted exactly, the rest estimated from a seeded random sample). The rest fail at least one of the three.
- **3.0 %** of harvested datasets with task text declare only placeholders such as `test`, single words or text with no letters ([rule](data/state.json)).

![Bar chart, Hub-wide estimate over the 90,884 LeRobot datasets listed: readable metadata 97.8 % (95 % CI 96.8–98.5 %), with a stats file 89.4 % (95 % CI 87.4–91.1 %), with a usable task 82.9 % (95 % CI 80.5–85.0 %)](docs/img/hub-usable.svg)

For: people who build pre-training or co-training mixes, and SO-100/SO-101 owners who want more data from the same robot and camera layout. RoboCensus complements the Hub and `lerobot-annotate`: it hosts no data and reads no video. Datasets it marks `uninformative` are candidates for video-based relabelling with `lerobot-annotate`.

## Quickstart

```bash
git clone https://github.com/izaguirre97/robocensus robocensus && cd robocensus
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
- Run with lerobot 0.7.1 on public Hub datasets ([fix-proof.json](data/fix-proof.json)): lerobot's merge rejected the unfixed copy in all 6 cases. After `fix apply`, 4 of 6 merged and reopened with `LeRobotDataset`, 1 of them converted from v2.1 first. The other 2 failed later in the merge: their parquet files store float64 where the partner stores float32, and lerobot's merge check does not compare that. Training utility: not measured.

### How should I record so my data merges?

```bash
uv run robocensus robot so101_follower
```

- Reads the Hub-wide scan offline: datasets, codebase versions, fps, camera layouts, merge groups with their owner counts, and licenses.
- It recommends the layout shared by the most owners, not the largest single-lab upload. For `so101_follower`: 30 fps, front 480x640x3, state 6, action 6. That joins 497 datasets from 203 owners (8,672 episodes). Copy `features` and `fps` from `rivar/marker_to_tray`'s `meta/info.json` before you record.
- The same robot type is split into 969 feature layouts; 95.0 % of its readable datasets have at least one merge partner ([output](data/examples/robot-so101_follower.json)).

### Can these two be merged?

```bash
uv run robocensus diff lerobot/svla_so101_pickplace dreamscale-labs/so101-pick-place
```

- MERGEABLE, FIXABLE or BLOCKED under lerobot 0.7.1's rules (one robot type, one fps, identical features), with each difference and its fix. A v2.1 dataset is compared as it will be after lerobot's converter. `--offline` uses the scan only; otherwise a dataset the scan lacks is read live.
- That pair: `mergeable` ([output](data/examples/diff-mergeable.json)).

### Did this dataset change between versions?

```bash
uv run robocensus drift lerobot/svla_so100_pickplace          # its v2.1 tag vs main
uv run robocensus drift lerobot/svla_so101_pickplace --vs dreamscale-labs/so101-pick-place
```

- Compares two revisions, or two copies, through `meta/info.json` and the stats files only (no data download). Verdicts: `same`, `format_only`, `data_changed`, `calibration_changed`, `incomparable`.
- `lerobot/svla_so100_pickplace`, v2.1 tag vs main: `calibration_changed`. `main_shoulder_lift` fits x → 90 − x (a mirror) and `main_elbow_flex` fits x → x − 90 (an offset), in `observation.state` and `action` alike, over the same 50 episodes and 19,631 frames. The other joints did not move. That is consistent with a recalibration: a model trained on one revision sees those two joints in a different frame from the other. A forum post had found it by hand ([post](https://discuss.huggingface.co/t/i-diffed-7-public-lerobot-datasets-across-versions-one-silently-recalibrated-two-robot-joints/190802)).
- The 8 other v2.1 → v3.0 conversions checked kept their statistics (`format_only`) ([examples](data/drift-examples.json)).

### Does merging help training? One pre-registered proxy

lerobot can merge a group, but does the extra data help a model? RoboCensus ran one proxy test. Its [design](data/train-utility-design.json) was committed before any model was fit, in the development history; the [results](data/train-utility-proof.json) record the design file's sha256, so the design here is the one the run read.

- **Setup.** 5 datasets of one `so101_follower` merge group. A small MLP predicts actions from robot state (no images) on each dataset's held-out episodes, trained on the dataset alone or on the dataset plus the rest of the group, with the same number of steps. Episodes copied from a held-out episode into another dataset were dropped first.
- **Result.** With the group, held-out action error was lower in 15 of 15 seed pairs (exact Wilcoxon p = 6.1e-05; the pairs share data, so this overstates the evidence). Pre-registered verdict: `mix helps`, for this proxy.
- **Against it.** A linear model shows the opposite for most of the 5 datasets; the gain grows with training length (the dataset-alone runs overfit); and the group without the dataset also beat the dataset alone in 13 of 15 pairs.
- **Not measured:** images, a real LeRobot policy (ACT, diffusion, SmolVLA), success rates, closed-loop control, other robots. It is a state-only action-prediction proxy on held-out episodes; not a policy success rate.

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
| Agent audit 1, **not human** (a Claude Code subagent read the same source text the labeler saw), same seeded sample: task label right | 85.0 % of 60 decided (Wilson 95 % CI 73.9–91.9 %); camera roles 96.6 % of 59 | [audit.json](data/audit-agent/audit.json), [answers](data/audit-agent/answers.json) |
| Agent audit 2, **not human** (a different model, blind to audit 1), same sample: task label right | 100.0 % of 58 decided; camera roles 100.0 % | [audit.json](data/audit-agent-2/audit.json), [answers](data/audit-agent-2/answers.json) |
| The two agent audits agree with each other | same task verdict on 51 of 60 items, Cohen's kappa 0.159. Audit 1 called 9 task labels wrong, audit 2 called 0. Agent audits are not a stand-in for a human one | [compare.json](data/audit-agent/compare.json) |
| Human audit | in progress: a seeded sample is being judged by hand; results land in `data/audit/audit.json` | [audit.py](src/robocensus/audit.py) |
| Second, independent Nexus run (R4) on 100 seeded datasets: task status agrees | 94.0 % (Wilson 95 % CI 87.5–97.2 %), Cohen's kappa 0.84; skill 91.1 %; camera role per key 73.9 %. Consistency between two agent runs, not correctness | [agreement.json](data/agreement/agreement.json) |
| Abstentions (`uninformative`) | 341 of 3,658 records (9.3 %) | [index_stats.json](data/index_stats.json) |
| Records with a rejected field | 22; per field: embodiment: 2, task_canonical: 20 | [index_stats.json](data/index_stats.json) |
| Camera role vs key-name heuristic | 9 disagreements (flagged, kept) | [index_stats.json](data/index_stats.json) |
| Served models, as reported | nexus-auto (not reported): 3,658 | [index_stats.json](data/index_stats.json) |
| Opened with lerobot 0.7.1 | 24 of 25 on 2026-12-20; the one failure is a codebase v2.1 dataset included on purpose (lerobot 0.7.1 reads v3.x only) | [loadable.json](data/loadable.json) |
| Merge key vs lerobot's own merge check | 3,160 of 3,160 dataset pairs agree | [merge_key_parity.json](data/merge_key_parity.json) |

The auditor judges each label as correct, wrong or can't tell, so task label and camera roles report raw agreement with a Wilson interval. Kappa needs two sets of category labels; it is computed only for informative vs uninformative. Every record keeps its `served_model` and `rejected_fields`, so you can filter by either.

## Built with Fireworks Nexus

- **Labels.** The semantic fields of 3,658 datasets were written by a Fireworks Nexus coding agent: `nexus claude` with the Auto router, working through batch files of 10 datasets each. Each run was one session launched from a task queue on a small server ([labeling_runs.json](data/labeling_runs.json)): run R1 labeled 800 datasets in 150 model calls (served: Claude Opus: 84 % of calls, DeepSeek V4.1 Flash: 16 % of calls); run R2 labeled 2,858 in 610 calls (served: Claude Opus: 49 % of calls, DeepSeek V4.1 Flash: 51 % of calls). The Auto router chose the model per call; the shares are counted from each session's own logs (calls only). `INSTRUCTIONS.md` tells it to label by reading and forbids keyword scripts. Its answers pass through the same validator as an API answer.
- **Served model.** Each record stores the model the session reported, or `nexus-auto (not reported)` when it reported none. RoboCensus never invents a model name.
- **No speed or cost claim.** RoboCensus reports calls and served-model shares only; it makes no speed claim and publishes no amounts.
- **API path.** `robocensus index --llm live` calls Fireworks chat completions with `model="auto"` and logs the served model, tokens and latency of each call to `data/llm_calls.jsonl` (no prompts, no key); `ask --llm live` prints them. The published index was labeled through the agent path.

## Limits

- **Coverage.** Facts for a stratified slice, not for all 90,884 listed datasets: every dataset of the `lerobot` and `HuggingFaceVLA` orgs, the top 1,000 by downloads, SO-100/SO-101/Koch/LeKiwi datasets until the slice reaches 3,000, and a seeded random sample of 1,000 for Hub-wide estimates. Labels for 3,658.
- **Metadata only.** No video and no data files are read, so still frames, action spikes and what the cameras see are not measured.
- **Two meanings of "loads".** In the index, `loads_meta` means `meta/info.json` was readable. "Verified loadable" means opened with lerobot 0.7.1, and only 25 datasets were opened, chosen, not random: scripts/verify_repos.txt (7) + the 18 smallest datasets of the sample so101_follower Mix.
- **Merge check is a mirror, not lerobot itself.** Each record carries `features_merge_key`, a hash of the features exactly as lerobot 0.7.1's merge compares them. On 80 real datasets it agreed with lerobot's own `features_equal_for_merge` on all 3,160 pairs ([merge_key_parity.json](data/merge_key_parity.json), [script](scripts/check_merge_key_parity.py)), and one merge plus two training steps were run end to end ([mix-proof.json](data/mix-proof.json)). Larger mixes were not merged.
- **Licenses are declared** in the dataset card, not checked.
- **Card excerpts are quotes.** Each record keeps up to 1,500 characters of its dataset card (`card_excerpt`) so every label can be checked against the text the agent read. That text stays under its authors' license; e-mail addresses and home-directory user names are removed at harvest.
- **Audit in progress.** Until `data/audit/audit.json` exists, label accuracy is not measured.
- **Training utility of a policy: not measured.** RoboCensus does not claim that a mix improves a policy. One proxy (state-only action prediction, one group) is reported above with its limits.
- **`task_canonical` on multi-task datasets is one of the tasks, not a summary.** `task_status` says `multi`, but with hundreds of distinct task strings the one named can be arbitrary (agent audit 1 flagged `IPEC-COMMUNITY/bridge_orig_lerobot` and `IPEC-COMMUNITY/droid_lerobot`). Filter on `task_status`, not on the canonical task, for those.
- No robot hardware and no simulation were used.

## Reproduce

```bash
uv sync --extra dev
uv run pytest -q

# 1. Facts from the public Hub API (no token)
uv run robocensus harvest --target 3,000 \
    --top-n 1,000 --random 1,000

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
