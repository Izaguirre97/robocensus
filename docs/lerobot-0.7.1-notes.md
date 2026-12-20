# lerobot 0.7.1: what Mix needs (checked in the source)

- **Source:** the wheel `lerobot-0.7.1-py3-none-any.whl` from PyPI, downloaded on 2026-12-20 with `pip download lerobot==0.7.1 --no-deps` and read with `grep`. Paths are relative to the `lerobot/` package.
- **Scope:** §1–6 and §8–9 come from reading the code. §7 is a real local run on 2026-12-20.

## 1. `lerobot-train` does not train on several datasets

- `datasets/factory.py:206`: if `cfg.dataset.repo_id` is not a `str`, it raises `NotImplementedError("The MultiLeRobotDataset isn't supported for now.")`. The `MultiLeRobotDataset` code after it is unreachable.
- `configs/train.py:365-366`: `validate()` stops it even earlier: `if isinstance(self.dataset.repo_id, list): raise NotImplementedError("LeRobotMultiDataset is not currently implemented.")`.
- `configs/default.py:33` says in a comment "You may provide a list of datasets here"; the real type is `repo_id: str` (`configs/default.py:37`). The comment is out of date.
- **Consequence:** a Mix means merging into one repo and training on that repo.

## 2. `rename_map` is one global map

- `configs/train.py:220`: `rename_map: dict[str, str] = field(default_factory=dict)` in `TrainPipelineConfig`. One per run, not one per dataset.
- Used in `datasets/factory.py:76` (`policy_key = (rename_map or {}).get(key, key)`) and in `factory.py:144` and `:269` for `resolve_delta_timestamps`.
- `configs/train.py:343`: `rename_map` without a pretrained checkpoint → `ValueError`.
- **Consequence:** it cannot harmonize datasets with different keys. Mix only merges datasets with identical features.

## 3. `lerobot-edit-dataset` (console script → `scripts/lerobot_edit_dataset.py:main`)

Top-level flags, `EditDatasetConfig` (`scripts/lerobot_edit_dataset.py:356-368`): `--repo_id`, `--root`, `--new_repo_id`, `--new_root`, `--push_to_hub` (default `False`, `:368`), `--operation.type`.

### merge
- `MergeConfig` (`:292-299`): `--operation.repo_ids`, `--operation.roots`, `--operation.concatenate_videos`, `--operation.concatenate_data`.
- Example from its own docstring (`:78-81`): `--new_repo_id lerobot/pusht_merged --operation.type merge --operation.repo_ids "['lerobot/pusht_train', 'lerobot/pusht_val']"`.
- `handle_merge` (`:505-548`): `--new_repo_id` is required (`:428-432`); `--repo_id`/`--root` are ignored; it loads each source with `LeRobotDataset(repo_id)` (`:527`, **full download**, videos included); it writes to `$HF_LEROBOT_HOME/<new_repo_id>` (`:530`); it uploads only with `--push_to_hub true` (`:546-548`).
- Required compatibility: `datasets/aggregate.py:123-157` (`validate_all_metadata`): same `fps`, same `robot_type` and `features_equal_for_merge` (`datasets/feature_utils.py:143`): the same set of keys and, per key, the same `dtype` and the same normalized dict (shape, `names`, `info` except video encoding parameters). Otherwise `ValueError`.

### modify_tasks (task rewrite): **exists**
- `ModifyTasksConfig` (`:308-314`): `--operation.new_task`, `--operation.episode_tasks` (dict), `--operation.task_replacements` (dict text→text).
- Docstring example (`:131-134`): `--operation.type modify_tasks --operation.task_replacements '{"Pick up the red cube": "Lift the red cube"}'`.
- `handle_modify_tasks` (`:587-634`): **in place**; it ignores `--new_repo_id`/`--new_root` (`:600-602`); it needs `--repo_id`; with `--push_to_hub` it uploads to that same `repo_id` (`:632-634`).
- **Consequence for the order:** you cannot rewrite someone else's dataset and upload it. Merge first into `<user>/<mix>` without uploading, rewrite the tasks of the merged repo (locally), then upload. `LeRobotDataset` uses the local copy if it exists (`datasets/lerobot_dataset.py:367`; it downloads only if `try_load()` fails).

## 4. Dataset format

- `datasets/dataset_metadata.py:66`: `CODEBASE_VERSION = "v3.0"`.
- `datasets/dataset_metadata.py:230` → `datasets/utils.py:419-420`: a major version lower than the code's → `BackwardCompatibilityError`. A v2.1 dataset does not load in 0.7.1.
- Message (`datasets/utils.py:36-43`): convert with `python -m lerobot.scripts.convert_dataset_v21_to_v30 --repo-id=<repo>` (the script is in the wheel: `scripts/convert_dataset_v21_to_v30.py`).

## 5. `lerobot-train` (console script → `scripts/lerobot_train.py:main`)

- `--dataset.repo_id`: `configs/default.py:37`.
- `--policy.path`: `configs/parser.py:45` (`PATH_KEY = "path"`), read in `configs/train.py:245` and loaded in `:257-262`.
- `lerobot/smolvla_base` as `--policy.path` appears in the docstring of `policies/smolvla/modeling_smolvla.py:32`. Whether the repo exists on the Hub today: not checked here.
- `--policy.repo_id`: `configs/policies.py:76`. `push_to_hub` is `True` by default (`configs/policies.py:75`), and without `repo_id`, `validate()` raises `ValueError("'repo_id' argument missing...")` (`configs/train.py:384-392`). That is why the recipe always passes it.
- `--output_dir` and `--job_name`: `configs/train.py:152-153`.

## 6. Loading a dataset for the loadability check (`verify-mix.yml`, `scripts/verify_loadable.py`)

- `LeRobotDatasetMetadata(repo_id, root=None, revision=None, ...)`: `datasets/dataset_metadata.py:77-88`; exported in `datasets/__init__.py:31`.
- `StreamingLeRobotDataset(repo_id, root, episodes, ..., shuffle, ..., prefetch_episodes, byte_budget_gb, ...)`: `datasets/streaming_dataset.py:212-237`; always streaming (the `streaming` parameter is deprecated). Exported in `datasets/__init__.py:90`.
- `LeRobotDataset(repo_id, root, episodes, ...)`: `datasets/lerobot_dataset.py:52-56`; with `episodes=[0]` it downloads only that episode.
- Extra needed to read data: `lerobot[dataset]` (`datasets`, `pandas`, `pyarrow`, `av`, `torchcodec`; METADATA:49-57).

## 7. Real local run (2026-12-20)

- **Environment.** A container with 4 vCPU, 15 GB of RAM and no GPU. A separate venv with Python 3.12.3, `torch` 2.15.0+cpu, `torchcodec` 0.17.0 and `lerobot[dataset,training]==0.7.1`. Anonymous Hub access, no token. Nothing is uploaded.
- **Loading** (`scripts/verify_loadable.py`, result in `data/loadable.json`): 24 of 25 datasets pass, in 374 s in total.
  - 22 open in streaming mode. In 2, streaming fails with `IndexError: range object index out of range` and the fallback (`LeRobotDataset(episodes=[0])`) loads.
  - The only v2.1 dataset (`gdut508/so100_test`) fails: `BackwardCompatibilityError`, as §4 predicts.
- **Merge of 3** (an early version of the census grouped them as compatible): **rejected** in 22 s with `ValueError: Same features is expected` (`aggregate.py:153`).
  - They match in robot, fps, cameras, dimensions, names and dtypes.
  - The only difference: `observation.state` and `action` carry an `"fps": 30` key per feature in two datasets and not in the third (`CursedRock17/so101_teleop_vials_rack_real`).
  - `features_equal_for_merge` compares the whole dict.
  - **Consequence:** that early signature was necessary but not sufficient. Every readable record now carries `features_merge_key` (a hash of the normalized features dict), and grouping uses it; see "Since checked" below.
- **Merge of 2** (the ones with the same dict): **OK** in 7 s. It gives 17 episodes and 3,092 frames (7 + 10 and 1,072 + 2,020). It reopens with `LeRobotDataset`.
- **`modify_tasks`** with `task_replacements` on the locally merged repo: **OK**.
- **`lerobot-train`** on the merged repo (`--policy.type=act`, 2 steps, CPU):
  - First attempt: `ImportError: 'accelerate' is required`, because the `[training]` extra is needed; `[dataset]` is not enough.
  - With the extra: **OK** in 24 s. It is a smoke test, not a training result.
- Exact commands and outputs: `data/mix-proof.json`.

## 8. What `robocensus check` prints (checked on 2026-12-20; PyPI wheel, sha256 `5ec1db64…f550`)

- **There is no rename operation.** `lerobot-edit-dataset` registers only `delete_episodes`, `split`, `merge`, `remove_feature`, `modify_tasks`, `convert_image_to_video`, `recompute_stats`, `reencode_videos` and `info` (`scripts/lerobot_edit_dataset.py:280-349`). `datasets/dataset_tools.py:330` (`modify_features`) adds or removes features; it does not rename. `check` describes the rename and prints no command.
- **v2.1 → v3.0 conversion.** `scripts/convert_dataset_v21_to_v30.py` is the only converter in the wheel. `--push-to-hub` is `True` by default (`:578-583`); the docstring says it uploads to `main` and tags `v3.0` (`:17-26`). With `--push-to-hub=false` it stays local. There is no v2.0 → v2.1 converter.
- **Tasks.** The fix is `modify_tasks` with `--operation.new_task` (`:308-314`, `:587-634`, docstring `:110-115`): in place, and with `--push_to_hub true` it uploads to the same `repo_id`. It needs a v3 dataset.
- **`lerobot-annotate` exists** (`lerobot-0.7.1.dist-info/entry_points.txt:2`, `scripts/lerobot_annotate.py:16-35`). It writes the `language_persistent` and `language_events` columns with a VLM; it does not change the task text.
- **Stats.** `recompute_stats` (`:328-337`, `:696-757`) writes `meta/stats.json` (`datasets/dataset_tools.py:1790`, `write_stats`). It copies or modifies a local copy of the dataset: `check` names it, without a full command.
- **The merge comparison.** `features_equal_for_merge` (`datasets/feature_utils.py:143`) compares, per key, the `dtype` and the normalized dict; `validate_all_metadata` (`datasets/aggregate.py:123`) also requires the same `fps` and `robot_type`. The census `feature_hashes` use the same normalization as `features_merge_key`, without the key name; that is why a camera rename is detected exactly.

## 9. What `robocensus fit` uses (code reading, 2026-12-20)

- **`--rename_map`** is a top-level flag: `'{"<dataset key>": "<policy key>"}'` (`configs/train.py:220`; `configs/eval.py:43`; `rollout/configs.py:343`). It requires a pretrained policy (`configs/train.py:343-347`). It is applied in `policies/factory.py:343-344` (docstring `:285-287`).
- **Inputs and outputs.** `make_policy` takes the output features from the dataset (`policies/factory.py:346-347`) and keeps the checkpoint's input features (`:348-349`). When fine-tuning, the dataset stats replace the checkpoint's (`scripts/lerobot_train.py:654-680`).
- **A missing camera.** smolvla omits it unless `--policy.empty_cameras=N` is set, which adds masked empty images (`policies/smolvla/modeling_smolvla.py:385-430`; `configuration_smolvla.py:49,127`). pi0, pi05 and pi0_fast always pad with a masked image (`pi0/modeling_pi0.py:1009,1053`; `pi05/modeling_pi05.py:1370,1427`; `pi0_fast/modeling_pi0_fast.py:1006,1051`). groot does not handle it: `fit` reports it as blocking.
- **Dimension padding.** `max_state_dim` and `max_action_dim` are 32 in smolvla, pi0, pi05 and pi0_fast (`configuration_*.py:41-58`) and 132 in groot (`configuration_groot.py:256,259`). A dataset with a dimension ≤ that cap is padded when fine-tuning.
- **Quantiles.** pi05 normalizes state and action with `QUANTILES` (`pi05/configuration_pi05.py:92-96`). Without `q01`/`q99` in the stats it fails (`processor/normalize_processor.py:390-394`); the message points to `augment_dataset_quantile_stats.py`. `fit` warns about it and does not check it.
- **ACT and diffusion** need at least one image or `environment_state` (`policies/act/configuration_act.py:164-166`).
- **Base checkpoints** (Hub listing, 2026-12-20): `smolvla_base` ships `camera1..3` slots at 256x256 and normalizer files; `pi0_base` and `pi05_base` ship `base_0_rgb`, `left_wrist_0_rgb` and `right_wrist_0_rgb` at 224, state and action 32, with no stats files.
- **Real examples:** `data/fit-examples.json` (9 runs, anonymous Hub reads). Policy performance: **not measured**.

## Since checked

- The harvest and the Hub scan compute `features_merge_key` for every readable dataset. On 80 real datasets it agreed with lerobot's own `features_equal_for_merge` on 3,160 of 3,160 pairs (`data/merge_key_parity.json`).

## Still not verified

- The GitHub Actions job `verify-mix.yml` has not run.
- The training utility of any Mix: **not measured**.
- That a checkpoint with a `ready` verdict from `robocensus fit` loads and runs in lerobot: `fit` only compares metadata; it loads no weights and runs nothing.
