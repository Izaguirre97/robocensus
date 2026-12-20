# Add a `rename_feature` operation to `lerobot-edit-dataset`

## What happens

`lerobot-edit-dataset` registers nine operations: `delete_episodes`, `split`, `merge`, `remove_feature`, `modify_tasks`, `convert_image_to_video`, `recompute_stats`, `reencode_videos` and `info`. There is no operation to rename a feature key.

The lower-level `modify_features` in `datasets/dataset_tools.py` only adds and removes features (`add_features`, `remove_features`). Removing and re-adding is not a rename: the add path requires feature values, and a remove drops the feature, its stats and its video linkage. The only way to rename a camera key (for example `observation.images.cam` → `observation.images.wrist`) is to rewrite the dataset manually.

## Minimal reproduction (no GPU)

```bash
python - <<'PY'
from lerobot.scripts.lerobot_edit_dataset import OperationConfig
print(sorted(OperationConfig.get_known_choices()))
PY
```

Prints the nine operations above; there is no `rename_feature`. The same holds for the library helper:

```bash
python - <<'PY'
import inspect
from lerobot.datasets.dataset_tools import modify_features
print(inspect.signature(modify_features))
PY
```

## Exact citation (lerobot 0.7.1 wheel)

- `lerobot/scripts/lerobot_edit_dataset.py:274-352` — `OperationConfig` and the registered subclasses (`@OperationConfig.register_subclass(...)` at `:280`, `:286`, `:292`, `:302`, `:308`, `:316`, `:328`, `:339`, `:349`). No rename operation.
- `lerobot/scripts/lerobot_edit_dataset.py:869-891` — `edit_dataset` dispatch over those nine operation types.
- `lerobot/datasets/dataset_tools.py:330-336` — `modify_features(dataset, add_features=None, remove_features=None, output_dir=None, repo_id=None)`; the body only pops and inserts feature keys (`:391-399`).

## Figures (from RoboCensus, 2026-12-20)

- `data/state.json` → `merge.rename_only`: of **1,699** readable v3.x datasets in robot types with at least 5 datasets, **448 (26.4 %)** could join a group of at least 5 datasets by camera-key renames only.
- Of the **445** datasets with no exact merge partner, **96 (21.6 %)** differ from such a group only in their camera key names.
- Rule as recorded in `data/state.json`: a dataset can join another group by camera-key renames only when its non-camera features are identical to the group's, its cameras match the group's one to one with identical feature hashes (dtype, shape, names and video info, as lerobot 0.7.1's merge compares them), only the camera keys differ, and no rename gives a wrist-like key (`wrist`, `gripper`, `hand`) a scene-like name (`front`, `top`, `side`, …) or the reverse.

## Proposal

Add a `rename_feature` operation to `lerobot-edit-dataset` (for example `--operation.type rename_feature --operation.renames '{"observation.images.cam": "observation.images.wrist"}'`), backed by a dataset-tool function, that updates the feature key consistently in:

- `meta/info.json` (features and video path if needed),
- `meta/stats.json` and per-episode stats/metadata,
- episode/data columns if the key is stored in the data files,
- video file paths and video keys, and the task/episode metadata that references them.

---

Found with RoboCensus (https://github.com/izaguirre97/robocensus)

## Notes

- The draft brief said the operations span `280-349`; the registered subclasses span `280-352` (the last one, `InfoConfig`, ends at `:352`), and the dispatch is at `869-891`.
- `datasets/dataset_tools.py:330` matches `modify_features` in the 0.7.1 wheel.
