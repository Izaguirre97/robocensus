# `convert_dataset_v21_to_v30` requires a `v2.1` tag and pushes to the Hub by default

## What happens

1. **Missing tag → 404.** When `--root` is not passed, `convert_dataset` downloads the dataset with `snapshot_download(..., revision=V21)`, where `V21 = "v2.1"`. A v2.1 dataset whose `main` branch holds the files but which has no `v2.1` git tag fails with `huggingface_hub.errors.RevisionNotFoundError: 404 for revision v2.1`, before any conversion.
2. **Push by default.** `--push-to-hub` defaults to `True` (both in the CLI parser and in `convert_dataset(..., push_to_hub: bool = True)`). When true, the script deletes the existing `v3.0` tag, deletes files on the Hub, creates a `v3.0` tag and calls `push_to_hub()`. The docstring says it pushes the new version to `main` and tags it `v3.0`. Running the documented command without flags overwrites and publishes to the Hub.

## Minimal reproduction (no GPU)

Missing tag (executed in `data/conversion-proof.json`, exit code 1):

```bash
python -m lerobot.scripts.convert_dataset_v21_to_v30 --repo-id=DanqingZ/07235 --push-to-hub=false
```

Output: `huggingface_hub.errors.RevisionNotFoundError: 404 for revision v2.1`. `DanqingZ/07235` is v2.1 with no `v2.1` tag (`data/conversion.json` rows, `"t": false`). Note: that dataset also has incomplete episode stats and fails later with `KeyError: 'std'` when converted from a local `--root`; the default path fails first at the missing tag.

Default push: the same command without `--push-to-hub=false` leaves `push_to_hub=True` and tries to delete/overwrite files on the Hub and push.

## Exact citation (lerobot 0.7.1 wheel)

- `lerobot/scripts/convert_dataset_v21_to_v30.py:509-515` — `snapshot_download(repo_id, repo_type="dataset", revision=V21, ...)`; `revision=V21` is line `513`, and `V21 = "v2.1"` is line `100`.
- `lerobot/scripts/convert_dataset_v21_to_v30.py:578-583` — `--push-to-hub` argument; `default=True` is line `581`.
- `lerobot/scripts/convert_dataset_v21_to_v30.py:467-475` — `convert_dataset(..., push_to_hub: bool = True, ...)` at line `473`.
- `lerobot/scripts/convert_dataset_v21_to_v30.py:526-541` — the push block (`delete_tag`, `delete_files`, `create_tag`, `push_to_hub()`).

## Figures (from RoboCensus, 2026-12-20)

- `data/conversion.json` → `totals.v21.with_v21_tag`: **1,082 of 1,423** v2.1 datasets (76.0 %) have a `v2.1` tag; 341 (24.0 %) do not and fail the default conversion path.
- `data/conversion-proof.json`: actual `RevisionNotFoundError: 404 for revision v2.1` for `DanqingZ/07235`.

## Proposal

- When the `v2.1` tag is missing, fall back to `main` (or expose the source revision as a flag, trying `v2.1` and then `main`), with a clear log line saying which revision was read.
- Default `--push-to-hub` to `False`, or at least print an explicit warning and require an opt-in before deleting and overwriting files on the Hub.

---

Found with RoboCensus (https://github.com/izaguirre97/robocensus)

## Notes

- The draft brief said `revision="v2.1"` around line 512. In the 0.7.1 wheel the line is `revision=V21,` at line `513`, with `V21 = "v2.1"` at line `100`. `data/conversion-proof.json` records the line as 512.
- The `--push-to-hub` argument range `578-583` matches the wheel exactly.
