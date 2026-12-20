# Converter adds a per-feature `fps` key, so converted datasets do not merge with native v3.0 datasets

## What happens

`convert_dataset_v21_to_v30.py` writes `"fps": <dataset fps>` into every non-video feature of `meta/info.json` (`convert_info`). Native v3.0 datasets do not have that key inside their feature dicts.

`features_equal_for_merge` compares each feature dict whole, ignoring only video encoder keys under `info`. It does not ignore `fps`, so a converted dataset and a native v3.0 dataset with the same robot type, fps, cameras and dtypes fail the merge check:

```
ValueError: Same features is expected, but got features=... instead of ...
```

## Minimal reproduction (no GPU)

Install `lerobot==0.7.1` and convert one v2.1 dataset:

```bash
python -m lerobot.scripts.convert_dataset_v21_to_v30 --repo-id=gokulp01/ae598_1 --push-to-hub=false
```

Open the converted `meta/info.json`: `observation.state` and `action` now carry `"fps": 30` (recorded in `data/conversion-proof.json`, attempt "convert gokulp01/ae598_1"). A native v3.0 dataset with the same features has no `fps` key there.

Then try to merge a v3.0 dataset that has the marker with one that does not, same robot type and fps. The pair `CursedRock17/so101_teleop_vials_sim_dr_tests` (has the marker) and `CursedRock17/so101_teleop_vials_rack_real` (native, no marker) is such a pair. The actual merge attempt in `data/mix-proof.json` was:

```bash
lerobot-edit-dataset --new_repo_id=local/so101-vials-proof --operation.type=merge \
  --operation.repo_ids="['CursedRock17/so101_teleop_vials_rack_real', 'CursedRock17/so101_teleop_vials_sim_dr_tests', 'liorbenhorin-nv/so101_teleop_mat_to_tray_with_modalities']" \
  --push_to_hub=false
```

Exit code 1 after 22 s: `ValueError: Same features is expected` (`datasets/aggregate.py:153`). Robot type, fps, camera keys, shapes, dimensions, joint names and dtypes match; the only difference is the per-feature `"fps": 30` in `observation.state` and `action` on two of the three datasets.

## Exact citation (lerobot 0.7.1 wheel)

- `lerobot/scripts/convert_dataset_v21_to_v30.py:445-464` — `convert_info`; the loop at `:457-461` skips `dtype == "video"` and sets `info["features"][key]["fps"] = info["fps"]` for every other feature.
- `lerobot/datasets/feature_utils.py:143-171` — `features_equal_for_merge`; `_normalized` (`:152-160`) strips only `VIDEO_ENCODER_INFO_KEYS` from `info`, and `:169` compares the whole normalized dict.
- `lerobot/datasets/aggregate.py:152-155` — `validate_all_metadata` raises `ValueError` when `features_equal_for_merge` returns `False`.

## Figures (from RoboCensus, 2026-12-20)

- `data/conversion.json` → `totals.v3`: **235 of 2,040** v3.x datasets (11.5 %) carry the per-feature `fps` marker.
- `data/conversion.json` → `totals.v3_pairs`: **15,694** pairs of v3.x datasets with the same robot type and fps are mergeable now; **61** more are blocked only by the marker (+0.4 %).
- `data/conversion.json` → `totals.v3_datasets_with_no_partner_that_would_have_one`: **14 of 2,040** v3.x datasets (0.7 %) have no merge partner now but would have one if the marker were ignored.
- `data/mix-proof.json`: the merge above was rejected (`ValueError: Same features is expected`).
- `data/conversion-proof.json`: after conversion, `observation.state` carries `"fps": 30` (the conversion marker).

## Proposal

Either ignore per-feature `fps` in `features_equal_for_merge` (add it to the keys normalized away, next to the video encoder keys), or stop writing `fps` into non-video feature dicts in `convert_info`. Ignoring it in the merge comparison fixes both new conversions and datasets already converted and pushed to the Hub; dropping it on conversion alone would not.

---

Found with RoboCensus (https://github.com/izaguirre97/robocensus)

## Notes

- The draft brief said `data/conversion.json` has a `summary` key; the file has no `summary` key. The figures are in `totals.v3`, `totals.v3_pairs` and `totals.v3_datasets_with_no_partner_that_would_have_one`.
- The cited `convert_info` range is exactly `445-464` in the 0.7.1 wheel.
