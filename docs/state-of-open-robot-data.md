# State of Open Robot Data

A RoboCensus report: a census of LeRobot datasets on the Hugging Face Hub, harvested on **2026-12-20** (`2026-12-20T12:30:07Z`). Every figure is `k of n (%)`; `n` changes by section and is always stated. Source: `data/datasets.jsonl` (listing), `data/slice.jsonl` and `data/facts.jsonl` (one record per harvested dataset), produced by `robocensus harvest`; this page by `robocensus state`.

## What was measured

- **Listing**: 90,884 datasets carry the `LeRobot` tag (Hub API, sorted by downloads).
- **Slice** (4,000 datasets; strata: family 1,868, org 132, random 1,000, top 1,000). A dataset takes the first stratum that applies:
  1. `org`: every dataset of the `lerobot`, `HuggingFaceVLA` orgs;
  2. `top`: the top 1000 remaining datasets by downloads;
  3. `family`: datasets whose repo id, tags or `robot_type` match `so[-_ ]?10[01]|koch|lekiwi`, by downloads, until the slice reaches 3000 (16,693 listed datasets match).
  4. `random`: a uniform sample of 1,000 of the other 87,884 listed datasets (seed 42).

- Read per dataset: `meta/info.json`, the tasks file (`meta/tasks.parquet` or `meta/tasks.jsonl`, first 20 tasks kept), `README.md` (YAML `license`), and whether `meta/stats.json` exists (or `meta/episodes_stats.jsonl` for v2.1). No videos or data files are read.
- The org/top/family strata are **not a random sample**: they over-represent popular and SO-100/SO-101/Koch/LeKiwi datasets. Slice-level figures mix all strata; per-stratum figures and Hub-wide estimates (from the `random` stratum, when present) are below.

## Headline

Hub-wide estimates over all 90,884 LeRobot-tagged datasets (method below):

- `meta/info.json` readable as LeRobot metadata: **97.8%** (95% range 96.8–98.5%).
- readable and with a stats file: **89.4%** (95% range 87.4–91.1%).
- readable and with at least one usable task: **83.3%** (95% range 80.9–85.4%).
- **all three: readable, stats, usable task**: **82.9%** (95% range 80.5–85.0%).

Within the harvested slice (census strata plus the random sample):

- **Meta-readable, with stats and at least one usable task:** 3,455 of 4,000 (86.4%) harvested datasets.
- `meta/info.json` readable as LeRobot metadata: 3,658 of 4,000 (91.5%).
- Stats file present: 3,565 of 3,658 (97.5%) meta-readable datasets.
- Every task string uninformative by a fixed rule (placeholders, single words, no letters): 107 of 3,571 (3.0%) datasets with tasks read.
- Same robot type, different camera keys: 580,043 of 647,127 (89.6%) dataset pairs.
  - Pairs grow with the square of a type's size, so the 5 largest robot types hold 629,973 of 647,127 (97.3%) pairs and dominate this share. Per type:
    - so_follower: 154 camera-name sets across 775 datasets;
    - so100: 155 camera-name sets across 594 datasets;
    - so101_follower: 110 camera-name sets across 498 datasets;
    - so101: 50 camera-name sets across 208 datasets;
    - unitree_g1: 7 camera-name sets across 132 datasets.

## Listing (all LeRobot-tagged datasets)

- License tag in the listing: 88,935 of 90,884 (97.9%).
- Zero downloads (last 30 days, Hub counter): 25 of 90,884 (0.0%).
- Top 100 datasets' share of all downloads: 33.2%.

## Can it be read?

Harvested: 4,000 datasets. `meta/info.json` answered: 3,658 of 4,000 (91.5%).

| outcome | datasets |
|---|---|
| ok | 3658 |
| gated_or_private | 269 |
| info_json_missing | 73 |

Codebase versions (meta-readable datasets):

| codebase_version | datasets |
|---|---|
| v3.0 | 2040 |
| v2.1 | 1423 |
| v2.0 | 192 |
| v2.2 | 2 |
| v2.0-embeddings-sharded | 1 |

## Robots and cameras

- `robot_type` declared (not empty or `unknown`): 3,478 of 3,658 (95.1%); 276 distinct values.
- No camera feature: 29 of 3,658 (0.8%).

| robot_type | datasets |
|---|---|
| so_follower | 775 |
| so100 | 594 |
| so101_follower | 498 |
| so101 | 208 |
| unitree_g1 | 132 |
| bi_so_follower | 62 |
| Agilex_Cobot_Magic | 59 |
| unitree_g1_brainco | 58 |
| koch | 56 |
| so100_follower | 53 |
| franka | 51 |
| aloha | 50 |
| AI2_Alphabot_2 | 45 |
| unitree_g1_inspire | 41 |
| panda | 40 |

Cameras per dataset:

| cameras | datasets |
|---|---|
| 0 | 29 |
| 1 | 491 |
| 2 | 1897 |
| 3 | 657 |
| 4 | 414 |
| 5 | 13 |
| 6 | 36 |
| 7 | 13 |
| 8 | 60 |
| 9 | 4 |
| 10 | 39 |
| 12 | 3 |
| 23 | 2 |

Camera key naming for the same `robot_type` (types with ≥ 5 datasets; a pair differs when the sets of camera keys are not identical):

| robot_type | datasets | distinct key sets | pairs that differ | most common set |
|---|---|---|---|---|
| so_follower | 775 | 154 | 276,224 of 299,925 (92.1%) | top, wrist |
| so100 | 594 | 155 | 151,180 of 176,121 (85.8%) | laptop, phone |
| so101_follower | 498 | 110 | 117,827 of 123,753 (95.2%) | front, wrist |
| so101 | 208 | 50 | 19,514 of 21,528 (90.6%) | laptop, phone |
| unitree_g1 | 132 | 7 | 6,071 of 8,646 (70.2%) | head_stereo_left, head_stereo_left_rec, head_stereo_right, head_stereo_right_rec, wrist_left, wrist_left_ir, wrist_right, wrist_right_ir |
| bi_so_follower | 62 | 30 | 1,797 of 1,891 (95.0%) | left_wrist, right_wrist, top |
| Agilex_Cobot_Magic | 59 | 2 | 58 of 1,711 (3.4%) | cam_head_rgb, cam_left_wrist_rgb, cam_right_wrist_rgb |
| unitree_g1_brainco | 58 | 3 | 563 of 1,653 (34.1%) | head_stereo_left, head_stereo_right, wrist_left, wrist_right |
| koch | 56 | 23 | 1,304 of 1,540 (84.7%) | laptop, phone |
| so100_follower | 53 | 25 | 1,305 of 1,378 (94.7%) | front |
| franka | 51 | 28 | 1,214 of 1,275 (95.2%) | image, wrist_image |
| aloha | 50 | 7 | 954 of 1,225 (77.9%) | cam_high, cam_left_wrist, cam_low, cam_right_wrist |
| AI2_Alphabot_2 | 45 | 1 | 0 of 990 (0.0%) | cam_front_chest_rgb, cam_front_head_rgb, cam_left_wrist_rgb, cam_right_wrist_rgb |
| unitree_g1_inspire | 41 | 2 | 288 of 820 (35.1%) | head_stereo_left, head_stereo_right, wrist_left, wrist_right |
| panda | 40 | 13 | 695 of 780 (89.1%) | image, wrist_image |

## Can they be merged?

Rule: same robot_type, same fps and same features_merge_key (the lerobot 0.7.1 aggregate checks; metadata only, and v2.x datasets must be converted to v3 first). `features_merge_key` hashes the `features` of `meta/info.json` the way `features_equal_for_merge` compares them (video encoder settings ignored).

- Datasets with a key: 3,658 of 3,658 (100.0%) meta-readable datasets.
- With at least one merge partner: 2,562 of 3,658 (70.0%); 424 groups of 2+ among 1,520 distinct (robot_type, fps, key) combinations.

| robot_type | fps | datasets in the group |
|---|---|---|
| so100 | 30 | 140 |
| so_follower | 30 | 102 |
| so_follower | 30 | 66 |
| so_follower | 30 | 62 |
| Agilex_Cobot_Magic | 30 | 58 |
| so100 | 30 | 57 |
| unitree_g1 | 30 | 54 |
| so101 | 30 | 48 |
| so101_follower | 30 | 42 |
| Leju_Kuavo_4 | 30 | 37 |

### One rename away

Rule: over meta-readable codebase v3.x datasets with a declared robot_type, a merge key and feature hashes, in robot types with at least 5 such datasets. A group is the datasets with the same robot_type, fps and features_merge_key; a dataset's current group includes itself, and it has no exact partner when it is alone in its group. It can join another group by camera key renames only when its non-camera features are identical to the group's and its cameras match the group's one to one with identical feature hashes (dtype, shape, names and video info, as lerobot 0.7.1's merge compares them), only the camera keys differing, and no rename gives a key named like a wrist camera (wrist, gripper, hand) a name like a scene camera (front, top, side, ...) or the reverse. Counted: joining a group of at least 5 datasets. Metadata only; lerobot 0.7.1 has no rename operation, so no rename was done.

- Datasets counted: 1,699 in 31 robot types.
- No exact merge partner: 445 of 1,699 (26.2%).
- No exact partner, but camera key renames alone would let them join a group of at least 5: 96 of 1,699 (5.7%); that is 96 of 445 (21.6%) of the datasets without a partner.
- Camera key renames alone would move them to a larger group of at least 5: 448 of 1,699 (26.4%). In 113 of 448 (25.2%) of these, two or more cameras share a format and the key names do not say which is which.
- lerobot 0.7.1 has no rename operation: `lerobot-edit-dataset` offers delete_episodes, split, merge, remove_feature, modify_tasks, convert_image_to_video, recompute_stats, reencode_videos and info (`lerobot/scripts/lerobot_edit_dataset.py:280-349`). These counts say what a rename would allow; no rename was done.

| robot_type | datasets | no exact partner | no partner, one rename away | larger group by renames |
|---|---|---|---|---|
| so_follower | 773 | 182 | 71 | 346 |
| so101_follower | 293 | 95 | 19 | 90 |
| unitree_g1 | 132 | 5 | 0 | 0 |
| bi_so_follower | 62 | 29 | 5 | 11 |
| unitree_g1_brainco | 58 | 1 | 0 | 0 |

## Tasks

Rule: a task string is uninformative if, after lowercasing and trimming, it is empty; or it is a single token after splitting on whitespace, `_` and `-` (each Chinese or Japanese character counts as one token), so `pick_cube` is informative and `Up` is not; or it is a placeholder (test, task, task desc, default, demo, example, debug, dummy, todo, n/a, template markers such as `<task>` or `{task}`, ...), alone, followed by `task` (`dummy task`) or by digits (`test1`, `task 2`); or it has no letters. A dataset is flagged when every task string it declares is uninformative.

- Tasks file read: 3,571 of 3,658 (97.6%) meta-readable datasets.
- Every task uninformative: 107 of 3,571 (3.0%).
- Distinct task strings that are uninformative: 158 of 5,889 (2.7%).
- A single task: 3,007 of 3,571 (84.2%).

Most common first task among flagged datasets:

| task string | datasets |
|---|---|
| (empty) | 19 |
| `TEST` | 4 |
| `dummy task` | 4 |
| `1` | 2 |
| `ClutterPickCubeTask` | 2 |
| `NutAssemblySquare` | 2 |
| `Task description` | 2 |
| `YellowBrickPurpleRectangle` | 2 |
| `default_task` | 2 |
| `pour` | 2 |
| `pushblock` | 2 |
| `task 1` | 2 |
| `teleop` | 2 |
| `'p'` | 1 |
| `0` | 1 |
| `2` | 1 |
| `CloseBlenderLid` | 1 |
| `DEMO` | 1 |
| `DP` | 1 |
| `DataView` | 1 |

## Licenses (declared in the card YAML, not checked)

- Declared: 3,663 of 4,000 (91.6%) harvested datasets.

| license | datasets |
|---|---|
| apache-2.0 | 3436 |
| mit | 100 |
| cc-by-4.0 | 66 |
| cc-by-sa-4.0 | 30 |
| other | 19 |
| cc-by-nc-sa-4.0 | 5 |
| cc-by-nc-4.0 | 3 |
| odc-by | 3 |
| cc-by-nc-nd-4.0 | 1 |

## Size

|  | n | min | p25 | median | p75 | p90 | max | sum |
|---|---|---|---|---|---|---|---|---|
| episodes | 3,658 | 0 | 29 | 52 | 182 | 595 | 1,197,318 | 10,555,222 |
| frames | 3,658 | 0 | 11,636 | 29,875 | 100,745 | 359,694 | 1,353,563,980 | 6,086,296,994 |

- Tiny datasets (< 5 episodes): 378 of 3,658 (10.3%) with an episode count.

| fps | datasets |
|---|---|
| 30 | 3067 |
| 20 | 156 |
| 10 | 121 |
| 15 | 103 |
| 50 | 71 |
| 25 | 38 |
| 5 | 33 |
| 60 | 19 |

## Hub-wide estimate

All 90,884 LeRobot-tagged datasets: the 3,000 census datasets (org, top, family) are counted exactly; the other 87,884 are estimated from the seeded random sample of 1,000. Range: 95% Wilson interval on the sample share.

| indicator | census | random sample | Hub-wide estimate | 95% range |
|---|---|---|---|---|
| meta readable | 2,677 of 3,000 (89.2%) | 981 of 1,000 (98.1%) | 97.8% | 96.8–98.5% |
| readable with stats | 2,671 of 3,000 (89.0%) | 894 of 1,000 (89.4%) | 89.4% | 87.4–91.1% |
| readable with usable task | 2,633 of 3,000 (87.8%) | 831 of 1,000 (83.1%) | 83.3% | 80.9–85.4% |
| readable with stats and usable task | 2,628 of 3,000 (87.6%) | 827 of 1,000 (82.7%) | 82.9% | 80.5–85.0% |
| robot type declared | 2,536 of 3,000 (84.5%) | 942 of 1,000 (94.2%) | 93.9% | 92.3–95.1% |
| license declared | 2,689 of 3,000 (89.6%) | 974 of 1,000 (97.4%) | 97.1% | 96.0–97.9% |

## By stratum

| stratum | meta-readable | has stats | all tasks uninformative | license declared |
|---|---|---|---|---|
| family | 1,836 of 1,868 (98.3%) | 1,832 of 1,836 (99.8%) | 26 of 1,836 (1.4%) | 1,823 of 1,868 (97.6%) |
| org | 131 of 132 (99.2%) | 131 of 131 (100.0%) | 7 of 131 (5.3%) | 131 of 132 (99.2%) |
| random | 981 of 1,000 (98.1%) | 894 of 981 (91.1%) | 67 of 898 (7.5%) | 974 of 1,000 (97.4%) |
| top | 710 of 1,000 (71.0%) | 708 of 710 (99.7%) | 7 of 706 (1.0%) | 735 of 1,000 (73.5%) |

## Task status and camera roles from the LLM

Records: 3,658. With a field rejected by the validator: 22 of 3,658 (0.6%).

| task_status | datasets |
|---|---|
| multi | 397 of 3,658 (10.9%) |
| uninformative | 341 of 3,658 (9.3%) |
| usable | 2,920 of 3,658 (79.8%) |

## Limits

- Metadata only: a readable `info.json` does not prove the data files or videos load.
- Licenses are as declared by the author; nobody checked them.
- Task text is flagged by a fixed rule (placeholders, single words, no letters), not by a judgment: it still flags one-token names such as `ClutterPickCubeTask` and misses vague multi-word tasks such as `pick anything`. The LLM pass replaces it with a judged label.
- Downloads are the Hub's rolling counter at harvest time.
