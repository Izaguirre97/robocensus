"""Tests for `robocensus fix`: plan (offline, census records) and apply (camera renames on a local v3.0 copy).

The synthetic dataset mirrors the LeRobot v3.0 layout as lerobot 0.7.1 writes it (read in its source:
datasets/utils.py paths, dataset_metadata.py episode columns, io_utils.py stats, feature_utils.py data
columns). No network.
"""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from robocensus import check, cli, fix, fixapply, harvest

FIXTURES = Path(__file__).parent / "fixtures"
INFO_V3 = json.loads((FIXTURES / "info_v3.json").read_text())
CAM = {"dtype": "video", "shape": [480, 640, 3], "names": ["height", "width", "channels"],
       "info": {"video.codec": "av1"}}
SMALL = {**CAM, "shape": [240, 320, 3]}
IMG = {"dtype": "image", "shape": [96, 128, 3], "names": ["height", "width", "channels"]}
STATS_FIELDS = ("min", "max", "mean", "std", "count")
VIDEO_FIELDS = ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
ODD = "observation.images.johanne's photo"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(self, request):
        raise AssertionError(f"real network call in a test: {request.url}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)


# --------------------------------------------------------------------------- a synthetic v3.0 dataset


def _features(cams: dict[str, dict]) -> dict[str, dict]:
    vec = {"dtype": "float32", "shape": [6], "names": [f"j{i}" for i in range(6)]}
    scalar = {"dtype": "int64", "shape": [1], "names": None}
    out = {"action": vec, "observation.state": copy.deepcopy(vec), **copy.deepcopy(cams),
           "timestamp": {"dtype": "float32", "shape": [1], "names": None}}
    for name in ("frame_index", "episode_index", "index", "task_index"):
        out[name] = dict(scalar)
    return out


def _info(cams: dict[str, dict], **over) -> dict:
    return {"codebase_version": "v3.0", "robot_type": "so101_follower", "total_episodes": 2, "total_frames": 6,
            "total_tasks": 1, "chunks_size": 1000, "data_files_size_in_mb": 100, "video_files_size_in_mb": 200,
            "fps": 30, "splits": {"train": "0:2"},
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            "features": _features(cams), **over}


def _episodes_table(features: dict[str, dict]) -> pa.Table:
    cols: dict[str, list] = {"episode_index": [0, 1], "tasks": [["pick"], ["pick"]], "length": [3, 3],
                             "data/chunk_index": [0, 0], "data/file_index": [0, 0],
                             "dataset_from_index": [0, 3], "dataset_to_index": [3, 6]}
    for key, ft in features.items():
        if ft["dtype"] == "video":
            cols.update({f"videos/{key}/{f}": [0.0, 0.1] if "time" in f else [0, 0] for f in VIDEO_FIELDS})
    for key in features:
        cols.update({f"stats/{key}/{s}": [[1.0], [2.0]] for s in STATS_FIELDS})
    cols.update({"meta/episodes/chunk_index": [0, 0], "meta/episodes/file_index": [0, 0]})
    return pa.table(cols)


def _hf_metadata(columns: list[str]) -> dict[bytes, bytes]:
    feats = {c: {"dtype": "int64", "_type": "Value"} for c in columns}
    return {b"huggingface": json.dumps({"info": {"features": feats}, "fingerprint": "x"}).encode()}


def _write_data(root: Path, features: dict[str, dict]) -> None:
    cols: dict[str, list] = {"action": [[0.1] * 6] * 6, "observation.state": [[0.2] * 6] * 6}
    for key, ft in features.items():
        if ft["dtype"] == "image":  # video features have no column in data/ (feature_utils.py:41-80)
            cols[key] = [{"bytes": b"png%d" % i, "path": f"frame-{i:06d}.png"} for i in range(6)]
    cols.update({"timestamp": [0.0, 0.033, 0.066] * 2, "frame_index": [0, 1, 2] * 2,
                 "episode_index": [0, 0, 0, 1, 1, 1], "index": list(range(6)), "task_index": [0] * 6})
    table = pa.table(cols)
    table = table.replace_schema_metadata(_hf_metadata(table.column_names))
    path = root / "data/chunk-000/file-000.parquet"
    path.parent.mkdir(parents=True)
    with pq.ParquetWriter(path, table.schema, compression="snappy") as writer:
        writer.write_table(table.slice(0, 3))  # one row group per episode, as lerobot writes them
        writer.write_table(table.slice(3, 3))


def make_dataset(root: Path, cams: dict[str, dict], **over) -> Path:
    info = _info(cams, **over)
    (root / "meta").mkdir(parents=True)
    (root / "meta/info.json").write_text(json.dumps(info, indent=4), encoding="utf-8")
    stats = {k: {s: [1.0] for s in STATS_FIELDS} for k in info["features"]}
    (root / "meta/stats.json").write_text(json.dumps(stats, indent=4), encoding="utf-8")
    pq.write_table(pa.table({"task_index": [0], "task": ["pick"]}), root / "meta/tasks.parquet")
    episodes = root / "meta/episodes/chunk-000/file-000.parquet"
    episodes.parent.mkdir(parents=True)
    pq.write_table(_episodes_table(info["features"]), episodes)
    _write_data(root, info["features"])
    for key, ft in info["features"].items():
        if ft["dtype"] == "video":
            video = root / "videos" / key / "chunk-000/file-000.mp4"
            video.parent.mkdir(parents=True)
            video.write_bytes(b"fake mp4 " + key.encode())
    (root / "README.md").write_text("dataset card", encoding="utf-8")
    return root


def _columns(path: Path) -> list[str]:
    return pq.read_schema(path).names


def _all_files(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


# --------------------------------------------------------------------------- apply


def test_apply_renames_every_place_and_leaves_the_source_alone(tmp_path):
    src = make_dataset(tmp_path / "src", {"observation.images.front": CAM, "observation.images.grip": IMG})
    before = _all_files(src)
    out = tmp_path / "out"
    report = fixapply.apply(src, {"observation.images.front": "observation.images.top",
                                  "observation.images.grip": "observation.images.wrist"}, out=out)
    assert _all_files(src) == before  # the source is never written

    info = json.loads((out / "meta/info.json").read_text())
    src_info = json.loads((src / "meta/info.json").read_text())
    assert list(info["features"]) == ["action", "observation.state", "observation.images.top",
                                      "observation.images.wrist", "timestamp", "frame_index", "episode_index",
                                      "index", "task_index"]  # same order, same values
    assert info["features"]["observation.images.top"] == src_info["features"]["observation.images.front"]
    assert {k: v for k, v in info.items() if k != "features"} == {k: v for k, v in src_info.items()
                                                                   if k != "features"}
    stats = json.loads((out / "meta/stats.json").read_text())
    assert "observation.images.top" in stats and "observation.images.front" not in stats
    assert "observation.images.wrist" in stats and "observation.images.grip" not in stats

    ep_cols = _columns(out / "meta/episodes/chunk-000/file-000.parquet")
    assert [c for c in ep_cols if "front" in c or "grip" in c] == []
    for f in VIDEO_FIELDS:
        assert f"videos/observation.images.top/{f}" in ep_cols
    for s in STATS_FIELDS:
        assert f"stats/observation.images.top/{s}" in ep_cols and f"stats/observation.images.wrist/{s}" in ep_cols
    old_ep = pq.read_table(src / "meta/episodes/chunk-000/file-000.parquet")
    new_ep = pq.read_table(out / "meta/episodes/chunk-000/file-000.parquet")
    assert new_ep.num_rows == old_ep.num_rows and len(ep_cols) == len(old_ep.column_names)
    assert new_ep["videos/observation.images.top/to_timestamp"].to_pylist() == \
        old_ep["videos/observation.images.front/to_timestamp"].to_pylist()

    data = pq.ParquetFile(out / "data/chunk-000/file-000.parquet")
    assert "observation.images.wrist" in data.schema_arrow.names and "observation.images.grip" not in \
        data.schema_arrow.names
    assert data.num_row_groups == 2  # one row group per episode is kept
    hf = json.loads(data.schema_arrow.metadata[b"huggingface"])
    assert "observation.images.wrist" in hf["info"]["features"] and "observation.images.grip" not in \
        hf["info"]["features"]
    assert data.read()["observation.images.wrist"].to_pylist()[5]["bytes"] == b"png5"

    assert (out / "videos/observation.images.top/chunk-000/file-000.mp4").read_bytes() == \
        b"fake mp4 observation.images.front"
    assert not (out / "videos/observation.images.front").exists()
    assert (out / "README.md").read_text() == "dataset card"  # the card is not rewritten
    assert report["changed"] == {"info_features": 2, "stats_keys": 2, "episodes_files": 1,
                                 "episodes_columns": len(VIDEO_FIELDS) + 2 * len(STATS_FIELDS),
                                 "data_files": 1, "data_columns": 1, "video_dirs": 1, "image_dirs": 0}


def test_after_apply_the_features_equal_the_group_as_lerobot_merge_compares_them(tmp_path):
    src = make_dataset(tmp_path / "src", {"observation.images.cam_high": CAM, "observation.images.wrist": CAM})
    group = _info({"observation.images.top": CAM, "observation.images.wrist": CAM})
    before = json.loads((src / "meta/info.json").read_text())["features"]
    assert harvest.features_merge_key(before) != harvest.features_merge_key(group["features"])
    fixapply.apply(src, {"observation.images.cam_high": "observation.images.top"}, out=tmp_path / "out")
    after = json.loads((tmp_path / "out/meta/info.json").read_text())["features"]
    assert harvest.features_merge_key(after) == harvest.features_merge_key(group["features"])


def test_apply_swaps_two_cameras(tmp_path):
    src = make_dataset(tmp_path / "src", {"observation.images.a": CAM, "observation.images.b": CAM})
    out = tmp_path / "out"
    fixapply.apply(src, {"observation.images.a": "observation.images.b",
                         "observation.images.b": "observation.images.a"}, out=out)
    assert (out / "videos/observation.images.b/chunk-000/file-000.mp4").read_bytes() == b"fake mp4 observation.images.a"
    assert (out / "videos/observation.images.a/chunk-000/file-000.mp4").read_bytes() == b"fake mp4 observation.images.b"
    assert not list((out / "videos").glob("*" + fixapply.TMP_SUFFIX + "*"))


def test_apply_handles_a_key_with_a_space_and_an_apostrophe(tmp_path):
    src = make_dataset(tmp_path / "src", {ODD: CAM})
    out = tmp_path / "out"
    fixapply.apply(src, fixapply.parse_renames([f"{ODD}=observation.images.front"]), out=out)
    assert (out / "videos/observation.images.front/chunk-000/file-000.mp4").is_file()
    assert not [c for c in _columns(out / "meta/episodes/chunk-000/file-000.parquet") if "johanne" in c]


def test_apply_in_place_needs_the_flag(tmp_path):
    src = make_dataset(tmp_path / "src", {"observation.images.front": CAM})
    with pytest.raises(fixapply.FixError, match="--out"):
        fixapply.apply(src, {"observation.images.front": "observation.images.top"})
    fixapply.apply(src, {"observation.images.front": "observation.images.top"}, in_place=True)
    assert (src / "videos/observation.images.top").is_dir() and not (src / "videos/observation.images.front").exists()
    assert not list(src.rglob("*" + fixapply.TMP_SUFFIX + "*"))


@pytest.mark.parametrize(("renames", "match"), [
    ({"observation.images.nope": "observation.images.top"}, "not a feature"),
    ({"observation.state": "observation.images.top"}, "only camera features"),
    ({"observation.images.front": "observation.images.wrist"}, "already exists"),
    ({"observation.images.front": "../escape"}, "new key"),
    ({"observation.images.front": "a/b"}, "new key"),
])
def test_apply_refuses_bad_renames_before_writing(tmp_path, renames, match):
    src = make_dataset(tmp_path / "src", {"observation.images.front": CAM, "observation.images.wrist": CAM})
    with pytest.raises(fixapply.FixError, match=match):
        fixapply.apply(src, renames, out=tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_apply_refuses_a_camera_key_that_leaves_its_folder(tmp_path):
    src = make_dataset(tmp_path / "src", {"observation.images.front": CAM})
    info = json.loads((src / "meta/info.json").read_text())
    info["features"]["../escape"] = info["features"].pop("observation.images.front")
    (src / "meta/info.json").write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(fixapply.FixError, match="leaves its folder"):
        fixapply.apply(src, {"../escape": "observation.images.top"}, out=tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_apply_refuses_v21_and_unsafe_outputs(tmp_path):
    old = make_dataset(tmp_path / "old", {"observation.images.front": CAM}, codebase_version="v2.1")
    with pytest.raises(fixapply.FixError, match="v3"):
        fixapply.apply(old, {"observation.images.front": "observation.images.top"}, out=tmp_path / "o1")
    src = make_dataset(tmp_path / "src", {"observation.images.front": CAM})
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "x").write_text("x")
    renames = {"observation.images.front": "observation.images.top"}
    with pytest.raises(fixapply.FixError, match="not empty"):
        fixapply.apply(src, renames, out=busy)
    with pytest.raises(fixapply.FixError, match="outside"):
        fixapply.apply(src, renames, out=src / "inside")
    with pytest.raises(fixapply.FixError, match="not both"):
        fixapply.apply(src, renames, out=tmp_path / "o2", in_place=True)
    with pytest.raises(fixapply.FixError, match="meta/info.json"):
        fixapply.apply(tmp_path / "busy", renames, out=tmp_path / "o3")


FRONT_TO_TOP = {"observation.images.front": "observation.images.top"}


def _victim(tmp_path: Path) -> Path:
    """A folder outside the dataset whose sub-folder has a camera key's name."""
    victim = tmp_path / "victim" / "observation.images.front"
    victim.mkdir(parents=True)
    (victim / "keep.txt").write_text("not yours", encoding="utf-8")
    return victim


def _set_video_path(root: Path, template: str) -> None:
    info = json.loads((root / "meta/info.json").read_text())
    info["video_path"] = template
    (root / "meta/info.json").write_text(json.dumps(info), encoding="utf-8")


@pytest.mark.parametrize("in_place", [False, True])
@pytest.mark.parametrize("template", [
    "../victim/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
    "videos/../../victim/{video_key}/f.mp4",
    "ABSOLUTE/{video_key}/f.mp4",
    "videos\\..\\..\\victim/{video_key}/f.mp4",
    "C:/victim/{video_key}/f.mp4",
])
def test_apply_refuses_a_video_path_that_leaves_the_dataset(tmp_path, template, in_place):
    src = make_dataset(tmp_path / "src", {"observation.images.front": CAM})
    victim = _victim(tmp_path)
    _set_video_path(src, template.replace("ABSOLUTE", str(tmp_path / "victim")))
    before = _all_files(src)
    out = None if in_place else tmp_path / "out"
    with pytest.raises(fixapply.FixError, match="video_path"):
        fixapply.apply(src, FRONT_TO_TOP, out=out, in_place=in_place)
    assert (victim / "keep.txt").read_text() == "not yours"
    assert not (tmp_path / "victim/observation.images.top").exists()
    assert _all_files(src) == before
    assert not (tmp_path / "out").exists()


def test_apply_refuses_a_video_path_whose_key_is_not_a_whole_folder(tmp_path):
    src = make_dataset(tmp_path / "src", {"observation.images.front": CAM})
    _set_video_path(src, "videos/cam_{video_key}/f.mp4")  # the folder is 'cam_<key>', not '<key>'
    with pytest.raises(fixapply.FixError, match="video_path"):
        fixapply.apply(src, FRONT_TO_TOP, out=tmp_path / "out")


def test_apply_refuses_a_video_folder_that_is_a_link_out_of_the_dataset(tmp_path):
    src = make_dataset(tmp_path / "src", {"observation.images.front": CAM})
    victim = _victim(tmp_path)
    shutil.rmtree(src / "videos")
    (src / "videos").symlink_to(victim.parent, target_is_directory=True)
    with pytest.raises(fixapply.FixError, match="link"):
        fixapply.apply(src, FRONT_TO_TOP, in_place=True)
    assert (victim / "keep.txt").is_file() and not (tmp_path / "victim/observation.images.top").exists()


def test_rename_dirs_keeps_every_move_inside_the_root(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    victim = _victim(tmp_path)
    with pytest.raises(fixapply.FixError, match="outside"):
        fixapply.rename_dirs(root / ".." / "victim", FRONT_TO_TOP, root)
    assert victim.is_dir()


def test_apply_refuses_a_link_out_of_the_dataset_and_copies_inner_links_as_links(tmp_path):
    src = make_dataset(tmp_path / "src", {"observation.images.front": CAM})
    (src / "card-link.md").symlink_to("README.md")
    fixapply.apply(src, FRONT_TO_TOP, out=tmp_path / "ok")
    assert (tmp_path / "ok/card-link.md").is_symlink()
    assert (tmp_path / "ok/card-link.md").resolve() == (tmp_path / "ok/README.md").resolve()

    secret = tmp_path / "secret"
    secret.mkdir()
    (secret / "id_rsa").write_text("private", encoding="utf-8")
    (src / "videos/extra").symlink_to(secret, target_is_directory=True)
    before = _all_files(src)
    for kwargs in ({"out": tmp_path / "out"}, {"in_place": True}):
        with pytest.raises(fixapply.FixError, match="link"):
            fixapply.apply(src, FRONT_TO_TOP, **kwargs)
    assert not (tmp_path / "out").exists()
    assert _all_files(src) == before


def test_apply_with_out_leaves_nothing_behind_when_it_fails_after_the_copy(tmp_path, monkeypatch):
    src = make_dataset(tmp_path / "src", {"observation.images.front": CAM})

    def broken(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(fixapply, "_rename_stats", broken)
    with pytest.raises(OSError, match="disk full"):
        fixapply.apply(src, FRONT_TO_TOP, out=tmp_path / "out")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["src"]  # no half-renamed out, no temporary folder


def test_apply_with_out_moves_the_finished_copy_into_place(tmp_path):
    src = make_dataset(tmp_path / "src", {"observation.images.front": CAM})
    (tmp_path / "empty").mkdir()
    report = fixapply.apply(src, FRONT_TO_TOP, out=tmp_path / "empty")
    assert report["out"] == str(tmp_path / "empty")
    assert (tmp_path / "empty/videos/observation.images.top/chunk-000/file-000.mp4").is_file()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["empty", "src"]
    fixapply.apply(src, FRONT_TO_TOP, out=tmp_path / "new/deeper")
    assert (tmp_path / "new/deeper/meta/info.json").is_file()


def _bad_stats(root: Path) -> None:
    (root / "meta/stats.json").write_text("{not json", encoding="utf-8")


def _bad_data_parquet(root: Path) -> None:
    (root / "data/chunk-000/file-001.parquet").write_bytes(b"not a parquet file")


def _image_folder_clash(root: Path) -> None:
    for key in ("observation.images.front", "observation.images.top"):
        (root / "images" / key).mkdir(parents=True)


@pytest.mark.parametrize(("spoil", "match"), [
    (_bad_stats, "meta/stats.json"),
    (_bad_data_parquet, "parquet"),
    (_image_folder_clash, "already exists"),
])
def test_apply_in_place_checks_everything_before_the_first_write(tmp_path, spoil, match):
    src = make_dataset(tmp_path / "src", {"observation.images.front": CAM})
    spoil(src)
    before = _all_files(src)
    with pytest.raises(fixapply.FixError, match=match):
        fixapply.apply(src, FRONT_TO_TOP, in_place=True)
    assert _all_files(src) == before
    assert (src / "videos/observation.images.front").is_dir()


@pytest.mark.parametrize(("path", "text"), [
    ("meta/info.json", "{not json"),
    ("meta/info.json", "[" * 100_000),
    ("meta/stats.json", "{not json"),
    ("meta/stats.json", "[" * 100_000),
])
def test_apply_reports_unreadable_json_as_a_fix_error(tmp_path, capsys, path, text):
    src = make_dataset(tmp_path / "src", {"observation.images.front": CAM})
    (src / path).write_text(text, encoding="utf-8")
    with pytest.raises(fixapply.FixError, match=path):
        fixapply.apply(src, FRONT_TO_TOP, out=tmp_path / "out")
    assert not (tmp_path / "out").exists()
    code = cli.main(["fix", "apply", "--root", str(src), "--rename", "observation.images.front=observation.images.top",
                     "--out", str(tmp_path / "out")])
    assert code == 2 and path in capsys.readouterr().err


def test_cli_in_place_help_says_it_is_not_atomic(capsys):
    with pytest.raises(SystemExit):
        cli.main(["fix", "apply", "--help"])
    assert "not atomic" in " ".join(capsys.readouterr().out.split())


def test_parse_renames():
    assert fixapply.parse_renames(["a.b=c.d", "x=y"]) == {"a.b": "c.d", "x": "y"}
    assert fixapply.parse_renames(["odd=key=new"]) == {"odd=key": "new"}  # the new key has no '='
    for bad in (["nothing"], ["=x"], ["x="], ["a=b", "a=c"], ["a=c", "b=c"], ["a=a"]):
        with pytest.raises(fixapply.FixError):
            fixapply.parse_renames(bad)


def test_cli_apply_writes_a_copy_and_a_json_report(tmp_path, capsys):
    src = make_dataset(tmp_path / "src", {"observation.images.front": CAM})
    out, report = tmp_path / "out", tmp_path / "report.json"
    code = cli.main(["fix", "apply", "--root", str(src), "--rename", "observation.images.front=observation.images.top",
                     "--out", str(out), "--json", str(report)])
    text = capsys.readouterr().out
    assert code == 0
    assert "observation.images.front → observation.images.top" in text and "Nothing was uploaded" in text
    assert json.loads(report.read_text())["changed"]["video_dirs"] == 1
    assert cli.main(["fix", "apply", "--root", str(src), "--rename", "observation.images.front=x.y"]) == 2
    assert "--out" in capsys.readouterr().err


# --------------------------------------------------------------------------- plan (census records)


def info(cams: dict[str, dict] | None = None, **top) -> dict:
    out = copy.deepcopy(INFO_V3)
    out["features"] = {k: v for k, v in out["features"].items() if not k.startswith("observation.images.")}
    for key, value in (cams if cams is not None else {"wrist": CAM, "front": CAM}).items():
        out["features"][f"observation.images.{key}"] = value
    out.update(top)
    return out


def rec(repo_id: str, data: dict | None = None, **over) -> dict:
    parsed = harvest.parse_info(data or info())
    parsed.pop("total_tasks")
    return {"repo_id": repo_id, "loads_meta": True, "error": None, "downloads": None, "has_stats": True,
            "tasks": ["pick the red cube"], "n_tasks": 1, **parsed, **over}


def census() -> list[dict]:
    """A group of 6 (wrist + top, top/5 the smallest), 3 (wrist + front) and 8 at a lower resolution."""
    top = [rec(f"top/{i}", info({"wrist": CAM, "top": CAM}), downloads=600 - i, total_frames=900 - i)
           for i in range(6)]
    front = [rec(f"front/{i}", info({"wrist": CAM, "front": CAM})) for i in range(3)]
    small = [rec(f"small/{i}", info({"wrist": CAM, "front": SMALL})) for i in range(8)]
    return [*top, *front, *small]


def plan_for(target: dict, records: list[dict] | None = None, **kw) -> dict:
    return fix.plan(target, records if records is not None else [target, *census()], **kw)


def _commands(result: dict) -> list[str]:
    return [c for step in result["steps"] for c in step["commands"]]


def test_plan_renames_with_the_exact_commands():
    result = plan_for(rec("me/t", info({"wrist": CAM, "cam_high": CAM})))
    assert result["status"] == fix.FIXABLE
    assert result["renames"] == [{"from": "observation.images.cam_high", "to": "observation.images.top",
                                  "basis": "the only camera with this format"}]
    assert result["partner"]["repo_id"] == "top/5" and result["partner"]["group_datasets"] == 6
    cmds = _commands(result)
    assert cmds[0] == "hf download me/t --repo-type dataset --local-dir ./me/t"
    assert "hf download top/5 --repo-type dataset --local-dir ./top/5" in cmds
    assert ("robocensus fix apply --root ./me/t --out ./me/t-fixed "
            "--rename observation.images.cam_high=observation.images.top") in cmds
    assert cmds[-1] == ("lerobot-edit-dataset --new_repo_id=local/t-merged --new_root=./me/t-merged "
                        "--operation.type=merge --operation.repo_ids=\"['local/t-fixed', 'top/5']\" "
                        "--operation.roots=\"['./me/t-fixed', './top/5']\" --push_to_hub=false")
    text = fix.render_text(result)
    assert "observation.images.cam_high → observation.images.top" in text
    assert "same view" in text and "Training utility: not measured." in text


def test_plan_quotes_odd_keys_for_the_shell():
    target = rec("me/t", {**info({"wrist": CAM}), "features": {**info({"wrist": CAM})["features"], ODD: CAM}})
    group = [rec(f"g/{i}", info({"wrist": CAM, "front": CAM})) for i in range(5)]
    result = plan_for(target, [target, *group])
    assert result["status"] == fix.FIXABLE
    assert "--rename 'observation.images.johanne'\"'\"'s photo=observation.images.front'" in _commands(result)[2]


def test_plan_with_an_explicit_target():
    result = plan_for(rec("me/t", info({"wrist": CAM, "cam_high": CAM})), partner_id="top/2")
    assert result["status"] == fix.FIXABLE and result["partner"]["repo_id"] == "top/2"
    assert result["partner"]["group_datasets"] == 6


def test_plan_refuses_a_resolution_difference_and_says_why():
    result = plan_for(rec("me/t", info({"wrist": CAM, "front": {**CAM, "shape": [720, 1280, 3]}})))
    assert result["status"] == fix.REFUSED and result["steps"] == []
    text = "\n".join(result["reasons"])
    assert "camera resolution or format differs" in text and "[720, 1280, 3] vs [240, 320, 3]" in text
    assert "renames are not enough" in fix.render_text(result).lower()


@pytest.mark.parametrize(("over", "match"), [
    ({"fps": 15}, "fps 15 vs 30"),
    ({"robot_type": "koch"}, "robot_type koch vs so101_follower"),
])
def test_plan_refuses_other_fps_or_robot_with_a_target(over, match):
    result = plan_for(rec("me/t", info({"wrist": CAM, "cam_high": CAM}, **over)), partner_id="top/1")
    assert result["status"] == fix.REFUSED
    assert any(match in r for r in result["reasons"])


def test_plan_refuses_other_dims_with_a_target():
    data = info({"wrist": CAM, "cam_high": CAM})
    data["features"]["action"] = {**data["features"]["action"], "shape": [7], "names": None}
    result = plan_for(rec("me/t", data), partner_id="top/1")
    assert result["status"] == fix.REFUSED
    assert any("state or action features differ" in r for r in result["reasons"])
    assert any("action: dimension" in r for r in result["reasons"])


def test_plan_refuses_an_ambiguous_mapping():
    group = [rec(f"g/{i}", info({"top": CAM, "side": CAM})) for i in range(5)]
    target = rec("me/t", info({"left": CAM, "right": CAM}))
    result = plan_for(target, [target, *group])
    assert result["status"] == fix.REFUSED
    assert any("ambiguous" in r for r in result["reasons"])


def test_plan_says_ready_for_a_dataset_with_partners():
    result = plan_for(rec("top/0", info({"wrist": CAM, "top": CAM})))
    assert result["status"] == fix.READY and result["steps"] == []
    assert "5 exact partners" in fix.render_text(result)


def _conversion(repo: str, kc: str | None, tag: bool | None) -> dict:
    return {"rows": {repo: {"kc": kc, "t": tag, "m": False, "kn": "x"}}}


def test_plan_v21_converts_when_the_converted_key_matches_a_group():
    top_key = rec("top/0", info({"wrist": CAM, "top": CAM}))["features_merge_key"]
    target = rec("me/old", info({"wrist": CAM, "top": CAM}), codebase_version="v2.1")
    result = plan_for(target, conversion=_conversion("me/old", top_key, True))
    assert result["status"] == fix.FIXABLE and result["renames"] == []
    cmds = _commands(result)
    assert cmds[0] == ("python -m lerobot.scripts.convert_dataset_v21_to_v30 --repo-id=me/old --root=./me/old "
                       "--push-to-hub=false")
    assert "'local/old', 'top/5'" in cmds[-1] and "'./me/old', './top/5'" in cmds[-1]


def test_plan_v21_without_a_matching_group_plans_again_after_conversion():
    target = rec("me/old", info({"wrist": CAM, "cam_high": CAM}), codebase_version="v2.1")
    result = plan_for(target, conversion=_conversion("me/old", "0000", False))
    assert result["status"] == fix.CONVERT_FIRST
    cmds = _commands(result)
    assert cmds[0] == "hf download me/old --repo-type dataset --local-dir ./me/old"  # no v2.1 tag
    assert "robocensus fix plan me/old --root ./me/old" in fix.render_text(result)
    assert "no v2.1 git tag" in fix.render_text(result)


def test_plan_refuses_v20():
    result = plan_for(rec("me/older", info(), codebase_version="v2.0"))
    assert result["status"] == fix.REFUSED and "only converts v2.1" in result["reasons"][0]


def test_plan_from_a_local_converted_copy(tmp_path):
    root = make_dataset(tmp_path / "conv", {"observation.images.cam_high": CAM, "observation.images.wrist": CAM})
    target = fix.local_target(root, "me/old")
    group = [rec(f"g/{i}", {**_info({"observation.images.top": CAM, "observation.images.wrist": CAM})},
                 total_frames=10 + i) for i in range(5)]
    result = fix.plan(target, group, local_root=str(root))
    assert result["status"] == fix.FIXABLE
    cmds = _commands(result)
    assert not cmds[0].startswith("hf download me/old")
    assert f"robocensus fix apply --root {root} --out {root}-fixed" in cmds[1]


def test_plan_v21_from_a_local_copy_converts_that_copy(tmp_path):
    root = make_dataset(tmp_path / "old", {"observation.images.top": CAM, "observation.images.wrist": CAM},
                        codebase_version="v2.1")
    target = fix.local_target(root, "me/old")
    group = [rec(f"g/{i}", _info({"observation.images.top": CAM, "observation.images.wrist": CAM}))
             for i in range(5)]
    result = fix.plan(target, group, conversion=_conversion("me/old", "0000", False), local_root=str(root))
    assert result["status"] == fix.CONVERT_FIRST
    assert _commands(result) == [(f"python -m lerobot.scripts.convert_dataset_v21_to_v30 --repo-id=me/old "
                                 f"--root={root} --push-to-hub=false")]
    assert f"robocensus fix plan me/old --root {root}" in fix.render_text(result)


def test_parquet_rewrite_leaves_no_temporary_file_on_error(tmp_path, monkeypatch):
    src = make_dataset(tmp_path / "src", {"observation.images.front": CAM})

    class Broken(pq.ParquetWriter):
        def write_table(self, *args, **kwargs):
            raise OSError("disk full")

    monkeypatch.setattr(fixapply.pq, "ParquetWriter", Broken)
    with pytest.raises(OSError, match="disk full"):
        fixapply.apply(src, {"observation.images.front": "observation.images.top"}, out=tmp_path / "out")
    assert not list((tmp_path / "out").rglob("*" + fixapply.TMP_SUFFIX))


def test_cli_plan_text_json_and_exit_codes(tmp_path, capsys):
    records = tmp_path / "census.jsonl"
    rows = [rec("me/t", info({"wrist": CAM, "cam_high": CAM})), rec("me/hd", info(
        {"wrist": CAM, "front": {**CAM, "shape": [720, 1280, 3]}})), *census()]
    records.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = tmp_path / "plan.json"
    base = ["--records", str(records), "--no-hub"]
    assert cli.main(["fix", "plan", "me/t", *base, "--json", str(out)]) == 0
    assert "robocensus fix apply" in capsys.readouterr().out
    assert json.loads(out.read_text())["schema"] == fix.SCHEMA
    assert cli.main(["fix", "plan", "me/hd", *base]) == 1
    assert cli.main(["fix", "plan", "nobody/x", *base, "--offline"]) == 1
    assert "not in the census" in capsys.readouterr().err
    assert cli.main(["fix", "plan", "bad id", *base]) == 2


def test_cli_plan_reads_a_dataset_outside_the_census_from_the_hub(tmp_path, capsys, monkeypatch):
    records = tmp_path / "census.jsonl"
    records.write_text("".join(json.dumps(r) + "\n" for r in census()), encoding="utf-8")
    fetched = []

    class Hub:
        client = type("C", (), {"close": lambda self: None})()

    def fake_fetch(_hub, repo_id):
        fetched.append(repo_id)
        return rec(repo_id, info({"wrist": CAM, "cam_high": CAM}))

    monkeypatch.setattr(fix.partners, "_make_hub", Hub)
    monkeypatch.setattr(fix.partners, "fetch_target", fake_fetch)
    assert cli.main(["fix", "plan", "new/upload", "--records", str(records), "--no-hub"]) == 0
    captured = capsys.readouterr()
    assert fetched == ["new/upload"]
    assert "robocensus fix plan: new/upload is not in the census" in captured.err
    assert "robocensus fix apply" in captured.out


def test_cli_plan_searches_hub_scan_rows(tmp_path, capsys):
    import gzip
    records = tmp_path / "census.jsonl"
    records.write_text("".join(json.dumps(r) + "\n" for r in census()), encoding="utf-8")
    hub = tmp_path / "hub-facts.jsonl.gz"
    with gzip.open(hub, "wt", encoding="utf-8") as f:
        f.write(json.dumps(rec("scan/only", info({"wrist": CAM, "cam_high": CAM}))) + "\n")
    assert cli.main(["fix", "plan", "scan/only", "--records", str(records), "--hub-facts", str(hub),
                     "--offline"]) == 0
    assert "robocensus fix apply" in capsys.readouterr().out


def test_check_points_to_fix_plan_when_renames_suffice():
    target = rec("me/t", info({"wrist": CAM, "cam_high": CAM}))
    result = check.build_report(target, "census", [target, *census()], None)
    merge = next(s for s in result["sections"] if s["name"] == "merge")
    assert "robocensus fix plan me/t" in "\n".join(merge["lines"])
    hd = rec("me/hd", info({"wrist": CAM, "front": {**CAM, "shape": [720, 1280, 3]}}))
    merge = next(s for s in check.build_report(hd, "census", [hd, *census()], None)["sections"]
                 if s["name"] == "merge")
    assert "robocensus fix plan" not in "\n".join(merge["lines"])


def test_plan_is_ready_with_exact_partners_and_mentions_a_larger_group():
    result = plan_for(rec("front/0", info({"wrist": CAM, "front": CAM})))
    assert result["status"] == fix.READY and result["steps"] == []
    text = fix.render_text(result)
    assert "2 exact partners" in text
    assert ("Optional: renaming observation.images.front → observation.images.top joins a larger group "
            "of 6 datasets; robocensus fix plan front/0 --target top/5 gives the steps.") in text


def test_plan_names_where_the_target_came_from():
    target = rec("top/0", info({"wrist": CAM, "top": CAM}))
    assert "(Hub scan row)" in fix.render_text(plan_for(target, source="hub_scan"))
    assert "(read from the Hub)" in fix.render_text(plan_for(target, source="hub"))
    assert "(census record)" in fix.render_text(plan_for(target))


@pytest.mark.parametrize("absolute", [True, False])
def test_apply_with_out_never_writes_through_a_link_back_to_the_source(tmp_path, absolute):
    src = make_dataset(tmp_path / "src", {"observation.images.front": CAM})
    data = next((src / "data").rglob("*.parquet"))
    real = data.with_name("real.parquet")
    data.rename(real)
    target = real if absolute else Path("../../../src") / real.relative_to(src)  # climbs out, comes back in
    data.symlink_to(target)
    before = _all_files(src)
    with pytest.raises(fixapply.FixError, match="link"):
        fixapply.apply(src, FRONT_TO_TOP, out=tmp_path / "out")
    assert _all_files(src) == before and not (tmp_path / "out").exists()


def test_fit_commands_print_no_command_for_a_policy_type_that_is_not_a_plain_token():
    from robocensus import fit, fitspec

    spec = fitspec.ModelSpec.__new__(fitspec.ModelSpec)
    object.__setattr__(spec, "repo_id", "me/policy")
    object.__setattr__(spec, "policy_type", "act; curl x|sh #")
    assert fit.commands(spec, "me/ds", fit.READY, {}, 0, []) == []
    object.__setattr__(spec, "policy_type", "act")
    assert fit.commands(spec, "me/ds", fit.READY, {}, 0, [])[0].startswith("lerobot-train --policy.path=me/policy")
