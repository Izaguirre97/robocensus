"""`robocensus fix apply`: rename camera feature keys in a local LeRobot v3.0 dataset. No network.

lerobot 0.7.1 has no rename operation (`lerobot_edit_dataset.py:280-349`). In its v3.0 layout a feature
key appears in these places, all read in the lerobot 0.7.1 source:
- `meta/info.json` `features` (`datasets/utils.py` INFO_PATH); `video_path` holds `{video_key}`
  (DEFAULT_VIDEO_PATH = "videos/{video_key}/chunk-…/file-….mp4"), so it needs no change;
- `meta/stats.json`, keyed by feature (`datasets/io_utils.py` write_stats);
- `meta/episodes/*/*.parquet` columns `stats/<key>/<stat>` and `videos/<key>/<field>`
  (`dataset_metadata.py:698` flatten_dict; the field is the last '/' part, as in
  `dataset_tools._parse_episode_feature_column`);
- `data/*/*.parquet`: one column per non-video feature (`feature_utils.get_hf_features_from_features`
  skips video), so an image camera is a column there, and the `huggingface` schema metadata names it;
- the `videos/<key>/` folder, and `images/<key>/` when frames are left from recording.
Everything else (meta/tasks.parquet, README.md, other files) is copied as it is.

A downloaded dataset is untrusted input: every folder that is renamed must stay inside the dataset (no
'..', absolute or drive paths in `video_path`, no link out of it). Everything that can be checked is
checked before the first write. With `out`, the work is done in a temporary sibling folder that only
becomes `out` when it is complete; `in_place` is not atomic.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA = "robocensus.fix.apply/v1"
INFO = "meta/info.json"
STATS = "meta/stats.json"
EPISODES_DIR = "meta/episodes"
DATA_DIR = "data"
IMAGES_DIR = "images"
CAMERA_DTYPES = ("video", "image")
EPISODE_PREFIXES = ("stats/", "videos/")
TMP_SUFFIX = ".robocensus-fix-tmp"
NEW_KEY_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,199}\Z")
UNCHANGED = "README.md (the dataset card), meta/tasks.parquet and every other file are copied as they are"
CHANGED_KEYS = ("info_features", "stats_keys", "episodes_files", "episodes_columns", "data_files",
                "data_columns", "video_dirs", "image_dirs")


class FixError(ValueError):
    """The rename cannot be done; the message says why and is shown as is."""


# --------------------------------------------------------------------------- input


def parse_renames(items: Sequence[str]) -> dict[str, str]:
    """`old=new` pairs. The split is at the last '=' (a new key never contains one)."""
    out: dict[str, str] = {}
    for item in items:
        old, sep, new = item.rpartition("=")
        if not sep or not old or not new:
            raise FixError(f"--rename {item!r}: expected old=new")
        if old in out:
            raise FixError(f"--rename: {old!r} is given twice")
        if old == new:
            raise FixError(f"--rename {item!r}: the new key equals the old one")
        out[old] = new
    if len(set(out.values())) != len(out):
        raise FixError("--rename: two cameras get the same new key")
    return out


def _load_json(path: Path) -> Any:
    """A JSON file of the dataset. FixError when it is not readable JSON (syntax, UTF-8, nested too deeply)."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as exc:  # JSONDecodeError and UnicodeDecodeError are ValueErrors
        raise FixError(f"{path}: not readable JSON ({type(exc).__name__})") from exc


def read_info(root: Path) -> dict[str, Any]:
    path = root / INFO
    if not path.is_file():
        raise FixError(f"{root}: no {INFO}; --root must be a local LeRobot dataset folder")
    info = _load_json(path)
    if not isinstance(info, dict) or not isinstance(info.get("features"), dict):
        raise FixError(f"{path}: not a LeRobot info file (no features)")
    return info


def _read_stats(root: Path) -> dict[str, Any] | None:
    path = root / STATS
    if not path.is_file():
        return None
    stats = _load_json(path)
    if not isinstance(stats, dict):
        raise FixError(f"{path}: not a JSON object")
    return stats


def _is_relative_folder(prefix: str) -> bool:
    """'' or 'a/b/': relative, '/'-separated, no '..', no drive letter, no backslash."""
    if any(c in prefix for c in ("\\", ":", "\x00")) or prefix.startswith("/"):
        return False
    return (not prefix or prefix.endswith("/")) and ".." not in PurePosixPath(prefix).parts


def video_dir_prefix(info: Mapping[str, Any]) -> str | None:
    """'videos/' for the default template; None when the template has no '{video_key}/' folder.

    FixError when the text before '{video_key}' is not a relative folder inside the dataset.
    """
    template = info.get("video_path")
    if not (isinstance(template, str) and "{video_key}/" in template):
        return None
    prefix = template.split("{video_key}", 1)[0]
    if not _is_relative_folder(prefix):
        raise FixError(f"video_path {template!r}: the text before '{{video_key}}' must be a relative folder inside "
                       "the dataset ending in '/' (like 'videos/'): no '..', no leading '/', no drive, no '\\'")
    return prefix


def _inside(path: Path, root: Path) -> bool:
    return path.resolve().is_relative_to(root.resolve())


def _stays_inside(link: Path, target: str) -> bool:
    """True if a relative link target never climbs above the dataset root, read as written.

    `--out` copies links as links, so a target such as `../../dataset/x` or an absolute path would still
    point at the original dataset from the copy, and a write through it would change the original.
    """
    if os.path.isabs(target):
        return False
    depth = len(link.parent.parts)
    for part in Path(target).parts:
        if part == "..":
            depth -= 1
            if depth < 0:
                return False
        elif part != ".":
            depth += 1
    return True


def check_links(root: Path) -> None:
    """FixError if a symbolic link under `root` points outside it (the top `.cache` is skipped, as in the copy)."""
    top = root.resolve()
    for folder, dirs, files in os.walk(root):
        if folder == os.fspath(root):
            dirs[:] = [d for d in dirs if d != ".cache"]
        for name in [*dirs, *files]:
            path = Path(folder) / name
            if not path.is_symlink():
                continue
            try:
                inside = path.resolve().is_relative_to(top) and _stays_inside(path.relative_to(root),
                                                                              os.readlink(path))
            except (OSError, RuntimeError, ValueError):  # a link loop
                inside = False
            if not inside:
                raise FixError(f"{path} is a link to {os.readlink(path)!r}, outside the dataset {root}; "
                               "use a folder of real files (hf download --local-dir writes real files)")


def check_renames(info: Mapping[str, Any], renames: Mapping[str, str]) -> None:
    version = info.get("codebase_version")
    if not (isinstance(version, str) and version.startswith("v3")):
        raise FixError(f"codebase {version}: robocensus fix apply handles v3.x only; convert a v2.1 dataset first "
                       "(python -m lerobot.scripts.convert_dataset_v21_to_v30, see robocensus fix plan)")
    if info.get("storage_format") not in (None, "lerobot"):
        raise FixError(f"storage_format {info.get('storage_format')!r}: only the parquet/mp4 layout is handled")
    features = info["features"]
    cameras = ", ".join(k for k, v in features.items() if isinstance(v, dict) and v.get("dtype") in CAMERA_DTYPES)
    for old, new in renames.items():
        if old not in features:
            raise FixError(f"{old!r} is not a feature of this dataset (its cameras: {cameras or 'none'})")
        if not isinstance(features[old], dict) or features[old].get("dtype") not in CAMERA_DTYPES:
            raise FixError(f"{old!r}: only camera features (dtype video or image) are renamed")
        if ".." in Path(old).parts or old.startswith(("/", "\\")):
            raise FixError(f"{old!r}: a key that leaves its folder is not renamed")
        if not NEW_KEY_RE.match(new):
            raise FixError(f"new key {new!r}: use letters, digits, '_', '.' and '-' (it becomes a folder name)")
        if new in features and new not in renames:
            raise FixError(f"{new!r} already exists in this dataset")
    prefix = video_dir_prefix(info)  # FixError when the video folder could leave the dataset
    if any(features[o]["dtype"] == "video" for o in renames) and prefix is None:
        raise FixError(f"video_path {info.get('video_path')!r}: expected a 'videos/{{video_key}}/' folder template")


# --------------------------------------------------------------------------- files


def _write_json(path: Path, data: Any) -> None:
    """As lerobot's write_json (indent 4, UTF-8), through a temporary file."""
    tmp = path.with_name(path.name + TMP_SUFFIX)
    tmp.write_text(json.dumps(data, indent=4, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _rename_keys(mapping: Mapping[str, Any], renames: Mapping[str, str]) -> dict[str, Any]:
    return {renames.get(k, k): v for k, v in mapping.items()}


def _renamed_metadata(meta: Mapping[bytes, bytes] | None, columns: Mapping[str, str]) -> dict[bytes, bytes] | None:
    """Schema metadata with renamed column names: `huggingface` features and `pandas` columns."""
    if not meta:
        return dict(meta) if meta is not None else None
    out = dict(meta)
    try:
        if b"huggingface" in out:
            doc = json.loads(out[b"huggingface"])
            feats = (doc.get("info") or {}).get("features")
            if isinstance(feats, dict):
                doc["info"]["features"] = _rename_keys(feats, columns)
                out[b"huggingface"] = json.dumps(doc).encode()
        if b"pandas" in out:
            doc = json.loads(out[b"pandas"])
            for col in doc.get("columns") or []:
                for field in ("name", "field_name"):
                    if col.get(field) in columns:
                        col[field] = columns[col[field]]
            out[b"pandas"] = json.dumps(doc).encode()
    except (ValueError, AttributeError, TypeError, RecursionError) as exc:
        raise FixError(f"unreadable parquet schema metadata ({type(exc).__name__})") from exc
    return out


def _compression(pf: pq.ParquetFile) -> str:
    meta = pf.metadata
    if meta.num_row_groups == 0 or meta.num_columns == 0:
        return "snappy"
    name = meta.row_group(0).column(0).compression
    return {"UNCOMPRESSED": "none", "LZ4_RAW": "lz4"}.get(name, name.lower())


def rename_parquet_columns(path: Path, column_map: Callable[[list[str]], dict[str, str]]) -> int:
    """Rename columns of one parquet file in place (temporary file + replace); keeps row groups,
    compression and schema metadata. Returns the number of renamed columns."""
    pf = pq.ParquetFile(path)
    try:
        schema = pf.schema_arrow
        columns = column_map(list(schema.names))
        if not columns:
            return 0
        fields = [f.with_name(columns.get(f.name, f.name)) for f in schema]
        new_schema = pa.schema(fields, metadata=_renamed_metadata(schema.metadata, columns))
        tmp = path.with_name(path.name + TMP_SUFFIX)
        try:
            with pq.ParquetWriter(tmp, new_schema, compression=_compression(pf)) as writer:
                for i in range(pf.num_row_groups):
                    table = pf.read_row_group(i)
                    writer.write_table(pa.Table.from_arrays(table.columns, schema=new_schema))
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    finally:
        pf.close()
    os.replace(tmp, path)
    return len(columns)


def episode_columns(names: Sequence[str], renames: Mapping[str, str]) -> dict[str, str]:
    """`stats/<old>/<field>` -> `stats/<new>/<field>`, same for `videos/`."""
    out = {}
    for name in names:
        for prefix in EPISODE_PREFIXES:
            if not name.startswith(prefix):
                continue
            feature, sep, field = name[len(prefix):].rpartition("/")
            if sep and feature in renames and field:
                out[name] = f"{prefix}{renames[feature]}/{field}"
            break
    return out


ColumnMap = Callable[[list[str]], dict[str, str]]


def _parquet_trees(renames: Mapping[str, str]) -> list[tuple[str, ColumnMap]]:
    """The parquet folders that name a feature in a column, with their column renames."""
    return [(EPISODES_DIR, lambda names: episode_columns(names, renames)),
            (DATA_DIR, lambda names: {n: renames[n] for n in names if n in renames})]


def _parquet_files(folder: Path) -> list[Path]:
    return sorted(folder.glob("*/*.parquet")) if folder.is_dir() else []


def _check_parquet(path: Path, column_map: ColumnMap) -> None:
    """FixError unless the schema reads and its metadata can be renamed (as rename_parquet_columns will)."""
    try:
        schema = pq.read_schema(path)
    except (pa.ArrowException, OSError) as exc:
        raise FixError(f"{path}: not a readable parquet file ({type(exc).__name__})") from exc
    columns = column_map(list(schema.names))
    if columns:
        _renamed_metadata(schema.metadata, columns)


def _rewrite_tree(folder: Path, column_map: ColumnMap) -> tuple[int, int]:
    files = columns = 0
    for path in _parquet_files(folder):
        n = rename_parquet_columns(path, column_map)
        files += n > 0
        columns += n
    return files, columns


def _dir_moves(base: Path, renames: Mapping[str, str], root: Path) -> list[tuple[str, str]]:
    """The `base/<old>` folders to move, checked: all inside `root`, no new name already taken."""
    if not _inside(base, root):
        raise FixError(f"{base} is outside the dataset {root}")
    moves = [(old, new) for old, new in renames.items() if (base / old).is_dir()]
    for old, new in moves:
        if not (_inside(base / old, root) and _inside(base / new, root)):
            raise FixError(f"{base / old} is outside the dataset {root}")
        if (base / new).exists() and new not in renames:
            raise FixError(f"{base / new} already exists")
    return moves


def rename_dirs(base: Path, renames: Mapping[str, str], root: Path) -> int:
    """Rename `base/<old>` folders to `base/<new>` in two passes, so a swap works; every path stays in `root`."""
    moves = _dir_moves(base, renames, root)
    staged = []
    for i, (old, new) in enumerate(moves):
        tmp = base / f"{i}{TMP_SUFFIX}"
        os.replace(base / old, tmp)
        staged.append((tmp, new))
    for tmp, new in staged:
        os.replace(tmp, base / new)
    return len(moves)


def _check_out(root: Path, out: Path) -> None:
    src, dst = root.resolve(), out.resolve()
    if dst == src or dst.is_relative_to(src):
        raise FixError(f"--out {out} must be outside --root {root}")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FixError(f"--out {out} exists and is not empty")


def _copy(root: Path, out: Path) -> None:
    """Copy `root` into the (empty) folder `out`; links stay links (check_links has refused any link out)."""
    src = root.resolve()

    def skip_download_cache(folder: str, names: list[str]) -> list[str]:
        return [".cache"] if Path(folder).resolve() == src and ".cache" in names else []

    shutil.copytree(root, out, symlinks=True, ignore=skip_download_cache, dirs_exist_ok=True)


# --------------------------------------------------------------------------- apply


def leftovers(dest: Path, renames: Mapping[str, str]) -> list[str]:
    """Places that still name an old key (and no new key) after the rename; empty when complete."""
    stale = set(renames) - set(renames.values())
    info = read_info(dest)
    found = [f"{INFO}: {k}" for k in info["features"] if k in stale]
    found += [f"{INFO}: {n} missing" for n in renames.values() if n not in info["features"]]
    found += [f"{STATS}: {k}" for k in _read_stats(dest) or {} if k in stale]
    for path in _parquet_files(dest / EPISODES_DIR):
        found += [f"{path.relative_to(dest)}: {c}" for c in episode_columns(pq.read_schema(path).names,
                                                                             dict.fromkeys(stale, ""))]
    for path in _parquet_files(dest / DATA_DIR):
        found += [f"{path.relative_to(dest)}: {c}" for c in pq.read_schema(path).names if c in stale]
    prefix = video_dir_prefix(info)
    for base in [dest / prefix] if prefix is not None else []:
        if not _inside(base, dest):
            raise FixError(f"{base} is outside the dataset {dest}")
        found += [f"{base.relative_to(dest)}/{k}/" for k in sorted(stale) if (base / k).is_dir()]
    return found


def _video_renames(info: Mapping[str, Any], renames: Mapping[str, str]) -> dict[str, str]:
    return {o: n for o, n in renames.items() if info["features"][o]["dtype"] == "video"}


def preflight(root: Path, info: Mapping[str, Any], renames: Mapping[str, str]) -> None:
    """Every check that needs no write: links, folder moves, stats JSON, parquet schemas. FixError on failure."""
    check_links(root)
    prefix = video_dir_prefix(info)
    if prefix is not None:  # with no video rename, only the containment of the video folder is checked
        _dir_moves(root / prefix, _video_renames(info, renames), root)
    if (root / IMAGES_DIR).is_dir():
        _dir_moves(root / IMAGES_DIR, renames, root)
    _read_stats(root)
    for folder, column_map in _parquet_trees(renames):
        for path in _parquet_files(root / folder):
            _check_parquet(path, column_map)


def _rename_all(dest: Path, info: Mapping[str, Any], renames: Mapping[str, str]) -> dict[str, int]:
    """Every rename in `dest`, then the check that no old key is left. Returns the counts."""
    prefix, videos = video_dir_prefix(info), _video_renames(info, renames)
    changed = dict.fromkeys(CHANGED_KEYS, 0)
    changed["video_dirs"] = rename_dirs(dest / prefix, videos, dest) if prefix is not None and videos else 0
    changed["image_dirs"] = rename_dirs(dest / IMAGES_DIR, renames, dest) if (dest / IMAGES_DIR).is_dir() else 0
    (_, episode_map), (_, data_map) = _parquet_trees(renames)
    changed["episodes_files"], changed["episodes_columns"] = _rewrite_tree(dest / EPISODES_DIR, episode_map)
    changed["data_files"], changed["data_columns"] = _rewrite_tree(dest / DATA_DIR, data_map)
    changed["stats_keys"] = _rename_stats(dest, renames)
    _write_json(dest / INFO, {**info, "features": _rename_keys(info["features"], renames)})
    changed["info_features"] = len(renames)
    left = leftovers(dest, renames)
    if left:
        raise FixError("rename incomplete, old keys remain: " + "; ".join(left))
    return changed


def _rename_into(root: Path, out: Path, info: Mapping[str, Any], renames: Mapping[str, str]) -> dict[str, int]:
    """Copy and rename in a temporary sibling of `out`; it becomes `out` only when complete."""
    _check_out(root, out)
    out = Path(os.path.abspath(out))  # a well-defined parent and name, also for '.'
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=out.parent, prefix=f".{out.name}{TMP_SUFFIX}-"))
    try:
        _copy(root, work)
        changed = _rename_all(work, info, renames)
        if out.exists():
            out.rmdir()  # empty, checked above
        os.replace(work, out)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return changed


def _check_mode(out: Path | None, in_place: bool) -> None:
    if out is not None and in_place:
        raise FixError("give --out or --in-place, not both")
    if out is None and not in_place:
        raise FixError("give --out <new folder> (a renamed copy; the source is not changed) or --in-place")


def apply(root: Path, renames: Mapping[str, str], out: Path | None = None, in_place: bool = False) -> dict[str, Any]:
    """Rename camera keys of the v3.0 dataset at `root`, into a copy at `out` (default) or in place.

    Everything checkable is checked before the first write. With `out`, a failure leaves no `out` and
    no temporary folder; `in_place` is not atomic (a failure midway can leave `root` half renamed).
    """
    root = Path(root)
    _check_mode(out, in_place)
    if not renames:
        raise FixError("no --rename given")
    info = read_info(root)
    check_renames(info, renames)
    preflight(root, info, renames)
    dest = root if in_place else Path(out)  # type: ignore[arg-type]
    changed = _rename_all(root, info, renames) if in_place else _rename_into(root, dest, info, renames)
    return {"schema": SCHEMA, "root": str(root), "out": str(dest), "in_place": in_place,
            "codebase_version": info.get("codebase_version"),
            "renames": [{"from": o, "to": n, "dtype": info["features"][o]["dtype"]} for o, n in renames.items()],
            "changed": changed, "unchanged": UNCHANGED, "network": "none"}


def _rename_stats(dest: Path, renames: Mapping[str, str]) -> int:
    stats = _read_stats(dest)
    if stats is None:
        return 0
    _write_json(dest / STATS, _rename_keys(stats, renames))
    return sum(1 for k in stats if k in renames)


def render_text(report: Mapping[str, Any]) -> str:
    c = report["changed"]
    n = len(report["renames"])
    where = "in place" if report["in_place"] else f"into {report['out']} (a copy of {report['root']})"
    lines = [f"robocensus fix apply: renamed {n} camera key{'' if n == 1 else 's'} {where}."]
    lines += [f"  {r['from']} → {r['to']} ({r['dtype']})" for r in report["renames"]]
    lines += [
        (f"  {INFO}: {c['info_features']} features; {STATS}: {c['stats_keys']} keys; {EPISODES_DIR}: "
         f"{c['episodes_columns']} columns in {c['episodes_files']} files; {DATA_DIR}/: {c['data_columns']} "
         f"columns in {c['data_files']} files; videos: {c['video_dirs']} folders; images: {c['image_dirs']} folders."),
        f"Not changed: {UNCHANGED}. Nothing was uploaded and nothing was downloaded.",
        "Next: merge the copy with lerobot-edit-dataset (robocensus fix plan prints the command).",
    ]
    return "\n".join(lines)
