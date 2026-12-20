"""Pure census tools for coding agents: no MCP SDK, no exceptions.

Each function takes plain JSON arguments and returns a JSON-ready dict, or {"error": "..."} on bad input
or missing data. `robocensus.mcp_server` wraps these functions as MCP tools. Dataset text fields (tasks, etc.)
are third-party text from dataset cards; tool output says so and drops the long card excerpt.
"""
from __future__ import annotations

import functools
import json
import logging
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from robocensus import ask as ask_mod
from robocensus import diff as diff_mod
from robocensus import drift as drift_mod
from robocensus import dupes, fit, fix, harvest, mix, modelquery, partners, robot

DEFAULT_DATA_DIR = Path("data")
RECORDS_FILE = "census.jsonl"
STATE_FILE = "state.json"
LISTING_FILE = "datasets.jsonl"
PARITY_FILE = "merge_key_parity.json"
LOADABLE_FILE = "loadable.json"
DUPLICATES_FILE = "duplicates.json"
CONVERSION_FILE = "conversion.json"
HUB_FACTS_FILE = Path("hub") / "hub-facts.jsonl.gz"
MIN_TOP = 1
MAX_TOP = 50
DEFAULT_TOP = 10
DEFAULT_USER = "YOUR_HF_USER"
DEFAULT_NAME = "mix"
MAX_EXCLUDED = 20
MAX_TEXT = 2000
EXPECTED_ERRORS = (ValueError, TypeError, OSError, LookupError, partners.PartnersError, fix.PlanError,
                   drift_mod.DriftError)

log = logging.getLogger(__name__)


def _error(message: str) -> dict[str, Any]:
    return {"error": message}


def _message(exc: Exception) -> str:
    if isinstance(exc, KeyError):
        return f"{type(exc).__name__}: {exc}"
    if isinstance(exc, EXPECTED_ERRORS):
        return str(exc)
    return f"{type(exc).__name__}: {exc}"


def _never_raises(func: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            return func(*args, **kwargs)
        except Exception as exc:  # a tool must return an error dict, never raise to the agent
            if not isinstance(exc, EXPECTED_ERRORS):
                log.exception("unexpected error in %s", func.__name__)
            return _error(_message(exc))

    return wrapper


def _data_dir(data_dir: Path | str | None) -> Path:
    return Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR


def _stat_key(path: Path) -> tuple[str, int, int]:
    st = path.stat()
    return str(path), st.st_mtime_ns, st.st_size


@functools.lru_cache(maxsize=4)
def _records_cached(path_str: str, mtime_ns: int, size: int) -> tuple[dict[str, Any], ...]:
    del mtime_ns, size  # part of the cache key so an edited file is reloaded
    return tuple(mix.load_jsonl(Path(path_str)))


def _load_records(data_dir: Path) -> list[dict[str, Any]]:
    path = data_dir / RECORDS_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `robocensus index` first")
    return list(_records_cached(*_stat_key(path)))


@functools.lru_cache(maxsize=2)
def _hub_rows_cached(path_str: str, mtime_ns: int, size: int) -> tuple[dict[str, Any], ...]:
    del mtime_ns, size  # part of the cache key so a rebuilt scan is reloaded
    rows, _ = partners.with_hub_rows([], Path(path_str))
    return tuple(rows)


def _load_records_with_hub(data_dir: Path) -> list[dict[str, Any]]:
    """Census records plus the Hub-scan rows of datasets outside the census (census rows win)."""
    records = _load_records(data_dir)
    hub_path = data_dir / HUB_FACTS_FILE
    if not hub_path.is_file():
        return records
    known = {str(r.get("repo_id")).lower() for r in records}
    return records + [r for r in _hub_rows_cached(*_stat_key(hub_path)) if str(r["repo_id"]).lower() not in known]


def _listing_path(data_dir: Path) -> Path | None:
    plain = data_dir / LISTING_FILE
    if plain.exists():
        return plain
    packed = plain.with_name(plain.name + ".gz")
    return packed if packed.exists() else None


@functools.lru_cache(maxsize=4)
def _downloads_cached(base_str: str, resolved_str: str, mtime_ns: int, size: int) -> dict[str, int]:
    del resolved_str, mtime_ns, size  # part of the cache key so an edited file is reloaded
    return partners.load_downloads(base_str)


def _load_downloads(data_dir: Path) -> dict[str, int]:
    path = _listing_path(data_dir)
    if path is None:
        return {}
    return dict(_downloads_cached(str(data_dir / LISTING_FILE), *_stat_key(path)))


def _check_repo_id(repo_id: Any) -> str:
    if not isinstance(repo_id, str):
        raise TypeError(f"invalid repo id {repo_id!r}: expected owner/name")
    return partners.check_repo_id(repo_id.strip())


def _check_top(top: Any) -> int:
    if isinstance(top, bool) or not isinstance(top, int) or not MIN_TOP <= top <= MAX_TOP:
        raise ValueError(f"top must be an integer between {MIN_TOP} and {MAX_TOP}")
    return top


def _check_text(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{what} must be a non-empty string")
    if len(value) > MAX_TEXT:
        raise ValueError(f"{what} is too long (max {MAX_TEXT} characters)")
    return value.strip()


@_never_raises
def census_ask(question: str, top: int = DEFAULT_TOP, *, data_dir: Path | str | None = None) -> dict[str, Any]:
    """Ask the census in plain English (offline keyword parser) and return the ranked matches."""
    question = _check_text(question, "question")
    top = _check_top(top)
    rows = _load_records(_data_dir(data_dir))
    return ask_mod.ask(question, rows, None, top=top).to_json()


@_never_raises
def census_record(repo_id: str, *, data_dir: Path | str | None = None) -> dict[str, Any]:
    """Return the census record for one dataset (repo ids are matched case-insensitively)."""
    rid = _check_repo_id(repo_id)
    rows = _load_records(_data_dir(data_dir))
    for row in rows:
        if str(row.get("repo_id", "")).lower() == rid.lower():
            record = dict(row)
            record.pop("card_excerpt", None)  # long third-party card text, dropped from tool output
            return record
    raise LookupError(f"{rid}: not in the census ({len(rows):,} records)")


@_never_raises
def census_partners(repo_id: str, offline: bool = True, *, data_dir: Path | str | None = None,
                    user: str = DEFAULT_USER, name: str = DEFAULT_NAME) -> dict[str, Any]:
    """Datasets that lerobot could merge with `repo_id`, plus the merge + train recipe.

    With offline=True only committed files are read (the census and the Hub-wide scan rows);
    offline=False reads meta/info.json from the public Hub when the repo is in neither.
    """
    rid = _check_repo_id(repo_id)
    if not isinstance(offline, bool):
        raise TypeError("offline must be true or false")
    mix._check_name(user, "user")
    mix._check_name(name, "mix name")
    data = _data_dir(data_dir)
    records = _load_records_with_hub(data)
    by_id = {str(r.get("repo_id")): r for r in records}
    target, source = partners._resolve_target(rid, by_id, offline)
    result = partners.find_partners(target, records, downloads=_load_downloads(data),
                                    parity=partners._read_json_if_present(data / PARITY_FILE), source=source,
                                    identical=dupes.identical_map(partners._read_json_if_present(data / DUPLICATES_FILE)))
    return partners.add_recipe(result, target, by_id, user=user, name=name)


@_never_raises
def census_mix(robot_type: str, skill: str | None = None, user: str = DEFAULT_USER,
               name: str = DEFAULT_NAME, convert_v21: bool = False, *, data_dir: Path | str | None = None,
               max_excluded: int = MAX_EXCLUDED) -> dict[str, Any]:
    """Plan a same-robot training mix: included datasets, excluded ones with reasons, and the recipe.

    With `convert_v21`, codebase v2.1 datasets count as lerobot's official converter would leave
    them (data/conversion.json) and the recipe starts with their convert steps.

    `excluded` is capped at `max_excluded` entries; `excluded_total` and `excluded_by_reason` count all.
    """
    robot_type = _check_text(robot_type, "robot_type")
    skill = _check_text(skill, "skill") if skill is not None else None
    if not isinstance(convert_v21, bool):
        raise ValueError("convert_v21 must be a boolean")  # noqa: TRY004 (tool errors are ValueError)
    if isinstance(max_excluded, bool) or not isinstance(max_excluded, int) or max_excluded < 0:
        raise ValueError("max_excluded must be a non-negative integer")
    data = _data_dir(data_dir)
    records = _load_records(data)
    loadable_path = data / LOADABLE_FILE
    loadable = json.loads(loadable_path.read_text(encoding="utf-8")) if loadable_path.is_file() else None
    plan = mix.plan_mix(records, user=user, name=name, robot_type=robot_type, skill=skill, loadable=loadable,
                        duplicates=partners._read_json_if_present(data / DUPLICATES_FILE),
                        conversion=_conversion(data) if convert_v21 else None)
    excluded = plan["excluded"]
    return {
        **plan,
        "excluded": excluded[:max_excluded],
        "excluded_total": len(excluded),
        "excluded_by_reason": dict(sorted(Counter(str(e["reason"]) for e in excluded).items())),
        "excluded_truncated": len(excluded) > max_excluded,
    }


@_never_raises
def census_fix_plan(repo_id: str, target: str | None = None, offline: bool = True, *,
                    data_dir: Path | str | None = None) -> dict[str, Any]:
    """The steps that make `repo_id` merge-compatible with a group, or with `target`.

    Searches the census and the Hub-wide scan rows (the comparison of `robocensus check`): convert (codebase
    v2.1), the camera key renames, and the exact commands (`robocensus fix apply` on a local copy, then
    lerobot's merge). offline=False reads meta/info.json from the public Hub for a dataset in neither.
    With status "refused", `reasons` says why renames are not enough. Training utility is not measured.
    """
    rid = _check_repo_id(repo_id)
    tid = _check_repo_id(target) if target is not None else None
    if not isinstance(offline, bool):
        raise TypeError("offline must be true or false")
    data = _data_dir(data_dir)
    records = _load_records_with_hub(data)
    by_id = {str(r.get("repo_id")): r for r in records}
    record, source = partners._resolve_target(rid, by_id, offline, prog="census_fix_plan")
    conversion = partners._read_json_if_present(data / CONVERSION_FILE)
    return fix.plan(record, records, partner_id=tid, conversion=conversion, source=source)


@_never_raises
def census_robot(robot_type: str, *, data_dir: Path | str | None = None) -> dict[str, Any]:
    """Profile of one robot_type before you record: datasets, versions, merge groups with owners, the
    camera layout and fps to copy so a new dataset joins the largest group, licenses, labels.

    Offline, from the Hub-wide scan when present (its coverage is in `source`), else the census slice.
    Unknown robot names come back as an error with close matches. Training utility is not measured.
    """
    name = _check_text(robot_type, "robot_type")
    data = _data_dir(data_dir)
    rows, source = robot.load_rows(data)
    resolved, suggestions = robot.resolve_robot(name, rows)
    if resolved is None:
        hint = f"; did you mean: {', '.join(suggestions)}" if suggestions else ""
        raise LookupError(f"no dataset declares robot_type {name!r}{hint}")
    labeled_path = data / RECORDS_FILE
    labeled = harvest.read_jsonl(labeled_path) if labeled_path.is_file() else []
    return robot.profile(rows, resolved, labeled, source)


@_never_raises
def census_diff(a: str, b: str, *, data_dir: Path | str | None = None) -> dict[str, Any]:
    """Can datasets `a` and `b` be merged by lerobot 0.7.1? Verdict MERGEABLE, FIXABLE (with the steps:
    convert v2.1, camera renames) or BLOCKED (robot_type, fps, dims), with every difference listed.

    Offline: both datasets must be in the census or the Hub-wide scan. Nothing is downloaded or run.
    """
    ids = [_check_repo_id(x) for x in (a, b)]
    index = diff_mod._index(_data_dir(data_dir))
    left, right = (diff_mod.lookup(x, index, offline=True) for x in ids)
    return diff_mod.diff(left, right)


@_never_raises
def census_drift(dataset: str, from_rev: str | None = None, to_rev: str | None = None,
                 vs: str | None = None) -> dict[str, Any]:
    """Did a dataset change between two Hub revisions (default: its v2.1 tag vs main), or does it differ
    from another copy (`vs`)? Compares only meta/info.json and the stats files: verdict same,
    format_only, data_changed, calibration_changed (one linear map per joint, "consistent with a
    recalibration", never a claim that one happened) or incomparable.

    Reads the Hub (a few small files, anonymous). Training utility is not measured.
    """
    rid = _check_repo_id(dataset)
    other = _check_repo_id(vs) if vs is not None else None
    with harvest.make_client() as client:
        return drift_mod.compare(harvest.Hub(client), rid, from_rev=from_rev, to_rev=to_rev, vs=other)


def _conversion(data: Path) -> dict[str, Any]:
    conv = partners._read_json_if_present(data / CONVERSION_FILE)
    if conv is None:
        raise ValueError(f"{CONVERSION_FILE} not found in the data directory; run `robocensus conversion` first")
    return conv


def _dig(mapping: Any, *keys: str) -> Any:
    value = mapping
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


@_never_raises
def census_state(*, state_path: Path | str | None = None,
                 data_dir: Path | str | None = None) -> dict[str, Any]:
    """Headline numbers of the census from data/state.json."""
    path = Path(state_path) if state_path is not None else _data_dir(data_dir) / STATE_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run `robocensus state` first")
    state = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(state, dict):
        raise TypeError(f"{path} is not a JSON object")
    return {
        "harvested_at": _dig(state, "generated_from", "harvested_at"),
        "listed": _dig(state, "listing", "listed"),
        "harvested": state.get("harvested"),
        "hub_estimate": state.get("hub_estimate"),
        "same_robot_pairs_differ": _dig(state, "camera_naming", "same_robot_pairs_differ"),
        "with_merge_partner": _dig(state, "merge", "with_merge_partner"),
        "all_tasks_uninformative": _dig(state, "tasks", "all_tasks_uninformative"),
    }


def _one_target(dataset: Any, robot_type: Any) -> tuple[str | None, str | None]:
    if (dataset is None) == (robot_type is None):
        raise ValueError("give exactly one of dataset or robot_type")
    if dataset is not None:
        return _check_repo_id(dataset), None
    return None, _check_text(robot_type, "robot_type")


@_never_raises
def census_fit(model: str, dataset: str | None = None, robot_type: str | None = None, offline: bool = True, *,
               data_dir: Path | str | None = None) -> dict[str, Any]:
    """Does checkpoint `model` fit `dataset` (or the most common setup of `robot_type`)? Interface only.

    Verdict ready, ready_with_renames (with the exact --rename_map), fine_tune_only or incompatible, each
    reason with a fix where one exists. offline=True reads only the committed scans; offline=False reads
    config.json, train_config.json and meta/info.json from the public Hub when a repo is not in them.
    """
    model = _check_repo_id(model)
    ds, robot = _one_target(dataset, robot_type)
    if not isinstance(offline, bool):
        raise TypeError("offline must be true or false")
    return fit.run_fit(model, dataset_id=ds, robot_type=robot, data_dir=_data_dir(data_dir), offline=offline)


@_never_raises
def census_models_for(dataset: str | None = None, robot_type: str | None = None, top: int = DEFAULT_TOP, *,
                      data_dir: Path | str | None = None, offline: bool = True) -> dict[str, Any]:
    """Checkpoints in the model scan whose interface fits `dataset` (or `robot_type`), ranked by verdict,
    then training link (train_config.json, then model card; this dataset, then a merge partner), then
    downloads; plus the models trained on the dataset. Policy performance is not measured."""
    ds, robot = _one_target(dataset, robot_type)
    return modelquery.models_for(ds, robot_type=robot, data_dir=_data_dir(data_dir), offline=offline,
                                 top=_check_top(top))
