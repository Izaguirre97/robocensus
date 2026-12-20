"""Model and dataset metadata for `robocensus fit`, `robocensus models-for` and `robocensus lineage`.

A model row follows `robocensus.models/1` (written by `robocensus models scan` to data/hub/models.jsonl.gz). A
dataset row is a Hub row (data/hub/hub-facts.jsonl.gz), a census fact (data/facts.jsonl) or the dataset's
meta/info.json read live. Live reads use the public Hub with no token; each JSON file is capped at 1 MiB.
Metadata only: no weights, no data files, no video.
"""
from __future__ import annotations

import functools
import gzip
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from robocensus import harvest

MODELS_SCHEMA = "robocensus.models/1"
MODELS_PATH = Path("hub") / "models.jsonl.gz"
HUB_FACTS_PATH = Path("hub") / "hub-facts.jsonl.gz"
MAX_JSON_BYTES = 1024 * 1024
LEROBOT_VERSION = "0.7.1"
# `--policy <name>` shortcut: the base checkpoint lerobot's docs fine-tune from.
BASES = {"smolvla": "lerobot/smolvla_base", "pi05": "lerobot/pi05_base", "pi0": "lerobot/pi0_base"}
# Hub file listing read on 2026-12-20: a `*normalizer_processor.safetensors` file ships normalization stats.
BASE_STATS = {"lerobot/smolvla_base": True, "lerobot/pi0_base": False, "lerobot/pi05_base": False}
STATS_FILE = re.compile(r"normalizer_processor\.safetensors$")
_HUB_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}\Z")
_SHA = re.compile(r"[0-9a-f]{40}")


class FitError(ValueError):
    """A model or dataset could not be read or is not a LeRobot one; the message says why."""


@dataclass(frozen=True)
class Family:
    """What a policy type adapts at fine-tune in lerobot 0.7.1 (defaults; a live config.json overrides)."""

    max_state_dim: int | None
    max_action_dim: int | None
    rescales: bool       # images are resized, so a camera resolution difference does not block
    missing: str | None  # a missing camera is SKIPPED (masked image only with empty_cameras) or MASKED
    source: str


SKIPPED, MASKED = "skipped", "masked"
FAMILIES: dict[str, Family] = {
    "smolvla": Family(32, 32, True, SKIPPED,
                      "policies/smolvla/configuration_smolvla.py:41-49,124-133; modeling_smolvla.py:385-430"),
    "pi0": Family(32, 32, True, MASKED, "policies/pi0/configuration_pi0.py:42-70,127-152; modeling_pi0.py:1009,1053"),
    "pi05": Family(32, 32, True, MASKED,
                   "policies/pi05/configuration_pi05.py:57-98,155-181; modeling_pi05.py:1370,1427"),
    "pi0_fast": Family(32, 32, True, MASKED, "policies/pi0_fast/modeling_pi0_fast.py:1006,1051"),
    "groot": Family(132, 132, True, None, "policies/groot/configuration_groot.py"),
}
LANGUAGE_POLICIES = frozenset({"smolvla", "pi0", "pi05", "pi0_fast", "groot", "xvla"})
RESIZE_KEYS = ("resize_imgs_with_padding", "image_resolution", "resize_shape", "image_size")


@dataclass(frozen=True)
class ModelSpec:
    repo_id: str
    policy_type: str | None
    cameras: dict[str, tuple[int, int, int]]  # key -> (height, width, channels)
    state_key: str | None
    state_dim: int | None
    action_dim: int | None
    env_keys: tuple[str, ...]                 # ENV inputs, e.g. observation.environment_state
    max_state_dim: int | None
    max_action_dim: int | None
    rescales: bool
    missing_cameras: str | None  # SKIPPED, MASKED or None (a missing camera blocks)
    is_base: bool
    trained_on: tuple[str, ...]  # train_config.json dataset.repo_id (strong link)
    declares: tuple[str, ...]    # model card `datasets` (weak link)
    ships_stats: bool | None
    quantiles: bool
    chunk: int | None


# --------------------------------------------------------------------------- small validators


def _pos_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _str_list(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return ()
    return tuple(v.strip() for v in value if isinstance(v, str) and _HUB_ID.match(v.strip()))


def hub_id(value: Any) -> str | None:
    """`owner/name` when the value names a Hub repo; None for local paths, URLs or junk."""
    if isinstance(value, list):
        value = next((v for v in value if isinstance(v, str)), None)
    if not isinstance(value, str):
        return None
    text = value.strip().removeprefix("hf://")
    return text if _HUB_ID.match(text) and not text.startswith((".", "/")) else None


def find_row(rows: Sequence[Mapping[str, Any]], repo_id: str) -> dict[str, Any] | None:
    """Hub repo ids are case-insensitive: "Me/T" is the row "me/t"."""
    low = repo_id.lower()
    return next((dict(r) for r in rows if str(r.get("repo_id", "")).lower() == low), None)


# --------------------------------------------------------------------------- spec from a model row


def _feature_shape(feature: Any, key: str) -> tuple[str, list[int]]:
    if not isinstance(feature, Mapping):
        raise FitError(f"feature {key!r} is not an object")
    kind = str(feature.get("type", "")).upper()
    shape = feature.get("shape")
    if not (isinstance(shape, list) and shape and all(_pos_int(v) for v in shape)):
        raise FitError(f"feature {key!r} has no valid shape: {shape!r}")
    return kind, [int(v) for v in shape]


def _inputs(row: Mapping[str, Any]) -> tuple[dict[str, tuple[int, int, int]], str | None, int | None, tuple]:
    inputs = row.get("input_features")
    if not isinstance(inputs, Mapping) or not inputs:
        raise FitError(f"{row.get('repo_id')}: config.json has no input_features")
    cameras: dict[str, tuple[int, int, int]] = {}
    state_key, state_dim, env = None, None, []
    for key, feature in inputs.items():
        kind, shape = _feature_shape(feature, str(key))
        if kind == "VISUAL":
            if len(shape) != 3:
                raise FitError(f"visual feature {key!r} must be [channels, height, width], got {shape}")
            cameras[str(key)] = (shape[1], shape[2], shape[0])  # config [c, h, w] -> dataset [h, w, c]
        elif kind == "STATE" and (state_key is None or key == "observation.state"):
            state_key, state_dim = str(key), shape[0]
        elif kind == "ENV":
            env.append(str(key))
    return cameras, state_key, state_dim, tuple(sorted(env))


def _action_dim(row: Mapping[str, Any]) -> int | None:
    outputs = row.get("output_features")
    if not isinstance(outputs, Mapping) or not outputs:
        raise FitError(f"{row.get('repo_id')}: config.json has no output_features")
    key = "action" if "action" in outputs else next(
        (k for k, f in outputs.items() if isinstance(f, Mapping) and str(f.get("type", "")).upper() == "ACTION"),
        None)
    if key is None:
        raise FitError(f"{row.get('repo_id')}: config.json has no ACTION output")
    return _feature_shape(outputs[key], str(key))[1][0]


def is_base(row: Mapping[str, Any]) -> bool:
    """A generalist checkpoint meant to be fine-tuned: a known padding family, named `*_base`, or with no
    training dataset, no card datasets and no parent checkpoint."""
    if str(row.get("policy_type") or "") not in FAMILIES:
        return False
    name = str(row.get("repo_id", "")).rsplit("/", 1)[-1].lower()
    if name.endswith(("_base", "-base")):
        return True
    return not (_str_list(row.get("train_dataset")) or _str_list(row.get("card_datasets"))
                or hub_id(row.get("pretrained_path")))


def _quantiles(row: Mapping[str, Any]) -> bool:
    mapping = row.get("normalization_mapping")
    if isinstance(mapping, Mapping):
        return any(str(mapping.get(k, "")).upper() == "QUANTILES" for k in ("STATE", "ACTION"))
    return row.get("policy_type") == "pi05"  # pi05 default (configuration_pi05.py:92-98)


def spec_from_row(row: Mapping[str, Any], extras: Mapping[str, Any] | None = None) -> ModelSpec:
    """ModelSpec from a models/1 row; `extras` (from a live config.json) override the family defaults."""
    extras = extras or {}
    cameras, state_key, state_dim, env = _inputs(row)
    ptype = row.get("policy_type") if isinstance(row.get("policy_type"), str) else None
    fam = FAMILIES.get(ptype or "")
    repo = str(row.get("repo_id"))
    ships = extras.get("ships_stats")
    return ModelSpec(
        repo_id=repo, policy_type=ptype, cameras=cameras, state_key=state_key, state_dim=state_dim,
        action_dim=_action_dim(row), env_keys=env,
        max_state_dim=_pos_int(extras.get("max_state_dim")) or (fam.max_state_dim if fam else None),
        max_action_dim=_pos_int(extras.get("max_action_dim")) or (fam.max_action_dim if fam else None),
        rescales=bool(extras["rescales"]) if "rescales" in extras else bool(fam and fam.rescales),
        missing_cameras=fam.missing if fam else None, is_base=is_base(row),
        trained_on=_str_list(row.get("train_dataset")), declares=_str_list(row.get("card_datasets")),
        ships_stats=ships if isinstance(ships, bool) else BASE_STATS.get(repo),
        quantiles=_quantiles(row), chunk=_pos_int(row.get("n_action_steps")) or _pos_int(row.get("chunk_size")))


# --------------------------------------------------------------------------- rows from live configs


def row_from_configs(repo_id: str, config: Mapping[str, Any], train: Mapping[str, Any] | None,
                     api: Mapping[str, Any] | None) -> dict[str, Any]:
    """A models/1 row from config.json, train_config.json and the Hub model API (any may be partial)."""
    train, api = train or {}, api or {}
    card = api.get("cardData") if isinstance(api.get("cardData"), Mapping) else {}
    policy = train.get("policy") if isinstance(train.get("policy"), Mapping) else {}
    dataset = train.get("dataset") if isinstance(train.get("dataset"), Mapping) else {}
    base = card.get("base_model")
    return {
        "repo_id": repo_id, "downloads": _pos_int(api.get("downloads")) or 0, "likes": _pos_int(api.get("likes")) or 0,
        "last_modified": api.get("lastModified"), "license": card.get("license") or config.get("license"),
        "loads_config": True, "error": None,
        "policy_type": config.get("type") if isinstance(config.get("type"), str) else None,
        "input_features": config.get("input_features"), "output_features": config.get("output_features"),
        "train_dataset": dataset.get("repo_id"),
        "pretrained_path": config.get("pretrained_path") or policy.get("pretrained_path"),
        "steps": _pos_int(train.get("steps")), "batch_size": _pos_int(train.get("batch_size")),
        "card_datasets": list(_str_list(card.get("datasets"))) or None,
        "base_model": base[0] if isinstance(base, list) and base else base,
        "normalization_mapping": config.get("normalization_mapping"),
        "chunk_size": _pos_int(config.get("chunk_size")), "n_action_steps": _pos_int(config.get("n_action_steps")),
        "revision": api.get("sha"),
    }


def extras_from_configs(config: Mapping[str, Any], api: Mapping[str, Any] | None) -> dict[str, Any]:
    """Fields the models/1 row does not keep: padding dims, image resizing, shipped normalization stats."""
    out: dict[str, Any] = {k: config[k] for k in ("max_state_dim", "max_action_dim", "empty_cameras") if k in config}
    if any(k in config for k in RESIZE_KEYS):
        out["rescales"] = any(config.get(k) for k in RESIZE_KEYS)
    siblings = (api or {}).get("siblings")
    if isinstance(siblings, list) and siblings:
        names = [s.get("rfilename") for s in siblings if isinstance(s, Mapping)]
        out["ships_stats"] = any(isinstance(n, str) and STATS_FILE.search(n) for n in names)
    return out


# --------------------------------------------------------------------------- live reads (public Hub, no token)


def _json(hub: harvest.Hub, url: str, bucket: str, what: str, *, required: bool = True,
          meta: dict[str, Any] | None = None) -> dict[str, Any] | None:
    response = hub.request("GET", url, bucket)
    if meta is not None and response is not None:
        meta["revision"] = next((r.headers["x-repo-commit"] for r in (response, *reversed(response.history))
                                 if _SHA.fullmatch(r.headers.get("x-repo-commit") or "")), None)
    if response is None:
        raise FitError(f"{what}: no answer from the Hub after {harvest.MAX_TRIES} tries; try again or use --offline")
    if response.status_code in (401, 403, 404):
        if not required:
            return None
        raise FitError(f"{what}: HTTP {response.status_code} (missing, gated or private; robocensus uses no token)")
    if response.status_code != 200:
        raise FitError(f"{what}: HTTP {response.status_code}")
    if len(response.content) > MAX_JSON_BYTES:
        raise FitError(f"{what}: over {MAX_JSON_BYTES} bytes; not read")
    try:
        doc = json.loads(response.content.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise FitError(f"{what}: not valid JSON ({type(exc).__name__})") from exc
    if not isinstance(doc, dict):
        raise FitError(f"{what}: not a JSON object")
    return doc


def read_model_live(hub: harvest.Hub, repo_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """(models/1 row, extras) from the Hub model API, config.json and train_config.json at one commit."""
    api = _json(hub, f"{harvest.HUB}/api/models/{repo_id}", "api", f"{repo_id}: model")
    rev = api["sha"] if isinstance(api.get("sha"), str) and _SHA.fullmatch(api["sha"]) else "main"
    base = f"{harvest.HUB}/{repo_id}/resolve/{rev}"
    config = _json(hub, f"{base}/config.json", "resolvers", f"{repo_id}: config.json (not a LeRobot policy?)")
    train = _json(hub, f"{base}/train_config.json", "resolvers", f"{repo_id}: train_config.json", required=False)
    return row_from_configs(repo_id, config, train, api), extras_from_configs(config, api)


def read_dataset_live(hub: harvest.Hub, repo_id: str) -> dict[str, Any]:
    """A dataset row from meta/info.json at main (lean Hub-row fields)."""
    url = f"{harvest.HUB}/datasets/{repo_id}/resolve/main/meta/info.json"
    meta: dict[str, Any] = {}
    info = _json(hub, url, "resolvers", f"{repo_id}: meta/info.json (not a LeRobot dataset?)", meta=meta)
    try:
        parsed = harvest.parse_info(info)
    except ValueError as exc:
        raise FitError(f"{repo_id}: meta/info.json is not a LeRobot info file ({exc})") from exc
    parsed.pop("total_tasks", None)
    return {"repo_id": repo_id, "revision": meta.get("revision"), "loads_meta": True, "error": None,
            "downloads": None, **parsed}


def make_hub() -> harvest.Hub:
    return harvest.Hub(harvest.make_client())


# --------------------------------------------------------------------------- committed rows


def read_gz_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with gzip.open(path, "rt", encoding="utf-8") as src:
        return [json.loads(line) for line in src if line.strip()]


@functools.lru_cache(maxsize=4)
def _dataset_rows(data_dir: str, stamp: tuple) -> tuple[tuple[dict[str, Any], ...], str]:
    del stamp  # part of the cache key, so a rewritten file is read again
    hub = read_gz_jsonl(Path(data_dir) / HUB_FACTS_PATH)
    if hub:
        return tuple(hub), "data/hub/hub-facts.jsonl.gz"
    return tuple(harvest.read_jsonl(Path(data_dir) / harvest.FACTS_NAME)), "data/facts.jsonl"


def _stamp(*paths: Path) -> tuple:
    return tuple((str(p), p.stat().st_mtime_ns) if p.exists() else (str(p), 0) for p in paths)


def dataset_rows(data_dir: Path) -> tuple[list[dict[str, Any]], str]:
    """Hub rows when `robocensus hub scan` has run, else the census facts; and which file it was."""
    rows, source = _dataset_rows(str(data_dir), _stamp(data_dir / HUB_FACTS_PATH, data_dir / harvest.FACTS_NAME))
    return list(rows), source


def model_rows(data_dir: Path) -> list[dict[str, Any]]:
    return [r for r in read_gz_jsonl(data_dir / MODELS_PATH) if isinstance(r, dict) and r.get("repo_id")]


def census_records(data_dir: Path) -> list[dict[str, Any]]:
    """Labeled census records (task_status), when present."""
    return harvest.read_jsonl(data_dir / "census.jsonl")


def load_model(repo_id: str, data_dir: Path, offline: bool,
               hub: harvest.Hub | None = None) -> tuple[dict[str, Any], dict[str, Any], str]:
    """(row, extras, source) from the model scan, else live from the Hub unless `offline`."""
    row = find_row(model_rows(data_dir), repo_id)
    if row is not None and row.get("loads_config", True) and row.get("input_features"):
        return row, {}, str(MODELS_PATH)
    if offline:
        why = "has no readable config" if row is not None else "is not in the model scan"
        raise FitError(f"{repo_id} {why} (data/{MODELS_PATH}) and --offline is set; nothing was fetched")
    own = hub is None
    hub = hub or make_hub()
    try:
        row, extras = read_model_live(hub, repo_id)
    finally:
        if own:
            hub.client.close()
    return row, extras, "hub"


def load_dataset(repo_id: str, data_dir: Path, offline: bool,
                 hub: harvest.Hub | None = None) -> tuple[dict[str, Any], str]:
    rows, source = dataset_rows(data_dir)
    row = find_row(rows, repo_id)
    if row is None and source != "data/facts.jsonl":
        row, source = find_row(harvest.read_jsonl(data_dir / harvest.FACTS_NAME), repo_id), "data/facts.jsonl"
    if row is not None and row.get("loads_meta"):
        return row, source
    if offline:
        raise FitError(f"{repo_id}: no readable row in {source} and --offline is set; nothing was fetched")
    own = hub is None
    hub = hub or make_hub()
    try:
        return read_dataset_live(hub, repo_id), "hub"
    finally:
        if own:
            hub.client.close()
