"""`robocensus models`: every LeRobot policy checkpoint on the Hub, what it expects and what it was trained on.

One listing of every Hub model tagged `lerobot` (the API pages, `Link: rel=next`), with its card fields
(`cardData`, tags) from the same request. Then, for the most downloaded models first, two files per
model: `config.json` (policy type, input and output features) and `train_config.json` (training
dataset, base checkpoint, steps, batch size). Never weights.

Files in `data/hub/`: `models-listing.jsonl.gz` (the listing), `models.partial.jsonl` (rows as they
arrive, so a scan resumes), `models.jsonl.gz` (one lean row per listed model) and `models.json`
(`summarize`). Local paths and personal fields of `train_config.json` (`output_dir`, `job_name`,
`wandb`, local checkpoint paths) are never stored: `pretrained_path` is a Hub repo id or null, and
`pretrained_from_local_path` says when the config named a local path instead.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from robocensus import harvest

SCHEMA = "robocensus.models/1"
HUB_DIR = "hub"
LISTING_NAME = "models-listing.jsonl.gz"
PARTIAL_NAME = "models.partial.jsonl"
ROWS_NAME = "models.jsonl.gz"
SUMMARY_NAME = "models.json"
HUB_FACTS_NAMES = ("hub-facts.jsonl.gz", "hub-facts.partial.jsonl")
SOURCE = ("Hub listing filter=lerobot (cardData, tags) + config.json and train_config.json of each model "
          "in scope (public Hub, no token; no weights)")
LIST_URL = f"{harvest.HUB}/api/models"
EXPAND = ("downloads", "likes", "lastModified", "createdAt", "tags", "cardData", "pipeline_tag",
          "library_name", "sha", "gated")
LIST_PARAMS: list[tuple[str, str]] = [("filter", "lerobot"), ("sort", "downloads"), ("direction", "-1"),
                                      ("limit", "1000"), *(("expand[]", key) for key in EXPAND)]
LIBRARY = "lerobot"
CARD_KEYS = ("datasets", "base_model", "base_model_relation", "license", "license_name", "model_name")
DEFAULT_TOP = 6000
MAX_CONFIG_BYTES = 1 << 20
MAX_FEATURES = 64
MAX_LIST = 50
MAX_TEXT = 200
MAX_SHAPE = 8
TOP_N = 20
TOP_TYPES = 8
TOP_DIMS = 6
CHANNELS = (1, 3, 4)
NOT_IN_SCOPE = "not read: outside the scan scope"
LEGACY = "legacy_config"
ROW_KEYS = ("repo_id", "revision", "downloads", "likes", "last_modified", "license", "loads_config",
            "has_train_config", "error", "policy_type", "input_features", "output_features", "cameras",
            "state_dim", "action_dim", "train_dataset", "pretrained_path", "pretrained_from_local_path",
            "steps", "batch_size", "card_datasets", "base_model", "card_base_models",
            "normalization_mapping", "chunk_size", "n_action_steps")
_HF_CACHE = re.compile(r"models--([A-Za-z0-9][A-Za-z0-9_.-]*)--([A-Za-z0-9_][A-Za-z0-9_.-]*)")
_LOCAL_HEADS = frozenset({"outputs", "output", "checkpoints", "checkpoint", "ckpt", "ckpts", "tmp", "home",
                          "data", "models", "runs", "logs", "results", "train", "pretrained_model", "local"})


class LegacyConfig(ValueError):
    """A `config.json` without `input_features`: not a lerobot policy config this module can read."""


# --------------------------------------------------------------------------- small validators (pure)


def _text(value: Any) -> str | None:
    return value[:MAX_TEXT] if isinstance(value, str) and value.strip() else None


def _pos_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _str_list(value: Any) -> list[str]:
    items = [value] if isinstance(value, str) else value if isinstance(value, list) else []
    out = [s[:MAX_TEXT] for s in items if isinstance(s, str) and s.strip()]
    return list(dict.fromkeys(out))[:MAX_LIST]


def _one_or_list(items: list[str]) -> str | list[str] | None:
    return None if not items else items[0] if len(items) == 1 else items


def _as_list(value: Any) -> list[str]:
    return [value] if isinstance(value, str) else list(value) if isinstance(value, list) else []


def is_hub_id(value: Any) -> bool:
    """A string shaped like a Hub repo id (`owner/name`), not a relative local path."""
    return (isinstance(value, str) and bool(harvest.REPO_ID.match(value)) and ".." not in value
            and value.split("/", 1)[0].lower() not in _LOCAL_HEADS)


def pretrained(raw: Any) -> tuple[str | None, bool]:
    """(Hub repo id of the base checkpoint or None, whether the config named a local path instead)."""
    if not isinstance(raw, str) or not raw.strip():
        return None, False
    cached = _HF_CACHE.search(raw)
    if cached:
        return f"{cached.group(1)}/{cached.group(2)}", False
    return (raw, False) if is_hub_id(raw) else (None, True)


def train_datasets(raw: Any) -> str | list[str] | None:
    """`train_config.dataset.repo_id`: Hub ids only (a string, or a list for a multi-dataset run)."""
    return _one_or_list([d for d in _str_list(raw) if is_hub_id(d)])


def card_base_models(tags: Iterable[Any]) -> list[str]:
    """Base models named by listing tags `base_model:<id>` and `base_model:<relation>:<id>`."""
    out = [t.split(":")[-1] for t in tags if isinstance(t, str) and t.startswith("base_model:")]
    return list(dict.fromkeys(x for x in out if is_hub_id(x)))[:MAX_LIST]


def _license(card: Mapping[str, Any], tags: Iterable[Any]) -> str | None:
    declared = _str_list(card.get("license"))
    if declared:
        return ",".join(declared)
    return next((t.split(":", 1)[1] or None for t in tags if isinstance(t, str) and t.startswith("license:")),
                None)


# --------------------------------------------------------------------------- listing


def listing_row(item: Mapping[str, Any]) -> dict[str, Any]:
    card = item.get("cardData") if isinstance(item.get("cardData"), dict) else {}
    return {
        "repo_id": str(item.get("id") or ""),
        "downloads": _pos_int(item.get("downloads")) or 0,
        "likes": _pos_int(item.get("likes")) or 0,
        "last_modified": _text(item.get("lastModified")),
        "created_at": _text(item.get("createdAt")),
        "sha": _text(item.get("sha")),
        "gated": item.get("gated") or False,
        "library_name": _text(item.get("library_name")),
        "pipeline_tag": _text(item.get("pipeline_tag")),
        "tags": sorted(str(t)[:MAX_TEXT] for t in item.get("tags") or [] if isinstance(t, str))[:200],
        "card": {k: card[k][:MAX_TEXT] if isinstance(card[k], str) else _str_list(card[k])
                 for k in CARD_KEYS if k in card},
    }


def is_lerobot(item: Mapping[str, Any]) -> bool:
    tags = item.get("tags") or []
    return item.get("library_name") == LIBRARY or (isinstance(tags, list) and LIBRARY in tags)


def list_models(hub: harvest.Hub, max_items: int | None = None,
                log: Callable[[str], None] = lambda _m: None) -> list[dict[str, Any]]:
    """Every Hub model tagged `lerobot`, most downloaded first, following the `Link: rel=next` cursor.

    `library=lerobot` is ignored by the API (it returns unrelated models), so the query uses
    `filter=lerobot` and keeps only rows whose library or tags say lerobot. Raises
    `harvest.ListingIncomplete` if pagination stops early.
    """
    rows: list[dict[str, Any]] = []
    url, params, seen = LIST_URL, LIST_PARAMS, set()
    for _ in range(harvest.MAX_PAGES):
        response = hub.request("GET", url, "api", params=params)
        if response is None or response.status_code != 200:
            raise harvest.ListingIncomplete(f"HTTP {None if response is None else response.status_code}", rows)
        try:
            page = response.json()
        except ValueError as exc:
            raise harvest.ListingIncomplete("page is not JSON", rows) from exc
        if not isinstance(page, list):
            raise harvest.ListingIncomplete("page is not a list", rows)
        rows += [listing_row(i) for i in page if isinstance(i, dict) and i.get("id") and is_lerobot(i)]
        log(f"models: listed {len(rows):,}")
        if max_items is not None and len(rows) >= max_items:
            rows = rows[:max_items]
            break
        match = harvest._NEXT.search(response.headers.get("link", ""))
        if not match:
            break
        if not harvest._is_hub_url(match.group(1)) or match.group(1) in seen:
            raise harvest.ListingIncomplete("next link is off the Hub or repeated", rows)
        url, params = match.group(1), None
        seen.add(url)
    else:
        raise harvest.ListingIncomplete(f"more than {harvest.MAX_PAGES} pages", rows)
    return list({r["repo_id"]: r for r in rows}.values())


# --------------------------------------------------------------------------- config parsing (pure)


def _shape(value: Any) -> list[int] | None:
    if isinstance(value, list) and 0 < len(value) <= MAX_SHAPE and all(
            isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in value):
        return list(value)
    return None


def features(value: Any) -> dict[str, dict[str, Any]]:
    """`key -> {type, shape}` of a lerobot `input_features` / `output_features` object."""
    if not isinstance(value, dict):
        raise ValueError("features are not an object")  # noqa: TRY004 - callers catch ValueError
    return {str(k)[:MAX_TEXT]: {"type": _text(f.get("type")), "shape": _shape(f.get("shape"))}
            for k, f in list(value.items())[:MAX_FEATURES] if isinstance(f, dict)}


def _hwc(shape: list[int] | None) -> list[int]:
    """Camera shape as [h, w, c]. lerobot configs say [c, h, w]; some (groot) already say [h, w, c]."""
    if not shape or len(shape) != 3:
        return []
    if shape[-1] in CHANNELS and shape[0] not in CHANNELS:
        return list(shape)
    return [shape[1], shape[2], shape[0]]


def _kind(feature: Mapping[str, Any]) -> str:
    return str(feature.get("type") or "").upper()


def cameras(inputs: Mapping[str, Mapping[str, Any]]) -> dict[str, list[int]]:
    return {k: _hwc(_shape(f.get("shape"))) for k, f in inputs.items() if _kind(f) == "VISUAL"}


def _dim_of(feature: Mapping[str, Any] | None) -> int | None:
    shape = _shape((feature or {}).get("shape"))
    return shape[0] if shape and len(shape) == 1 else None


def _pick(feats: Mapping[str, Mapping[str, Any]], key: str, kind: str) -> Mapping[str, Any] | None:
    if key in feats and _kind(feats[key]) == kind:
        return feats[key]
    return next((f for f in feats.values() if _kind(f) == kind), None)


def _normalization(value: Any) -> dict[str, str] | None:
    """`normalization_mapping` (feature type -> mode): string values only, at most MAX_FEATURES entries."""
    if not isinstance(value, dict):
        return None
    items = [(str(k)[:MAX_TEXT], v[:MAX_TEXT]) for k, v in value.items() if isinstance(v, str)]
    return dict(items[:MAX_FEATURES])


def parse_config(config: Any) -> dict[str, Any]:
    """Policy fields of a lerobot `config.json`. LegacyConfig without `input_features`; ValueError if malformed."""
    if not isinstance(config, dict):
        raise ValueError("not a JSON object")  # noqa: TRY004 - callers catch ValueError
    if "input_features" not in config:
        raise LegacyConfig(LEGACY)
    inputs, outputs = features(config.get("input_features")), features(config.get("output_features"))
    return {
        "policy_type": _text(config.get("type")),
        "input_features": inputs,
        "output_features": outputs,
        "cameras": cameras(inputs),
        "state_dim": _dim_of(_pick(inputs, "observation.state", "STATE")),
        "action_dim": _dim_of(_pick(outputs, "action", "ACTION")),
        "normalization_mapping": _normalization(config.get("normalization_mapping")),
        "chunk_size": _pos_int(config.get("chunk_size")),
        "n_action_steps": _pos_int(config.get("n_action_steps")),
    }


def parse_train_config(train: Any) -> dict[str, Any]:
    """Training fields of `train_config.json`. Only these four are kept; never paths or run names."""
    if not isinstance(train, dict):
        raise ValueError("not a JSON object")  # noqa: TRY004
    dataset = train.get("dataset") if isinstance(train.get("dataset"), dict) else {}
    policy = train.get("policy") if isinstance(train.get("policy"), dict) else {}
    return {"train_dataset": train_datasets(dataset.get("repo_id")), "steps": _pos_int(train.get("steps")),
            "batch_size": _pos_int(train.get("batch_size")), "pretrained_raw": policy.get("pretrained_path")}


def lean_row(listing: Mapping[str, Any], *, error: str | None = None, revision: str | None = None,
             policy: Mapping[str, Any] | None = None, train: Mapping[str, Any] | None = None,
             config_pretrained: Any = None) -> dict[str, Any]:
    """One model row: listing and card fields, plus the policy and training fields when read."""
    card, tags = listing.get("card") or {}, listing.get("tags") or []
    row: dict[str, Any] = dict.fromkeys(ROW_KEYS)
    tried = error != NOT_IN_SCOPE
    row.update(repo_id=listing["repo_id"], revision=revision or listing.get("sha"),
               downloads=listing.get("downloads"), likes=listing.get("likes"),
               last_modified=listing.get("last_modified"), license=_license(card, tags),
               loads_config=policy is not None if tried else None, error=error,
               card_datasets=_str_list(card.get("datasets")),
               base_model=_one_or_list([b for b in _str_list(card.get("base_model")) if is_hub_id(b)]),
               card_base_models=card_base_models(tags))
    if policy is None:
        return row
    row.update(policy, has_train_config=train is not None)
    if train is not None:
        row.update(train_dataset=train["train_dataset"], steps=train["steps"], batch_size=train["batch_size"])
    raw = (train or {}).get("pretrained_raw") or config_pretrained
    row["pretrained_path"], row["pretrained_from_local_path"] = pretrained(raw)
    return row


def clean_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Re-apply the Hub-id rules to a stored row (idempotent), so a rule fix needs no new scan."""
    out = {k: row.get(k) for k in ROW_KEYS}
    out["train_dataset"] = train_datasets(row.get("train_dataset"))
    base = row.get("pretrained_path")
    if base is not None and not is_hub_id(base):
        out["pretrained_path"], out["pretrained_from_local_path"] = None, True
    return out


# --------------------------------------------------------------------------- reading one model (network)


def read_json(hub: harvest.Hub, repo: str, path: str) -> tuple[Any, str | None, str | None]:
    """(parsed JSON, error, revision) of `/<repo>/resolve/main/<path>`; capped at MAX_CONFIG_BYTES."""
    response = hub.request("GET", f"{harvest.HUB}/{repo}/resolve/main/{path}", "resolvers")
    revision = response.headers.get("x-repo-commit") if response is not None else None
    if response is None or response.status_code != 200:
        return None, harvest._status_error(response, path), revision
    declared = response.headers.get("content-length", "")
    data = response.content
    if len(data) > MAX_CONFIG_BYTES or (declared.isdigit() and int(declared) > MAX_CONFIG_BYTES):
        return None, f"{path}: too large (over {MAX_CONFIG_BYTES} bytes)", revision
    try:
        return json.loads(data.decode("utf-8")), None, revision
    except (ValueError, RecursionError) as exc:  # RecursionError: nested too deeply; UnicodeDecodeError is a ValueError
        return None, f"{path}: malformed ({type(exc).__name__})", revision


def _valid_repo(repo: Any) -> bool:
    return isinstance(repo, str) and bool(harvest.REPO_ID.match(repo)) and ".." not in repo


def fetch_row(hub: harvest.Hub, listing: Mapping[str, Any]) -> dict[str, Any]:
    """Read one model's config.json (+ train_config.json when the config is a policy). Never raises.

    Any unexpected error becomes an error row, so a scan writes the repo and a resumed scan moves past it.
    """
    try:
        return _fetch_row(hub, listing)
    except Exception as exc:  # noqa: BLE001 - one bad repo must not abort the scan
        return lean_row(listing, error=f"unexpected error ({type(exc).__name__})"[:MAX_TEXT])


def _fetch_row(hub: harvest.Hub, listing: Mapping[str, Any]) -> dict[str, Any]:
    repo = listing["repo_id"]
    if not _valid_repo(repo):
        return lean_row(listing, error="invalid repo id")
    if listing.get("gated"):
        return lean_row(listing, error="config.json: gated (the listing marks it gated)")
    config, error, revision = read_json(hub, repo, "config.json")
    if error is not None:
        return lean_row(listing, error=error, revision=revision)
    try:
        policy = parse_config(config)
    except LegacyConfig:
        return lean_row(listing, error=LEGACY, revision=revision)
    except (ValueError, TypeError, AttributeError) as exc:
        return lean_row(listing, error=f"config.json: malformed ({exc})"[:MAX_TEXT], revision=revision)
    train_doc, train_error, _ = read_json(hub, repo, "train_config.json")
    train = None
    if train_error is None:
        try:
            train = parse_train_config(train_doc)
        except (ValueError, TypeError, AttributeError):
            train = None
    return lean_row(listing, revision=revision, policy=policy, train=train,
                    config_pretrained=config.get("pretrained_path"))


def scan(hub: harvest.Hub, todo: Sequence[Mapping[str, Any]], partial: Path, *,
         workers: int = harvest.MAX_WORKERS, log: Callable[[str], None] = lambda _m: None) -> int:
    """Fetch rows for `todo` and append them to `partial`. Returns the number written."""
    lock = threading.Lock()
    started = time.monotonic()
    written = 0
    partial.parent.mkdir(parents=True, exist_ok=True)
    with partial.open("a", encoding="utf-8") as out, \
            ThreadPoolExecutor(max(1, min(workers, harvest.MAX_WORKERS))) as pool:
        futures = [pool.submit(fetch_row, hub, item) for item in todo]
        for n, future in enumerate(as_completed(futures), 1):
            row = future.result()
            with lock:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                written += 1
                if n % 250 == 0:
                    out.flush()
                    rate = n / max(time.monotonic() - started, 1e-9)
                    log(f"models: {n:,}/{len(todo):,} read, {rate:.1f}/s, calls {hub.calls}, "
                        f"slept {hub.limiter.slept:.0f}s, throttled {hub.limiter.throttled}")
    return written


# --------------------------------------------------------------------------- summary (pure)


def _pct(k: int, n: int) -> float | None:
    return round(100 * k / n, 1) if n else None


def _share(k: int, n: int) -> dict[str, Any]:
    return {"n": k, "of": n, "pct": _pct(k, n)}


def error_kind(error: str | None) -> str:
    text = error or ""
    if text == NOT_IN_SCOPE:
        return "outside_scope"
    if text == LEGACY:
        return LEGACY
    if "401" in text or "403" in text or "gated" in text:
        return "gated_or_private"
    if "404" in text:
        return "no_config_json"
    if "too large" in text:
        return "too_large"
    if "malformed" in text:
        return "malformed_config_json"
    if "invalid repo id" in text:
        return "invalid_repo_id"
    return "no_answer" if "no response" in text or not text else "other"


def _downloads(row: Mapping[str, Any]) -> int:
    return row.get("downloads") or 0


def _by_downloads(rows: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return sorted(rows, key=lambda r: (-_downloads(r), r["repo_id"]))


def _scope(rows: Sequence[Mapping[str, Any]], tried: Sequence[Mapping[str, Any]]) -> str:
    n, total = len(tried), len(rows)
    if n == total:
        return f"all {total} listed lerobot models"
    top = {r["repo_id"] for r in _by_downloads(rows)[:n]}
    if top == {r["repo_id"] for r in tried}:
        return f"top {n} of {total} listed lerobot models by downloads"
    return f"{n} of {total} listed lerobot models, most downloaded first"


def _dataset_block(per_model: Sequence[list[str]], known: Mapping[str, Any]) -> dict[str, Any]:
    distinct = {d for ds in per_model for d in ds}
    with_known = sum(1 for ds in per_model if any(d in known for d in ds))
    return {"models": len(per_model), "datasets": len(distinct),
            "datasets_known": sum(1 for d in distinct if d in known),
            "models_with_a_known_dataset": with_known,
            "models_without_a_known_dataset": _share(len(per_model) - with_known, len(per_model))}


def _training_datasets(tried: Sequence[Mapping[str, Any]], known: Mapping[str, Any]) -> dict[str, Any]:
    strong = [_as_list(r.get("train_dataset")) for r in tried if r.get("train_dataset")]
    weak = [list(r.get("card_datasets") or []) for r in tried
            if not r.get("train_dataset") and r.get("card_datasets")]
    robots = Counter(known[ds[0]].get("robot_type") or "(none)" for ds in strong if ds[0] in known)
    return {
        "population": "models in scope",
        "strong_train_config": {**_dataset_block(strong, known), "pct_of_scope": _pct(len(strong), len(tried))},
        "weak_card_only": {**_dataset_block(weak, known), "pct_of_scope": _pct(len(weak), len(tried))},
        "none": len(tried) - len(strong) - len(weak),
        "robot_types_of_known_strong_datasets": dict(robots.most_common(TOP_N)),
    }


def _top_train_datasets(tried: Sequence[Mapping[str, Any]], known: Mapping[str, Any]) -> list[dict[str, Any]]:
    counts = Counter(d for r in tried for d in set(_as_list(r.get("train_dataset"))))
    return [{"dataset": d, "models": n, "robot_type": (known.get(d) or {}).get("robot_type"),
             "fps": (known.get(d) or {}).get("fps")}
            for d, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_N]]


def base_of(row: Mapping[str, Any]) -> str | None:
    """The Hub base checkpoint a row was fine-tuned from (never itself)."""
    base = row.get("pretrained_path")
    return base if is_hub_id(base) and base != row.get("repo_id") else None


def _base_checkpoints(read: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    counts = Counter(b for r in read if (b := base_of(r)))
    return [{"checkpoint": b, "fine_tunes": n}
            for b, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_N]]


def _fine_tune_share(read: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    hub_base = sum(1 for r in read if base_of(r))
    local = sum(1 for r in read if not base_of(r) and r.get("pretrained_from_local_path"))
    scratch = len(read) - hub_base - local
    return {"population": "models whose config.json was read",
            "from_hub_checkpoint": _share(hub_base, len(read)), "from_local_path": _share(local, len(read)),
            "from_scratch": _share(scratch, len(read)),
            "note": "from_scratch: no pretrained_path in config.json or train_config.json "
                    "(a pretrained vision backbone may still be used)"}


def _counts(values: Iterable[Any], top: int | None = None) -> dict[str, int]:
    counter = Counter(v for v in values if v is not None)
    ordered = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[:top] if top else sorted(counter.items())
    return {str(k): n for k, n in ordered}


def _dims_by_type(read: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    types = Counter(r.get("policy_type") or "(none)" for r in read).most_common(TOP_TYPES)
    out = {}
    for ptype, n in types:
        members = [r for r in read if (r.get("policy_type") or "(none)") == ptype]
        out[ptype] = {"models": n, "state_dim": _counts((r.get("state_dim") for r in members), TOP_DIMS),
                      "action_dim": _counts((r.get("action_dim") for r in members), TOP_DIMS),
                      "cameras": _counts((len(r.get("cameras") or {}) for r in members), TOP_DIMS)}
    return out


def summarize(rows: Sequence[Mapping[str, Any]], known: Mapping[str, Any] | None = None) -> dict[str, Any]:
    known = known or {}
    tried = [r for r in rows if r.get("error") != NOT_IN_SCOPE]
    read = [r for r in tried if r.get("loads_config")]
    total = sum(_downloads(r) for r in rows)
    return {
        "listed": len(rows),
        "scope": _scope(rows, tried),
        "scope_downloads": {"n": sum(_downloads(r) for r in tried), "of": total,
                            "pct": _pct(sum(_downloads(r) for r in tried), total)},
        "config_read": _share(len(read), len(tried)),
        "not_read": dict(sorted(Counter(error_kind(r.get("error")) for r in tried
                                        if not r.get("loads_config")).items())),
        "train_config_read": _share(sum(1 for r in read if r.get("has_train_config")), len(read)),
        "policy_types": dict(sorted(Counter(r.get("policy_type") or "(none)" for r in read).items(),
                                    key=lambda kv: (-kv[1], kv[0]))),
        "training_datasets": _training_datasets(tried, known),
        "top_train_datasets": _top_train_datasets(tried, known),
        "top_base_checkpoints": _base_checkpoints(read),
        "fine_tune_share": _fine_tune_share(read),
        "card_declares_base_model": _share(sum(1 for r in tried if r.get("base_model") or r.get("card_base_models")),
                                           len(tried)),
        "camera_counts": {str(k): n for k, n in sorted(Counter(len(r.get("cameras") or {}) for r in read).items())},
        "dims_by_policy_type": _dims_by_type(read),
    }


# --------------------------------------------------------------------------- files


def _write_gz(path: Path, rows: Iterable[Mapping[str, Any]], keys: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with gzip.open(temp, "wt", encoding="utf-8", compresslevel=9) as out:
        for row in rows:
            out.write(json.dumps({k: row.get(k) for k in keys} if keys else dict(row), ensure_ascii=False) + "\n")
    temp.replace(path)


def _read_gz(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as src:
        return [json.loads(line) for line in src if line.strip()]


def write_rows(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    _write_gz(path, sorted(rows, key=lambda r: r["repo_id"]), ROW_KEYS)


def read_rows(path: Path) -> list[dict[str, Any]]:
    return _read_gz(path)


def read_partial(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue  # a line cut by an interrupted run
            if isinstance(row, dict) and row.get("repo_id"):
                out[row["repo_id"]] = row
    return out


def _jsonl_rows(path: Path) -> list[dict[str, Any]]:
    if path.name.endswith(".gz"):
        return _read_gz(path)
    return harvest.read_jsonl(path)  # tolerates a torn last line of a scan still running


def load_known(data_dir: Path, hub_facts: Sequence[Path] | None = None
               ) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Datasets RoboCensus has facts for: the census (`facts.jsonl`) and the Hub scan (`hub/hub-facts*`).

    `hub_facts` overrides the Hub scan files (their union is used, e.g. a final file and a newer partial).
    """
    paths = [p for p in hub_facts or [data_dir / HUB_DIR / n for n in HUB_FACTS_NAMES] if p.is_file()]
    hub_rows: dict[str, dict[str, Any]] = {}
    for path in paths:
        hub_rows.update({r["repo_id"]: r for r in _jsonl_rows(path)
                         if isinstance(r, dict) and isinstance(r.get("repo_id"), str)})
    census = harvest.read_jsonl(data_dir / harvest.FACTS_NAME)
    known: dict[str, dict[str, Any]] = {}
    for source, rows in (("hub_scan", hub_rows.values()), ("census", census)):
        for r in rows:
            if isinstance(r, dict) and isinstance(r.get("repo_id"), str):
                known[r["repo_id"]] = {"robot_type": r.get("robot_type"), "fps": r.get("fps"), "source": source}
    meta = {"census_facts": len(census), "hub_scan_files": [p.name for p in paths],
            "hub_scan_rows": len(hub_rows), "known_datasets": len(known)}
    return known, meta


# --------------------------------------------------------------------------- scan driver


def _listing(hub: harvest.Hub, out_dir: Path, relist: bool, log: Callable[[str], None]) -> list[dict[str, Any]]:
    path = out_dir / LISTING_NAME
    if path.is_file() and not relist:
        return _read_gz(path)
    rows = list_models(hub, log=log)
    _write_gz(path, sorted(rows, key=lambda r: r["repo_id"]))
    return rows


def run_scan(hub: harvest.Hub, out_dir: Path, *, top: int = DEFAULT_TOP, limit: int | None = None,
             workers: int = harvest.MAX_WORKERS, relist: bool = False,
             known: tuple[dict[str, Any], dict[str, Any]] | None = None,
             log: Callable[[str], None] = lambda _m: None) -> int:
    """List, read the top `top` models by downloads (0 = all) and write the rows and the summary."""
    order = _by_downloads(_listing(hub, out_dir, relist, log))
    scope = order[:top] if top else order
    partial = out_dir / PARTIAL_NAME
    done = read_partial(partial)
    todo = [r for r in scope if r["repo_id"] not in done]
    if limit is not None:
        todo = todo[:max(0, limit)]
    log(f"models: {len(order):,} listed, {len(scope):,} in scope, {len(done):,} already read, {len(todo):,} to read")
    scan(hub, todo, partial, workers=workers, log=log)
    done = read_partial(partial)
    in_scope = {r["repo_id"] for r in scope}
    rows = [done[r["repo_id"]] if r["repo_id"] in done and r["repo_id"] in in_scope
            else lean_row(r, error=NOT_IN_SCOPE) for r in order]
    left = sum(1 for r in scope if r["repo_id"] not in done)
    if left:
        log(f"models: {left:,} in scope still to read; run again to resume")
    return _finish(out_dir, rows, known or ({}, {}))


def _finish(out_dir: Path, rows: Sequence[Mapping[str, Any]], known: tuple[dict[str, Any], dict[str, Any]]) -> int:
    rows = [clean_row(r) for r in rows]
    write_rows(out_dir / ROWS_NAME, rows)
    summary = {"schema": SCHEMA, "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "source": SOURCE, "known_datasets": known[1], "totals": summarize(rows, known[0])}
    text = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    (out_dir / SUMMARY_NAME).write_text(text, encoding="utf-8")
    t = summary["totals"]
    print(f"models: {t['scope']}; config.json read for {t['config_read']['n']:,}; "
          f"{t['training_datasets']['strong_train_config']['models']:,} name their training dataset "
          f"-> {out_dir / SUMMARY_NAME}", flush=True)
    return 0


# --------------------------------------------------------------------------- show


def fetch_live(hub: harvest.Hub, repo: str) -> dict[str, Any]:
    """One model read now: its listing fields (one API call) and its two config files."""
    params = [("expand[]", key) for key in EXPAND]
    response = hub.request("GET", f"{LIST_URL}/{repo}", "api", params=params)
    item: Any = None
    if response is not None and response.status_code == 200:
        try:
            item = response.json()
        except ValueError:
            item = None
    listing = listing_row(item) if isinstance(item, dict) and item.get("id") == repo else listing_row({"id": repo})
    return fetch_row(hub, listing)


def _fine_tunes(repo: str, rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        via = "config" if base_of(r) == repo else "card" if repo in (
            _as_list(r.get("base_model")) + list(r.get("card_base_models") or [])) else None
        if via and r["repo_id"] != repo:
            out.append({"repo_id": r["repo_id"], "downloads": r.get("downloads"),
                        "policy_type": r.get("policy_type"), "via": via})
    return sorted(out, key=lambda x: (-(x["downloads"] or 0), x["repo_id"]))


def describe(repo: str, rows_by_id: Mapping[str, Mapping[str, Any]], known: Mapping[str, Mapping[str, Any]],
             hub: harvest.Hub | None = None) -> dict[str, Any] | None:
    """What a model expects; read live through `hub` when the scan did not read it (None if unknown)."""
    row, source = rows_by_id.get(repo), "scan"
    if (row is None or row.get("error") == NOT_IN_SCOPE) and hub is not None and _valid_repo(repo):
        row, source = fetch_live(hub, repo), "live"
    if row is None:
        return None
    keys = ("repo_id", "revision", "downloads", "loads_config", "error", "policy_type", "cameras", "state_dim",
            "action_dim", "chunk_size", "n_action_steps", "normalization_mapping", "pretrained_path",
            "pretrained_from_local_path", "card_datasets", "base_model", "steps", "batch_size")
    out = {k: row.get(k) for k in keys}
    out["source"] = source
    out["train_dataset"] = [{"repo_id": d, **(known.get(d) or {"robot_type": None, "fps": None, "source": None})}
                            for d in _as_list(row.get("train_dataset"))]
    tunes = _fine_tunes(repo, rows_by_id.values())
    by_config = sum(1 for t in tunes if t["via"] == "config")
    out["fine_tunes"] = {"n": len(tunes), "by_config": by_config, "by_card_only": len(tunes) - by_config,
                         "top": tunes[:10]}
    return out


def _dataset_line(d: Mapping[str, Any]) -> str:
    if not d.get("source"):
        return f"{d['repo_id']} (not in the census or the Hub scan)"
    where = "census" if d["source"] == "census" else "Hub scan"
    return f"{d['repo_id']} (robot_type {d.get('robot_type') or 'not declared'}, fps {d.get('fps')}; {where})"


def render_text(doc: Mapping[str, Any]) -> str:
    rev = (doc.get("revision") or "")[:7] or "unknown"
    lines = [f"{doc['repo_id']}  (from the {'scan' if doc['source'] == 'scan' else 'Hub, read now'}, revision {rev})"]
    if doc.get("error") == NOT_IN_SCOPE:
        return "\n".join([*lines, "not read by the scan (outside its scope); drop --offline to read it now"])
    if not doc.get("loads_config"):
        return "\n".join([*lines, f"config.json not readable: {doc.get('error')}"])
    cams = doc.get("cameras") or {}
    lines.append(f"policy type: {doc.get('policy_type')}")
    lines.append(f"cameras ({len(cams)}):")
    lines += [f"  {k}  {'x'.join(map(str, s)) if s else 'shape unknown'}" for k, s in cams.items()]
    extra = "".join(f" · {k} {doc[k]}" for k in ("chunk_size", "n_action_steps") if doc.get(k))
    lines.append(f"state dim {doc.get('state_dim')} · action dim {doc.get('action_dim')}{extra}")
    if doc["train_dataset"]:
        lines.append("training dataset: " + "; ".join(_dataset_line(d) for d in doc["train_dataset"]))
    else:
        card = ", ".join(doc.get("card_datasets") or []) or "none"
        lines.append(f"training dataset: not in train_config.json (the card lists: {card})")
    base = doc.get("pretrained_path") or ("a local path (not stored)" if doc.get("pretrained_from_local_path")
                                          else "none (trained from scratch)")
    lines.append(f"base checkpoint: {base}")
    tunes = doc["fine_tunes"]
    names = ", ".join(t["repo_id"] for t in tunes["top"][:5])
    lines.append(f"fine-tunes in the scan: {tunes['n']} ({tunes['by_config']} by config.json, "
                 f"{tunes['by_card_only']} by card only)" + (f"; most downloaded: {names}" if names else ""))
    return "\n".join(lines)


# --------------------------------------------------------------------------- CLI


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _cmd_scan(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    known = load_known(data_dir, [Path(p) for p in args.hub_facts] if args.hub_facts else None)
    with harvest.make_client() as client:
        try:
            return run_scan(harvest.Hub(client), data_dir / HUB_DIR, top=args.top, limit=args.limit,
                            workers=args.workers, relist=args.relist, known=known, log=_log)
        except harvest.ListingIncomplete as exc:
            _log(f"error: {exc}")
            return 2


def _cmd_summary(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    known = load_known(data_dir, [Path(p) for p in args.hub_facts] if args.hub_facts else None)
    return _finish(data_dir / HUB_DIR, read_rows(data_dir / HUB_DIR / ROWS_NAME), known)


def _cmd_show(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    path = data_dir / HUB_DIR / ROWS_NAME
    rows = {r["repo_id"]: r for r in read_rows(path)} if path.is_file() else {}
    rows = {**rows, **{k: v for k, v in read_partial(data_dir / HUB_DIR / PARTIAL_NAME).items() if k not in rows}}
    known, _ = load_known(data_dir)
    if args.offline:
        doc = describe(args.repo_id, rows, known)
    else:
        with harvest.make_client() as client:
            doc = describe(args.repo_id, rows, known, hub=harvest.Hub(client))
    if doc is None:
        _log(f"error: {args.repo_id} is not in the scan" + (" (drop --offline to read it from the Hub)"
                                                             if args.offline else ""))
        return 1
    print(json.dumps(doc, indent=2, ensure_ascii=False) if args.json else render_text(doc))
    return 0


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("models", help="LeRobot policy checkpoints on the Hub: what each expects, what it was "
                                      "trained on.")
    ms = p.add_subparsers(dest="models_cmd", required=True)
    s = ms.add_parser("scan", help="list lerobot models and read config.json + train_config.json (resumable)")
    s.add_argument("--data-dir", default="data")
    s.add_argument("--workers", type=int, default=harvest.MAX_WORKERS)
    s.add_argument("--limit", type=int, default=None, help="read at most N new models this run")
    s.add_argument("--top", type=int, default=DEFAULT_TOP,
                   help=f"read the top N models by downloads (default {DEFAULT_TOP}; 0 = all)")
    s.add_argument("--relist", action="store_true", help="list the Hub again instead of reusing the listing")
    s.add_argument("--hub-facts", action="append", default=None,
                   help="Hub dataset scan rows to match training datasets against (repeatable)")
    s.set_defaults(func=_cmd_scan)
    m = ms.add_parser("summary", help="recompute data/hub/models.json from models.jsonl.gz")
    m.add_argument("--data-dir", default="data")
    m.add_argument("--hub-facts", action="append", default=None)
    m.set_defaults(func=_cmd_summary)
    w = ms.add_parser("show", help="what a model expects: cameras, dims, training dataset, base, fine-tunes")
    w.add_argument("repo_id")
    w.add_argument("--data-dir", default="data")
    w.add_argument("--offline", action="store_true", help="only the scan files, no network")
    w.add_argument("--json", action="store_true")
    w.set_defaults(func=_cmd_show)
