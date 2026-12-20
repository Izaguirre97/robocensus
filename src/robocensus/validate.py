"""Deterministic checks that override the LLM.

The LLM only proposes semantic fields. Code decides: any proposed value that contradicts the facts
(`facts.jsonl`) or the closed vocabularies is rejected, replaced by a safe value, and the field name is
recorded in `rejected_fields`. The license never comes from the LLM.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import jsonschema

from robocensus.taskrule import is_uninformative

SCHEMA_PATH = Path(__file__).parent / "schemas" / "record.schema.json"
SKILLS = ("pick_place", "push", "open_close", "insert", "fold", "pour", "stack", "wipe", "handover",
          "navigate", "other")
ROLES = ("wrist", "scene", "unknown")
TASK_STATUSES = ("usable", "uninformative", "multi")
MAX_OBJECTS = 10
MAX_OBJECT_LEN = 40
MAX_TASK_LEN = 120
MAX_FLAGS = 10
MAX_FLAG_LEN = 80
MIN_CARD_CHARS = 40  # below this the card excerpt cannot support a task label on its own
UNDECLARED_ROBOT = frozenset({"", "unknown", "none", "null", "n/a"})
_WRIST_WORDS = ("wrist", "gripper", "hand", "eef", "ee_cam")
_SCENE_WORDS = ("front", "top", "side", "overhead", "scene", "global", "external", "third", "high", "low",
                "laptop", "phone", "base", "room", "exo")
_ROBOT_SUFFIXES = ("_follower", "_leader", "_bimanual_follower")
# `so_follower` / `so_leader` are lerobot's generic names for SO-100 and SO-101 arms: they normalize to a
# family value, never to one model. `lekiwi_client` is the LeKiwi client-side name.
SO_FAMILY = "so_arm"
SO_MODELS = ("so100", "so101")
_ROBOT_ALIASES = {"so": SO_FAMILY, "lekiwi_client": "lekiwi"}


@lru_cache(maxsize=1)
def record_schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def normalize_robot(value: Any) -> str | None:
    """`SO-101 Follower` / `so101_follower` -> `so101`; `so_follower` -> `so_arm`. None when nothing is declared."""
    if not isinstance(value, str):
        return None
    norm = re.sub(r"[\s\-]+", "_", value.strip().lower())
    if norm in UNDECLARED_ROBOT:
        return None
    for suffix in _ROBOT_SUFFIXES:
        if norm.endswith(suffix) and len(norm) > len(suffix):
            norm = norm[: -len(suffix)]
    norm = re.sub(r"^(so)_(\d+)", r"\1\2", norm)  # so_100 -> so100
    norm = _ROBOT_ALIASES.get(norm, norm)
    return norm[:60] or None


def role_heuristic(camera_key: str) -> str:
    """Name-based role: wrist/gripper/hand -> wrist; front/top/side/... -> scene; else unknown."""
    name = camera_key.lower().rsplit(".", 1)[-1]
    if any(w in name for w in _WRIST_WORDS):
        return "wrist"
    if any(w in name for w in _SCENE_WORDS):
        return "scene"
    return "unknown"


def text_can_support_label(fact: Mapping[str, Any]) -> bool:
    """False when no task string is informative and the card has no meaningful text (e.g. tasks = ["Up"]).

    "Informative" is the State rule (`robocensus.taskrule`): two tokens such as "fold towels" or "pick_cube" can
    support a label; a single word, a placeholder ("test1") or text without letters cannot.
    """
    tasks = [t for t in fact.get("tasks") or [] if isinstance(t, str)]
    has_phrase = any(not is_uninformative(t) for t in tasks)
    card = fact.get("card_excerpt") or ""
    return has_phrase or len(card.strip()) >= MIN_CARD_CHARS


_STOP = frozenset(["the", "and", "with", "from", "into", "onto", "then", "for", "its", "put", "pick", "place", "move", "take", "grab", "push", "pull", "open", "close", "lift", "drop", "up", "down", "left", "right", "a", "an", "to", "of", "on", "in", "at", "by", "it"])


_STEM = 6
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")


def _source_text(fact: Mapping[str, Any]) -> str:
    tasks = " ".join(t for t in fact.get("tasks") or [] if isinstance(t, str))
    text = f"{fact.get('repo_id') or ''} {tasks} {fact.get('card_excerpt') or ''}"
    text = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", text)  # PnPCounter -> PnP Counter
    return re.sub(r"([a-z])([A-Z])", r"\1 \2", text).lower()  # CloseBlenderLid -> close blender lid


def mentions_so_model(model: str, fact: Mapping[str, Any]) -> bool:
    """True when the repo id, tasks or card name `model` (so100/so101) as `so101`, `SO-101`, `so_101`..."""
    number = model[2:]
    return bool(re.search(rf"(?<![a-z0-9])so[_-]?{number}(?![0-9])", _source_text(fact)))


def _tokens(text: str) -> set[str]:
    return {t[:-1] if t.endswith("s") and len(t) > 3 else t for t in re.findall(r"[a-z0-9]+", text)}


def grounded(canonical: str, fact: Mapping[str, Any]) -> bool:
    """True when at least one content word of the label appears in the dataset's own text.

    Task text in Chinese or Japanese cannot be checked this way and passes: the human audit
    covers it. Other non-ASCII characters (a curly quote or a dash in the card) do not skip it.
    """
    source = _source_text(fact)
    tasks = " ".join(t for t in fact.get("tasks") or [] if isinstance(t, str))
    if _CJK.search(tasks):  # only task text in Chinese/Japanese skips the check, not a curly quote in the card
        return True
    content = {t for t in _tokens(canonical) if len(t) >= 3 and t not in _STOP}
    if not content:
        return True
    source_tokens = _tokens(source)
    if content & source_tokens:
        return True
    # light stemming: "navigate" ~ "navigation", "autonomously" ~ "autonomous"
    stems = {t[:_STEM] for t in source_tokens if len(t) >= _STEM}
    return any(len(t) >= _STEM and t[:_STEM] in stems for t in content)


def _clean_str_list(value: Any, max_items: int, max_len: int) -> list[str] | None:
    if not isinstance(value, list):
        return None
    out: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        text = re.sub(r"\s+", " ", item.strip().lower())[:max_len]
        if text and text not in out:
            out.append(text)
    return out[:max_items]


@dataclass
class _Draft:
    rejected: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)

    def reject(self, name: str) -> None:
        if name not in self.rejected:
            self.rejected.append(name)

    def flag(self, name: str) -> None:
        if name not in self.flags:
            self.flags.append(name)


def _task(raw: Mapping[str, Any], fact: Mapping[str, Any], d: _Draft) -> tuple[str | None, str]:
    status = raw.get("task_status")
    if status not in TASK_STATUSES:
        d.reject("task_status")
        status = "uninformative"
    canonical = raw.get("task_canonical")
    canonical = re.sub(r"\s+", " ", canonical.strip().lower()) if isinstance(canonical, str) else None
    if status == "uninformative":
        return None, status
    if not canonical or len(canonical) > MAX_TASK_LEN:
        d.reject("task_canonical")
        return None, "uninformative"
    if not text_can_support_label(fact):
        d.reject("task_canonical")
        d.flag("label_without_text_support")
        return None, "uninformative"
    if re.search(r"https?:|www\.|[<>{}`]", canonical) or not grounded(canonical, fact):
        d.reject("task_canonical")
        d.flag("canonical_not_grounded")
        return None, "uninformative"
    return canonical, status


def _camera_roles(raw: Mapping[str, Any], fact: Mapping[str, Any], d: _Draft) -> dict[str, str]:
    keys = list((fact.get("cameras") or {}).keys())
    proposed = raw.get("camera_roles")
    if proposed is not None and not isinstance(proposed, Mapping):
        d.reject("camera_roles")
        proposed = {}
    proposed = proposed or {}
    for extra in sorted(set(proposed) - set(keys)):
        d.reject(f"camera_roles:{extra}")
    roles: dict[str, str] = {}
    for key in keys:
        role = proposed.get(key, "unknown")
        if role not in ROLES:
            d.reject(f"camera_roles:{key}")
            role = "unknown"
        guess = role_heuristic(key)
        if {role, guess} == {"wrist", "scene"}:
            d.flag(f"camera_role_disagree:{key}")
        roles[key] = role
    return roles


def _embodiment(raw: Mapping[str, Any], fact: Mapping[str, Any], d: _Draft) -> str | None:
    declared = normalize_robot(fact.get("robot_type"))
    proposed = normalize_robot(raw.get("embodiment"))
    if declared is None:
        if proposed is not None and proposed.replace("_", "") not in re.sub(r"[^a-z0-9]", "", _source_text(fact)):
            d.reject("embodiment")
            return None
        return proposed
    if declared == SO_FAMILY and proposed in SO_MODELS:
        # so_follower covers SO-100 and SO-101: refine only when the dataset's own text names the model.
        if mentions_so_model(proposed, fact):
            return proposed
        d.reject("embodiment")
        d.flag("embodiment_refinement_not_grounded")
        return declared
    if proposed == SO_FAMILY and declared in SO_MODELS:
        return declared  # the family is consistent with the declared model
    if proposed is not None and proposed != declared:
        d.reject("embodiment")
        d.flag("embodiment_mismatch")
    return declared


def validate_record(raw: Mapping[str, Any], fact: Mapping[str, Any], served_model: str | None) -> dict[str, Any]:
    """Validated record for `fact` from the LLM proposal `raw`. Always schema-valid."""
    d = _Draft()
    if raw.get("repo_id") not in (None, fact["repo_id"]):
        d.reject("repo_id")
    if "license" in raw or "license_declared" in raw:
        d.reject("license")  # never taken from the LLM
    canonical, status = _task(raw, fact, d)
    skill = raw.get("skill")
    if skill not in SKILLS:
        d.reject("skill")
        skill = "other"
    objects = _clean_str_list(raw.get("objects", []), MAX_OBJECTS, MAX_OBJECT_LEN)
    if objects is None:
        d.reject("objects")
        objects = []
    llm_flags = _clean_str_list(raw.get("flags", []), MAX_FLAGS, MAX_FLAG_LEN)
    if llm_flags is None:
        d.reject("flags")
        llm_flags = []
    roles = _camera_roles(raw, fact, d)
    embodiment = _embodiment(raw, fact, d)
    record = {
        "repo_id": fact["repo_id"],
        "task_canonical": canonical,
        "task_status": status,
        "skill": skill,
        "objects": objects,
        "camera_roles": roles,
        "embodiment": embodiment,
        "flags": llm_flags + [f for f in d.flags if f not in llm_flags],
        "served_model": served_model or "unknown",
        "rejected_fields": d.rejected,
    }
    jsonschema.validate(record, record_schema())
    return record


@dataclass(frozen=True)
class ValidationReport:
    total: int
    abstentions: int
    abstention_rate: float | None
    rejections: dict[str, int]
    records_with_rejections: int
    role_disagreements: int

    def to_json(self) -> dict[str, Any]:
        return {"total": self.total, "abstentions": self.abstentions, "abstention_rate": self.abstention_rate,
                "rejections": self.rejections, "records_with_rejections": self.records_with_rejections,
                "role_disagreements": self.role_disagreements}


def report(records: Iterable[Mapping[str, Any]]) -> ValidationReport:
    """Counts: rejections per field (`camera_roles:x` counts as `camera_roles`), abstention rate."""
    total = abstained = with_rej = disagree = 0
    per_field: Counter[str] = Counter()
    for rec in records:
        total += 1
        abstained += rec.get("task_status") == "uninformative"
        rejected = rec.get("rejected_fields") or []
        with_rej += bool(rejected)
        per_field.update({name.split(":", 1)[0] for name in rejected})
        disagree += sum(1 for f in rec.get("flags") or [] if f.startswith("camera_role_disagree:"))
    rate = round(abstained / total, 4) if total else None
    return ValidationReport(total, abstained, rate, dict(sorted(per_field.items())), with_rej, disagree)
