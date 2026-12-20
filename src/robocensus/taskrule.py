"""The fixed rule that decides whether a task string says what the robot does.

Deterministic, no LLM. Shared by `robocensus state` (the census figures) and `robocensus.validate`
(whether the dataset's own text can support an LLM label), so both use the same rule.
"""
from __future__ import annotations

import re

# Placeholder words, matched on the whole string after lowercasing, trimming and collapsing whitespace.
# Each may be followed by " task" and by digits ("test1", "task 2").
_PLACEHOLDER_WORDS = (
    r"test(?:ing)?|tests?|task(?:[ _-]?(?:desc(?:ription)?|name))?|default|"
    r"none|null|n/?a|todo|tbd|demo|example|debug|dummy|tmp|temp|placeholder|sample|"
    r"my[ _-]?task|your task(?: here)?|do something|something|untitled|unnamed|"
    r"x+|a+|abc|asdf|foo|bar|hello(?: world)?"
)
_PLACEHOLDER = re.compile(
    # Template markers ("<task>", "{task}") are short and have no colon, so a dict literal such as
    # "{'Stack the cubes': 'white, then blue'}" is not one.
    rf"^(?:(?:{_PLACEHOLDER_WORDS})(?:[ _-]task)?(?:[ _-]?\d+)?|<[^<>:]{{0,40}}>|\{{+[^{{}}:]{{0,40}}\}}+)$"
)
_TOKEN_SPLIT = re.compile(r"[\s_\-]+")
# Chinese and Japanese are written without spaces: each Han or kana character counts as one token.
_UNSPACED = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_LETTER = re.compile(r"[^\W\d_]")

UNINFORMATIVE_RULE = (
    "a task string is uninformative if, after lowercasing and trimming, it is empty; or it is a single "
    "token after splitting on whitespace, `_` and `-` (each Chinese or Japanese character counts as one "
    "token), so `pick_cube` is informative and `Up` is not; or it is a placeholder (test, task, task desc, "
    "default, demo, example, debug, dummy, todo, n/a, template markers such as `<task>` or `{task}`, ...), "
    "alone, followed by `task` (`dummy task`) or by digits (`test1`, `task 2`); or it has no letters. "
    "A dataset is flagged when every task string it declares is uninformative"
)


def task_tokens(task: str | None) -> list[str]:
    """Tokens of a task string: split on whitespace, `_` and `-`; each Han/kana character is a token."""
    text = _UNSPACED.sub(lambda m: f" {m.group(0)} ", (task or "").lower())
    return [t for t in _TOKEN_SPLIT.split(text) if t]


def is_placeholder(task: str | None) -> bool:
    text = re.sub(r"\s+", " ", (task or "").strip().lower())
    return bool(_PLACEHOLDER.match(text))


def is_uninformative(task: str | None) -> bool:
    """True when the string cannot say what the robot does, by the fixed rule in `UNINFORMATIVE_RULE`."""
    text = (task or "").strip()
    if not text or not _LETTER.search(text):
        return True
    return len(task_tokens(text)) < 2 or is_placeholder(text)
