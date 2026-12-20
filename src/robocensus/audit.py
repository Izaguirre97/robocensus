"""Human audit of the LLM fields: seeded sample, HTML sheet, agreement scores.

Three steps, each a pure function plus a thin writer:

1. `sample` picks a seeded, stratified random sample of records that have an LLM answer
   (stratified by `task_status`, so usable, multi and uninformative items all appear).
2. `render_sheet` writes one self-contained HTML page for a non-technical auditor. The
   auditor judges the LLM's answer per item (task label, camera roles) and downloads
   `audit_answers.json`.
3. `score` turns the answers into raw agreement with a Wilson 95 % interval per field and,
   where a second set of category labels exists, Cohen's kappa.

Stdlib only. The kappa code is adapted from the author's earlier agreement module.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import html
import json
import math
import random
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

DEFAULT_N = 60
DEFAULT_SEED = 20261220
AUDITOR = "human (builder)"
ANSWERS_SCHEMA = "robocensus.audit_answers/v1"
AUDIT_SCHEMA = "robocensus.audit/v1"
VERDICTS = ("correct", "wrong", "cant_tell")
INFORMATIVE = ("yes", "no")
STATUSES = ("usable", "multi", "uninformative")
WILSON_Z = 1.959963984540054  # two-sided 95 %
KAPPA_MIN_N = 20  # below this, kappa is reported but flagged unstable
KAPPA_MAX_PREVALENCE = 0.9  # one category above this share -> kappa paradox, flagged unstable
SHEET_TEMPLATE = Path(__file__).with_name("templates") / "audit_sheet.html"
MAX_TASKS_SHOWN = 10
MAX_EXCERPT_CHARS = 1500


# --- io -----------------------------------------------------------------------------------

def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSON Lines file; blank lines are skipped, bad lines raise ValueError with the line."""
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{number}: not valid JSON ({exc.msg})") from exc
        if not isinstance(row, dict) or "repo_id" not in row:
            raise ValueError(f"{path}:{number}: each line must be an object with a repo_id")
        rows.append(row)
    return rows


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


# --- sample -------------------------------------------------------------------------------

def _auditable(rows: Iterable[Mapping[str, Any]]) -> dict[str, list[str]]:
    strata: dict[str, list[str]] = {}
    for row in rows:
        status = row.get("task_status")
        if status in STATUSES:
            strata.setdefault(status, []).append(str(row["repo_id"]))
    return {s: sorted(ids) for s, ids in sorted(strata.items())}


def _allocate(sizes: Mapping[str, int], n: int) -> dict[str, int]:
    """Split n across strata: a floor for each non-empty stratum, the rest proportional."""
    total = sum(sizes.values())
    if n >= total:
        return dict(sizes)
    floor = max(1, n // (2 * len(sizes)))
    alloc = {s: min(size, floor) for s, size in sizes.items()}
    remaining = n - sum(alloc.values())
    spare = {s: sizes[s] - alloc[s] for s in sizes}
    spare_total = sum(spare.values())
    if remaining > 0 and spare_total > 0:
        shares = {s: remaining * spare[s] / spare_total for s in sizes}
        extra = {s: min(spare[s], math.floor(shares[s])) for s in sizes}
        left = remaining - sum(extra.values())
        by_remainder = sorted(sizes, key=lambda s: (-(shares[s] - math.floor(shares[s])), s))
        for s in by_remainder:
            if left == 0:
                break
            if extra[s] < spare[s]:
                extra[s] += 1
                left -= 1
        alloc = {s: alloc[s] + extra[s] for s in sizes}
    return alloc


def sample(rows: Sequence[Mapping[str, Any]], n: int = DEFAULT_N, seed: int = DEFAULT_SEED) -> list[str]:
    """A seeded, stratified random sample of repo_ids that have an LLM `task_status`.

    The result does not depend on the input order. The final order is shuffled too, so the
    auditor does not see the strata as blocks.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    strata = _auditable(rows)
    if not strata:
        return []
    alloc = _allocate({s: len(ids) for s, ids in strata.items()}, n)
    rng = random.Random(seed)
    picked: list[str] = []
    for status, ids in strata.items():
        picked.extend(rng.sample(ids, alloc[status]))
    picked.sort()
    rng.shuffle(picked)
    return picked


def sample_id(repo_ids: Sequence[str], seed: int) -> str:
    digest = hashlib.sha256(("\n".join(repo_ids) + f"\n{seed}").encode("utf-8")).hexdigest()
    return digest[:12]


def sample_meta(rows: Sequence[Mapping[str, Any]], repo_ids: Sequence[str], seed: int) -> dict[str, Any]:
    """What `score` needs later: the seed, the order and the LLM labels as they were shown."""
    by_id = {str(r["repo_id"]): r for r in rows}
    items = []
    for rid in repo_ids:
        row = by_id[rid]
        items.append({
            "repo_id": rid,
            "task_status": row.get("task_status"),
            "task_canonical": row.get("task_canonical"),
            "camera_roles": row.get("camera_roles") or {},
            "served_model": row.get("served_model"),
        })
    return {
        "schema": "robocensus.audit_sample/v1",
        "seed": seed,
        "n": len(items),
        "sample_id": sample_id(list(repo_ids), seed),
        "strata": dict(sorted(Counter(i["task_status"] for i in items).items())),
        "items": items,
    }


# --- sheet --------------------------------------------------------------------------------

def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _card(index: int, total: int, row: Mapping[str, Any]) -> str:
    rid = str(row["repo_id"])
    cams = list((row.get("cameras") or {}).keys())
    tasks = [str(t) for t in (row.get("tasks") or [])][:MAX_TASKS_SHOWN]
    n_tasks = row.get("n_tasks") or len(row.get("tasks") or [])
    excerpt = str(row.get("card_excerpt") or "")[:MAX_EXCERPT_CHARS]
    status = row.get("task_status")
    canonical = row.get("task_canonical")
    roles = row.get("camera_roles") or {}
    task_items = "".join(f"<li><q>{_esc(t)}</q></li>" for t in tasks) or "<li><em>none</em></li>"
    if n_tasks and n_tasks > len(tasks):
        task_items += f"<li><em>…and {int(n_tasks) - len(tasks)} more</em></li>"
    cam_items = ", ".join(f"<code>{_esc(c)}</code>" for c in cams) or "<em>none</em>"
    if status == "uninformative":
        ai_task = "<strong>Uninformative</strong>: the text does not say what the robot does."
    else:
        label = "Usable" if status == "usable" else "Several tasks" if status == "multi" else _esc(status)
        ai_task = f"<q><strong>{_esc(canonical)}</strong></q> <span class=\"pill\">{label}</span>"
    role_items = "".join(
        f"<li><code>{_esc(k)}</code> → <strong>{_esc(v)}</strong></li>" for k, v in sorted(roles.items())
    ) or "<li><em>no cameras</em></li>"
    excerpt_html = (
        f"<details><summary>Dataset card excerpt</summary><p class=\"excerpt\">{_esc(excerpt)}</p></details>"
        if excerpt else "<p class=\"muted\">No dataset card text.</p>"
    )
    n = index + 1
    return f"""
<article class="card" id="item-{n}" data-repo="{_esc(rid)}" data-status="{_esc(status)}" tabindex="-1"
 aria-labelledby="t-{n}">
 <h2 id="t-{n}"><span class="num">{n} / {total}</span>
  <a href="https://huggingface.co/datasets/{_esc(rid)}" target="_blank" rel="noopener noreferrer">{_esc(rid)}</a></h2>
 <div class="cols">
  <section class="facts" aria-label="What the dataset says">
   <h3>What the dataset says</h3>
   <dl>
    <dt>Robot type</dt><dd>{_esc(row.get("robot_type")) or "<em>not declared</em>"}</dd>
    <dt>Cameras</dt><dd>{cam_items}</dd>
    <dt>Original task text</dt><dd><ul>{task_items}</ul></dd>
   </dl>
   {excerpt_html}
  </section>
  <section class="ai" aria-label="What the AI answered">
   <h3>What the AI answered</h3>
   <dl>
    <dt>Task</dt><dd>{ai_task}</dd>
    <dt>Camera roles</dt><dd><ul>{role_items}</ul></dd>
   </dl>
  </section>
 </div>
 <fieldset class="q" data-q="task">
  <legend>Is the task label right? <span class="es">¿La etiqueta de tarea es correcta?</span>
   <kbd>1</kbd><kbd>2</kbd><kbd>3</kbd></legend>
  <label><input type="radio" name="task-{n}" value="correct"> Correct</label>
  <label><input type="radio" name="task-{n}" value="wrong"> Wrong</label>
  <label><input type="radio" name="task-{n}" value="cant_tell"> Can't tell</label>
 </fieldset>
 <fieldset class="q follow" data-q="text_informative" hidden>
  <legend>Does the original text say what the robot does?
   <span class="es">¿El texto original dice qué hace el robot?</span> <kbd>Y</kbd><kbd>N</kbd></legend>
  <label><input type="radio" name="inf-{n}" value="yes"> Yes</label>
  <label><input type="radio" name="inf-{n}" value="no"> No</label>
 </fieldset>
 <fieldset class="q" data-q="cameras">
  <legend>Are the camera roles right? <span class="es">¿Los roles de cámara son correctos?</span>
   <kbd>4</kbd><kbd>5</kbd><kbd>6</kbd></legend>
  <label><input type="radio" name="cam-{n}" value="correct"> Correct</label>
  <label><input type="radio" name="cam-{n}" value="wrong"> Wrong</label>
  <label><input type="radio" name="cam-{n}" value="cant_tell"> Can't tell</label>
 </fieldset>
 <label class="note">Note (optional) <span class="es">Nota (opcional)</span>
  <textarea name="note-{n}" rows="1" maxlength="500"></textarea></label>
</article>"""


def _script_json(data: Any) -> str:
    """JSON safe inside a <script> element: no '</', no HTML comment openers, no U+2028/9."""
    text = json.dumps(data, ensure_ascii=True, sort_keys=True)
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def render_sheet(rows: Sequence[Mapping[str, Any]], repo_ids: Sequence[str], seed: int) -> str:
    """The self-contained audit page for the given sample, in the given order."""
    by_id = {str(r["repo_id"]): r for r in rows}
    missing = [rid for rid in repo_ids if rid not in by_id]
    if missing:
        raise ValueError(f"sampled repo_ids not in the index: {missing[:5]}")
    total = len(repo_ids)
    cards = "".join(_card(i, total, by_id[rid]) for i, rid in enumerate(repo_ids))
    meta = {
        "schema": ANSWERS_SCHEMA,
        "seed": seed,
        "sample_id": sample_id(list(repo_ids), seed),
        "auditor": AUDITOR,
        "items": list(repo_ids),
    }
    template = SHEET_TEMPLATE.read_text(encoding="utf-8")
    # One pass, so Hub text that contains a placeholder is never expanded.
    values = {"TOTAL": str(total), "SEED": str(seed), "META_JSON": _script_json(meta), "CARDS": cards}
    return re.sub(r"\{\{(TOTAL|SEED|META_JSON|CARDS)\}\}", lambda m: values[m.group(1)], template)


def write_sheet(
    records_path: str | Path, out_dir: str | Path, n: int = DEFAULT_N, seed: int = DEFAULT_SEED
) -> Path:
    """Sample from census.jsonl, write `sample.json` and `sheet.html` into out_dir."""
    rows = load_jsonl(records_path)
    ids = sample(rows, n=n, seed=seed)
    if not ids:
        raise ValueError(f"{records_path}: no record has an LLM task_status to audit")
    out = Path(out_dir)
    meta = sample_meta(rows, ids, seed)
    _write_text(out / "sample.json", json.dumps(meta, indent=1, sort_keys=True) + "\n")
    sheet = out / "sheet.html"
    _write_text(sheet, render_sheet(rows, ids, seed))
    return sheet


# --- statistics ---------------------------------------------------------------------------

def _checked(a: Sequence[str], b: Sequence[str]) -> None:
    if len(a) != len(b):
        raise ValueError(f"the two label lists differ in length: {len(a)} vs {len(b)}")
    if not a:
        raise ValueError("agreement is undefined for empty label lists")


def raw_agreement(a: Sequence[str], b: Sequence[str]) -> float:
    """The fraction of positions where the two raters chose the same label."""
    _checked(a, b)
    return sum(1 for x, y in zip(a, b) if x == y) / len(a)


def _expected_agreement(a: Sequence[str], b: Sequence[str]) -> float:
    ma, mb, n = Counter(a), Counter(b), len(a)
    return sum((ma[c] / n) * (mb[c] / n) for c in set(ma) | set(mb))


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    """Cohen's kappa: (po - pe) / (1 - pe). When pe is 1, 1.0 on full agreement, else 0.0."""
    _checked(a, b)
    po = raw_agreement(a, b)
    pe = _expected_agreement(a, b)
    if pe == 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def wilson_ci(successes: int, n: int, z: float = WILSON_Z) -> tuple[float, float] | None:
    """Wilson score interval for a proportion; None when n is 0."""
    if n == 0:
        return None
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


# --- score --------------------------------------------------------------------------------

def _validate_answers(meta: Mapping[str, Any], answers: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    if answers.get("schema") != ANSWERS_SCHEMA:
        raise ValueError(f"answers file schema must be {ANSWERS_SCHEMA!r}")
    if answers.get("sample_id") != meta.get("sample_id") or answers.get("seed") != meta.get("seed"):
        raise ValueError("answers belong to a different sample (sample_id or seed differ)")
    expected = {it["repo_id"] for it in meta["items"]}
    by_id: dict[str, Mapping[str, Any]] = {}
    for ans in answers.get("answers") or []:
        rid = ans.get("repo_id")
        if rid not in expected:
            raise ValueError(f"answer for {rid!r}, which is not in the sample")
        if rid in by_id:
            raise ValueError(f"two answers for {rid!r}")
        for key, allowed in (("task", VERDICTS), ("cameras", VERDICTS), ("text_informative", INFORMATIVE)):
            value = ans.get(key)
            if value is not None and value not in allowed:
                raise ValueError(f"{rid}: {key} must be one of {allowed} or null, got {value!r}")
        by_id[rid] = ans
    return by_id


def _verdict_field(values: Sequence[str | None], kappa_reason: str) -> dict[str, Any]:
    counts = Counter(values)
    correct, wrong = counts["correct"], counts["wrong"]
    decided = correct + wrong
    ci = wilson_ci(correct, decided)
    return {
        "correct": correct,
        "wrong": wrong,
        "cant_tell": counts["cant_tell"],
        "unanswered": counts[None],
        "n_decided": decided,
        "raw_agreement": None if decided == 0 else correct / decided,
        "ci95": None if ci is None else [round(ci[0], 4), round(ci[1], 4)],
        "kappa": {"applicable": False, "value": None, "reason": kappa_reason},
    }


def _binary(status: str | None) -> str | None:
    if status in ("usable", "multi"):
        return "informative"
    if status == "uninformative":
        return "uninformative"
    return None


def _human_status(llm: str, ans: Mapping[str, Any]) -> str | None:
    verdict = ans.get("task")
    if verdict == "correct":
        return llm
    if verdict != "wrong":
        return None
    informative = ans.get("text_informative")
    if informative == "yes":
        return "informative"
    if informative == "no":
        return "uninformative"
    # "Wrong" on an uninformative label can only mean the text was informative.
    return "informative" if llm == "uninformative" else None


def _status_kappa(meta: Mapping[str, Any], by_id: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    llm_labels: list[str] = []
    human_labels: list[str] = []
    excluded_undecided = 0
    for item in meta["items"]:
        llm = _binary(item.get("task_status"))
        ans = by_id.get(item["repo_id"])
        if llm is None or ans is None:
            continue
        human = _human_status(llm, ans)
        if human is None:
            excluded_undecided += 1
            continue
        llm_labels.append(llm)
        human_labels.append(human)
    n = len(llm_labels)
    out: dict[str, Any] = {"categories": ["informative", "uninformative"], "n": n,
                           "excluded_undecided": excluded_undecided}
    if n == 0:
        out["kappa"] = {"applicable": False, "value": None, "n": 0, "unstable": True,
                        "reason": "no item has both an LLM status and a derivable human status"}
        return out
    out["raw_agreement"] = raw_agreement(llm_labels, human_labels)
    ci = wilson_ci(sum(1 for a, b in zip(llm_labels, human_labels) if a == b), n)
    out["ci95"] = [round(ci[0], 4), round(ci[1], 4)] if ci else None
    pe = _expected_agreement(llm_labels, human_labels)
    reasons = []
    if pe == 1.0:
        out["kappa"] = {"applicable": False, "value": None, "n": n, "unstable": True,
                        "reason": "both raters used one single category, so kappa is undefined"}
        return out
    if n < KAPPA_MIN_N:
        reasons.append(f"only {n} items (< {KAPPA_MIN_N})")
    top_share = max(max(Counter(labels).values()) / n for labels in (llm_labels, human_labels))
    if top_share > KAPPA_MAX_PREVALENCE:
        reasons.append(f"one category above {KAPPA_MAX_PREVALENCE:.0%} of labels (kappa paradox)")
    out["kappa"] = {
        "applicable": True,
        "value": round(cohen_kappa(llm_labels, human_labels), 4),
        "n": n,
        "unstable": bool(reasons),
        "reason": "; ".join(reasons) or None,
    }
    return out


def _auditor(answers: Mapping[str, Any]) -> str:
    """Who judged: the sheet stamps "human (builder)"; an agent audit must say it is not human."""
    who = answers.get("auditor")
    if not isinstance(who, str) or not who.strip() or len(who) > 120:
        return AUDITOR
    return who.strip()


def score(meta: Mapping[str, Any], answers: Mapping[str, Any], date: str | None = None) -> dict[str, Any]:
    """Agreement per field from the auditor's answers on a sample."""
    by_id = _validate_answers(meta, answers)
    items = meta["items"]
    task_values = [by_id.get(it["repo_id"], {}).get("task") for it in items]
    cam_values = [by_id.get(it["repo_id"], {}).get("cameras") for it in items]
    verdict_reason = (
        "not applicable: the auditor judges the AI's whole answer as right or wrong, so there is "
        "no second set of category labels; raw agreement with its Wilson interval is the measure"
    )
    return {
        "schema": AUDIT_SCHEMA,
        "n_sampled": len(items),
        "n_answered": sum(1 for it in items if it["repo_id"] in by_id),
        "seed": meta["seed"],
        "sample_id": meta["sample_id"],
        "auditor": _auditor(answers),
        "human_auditor": _auditor(answers).startswith("human"),
        "date": date or _dt.date.today().isoformat(),
        "served_models": dict(sorted(Counter(str(it.get("served_model")) for it in items).items())),
        "fields": {
            "task_label": _verdict_field(task_values, verdict_reason),
            "camera_roles": _verdict_field(cam_values, verdict_reason),
            "task_status": _status_kappa(meta, by_id),
        },
    }


def _pct(value: float | None) -> str:
    return "not measured" if value is None else f"{value * 100:.1f} %"


def _ci(ci: Sequence[float] | None) -> str:
    return "—" if not ci else f"{ci[0] * 100:.1f}–{ci[1] * 100:.1f} %"


def render_markdown(result: Mapping[str, Any]) -> str:
    f = result["fields"]
    title = "human audit" if result.get("human_auditor") else "agent audit (not human)"
    lines = [
        f"# RoboCensus {title}",
        "",
        f"- Auditor: {result['auditor']}",
        f"- Date: {result['date']}",
        f"- Seed: {result['seed']} · sample id `{result['sample_id']}`",
        f"- Items: {result['n_answered']} answered of {result['n_sampled']} sampled",
        "",
        "| Field | Correct | Wrong | Can't tell | Unanswered | Agreement | Wilson 95 % CI |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, name in (("task_label", "Task label"), ("camera_roles", "Camera roles")):
        x = f[key]
        lines.append(
            f"| {name} | {x['correct']} | {x['wrong']} | {x['cant_tell']} | {x['unanswered']} | "
            f"{_pct(x['raw_agreement'])} | {_ci(x['ci95'])} |"
        )
    st = f["task_status"]
    k = st["kappa"]
    lines += ["", "## Task status (informative vs uninformative)", ""]
    if k["applicable"]:
        lines.append(
            f"Cohen's kappa {k['value']:.3f} on {k['n']} items; raw agreement "
            f"{_pct(st.get('raw_agreement'))} (Wilson 95 % CI {_ci(st.get('ci95'))})."
        )
        if k["unstable"]:
            lines.append(f"Kappa is unstable here: {k['reason']}.")
    else:
        lines.append(f"Kappa not computed: {k['reason']}.")
    lines += [
        "",
        "Kappa is not computed for the task label and camera roles: the auditor judges the AI's",
        "answer as right or wrong, so there is no second set of category labels.",
        "",
    ]
    return "\n".join(lines)


def write_score(sample_path: str | Path, answers_path: str | Path, out_dir: str | Path) -> Path:
    meta = json.loads(Path(sample_path).read_text(encoding="utf-8"))
    answers = json.loads(Path(answers_path).read_text(encoding="utf-8"))
    result = score(meta, answers)
    out = Path(out_dir)
    path = out / "audit.json"
    _write_text(path, json.dumps(result, indent=1, sort_keys=True) + "\n")
    _write_text(out / "audit.md", render_markdown(result))
    return path


# --- compare two auditors ----------------------------------------------------------------

COMPARE_SCHEMA = "robocensus.audit_compare/v1"
COMPARED = (("task_label", "task"), ("camera_roles", "cameras"))


def compare(meta: Mapping[str, Any], a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
    """How often two auditors give the same verdict on the same seeded sample, per field.

    Items either auditor left unanswered are skipped. Neither auditor is ground truth.
    """
    by_a, by_b = _validate_answers(meta, a), _validate_answers(meta, b)
    fields: dict[str, Any] = {}
    for field, key in COMPARED:
        pairs = [(str(it["repo_id"]), by_a[rid].get(key), by_b[rid].get(key))
                 for it in meta.get("items") or [] for rid in [str(it["repo_id"])]
                 if rid in by_a and rid in by_b and by_a[rid].get(key) and by_b[rid].get(key)]
        va, vb = [p[1] for p in pairs], [p[2] for p in pairs]
        same = sum(1 for x, y in zip(va, vb) if x == y)
        ci = wilson_ci(same, len(pairs))
        fields[field] = {
            "n": len(pairs), "same": same, "raw_agreement": round(same / len(pairs), 4) if pairs else None,
            "ci95": None if ci is None else [round(ci[0], 4), round(ci[1], 4)],
            "kappa": round(cohen_kappa(va, vb), 3) if pairs else None,
            "disagreements": [{"repo_id": rid, "a": x, "b": y} for rid, x, y in pairs if x != y],
        }
    return {"schema": COMPARE_SCHEMA, "seed": meta.get("seed"), "sample_id": meta.get("sample_id"),
            "auditors": [_auditor(a), _auditor(b)], "fields": fields,
            "note": "agreement between two auditors on the same items; neither is ground truth"}


# --- cli ----------------------------------------------------------------------------------

def _cmd(args: argparse.Namespace) -> int:
    if args.audit_cmd == "sample":
        rows = load_jsonl(args.robocensus)
        ids = sample(rows, n=args.n, seed=args.seed)
        meta = sample_meta(rows, ids, args.seed)
        path = Path(args.out_dir) / "sample.json"
        _write_text(path, json.dumps(meta, indent=1, sort_keys=True) + "\n")
        print(f"sampled {meta['n']} items (seed {args.seed}, strata {meta['strata']}) -> {path}")
    elif args.audit_cmd == "sheet":
        sheet = write_sheet(args.robocensus, args.out_dir, n=args.n, seed=args.seed)
        print(f"audit sheet -> {sheet}  (open it in a browser; answers download as audit_answers.json)")
    elif args.audit_cmd == "compare":
        meta = json.loads(Path(args.sample).read_text(encoding="utf-8"))
        res = compare(meta, *(json.loads(Path(f).read_text(encoding="utf-8")) for f in (args.a, args.b)))
        _write_text(Path(args.out), json.dumps(res, indent=1, sort_keys=True) + "\n")
        for field, r in res["fields"].items():
            print(f"{field}: same verdict on {r['same']} of {r['n']}, Cohen's kappa {r['kappa']}")
        print(f"-> {args.out}")
    else:
        path = write_score(args.sample, args.answers, args.out_dir)
        print(render_markdown(json.loads(path.read_text(encoding="utf-8"))))
        print(f"-> {path}")
    return 0


def add_parser(sub: Any) -> None:
    p = sub.add_parser("audit", help="human audit of the LLM fields: sample, sheet, score")
    asub = p.add_subparsers(dest="audit_cmd", required=True)
    for name, helptext in (("sample", "write a seeded, stratified sample (sample.json)"),
                           ("sheet", "write sample.json and the HTML audit sheet")):
        q = asub.add_parser(name, help=helptext)
        q.add_argument("--robocensus", default="data/census.jsonl", help="index file (default: %(default)s)")
        q.add_argument("--n", type=int, default=DEFAULT_N, help="sample size (default: %(default)s)")
        q.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed (default: %(default)s)")
        q.add_argument("--out-dir", default="data/audit", help="output folder (default: %(default)s)")
    s = asub.add_parser("score", help="agreement and kappa from audit_answers.json")
    s.add_argument("--sample", default="data/audit/sample.json")
    s.add_argument("--answers", default="data/audit/audit_answers.json")
    s.add_argument("--out-dir", default="data/audit")
    c = asub.add_parser("compare", help="agreement between two auditors' answers on the same sample")
    c.add_argument("--sample", default="data/audit/sample.json")
    c.add_argument("--a", required=True, help="first answers file")
    c.add_argument("--b", required=True, help="second answers file")
    c.add_argument("--out", required=True, help="write the comparison JSON here")
    p.set_defaults(func=_cmd)
