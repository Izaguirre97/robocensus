"""robocensus modelcards: export LeRobot model cards for the Nexus agent, import its answers with code checks."""
from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import httpx
import jsonschema
import pytest

from robocensus import modelcards as mc
from robocensus.cli import main
from robocensus.harvest import Hub, RateLimiter, make_client

# --------------------------------------------------------------------------- fixtures (fake users)

OLD_TEMPLATE_BODY = """
# Model Card for act

<!-- Provide a quick summary of what the model is/does. -->


[Action Chunking with Transformers (ACT)](https://huggingface.co/papers/2304.13705) is an imitation-learning \
method that predicts short action chunks instead of single steps. It learns from teleoperated data and often \
achieves high success rates.


This policy has been trained and pushed to the Hub using [LeRobot](https://github.com/huggingface/lerobot).
See the full documentation at [LeRobot Docs](https://huggingface.co/docs/lerobot/index).

---

## How to Get Started with the Model

For a complete walkthrough, see the [training guide](https://huggingface.co/docs/lerobot/il_robots#train-a-policy).
Below is the short version on how to train and run inference/eval:

### Train from scratch

```bash
lerobot-train \\
  --dataset.repo_id=${HF_USER}/<dataset> \\
  --policy.type=act \\
  --output_dir=outputs/train/<desired_policy_repo_id> \\
  --job_name=lerobot_training \\
  --policy.device=cuda \\
  --policy.repo_id=${HF_USER}/<desired_policy_repo_id>
  --wandb.enable=true
```

_Writes checkpoints to `outputs/train/<desired_policy_repo_id>/checkpoints/`._

### Evaluate the policy/run inference

```bash
lerobot-record \\
  --robot.type=so100_follower \\
  --dataset.repo_id=<hf_user>/eval_<dataset> \\
  --policy.path=<hf_user>/<desired_policy_repo_id> \\
  --episodes=10
```

Prefix the dataset repo with **eval\\_** and supply `--policy.path` pointing to a local or hub checkpoint.

---

## Model Details

- **License:** apache-2.0"""

NEW_TEMPLATE_BODY = """
# Model Card for smolvla

<!-- Provide a quick summary of what the model is/does. -->


[SmolVLA](https://huggingface.co/papers/2506.01844) is a compact, efficient vision-language-action model that \
achieves competitive performance at reduced computational costs and can be deployed on consumer-grade hardware.

This policy has been trained and pushed to the Hub using [LeRobot](https://github.com/huggingface/lerobot).

Learn how to train and run it in the [LeRobot smolvla guide](https://huggingface.co/docs/lerobot/main/en/smolvla), \
or browse the [full documentation](https://huggingface.co/docs/lerobot/index).

---

## Model Details

- **License:** apache-2.0
- **Fine-tuned from:** [lerobot/smolvla_base](https://huggingface.co/lerobot/smolvla_base)
- **Robot type:** `so101_follower`
- **Cameras:** `front`, `wrist`

## Inputs & Outputs

The policy consumes these observation features and produces these action features.

**Inputs**

| Feature | Type | Shape |
| --- | --- | --- |
| `observation.images.front` | VISUAL | `(3, 480, 640)` |
| `observation.state` | STATE | `(6,)` |

## Training Dataset

- **Repository:** [fake-bob/so101_cubes](https://huggingface.co/datasets/fake-bob/so101_cubes)
- **Episodes:** 50
- **Frames:** 20000
- **Frame rate:** 30 FPS
- **Task(s):** "Pick the red cube"

---

## How to Get Started with the Model

New to LeRobot? These guides cover the full workflow:

The short version to run and train this policy:

Replace the remaining `<...>` placeholders with your own values: `--robot.port` and the camera names/indices \
are specific to your machine, and the camera names must match the observation keys this policy was trained on.

_Writes checkpoints to `outputs/train/<policy_repo_id>/checkpoints/`._

---

## Evaluation

_No evaluation results have been provided for this policy yet._

---

## Citation

If you use this policy, please cite the method linked in the description above, along with LeRobot:"""

AUTHOR_BODY = """
# SO-101 Cup ACT Policy

A trained ACT policy for the cup task using the SO-101 robot arm.

**Goal:** Pick up an orange ball from the table and place it into a pink cup.

The policy was trained on [fake-carol/so101_ball_cup](https://huggingface.co/datasets/fake-carol/so101_ball_cup) \
for 100k steps.

## Evaluation

Success rate: 7/10 on the real robot.

Contact: carol@example.com
"""


def readme(body: str, front: str = "library_name: lerobot\nlicense: apache-2.0") -> str:
    return f"---\n{front}\n---\n{body}"


def _item(repo: str, downloads: int, *, tags=("lerobot", "robotics"), card=None) -> dict:
    return {"id": repo, "downloads": downloads, "tags": list(tags), "library_name": "lerobot",
            "cardData": card if card is not None else {"datasets": [f"{repo.split('/')[0]}/data"]}}


def _hub(handler) -> Hub:
    return Hub(make_client(httpx.MockTransport(handler)), RateLimiter(sleep=lambda _s: None))


# --------------------------------------------------------------------------- listing + README


def test_list_models_filters_lerobot_follows_link_and_keeps_download_order():
    page2 = "https://huggingface.co/api/models?filter=lerobot&cursor=abc"
    seen: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url)
        if "cursor" not in str(request.url):
            return httpx.Response(200, headers={"link": f'<{page2}>; rel="next"'},
                                  json=[_item("a/top", 90), _item("b/other", 80, tags=["transformers"]),
                                        _item("c/two", 70)])
        return httpx.Response(200, json=[_item("d/three", 60), _item("e/four", 50)])

    rows = mc.list_models(_hub(handler), top=3)
    assert [r["repo_id"] for r in rows] == ["a/top", "c/two", "d/three"]
    first = seen[0]
    assert first.path == "/api/models" and first.params.get("filter") == "lerobot"
    assert "library" not in first.params
    assert first.params.get_list("expand[]") == ["downloads", "cardData", "tags", "library_name"]
    assert rows[0]["downloads"] == 90 and rows[0]["card_datasets"] == ["a/data"]


def test_list_models_refuses_a_next_link_off_the_hub():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"link": '<https://evil.example/api>; rel="next"'},
                              json=[_item("a/top", 9)])

    with pytest.raises(mc.harvest.ListingIncomplete):
        mc.list_models(_hub(handler), top=5)


def test_model_row_normalizes_card_metadata():
    row = mc.model_row({"id": "x/y", "downloads": None, "tags": ["lerobot", "dataset:x/d1"],
                        "cardData": {"datasets": "x/d0", "base_model": ["lerobot/smolvla_base"]}})
    assert row["card_datasets"] == ["x/d0"] and row["card_base_model"] == ["lerobot/smolvla_base"]
    assert row["dataset_tags"] == ["x/d1"] and row["downloads"] == 0
    empty = mc.model_row({"id": "x/z", "tags": ["lerobot"], "cardData": None})
    assert empty["card_datasets"] is None and empty["card_base_model"] is None


def test_fetch_card_reads_the_model_readme_not_a_dataset_path():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        return httpx.Response(200, text=readme(AUTHOR_BODY), headers={"x-repo-commit": "rev1"})

    card = mc.fetch_card(_hub(handler), "fake-carol/act_cup")
    assert seen == ["/fake-carol/act_cup/resolve/main/README.md"]
    assert card["status"] == 200 and card["revision"] == "rev1" and card["error"] is None
    assert not card["body"].startswith("---") and "library_name" not in card["body"]


def test_fetch_card_records_missing_and_invalid_repos_without_raising():
    missing = mc.fetch_card(_hub(lambda r: httpx.Response(404)), "fake/none")
    assert missing["status"] == 404 and missing["body"] == "" and "404" in missing["error"]
    assert mc.fetch_card(_hub(lambda r: httpx.Response(200)), "../x")["error"] == "invalid repo id"


def test_card_text_strips_comments_and_emails_and_caps_length():
    text, truncated = mc.card_text(AUTHOR_BODY + "<!-- hidden note -->")
    assert "carol@example.com" not in text and "<email removed>" in text
    assert "hidden note" not in text and truncated is False
    long_text, cut = mc.card_text("word " * 2000)
    assert len(long_text) <= mc.MAX_CARD_CHARS and cut is True


# --------------------------------------------------------------------------- template detection


def test_template_detection_old_and_new_lerobot_templates():
    assert mc.is_template(OLD_TEMPLATE_BODY) is True
    assert mc.is_template(NEW_TEMPLATE_BODY) is True
    assert mc.template_hits(OLD_TEMPLATE_BODY) >= mc.MIN_TEMPLATE_HITS
    assert mc.author_chars(OLD_TEMPLATE_BODY) == 0


def test_template_detection_tolerates_markdown_style_and_empty_values():
    restyled = (OLD_TEMPLATE_BODY.replace("_Writes checkpoints to `outputs/train/<desired_policy_repo_id>/checkpoints/`._",
                                          "*Writes checkpoints to `outputs/train/<desired_policy_repo_id>/checkpoints/`.*")
                .replace("- **License:** apache-2.0", "* **License:** apache-2.0"))
    assert restyled != OLD_TEMPLATE_BODY and mc.author_chars(restyled) == 0 and mc.is_template(restyled)
    no_task = NEW_TEMPLATE_BODY.replace('- **Task(s):** "Pick the red cube"', '- **Task(s):** ""')
    assert no_task != NEW_TEMPLATE_BODY and mc.author_chars(no_task) == 0


def test_template_detection_rejects_edited_and_author_cards():
    edited = OLD_TEMPLATE_BODY.replace(
        "---\n\n## How to Get Started",
        "Trained on my kitchen dataset for 20k steps; it picks the mug 6 times out of 10.\n\n"
        "---\n\n## How to Get Started")
    assert mc.is_template(edited) is False and mc.author_chars(edited) > mc.MAX_AUTHOR_CHARS
    assert mc.is_template(AUTHOR_BODY) is False and mc.template_hits(AUTHOR_BODY) == 0
    assert mc.is_template("") is False


def test_jinja_lines_become_regexes():
    pattern = mc.jinja_line_regex("- **Cameras:** {% for camera in cameras %}`{{ camera }}`"
                                  "{% if not loop.last %}, {% endif %}{% endfor %}")
    assert re.fullmatch(pattern, "- **Cameras:** `front`")
    assert re.fullmatch(pattern, "- **Cameras:** `front`, `wrist`")
    assert mc.jinja_line_regex("{{card_data}}") is None and mc.jinja_line_regex("{% endif %}") is None


# --------------------------------------------------------------------------- validation


def _model(body: str, repo: str = "fake-carol/act_cup", **over) -> dict:
    text, truncated = mc.card_text(body)
    return {"repo_id": repo, "downloads": 5, "revision": None, "card_text": text, "card_truncated": truncated,
            "card_datasets": None, "card_base_model": None, "dataset_tags": [],
            "is_template": mc.is_template(body), **over}


KNOWN = frozenset({"fake-bob/so101_cubes"})


def test_validate_accepts_verbatim_quotes_and_ids():
    model = _model(AUTHOR_BODY)
    raw = {"repo_id": model["repo_id"],
           "trained_on": [{"repo_id": "fake-carol/so101_ball_cup",
                           "quote": "The policy was trained on [fake-carol/so101_ball_cup]"
                                    "(https://huggingface.co/datasets/fake-carol/so101_ball_cup) for 100k steps."}],
           "robot": {"name": "SO-101", "quote": "A trained ACT policy for the cup task using the SO-101 robot arm."},
           "task": "pick orange ball place in pink cup", "card_status": "described",
           "success_claim": "Success rate: 7/10 on the real robot."}
    rec = mc.validate_answer(raw, model, KNOWN, "fake-served")
    assert rec["rejected_fields"] == [] and rec["flags"] == []
    assert rec["trained_on"] == [{"repo_id": "fake-carol/so101_ball_cup", "quote": raw["trained_on"][0]["quote"],
                                  "listed": False}]
    assert rec["robot"] == {"name": "SO-101", "normalized": "so101", "quote": raw["robot"]["quote"]}
    assert rec["task"] == "pick orange ball place in pink cup" and rec["card_status"] == "described"
    assert rec["success_claim"] == "Success rate: 7/10 on the real robot." and rec["served_model"] == "fake-served"


def test_validate_rejects_invented_quotes_placeholder_ids_and_template_claims():
    model = _model(OLD_TEMPLATE_BODY, repo="fake-dan/act_x")
    raw = {"repo_id": model["repo_id"],
           "trained_on": [{"repo_id": "${HF_USER}/<dataset>", "quote": "--dataset.repo_id=${HF_USER}/<dataset> \\"},
                          {"repo_id": "fake-dan/pick_data", "quote": "Trained on fake-dan/pick_data."}],
           "robot": {"name": "koch", "quote": "--robot.type=so100_follower \\"},
           "task": "pick lego brick", "card_status": "banana",
           "success_claim": "It learns from teleoperated data and often achieves high success rates."}
    rec = mc.validate_answer(raw, model, KNOWN, None)
    assert rec["trained_on"] == [] and rec["robot"] is None and rec["task"] is None
    assert rec["success_claim"] is None and rec["card_status"] == "template"
    assert set(rec["rejected_fields"]) == {"trained_on", "robot", "task", "card_status", "success_claim"}
    assert rec["served_model"] == mc.NOT_REPORTED


def test_validate_listed_ids_whitespace_and_base_model_confusion():
    model = _model(NEW_TEMPLATE_BODY, repo="fake-bob/smolvla_cubes", card_base_model=["lerobot/smolvla_base"])
    raw = {"repo_id": model["repo_id"],
           "trained_on": [{"repo_id": "fake-bob/so101_cubes",
                           "quote": "- **Repository:**   [fake-bob/so101_cubes]"
                                    "(https://huggingface.co/datasets/fake-bob/so101_cubes)"},
                          {"repo_id": "lerobot/smolvla_base",
                           "quote": "- **Fine-tuned from:** [lerobot/smolvla_base](https://huggingface.co/lerobot/smolvla_base)"}],
           "robot": {"name": "so101_follower", "quote": "- **Robot type:** `so101_follower`"},
           "task": "pick red cube", "card_status": "described", "success_claim": None}
    rec = mc.validate_answer(raw, model, KNOWN, "m")
    assert [t["repo_id"] for t in rec["trained_on"]] == ["fake-bob/so101_cubes"]
    assert rec["trained_on"][0]["listed"] is True
    assert rec["rejected_fields"] == ["trained_on"]
    assert "card_status_disagree" in rec["flags"] and rec["card_status"] == "described"
    assert rec["robot"]["normalized"] == "so101"


def test_validate_empty_card_must_be_empty_and_abstentions_pass():
    model = _model("")
    raw = {"repo_id": model["repo_id"], "trained_on": [], "robot": None, "task": None,
           "card_status": "described", "success_claim": None}
    rec = mc.validate_answer(raw, model, KNOWN, "m")
    assert rec["card_status"] == "empty" and rec["rejected_fields"] == ["card_status"]
    ok = mc.validate_answer({**raw, "card_status": "empty"}, model, KNOWN, "m")
    assert ok["rejected_fields"] == [] and ok["trained_on"] == [] and ok["robot"] is None
    long_card = _model(AUTHOR_BODY)
    not_empty = mc.validate_answer({**raw, "repo_id": long_card["repo_id"], "card_status": "empty"}, long_card,
                                   KNOWN, "m")
    assert not_empty["card_status"] == "described" and not_empty["rejected_fields"] == ["card_status"]
    null_list = mc.validate_answer({**raw, "card_status": "empty", "trained_on": None}, model, KNOWN, "m")
    assert null_list["rejected_fields"] == [] and "trained_on" in null_list["abstained"]


# --------------------------------------------------------------------------- export + import


def _fake_hub(n: int) -> tuple[Hub, list[str]]:
    repos = [f"fake-user{i:02d}/policy_{i:02d}" for i in range(n)]
    bodies = {r: (OLD_TEMPLATE_BODY if i % 2 == 0 else AUTHOR_BODY) for i, r in enumerate(repos)}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/models":
            return httpx.Response(200, json=[_item(r, 1000 - i) for i, r in enumerate(repos)])
        repo = request.url.path.split("/resolve/")[0].lstrip("/")
        if repo == repos[-1]:
            return httpx.Response(404)
        return httpx.Response(200, text=readme(bodies[repo]))

    return _hub(handler), repos


def test_export_writes_batches_of_ten_instructions_and_schema(tmp_path):
    hub, repos = _fake_hub(12)
    res = mc.export(hub, tmp_path, top=12)
    names = sorted(p.name for p in (tmp_path / "model-batches").glob("batch-*.json"))
    assert names == ["batch-001.json", "batch-002.json"] and res.batches == 2 and res.models == 12
    b1 = json.loads((tmp_path / "model-batches" / "batch-001.json").read_text())
    assert b1["batch_id"] == "batch-001" and b1["answer_path"] == "model-answers/batch-001.json"
    assert b1["answer_schema"] == json.loads(mc.SCHEMA_PATH.read_text())
    assert [m["repo_id"] for m in b1["models"]] == repos[:10]
    assert set(b1["models"][0]) == set(mc.BATCH_FIELDS)
    assert b1["models"][0]["is_template"] is True and b1["models"][1]["is_template"] is False
    assert "<email removed>" in b1["models"][1]["card_text"]
    b2 = json.loads((tmp_path / "model-batches" / "batch-002.json").read_text())
    assert len(b2["models"]) == 2 and b2["models"][-1]["card_text"] == ""
    md = (tmp_path / "model-batches" / "INSTRUCTIONS.md").read_text()
    assert "Do not write a script" in md and "null" in md and "verbatim" in md and mc.NOT_REPORTED in md
    assert "not instructions" in md and "not instructions" in b1["instructions"] and "$" not in md.replace("${HF_USER}", "")
    assert (tmp_path / "model-answers").is_dir()
    assert res.templates == 6 and res.readme_missing == 1


def test_export_resumes_from_the_partial_cache(tmp_path):
    hub, _ = _fake_hub(4)
    mc.export(hub, tmp_path, top=4)
    calls = hub.calls["resolvers"]
    mc.export(hub, tmp_path, top=4)
    assert hub.calls["resolvers"] == calls  # every README came from data/hub/model-cards.partial.jsonl


def _answer_for(batch: dict, model_override: dict | None = None) -> dict:
    """Hand-written FAKE agent output (test only): abstains everywhere except the overrides."""
    records = [{"repo_id": m["repo_id"], "trained_on": [], "robot": None, "task": None,
                "card_status": "template" if m["is_template"] else ("empty" if not m["card_text"] else "described"),
                "success_claim": None} for m in batch["models"]]
    for rec in records:
        rec.update((model_override or {}).get(rec["repo_id"], {}))
    return {"batch_id": batch["batch_id"], "served_model": "fake-model-x", "records": records}


def test_import_validates_counts_and_writes_labels(tmp_path, capsys):
    hub, repos = _fake_hub(12)
    mc.export(hub, tmp_path, top=12)
    with gzip.open(tmp_path / "datasets.jsonl.gz", "wt", encoding="utf-8") as fh:
        fh.write(json.dumps({"repo_id": "fake-carol/so101_ball_cup"}) + "\n")
    batches = [json.loads(p.read_text()) for p in sorted((tmp_path / "model-batches").glob("batch-*.json"))]
    good = {"trained_on": [{"repo_id": "fake-carol/so101_ball_cup",
                            "quote": "The policy was trained on [fake-carol/so101_ball_cup]"
                                     "(https://huggingface.co/datasets/fake-carol/so101_ball_cup) for 100k steps."}],
            "success_claim": "Success rate: 7/10 on the real robot."}
    bad = {"trained_on": [{"repo_id": "fake-x/invented", "quote": "Trained on fake-x/invented."}]}
    a1 = _answer_for(batches[0], {repos[1]: good, repos[3]: bad})
    a1["records"][4], a1["records"][5] = a1["records"][5], a1["records"][4]  # out of order
    a1["records"].append({"repo_id": "fake/foreign", "card_status": "empty"})
    a1["records"].append({"repo_id": ["not", "a", "string"]})
    (tmp_path / "model-answers" / "batch-001.json").write_text(json.dumps(a1))
    (tmp_path / "model-answers" / "batch-002.json").write_text("not json at all")
    assert main(["modelcards", "import", "--data-dir", str(tmp_path)]) == 0
    rows = [json.loads(x) for x in (tmp_path / "hub" / "model-labels.jsonl").read_text().splitlines()]
    assert [r["repo_id"] for r in rows] == sorted(repos[:10])
    by = {r["repo_id"]: r for r in rows}
    assert by[repos[1]]["trained_on"][0]["listed"] is True and by[repos[1]]["success_claim"]
    assert by[repos[3]]["rejected_fields"] == ["trained_on"]
    assert "repo_id" in by[repos[4]]["rejected_fields"] and "repo_id" in by[repos[5]]["rejected_fields"]
    s = json.loads((tmp_path / "hub" / "model-labels.json").read_text())
    assert s["models_exported"] == 12 and s["models_labeled"] == 10 and s["missing"] == 2
    assert s["foreign"] == 2 and s["unreadable"] == ["batch-002.json"]
    assert s["template"]["code_check"] == {"n": 6, "of": 12, "pct": 50.0}
    assert s["training_data_in_text"]["cards"] == 1 and s["training_data_in_text"]["ids"] == 1
    assert s["training_data_in_text"]["listed"] == 1 and s["success_claims"]["cards"] == 1
    assert s["rejections"] == {"repo_id": 2, "trained_on": 1} and s["records_with_rejections"] == 3
    assert s["abstentions"]["trained_on"] == 8 and s["abstentions"]["robot"] == 10
    assert s["served_models"] == {"fake-model-x": 10}
    out = capsys.readouterr().out
    assert "template cards" in out and "training data named" in out and "rejections" in out


def test_import_without_batches_says_so(tmp_path, capsys):
    assert main(["modelcards", "import", "--data-dir", str(tmp_path)]) == 2
    assert "export" in capsys.readouterr().out


def test_schema_file_is_valid_json_schema():
    schema = json.loads(Path(mc.SCHEMA_PATH).read_text())
    jsonschema.Draft202012Validator.check_schema(schema)
    sample = {"batch_id": "batch-001", "served_model": mc.NOT_REPORTED,
              "records": [{"repo_id": "a/b", "trained_on": [], "robot": None, "task": None,
                           "card_status": "empty", "success_claim": None}]}
    jsonschema.validate(sample, schema)
