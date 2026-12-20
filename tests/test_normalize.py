"""Normalizer: batching, strict prompt, validation before writing, resumable output. No network."""
from __future__ import annotations

import json

from conftest import FakeEndpoint, load_jsonl

from robocensus.index import build_index
from robocensus.llm import LlmClient
from robocensus.normalize import SYSTEM_PROMPT, build_messages, facts_subset, normalize


def labeler(body):
    """Fake LLM: labels each dataset; adds a hallucinated camera and a license to check the validator."""
    datasets = json.loads(body["messages"][1]["content"])["datasets"]
    out = []
    for d in datasets:
        informative = any(len(t.split()) >= 2 for t in d["tasks"])
        roles = {k: ("wrist" if "wrist" in k or "gripper" in k else "scene") for k in d["cameras"]}
        roles["observation.images.hallucinated"] = "scene"
        out.append({"repo_id": d["repo_id"], "task_status": "usable" if informative else "uninformative",
                    "task_canonical": d["tasks"][0].lower() if informative else None,
                    "skill": "fold" if "towel" in " ".join(d["tasks"]) else "pick_place",
                    "objects": [], "camera_roles": roles, "embodiment": None, "flags": [], "license": "mit"})
    return 200, json.dumps({"records": out}), {}


def make_client(tmp_path, ep, mode="live"):
    return LlmClient(mode=mode, cassette_dir=tmp_path / "cassettes", transport=ep.transport, env={},
                     sleep=lambda s: None)


def test_prompt_is_strict():
    for phrase in ("ONE JSON object", "uninformative", "task_canonical=null", "pick_place", "spelled exactly",
                   "Do not output a license"):
        assert phrase in SYSTEM_PROMPT


def test_facts_subset_limits():
    fact = {"repo_id": "a/b", "tasks": [f"t{i}" for i in range(30)], "card_excerpt": "x" * 5000,
            "cameras": {"k": (1, 2, 3)}, "total_episodes": 9, "robot_type": "koch", "license_declared": None}
    sub = facts_subset(fact)
    assert len(sub["tasks"]) == 20 and len(sub["card_excerpt"]) == 1500
    assert set(sub) == {"repo_id", "robot_type", "cameras", "tasks", "card_excerpt", "license_declared"}
    assert sub["cameras"] == {"k": [1, 2, 3]}


def test_normalize_validates_and_writes_sorted(tmp_path, fake_facts_path):
    ep = FakeEndpoint(labeler)
    records = tmp_path / "records.jsonl"
    res = normalize(fake_facts_path, records, make_client(tmp_path, ep), batch_size=2,
                    calls_log=tmp_path / "llm_calls.jsonl")
    rows = load_jsonl(records)
    ids = [r["repo_id"] for r in rows]
    assert ids == sorted(ids) and "fake-dan/broken" not in ids  # unloadable skipped
    assert res.written == 4 and len(ep.requests) == 2
    by = {r["repo_id"]: r for r in rows}
    up = by["fake-bob/so101-up"]
    assert up["task_status"] == "uninformative" and up["task_canonical"] is None
    for r in rows:
        assert "license" in r["rejected_fields"]
        assert "observation.images.hallucinated" not in r["camera_roles"]
        assert r["served_model"] == "fake-served-model"
    assert by["fake-alice/so101-pick-cube"]["embodiment"] == "so101"


def test_normalize_is_resumable(tmp_path, fake_facts_path):
    ep = FakeEndpoint(labeler)
    records = tmp_path / "records.jsonl"
    normalize(fake_facts_path, records, make_client(tmp_path, ep), limit=2)
    assert len(load_jsonl(records)) == 2
    normalize(fake_facts_path, records, make_client(tmp_path, ep))
    assert len(load_jsonl(records)) == 4
    before = len(ep.requests)
    res = normalize(fake_facts_path, records, make_client(tmp_path, ep))
    assert res.written == 0 and len(ep.requests) == before


def test_missing_records_and_bad_json_are_not_written(tmp_path, fake_facts_path):
    ep = FakeEndpoint(lambda body: (200, '{"records": []}', {}))
    res = normalize(fake_facts_path, tmp_path / "r.jsonl", make_client(tmp_path, ep))
    assert res.written == 0 and res.missing == 4
    ep2 = FakeEndpoint(lambda body: (200, "not json", {}))
    res2 = normalize(fake_facts_path, tmp_path / "r2.jsonl", make_client(tmp_path / "x", ep2))
    assert res2.failed_calls == 1 and res2.written == 0


def test_replay_reproduces_live_run(tmp_path, fake_facts_path):
    ep = FakeEndpoint(labeler)
    normalize(fake_facts_path, tmp_path / "live.jsonl", make_client(tmp_path, ep))
    replay = LlmClient(mode="replay", cassette_dir=tmp_path / "cassettes")
    normalize(fake_facts_path, tmp_path / "replay.jsonl", replay)
    assert load_jsonl(tmp_path / "live.jsonl") == load_jsonl(tmp_path / "replay.jsonl")
    assert replay.live_calls == 0


def test_build_messages_shape():
    msgs = build_messages([{"repo_id": "a/b"}])
    assert msgs[0]["role"] == "system" and json.loads(msgs[1]["content"])["datasets"][0]["repo_id"] == "a/b"


def test_build_index_joins_and_reports(tmp_path, fake_facts_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "facts.jsonl").write_text(fake_facts_path.read_text())
    (data / "datasets.jsonl").write_text(json.dumps({"repo_id": "fake-alice/so101-pick-cube",
                                                     "downloads": 7}) + "\n")
    ep = FakeEndpoint(labeler)
    normalize(data / "facts.jsonl", data / "records.jsonl", make_client(data, ep),
              calls_log=data / "llm_calls.jsonl")
    stats = build_index(data)
    robocensus = {r["repo_id"]: r for r in load_jsonl(data / "census.jsonl")}
    assert len(robocensus) == 5 and robocensus["fake-dan/broken"]["normalized"] is False
    assert robocensus["fake-alice/so101-pick-cube"]["downloads"] == 7
    assert stats["normalized"] == 4 and stats["validation"]["rejections"]["license"] == 4
    assert stats["validation"]["abstention_rate"] == 0.25
    assert stats["llm"]["calls"] == 1 and stats["llm"]["served_models"] == {"fake-served-model": 1}
    assert stats["llm"]["total_output_tokens"] == 42
