"""robocensus models: every LeRobot policy checkpoint on the Hub, what it expects and what it was trained on."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import httpx
import pytest

from robocensus import cli, models
from robocensus.harvest import Hub, ListingIncomplete, RateLimiter, make_client

FIX = Path(__file__).parent / "fixtures"
ACT = json.loads((FIX / "model_config_act.json").read_text())
SMOLVLA = json.loads((FIX / "model_config_smolvla.json").read_text())
TRAIN = json.loads((FIX / "model_train_config.json").read_text())
PAGE = json.loads((FIX / "model_listing_page.json").read_text())


def _hub(handler) -> Hub:
    return Hub(make_client(httpx.MockTransport(handler)), RateLimiter(sleep=lambda _s: None))


def _listing(repo: str, **over) -> dict:
    item = next((x for x in PAGE if x["id"] == repo), {"id": repo, "downloads": 3, "tags": ["lerobot"]})
    return {**models.listing_row(item), **over}


def _files(files: dict[str, object]):
    """A handler serving `{"<repo>/<file>": json-or-status}` under /<repo>/resolve/main/."""
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        key = request.url.path.lstrip("/").replace("/resolve/main/", "/")
        value = files.get(key, 404)
        if isinstance(value, int):
            return httpx.Response(value, text="Entry not found")
        if isinstance(value, bytes):
            return httpx.Response(200, content=value, headers={"x-repo-commit": "c0ffee"})
        return httpx.Response(200, json=value, headers={"x-repo-commit": "c0ffee"})

    return handler, seen


# --------------------------------------------------------------------------- listing


def test_list_models_follows_the_link_header_and_asks_for_the_card():
    calls: list[httpx.URL] = []
    next_url = "https://huggingface.co/api/models?filter=lerobot&cursor=abc"

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url)
        if "cursor" in str(request.url):
            return httpx.Response(200, json=PAGE[2:])
        return httpx.Response(200, json=PAGE[:2], headers={"link": f'<{next_url}>; rel="next"'})

    rows = models.list_models(_hub(handler))
    assert [r["repo_id"] for r in rows] == [x["id"] for x in PAGE]
    first = calls[0].params
    assert first.get("filter") == "lerobot" and "library" not in first
    assert {"cardData", "tags", "downloads", "likes", "lastModified"} <= set(first.get_list("expand[]"))
    assert str(calls[1]) == next_url


def test_list_models_keeps_only_lerobot_rows():
    stray = {"id": "sentence-transformers/all-MiniLM-L6-v2", "library_name": "sentence-transformers",
             "tags": ["sentence-transformers", "bert"], "downloads": 10**8}
    tagged_only = {"id": "u/tagged", "library_name": None, "tags": ["lerobot", "robotics"], "downloads": 1}
    library_only = {"id": "u/library", "library_name": "lerobot", "tags": [], "downloads": 1}
    pages = [stray, *PAGE[:1], tagged_only, library_only]
    rows = models.list_models(_hub(lambda r: httpx.Response(200, json=pages)))
    assert [r["repo_id"] for r in rows] == [PAGE[0]["id"], "u/tagged", "u/library"]


def test_list_models_refuses_a_next_link_off_the_hub():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=PAGE[:1], headers={"link": '<https://evil.example/x>; rel="next"'})

    with pytest.raises(ListingIncomplete):
        models.list_models(_hub(handler))


def test_listing_row_keeps_card_fields_and_tags():
    row = _listing("lerobot/smolvla_libero")
    assert row["card"]["datasets"] == "lerobot/libero" and row["card"]["base_model"] == "lerobot/smolvla_base"
    assert "base_model:finetune:lerobot/smolvla_base" in row["tags"]
    assert row["downloads"] > 0 and row["gated"] is False


# --------------------------------------------------------------------------- one model


def test_fetch_row_reads_config_and_train_config_only():
    handler, seen = _files({"lerobot/smolvla_libero/config.json": SMOLVLA,
                            "lerobot/smolvla_libero/train_config.json": TRAIN})
    row = models.fetch_row(_hub(handler), _listing("lerobot/smolvla_libero"))
    assert seen == ["/lerobot/smolvla_libero/resolve/main/config.json",
                    "/lerobot/smolvla_libero/resolve/main/train_config.json"]
    assert tuple(row) == models.ROW_KEYS
    assert row["loads_config"] is True and row["has_train_config"] is True and row["error"] is None
    assert row["policy_type"] == "smolvla" and row["revision"] == "c0ffee"
    assert row["input_features"]["observation.images.camera1"] == {"type": "VISUAL", "shape": [3, 256, 256]}
    assert row["output_features"] == {"action": {"type": "ACTION", "shape": [7]}}
    assert row["cameras"] == {"observation.images.camera1": [256, 256, 3], "observation.images.camera2": [256, 256, 3]}
    assert (row["state_dim"], row["action_dim"]) == (8, 7)
    assert row["train_dataset"] == "lerobot/libero" and row["pretrained_path"] == "lerobot/smolvla_base"
    assert row["pretrained_from_local_path"] is False
    assert (row["steps"], row["batch_size"]) == (25000, 32)
    assert (row["chunk_size"], row["n_action_steps"]) == (50, 10)  # the pushed config.json wins
    assert row["normalization_mapping"] == {"VISUAL": "IDENTITY", "STATE": "MEAN_STD", "ACTION": "MEAN_STD"}
    assert row["card_datasets"] == ["lerobot/libero"] and row["base_model"] == "lerobot/smolvla_base"
    assert row["card_base_models"] == ["lerobot/smolvla_base"] and row["license"] == "apache-2.0"


def test_fetch_row_never_stores_local_or_personal_train_config_fields():
    handler, _ = _files({"a/b/config.json": SMOLVLA, "a/b/train_config.json": TRAIN})
    text = json.dumps(models.fetch_row(_hub(handler), _listing("a/b")))
    for leak in (TRAIN["output_dir"], TRAIN["job_name"], "wandb", "outputs/"):
        assert leak not in text


def test_fetch_row_without_train_config_still_reads_the_policy():
    handler, _ = _files({"h/act/config.json": ACT})
    row = models.fetch_row(_hub(handler), _listing("h/act"))
    assert row["loads_config"] is True and row["has_train_config"] is False and row["error"] is None
    assert row["policy_type"] == "act" and row["train_dataset"] is None and row["pretrained_path"] is None
    assert row["pretrained_from_local_path"] is False and row["chunk_size"] == 100


@pytest.mark.parametrize(("answer", "kind"), [
    (401, "gated_or_private"), (404, "no_config_json"), (b"{not json", "malformed_config_json"),
    ([1, 2], "malformed_config_json"), ({"type": "act", "input_features": [1]}, "malformed_config_json"),
    ({"architecture": "OpenPI pi0.5", "model": {"action_dim": 32}}, "legacy_config"),
    (b" " * (models.MAX_CONFIG_BYTES + 1), "too_large"),
])
def test_fetch_row_records_unreadable_configs_without_raising(answer, kind):
    handler, seen = _files({"x/y/config.json": answer, "x/y/train_config.json": TRAIN})
    row = models.fetch_row(_hub(handler), _listing("x/y"))
    assert row["loads_config"] is False and models.error_kind(row["error"]) == kind
    assert seen == ["/x/y/resolve/main/config.json"]  # no train_config.json read for an unreadable config
    assert tuple(row) == models.ROW_KEYS


DEEP = b"[" * 100_000  # json.loads raises RecursionError (a RuntimeError, not a ValueError) on this


def test_fetch_row_survives_json_nested_too_deeply():
    handler, _ = _files({"x/y/config.json": DEEP})
    row = models.fetch_row(_hub(handler), _listing("x/y"))
    assert row["loads_config"] is False and models.error_kind(row["error"]) == "malformed_config_json"
    assert "RecursionError" in row["error"] and tuple(row) == models.ROW_KEYS
    handler, _ = _files({"x/y/config.json": SMOLVLA, "x/y/train_config.json": DEEP})
    row = models.fetch_row(_hub(handler), _listing("x/y"))
    assert row["loads_config"] is True and row["has_train_config"] is False


def test_fetch_row_turns_any_unexpected_error_into_an_error_row(monkeypatch):
    def boom(_config):
        raise RuntimeError("unexpected " + "x" * 1000)

    monkeypatch.setattr(models, "parse_config", boom)
    handler, _ = _files({"x/y/config.json": SMOLVLA})
    row = models.fetch_row(_hub(handler), _listing("x/y"))
    assert row["loads_config"] is False and "RuntimeError" in row["error"]
    assert len(row["error"]) <= models.MAX_TEXT and tuple(row) == models.ROW_KEYS


def test_scan_writes_a_row_for_a_bad_repo_so_resume_moves_on(tmp_path):
    handler, _ = _files({"x/deep/config.json": DEEP, "x/ok/config.json": ACT})
    partial = tmp_path / "partial.jsonl"
    assert models.scan(_hub(handler), [_listing("x/deep"), _listing("x/ok")], partial, workers=2) == 2
    done = models.read_partial(partial)
    assert set(done) == {"x/deep", "x/ok"} and done["x/ok"]["loads_config"] is True


def test_card_strings_and_normalization_mapping_are_capped():
    item = {"id": "u/m", "tags": ["lerobot"], "cardData": {
        "model_name": "m" * 5000, "license_name": "l" * 5000, "base_model": "u/" + "b" * 5000}}
    card = models.listing_row(item)["card"]
    assert {k: len(card[k]) for k in ("model_name", "license_name", "base_model")} == dict.fromkeys(
        ("model_name", "license_name", "base_model"), models.MAX_TEXT)
    config = {**ACT, "normalization_mapping": {f"K{i}": "MEAN_STD" for i in range(1000)}}
    assert len(models.parse_config(config)["normalization_mapping"]) == models.MAX_FEATURES


def test_fetch_row_legacy_config_gets_the_legacy_error():
    handler, _ = _files({"x/y/config.json": {"type": "act", "n_obs_steps": 1}})
    assert models.fetch_row(_hub(handler), _listing("x/y"))["error"] == "legacy_config"


def test_fetch_row_skips_gated_and_invalid_repos_without_a_request():
    handler, seen = _files({})
    gated = models.fetch_row(_hub(handler), _listing("black-forest-labs/flux-3-action-so101"))
    assert models.error_kind(gated["error"]) == "gated_or_private" and gated["loads_config"] is False
    assert models.fetch_row(_hub(handler), _listing("../x"))["error"] == "invalid repo id"
    assert seen == []


def test_pretrained_paths_keep_hub_ids_and_drop_local_paths():
    assert models.pretrained("lerobot/smolvla_base") == ("lerobot/smolvla_base", False)
    cache = "/root/.cache/huggingface/hub/models--lerobot--pi05_base/snapshots/abc123"
    assert models.pretrained(cache) == ("lerobot/pi05_base", False)
    assert models.pretrained("/home/alice/outputs/train/x/checkpoints/last/pretrained_model") == (None, True)
    assert models.pretrained("outputs/pretrained_model") == (None, True)
    assert models.pretrained(None) == (None, False)


def test_train_datasets_keep_hub_ids_only():
    assert models.train_datasets("lerobot/libero") == "lerobot/libero"
    assert models.train_datasets(["a/one", "b/two", "a/one"]) == ["a/one", "b/two"]
    assert models.train_datasets(["a/one", "/data/local"]) == "a/one"
    assert models.train_datasets("peg_in_hole_10mm_300ep") is None


def test_local_dataset_ids_are_not_hub_ids_and_clean_row_reapplies_the_rule():
    assert models.train_datasets("local/so101_commands_v14c") is None
    stored = {**dict.fromkeys(models.ROW_KEYS), "repo_id": "u/m", "train_dataset": ["local/x", "real/ds"],
              "pretrained_path": "outputs/pretrained_model", "pretrained_from_local_path": False}
    cleaned = models.clean_row(stored)
    assert cleaned["train_dataset"] == "real/ds" and cleaned["pretrained_path"] is None
    assert cleaned["pretrained_from_local_path"] is True and models.clean_row(cleaned) == cleaned


def test_cameras_flip_chw_to_hwc_and_keep_hwc():
    features = {"observation.images.top": {"type": "VISUAL", "shape": [3, 480, 640]},
                "observation.images.wrist": {"type": "VISUAL", "shape": [256, 256, 3]},
                "observation.state": {"type": "STATE", "shape": [6]}}
    assert models.cameras(features) == {"observation.images.top": [480, 640, 3],
                                        "observation.images.wrist": [256, 256, 3]}


# --------------------------------------------------------------------------- summary


def _row(repo, *, dl=10, ptype="act", cams=2, state=6, action=6, ds=None, card=None, base=None, local=False,
         error=None, train=True):
    row = dict.fromkeys(models.ROW_KEYS)
    row.update(repo_id=repo, downloads=dl, loads_config=error is None, error=error, policy_type=ptype,
               cameras={f"observation.images.c{i}": [480, 640, 3] for i in range(cams)},
               state_dim=state, action_dim=action, train_dataset=ds, card_datasets=card or [],
               pretrained_path=base, pretrained_from_local_path=local, has_train_config=train)
    if error is not None:
        row.update(policy_type=None, cameras=None, state_dim=None, action_dim=None, has_train_config=None)
    return row


def _rows():
    return [
        _row("u/a1", dl=100, ds="d/so", base="lerobot/smolvla_base", ptype="smolvla"),
        _row("u/a2", dl=90, ds="d/so", base="lerobot/smolvla_base", ptype="smolvla"),
        _row("u/a3", dl=80, ds=["d/so", "d/koch"], local=True),
        _row("u/a4", dl=70, card=["d/card"], train=False, cams=1),
        _row("u/a5", dl=60, ds="d/unknown", cams=3, state=14, action=14),
        _row("u/g", dl=50, error="config.json: HTTP 401 (gated or private)"),
        _row("u/l", dl=40, error="legacy_config"),
        _row("u/z", dl=5, error=models.NOT_IN_SCOPE),
        _row("u/y", dl=5, error=models.NOT_IN_SCOPE),
    ]


KNOWN = {"d/so": {"robot_type": "so101_follower", "fps": 30, "source": "hub_scan"},
         "d/koch": {"robot_type": "koch", "fps": 30, "source": "census"},
         "d/card": {"robot_type": "aloha", "fps": 50, "source": "census"}}


def test_summarize_counts_scope_reads_and_errors():
    t = models.summarize(_rows(), KNOWN)
    assert t["listed"] == 9 and t["scope"] == "top 7 of 9 listed lerobot models by downloads"
    assert t["scope_downloads"] == {"n": 490, "of": 500, "pct": 98.0}
    assert t["config_read"] == {"n": 5, "of": 7, "pct": 71.4}
    assert t["not_read"] == {"gated_or_private": 1, "legacy_config": 1}
    assert t["train_config_read"]["n"] == 4
    assert t["policy_types"] == {"act": 3, "smolvla": 2}


def test_summarize_training_datasets_strong_vs_weak_and_census_match():
    td = models.summarize(_rows(), KNOWN)["training_datasets"]
    assert td["strong_train_config"]["models"] == 4 and td["weak_card_only"]["models"] == 1
    assert td["strong_train_config"]["datasets"] == 3
    assert td["strong_train_config"]["datasets_known"] == 2  # d/so, d/koch; d/unknown is not in the census
    assert td["strong_train_config"]["models_with_a_known_dataset"] == 3
    assert td["weak_card_only"]["datasets_known"] == 1
    top = models.summarize(_rows(), KNOWN)["top_train_datasets"]
    assert top[0] == {"dataset": "d/so", "models": 3, "robot_type": "so101_follower", "fps": 30}


def test_summarize_base_checkpoints_fine_tunes_cameras_and_dims():
    t = models.summarize(_rows(), KNOWN)
    assert t["top_base_checkpoints"] == [{"checkpoint": "lerobot/smolvla_base", "fine_tunes": 2}]
    assert t["fine_tune_share"]["from_hub_checkpoint"]["n"] == 2
    assert t["fine_tune_share"]["from_local_path"]["n"] == 1
    assert t["fine_tune_share"]["from_scratch"]["n"] == 2
    assert t["camera_counts"] == {"1": 1, "2": 3, "3": 1}
    act = t["dims_by_policy_type"]["act"]
    assert act["models"] == 3 and act["state_dim"] == {"6": 2, "14": 1} and act["action_dim"]["14"] == 1


def test_scope_when_the_scan_stopped_before_the_top_n():
    rows = _rows()
    rows[0]["error"] = models.NOT_IN_SCOPE  # the most downloaded one was not read
    assert models.summarize(rows)["scope"] == "6 of 9 listed lerobot models, most downloaded first"


# --------------------------------------------------------------------------- files, scan and CLI


def test_rows_round_trip_gzipped_and_partial_survives_a_torn_line(tmp_path):
    p = tmp_path / "hub" / "models.jsonl.gz"
    models.write_rows(p, [_row("z/b"), _row("a/b")])
    back = models.read_rows(p)
    assert [r["repo_id"] for r in back] == ["a/b", "z/b"] and tuple(back[0]) == models.ROW_KEYS
    partial = tmp_path / "partial.jsonl"
    partial.write_text(json.dumps(_row("a/b")) + '\n{"repo_id": "c/', encoding="utf-8")
    assert list(models.read_partial(partial)) == ["a/b"]


def _scan_handler(counter: dict[str, int]):
    files, _ = _files({"lerobot/smolvla_libero/config.json": SMOLVLA,
                       "lerobot/smolvla_libero/train_config.json": TRAIN,
                       "lerobot/smolvla_base/config.json": SMOLVLA,
                       "Harrysunshine/libero-act-sim-goal/config.json": ACT})

    def handler(request: httpx.Request) -> httpx.Response:
        counter[request.url.path] = counter.get(request.url.path, 0) + 1
        if request.url.path == "/api/models":
            return httpx.Response(200, json=PAGE)
        return files(request)

    return handler


def test_run_scan_resolves_the_top_n_writes_files_and_resumes(tmp_path):
    counter: dict[str, int] = {}
    out = tmp_path / "hub"
    hub = _hub(_scan_handler(counter))
    assert models.run_scan(hub, out, top=2, limit=None, workers=2) == 0
    rows = {r["repo_id"]: r for r in models.read_rows(out / models.ROWS_NAME)}
    assert len(rows) == 4 and rows["Harrysunshine/libero-act-sim-goal"]["error"] == models.NOT_IN_SCOPE
    assert rows["lerobot/smolvla_base"]["loads_config"] is True
    summary = json.loads((out / models.SUMMARY_NAME).read_text())
    assert summary["schema"] == models.SCHEMA == "robocensus.models/1"
    assert summary["totals"]["scope"] == "top 2 of 4 listed lerobot models by downloads"
    assert (out / models.LISTING_NAME).is_file() and counter["/api/models"] == 1
    before = dict(counter)
    models.run_scan(hub, out, top=2, limit=None, workers=2)  # resume: listing reused, nothing read again
    assert counter == before


def test_run_scan_limit_reads_at_most_n_new_models(tmp_path):
    counter: dict[str, int] = {}
    models.run_scan(_hub(_scan_handler(counter)), tmp_path / "hub", top=0, limit=1, workers=1)
    assert sum(n for path, n in counter.items() if path.endswith("/config.json")) == 1


def _offline_data(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    handler, _ = _files({"lerobot/smolvla_libero/config.json": SMOLVLA,
                         "lerobot/smolvla_libero/train_config.json": TRAIN,
                         "u/ft/config.json": {**SMOLVLA, "pretrained_path": "lerobot/smolvla_libero"}})
    hub = _hub(handler)
    rows = [models.fetch_row(hub, _listing("lerobot/smolvla_libero")),
            models.fetch_row(hub, _listing("u/ft", downloads=4))]
    models.write_rows(data / "hub" / models.ROWS_NAME, rows)
    with gzip.open(data / "hub" / "hub-facts.jsonl.gz", "wt", encoding="utf-8") as out:
        out.write(json.dumps({"repo_id": "lerobot/libero", "robot_type": "panda", "fps": 10, "loads_meta": True}))
    return data


def test_show_offline_prints_what_the_model_expects(tmp_path, capsys):
    data = _offline_data(tmp_path)
    assert cli.main(["models", "show", "lerobot/smolvla_libero", "--offline", "--data-dir", str(data)]) == 0
    text = capsys.readouterr().out
    assert "policy type: smolvla" in text and "observation.images.camera1" in text and "256x256x3" in text
    assert "state dim 8" in text and "action dim 7" in text
    assert "lerobot/libero" in text and "panda" in text and "lerobot/smolvla_base" in text
    assert "fine-tunes in the scan: 1 (1 by config.json, 0 by card only)" in text and "u/ft" in text


def test_show_json_and_unknown_model_offline(tmp_path, capsys):
    data = _offline_data(tmp_path)
    assert cli.main(["models", "show", "lerobot/smolvla_libero", "--offline", "--json", "--data-dir", str(data)]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["policy_type"] == "smolvla" and doc["source"] == "scan"
    assert doc["train_dataset"] == [{"repo_id": "lerobot/libero", "robot_type": "panda", "fps": 10,
                                     "source": "hub_scan"}]
    assert doc["fine_tunes"]["n"] == 1 and doc["fine_tunes"]["top"][0]["repo_id"] == "u/ft"
    assert doc["fine_tunes"]["by_config"] == 1 and doc["fine_tunes"]["by_card_only"] == 0
    assert cli.main(["models", "show", "nobody/missing", "--offline", "--data-dir", str(data)]) == 1


def test_describe_reads_live_when_the_model_is_not_in_the_scan():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/models/h/act":
            return httpx.Response(200, json={"id": "h/act", "downloads": 9, "tags": ["lerobot"]})
        return _files({"h/act/config.json": ACT})[0](request)

    doc = models.describe("h/act", {}, {}, hub=_hub(handler))
    assert doc is not None and doc["source"] == "live" and doc["policy_type"] == "act"
    assert models.describe("h/act", {}, {}, hub=None) is None


def test_show_offline_for_a_model_outside_the_scope_says_so():
    row = models.lean_row(_listing("u/rare"), error=models.NOT_IN_SCOPE)
    doc = models.describe("u/rare", {"u/rare": row}, {})
    assert doc is not None and "drop --offline" in models.render_text(doc)


def test_load_known_reads_census_and_hub_scan(tmp_path):
    (tmp_path / "hub").mkdir()
    (tmp_path / "facts.jsonl").write_text(json.dumps({"repo_id": "c/one", "robot_type": "koch", "fps": 30}) + "\n")
    (tmp_path / "hub" / "hub-facts.partial.jsonl").write_text(
        json.dumps({"repo_id": "h/two", "robot_type": "so101_follower", "fps": 30}) + '\n{"repo_id": "h/th')
    known, meta = models.load_known(tmp_path)
    assert known["c/one"]["source"] == "census" and known["h/two"]["source"] == "hub_scan"
    assert meta == {"census_facts": 1, "hub_scan_files": ["hub-facts.partial.jsonl"], "hub_scan_rows": 1,
                    "known_datasets": 2}


def test_cli_registers_models():
    args = cli.build_parser().parse_args(["models", "summary"])
    assert args.func is not None
