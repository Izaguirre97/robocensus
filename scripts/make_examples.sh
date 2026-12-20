#!/usr/bin/env bash
# Real outputs quoted by the README, written to data/examples/ from the committed data files.
# Offline: every command reads data/ only (no network, no token). Rerun after a new scan.
set -euo pipefail
cd "$(dirname "$0")/.."
out=data/examples
mkdir -p "$out"
run() { uv run --quiet robocensus "$@" >/dev/null; }

run robot so101_follower --json "$out/robot-so101_follower.json"
run diff lerobot/aloha_sim_transfer_cube_human Mar1988/aloha_sim_insertion_human --offline --json "$out/diff-mergeable.json"
run models-for lerobot/svla_so101_pickplace --offline --top 10 --json "$out/models-for-svla_so101_pickplace.json"
run lineage lerobot/smolvla_base --offline --json "$out/lineage-smolvla_base.json"
run fit --policy smolvla lerobot/svla_so101_pickplace --offline --json "$out/fit-smolvla-svla_so101_pickplace.json"
ls -1 "$out"
