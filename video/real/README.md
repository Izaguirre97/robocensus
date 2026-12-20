# Real footage and the rough cut

Real usage for the RoboCensus video: real runs, real pages, real files. Captured on 2026-12-20.

**The live demo in the submission should be recorded by you.** These replays are real runs captured by a script. Use them as B-roll or as a fallback.

## Rules

- Every frame comes from a real run or a real page. Nothing is retyped, edited or generated.
- No secrets, no tokens, no personal paths on screen. The prompt is just `$ `.
- No usage or billing panels. Nexus appears only as the real batch and answer files, and as call shares from `data/labeling_runs.json` (in the deck).
- Hub pages: the Hub's own top navigation bar (with its logo) is cropped off. Our own neutral frame shows the URL as text.
- Captions sit bottom-left: `real run`, `real page`, `real file` or `huggingface.co · captured <date>`.

## Clips (`video/out/real/`, git-ignored)

| File | What it is |
|---|---|
| `term-diff.mp4` | `uv run robocensus diff Whyynnot/stack_block_tower_3_sft_20261213_215139 cagataydev/so101-tic-tac-toe --offline` |
| `term-fix-plan.mp4` | `uv run robocensus fix plan Whyynnot/stack_block_tower_3_sft_20261213_215139 --offline` |
| `term-fit-smolvla.mp4` | `uv run robocensus fit --policy smolvla Whyynnot/stack_block_tower_3_sft_20261213_215139 --offline` |
| `term-fit-pi05.mp4` | `uv run robocensus fit --policy pi05 235210zx/nero_grab4 --offline` |
| `term-help.mp4` | `uv run robocensus --help` |
| `term-validate.mp4` | `uv run robocensus normalize import-answers --overwrite`, then `uv run robocensus index --llm agent`: code re-validates all 366 agent answer files. Run in a scratch copy of the clone, because it rewrites `records.jsonl` and `census.jsonl`. The import really takes about 19 s; the replay keeps that wait. |
| `hub-search.png/.mp4` | huggingface.co/datasets?other=LeRobot. The count is the Hub's own on that day, not our scan's. |
| `hub-whyynnot.png/.mp4` | The demo's real input dataset on the Hub, with its episode preview. |
| `hub-whyynnot-live.mp4` | The same page captured in real time (DevTools screencast, about 10 s): the Hub's episode preview plays the dataset's own wrist and head camera video. Frames keep their recorded timestamps. |
| `hub-cagataydev.png/.mp4` | The SO-101 dataset that `diff` compares against. |
| `hub-nero.png/.mp4` | The wrist-only dataset of the `fit --policy pi05` run. |
| `site-home`, `site-robot`, `site-partners`, `site-models` (`.png/.mp4`) | The RoboCensus explorer, served locally from the clone's `site/` and its committed data. |
| `nexus-files.mp4` | `data/batches/INSTRUCTIONS.md`, then `data/batches/batch-342.json` (the facts of `kimyg119/ffw_bg2_rev4_test_v2`, task `"test"`), then the agent's `data/answers/batch-342.json` with `"task_status": "uninformative"` in amber. Excerpts: skipped lines show as `…`; long lines are clipped at the right edge. |
| `slate-nexus-claude.mp4` | A placeholder for your own `nexus claude` recording. |
| `raw/` | The `script` captures (`*.log`, `*.timing`, `manifest.json`) and the uncropped page captures (`*.raw.png`). Audit trail. |
| `stills/` | Last frame of each terminal clip and three frames of `nexus-files`. |

Each `.mp4` is 1920×1080, 30 fps, H.264 (yuv420p, CRF 20). Each page clip is a 6 s slow pan; its `.png` is the first frame.

## How the terminal clips are made

1. `capture.py` runs each command once to warm up (so uv does not sync on camera). Then it runs it again under util-linux `script` with a timing log, in `/home/user/robocensus`. The terminal is 100×28 or 120×34 (long outputs).
2. `record_terminal.js` replays those bytes in xterm.js in headless Chromium, at their recorded timing, and records each frame.
3. The replay adds only this: the amber `$ ` prompt, the command line shown at once (as if recalled from history), a 0.6 s pause, the next `$ ` prompt, and a 3 s hold on the final screen. Every byte in between is the captured output.

`UV_NATIVE_TLS` is unset for the runs: on this server it only makes uv print a deprecation warning. The runs make no network request.

## Rebuild

From ``:

```bash
bash video/real/build.sh                 # everything, then the rough cut
python3 video/real/capture.py diff       # one terminal capture
node video/real/record_terminal.js diff  # its replay
node video/real/shoot_pages.js hub-search
node video/real/shoot_pages.js --compose-only   # re-frame the raw page captures, no network
node video/real/record_hub_live.js        # after shoot_pages.js hub-whyynnot
node video/real/record_files.js
python3 video/real/assemble.py           # the rough cut only
```

xterm.js is installed into `video/out/.deps/` by `build.sh` (git-ignored).

## Rough cut

- `edl.json` is the shot list: start `t`, source `src`, `in`/`out` in the source, and the `say_cue` (first words of `docs/video-script.md`).
- `assemble.py` writes `video/out/roughcut.mp4` (4:00, silent) and `video/out/roughcut-edl.txt` (timecodes and cues, for recording the voice-over).
- Cuts are exact. 8-frame cross-fades are centred on each cut.
- A shot whose `out` passes the end of its source holds the last frame (the terminal shots and the "favorite feature" step).
- Your recordings in `video/in/` replace shots when present:
  - `video/in/nexus-claude.mp4` replaces the slate at 1:16.
  - `video/in/terminal-diff.mp4`, `terminal-fix-plan.mp4`, `terminal-fit-smolvla.mp4`, `terminal-fit-pi05.mp4` replace the replays.
  - `video/in/favorite.mp4` replaces the "My favorite feature about Fireworks Nexus is…" step at 3:19.
  - `video/in/voice.wav` becomes the audio track.
- A user clip starts at its 0 s and is cut, or held, to the shot length. Re-run `assemble.py` after adding files.
