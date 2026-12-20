# Video deck

The animated 2D deck for the RoboCensus video v4: 10 scenes (D1–D10), 1920×1080, drawn by code in direction A · Studio (`brand/directions/a-studio/`).

The deck is 140 s (2:20) of the final cut (4:08 in the edit list `video/real/edl.json`, 3:56 in the first plan). The other shots (terminal, Hub pages, the explorer, the builder's own clips) are real footage, made in `video/real/`. The final edit puts both together and burns in the narration as captions.

- No generated voice, no generated video, no stock footage.
- Every number on screen is read at runtime from a committed file under `data/` (`data-src` + `data-path` in `deck.html`). A missing value shows "not measured". `tests/test_video_deck.py` checks that every binding resolves.
- Fixed texts (issue numbers, quotes, file names, the repo URL, the fit hint) are copied from the README, the CLI output or a cited issue, and marked `data-literal`. D3 and D8 are illustrations of the issue the README cites (lerobot#5118); the screen says so.
- No third-party logos: names are text. No speed claims. Nexus appears as calls and share of calls per model only.

## Clarity rules (plan v4)

- One idea per scene. A headline of at most 8 words, at most one subline.
- Body text 28 px or more. Uppercase labels are 24–26 px. Only the chrome (chapter rail, source pill) is smaller.
- Nothing that matters in the bottom 150 px: the captions go there in the final cut.
- Each scene is a self-contained shot: it starts on the bare canvas, builds in time with the narration, and fades its content out in its last 0.4 s (except D10). The canvas, the chapter rail and the progress bar stay, so a clip can sit next to real footage.
- Chrome on every scene but D1: the chapter rail top left (`01 Problem · 02 How it's built · 03 Demo · 04 Fireworks Nexus`, current one amber) and a 4 px amber progress bar on the top edge. The bar shows the position in the whole cut, so it runs on across real-footage shots that draw the same bar (`video/real/shell.js`). `deck.js` reads the start of each deck shot and the total from `video/real/edl.json`; without it, it falls back to `data-vstart` and 248 s. The rail, the bar and the source line use the same positions and type as that shell.
- Moves explain a change of state: cards slide together to merge, chips fly into slots, dots change colour in place. Nothing moves for decoration.

## Present

From the repo root:

```bash
python3 -m http.server 8000
```

Then open `http://localhost:8000/video/deck.html`.

| Key | Action |
|---|---|
| → · Space · Enter · click | next step, then next scene |
| ← · Backspace | back |
| 1–9, 0 (scene 10) · Home | jump to a scene |
| F | full screen |

- `deck.html?autoplay=1` plays every scene with its own timings (2:20 in total).
- `deck.html#scene-6` opens scene 6.
- The page fits any window size. Record at 1920×1080 for a sharp result.

## Render

Needs Node, Playwright with Chromium, and ffmpeg. The fonts Inter, Inter Display and JetBrains Mono must be installed.

```bash
node video/render.js                # every scene, deck-full.mp4 and contact-sheet.png
node video/render.js --scenes 2,6   # only these scenes
node video/render.js --stills       # contact sheet only
node video/render.js --at 4:10.5    # one still: scene 4 at 10.5 s
```

Output goes to `video/out/` (git-ignored): `scene-01.mp4` … `scene-10.mp4` (H.264, 30 fps, 1920×1080), `deck-full.mp4`, `still-NN.png` and `contact-sheet.png` (5 × 2).

## Scenes

Times are seconds from the start of the scene; step 0 is the start. In autoplay and in the render each step fires at its time, on the narration words in the last column.

| # | Cut (edit list) | Scene | Length | Steps at | On screen | Data | Narration cue |
|---|---|---|---|---|---|---|---|
| D1 | 0:00 | Title | 6 s | 0 · 1.1 · 2.4 | Glass app icon, "Pre-flight checks for LeRobot", "Before you merge datasets. Before you fine-tune a checkpoint." No rail. | none | "This is RoboCensus: pre-flight checks for LeRobot." |
| D2 | 0:06 | Merging fails after you download (01) | 18 s | 0 · 4.6 · 6.6 · 9.6 · 11 · 12.4 · 14.6 | Two dataset cards; `head` ≠ `top`; two downloads; the cards slide together for the merge; lerobot's real error; badge lerobot#2326. | `data/hub/hub-facts.jsonl.gz` (two rows), `data/fix-proof.json` (error text, lerobot version) | "First, merging." · "one camera is called head, the other top" · "You download both" · "run the merge" · "and it fails." |
| D3 | 0:24 | Fine-tuning can misroute cameras silently (01) | 16 s | 0 · 1.6 · 5 · 7.6 · 10 | Dataset cameras and checkpoint slots; front goes missing; "what you meant" arrows; side and wrist slide one slot up (✗); "nothing warns about it", lerobot#5118. | illustration of lerobot#5118 | "fill camera slots in order" · "If an earlier camera is missing" · "the others land in the wrong slots" · "nothing warns you" |
| D4 | 0:46 | Every LeRobot dataset, scanned (02) | 12 s | 0 · 5.4 | One number at a time: datasets listed (1 dot = 100 datasets), then the share with a partner from another owner; dots change colour in place. | `data/hub/hub.json` | "I scanned all … LeRobot datasets" · "Only … percent have a merge partner from another owner." |
| D5 | 0:58 | Code reads facts. An agent reads meaning. (02) | 14 s | 0 · 2.2 · 6.4 · 10.8 | Three steps, left to right: code reads the facts (merge rule = lerobot's, pairs agree), Fireworks Nexus agent labels meaning, code validates every answer. | `data/merge_key_parity.json` | "Code reads the facts" · "matches lerobot's on … pairs" · "I used a Fireworks Nexus agent" |
| D6 | 1:32 | No model pinned: the Auto router chose (02) | 14 s | 0 · 2 · 4.4 · 9.8 | Validator counts; "no model pinned"; share of calls per model in the two runs; "The checks themselves use no model." | `data/index_stats.json`, `data/labeling_runs.json` | "Code checks every answer." · "I pinned none." · "The Auto router split the calls …" |
| D7 | 2:20 | Tested with lerobot itself (03) | 14 s | 0 · 2.2 · 5.3 · 8.4 | Six case dots: all rejected before the fix, the merged ones turn amber after `fix apply`, the two failures marked dtype; "training utility: not measured". | `data/fix-proof.json` | "before the fix it rejected all … cases" · "after it, … merged and reopened" · "… failed on a data type mismatch" |
| D8 | 3:02 | Fix: cameras into the first slots (03) | 6 s | 0 · 0.9 · 2.8 | The D3 slots, now mapped with `--rename_map`: side → slot 1, wrist → slot 2, the empty slot last; the hint printed by `robocensus fit`. | hint text from the `fit` output (`docs/demo-runbook.md`) | "The fix: map your cameras to the first slots." |
| D9 | 3:28 | My favorite feature about Fireworks Nexus is… (04) | 22 s | 0 · 4.2 · 11.6 · 16.4 | A large card with a blinking caret (lower third left free); facts: `nexus claude` · a full coding agent, datasets labeled, Auto router · no model pinned. | `data/index_stats.json` | "a full coding agent" · "it labeled … datasets" · "the Auto router picked the model" |
| D10 | 3:50 | Credits and outro (04) | 18 s | 0 · 0.5 · 5.6 · 9.8 · 12.4 | Icon and wordmark; Built with Fireworks Nexus · Data from the Hugging Face Hub · Works with LeRobot; independence note; "Check before you merge, and before you fine-tune."; repo URL. | `data/index_stats.json`, `data/hub/hub.json` | "Thanks to Fireworks for Nexus …" · "RoboCensus. Check before you merge, and before you fine-tune." |

D6 shows only call counts and the share of calls per model, read from `data/labeling_runs.json`.

## Choices (v4)

- D3 and D8 use generic slots (slot 1–3) and three cameras (front, side, wrist), so the problem and the fix are the same picture. In D8 the slots lose their "for front / side / wrist" labels: after `--rename_map` the order is yours, and the empty slot comes last, as the `fit` hint says.
- D4 counts 1 dot per 100 datasets. In the second step the dots that lerobot cannot read turn to faint rings, so the amber share among the filled dots is the bound percentage.
- D7 orders the six cases with the merged ones first; the case order inside each group is the file's.

## Files

- `deck.html`: the scenes, their timings and their data bindings.
- `deck.css`: Studio colours, type and layout.
- `deck.js`: the engine (data binding, seekable timeline, chapter rail and progress bar, keys, autoplay).
- `scenes.js`: the Studio mark and grain, and scene drawing (title tile, dot field, router bars, proof dots, caret).
- `render.js`: Playwright + ffmpeg renderer. `video/promo/render-promo.js` reuses its `ROOT`, `serve` and `run`.
