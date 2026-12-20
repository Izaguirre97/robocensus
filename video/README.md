# Video deck

An animated 2D deck for the RoboCensus demo video: 9 scenes, 1920×1080, drawn by code.

Voice and live demo are recorded by the builder; these are code-drawn animations of committed data.

- No generated voice, no generated video, no stock footage.
- Every number on screen is read at runtime from a committed file under `data/` (`data-src` + `data-path` in `deck.html`). A missing value shows "not measured". `tests/test_video_deck.py` checks that every binding resolves.
- Fixed texts (issue numbers, quotes, file names, the repo URL) are copied from the README or the CLI output and marked `data-literal`. Scene 3 is an illustration of the issues the README cites.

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
| 1–9 · Home | jump to a scene |
| F | full screen |

- `deck.html?autoplay=1` plays every scene with its own timings (3:29 in total).
- `deck.html#scene-6` opens scene 6.
- The page fits any window size. Record at 1920×1080 for a sharp result.

## Render

Needs Node, Playwright with Chromium, and ffmpeg. The fonts Inter, Inter Display and JetBrains Mono must be installed.

```bash
node video/render.js                # every scene, deck-full.mp4 and contact-sheet.png
node video/render.js --scenes 2,6   # only these scenes
node video/render.js --stills       # contact sheet only
node video/render.js --at 4:12.5    # one still: scene 4 at 12.5 s
```

Output goes to `video/out/` (git-ignored): `scene-01.mp4` … `scene-09.mp4` (H.264, 30 fps), `deck-full.mp4`, `still-NN.png` and `contact-sheet.png`.

## Scenes

Steps are the → presses in live mode. In autoplay they fire on their own.

| # | Scene | Length · steps | On screen | Data | Narration cue |
|---|---|---|---|---|---|
| 1 | Title | 9 s · 2 | Grid dots fly into the logo; tagline; "before you merge · before you fine-tune". | none | "This is RoboCensus: pre-flight checks for LeRobot." |
| 2 | Merging problem | 22 s · 4 | Two `meta/info.json` cards (`head` vs `top`), the downloads, lerobot's merge error, badge lerobot#2326. | `data/hub/hub-facts.jsonl.gz` (two rows), `data/fix-proof.json` (error text) | "Two SO-101 datasets, same arm … one camera is named head, the other top … you download both, run the merge, and get this error." |
| 3 | Fine-tuning problem | 21 s · 4 | Camera slots; a missing camera shifts the others; "nothing warns about it" (lerobot#5118); an extra camera is ignored (lerobot#4517). | illustration of the cited issues | "SmolVLA and PI0 expect fixed camera slots … the others land in the wrong slots, and nothing warns you." |
| 4 | Scale | 27 s · 5 | One dot per 100 datasets: listed, readable, the `so_follower` cluster, its feature layouts, then partners from another owner. | `data/hub/hub.json` | "I scanned all … LeRobot datasets on Hugging Face. Metadata only. One robot type is split into … feature layouts …" |
| 5 | How it works | 26 s · 4 | Pipeline draws itself: Hub → facts → merge key (parity) and Nexus agent → code checks → CLI, MCP, explorer, HF dataset. | `data/hub/hub.json`, `data/hub/models.json`, `data/merge_key_parity.json`, `data/index_stats.json` | "Code reads the facts … A Fireworks Nexus coding agent labels the meaning, and code validates every answer." |
| 6 | Before you merge | 26 s · 5 | `diff` → FIXABLE → `fix apply` renames in every place → proof: rejected before, merged after, and the 2 that failed, with the reason. | `data/hub/hub-facts.jsonl.gz`, `data/fix-proof.json` | "Before the fix, lerobot rejected all … cases. After the rename, … merged and reopened. The other … failed on defects in the data itself." |
| 7 | Before you fine-tune | 26 s · 5 | `fit --policy smolvla`: renames into slots, one empty slot, the exact `lerobot-train` line; then the slot-shift warning. | `data/examples/fit-smolvla-svla_so101_pickplace.json` | "Two renames, one empty slot, and the exact training command … RoboCensus warns that an empty slot comes first." |
| 8 | Built with Fireworks Nexus | 34 s · 6 | Batch files → `nexus claude` → answer files → validator; a real abstention; Auto router share of calls per run. Ends on "My favorite feature about Fireworks Nexus is…". | `data/labeling_runs.json`, `data/index_stats.json`, `data/census.jsonl` (the abstention example) | "My favorite feature about Fireworks Nexus is …" (your own words) |
| 9 | Credits and outro | 18 s · 4 | Logo; credits: Built with Fireworks Nexus (`nexus claude`, Auto router, no model pinned), Data from the Hugging Face Hub, Works with LeRobot; independence note; "Check before you merge, and before you fine-tune."; repo URL. | `data/index_stats.json`, `data/hub/hub.json` | "Thanks to Fireworks for Nexus, and to Hugging Face and the LeRobot team for the open data and code. RoboCensus. Check before you merge, and before you fine-tune." |

Scene 8 shows only the share of calls per model, read from `data/labeling_runs.json`.

## Files

- `deck.html`: the scenes and their data bindings.
- `deck.css`: brand colors, type and layout.
- `deck.js`: the engine (data binding, seekable timeline, transitions, keys, autoplay).
- `scenes.js`: scene drawing (logo assembly, dot field, pipeline, proof dots, slots, agent flow).
- `render.js`: Playwright + ffmpeg renderer.
