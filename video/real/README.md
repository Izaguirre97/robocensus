# Real footage and the v4 cut

Real usage for the RoboCensus video: real runs, real pages, real files and real agent sessions, captured on
2026-12-20. Each one is framed in the Studio look (`brand/directions/a-studio/`), and `assemble.py` cuts it together
with the deck scenes into the final picture. You record only the voice.

```bash
python3 video/real/assemble.py     # -> video/out/v4-captioned.mp4 (final picture, 4:08), v4-silent.mp4, v4-edl.txt
```

## Rules

- Real footage stays real: same bytes, same timing. We add only framing, zoom, dimming and labels. Nothing is
  retyped, reordered or generated. Callouts point at lines that are really on screen.
- No secrets, tokens or personal paths on screen. The shell prompt is just `$ `.
- No billing or account panels, and no usage figures. The transcript parser (`session.py`) keeps a whitelist and
  drops every cost, usage, token, session id, uuid, duration and email field, even when the transcript has one.
- No speed claims: no "fast", no "instant", and no run times in captions, headlines or callouts.
- Hub pages: the Hub's own top bar (with its logo) is cropped off. Our frame shows the URL as text.
- Each shot names its source, top right: `real run`, `real page`, `real file`, `real session`, `real config` or
  `huggingface.co · captured <date>`.

## The Studio frame

Every real shot has the same frame, made by `shell.js` and `studio.css`:

- the chapter rail top left (`01 Problem · 02 How it's built · 03 Demo · 04 Fireworks Nexus`), with the current
  chapter lit;
- a thin progress bar for the whole video;
- the headline (8 words at most; a long one shrinks to the stage width);
- the footage in a window with glass, grain and a soft vignette.

The bottom 150 px stay empty for the captions. The chapter, headline and start time of each shot come from
`edl.json`.

## Clips (`video/out/real/`, git-ignored)

| Shot | File | Length | What it is |
|---|---|---|---|
| 4 | `hub-search.mp4` | 6 s | huggingface.co/datasets?other=LeRobot, slow push-in. The count is the Hub's own on that day. |
| 7 | `nexus-label-session.mp4` | 12 s | Real transcript `sessions/nexus-label.jsonl`: Claude Code via Fireworks Nexus labels `batch-342` and writes `answers/batch-342.json`. |
| 8 | `nexus-files.mp4` | 8 s | `data/batches/batch-342.json` (task `"test"`), then `data/answers/batch-342.json` (`uninformative`). |
| 10 | `hub-whyynnot-live.mp4` | 4 s | The demo's input dataset on the Hub, its episode preview playing in real time (DevTools screencast). |
| 11 | `term-diff.mp4` | 16 s | `uv run robocensus diff Whyynnot/stack_block_tower_3_sft_20261213_215139 cagataydev/so101-tic-tac-toe --offline` |
| 12 | `term-fix-plan.mp4` | 14 s | `uv run robocensus fix plan Whyynnot/stack_block_tower_3_sft_20261213_215139 --offline` |
| 14 | `term-fit-smolvla.mp4` | 16 s | `uv run robocensus fit --policy smolvla Whyynnot/stack_block_tower_3_sft_20261213_215139 --offline` |
| 15 | `term-fit-pi05.mp4` | 12 s | `uv run robocensus fit --policy pi05 235210zx/nero_grab4 --offline` |
| 17 | `site-partners.mp4` | 8 s | The RoboCensus explorer's partner finder, served locally from the clone's `site/`. |
| 17b | `nexus-mcp-session.mp4` | 12 s | Real transcript `sessions/nexus-mcp.jsonl`: Claude Code via Fireworks Nexus calls `census_diff` and `census_fit` over MCP. |
| 7, fallback | `nexus-files-intro.mp4` | 12 s | `INSTRUCTIONS.md`, then the batch file. Used only if the label transcript is missing. |
| 17b, fallback | `mcp-card.mp4` | 12 s | The real MCP config from `README.md` and the 11 tool names from `src/robocensus/mcp_tools.py`. Used only if the MCP transcript is missing. |

Also: `raw/` (the `script` captures, timing logs and uncropped page captures, kept as an audit trail) and `stills/`
(frames of each clip for review). `capture.py` still captures `help` and `validate`; v4 does not use them.

Each clip is 1920×1080, 30 fps, H.264 (yuv420p, CRF 20), and exactly as long as its shot.

## Terminal shots: focus, not walls of text

1. `capture.py` runs each command once to warm up, then runs it again under util-linux `script` with a timing
   log, in `/home/user/robocensus`.
2. `record_terminal.js` replays those bytes in xterm.js in headless Chromium, at their recorded timing.
3. Once the output is on screen, the camera zooms and pans onto the key lines. The other lines dim, and numbered
   callouts name what matters:
   - `diff`: Verdict: FIXABLE, then the one camera rename.
   - `fix plan`: the exact partners today, then one rename joins the larger group. Both numbers are read from the
     real output.
   - `fit smolvla`: two renames, one empty slot, then the exact training command.
   - `fit pi05`: the `[WARN]` line, a silent failure caught before training.

The replay adds only the amber `$ ` prompt, the command line, short pauses and the camera. Every byte of output is
the captured one, in its order. `UV_NATIVE_TLS` is unset for the runs (it only makes uv print a deprecation
warning). The runs make no network request.

## Agent sessions (shots 7 and 17b)

The sessions ran Claude Code with the configuration that `nexus claude` sets up (Fireworks Nexus, model `auto`).
The header says "Claude Code · via Fireworks Nexus".

- `session.py` turns a stream-json transcript into a few events: the prompt, tool calls with short arguments,
  denied calls (shown dim, "denied by --allowedTools"), tool results trimmed to their key lines with `…`, and an
  excerpt of the final answer.
- The badge "model: auto → served …" is read from the transcript.
- Paths under `/tmp/<dir>/` are shown relative (`answers/batch-342.json`).
- `session.html` and `record_session.js` render each event in turn, paced to 12 s; the answer is typed out.
- The MCP transcript has no user prompt, so the clip shows the prompt from `docs/video-script.md`, and says so.

If a transcript is missing, `assemble.py` uses the shot's `fallback` clip and headline from `edl.json`.

## Captions

`captions.py` writes `video/out/captions.srt` and `video/out/captions.ass` from the "Say" column of
`docs/video-script.md`, word for word.

- There is one caption per shot. It is on screen from the cut to the next cut, so it can be read aloud while the
  video plays: it never appears late and never changes mid-sentence.
- Each caption has at most 2 lines. A long caption gets a smaller font (22–40 px), so 2 lines always fit.
- Style: Inter, warm white, on a soft dark band, bottom centre, inside the bottom 150 px.
- `captions.py` stops if the script's shots or times differ from `edl.json`. It also stops if a number filled from
  the data (`edl.json` → `values`: committed data files, or the real `fix plan` output) is missing from that
  shot's Say line.

## Assembly

`python3 video/real/assemble.py` does everything, in this order:

1. It writes the captions.
2. It renders the two session clips again if their transcript (or the renderer) is newer.
3. It checks every source. A deck scene (`video/out/scene-01..10.mp4`) must exist and match its shot length within
   0.1 s, or the command stops with a clear message.
4. It encodes both cuts in one ffmpeg run:
   - `v4-silent.mp4`, the picture without captions;
   - `v4-captioned.mp4`, the same picture with the captions burned in. This is the final picture.
5. It writes `v4-edl.txt`: timecodes, sources, headlines and the line to say for each shot.

Cuts are exact. 8-frame cross-fades are centred on each cut. A real clip that is a frame short holds its last frame.

`--draft` previews the cut before the deck is final: a missing scene becomes a placeholder card, and a scene of
the wrong length is cut or held. `--txt-only` writes only the captions and `v4-edl.txt`.

The cuts are silent. You record only your voice; `mux_voice.py` lays it under `v4-captioned.mp4`. Read each
caption while its shot plays.

## Rebuild everything

From ``, run `bash video/real/build.sh`. It needs uv, util-linux `script`, Node with Playwright and Chromium,
ffmpeg, the Inter and JetBrains Mono fonts, the exported clone at `/home/user/robocensus`, and network to
huggingface.co (for the Hub pages only). xterm.js is installed into `video/out/.deps/` (git-ignored). Single steps:

```bash
python3 video/real/capture.py diff              # one terminal capture
node video/real/record_terminal.js diff         # its replay with focus and callouts
node video/real/shoot_pages.js --compose-only   # re-frame the raw page captures, no network
node video/real/record_hub_live.js              # reuses raw/hub-live/ (--recapture to record again)
node video/real/record_files.js                 # nexus-files.mp4, nexus-files-intro.mp4
node video/real/record_cards.js                 # mcp-card.mp4
node video/real/record_session.js               # the session clips
python3 video/real/captions.py                  # captions only
python3 video/real/assemble.py                  # the v4 cut
```

## Decisions

- **One caption per shot, for the whole shot.** The user reads the captions aloud, so a caption may never change
  mid-sentence. Long lines get a smaller font, never a third line.
- **Callouts are short labels, not quotes.** They point at real lines and never replace them. The numbers in
  them come from the same output.
- **Session headlines.** Shot 7: "Claude Code on Fireworks Nexus labels batches". Shot 17b: "Claude Code on Nexus
  calls RoboCensus over MCP" (shrunk to fit). Neither shows a `nexus claude -p` command line: the sessions ran
  Claude Code with the config that `nexus claude` set up.
- **Denied tool calls stay visible.** They are dimmed, not hidden.
- **Captions use libass BorderStyle 4**, so there is one soft band behind the whole caption, not a box per line.
