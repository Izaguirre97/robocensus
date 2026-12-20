# RoboCensus promo (60 s, no voice)

A short, muted promo for social media and the project README. Kinetic type and on-screen captions carry the story,
so it works on autoplay with the sound off. It is separate from the hackathon demo video (`video/deck.html`).

One timeline, three layouts. Each aspect ratio has its own layout, not a crop or a letterbox:

| File | Size | Where it goes |
|---|---|---|
| `promo-16x9.mp4` | 1920×1080 | X, YouTube, the README |
| `promo-1x1.mp4` | 1080×1080 | LinkedIn and Instagram feed |
| `promo-9x16.mp4` | 1080×1920 | Shorts, Reels, TikTok (text stays out of the top 220 px and the bottom 380 px) |
| `promo-teaser.mp4`, `promo-teaser.gif` | 1280 / 960 wide | a 6 s loop of the logo reveal, for the README |

All renders go to `video/out/` (git-ignored). Copy the ones you publish to wherever they are hosted.

## Preview

From ``:

```bash
python3 -m http.server 8000
# open http://localhost:8000/video/promo/promo.html?ar=16x9   (or ?ar=1x1, ?ar=9x16)
```

Keys: `Space` pause, `←`/`→` one second (with `Shift`: five), `Home` restart, `1`/`2`/`3` switch ratio,
`S` safe-area overlay, `F` full screen. Add `&t=24.5` to start at a given time, `&safe=1` to show the safe areas.

## Render

Needs Node, Playwright with Chromium, ffmpeg with libx264, and the fonts of the look block in `promo.css` (today
Inter Display, Inter and JetBrains Mono).
From ``:

```bash
node video/promo/render-promo.js                 # three MP4s, a poster PNG per ratio, the teaser MP4 and GIF
node video/promo/render-promo.js --ar 9x16       # one ratio (comma list), no teaser
node video/promo/render-promo.js --teaser        # only the teaser
node video/promo/render-promo.js --check         # layout check: text outside the safe area, overflowing boxes
node video/promo/render-promo.js --stills 3      # a PNG every 3 s per ratio and a contact sheet
node video/promo/render-promo.js --at 9x16:31.5 --safe   # one still, with the safe areas drawn
```

MP4s are H.264, 30 fps, yuv420p, with `+faststart` and a silent AAC track (some platforms reject video with no
audio). The page has no clock of its own in render mode: the script seeks it frame by frame, so every render is the
same.

## Restyle

Every color, font, gradient, shadow and effect is a custom property in the "look" block at the top of
`promo.css`. That block is the only place to change: `promo.html`, `promo.js` and `shots.js` name no color and no
font (the dot grid and the logo read the properties), and `tests/test_video_promo.py` fails if one appears
elsewhere. The terminal keeps its own text colors (`--term-fg*`), so it stays readable on a light theme. After a
change, run `--check` and `--stills 3` before rendering. The render stops if the first font of a `--font-*`
property is not installed.

The look today is direction A · Studio (`brand/directions/a-studio`, notes in `brand/STUDIO.md`): the stage is a
near-black canvas with an amber and a cool glow (`--stage`; the dot grid canvas is screen-blended over it), glass
captions and panels (`--glass`), gradient headline type (`--hd-fill`, `--accent-fill`), film grain with a fixed seed
(`--grain`), and the Studio mark (gradient dots and fine rings; stop colors `--mark-*`).

## Music

None is bundled. To add music, put the MP4 in a video editor and use a track from a royalty-free library whose
license allows the platform you post to. Keep the captions: most viewers watch muted.

## What is on screen, and where it comes from

- Every number is read at load time from a committed file under `data/`, with the deck's binding attributes
  (`data-src`, `data-path`, `data-format`): `fix-proof.json`, `hub/hub.json`, `merge_key_parity.json`.
  If a value is missing, the promo shows "not measured" and the render stops.
- Terminal lines marked `data-runbook` are real output from `docs/demo-runbook.md` ("Video v2"), cut only at "…".
- Fixed text (an issue number, the repo URL, the license) is marked `data-literal`.
- The slot picture in the second hook is an illustration of lerobot#5118, and says so.
- Policy performance and training utility are "not measured". RoboCensus checks metadata and interfaces only.
- `tests/test_video_promo.py` checks the bindings, the runbook lines, the hand-typed digits, the wording and the
  timeline.
