# Social and launch images

HTML sources for the profile images, banners, the LinkedIn carousel and the X post images. Every number on them is read from a committed data file when the page renders.

## Render

From the project root:

```bash
node brand/social/render.js                  # every image, plus png/carousel.pdf
node brand/social/render.js carousel-2       # one or more jobs by name
uv run pytest -q tests/test_social_kit.py    # bindings, sizes, copied terminal lines, wording
```

Needs Playwright with Chromium and the Inter, Inter Display and JetBrains Mono fonts. The script stops if a font is missing, if a bound value is missing, if text leaves the frame or a safe area, or if text is smaller than the job's minimum.

## Files

- `assets.json`: one job per image (page, output, size, smallest allowed text, safe areas, where it is used).
- `sources.json`: the data files a page can bind to.
- `social.js`: fills `[data-path]` elements, draws the dot field (1 dot = 100 datasets lerobot can read) and the mark (`[data-glyph]`, same drawing as `brand/mark-studio.svg`).
- `social.css`: shared layout and the look, direction A · Studio (`brand/directions/a-studio`, notes in `brand/STUDIO.md`): canvas, glass panels, amber glow, film grain, gradient headlines.
- `png/manifest.json`: the values each image was rendered with. The tests compare it with the current data, so a stale image fails.

## Rules for editing

- A number typed by hand needs `data-literal`; anything else comes from `data-path`.
- Terminal lines are copied from real runs as printed; cut only with "…".
- No third-party logos. Credits are text: Built with Fireworks Nexus, Data from the Hugging Face Hub, Works with LeRobot (Hugging Face).
