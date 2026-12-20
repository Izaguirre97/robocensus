#!/usr/bin/env bash
# Rebuild every real clip and the silent rough cut. Run from :  bash video/real/build.sh
# Needs: uv, util-linux `script`, Node with Playwright + Chromium, ffmpeg, the Inter and JetBrains Mono fonts,
# the exported clone at /home/user/robocensus, and network to huggingface.co (for the Hub pages only).
# Outputs go to video/out/real/ and video/out/roughcut.mp4 (git-ignored). Nothing in the clone changes.
set -euo pipefail
cd "$(dirname "$0")/../.."

DEPS=video/out/.deps
if [ ! -d "$DEPS/node_modules/@xterm/xterm" ]; then
  mkdir -p "$DEPS"
  [ -f "$DEPS/package.json" ] || echo '{"name": "real-deps", "private": true}' > "$DEPS/package.json"
  (cd "$DEPS" && npm install --no-audit --no-fund @xterm/xterm@5)
fi

python3 video/real/capture.py        # real runs under `script` -> video/out/real/raw/*.log + *.timing
node video/real/record_terminal.js   # replay in xterm.js       -> term-*.mp4
node video/real/shoot_pages.js       # Hub pages + explorer      -> hub-*.png/.mp4, site-*.png/.mp4
node video/real/record_hub_live.js   # Hub episode preview, live -> hub-whyynnot-live.mp4
node video/real/record_files.js      # batch / answer files      -> nexus-files.mp4
python3 video/real/assemble.py       # EDL                       -> ../roughcut.mp4 + ../roughcut-edl.txt

git -C /home/user/robocensus status --short | (! grep .) || { echo "the clone changed" >&2; exit 1; }
echo "done: video/out/real/ and video/out/roughcut.mp4"
