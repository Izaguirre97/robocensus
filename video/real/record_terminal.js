#!/usr/bin/env node
// Replay terminal runs captured by capture.py in xterm.js (headless Chromium) and record them to MP4.
//
//   node video/real/record_terminal.js               every shot in video/out/real/raw/manifest.json
//   node video/real/record_terminal.js diff help     only these shots
//
// Input: raw/<shot>-<n>.log + raw/<shot>-<n>.timing (util-linux `script`, classic timing: "delay bytes").
// Output: video/out/real/term-<shot>.mp4 and stills/term-<shot>-last.png.
// What the replay adds, and nothing else: the "$ " prompt, the command line shown at once (recalled from
// history), a 0.6 s pause before the output, the next "$ " prompt, and a 3 s hold on the final screen.
// Every byte between the command line and the next prompt is the captured output, at its captured timing.
'use strict';

const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');
const { REAL, OUT, RAW, STILLS, FPS, SIZE, DATE, encoder } = require('./lib');

const LEAD = 0.5;      // empty prompt before the command line appears
const PAUSE = 0.6;     // command line on screen before the output starts
const BETWEEN = 1.2;   // prompt on screen between two commands of one shot
const HOLD = 3.0;      // final screen
const FONT = { large: 24, dense: 20 };   // px, per capture profile (capture.py PROFILES)
const PROMPT = '\x1b[38;2;242;163;58m$\x1b[0m ';        // amber "$ "
const CMD_ON = '\x1b[38;2;246;244;239m', CMD_OFF = '\x1b[0m';

const TITLES = { validate: 'robocensus · scratch copy of the clone' };
const CAPTIONS = { validate: `<b>real run</b> · robocensus · scratch copy · ${DATE}` };

// Captured output bytes and their times (s, from the moment the command starts).
function readSegment(seg) {
  const log = fs.readFileSync(path.join(RAW, seg.log));
  const body = log.subarray(log.indexOf(0x0a) + 1);       // skip `script`'s header line
  const rows = fs.readFileSync(path.join(RAW, seg.timing), 'utf8').trim().split('\n');
  const chunks = [];
  let t = 0, off = 0;
  for (const row of rows) {
    const [delay, n] = row.trim().split(/\s+/).map(Number);
    t += delay;
    chunks.push({ t, bytes: body.subarray(off, off + n) });
    off += n;
  }
  return chunks;
}

function timeline(shot) {
  const ev = [{ t: 0, bytes: Buffer.from(PROMPT) }];
  let t = LEAD;
  shot.segments.forEach((seg, i) => {
    if (i > 0) t += BETWEEN;
    ev.push({ t, bytes: Buffer.from(CMD_ON + seg.cmd + CMD_OFF) });
    const start = t + PAUSE;
    ev.push({ t: start, bytes: Buffer.from('\r\n') });
    const chunks = readSegment(seg);
    for (const c of chunks) ev.push({ t: start + c.t, bytes: c.bytes });
    t = start + chunks[chunks.length - 1].t + 1 / FPS;
    ev.push({ t, bytes: Buffer.from(PROMPT) });
  });
  return { ev, end: t + HOLD };
}

async function record(browser, name, shot) {
  const page = await browser.newPage({ viewport: SIZE, deviceScaleFactor: 1 });
  await page.goto('file://' + path.join(REAL, 'term.html'));
  const box = await page.evaluate((o) => window.setup(o), {
    cols: shot.cols, rows: shot.rows, fontSize: FONT[shot.profile], title: TITLES[name] || 'robocensus · bash',
    caption: CAPTIONS[name] || `<b>real run</b> · robocensus · ${DATE}`,
  });
  if (box.width > SIZE.width - 80 || box.top + box.height > SIZE.height - 66) {
    throw new Error(`${name}: terminal window ${box.width}x${box.height} does not fit the frame`);
  }
  const { ev, end } = timeline(shot);
  const out = path.join(OUT, `term-${name}.mp4`);
  const enc = encoder(out);
  const frames = Math.ceil(end * FPS);
  let next = 0, png = null;
  for (let f = 0; f < frames; f++) {
    const t = f / FPS;
    let changed = false;
    while (next < ev.length && ev[next].t <= t + 1e-9) {
      await page.evaluate((b) => window.feed(b), ev[next].bytes.toString('base64'));
      next++; changed = true;
    }
    if (changed || !png) png = await page.screenshot({ type: 'png' });
    await enc.write(png);
  }
  await enc.end();
  fs.mkdirSync(STILLS, { recursive: true });
  fs.writeFileSync(path.join(STILLS, `term-${name}-last.png`), png);
  await page.close();
  console.log(`term-${name}.mp4  ${(frames / FPS).toFixed(2)} s  window ${box.width}x${box.height}`);
}

async function main() {
  const manifest = JSON.parse(fs.readFileSync(path.join(RAW, 'manifest.json'), 'utf8'));
  const names = process.argv.slice(2).length ? process.argv.slice(2) : Object.keys(manifest);
  const browser = await chromium.launch();
  try {
    for (const name of names) await record(browser, name, manifest[name]);
  } finally {
    await browser.close();
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
