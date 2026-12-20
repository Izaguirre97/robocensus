#!/usr/bin/env node
// Replay terminal runs captured by capture.py in xterm.js (headless Chromium), framed in the Studio look, and record MP4.
//
//   node video/real/record_terminal.js               every shot in FOCUS
//   node video/real/record_terminal.js diff          only these shots
//
// Input: raw/<shot>-<n>.log + raw/<shot>-<n>.timing (util-linux `script`, classic timing: "delay bytes").
// Output: video/out/real/term-<shot>.mp4 (exactly the EDL shot length) and stills/term-<shot>-{cmd,focus,last}.png.
// What the replay adds, and nothing else: the "$ " prompt, the command line shown at once (recalled from history),
// a 0.5 s pause before the output, and the next "$ " prompt. Every byte in between is the captured output, at its
// captured timing. Once it is on screen, a camera moves onto the key lines, the other rows are dimmed, the key
// substrings are outlined and numbered callouts name them. Nothing is retyped, reordered or edited.
'use strict';

const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');
const { REAL, OUT, RAW, STILLS, FPS, SIZE, DATE, encoder, shotFor } = require('./lib');

const LEAD = 0.4;      // empty prompt before the command line appears
const PAUSE = 0.5;     // command line on screen before the output starts
const FONT = { large: 24, dense: 20 };   // px, per capture profile (capture.py PROFILES)
const MAX_FONT = 48;   // px on screen when zoomed
const MOVE = 1.2;      // s, camera move between framings
const PROMPT = '\x1b[38;2;245;166;60m$\x1b[0m ';        // amber "$ "
const CMD_ON = '\x1b[38;2;243;241;236m', CMD_OFF = '\x1b[0m';
const SOURCE = `<b>real run</b> · robocensus · ${DATE}`;

// Per shot: the key lines (each `line` must match exactly one logical line of the real output), the substrings to
// outline, the callout text, and the camera stages (seconds after the output appears). {name} = edl.json value.
const FOCUS = {
  diff: {
    keys: [
      { line: ['FIXABLE: not mergeable'], marks: [['FIXABLE: not mergeable', 'FIXABLE']], card: 'Verdict: FIXABLE' },
      { line: ['observation.images.head -> observation.images.top'],
        marks: [['observation.images.head -> observation.images.top', 'observation.images.head -> observation.images.top']],
        card: 'The fix: one camera rename', delay: 1.2 },
    ],
    stages: [{ at: 0.5, keys: [0, 1], focus: [
      ['FIXABLE: not mergeable', 'FIXABLE: not mergeable as they are; a metadata fix closes the gap.'],
      ['observation.images.head -> observation.images.top', 'observation.images.head -> observation.images.top']] }],
  },
  'fix-plan': {
    keys: [
      { line: ['exact partners already'], marks: [['exact partners already', '{exact} exact partners']], card: '{exact} exact partners today' },
      { line: ['Optional: renaming'], marks: [['Optional: renaming', 'joins a larger group of {group}']], card: 'One rename joins {group}' },
    ],
    stages: [
      { at: 0.5, keys: [0], focus: [['exact partners already', '{exact} exact partners already (same robot_type, fps and features)']] },
      { at: 4.6, keys: [1], focus: [['Optional: renaming',
        'renaming observation.images.head → observation.images.top joins a larger group of {group}']] },
    ],
  },
  'fit-smolvla': {
    keys: [
      { line: ['[RENAME] camera keys differ'], card: 'Two renames', marks: [
        ['[RENAME] camera keys differ', 'observation.images.head → observation.images.camera1'],
        ['[RENAME] camera keys differ', 'observation.images.wrist → observation.images.camera2']] },
      { line: ['[TUNE  ] no dataset camera for', 'fix: --policy.empty_cameras=1'], card: 'One empty slot', marks: [
        ['[TUNE  ] no dataset camera for', 'no dataset camera for observation.images.camera3'],
        ['fix: --policy.empty_cameras=1', '--policy.empty_cameras=1']] },
      { line: ['lerobot-train --policy.path'], card: 'The exact training command',
        marks: [['lerobot-train --policy.path', 'lerobot-train']] },
    ],
    stages: [
      { at: 0.4, keys: [0], focus: [['[RENAME] camera keys differ', '[RENAME] camera keys differ: observation.images.head → observation.images.camera1'],
        ['[RENAME] camera keys differ', 'observation.images.wrist → observation.images.camera2']] },
      { at: 4.0, keys: [1], focus: [['[TUNE  ] no dataset camera for', '[TUNE  ] no dataset camera for observation.images.camera3'],
        ['fix: --policy.empty_cameras=1', 'fix: --policy.empty_cameras=1']] },
      { at: 7.6, keys: [2], focus: [['lerobot-train --policy.path', 'lerobot-train --policy.path=lerobot/smolvla_base']], cols: [0, 96] },
    ],
  },
  'fit-pi05': {
    keys: [
      { line: ['[WARN  ] empty slot base_0_rgb'], card: 'Silent failure, caught before training',
        marks: [['[WARN  ] empty slot base_0_rgb', '[WARN  ] empty slot base_0_rgb comes before filled slot left_wrist_0_rgb']] },
    ],
    stages: [{ at: 0.4, keys: [0], focus: [['[WARN  ] empty slot base_0_rgb',
      '[WARN  ] empty slot base_0_rgb comes before filled slot left_wrist_0_rgb']] }],
  },
};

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
  if (shot.segments.length !== 1) throw new Error('focus shots replay one command');
  const seg = shot.segments[0];
  const ev = [{ t: 0, bytes: Buffer.from(PROMPT) }, { t: LEAD, bytes: Buffer.from(CMD_ON + seg.cmd + CMD_OFF) },
    { t: LEAD + PAUSE, bytes: Buffer.from('\r\n') }];
  const chunks = readSegment(seg);
  for (const c of chunks) ev.push({ t: LEAD + PAUSE + c.t, bytes: c.bytes });
  const tOut = LEAD + PAUSE + chunks[chunks.length - 1].t;
  ev.push({ t: tOut + 1 / FPS, bytes: Buffer.from(PROMPT) });
  return { ev, tOut, cmd: seg.cmd };
}

function resolveSpec(spec, fill) {
  const f = (x) => (typeof x === 'string' ? fill(x) : Array.isArray(x) ? x.map(f) : x);
  return { keys: spec.keys.map((k) => ({ ...k, line: f(k.line), marks: f(k.marks), card: f(k.card) })),
    stages: spec.stages.map((s) => ({ ...s, focus: f(s.focus) })) };
}

async function record(browser, name, shot) {
  const clip = `term-${name}.mp4`;
  const edl = shotFor(clip);
  const spec = resolveSpec(FOCUS[name], edl.fill);
  const fontSize = FONT[shot.profile];
  const page = await browser.newPage({ viewport: SIZE, deviceScaleFactor: 1 });
  await page.goto('file://' + path.join(REAL, 'term.html'));
  await page.evaluate((o) => window.setup(o), { shell: { ...edl.shell, source: SOURCE },
    cols: shot.cols, rows: shot.rows, fontSize, title: '~/robocensus' });
  const { ev, tOut, cmd } = timeline(shot);
  const cmdLen = cmd.length + 2;
  const cmdRows = Math.ceil(cmdLen / shot.cols), cmdCols = Math.min(cmdLen, shot.cols);
  await page.evaluate((o) => window.frameCommand(o), { cmdRows, cmdCols, maxFont: MAX_FONT, fontSize });
  const frames = Math.round(edl.len * FPS);
  if (tOut + spec.stages[spec.stages.length - 1].at + MOVE + 2 > edl.len) throw new Error(`${name}: shot too short`);
  const enc = encoder(path.join(OUT, clip));
  fs.mkdirSync(STILLS, { recursive: true });
  const stills = { cmd: Math.round((tOut - 0.2) * FPS), focus: Math.round((tOut + spec.stages[0].at + MOVE + 1.5) * FPS), last: frames - 1 };
  let next = 0, info = null;
  for (let f = 0; f < frames; f++) {
    const t = f / FPS;
    while (next < ev.length && ev[next].t <= t + 1e-9) {
      await page.evaluate((b) => window.feed(b), ev[next].bytes.toString('base64'));
      next++;
    }
    if (!info && next === ev.length) {
      info = await page.evaluate((s) => window.focus(s), { ...spec, cmdRows, cmdCols, maxFont: MAX_FONT, fontSize, move: MOVE,
        stages: spec.stages.map((s) => ({ ...s, at: s.at + tOut })) });
      await page.evaluate((d) => window.setDelays(d), spec.keys.map((k) => k.delay || 0));
    }
    await page.evaluate((x) => window.seek(x), t);
    const png = await page.screenshot({ type: 'png' });
    await enc.write(png);
    for (const [k, at] of Object.entries(stills)) if (f === at) fs.writeFileSync(path.join(STILLS, `term-${name}-${k}.png`), png);
  }
  await enc.end();
  await page.close();
  console.log(`${clip}  ${(frames / FPS).toFixed(2)} s  output at ${tOut.toFixed(2)} s  font on screen: command ${info.cmdFont} px, `
    + `focus ${info.font.join(' / ')} px`);
}

async function main() {
  const manifest = JSON.parse(fs.readFileSync(path.join(RAW, 'manifest.json'), 'utf8'));
  const names = process.argv.slice(2).length ? process.argv.slice(2) : Object.keys(FOCUS);
  const browser = await chromium.launch();
  try {
    for (const name of names) {
      if (!FOCUS[name]) throw new Error(`${name}: no focus spec (shots: ${Object.keys(FOCUS).join(', ')})`);
      await record(browser, name, manifest[name]);
    }
  } finally {
    await browser.close();
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
