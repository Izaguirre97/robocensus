#!/usr/bin/env node
// The real files of the census labeling loop, in a Studio code viewer.
//
//   node video/real/record_files.js
//
// nexus-files.mp4 (shot 8, 8 s):
//   1. data/batches/batch-342.json: the facts of kimyg119/ffw_bg2_rev4_test_v2, whose only task text is "test"
//   2. data/answers/batch-342.json: the agent's answer for it, "task_status": "uninformative"
// nexus-files-intro.mp4 (shot 7 when no nexus claude transcript is there, 12 s):
//   1. data/batches/INSTRUCTIONS.md, the loop the nexus claude agent followed
//   2. data/batches/batch-342.json, as above
// Text is read from the exported clone at render time, nothing retyped. Long lines are clipped at the right edge
// (an ellipsis marks the cut); skipped line ranges show as a "…" row with no line number.
'use strict';

const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');
const { REAL, OUT, STILLS, FPS, SIZE, DATE, encoder, shotFor } = require('./lib');

const DATA = '/home/user/robocensus/data';
const REPO = 'kimyg119/ffw_bg2_rev4_test_v2';
const UNINFORMATIVE = '"task_status": "uninformative"';
const SOURCE = `<b>real file</b> · robocensus repo · ${DATE}`;

function fileLines(rel) {
  return fs.readFileSync(path.join(DATA, rel), 'utf8').split('\n');
}

// ranges: [[first, last], ...] (1-based, inclusive); a "…" row goes between ranges that do not touch.
function excerpt(lines, ranges, opts = {}) {
  const out = [];
  if (ranges[0][0] > 1) out.push({ text: '…', gap: true });
  ranges.forEach(([a, b], i) => {
    if (i > 0 && a > ranges[i - 1][1] + 1) out.push({ text: '…', gap: true });
    for (let n = a; n <= b; n++) {
      const text = lines[n - 1];
      const row = { n, text };
      if (opts.hl && opts.hl(n, text)) { row.hl = true; row.wrap = Boolean(opts.wrap); row.mark = opts.mark; }
      out.push(row);
    }
  });
  if (ranges[ranges.length - 1][1] < lines.length - (lines[lines.length - 1] === '' ? 1 : 0)) out.push({ text: '…', gap: true });
  return out;
}

function sources() {
  const instr = fileLines('batches/INSTRUCTIONS.md');
  const batch = fileLines('batches/batch-342.json');
  const answer = fileLines('answers/batch-342.json');
  const rec = batch.findIndex((l) => l.includes(`"repo_id": "${REPO}"`)) + 1;          // 1-based
  const close = batch.indexOf('  },', rec - 1) + 1;                                     // the record's "},"
  const ans = answer.findIndex((l) => l.includes(`"repo_id": "${REPO}"`)) + 1;
  const step = (k) => instr.findIndex((l) => l.startsWith(`${k}. `)) + 1;
  if (!rec || !ans || !answer[ans - 1].includes(UNINFORMATIVE) || batch[close - 3].trim() !== '"test"') {
    throw new Error('example record not found as expected');
  }
  return {
    instructions: { dir: 'data/batches/', name: 'INSTRUCTIONS.md', card: 'Read, label, write one answer file', size: 26,
      lines: excerpt(instr, [[1, 1], [step(1), step(5)]], { hl: (n) => n === step(3) || n === step(4) }) },
    batch: { dir: 'data/batches/', name: 'batch-342.json', card: 'The only task text: "test"', size: 30,
      lines: excerpt(batch, [[close - 7, close - 1]], { hl: (n, t) => n === rec || t.trim() === '"test"', mark: '"test"' }) },
    answer: { dir: 'data/answers/', name: 'batch-342.json', card: 'Answer: uninformative. It abstains.', size: 30,
      lines: excerpt(answer, [[1, 1], [ans - 1, ans + 1]], { hl: (n) => n === ans, wrap: true, mark: UNINFORMATIVE }) },
  };
}

const CLIPS = {
  'nexus-files.mp4': (s) => [{ ...s.batch, from: 0, to: 3.8, hlAt: 0.5 }, { ...s.answer, from: 3.6, to: 8, hlAt: 4.1 }],
  'nexus-files-intro.mp4': (s) => [{ ...s.instructions, from: 0, to: 6.2, hlAt: 1.0 }, { ...s.batch, from: 6.0, to: 12, hlAt: 6.8 }],
};

async function render(browser, clip, panels) {
  const edl = shotFor(clip);
  const page = await browser.newPage({ viewport: SIZE, deviceScaleFactor: 1 });
  await page.goto('file://' + path.join(REAL, 'files.html'));
  const { tooTall } = await page.evaluate((s) => window.setup(s), { shell: { ...edl.shell, source: SOURCE }, panels });
  if (tooTall) throw new Error(`${clip}: an excerpt does not fit the frame`);
  const enc = encoder(path.join(OUT, clip));
  const frames = Math.round(edl.len * FPS);
  fs.mkdirSync(STILLS, { recursive: true });
  const at = panels.map((p) => Math.round((Math.min(p.to, edl.len) - 0.6) * FPS));
  for (let f = 0; f < frames; f++) {
    await page.evaluate((t) => window.seek(t), f / FPS);
    const png = await page.screenshot({ type: 'png' });
    await enc.write(png);
    const k = at.indexOf(f);
    if (k >= 0) fs.writeFileSync(path.join(STILLS, `${path.basename(clip, '.mp4')}-${k + 1}.png`), png);
  }
  await enc.end();
  await page.close();
  console.log(`${clip}  ${edl.len} s (shot ${edl.n})`);
}

async function main() {
  const src = sources();
  const browser = await chromium.launch();
  try {
    for (const [clip, make] of Object.entries(CLIPS)) await render(browser, clip, make(src));
  } finally {
    await browser.close();
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
