#!/usr/bin/env node
// nexus-files.mp4: the real files of the census labeling loop, in a code-viewer frame (about 16 s).
//
//   node video/real/record_files.js
//
// 1. data/batches/INSTRUCTIONS.md, lines 1-22 (written by `normalize export-batches`; read by the agent)
// 2. data/batches/batch-342.json, the facts of kimyg119/ffw_bg2_rev4_test_v2 (tasks: ["test"])
// 3. data/answers/batch-342.json, the agent's answer for it: "task_status": "uninformative", in amber
// Text is read from the exported clone at render time, nothing retyped. Long lines are clipped at the right
// edge (an ellipsis marks the cut); skipped line ranges show as a "…" row with no line number.
'use strict';

const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');
const { REAL, OUT, STILLS, FPS, SIZE, DATE, encoder } = require('./lib');

const DATA = '/home/user/robocensus/data';
const REPO = 'kimyg119/ffw_bg2_rev4_test_v2';
const UNINFORMATIVE = '"task_status": "uninformative"';

function fileLines(rel) {
  return fs.readFileSync(path.join(DATA, rel), 'utf8').split('\n');
}

// ranges: [[first, last], ...] (1-based, inclusive); a "…" row goes between ranges that do not touch.
function excerpt(lines, ranges, opts = {}) {
  const out = [];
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

function panels() {
  const instr = fileLines('batches/INSTRUCTIONS.md');
  const batch = fileLines('batches/batch-342.json');
  const answer = fileLines('answers/batch-342.json');
  const rec = batch.findIndex((l) => l.includes(`"repo_id": "${REPO}"`)) + 1;          // 1-based
  const open = batch.lastIndexOf('  {', rec - 1) + 1;                                   // the record's "{"
  const close = batch.indexOf('  },', rec - 1) + 1;                                     // and its "},"
  const top = batch.findIndex((l) => l.startsWith(' "batch_id"')) + 1;
  const ans = answer.findIndex((l) => l.includes(`"repo_id": "${REPO}"`)) + 1;
  if (!rec || !ans || !answer[ans - 1].includes(UNINFORMATIVE)) throw new Error('example record not found as expected');
  return [
    { dir: 'data/batches/', name: 'INSTRUCTIONS.md', from: 0, to: 4.6, hlAt: 2.4,
      caption: `<b>real file</b> · the instructions the <b>nexus claude</b> agent followed · robocensus repo · ${DATE}`,
      lines: excerpt(instr, [[1, 22]], { hl: (n) => n === 19 || n === 20 }) },
    { dir: 'data/batches/', name: 'batch-342.json', from: 4.2, to: 9.2, hlAt: 6.4,
      caption: `<b>real file</b> · one batch of 10 datasets: facts only, written by code · robocensus repo · ${DATE}`,
      lines: excerpt(batch, [[1, 2], [top, top + 1], [open, open + 2], [close - 7, close]],
        { hl: (n, t) => n === rec || t.trim() === '"test"' }) },
    { dir: 'data/answers/', name: 'batch-342.json', from: 8.8, to: 16.0, hlAt: 10.6,
      caption: `<b>real file</b> · the agent's answer (Fireworks Nexus, Auto router); code then validates it · robocensus repo · ${DATE}`,
      lines: excerpt(answer, [[1, answer.length - 1]], { hl: (n) => n === ans, wrap: true, mark: UNINFORMATIVE }) },
  ];
}

async function main() {
  const spec = panels();
  const end = spec[spec.length - 1].to;
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: SIZE, deviceScaleFactor: 1 });
    await page.goto('file://' + path.join(REAL, 'files.html'));
    const { tooTall } = await page.evaluate((s) => window.setup(s), spec);
    if (tooTall) throw new Error('an excerpt does not fit the frame');
    await page.evaluate(() => window.markLast());
    const out = path.join(OUT, 'nexus-files.mp4');
    const enc = encoder(out);
    let lastKey = null, png = null;
    const frames = Math.round(end * FPS);
    fs.mkdirSync(STILLS, { recursive: true });
    for (let f = 0; f < frames; f++) {
      const key = await page.evaluate((t) => window.seek(t), f / FPS);
      if (key !== lastKey) { png = await page.screenshot({ type: 'png' }); lastKey = key; }
      await enc.write(png);
      for (const at of [3.5, 8.0, 15.0]) if (f === Math.round(at * FPS)) fs.writeFileSync(path.join(STILLS, `nexus-files-${at}.png`), png);
    }
    await enc.end();
    console.log(`nexus-files.mp4  ${(frames / FPS).toFixed(1)} s`);
  } finally {
    await browser.close();
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
