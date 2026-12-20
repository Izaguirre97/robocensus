#!/usr/bin/env node
// Render a real Claude Code stream-json transcript (run with the configuration `nexus claude` sets up: Fireworks
// Nexus, model auto) as a Studio clip of the EDL shot length.
//
//   node video/real/record_session.js                    every transcript in video/real/sessions/ that the EDL uses
//   node video/real/record_session.js <jsonl> <clip.mp4> [--out <path>]
//
// sessions/nexus-label.jsonl -> video/out/real/nexus-label-session.mp4 (shot 7)
// sessions/nexus-mcp.jsonl   -> video/out/real/nexus-mcp-session.mp4   (shot 17b)
// session.py does the parsing (whitelist: model, prompt, tool calls, trimmed results, answer; never cost, usage,
// tokens, ids or emails). This script only lays the parsed events out and paces them over the shot.
'use strict';

const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');
const { chromium } = require('playwright');
const { REAL, ATLAS, OUT, STILLS, FPS, SIZE, encoder, shotFor } = require('./lib');

const SESSIONS = { 'nexus-label.jsonl': 'nexus-label-session.mp4', 'nexus-mcp.jsonl': 'nexus-mcp-session.mp4' };
const SOURCE = '<b>real session</b> · Claude Code via Fireworks Nexus · transcript';
const SCRIPT = path.join(ATLAS, 'docs', 'video-script.md');
// Which lines of each transcript are the key ones (regular expressions, see session.py). The MCP transcript has no
// prompt line; its prompt is the one docs/video-script.md documents for shot 17b.
const OPTS = {
  'nexus-label.jsonl': { key: 'labeling instructions|"test"|uninformative|kimyg119', anchor: 'kimyg119/ffw_bg2_rev4_test_v2',
    window: 4, answer: '^Wrote|kimyg119/ffw_bg2_rev4_test_v2', highlight: 'uninformative|"test"|kimyg119/ffw_bg2_rev4_test_v2' },
  'nexus-mcp.jsonl': { key: '"verdict"|"from"|"to"|"headline"|"fix": "--policy', answer: '^(Merge|SmolVLA fine-tune|Caveats)',
    highlight: 'fixable|fine_tune_only|observation\\.images\\.(head|top)|--policy\\.empty_cameras=1', promptShot: '17b' },
};

// The prompt quoted in a shot row of docs/video-script.md ("prompt: \"...\""), if any.
function scriptPrompt(shot) {
  const row = fs.readFileSync(SCRIPT, 'utf8').split('\n').find((l) => l.startsWith(`| ${shot} |`));
  const m = row && row.match(/prompt: "([^"]+)"/);
  return m ? m[1] : null;
}

async function render(browser, jsonl, clip, out) {
  const opts = OPTS[path.basename(jsonl)] || {};
  const parsed = JSON.parse(execFileSync('python3', [path.join(REAL, 'session.py'), jsonl, '--opts', JSON.stringify(opts)],
    { encoding: 'utf8' }));
  if (!parsed.events.length) throw new Error(`${jsonl}: no events`);
  const prompt = opts.promptShot ? scriptPrompt(opts.promptShot) : null;
  if (prompt && !parsed.events.some((e) => e.kind === 'prompt')) parsed.events.unshift({ kind: 'prompt', text: prompt, from: 'docs/video-script.md' });
  const edl = shotFor(clip);
  const page = await browser.newPage({ viewport: SIZE, deviceScaleFactor: 1 });
  await page.goto('file://' + path.join(REAL, 'session.html'));
  const info = await page.evaluate((o) => window.setup(o), { shell: { ...edl.shell, source: SOURCE },
    requested: parsed.requested_model, served: parsed.served_models, events: parsed.events, len: edl.len });
  const enc = encoder(out);
  const frames = Math.round(edl.len * FPS);
  fs.mkdirSync(STILLS, { recursive: true });
  for (let f = 0; f < frames; f++) {
    await page.evaluate((t) => window.seek(t), f / FPS);
    const png = await page.screenshot({ type: 'png' });
    await enc.write(png);
    if (f === Math.round(frames * 0.5) || f === frames - 1) {
      fs.writeFileSync(path.join(STILLS, `${path.basename(out, '.mp4')}-${f === frames - 1 ? 'last' : 'mid'}.png`), png);
    }
  }
  await enc.end();
  await page.close();
  console.log(`${path.relative(process.cwd(), out)}  ${edl.len} s  ${info.events} events  model: ${parsed.requested_model} → `
    + `${parsed.served_models.join(', ') || 'not in file'}`);
}

async function main() {
  const args = process.argv.slice(2);
  const outAt = args.indexOf('--out');
  const outArg = outAt >= 0 ? args.splice(outAt, 2)[1] : null;
  const jobs = args.length
    ? [[path.resolve(args[0]), args[1], outArg || path.join(OUT, args[1])]]
    : Object.entries(SESSIONS).map(([j, c]) => [path.join(REAL, 'sessions', j), c, path.join(OUT, c)])
      .filter(([j]) => fs.existsSync(j));
  if (!jobs.length) { console.log('no transcripts in video/real/sessions/: nothing to render'); return; }
  const browser = await chromium.launch();
  try {
    for (const [jsonl, clip, out] of jobs) await render(browser, jsonl, clip, out);
  } finally {
    await browser.close();
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
