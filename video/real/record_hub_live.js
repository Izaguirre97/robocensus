#!/usr/bin/env node
// hub-whyynnot-live.mp4: the Hub's episode preview of the demo dataset, playing in real time (about 10 s).
//
//   node video/real/record_hub_live.js
//
// Real-time screen capture of huggingface.co (Chrome DevTools screencast, frames kept with their own
// timestamps), so the robot video in the preview is the dataset's real recording at its real speed.
// The Hub's top navigation bar is cropped off; the page sits in the same neutral frame as hub-whyynnot.png.
'use strict';

const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');
const { REAL, OUT, RAW, SIZE, DATE, run } = require('./lib');

const URL_PATH = '/datasets/Whyynnot/stack_block_tower_3_sft_20261213_215139';
const SECONDS = 10;
const NAV = 65;                       // Hub top navigation bar height at 1920 px (measured by shoot_pages.js)
// the page area inside frame.html at 1920x1080, stopping 16 px above the window's rounded bottom corners
const VIEW = { x: 82, y: 95, w: 1760, h: 894 };
const CAPTION = `<b>huggingface.co</b> · screen capture in real time · ${DATE}`;

async function main() {
  const raw = path.join(RAW, 'hub-whyynnot.raw.png');   // still capture of the same page (shoot_pages.js)
  if (!fs.existsSync(raw)) throw new Error('run shoot_pages.js hub-whyynnot first');
  const dir = path.join(RAW, 'hub-live');
  fs.rmSync(dir, { recursive: true, force: true });
  fs.mkdirSync(dir, { recursive: true });
  const base = path.join(dir, 'frame.png');           // our frame + the still page underneath the live area
  const plain = await chromium.launch();
  try {
    const fp = await plain.newPage({ viewport: SIZE, deviceScaleFactor: 1 });
    await fp.goto('file://' + path.join(REAL, 'frame.html'));
    await fp.evaluate((o) => window.setup(o), { src: `data:image/png;base64,${fs.readFileSync(raw).toString('base64')}`,
      host: 'huggingface.co', path: URL_PATH, caption: CAPTION });
    await fp.screenshot({ path: base });
  } finally {
    await plain.close();
  }
  const proxy = process.env.HTTPS_PROXY || process.env.https_proxy;
  const browser = await chromium.launch(proxy ? { proxy: { server: proxy } } : {});
  const frames = [];
  try {
    const page = await browser.newPage({ viewport: SIZE, deviceScaleFactor: 1, locale: 'en-US' });
    await page.goto(`https://huggingface.co${URL_PATH}`, { waitUntil: 'load', timeout: 90000 });
    await page.waitForLoadState('networkidle', { timeout: 20000 }).catch(() => {});
    await page.waitForTimeout(3000);
    const cdp = await page.context().newCDPSession(page);
    cdp.on('Page.screencastFrame', (f) => {
      const file = path.join(dir, `f${String(frames.length).padStart(5, '0')}.jpg`);
      fs.writeFileSync(file, Buffer.from(f.data, 'base64'));
      frames.push({ file, t: f.metadata.timestamp });
      cdp.send('Page.screencastFrameAck', { sessionId: f.sessionId }).catch(() => {});
    });
    await cdp.send('Page.startScreencast', { format: 'jpeg', quality: 92, maxWidth: SIZE.width, maxHeight: SIZE.height });
    await page.waitForTimeout(SECONDS * 1000);
    await cdp.send('Page.stopScreencast');
  } finally {
    await browser.close();
  }
  if (frames.length < 2) throw new Error('no screencast frames');
  // concat list with each frame's real duration (its own timestamp to the next one)
  const lines = [];
  frames.forEach((f, i) => {
    const next = i + 1 < frames.length ? frames[i + 1].t : f.t + 1 / 30;
    lines.push(`file '${f.file}'`, `duration ${(next - f.t).toFixed(4)}`);
  });
  lines.push(`file '${frames[frames.length - 1].file}'`);
  const list = path.join(dir, 'frames.txt');
  fs.writeFileSync(list, lines.join('\n') + '\n');
  const span = frames[frames.length - 1].t - frames[0].t;
  await run('ffmpeg', ['-y', '-loglevel', 'error', '-loop', '1', '-i', base, '-f', 'concat', '-safe', '0', '-i', list,
    '-filter_complex',
    `[1:v]crop=${SIZE.width}:${Math.round(VIEW.h * SIZE.width / VIEW.w)}:0:${NAV},scale=${VIEW.w}:${VIEW.h},fps=30[pg];`
    + `[0:v][pg]overlay=${VIEW.x}:${VIEW.y}:shortest=1,format=yuv420p[v]`,
    '-map', '[v]', '-t', span.toFixed(3), '-r', '30', '-c:v', 'libx264', '-preset', 'medium', '-crf', '20',
    '-movflags', '+faststart', path.join(OUT, 'hub-whyynnot-live.mp4')]);
  console.log(`hub-whyynnot-live.mp4  ${span.toFixed(1)} s from ${frames.length} screencast frames`);
}

main().catch((e) => { console.error(e); process.exit(1); });
