#!/usr/bin/env node
// hub-whyynnot-live.mp4: the Hub's episode preview of the demo dataset, playing in real time, in a Studio window.
//
//   node video/real/record_hub_live.js              reuse the screencast in raw/hub-live/ (no network)
//   node video/real/record_hub_live.js --recapture  record a new screencast first (about 10 s, needs huggingface.co)
//
// Real-time screen capture of huggingface.co (Chrome DevTools screencast, frames kept with their own
// timestamps), so the robot video in the preview is the dataset's real recording at its real speed.
// The Hub's top navigation bar is cropped off. The clip is the EDL shot length, from LIVE_IN s of the screencast.
'use strict';

const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');
const { REAL, OUT, RAW, SIZE, FPS, DATE, encoder, run, shotFor } = require('./lib');

const URL_PATH = '/datasets/Whyynnot/stack_block_tower_3_sft_20261213_215139';
const SECONDS = 10;
const NAV = 65;                       // Hub top navigation bar height at 1920 px (measured by shoot_pages.js)
const LIVE_IN = 1.0;                  // s into the screencast where the shot starts
const REGION = { x: 170, y: 0, w: 1750 };   // page pixels shown in the window (title, tags, episode preview)
const CORNER = 16;                    // the live overlay stops above the window's rounded bottom corners
const CAPTION = `<b>huggingface.co</b> · screen capture in real time · ${DATE}`;

async function recapture(dir) {
  fs.rmSync(dir, { recursive: true, force: true });
  fs.mkdirSync(dir, { recursive: true });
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
  fs.writeFileSync(path.join(dir, 'frames.txt'), lines.join('\n') + '\n');
}

// The Studio shell and window, with the still capture of the same page in the view (progress bar moving).
async function base(edl, file) {
  const raw = path.join(RAW, 'hub-whyynnot.raw.png');   // still capture of the same page (shoot_pages.js)
  if (!fs.existsSync(raw)) throw new Error('run shoot_pages.js hub-whyynnot first');
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: SIZE, deviceScaleFactor: 1 });
    await page.goto('file://' + path.join(REAL, 'frame.html'));
    const info = await page.evaluate((o) => window.setup(o), { shell: { ...edl.shell, source: CAPTION },
      src: `data:image/png;base64,${fs.readFileSync(raw).toString('base64')}`, host: 'huggingface.co', path: URL_PATH });
    const enc = encoder(file);
    const frames = Math.round(edl.len * FPS);
    for (let f = 0; f < frames; f++) {
      await page.evaluate(([t, r]) => window.seek(t, r), [f / FPS, REGION]);
      await enc.write(await page.screenshot({ type: 'png' }));
    }
    await enc.end();
    return info.view;
  } finally {
    await browser.close();
  }
}

async function main() {
  const dir = path.join(RAW, 'hub-live');
  if (process.argv.includes('--recapture') || !fs.existsSync(path.join(dir, 'frames.txt'))) await recapture(dir);
  const edl = shotFor('hub-whyynnot-live.mp4');
  const baseFile = path.join(dir, 'studio-base.mp4');
  const view = await base(edl, baseFile);
  const s = view.w / REGION.w;
  const w = Math.round(view.w), h = Math.round(view.h) - CORNER;
  const crop = { w: REGION.w, h: Math.round(h / s), x: REGION.x, y: NAV + REGION.y };
  await run('ffmpeg', ['-y', '-loglevel', 'error', '-i', baseFile, '-f', 'concat', '-safe', '0', '-i', path.join(dir, 'frames.txt'),
    '-filter_complex',
    `[1:v]fps=${FPS},trim=start=${LIVE_IN}:duration=${edl.len},setpts=PTS-STARTPTS,`
    + `crop=${crop.w}:${crop.h}:${crop.x}:${crop.y},scale=${w}:${h}[pg];`
    + `[0:v][pg]overlay=${Math.round(view.x)}:${Math.round(view.y)}:eof_action=repeat,format=yuv420p[v]`,
    '-map', '[v]', '-t', String(edl.len), '-r', String(FPS), '-c:v', 'libx264', '-preset', 'medium', '-crf', '20',
    '-movflags', '+faststart', path.join(OUT, 'hub-whyynnot-live.mp4')]);
  console.log(`hub-whyynnot-live.mp4  ${edl.len} s (shot ${edl.n}), live from ${LIVE_IN} s of the screencast`);
}

main().catch((e) => { console.error(e); process.exit(1); });
