#!/usr/bin/env node
// Render the video deck to MP4 clips, frame by frame.
//
//   node video/render.js                  every scene → video/out/scene-01.mp4 … scene-10.mp4, plus deck-full.mp4 and
//                                         contact-sheet.png (one still per scene, 5 × 2)
//   node video/render.js --scenes 2,6     only those scenes (no deck-full.mp4)
//   node video/render.js --stills         only the contact sheet (one frame per scene), no video
//   node video/render.js --at 4:13.5      one still of scene 4 at 13.5 s → video/out/at-04-13.5.png (repeatable)
//
// Needs Node, Playwright with Chromium (`require('playwright')`), ffmpeg with libx264, and the Inter,
// Inter Display and JetBrains Mono fonts installed. The deck runs in ?render=1 mode: no clock of its own;
// this script calls deck.seek(t) for every frame, so motion is exact at any speed of the machine.
// It serves the repo root itself (the deck reads data/ over HTTP). Nothing is uploaded.
'use strict';

const fs = require('fs');
const http = require('http');
const path = require('path');
const { spawn } = require('child_process');
const { chromium } = require('playwright');

const ROOT = path.resolve(__dirname, '..');
const OUT = path.join(__dirname, 'out');
const FPS = 30;
const SIZE = { width: 1920, height: 1080 };
const TYPES = { '.html': 'text/html', '.css': 'text/css', '.js': 'text/javascript', '.json': 'application/json',
  '.svg': 'image/svg+xml', '.png': 'image/png', '.gz': 'application/octet-stream', '.jsonl': 'application/x-ndjson' };

function parseArgs(argv) {
  const opts = { scenes: null, stills: false, at: [] };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--scenes') opts.scenes = argv[++i].split(',').map(Number);
    else if (a === '--stills') opts.stills = true;
    else if (a === '--at') { const [s, t] = argv[++i].split(':'); opts.at.push({ scene: Number(s), t: Number(t) }); }
    else throw new Error(`unknown argument ${a}`);
  }
  return opts;
}

function serve() { // static files under ROOT, read-only, no directory listing
  const server = http.createServer((req, res) => {
    const url = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    const file = path.normalize(path.join(ROOT, url));
    if (!file.startsWith(ROOT + path.sep)) { res.writeHead(403).end(); return; }
    fs.stat(file, (err, st) => {
      if (err || !st.isFile()) { res.writeHead(404).end(); return; }
      res.writeHead(200, { 'Content-Type': TYPES[path.extname(file)] || 'application/octet-stream', 'Content-Length': st.size });
      fs.createReadStream(file).pipe(res);
    });
  });
  return new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve(server)));
}

function run(cmd, args) {
  return new Promise((resolve, reject) => {
    const p = spawn(cmd, args, { stdio: ['ignore', 'ignore', 'pipe'] });
    let err = '';
    p.stderr.on('data', (d) => { err += d; });
    p.on('close', (code) => (code === 0 ? resolve() : reject(new Error(`${cmd} exited ${code}: ${err.slice(-800)}`))));
  });
}

function encoder(file) {
  const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-c:v', 'mjpeg', '-framerate', String(FPS), '-i', '-',
    '-c:v', 'libx264', '-preset', 'medium', '-crf', '16', '-pix_fmt', 'yuv420p', '-r', String(FPS),
    '-movflags', '+faststart', file], { stdio: ['pipe', 'ignore', 'pipe'] });
  let err = '';
  ff.stderr.on('data', (d) => { err += d; });
  const done = new Promise((resolve, reject) => ff.on('close', (code) => (code === 0 ? resolve() : reject(new Error(`ffmpeg: ${err.slice(-800)}`)))));
  return {
    write: (buf) => new Promise((resolve) => { if (ff.stdin.write(buf)) resolve(); else ff.stdin.once('drain', resolve); }),
    end: async () => { ff.stdin.end(); await done; },
  };
}

async function openDeck(browser, port) {
  const page = await browser.newPage({ viewport: SIZE, deviceScaleFactor: 1 });
  const errors = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  await page.goto(`http://127.0.0.1:${port}/video/deck.html?render=1`);
  await page.waitForFunction(() => window.deck && (window.deck.ready || window.deck.error), null, { timeout: 120000 });
  const info = await page.evaluate(() => ({ error: window.deck.error || null, missing: window.deck.missing, timeline: window.deck.timeline() }));
  if (info.error || errors.length) throw new Error(`deck failed: ${info.error || errors.join('; ')}`);
  const fonts = await page.evaluate(() => {
    const ctx = document.createElement('canvas').getContext('2d');
    const probe = 'RoboCensus 0123456789 % of';
    const width = (font) => { ctx.font = font; return ctx.measureText(probe).width; };
    return {
      'Inter Display': width('700 40px "Inter Display", monospace') !== width('700 40px monospace'),
      Inter: width('400 40px Inter, monospace') !== width('400 40px monospace'),
      'JetBrains Mono': width('500 40px "JetBrains Mono", serif') !== width('500 40px serif'),
    };
  });
  const absent = Object.keys(fonts).filter((f) => !fonts[f]);
  if (absent.length) throw new Error(`fonts not installed: ${absent.join(', ')} (the deck would fall back)`);
  if (info.missing.length) console.warn(`not measured (shown as such on screen):\n  ${info.missing.join('\n  ')}`);
  const cdp = await page.context().newCDPSession(page);
  return { page, cdp, timeline: info.timeline };
}

async function grab(deck, t, format) {
  await deck.page.evaluate((T) => window.deck.seek(T), t);
  const shot = await deck.cdp.send('Page.captureScreenshot', format === 'png'
    ? { format: 'png', captureBeyondViewport: false }
    : { format: 'jpeg', quality: 94, optimizeForSpeed: true, captureBeyondViewport: false });
  return Buffer.from(shot.data, 'base64');
}

function stillTime(s) { // a moment after the last build step, when the scene is complete
  return s.start + Math.min(s.duration - 0.5, (s.lastStep || 0) + 3);
}

async function renderScene(deck, s) {
  const file = path.join(OUT, `scene-${String(s.scene).padStart(2, '0')}.mp4`);
  const enc = encoder(file);
  const frames = Math.round(s.duration * FPS);
  const t0 = Date.now();
  for (let f = 0; f < frames; f++) await enc.write(await grab(deck, s.start + f / FPS, 'jpeg'));
  await enc.end();
  console.log(`${path.relative(ROOT, file)}  ${frames} frames, ${(frames / FPS).toFixed(2)} s  (rendered in ${((Date.now() - t0) / 1000).toFixed(0)} s)`);
  return file;
}

async function contactSheet(deck, timeline) {
  const files = [];
  for (const s of timeline) {
    const f = path.join(OUT, `still-${String(s.scene).padStart(2, '0')}.png`);
    fs.writeFileSync(f, await grab(deck, stillTime(s), 'png'));
    files.push(f);
  }
  const cols = 5, rows = Math.ceil(files.length / cols);
  const sheet = path.join(OUT, 'contact-sheet.png');
  await run('ffmpeg', ['-y', '-loglevel', 'error', '-framerate', '1', '-i', path.join(OUT, 'still-%02d.png'),
    '-vf', `scale=640:360,tile=${cols}x${rows}:padding=8:color=0x06080B`, '-frames:v', '1', sheet]);
  console.log(`${path.relative(ROOT, sheet)}  ${files.length} scenes`);
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  fs.mkdirSync(OUT, { recursive: true });
  const server = await serve();
  const browser = await chromium.launch();
  try {
    const deck = await openDeck(browser, server.address().port);
    const steps = await deck.page.evaluate(() => [...document.querySelectorAll('.scene')].map((el) => (el.dataset.auto || '').trim().split(/\s+/).filter(Boolean).map(Number)));
    const timeline = deck.timeline.map((s, i) => ({ ...s, lastStep: steps[i].length ? steps[i][steps[i].length - 1] : 0 }));
    for (const a of opts.at) {
      const s = timeline[a.scene - 1];
      const f = path.join(OUT, `at-${String(a.scene).padStart(2, '0')}-${a.t}.png`);
      fs.writeFileSync(f, await grab(deck, s.start + a.t, 'png'));
      console.log(path.relative(ROOT, f));
    }
    if (opts.at.length) return;
    if (!opts.stills) {
      const chosen = opts.scenes ? timeline.filter((s) => opts.scenes.includes(s.scene)) : timeline;
      const clips = [];
      for (const s of chosen) clips.push(await renderScene(deck, s));
      if (!opts.scenes) {
        const list = path.join(OUT, 'clips.txt');
        fs.writeFileSync(list, clips.map((c) => `file '${c.replace(/'/g, "'\\''")}'`).join('\n') + '\n');
        const full = path.join(OUT, 'deck-full.mp4');
        await run('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', list, '-c', 'copy', '-movflags', '+faststart', full]);
        fs.unlinkSync(list);
        const totalS = timeline.reduce((a, s) => a + Math.round(s.duration * FPS), 0) / FPS;
        console.log(`${path.relative(ROOT, full)}  ${totalS.toFixed(2)} s`);
      }
    }
    await contactSheet(deck, timeline);
  } finally {
    await browser.close();
    server.close();
  }
}

// video/promo/render-promo.js reuses the static server and the command runner.
module.exports = { ROOT, serve, run };

if (require.main === module) main().catch((err) => { console.error(err.message || err); process.exit(1); });
