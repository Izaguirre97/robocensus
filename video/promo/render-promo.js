#!/usr/bin/env node
// Render the 60 s promo (video/promo/promo.html) frame by frame, in three aspect ratios.
//
//   node video/promo/render-promo.js                    promo-16x9.mp4, promo-1x1.mp4, promo-9x16.mp4, a poster PNG
//                                                       per ratio, promo-teaser.mp4 and promo-teaser.gif (16:9 loop)
//   node video/promo/render-promo.js --ar 9x16          only these ratios (comma list); no teaser
//   node video/promo/render-promo.js --teaser           only the teaser
//   node video/promo/render-promo.js --stills 3         a PNG every 3 s per ratio + a contact sheet, no video
//                                     [--offset 1.5]   (first still at 1.5 s)
//   node video/promo/render-promo.js --check            layout check: text outside the safe area, overflowing boxes
//   node video/promo/render-promo.js --at 9x16:12.5     one still (repeatable); add --safe to draw the safe areas
//
// Output: video/out/ (git-ignored). MP4s are H.264, 30 fps, yuv420p, +faststart, with a silent AAC track so that
// platforms that expect audio accept them. Needs Node, Playwright with Chromium, ffmpeg with libx264, and the
// fonts named first in the --font-* properties of promo.css (today Inter Display, Inter and JetBrains Mono).
// The page runs in ?render=1 mode: no clock of its own; this script calls promo.seek(t) for every frame.
// It serves the repo root itself (via ../render.js). Nothing is uploaded.
'use strict';

const fs = require('fs');
const path = require('path');
const { spawn } = require('child_process');
const { chromium } = require('playwright');
const { ROOT, serve, run } = require('../render.js');

const OUT = path.join(ROOT, 'video', 'out');
const FRAMES = path.join(OUT, 'promo-frames');
const FPS = 30;
const RATIOS = { '16x9': [1920, 1080], '1x1': [1080, 1080], '9x16': [1080, 1920] };
const POSTER = { shot: 'reveal', at: 5.0 }; // the logo, the tagline and "before you merge · before you fine-tune"
const TEASER = { shot: 'reveal', ar: '16x9', width: 1280, gifWidth: 960, gifFps: 15 };

function parseArgs(argv) {
  const opts = { ars: Object.keys(RATIOS), teaser: true, teaserOnly: false, stills: 0, offset: 0, at: [], safe: false, check: false };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--ar') { opts.ars = argv[++i].split(','); opts.teaser = false; }
    else if (a === '--teaser') { opts.teaserOnly = true; }
    else if (a === '--stills') opts.stills = Number(argv[++i]);
    else if (a === '--offset') opts.offset = Number(argv[++i]);
    else if (a === '--at') { const [ar, t] = argv[++i].split(':'); opts.at.push({ ar, t: Number(t) }); }
    else if (a === '--safe') opts.safe = true;
    else if (a === '--check') opts.check = true;
    else throw new Error(`unknown argument ${a}`);
  }
  for (const ar of [...opts.ars, ...opts.at.map((x) => x.ar)]) if (!RATIOS[ar]) throw new Error(`unknown ratio ${ar} (16x9, 1x1, 9x16)`);
  return opts;
}

async function openPromo(browser, port, ar, extra = '') {
  const [width, height] = RATIOS[ar];
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1 });
  const errors = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  await page.goto(`http://127.0.0.1:${port}/video/promo/promo.html?render=1&ar=${ar}${extra}`);
  await page.waitForFunction(() => window.promo && (window.promo.ready || window.promo.error), null, { timeout: 120000 });
  const info = await page.evaluate(() => ({ error: window.promo.error || null, missing: window.promo.missing,
    timeline: window.promo.timeline(), total: window.promo.total() }));
  if (info.error || errors.length) throw new Error(`promo failed (${ar}): ${info.error || errors.join('; ')}`);
  const fonts = await page.evaluate(() => { // the first family of each --font-* token in promo.css
    const ctx = document.createElement('canvas').getContext('2d');
    const probe = 'RoboCensus 0123456789 % of';
    const width = (font) => { ctx.font = font; return ctx.measureText(probe).width; };
    const out = {};
    // installed: the same width whichever generic family follows it; missing: the two fallbacks differ
    for (const fam of Object.values(window.promo.fonts())) {
      out[fam] = width(`700 40px "${fam}", monospace`) === width(`700 40px "${fam}", serif`);
    }
    return out;
  });
  const absent = Object.keys(fonts).filter((f) => !fonts[f]);
  if (absent.length) throw new Error(`fonts not installed: ${absent.join(', ')} (the promo would fall back)`);
  // The page shows "not measured" for a missing value; a published promo should not, so the render stops.
  if (info.missing.length) throw new Error(`values missing from data/ (the page shows "not measured"):\n  ${info.missing.join('\n  ')}`);
  const cdp = await page.context().newCDPSession(page);
  return { page, cdp, ar, width, height, timeline: info.timeline, total: info.total };
}

async function grab(p, t, format) {
  await p.page.evaluate((T) => window.promo.seek(T), t);
  const shot = await p.cdp.send('Page.captureScreenshot', format === 'png'
    ? { format: 'png', captureBeyondViewport: false }
    : { format: 'jpeg', quality: 95, optimizeForSpeed: true, captureBeyondViewport: false });
  return Buffer.from(shot.data, 'base64');
}

function encoder(file, seconds, { audio }) {
  const args = ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-c:v', 'mjpeg', '-framerate', String(FPS), '-i', '-'];
  if (audio) args.push('-f', 'lavfi', '-i', 'anullsrc=channel_layout=stereo:sample_rate=48000', '-map', '0:v', '-map', '1:a');
  args.push('-c:v', 'libx264', '-preset', 'slow', '-crf', '17', '-pix_fmt', 'yuv420p', '-r', String(FPS));
  if (audio) args.push('-c:a', 'aac', '-b:a', '128k', '-shortest');
  args.push('-t', seconds.toFixed(3), '-movflags', '+faststart', file);
  const ff = spawn('ffmpeg', args, { stdio: ['pipe', 'ignore', 'pipe'] });
  let err = '';
  ff.stderr.on('data', (d) => { err += d; });
  const done = new Promise((resolve, reject) => ff.on('close', (code) => (code === 0 ? resolve() : reject(new Error(`ffmpeg: ${err.slice(-800)}`)))));
  return {
    write: (buf) => new Promise((resolve) => { if (ff.stdin.write(buf)) resolve(); else ff.stdin.once('drain', resolve); }),
    end: async () => { ff.stdin.end(); await done; },
  };
}

async function renderVideo(p, file, { audio }) {
  const frames = Math.round(p.total * FPS);
  const enc = encoder(file, frames / FPS, { audio });
  const t0 = Date.now();
  for (let f = 0; f < frames; f++) await enc.write(await grab(p, f / FPS, 'jpeg'));
  await enc.end();
  console.log(`${path.relative(ROOT, file)}  ${p.width}x${p.height}, ${frames} frames, ${(frames / FPS).toFixed(2)} s  (rendered in ${((Date.now() - t0) / 1000).toFixed(0)} s)`);
}

function posterTime(p) {
  const s = p.timeline.find((x) => x.id === POSTER.shot);
  return s ? s.start + Math.min(POSTER.at, s.duration - 0.1) : p.total / 2;
}

async function stills(p, every, offset) {
  fs.mkdirSync(FRAMES, { recursive: true });
  const times = [];
  for (let t = offset; t < p.total; t += every) times.push(t);
  if (!offset) times.push(p.total - 0.05);
  const files = [];
  for (const [k, t] of times.entries()) {
    const f = path.join(FRAMES, `${p.ar}-${String(k).padStart(2, '0')}.png`);
    fs.writeFileSync(f, await grab(p, t, 'png'));
    files.push(f);
  }
  const cols = p.ar === '9x16' ? 7 : 6;
  const tw = p.ar === '16x9' ? 480 : 270, th = Math.round(tw * p.height / p.width);
  const sheet = path.join(OUT, `promo-${p.ar}-sheet.png`);
  await run('ffmpeg', ['-y', '-loglevel', 'error', '-framerate', '1', '-i', path.join(FRAMES, `${p.ar}-%02d.png`),
    '-vf', `scale=${tw}:${th},tile=${cols}x${Math.ceil(files.length / cols)}:padding=6:color=0x05101A`, '-frames:v', '1', sheet]);
  console.log(`${path.relative(ROOT, sheet)}  ${files.length} frames, every ${every} s: ${times.map((t) => t.toFixed(1)).join(' ')}`);
}

// Layout check, run in the page: visible text outside the stage or (9x16) inside the platform UI bands, and boxes
// whose content overflows them (once per shot, transforms off). Sampled every 0.25 s, outside the entering transition.
function layoutProblems([ar, settled]) {
  const W = innerWidth, H = innerHeight;
  const top = ar === '9x16' ? 220 : 8, bottom = ar === '9x16' ? H - 380 : H - 8;
  const out = [];
  const name = (el) => `${el.closest('.shot') ? el.closest('.shot').id : 'stage'} ${el.tagName.toLowerCase()}.${String(el.className).trim().replace(/\s+/g, '.')} "${el.textContent.trim().slice(0, 32)}"`;
  const shown = (el) => {
    let o = 1;
    for (let n = el; n && n.nodeType === 1; n = n.parentElement) {
      const cs = getComputedStyle(n);
      if (cs.display === 'none' || cs.visibility === 'hidden') return 0;
      o *= Number(cs.opacity);
    }
    return o;
  };
  for (const el of document.querySelectorAll('#stage *')) {
    if (el.closest('#safe') || shown(el) < 0.05) continue;
    if (![...el.childNodes].some((n) => n.nodeType === 3 && n.data.trim())) continue;
    const r = el.getBoundingClientRect();
    if (r.width === 0) continue;
    if (r.left < 8 || r.right > W - 8 || r.top < top || r.bottom > bottom) {
      out.push(`out of the safe area: ${name(el)} [${r.left.toFixed(0)}, ${r.top.toFixed(0)}, ${r.right.toFixed(0)}, ${r.bottom.toFixed(0)}]`);
    }
  }
  if (settled) { // layout overflow, measured without the animation transforms (layout does not change over time)
    const moved = [...document.querySelectorAll('#stage [style*="transform"]')].map((el) => [el, el.style.transform]);
    for (const [el] of moved) el.style.transform = 'none';
    for (const el of document.querySelectorAll('.shot.on .frame, .shot.on .frame > *')) {
      const tol = Math.max(12, 0.3 * parseFloat(getComputedStyle(el).fontSize)); // glyph overhang past a tight line box
      if (el.clientHeight && (el.scrollHeight > el.clientHeight + tol || el.scrollWidth > el.clientWidth + tol)) {
        out.push(`content overflows its box: ${name(el)} (${el.scrollWidth}x${el.scrollHeight} in ${el.clientWidth}x${el.clientHeight})`);
      }
    }
    for (const [el, tf] of moved) el.style.transform = tf;
  }
  return out;
}

async function check(p) {
  const seen = new Map();
  for (const s of p.timeline) {
    for (let t = s.start + s.td + 0.05; t < s.start + s.duration - 0.02; t += 0.25) {
      await p.page.evaluate((T) => window.promo.seek(T), t);
      const settled = t + 0.25 >= s.start + s.duration - 0.02;
      for (const msg of await p.page.evaluate(layoutProblems, [p.ar, settled])) if (!seen.has(msg)) seen.set(msg, t);
    }
  }
  if (!seen.size) console.log(`${p.ar}: layout ok (every shot, every 0.25 s)`);
  for (const [msg, t] of seen) console.log(`${p.ar} @ ${t.toFixed(2)} s  ${msg}`);
  return seen.size;
}

async function teaser(browser, port) {
  const p = await openPromo(browser, port, TEASER.ar, `&only=${TEASER.shot}`);
  const full = path.join(OUT, 'promo-teaser-full.mp4');
  await renderVideo(p, full, { audio: false });
  const mp4 = path.join(OUT, 'promo-teaser.mp4');
  await run('ffmpeg', ['-y', '-loglevel', 'error', '-i', full, '-vf', `scale=${TEASER.width}:-2:flags=lanczos`, '-c:v', 'libx264',
    '-preset', 'slow', '-crf', '20', '-pix_fmt', 'yuv420p', '-an', '-movflags', '+faststart', mp4]);
  const gif = path.join(OUT, 'promo-teaser.gif');
  await run('ffmpeg', ['-y', '-loglevel', 'error', '-i', full, '-vf',
    `fps=${TEASER.gifFps},scale=${TEASER.gifWidth}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64:stats_mode=diff[pal];[b][pal]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle`,
    '-loop', '0', gif]);
  fs.unlinkSync(full);
  console.log(`${path.relative(ROOT, mp4)}  ${path.relative(ROOT, gif)}  (${p.total.toFixed(1)} s loop of the "${TEASER.shot}" shot)`);
  await p.page.close();
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  fs.mkdirSync(OUT, { recursive: true });
  const server = await serve();
  const port = server.address().port;
  const browser = await chromium.launch();
  try {
    if (opts.at.length) {
      for (const a of opts.at) {
        const p = await openPromo(browser, port, a.ar, opts.safe ? '&safe=1' : '');
        const f = path.join(OUT, `promo-at-${a.ar}-${a.t}${opts.safe ? '-safe' : ''}.png`);
        fs.writeFileSync(f, await grab(p, a.t, 'png'));
        console.log(path.relative(ROOT, f));
        await p.page.close();
      }
      return;
    }
    if (opts.teaserOnly) { await teaser(browser, port); return; }
    if (opts.check) {
      let n = 0;
      for (const ar of opts.ars) { const p = await openPromo(browser, port, ar); n += await check(p); await p.page.close(); }
      if (n) process.exitCode = 1;
      return;
    }
    for (const ar of opts.ars) {
      const p = await openPromo(browser, port, ar, opts.safe ? '&safe=1' : '');
      if (opts.stills) { await stills(p, opts.stills, opts.offset); await p.page.close(); continue; }
      await renderVideo(p, path.join(OUT, `promo-${ar}.mp4`), { audio: true });
      const poster = path.join(OUT, `promo-${ar}-poster.png`);
      fs.writeFileSync(poster, await grab(p, posterTime(p), 'png'));
      console.log(`${path.relative(ROOT, poster)}  at ${posterTime(p).toFixed(1)} s`);
      await p.page.close();
    }
    if (opts.teaser && !opts.stills) await teaser(browser, port);
  } finally {
    await browser.close();
    server.close();
  }
}

main().catch((err) => { console.error(err.message || err); process.exit(1); });
