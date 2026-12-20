#!/usr/bin/env node
// Render the RoboCensus social kit: brand/social/*.html -> brand/social/png/*.png, plus the carousel PDF.
//
//   cd robocensus && node brand/social/render.js                  # every asset in assets.json
//   cd robocensus && node brand/social/render.js carousel-2 x-header   # only these jobs (no PDF)
//
// Needs Node and Playwright with Chromium (`require('playwright')`) and the fonts Inter, Inter Display and
// JetBrains Mono installed. Same pattern as brand/render.js: every number is filled from the committed data
// files named in sources.json before the screenshot (social.js), and the render fails when a value is
// missing, a font falls back, text leaves its frame, is smaller than the job's min_font_px, or touches a
// zone the job keeps clear (safe area, profile-photo overlap). It writes png/manifest.json with every bound
// value, so tests/test_social_kit.py can tell when a PNG is older than the data.
'use strict';

const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const DIR = __dirname;
const ROOT = path.resolve(DIR, '..', '..');
const readJson = (p) => JSON.parse(fs.readFileSync(p, 'utf8'));

function loadData() {
  const out = {};
  for (const [name, rel] of Object.entries(readJson(path.join(DIR, 'sources.json')))) {
    out[name] = readJson(path.join(ROOT, rel));
  }
  return out;
}

async function checkFonts(page) {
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
  const missing = Object.keys(fonts).filter((f) => !fonts[f]);
  if (missing.length) throw new Error(`fonts not installed: ${missing.join(', ')} (the image would fall back)`);
}

// Layout facts measured in the page: text boxes, the smallest font, and anything outside the frame.
function measure() {
  const frame = document.querySelector('.frame');
  const fr = frame.getBoundingClientRect();
  const boxes = [];
  let minFont = Infinity;
  let minWhere = '';
  const outside = [];
  for (const el of frame.querySelectorAll('*')) {
    const r = el.getBoundingClientRect();
    if (r.width && (r.left < fr.left - 0.5 || r.top < fr.top - 0.5 || r.right > fr.right + 0.5 || r.bottom > fr.bottom + 0.5)) {
      outside.push(`${el.tagName.toLowerCase()}.${el.className && el.className.baseVal === undefined ? el.className : ''}`);
    }
    const ownText = [...el.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim());
    if (!ownText) continue;
    const cs = getComputedStyle(el);
    if (cs.display === 'none' || cs.visibility === 'hidden') continue;
    const size = parseFloat(cs.fontSize);
    if (size < minFont) { minFont = size; minWhere = `${el.tagName.toLowerCase()} "${el.textContent.trim().slice(0, 40)}"`; }
    const range = document.createRange();
    range.selectNodeContents(el);
    for (const rr of range.getClientRects()) {
      if (rr.width && rr.height) boxes.push([rr.left - fr.left, rr.top - fr.top, rr.width, rr.height]);
    }
  }
  return { w: fr.width, h: fr.height, boxes, minFont, minWhere, outside };
}

const inside = (b, [x, y, w, h]) => b[0] >= x - 0.5 && b[1] >= y - 0.5 && b[0] + b[2] <= x + w + 0.5 && b[1] + b[3] <= y + h + 0.5;
const touches = (b, [x, y, w, h]) => b[0] < x + w && b[0] + b[2] > x && b[1] < y + h && b[1] + b[3] > y;

async function renderJob(browser, data, job) {
  const scale = job.scale || 1;
  const page = await browser.newPage({ viewport: { width: job.width, height: job.height }, deviceScaleFactor: scale });
  try {
    await page.addInitScript((d) => { window.SOCIAL_DATA = d; }, data);
    await page.goto('file://' + path.join(DIR, job.html));
    await page.waitForFunction(() => window.SOCIAL_STATUS && window.SOCIAL_STATUS.done);
    const status = await page.evaluate(() => window.SOCIAL_STATUS);
    if (status.missing.length) throw new Error(`no value in the data for ${status.missing.join(', ')}`);
    await page.evaluate(() => document.fonts.ready);
    await page.waitForFunction(() => [...document.images].every((i) => i.complete && i.naturalWidth > 0));
    await checkFonts(page);
    const m = await page.evaluate(measure);
    if (process.env.SOCIAL_DEBUG_DIR) {  // a look at the layout even when a check below fails
      await page.screenshot({ path: path.join(process.env.SOCIAL_DEBUG_DIR, `${job.name}.png`), fullPage: true });
    }
    if (m.w !== job.width || m.h !== job.height) throw new Error(`frame is ${m.w}x${m.h}, expected ${job.width}x${job.height}`);
    if (m.outside.length) throw new Error(`content leaves the frame: ${[...new Set(m.outside)].slice(0, 6).join(', ')}`);
    if (job.min_font_px && m.minFont < job.min_font_px) {
      throw new Error(`text at ${m.minFont}px is under ${job.min_font_px}px: ${m.minWhere}`);
    }
    if (job.safe && m.boxes.some((b) => !inside(b, job.safe))) throw new Error('text outside the safe area');
    for (const zone of job.avoid || []) {
      if (m.boxes.some((b) => touches(b, zone))) throw new Error(`text inside the keep-clear zone ${zone.join(',')}`);
    }
    const bound = await page.$$eval('[data-path]', (els) => els.map((e) => {
      const holder = e.closest('[data-src]');
      return [`${holder ? holder.dataset.src : ''}:${e.dataset.path}|${e.dataset.format || 'raw'}`, e.textContent];
    }));
    const out = path.join(DIR, job.png);
    await page.locator('.frame').screenshot({ path: out });
    return { bound: Object.fromEntries(bound), fields: status.fields || [], dots: status.dots || 0, minFont: m.minFont,
      bytes: fs.statSync(out).size };
  } finally {
    await page.close();
  }
}

async function renderPdf(browser, spec, jobs) {
  const pngs = spec.from.map((name) => jobs.find((j) => j.name === name));
  const [w, h] = [pngs[0].width, pngs[0].height];
  const pages = pngs.map((j) => {
    const b64 = fs.readFileSync(path.join(DIR, j.png)).toString('base64');
    return `<div class="p"><img src="data:image/png;base64,${b64}"></div>`;
  }).join('');
  const page = await browser.newPage();
  await page.setContent(`<!doctype html><style>@page{size:${w}px ${h}px;margin:0}html,body{margin:0}
    .p{width:${w}px;height:${h}px;break-after:page;overflow:hidden}.p:last-child{break-after:auto}
    img{display:block;width:${w}px;height:${h}px}</style>${pages}`);
  await page.waitForFunction(() => [...document.images].every((i) => i.complete && i.naturalWidth > 0));
  await page.pdf({ path: path.join(DIR, spec.out), width: `${w}px`, height: `${h}px`, printBackground: true });
  await page.close();
  return `${spec.out}  ${pngs.length} pages ${w}x${h}`;
}

(async () => {
  const config = readJson(path.join(DIR, 'assets.json'));
  const only = process.argv.slice(2);
  const unknown = only.filter((n) => !config.jobs.some((j) => j.name === n));
  if (unknown.length) throw new Error(`unknown job: ${unknown.join(', ')}`);
  const jobs = only.length ? config.jobs.filter((j) => only.includes(j.name)) : config.jobs;
  const data = loadData();
  fs.mkdirSync(path.join(DIR, 'png'), { recursive: true });
  const manifestPath = path.join(DIR, 'png', 'manifest.json');
  const manifest = fs.existsSync(manifestPath) ? readJson(manifestPath) : {};
  const browser = await chromium.launch();
  try {
    for (const job of jobs) {
      let r;
      try {
        r = await renderJob(browser, data, job);
      } catch (err) {
        throw new Error(`${job.name}: ${err.message || err}`);
      }
      manifest[job.name] = { png: job.png, size: [job.width * (job.scale || 1), job.height * (job.scale || 1)], bound: r.bound,
        fields: r.fields };
      const kb = (r.bytes / 1024).toFixed(0);
      console.log(`${job.png}  ${job.width * (job.scale || 1)}x${job.height * (job.scale || 1)}  ${kb} KB  ` +
        `${Object.keys(r.bound).length} values${r.dots ? `, ${r.dots} dots` : ''}` +
        (Number.isFinite(r.minFont) ? `, smallest text ${r.minFont}px` : ', no text'));
    }
    if (!only.length && config.pdf) console.log(await renderPdf(browser, config.pdf, config.jobs));
  } finally {
    await browser.close();
  }
  const sorted = Object.fromEntries(Object.keys(manifest).sort().map((k) => [k, manifest[k]]));
  fs.writeFileSync(manifestPath, JSON.stringify(sorted, null, 1) + '\n');
})().catch((err) => { console.error(err.message || err); process.exit(1); });
