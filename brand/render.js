#!/usr/bin/env node
// Render every RoboCensus brand PNG from its SVG or HTML source.
//
//   cd robocensus && node brand/render.js
//
// Needs Node and Playwright with Chromium (`require('playwright')`), plus the Inter, Inter Display
// and JetBrains Mono fonts installed for the social card (the SVGs carry their text as paths).
// The social card's numbers are refilled from data/state.json before the screenshot.
'use strict';

const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

const ROOT = path.resolve(__dirname, '..');
const BRAND = path.join(ROOT, 'brand');
const PNG = path.join(BRAND, 'png');
const STATE = path.join(ROOT, 'data', 'state.json');

// [source svg, output png, css width, css height, deviceScaleFactor, transparent background]
const SVG_JOBS = [
  ['brand/logo.svg', 'brand/png/logo-512.png', 512, 512, 1, true],
  ['brand/logo.svg', 'brand/png/logo-1024.png', 1024, 1024, 1, true],
  ['brand/logo-dark.svg', 'brand/png/logo-dark-512.png', 512, 512, 1, false],
  ['brand/logo-dark.svg', 'brand/png/logo-dark-1024.png', 1024, 1024, 1, false],
  ['brand/logo-wordmark.svg', 'brand/png/logo-wordmark.png', 800, null, 2, true],
  ['brand/logo-wordmark-dark.svg', 'brand/png/logo-wordmark-dark.png', 800, null, 2, false],
  ['docs/img/banner.svg', 'docs/img/banner.png', 1280, 320, 2, false],
  // Studio direction (brand/directions/a-studio): the glass app-icon tile, corners transparent
  ['brand/app-icon-studio.svg', 'brand/app-icon-studio.png', 1024, 1024, 1, true],
  ['brand/app-icon-studio.svg', 'brand/app-icon-studio-512.png', 512, 512, 1, true],
  ['brand/mark-studio.svg', 'brand/png/mark-studio-512.png', 512, 512, 1, true],
];

// [output png, deviceScaleFactor]: 1280x640 CSS px is the GitHub / X / LinkedIn card size
const CARD_JOBS = [
  ['brand/social-card.png', 1],
  ['brand/social-card@2x.png', 2],
];

function svgSize(svgText) {
  const m = svgText.match(/viewBox="([\d.\s-]+)"/);
  if (!m) throw new Error('SVG without viewBox');
  const [, , w, h] = m[1].trim().split(/\s+/).map(Number);
  return { w, h };
}

async function renderSvg(browser, [src, out, cssW, cssH, dsf, transparent]) {
  const text = fs.readFileSync(path.join(ROOT, src), 'utf8');
  const box = svgSize(text);
  const w = cssW;
  const h = cssH || Math.round((cssW * box.h) / box.w);
  const page = await browser.newPage({ viewport: { width: w, height: h }, deviceScaleFactor: dsf });
  const sized = text.replace(/<svg\b[^>]*?>/, (tag) =>
    tag.replace(/\s(width|height)="[^"]*"/g, '').replace('<svg', `<svg width="${w}" height="${h}"`));
  await page.setContent(
    `<!doctype html><style>html,body{margin:0;background:transparent}svg{display:block}</style>${sized}`);
  await page.screenshot({ path: path.join(ROOT, out), omitBackground: transparent, clip: { x: 0, y: 0, width: w, height: h } });
  await page.close();
  return `${out}  ${w * dsf}x${h * dsf}`;
}

function lookup(obj, dotted) {
  return dotted.split('.').reduce((o, k) => (o == null ? undefined : o[k]), obj);
}

function format(value, kind, key) {
  if (value === undefined || value === null) throw new Error(`data/state.json has no ${key}`);
  if (kind === 'pct') return `${Number(value).toFixed(1)}\u00a0%`;
  if (kind === 'int') return Number(value).toLocaleString('en-US');
  if (kind === 'date') return String(value).slice(0, 10);
  throw new Error(`unknown data-format ${kind} for ${key}`);
}

async function renderCard(browser) {
  const state = JSON.parse(fs.readFileSync(STATE, 'utf8'));
  const done = [];
  for (const [out, dsf] of CARD_JOBS) {
    const page = await browser.newPage({ viewport: { width: 1280, height: 640 }, deviceScaleFactor: dsf });
    await page.goto('file://' + path.join(BRAND, 'social-card.html'));
    const keys = await page.$$eval('[data-state]', (els) => els.map((e) => [e.dataset.state, e.dataset.format]));
    const values = keys.map(([key, kind]) => format(lookup(state, key), kind, key));
    await page.$$eval('[data-state]', (els, vals) => els.forEach((e, i) => { e.textContent = vals[i]; }), values);
    await page.evaluate(() => document.fonts.ready);
    await page.waitForFunction(() => [...document.images].every((i) => i.complete && i.naturalWidth > 0));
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
    if (missing.length) throw new Error(`fonts not installed: ${missing.join(', ')} (the card would fall back)`);
    const overflow = await page.evaluate(() => {
      const card = document.querySelector('.card').getBoundingClientRect();
      return [...document.querySelectorAll('.card *')].some((e) => {
        const r = e.getBoundingClientRect();
        return r.width && (r.right > card.right + 0.5 || r.bottom > card.bottom + 0.5);
      });
    });
    if (overflow) throw new Error('social card content overflows 1280x640');
    await page.locator('.card').screenshot({ path: path.join(ROOT, out) });
    await page.close();
    done.push(`${out}  ${1280 * dsf}x${640 * dsf}`);
  }
  return done;
}

(async () => {
  fs.mkdirSync(PNG, { recursive: true });
  const browser = await chromium.launch();
  try {
    for (const job of SVG_JOBS) console.log(await renderSvg(browser, job));
    for (const line of await renderCard(browser)) console.log(line);
  } finally {
    await browser.close();
  }
})().catch((err) => { console.error(err.message || err); process.exit(1); });
