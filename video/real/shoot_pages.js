#!/usr/bin/env node
// Capture real pages (Hugging Face Hub, and the RoboCensus explorer built locally), frame them in the Studio look, and
// move a slow camera over them.
//
//   node video/real/shoot_pages.js                 capture every page, compose the ones the EDL uses
//   node video/real/shoot_pages.js hub-search      only these
//   node video/real/shoot_pages.js --compose-only  re-frame the raw captures already in raw/ (no network)
//
// Raw capture: viewport 1920x1080 at deviceScaleFactor 1, the page as served today, nothing edited. For
// huggingface.co the site's top navigation bar (with its logo) is cropped off; our own neutral frame shows
// the URL as text. Output: video/out/real/<name>.mp4 (the EDL shot length: camera from `cam.from` to `cam.to`)
// and <name>.png (its first frame). The explorer is served read-only from the exported clone's site/.
'use strict';

const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');
const { REAL, OUT, RAW, FPS, SIZE, DATE, encoder, serveDir, shotFor } = require('./lib');

const SITE_DIR = '/home/user/robocensus/site';
const SITE_PORT_LABEL = 'localhost';
const EXTRA = 420;             // capture this many page pixels below the viewport, for the camera
const HUB_CAPTION = `<b>huggingface.co</b> · captured ${DATE}`;
const SITE_CAPTION = `<b>real page</b> · RoboCensus explorer, local build · ${DATE}`;

// cam: page regions { x, y, w } (page pixels; shown fitted to the window width) at the start and the end of the shot.
// Pages without cam are captured only (raw/), for reference; the EDL does not use them.
const PAGES = {
  'hub-search': { hub: '/datasets?other=LeRobot', cam: { from: { x: 0, y: 0, w: 1920 }, to: { x: 180, y: 0, w: 1320 } } },
  'hub-whyynnot': { hub: '/datasets/Whyynnot/stack_block_tower_3_sft_20261213_215139' },   // record_hub_live.js frames it
  'hub-cagataydev': { hub: '/datasets/cagataydev/so101-tic-tac-toe' },
  'hub-nero': { hub: '/datasets/235210zx/nero_grab4' },
  'site-home': { site: '/' },
  'site-robot': { site: '/#robot=so_follower' },
  'site-partners': { site: '/?p=cagataydev/so101-tic-tac-toe#partners-title',
    cam: { from: { x: 300, y: 0, w: 1320 }, to: { x: 400, y: 150, w: 1000 } } },
  'site-models': { site: '/#models' },
};

async function dismissBanners(page) {
  for (const label of [/^accept all$/i, /^accept$/i, /^reject all$/i, /^got it$/i, /^agree$/i]) {
    const b = page.getByRole('button', { name: label }).first();
    if (await b.isVisible().catch(() => false)) { await b.click().catch(() => {}); await page.waitForTimeout(500); }
  }
}

async function captureRaw(browser, name, spec, sitePort) {
  const ctx = await browser.newContext({ viewport: SIZE, deviceScaleFactor: 1, locale: 'en-US', colorScheme: 'light' });
  const page = await ctx.newPage();
  const url = spec.hub ? `https://huggingface.co${spec.hub}` : `http://127.0.0.1:${sitePort}${spec.site}`;
  await page.goto(url, { waitUntil: 'load', timeout: 90000 });
  await page.waitForLoadState('networkidle', { timeout: 20000 }).catch(() => {});
  await page.waitForTimeout(spec.hub ? 5000 : 2500);
  await dismissBanners(page);
  const geo = await page.evaluate((isHub) => {
    let top = window.scrollY;
    if (isHub) {   // crop the Hub's own top navigation bar (logo, search, sign-in)
      const h = document.querySelector('body > div header, header');
      const r = h ? h.getBoundingClientRect() : null;
      top = window.scrollY + (r && r.top < 8 && r.height < 200 ? Math.ceil(r.bottom) : 0);
    }
    return { top, docH: document.documentElement.scrollHeight };
  }, Boolean(spec.hub));
  const height = Math.min(geo.docH - geo.top, SIZE.height - (geo.top - (await page.evaluate(() => window.scrollY))) + EXTRA);
  const file = path.join(RAW, `${name}.raw.png`);
  await page.screenshot({ path: file, fullPage: true, clip: { x: 0, y: geo.top, width: SIZE.width, height } });
  await ctx.close();
  console.log(`raw ${name}: ${url} → crop top ${geo.top}px, ${height}px tall`);
  return { url };
}

async function compose(browser, name, spec) {
  const edl = shotFor(`${name}.mp4`);
  const page = await browser.newPage({ viewport: SIZE, deviceScaleFactor: 1 });
  await page.goto('file://' + path.join(REAL, 'frame.html'));
  const raw = fs.readFileSync(path.join(RAW, `${name}.raw.png`)).toString('base64');
  const info = await page.evaluate((o) => window.setup(o), {
    shell: { ...edl.shell, source: spec.hub ? HUB_CAPTION : SITE_CAPTION }, src: `data:image/png;base64,${raw}`,
    host: spec.hub ? 'huggingface.co' : SITE_PORT_LABEL, path: spec.hub || spec.site,
  });
  const { from, to } = spec.cam;
  for (const r of [from, to]) {
    if (r.x + r.w > info.nat.w || r.y + info.view.h * r.w / info.view.w > info.nat.h) throw new Error(`${name}: region outside the capture`);
  }
  const enc = encoder(path.join(OUT, `${name}.mp4`));
  const frames = Math.round(edl.len * FPS);
  let first = null;
  for (let f = 0; f < frames; f++) {
    const u = f / (frames - 1);
    const e = u * u * (3 - 2 * u);                 // smoothstep: ease in and out
    const k = (a, b) => a + (b - a) * e;
    await page.evaluate(([t, r]) => window.seek(t, r), [f / FPS, { x: k(from.x, to.x), y: k(from.y, to.y), w: Math.exp(k(Math.log(from.w), Math.log(to.w))) }]);
    const png = await page.screenshot({ type: 'png' });
    if (!first) first = png;
    await enc.write(png);
  }
  await enc.end();
  fs.writeFileSync(path.join(OUT, `${name}.png`), first);
  await page.close();
  console.log(`${name}.mp4 (${edl.len} s, shot ${edl.n}, camera ${from.w} -> ${to.w} page px wide)`);
}

async function main() {
  const args = process.argv.slice(2);
  const composeOnly = args.includes('--compose-only');
  const names = args.filter((a) => !a.startsWith('--'));
  const todo = names.length ? names : Object.keys(PAGES).filter((n) => !composeOnly || PAGES[n].cam);
  fs.mkdirSync(RAW, { recursive: true });
  // The Hub goes through the session's HTTPS proxy (CONNECT only); the local site must not, so two browsers.
  const proxy = process.env.HTTPS_PROXY || process.env.https_proxy;
  const browser = await chromium.launch();
  const hubBrowser = proxy && !composeOnly ? await chromium.launch({ proxy: { server: proxy } }) : browser;
  const site = composeOnly ? null : await serveDir(SITE_DIR);
  try {
    for (const name of todo) {
      const spec = PAGES[name];
      if (!spec) throw new Error(`unknown page ${name}`);
      if (!composeOnly) await captureRaw(spec.hub ? hubBrowser : browser, name, spec, site.port);
      if (spec.cam) await compose(browser, name, spec);
    }
  } finally {
    if (site) site.server.close();
    if (hubBrowser !== browser) await hubBrowser.close();
    await browser.close();
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
