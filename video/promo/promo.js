/* RoboCensus · 60 s promo engine: one timeline, three aspect ratios (?ar=16x9 | 1x1 | 9x16).
 *
 * Same principle as the deck engine (../deck.js): one clock, and the picture at time T is a pure function of T.
 * The page previews in real time and render-promo.js renders it frame by frame through promo.seek(T).
 * deck.js starts itself on a fixed 1920x1080 stage and is driven by build steps, so it cannot be loaded here as
 * it is. This file keeps its binding grammar (data-src / data-path / data-format, data-literal, hidden .v values)
 * and its format names; tests/test_video_promo.py checks this page with the deck test's own resolver.
 *
 * Shots: <section class="shot" data-dur="s" data-trans="cut|push|wave|zoom" [data-td="s"] [data-grid="..."]>,
 * played back to back. Animations count seconds from the start of their shot:
 *   data-a="delay dur kind [ease]"   enter (fade up down left right scale pop stamp zoom grow type count hl shake)
 *   data-x="delay dur kind"          leave (fade up down left scale dim)
 *   data-words="delay stagger dur"   a headline rises word by word
 *   data-grid="ripple|scan delay dur; ..." lights the dot grid behind the shot
 * Numbers come from committed files only: [data-path] elements are filled from data/<data-src> before the first
 * frame; a value that cannot be read shows "not measured". Shot-specific drawing lives in shots.js.
 * Look: no color or font is named here. The dot grid reads its colors and sizes from the custom properties of
 * promo.css (--bg, --grid-dot, --grid-glow, --grid-r ...), and the fonts to wait for from --font-*.
 */
(function () {
  'use strict';

  const RATIOS = { '16x9': [1920, 1080], '1x1': [1080, 1080], '9x16': [1080, 1920] };
  const params = new URLSearchParams(location.search);
  const AR = Object.prototype.hasOwnProperty.call(RATIOS, params.get('ar')) ? params.get('ar') : '16x9';
  const [W, H] = RATIOS[AR];
  const MODE = params.has('render') ? 'render' : 'preview';
  const ONLY = params.get('only'); // one shot alone, no transition, fading out at its end: the looping teaser
  const LOOP_FADE = 0.5;
  const TRANS = { cut: 0, push: 0.45, wave: 0.55, zoom: 0.5 };
  const NOT_MEASURED = 'not measured';
  const root = document.documentElement;
  root.dataset.ar = AR;
  root.dataset.mode = MODE;
  if (params.has('safe')) root.dataset.safe = '1';

  // ------------------------------------------------------------------ small utilities
  const clamp01 = (x) => (x < 0 ? 0 : x > 1 ? 1 : x);
  const lerp = (a, b, t) => a + (b - a) * t;
  const ease = {
    linear: (t) => t,
    out: (t) => 1 - Math.pow(1 - t, 3),
    outQuint: (t) => 1 - Math.pow(1 - t, 5),
    inOut: (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2),
    back: (t) => { const c1 = 1.3, c3 = c1 + 1; return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2); },
  };
  function rng(seed) { // mulberry32, as in deck.js: the same "random" layout on every run
    let s = seed >>> 0;
    return function () {
      s = (s + 0x6D2B79F5) >>> 0;
      let t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function bezier(x0, y0, x1, y1, lift, p) { // quadratic arc, control point lifted (as in deck.js)
    const cx = (x0 + x1) / 2, cy = Math.min(y0, y1) + lift;
    const u = 1 - p;
    return [u * u * x0 + 2 * u * p * cx + p * p * x1, u * u * y0 + 2 * u * p * cy + p * p * y1];
  }

  // ------------------------------------------------------------------ data binding (deck.js grammar, JSON files)
  const DATA_ROOT = new URL('../../data/', location.href);
  const FORMATS = { // same names and output as the deck's FORMATS
    int: (v) => Number(v).toLocaleString('en-US'),
    pct: (v) => Number(v).toFixed(1) + '\u00a0%',
    raw: (v) => String(v),
    name: (v) => String(v).split('/').pop(),
    cam: (v) => String(v).replace(/^observation\.images\./, ''),
    errhead: (v) => String(v).split(' (')[0],
    date: (v) => String(v).slice(0, 10),
    any: () => '',
  };
  const missing = [];

  function resolvePath(obj, path) { // dots, list indexes, @keys / @values: as deck.js
    let cur = obj;
    for (const seg of path.split('.')) {
      if (cur === null || cur === undefined) return undefined;
      if (seg === '@keys') cur = typeof cur === 'object' ? Object.keys(cur) : undefined;
      else if (seg === '@values') cur = typeof cur === 'object' ? Object.values(cur) : undefined;
      else if (Array.isArray(cur)) cur = /^\d+$/.test(seg) ? cur[Number(seg)] : undefined;
      else cur = typeof cur === 'object' ? cur[seg] : undefined;
    }
    return cur;
  }

  async function bindAll() {
    const jobs = [...document.querySelectorAll('[data-path]')].map((el) => {
      const holder = el.closest('[data-src]');
      return { el, file: holder ? holder.dataset.src : null, path: el.dataset.path, fmt: el.dataset.format || 'raw' };
    });
    const files = [...new Set(jobs.map((j) => j.file).filter((f) => f && /\.json$/.test(f)))];
    const loaded = new Map();
    await Promise.all(files.map(async (file) => {
      try {
        const res = await fetch(new URL(file, DATA_ROOT));
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        loaded.set(file, await res.json());
      } catch (err) {
        console.error('promo: cannot read', file, err);
        loaded.set(file, null);
      }
    }));
    for (const job of jobs) {
      const doc = job.file ? loaded.get(job.file) : null;
      const value = doc ? resolvePath(doc, job.path) : undefined;
      if (value === undefined || value === null || !FORMATS[job.fmt]) {
        missing.push(`${job.file || '(no data-src)'} ${job.path}`);
        job.el.classList.add('nm');
        if (!job.el.classList.contains('v')) job.el.textContent = NOT_MEASURED;
        continue;
      }
      job.el._v = value;
      job.el._fmt = job.fmt;
      if (!job.el.classList.contains('v')) job.el.textContent = FORMATS[job.fmt](value);
    }
  }

  function val(scope, key) { // raw value of a hidden binding: <i class="v" data-key=...>
    const el = (scope || document).querySelector(`.v[data-key="${key}"]`);
    return el ? el._v : undefined;
  }

  // ------------------------------------------------------------------ kinetic type: split a headline into words
  function splitWords(el) {
    const [delay, stagger, dur] = el.dataset.words.trim().split(/\s+/).map(Number);
    const parts = [];
    for (const node of [...el.childNodes]) {
      if (node.nodeType === Node.TEXT_NODE) {
        for (const piece of node.data.split(/(\s+)/)) {
          if (!piece) continue;
          parts.push(/^\s+$/.test(piece) ? document.createTextNode(' ') : piece);
        }
      } else {
        parts.push(node); // an inline element (<em>, <code>) rises as one word
      }
    }
    el.textContent = '';
    let k = 0;
    for (const part of parts) {
      if (part instanceof Node && part.nodeType === Node.TEXT_NODE) { el.appendChild(part); continue; }
      const w = document.createElement('span');
      w.className = 'w';
      const wi = document.createElement('span');
      wi.className = 'wi';
      wi.dataset.a = `${(delay + k * stagger).toFixed(3)} ${dur} rise`;
      if (typeof part === 'string') wi.textContent = part;
      else wi.appendChild(part);
      w.appendChild(wi);
      el.appendChild(w);
      k += 1;
    }
  }

  // ------------------------------------------------------------------ declarative animations
  function parseSpec(text) {
    if (!text) return null;
    const [delay, dur, kind, ez] = text.trim().split(/\s+/);
    const fallback = kind === 'type' || kind === 'count' ? ease.linear : kind === 'pop' ? ease.back : ease.out;
    return { delay: Number(delay), dur: Number(dur), kind, ease: ease[ez] || (kind === 'count' ? ease.outQuint : fallback) };
  }

  function lockBox(el) { // typing and counting change text; keep the layout of the finished frame
    el.style.minWidth = `${el.offsetWidth}px`;
    el.style.minHeight = `${el.offsetHeight}px`;
  }

  function collectAnims(scope) {
    return [...scope.querySelectorAll('[data-a],[data-x]')].map((el) => {
      const a = { el, in: parseSpec(el.dataset.a), out: parseSpec(el.dataset.x), last: {} };
      a.em = parseFloat(getComputedStyle(el).fontSize) || 16;
      if (a.in && a.in.kind === 'type') {
        lockBox(el.closest('[data-lock]') || el.parentElement);
        a.texts = [];
        const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
        for (let n = walker.nextNode(); n; n = walker.nextNode()) a.texts.push({ node: n, full: n.data });
        a.total = a.texts.reduce((s, x) => s + x.full.length, 0);
        a.shown = a.total;
      }
      if (a.in && a.in.kind === 'count') lockBox(el);
      return a;
    });
  }

  function setStyle(a, prop, value) {
    if (a.last[prop] !== value) { a.el.style[prop] = value; a.last[prop] = value; }
  }
  function setText(a, text) {
    if (a.last.text !== text) { a.el.textContent = text; a.last.text = text; }
  }
  function typeTo(a, k) {
    if (a.shown === k) return;
    let left = k;
    for (const tn of a.texts) {
      const s = tn.full.slice(0, Math.max(0, left));
      if (tn.node.data !== s) tn.node.data = s;
      left -= tn.full.length;
    }
    a.shown = k;
  }
  function countText(a, p) {
    const v = a.el._v;
    if (typeof v !== 'number') return a.el.textContent;
    if (a.el._fmt === 'int') return FORMATS.int(Math.round(v * p));
    if (a.el._fmt === 'pct') return FORMATS.pct(v * p);
    return a.el.textContent;
  }

  function applyAnims(anims, ctx) {
    for (const a of anims) {
      let op = 1, tx = 0, ty = 0, sc = 1, sx = 1, sy = 1, clip = 'none';
      if (a.in) {
        const s = a.in, p = ctx.P(s.delay, s.dur, s.ease);
        switch (s.kind) {
          case 'fade': op *= p; break;
          case 'up': op *= p; ty += (1 - p) * 0.6 * a.em; break;
          case 'down': op *= p; ty -= (1 - p) * 0.6 * a.em; break;
          case 'left': op *= p; tx -= (1 - p) * 1.2 * a.em; break;
          case 'right': op *= p; tx += (1 - p) * 1.2 * a.em; break;
          case 'rise': op *= clamp01(p * 2.5); ty += (1 - p) * 0.9 * a.em; break;
          case 'scale': op *= p; sc *= 0.92 + 0.08 * p; break;
          case 'zoom': op *= p; sc *= lerp(1.18, 1, p); break;
          case 'pop': op *= clamp01(p * 3); sc *= Math.max(0, p); break;
          case 'stamp': op *= clamp01(p * 3); sc *= lerp(1.15, 1, p); break;
          case 'grow': sx = p; break;
          case 'growy': sy = p; break;
          case 'shake': tx += Math.sin(p * Math.PI * 7) * 0.07 * a.em * (1 - p); break;
          case 'wipe': op *= p > 0 ? 1 : 0; clip = `inset(-20% ${((1 - p) * 100).toFixed(2)}% -20% 0)`; break;
          case 'type': {
            op *= p > 0 ? 1 : 0;
            typeTo(a, Math.round(p * a.total));
            const typing = p > 0 && p < 1;
            const caret = typing || (p >= 1 && a.el.hasAttribute('data-caret') && Math.floor(ctx.T * 1.7) % 2 === 0);
            if (a.last.caret !== caret) { a.el.classList.toggle('caret', caret); a.last.caret = caret; }
            break;
          }
          case 'count': op *= clamp01(p * 6); setText(a, countText(a, p)); break;
          case 'hl': if (a.last.hl !== p) { a.el.style.setProperty('--hl', p.toFixed(4)); a.last.hl = p; } break;
          default: break;
        }
      }
      if (a.out) {
        const s = a.out, q = ctx.P(s.delay, s.dur, ease.inOut);
        switch (s.kind) {
          case 'fade': op *= 1 - q; break;
          case 'up': op *= 1 - q; ty -= q * 0.6 * a.em; break;
          case 'down': op *= 1 - q; ty += q * 0.6 * a.em; break;
          case 'left': op *= 1 - q; tx -= q * 1.4 * a.em; break;
          case 'scale': op *= 1 - q; sc *= 1 - 0.08 * q; break;
          case 'dim': op *= 1 - 0.7 * q; break;
          default: break;
        }
      }
      const parts = [];
      if (tx || ty) parts.push(`translate(${tx.toFixed(2)}px, ${ty.toFixed(2)}px)`);
      if (sc !== 1) parts.push(`scale(${sc.toFixed(4)})`);
      if (sx !== 1) parts.push(`scaleX(${sx.toFixed(4)})`);
      if (sy !== 1) parts.push(`scaleY(${sy.toFixed(4)})`);
      setStyle(a, 'opacity', op >= 0.999 ? '' : op.toFixed(4));
      setStyle(a, 'transform', parts.join(' '));
      setStyle(a, 'clipPath', clip);
    }
  }

  // ------------------------------------------------------------------ stage, shots and time
  const stage = document.getElementById('stage');
  const gridCanvas = document.getElementById('grid');
  const gctx = gridCanvas.getContext('2d');
  const chrome = document.getElementById('brandmark');
  const FX = {};
  let shots = [];
  let starts = [];
  let total = 0;
  let pitch = 48;
  let look = null; // colors and numbers of the dot grid, read from promo.css at boot

  function cssColor(name) { // a custom property resolved to an rgb()/rgba() string the canvas understands
    const probe = document.createElement('i');
    probe.style.color = `var(${name})`;
    probe.style.display = 'none';
    document.body.appendChild(probe);
    const c = getComputedStyle(probe).color;
    probe.remove();
    return c;
  }
  function cssNumber(name, fallback) {
    const v = parseFloat(getComputedStyle(root).getPropertyValue(name));
    return Number.isFinite(v) ? v : fallback;
  }
  function readLook() {
    return {
      bg: cssColor('--bg'), dot: cssColor('--grid-dot'), glow: cssColor('--grid-glow'),
      r: cssNumber('--grid-r', 1.8), alpha: cssNumber('--grid-alpha', 0.09),
      glowR: cssNumber('--grid-glow-r', 5.2), glowAlpha: cssNumber('--grid-glow-alpha', 0.8),
    };
  }
  const FONT_PROPS = ['--font-display', '--font-text', '--font-mono'];
  function fontFamilies() { // the first family of each --font-* token: the font the promo is designed in
    const out = {};
    for (const t of FONT_PROPS) {
      const first = getComputedStyle(root).getPropertyValue(t).split(',')[0].trim().replace(/^["']|["']$/g, '');
      if (first) out[t] = first;
    }
    return out;
  }

  function box(el) { // an element's box in stage pixels, measured through the offset chain (transforms ignored)
    let x = 0, y = 0;
    for (let n = el; n && n !== stage; n = n.offsetParent) { x += n.offsetLeft; y += n.offsetTop; }
    return { x, y, w: el.offsetWidth, h: el.offsetHeight, cx: x + el.offsetWidth / 2, cy: y + el.offsetHeight / 2 };
  }

  function makeCtx(T, start) {
    const t = T - start;
    return { T, t, P: (delay, dur = 0.6, ez = ease.out) => ez(clamp01((t - delay) / (dur || 1e-6))) };
  }

  function parseGrid(text) {
    return (text || '').split(';').map((s) => s.trim()).filter(Boolean).map((s) => {
      const [kind, delay, dur] = s.split(/\s+/);
      return { kind, delay: Number(delay), dur: Number(dur) };
    });
  }

  function transStyle(el, kind, q, role) {
    const e = ease.inOut(clamp01(q));
    let op = '', tf = '', clip = '';
    // Push and zoom: the outgoing shot is gone by 55 % of the transition and the incoming one starts at 25 %,
    // so two headlines never sit on top of each other at half opacity.
    const fade = role === 'in' ? clamp01((q - 0.25) / 0.75) : 1 - clamp01(q / 0.55);
    if (kind === 'push') {
      op = fade;
      const d = 0.16 * W;
      tf = role === 'in' ? `translateX(${(d * (1 - e)).toFixed(1)}px)` : `translateX(${(-d * e).toFixed(1)}px)`;
    } else if (kind === 'zoom') {
      op = fade;
      tf = role === 'in' ? `scale(${(0.93 + 0.07 * e).toFixed(4)})` : `scale(${(1 + 0.1 * e).toFixed(4)})`;
    } else if (kind === 'wave') {
      const s = 0.24 * H, X = lerp(-s - 60, W + s + 60, e);
      clip = role === 'in'
        ? `polygon(0 0, ${X + s}px 0, ${X - s}px ${H}px, 0 ${H}px)`
        : `polygon(${X + s}px 0, ${W}px 0, ${W}px ${H}px, ${X - s}px ${H}px)`;
    }
    el.style.opacity = op === '' ? '' : String(op);
    el.style.transform = tf;
    el.style.clipPath = clip;
  }

  function drawGrid(trans, shot, T) {
    gctx.setTransform(gridCanvas.width / W, 0, 0, gridCanvas.height / H, 0, 0);
    gctx.globalAlpha = 1;
    gctx.fillStyle = look.bg;
    gctx.fillRect(0, 0, W, H);
    let shift = 0, wave = null;
    if (trans && trans.kind === 'push') shift = -pitch * ease.inOut(trans.q);
    if (trans && trans.kind === 'wave') { const s = 0.24 * H; wave = { X: lerp(-s - 60, W + s + 60, ease.inOut(trans.q)), s }; }
    const t = T - shot.start;
    const lights = shot.grid.map((gfx) => ({ ...gfx, p: clamp01((t - gfx.delay) / gfx.dur) })).filter((gfx) => gfx.p > 0 && gfx.p < 1);
    const reach = Math.hypot(W, H);
    for (let y = pitch / 2; y < H; y += pitch) {
      for (let x0 = pitch / 2; x0 < W + pitch; x0 += pitch) {
        const x = x0 + shift;
        let r = look.r, a = look.alpha, glow = 0;
        if (wave) {
          const front = wave.X + wave.s - (2 * wave.s * y) / H;
          glow = Math.max(glow, Math.exp(-Math.pow((x - front) / 120, 2)));
        }
        for (const L of lights) {
          if (L.kind === 'ripple') {
            const d = Math.hypot(x - shot.center[0], y - shot.center[1]);
            glow = Math.max(glow, Math.exp(-Math.pow((d - ease.out(L.p) * reach * 0.75) / 70, 2)) * (1 - L.p));
          } else if (L.kind === 'scan') {
            const ly = lerp(-80, H + 80, ease.inOut(L.p));
            glow = Math.max(glow, Math.exp(-Math.pow((y - ly) / 46, 2)) * 0.9);
          }
        }
        r += look.glowR * glow; a += look.glowAlpha * glow;
        gctx.fillStyle = glow > 0.05 ? look.glow : look.dot;
        gctx.globalAlpha = clamp01(Number(a.toFixed(3)));
        gctx.beginPath();
        gctx.arc(x, y, r, 0, Math.PI * 2);
        gctx.fill();
      }
    }
  }

  function renderShot(k, T) {
    const s = shots[k];
    const ctx = makeCtx(T, s.start);
    applyAnims(s.anims, ctx);
    if (s.fx && s.fx.render) s.fx.render(ctx, s);
    return ctx;
  }

  function frame(T) {
    T = Math.max(0, Math.min(T, total - 1e-6));
    let i = 0;
    while (i < shots.length - 1 && T >= starts[i + 1]) i++;
    const cur = shots[i];
    const trans = i > 0 && T - cur.start < cur.td ? { kind: cur.trans, q: (T - cur.start) / cur.td, prev: i - 1 } : null;
    shots.forEach((s, k) => {
      const on = k === i || Boolean(trans && k === trans.prev);
      if (s.on !== on) { s.el.classList.toggle('on', on); s.on = on; }
    });
    if (trans) {
      renderShot(trans.prev, T);
      transStyle(shots[trans.prev].el, trans.kind, trans.q, 'out');
      transStyle(cur.el, trans.kind, trans.q, 'in');
    } else {
      transStyle(cur.el, null, 1, 'in');
    }
    renderShot(i, T);
    if (ONLY) cur.el.style.opacity = String(1 - ease.inOut(clamp01((T - (total - LOOP_FADE)) / LOOP_FADE)));
    drawGrid(trans, cur, T);
    const show = (k) => (shots[k].chrome ? 1 : 0);
    const o = trans ? lerp(show(trans.prev), show(i), ease.inOut(trans.q)) : show(i);
    if (chrome) chrome.style.opacity = o.toFixed(3);
  }

  function fitStage() {
    const s = Math.min(innerWidth / W, (innerHeight - (MODE === 'render' ? 0 : 28)) / H);
    const x = (innerWidth - W * s) / 2, y = Math.max(0, (innerHeight - 28 - H * s) / 2);
    stage.style.transform = MODE === 'render' ? '' : `translate(${x}px, ${y}px) scale(${s})`;
    const dpr = MODE === 'render' ? 1 : Math.min(2, (window.devicePixelRatio || 1) * s);
    const w = Math.round(W * Math.max(1, dpr)), h = Math.round(H * Math.max(1, dpr));
    if (gridCanvas.width !== w) { gridCanvas.width = w; gridCanvas.height = h; }
  }

  // ------------------------------------------------------------------ preview: play, pause, seek, switch ratio
  function preview(startAt) {
    const hud = document.getElementById('hud');
    let paused = false, base = performance.now() / 1000 - startAt, held = startAt;
    const now = () => (paused ? held : ((performance.now() / 1000 - base) % total + total) % total);
    const seekTo = (T) => { const t = Math.max(0, Math.min(total - 0.001, T)); held = t; base = performance.now() / 1000 - t; };
    addEventListener('keydown', (e) => {
      const k = e.key;
      if (k === ' ') { e.preventDefault(); if (paused) { paused = false; seekTo(held); } else { held = now(); paused = true; } }
      else if (k === 'ArrowRight' || k === 'ArrowLeft') { e.preventDefault(); seekTo(now() + (k === 'ArrowRight' ? 1 : -1) * (e.shiftKey ? 5 : 1)); }
      else if (k === 'Home') seekTo(0);
      else if (k === 's' || k === 'S') root.dataset.safe = root.dataset.safe === '1' ? '0' : '1';
      else if (k === 'f' || k === 'F') { if (document.fullscreenElement) document.exitFullscreen(); else root.requestFullscreen(); }
      else if (['1', '2', '3'].includes(k)) {
        const q = new URLSearchParams(location.search);
        q.set('ar', Object.keys(RATIOS)[Number(k) - 1]);
        q.set('t', now().toFixed(1));
        location.search = q.toString();
      }
    });
    const loop = () => {
      const T = now();
      frame(T);
      if (hud) hud.textContent = `${AR} · ${T.toFixed(1)} s / ${total} s · space pause · ←/→ seek · 1 2 3 ratio · S safe areas`;
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }

  // ------------------------------------------------------------------ boot
  const api = {
    ready: false,
    mode: MODE,
    ar: AR,
    size: { width: W, height: H },
    missing,
    U: { W, H, clamp01, lerp, ease, rng, bezier, val, box, FORMATS, pitch: () => pitch },
    fonts: fontFamilies,
    fx(id, def) { FX[id] = def; },
    timeline: () => shots.map((s) => ({ id: s.id, start: s.start, duration: s.dur, trans: s.trans, td: s.td })),
    total: () => total,
    seek(T) { frame(T); return true; },
  };
  window.promo = api;

  async function boot() {
    await bindAll();
    await document.fonts.ready;
    const css = getComputedStyle(root);
    await Promise.all(FONT_PROPS.flatMap((t) => ['400', '600', '700'].map((w) => `${w} 40px ${css.getPropertyValue(t).trim()}`))
      .map((f) => document.fonts.load(f)));
    pitch = cssNumber('--pitch', 48);
    look = readLook();
    let all = [...document.querySelectorAll('.shot')];
    if (ONLY) {
      for (const el of all) if (el.id !== ONLY) el.remove();
      all = all.filter((el) => el.id === ONLY);
      if (!all.length) throw new Error(`no shot with id ${ONLY}`);
    }
    for (const el of all) el.classList.add('on'); // laid out, so boxes can be measured
    for (const el of document.querySelectorAll('[data-words]')) splitWords(el);
    fitStage();
    shots = all.map((el, k) => {
      const trans = k === 0 ? 'cut' : (el.dataset.trans || 'cut');
      return {
        el, id: el.id, dur: Number(el.dataset.dur), trans,
        td: trans === 'cut' ? 0 : Number(el.dataset.td || TRANS[trans] || 0),
        chrome: el.dataset.chrome === '1', grid: parseGrid(el.dataset.grid), fx: FX[el.id] || null, on: true,
      };
    });
    for (const s of shots) if (s.fx && s.fx.init) s.fx.init(s.el, api.U);
    for (const s of shots) {
      s.anims = collectAnims(s.el);
      const c = s.el.querySelector('[data-grid-center]');
      s.center = c ? [box(c).cx, box(c).cy] : [W / 2, H / 2];
    }
    starts = [];
    total = 0;
    for (const s of shots) { s.start = total; starts.push(total); total += s.dur; }
    if (MODE === 'preview') addEventListener('resize', fitStage);
    if (missing.length) console.warn('promo: not measured:', missing);
    api.ready = true;
    if (MODE === 'render') { frame(0); return; }
    preview(Math.max(0, Math.min(total - 0.1, Number(params.get('t')) || 0)));
  }

  // shots.js registers its drawing before the data arrives
  const start = () => boot().catch((e) => { console.error(e); api.error = String(e && e.stack ? e.stack : e); });
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
  else setTimeout(start, 0);
})();
