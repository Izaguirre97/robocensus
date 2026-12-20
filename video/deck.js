/* RoboCensus · video deck engine.
 *
 * One clock drives everything. The picture at time T is a pure function of the scene, the times its build
 * steps started and T, so the same code plays live (keys), autoplays (?autoplay=1) and renders frame by
 * frame (?render=1, driven by video/render.js through deck.seek(T)). Scenes do not blend into each other: each one is
 * a self-contained shot for the final edit (plan v4), with the chapter rail and a progress bar for the whole cut.
 *
 * Numbers come from committed files only: [data-path] elements are filled from data/<data-src> before the
 * first frame (see the comment at the top of deck.html). Scene-specific drawing lives in scenes.js.
 */
(function () {
  'use strict';

  const W = 1920;
  const H = 1080;
  const params = new URLSearchParams(location.search);
  const MODE = params.has('render') ? 'render' : params.get('autoplay') === '1' ? 'autoplay' : 'live';
  const VIDEO_TOTAL = 248; // fallback length of the final cut in seconds (edit list v4: 4:08); see readCut()
  const FADE_OUT = 0.4;     // seconds of content fade at the end of every scene but the last
  const NOT_MEASURED = 'not measured';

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
  function rng(seed) { // mulberry32: the same "random" layout on every run
    let s = seed >>> 0;
    return function () {
      s = (s + 0x6D2B79F5) >>> 0;
      let t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function bezier(x0, y0, x1, y1, lift, p) { // quadratic arc from (x0,y0) to (x1,y1), control point lifted
    const cx = (x0 + x1) / 2, cy = Math.min(y0, y1) + lift;
    const u = 1 - p;
    return [u * u * x0 + 2 * u * p * cx + p * p * x1, u * u * y0 + 2 * u * p * cy + p * p * y1];
  }

  // ------------------------------------------------------------------ data binding
  const DATA_ROOT = new URL('../data/', location.href);
  const FORMATS = {
    int: (v) => Number(v).toLocaleString('en-US'),
    pct: (v) => Number(v).toFixed(1) + '\u00a0%',
    frac: (v) => (Number(v) * 100).toFixed(1) + '\u00a0%',
    raw: (v) => String(v),
    name: (v) => String(v).split('/').pop(),
    cam: (v) => String(v).replace(/^observation\.images\./, ''),
    shape: (v) => '[' + v.join(', ') + ']',
    errhead: (v) => String(v).split(' (')[0],
    errwhere: (v) => { const m = String(v).match(/\(([^)]*)\)/); return m ? m[1] : ''; },
    pad3: (v) => String(v).padStart(3, '0'),
    date: (v) => String(v).slice(0, 10),
    share: (v) => String(v).replace(/\s*of calls$/, ''),
    cmdhl: (v) => String(v),
    any: () => '',
  };
  const missing = [];

  function srcFor(el) {
    const holder = el.closest('[data-src]');
    return holder ? holder.dataset.src : null;
  }

  function resolvePath(obj, path) {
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

  async function readRows(file, ids) { // rows of a .jsonl or .jsonl.gz, keyed by repo_id; streamed, stops early
    const res = await fetch(new URL(file, DATA_ROOT));
    if (!res.ok) throw new Error(`${file}: HTTP ${res.status}`);
    const reader = res.body.getReader();
    const first = await reader.read();
    const head = first.value || new Uint8Array();
    const gz = head[0] === 0x1f && head[1] === 0x8b; // a server may already have decoded the gzip
    const raw = new ReadableStream({
      start(c) { if (head.length) c.enqueue(head); },
      async pull(c) { const r = await reader.read(); if (r.done) c.close(); else c.enqueue(r.value); },
    });
    const text = (gz ? raw.pipeThrough(new DecompressionStream('gzip')) : raw).pipeThrough(new TextDecoderStream());
    const rows = new Map();
    const needles = [...ids].map((id) => [id, '"repo_id": ' + JSON.stringify(id)]);
    let carry = '';
    const tr = text.getReader();
    while (rows.size < needles.length) {
      const { value, done } = await tr.read();
      const chunk = carry + (value || '');
      const lines = chunk.split('\n');
      carry = done ? '' : lines.pop();
      for (const line of lines) {
        for (const [id, needle] of needles) {
          if (!rows.has(id) && line.includes(needle)) {
            const row = JSON.parse(line);
            if (row.repo_id === id) rows.set(id, row);
          }
        }
      }
      if (done) break;
    }
    tr.cancel().catch(() => {});
    return rows;
  }

  function setText(el, fmt, value) {
    if (fmt === 'cmdhl') { // a command line with its key flags highlighted, built as nodes (no innerHTML)
      el.textContent = '';
      for (const part of String(value).split(/(--rename_map='[^']*'|--policy\.empty_cameras=\d+)/)) {
        if (!part) continue;
        const span = document.createElement('span');
        if (part.startsWith('--')) span.className = 'hl';
        // one nowrap span per token, so lines break only at spaces (never inside "--flag")
        for (const tok of part.split(/(\s+)/)) {
          if (!tok) continue;
          if (/^\s+$/.test(tok)) { span.appendChild(document.createTextNode(tok)); continue; }
          const t = document.createElement('span');
          t.className = 'tok';
          t.textContent = tok;
          span.appendChild(t);
        }
        el.appendChild(span);
      }
      return;
    }
    el.textContent = FORMATS[fmt](value);
  }

  async function bindAll() {
    const els = [...document.querySelectorAll('[data-path]')];
    const wanted = new Map(); // file -> Set of row ids (empty for plain JSON)
    const jobs = els.map((el) => {
      const src = srcFor(el);
      const [file, row] = src ? src.split('#') : [null, null];
      if (file) {
        if (!wanted.has(file)) wanted.set(file, new Set());
        if (row) wanted.get(file).add(row);
      }
      return { el, file, row, path: el.dataset.path, fmt: el.dataset.format || 'raw' };
    });
    const loaded = new Map();
    await Promise.all([...wanted].map(async ([file, ids]) => {
      try {
        loaded.set(file, /\.jsonl(\.gz)?$/.test(file) ? await readRows(file, ids)
          : await (await fetch(new URL(file, DATA_ROOT))).json());
      } catch (err) {
        console.error('deck: cannot read', file, err);
        loaded.set(file, null);
      }
    }));
    for (const job of jobs) {
      const doc = job.file ? loaded.get(job.file) : null;
      const base = doc && job.row ? doc.get(job.row) : doc;
      const value = base ? resolvePath(base, job.path) : undefined;
      if (value === undefined || value === null || !FORMATS[job.fmt]) {
        missing.push(`${job.file || '(no data-src)'}${job.row ? '#' + job.row : ''} ${job.path}`);
        job.el.classList.add('nm');
        if (!job.el.classList.contains('v')) job.el.textContent = NOT_MEASURED;
        continue;
      }
      job.el._v = value;
      job.el._fmt = job.fmt;
      if (!job.el.classList.contains('v')) setText(job.el, job.fmt, value);
    }
  }

  function val(scope, key) { // raw value of a hidden binding: <i class="v" data-key=...>
    const el = (scope || document).querySelector(`.v[data-key="${key}"]`);
    return el ? el._v : undefined;
  }

  function countText(el, p) {
    const v = el._v;
    if (typeof v !== 'number') return el.textContent;
    if (el._fmt === 'int') return FORMATS.int(Math.round(v * p));
    if (el._fmt === 'pct') return FORMATS.pct(v * p);
    return el.textContent;
  }

  // ------------------------------------------------------------------ declarative build animations
  function parseSpec(text) {
    if (!text) return null;
    const [step, delay, dur, kind, ez] = text.trim().split(/\s+/);
    const fallback = kind === 'type' || kind === 'count' ? ease.linear : kind === 'pop' ? ease.back : ease.out;
    return { step: Number(step), delay: Number(delay), dur: Number(dur), kind, ease: ease[ez] || (kind === 'count' ? ease.outQuint : fallback) };
  }
  function parseFly(text) {
    if (!text) return null;
    return text.split(';').map((seg) => {
      const n = seg.trim().split(/\s+/).map(Number);
      return { step: n[0], delay: n[1], dur: n[2], x0: n[3], y0: n[4], x1: n[5], y1: n[6], lift: n[7] || 0 };
    });
  }

  function collectAnims(sceneEl) {
    return [...sceneEl.querySelectorAll('[data-a],[data-x],[data-fly]')].map((el) => {
      const a = { el, in: parseSpec(el.dataset.a), out: parseSpec(el.dataset.x), fly: parseFly(el.dataset.fly), last: {} };
      if (a.in && a.in.kind === 'draw' && el.getTotalLength) {
        a.len = el.getTotalLength();
        el.style.strokeDasharray = `${a.len} ${a.len}`;
      }
      if (a.fly) { el.style.left = '0px'; el.style.top = '0px'; }
      return a;
    });
  }

  function setStyle(a, prop, value) {
    if (a.last[prop] !== value) { a.el.style[prop] = value; a.last[prop] = value; }
  }

  function applyAnims(anims, ctx) {
    for (const a of anims) {
      let op = 1, tx = 0, ty = 0, sc = 1, sx = 1, clip = 'none';
      if (a.in) {
        const s = a.in, p = ctx.P(s.step, s.delay, s.dur, s.ease);
        switch (s.kind) {
          case 'fade': op *= p; break;
          case 'up': op *= p; ty += (1 - p) * 28; break;
          case 'down': op *= p; ty -= (1 - p) * 28; break;
          case 'left': op *= p; tx -= (1 - p) * 56; break;
          case 'right': op *= p; tx += (1 - p) * 56; break;
          case 'scale': op *= p; sc *= 0.94 + 0.06 * p; break;
          case 'pop': op *= clamp01(p * 3); sc *= Math.max(0, p); break;
          case 'grow': sx = p; break;
          case 'wipe': case 'type': op *= p > 0 ? 1 : 0; clip = `inset(-20% ${((1 - p) * 100).toFixed(2)}% -20% 0)`; break;
          case 'count': op *= clamp01(p * 6); { const t = countText(a.el, p); if (a.last.text !== t) { a.el.textContent = t; a.last.text = t; } } break;
          case 'draw': setStyle(a, 'strokeDashoffset', String(a.len * (1 - p))); op *= p > 0 ? 1 : 0; break;
          case 'hl': if (a.last.hl !== p) { a.el.style.setProperty('--hl', p.toFixed(4)); a.last.hl = p; } break;
          default: break;
        }
      }
      if (a.out) {
        const s = a.out, q = ctx.P(s.step, s.delay, s.dur, ease.inOut);
        switch (s.kind) {
          case 'fade': op *= 1 - q; break;
          case 'up': op *= 1 - q; ty -= q * 28; break;
          case 'dim': op *= 1 - 0.72 * q; break;
          case 'left': op *= 1 - q; tx -= q * 70; break;
          default: break;
        }
      }
      let fx = null;
      if (a.fly) {
        let seg = a.fly[0], p = 0;
        for (const s of a.fly) {
          const ps = ctx.P(s.step, s.delay, s.dur, ease.inOut);
          if (ps > 0 || s === a.fly[0]) { seg = s; p = ps; }
        }
        fx = bezier(seg.x0, seg.y0, seg.x1, seg.y1, seg.lift, p);
        if (seg === a.fly[0]) op *= clamp01(ctx.P(seg.step, seg.delay, seg.dur) * 5);
      }
      const parts = [];
      if (fx) parts.push(`translate(${fx[0].toFixed(2)}px, ${fx[1].toFixed(2)}px)`);
      if (tx || ty) parts.push(`translate(${tx.toFixed(2)}px, ${ty.toFixed(2)}px)`);
      if (sc !== 1) parts.push(`scale(${sc.toFixed(4)})`);
      if (sx !== 1) parts.push(`scaleX(${sx.toFixed(4)})`);
      setStyle(a, 'opacity', op >= 0.999 ? '' : op.toFixed(4));
      setStyle(a, 'transform', parts.join(' '));
      setStyle(a, 'clipPath', clip);
    }
  }

  // ------------------------------------------------------------------ scenes and time
  // Each scene is a self-contained shot: it starts on the bare Studio canvas, builds, and (except the last) fades its
  // content out in its final FADE_OUT seconds, so a clip can be cut next to real footage in the final edit.
  const stage = document.getElementById('stage');
  const FX = {};
  let scenes = [];
  let starts = [];
  let total = 0;
  let state = null; // live state: { i, enter, steps: [abs times] }
  let autoMode = MODE !== 'live';
  let clockBase = performance.now() / 1000;
  let autoOffset = 0;
  const clock = () => performance.now() / 1000 - clockBase;

  function makeCtx(steps, T, enter) {
    return {
      T,
      t: T - enter,
      steps,
      started: (k) => steps[k] !== undefined,
      since: (k) => (steps[k] === undefined ? -1 : T - steps[k]),
      P(k, delay = 0, dur = 0.6, ez = ease.out) {
        if (steps[k] === undefined) return 0;
        return ez(clamp01((T - steps[k] - delay) / (dur || 1e-6)));
      },
    };
  }

  function stateAt(T) {
    let i = 0;
    while (i < scenes.length - 1 && T >= starts[i + 1]) i++;
    const s = scenes[i];
    const steps = s.auto.map((a) => starts[i] + a).filter((x) => x <= T);
    return { i, enter: starts[i], steps };
  }

  // chrome: the chapter rail (top left) and a thin progress bar for the whole cut (VIDEO_TOTAL seconds).
  const progressFill = document.querySelector('#progress .fill');
  const railItems = [...document.querySelectorAll('#rail .ch')];
  const chrome = document.getElementById('chrome');
  // Where each scene sits in the final cut: video/real/edl.json (shots with deck "D<n>") when it can be read,
  // else data-vstart and VIDEO_TOTAL. Only the progress bar uses it; no number on screen comes from it.
  let cutTotal = VIDEO_TOTAL;
  async function readCut() {
    const secs = (t) => String(t).split(':').reduce((a, x) => a * 60 + Number(x), 0);
    try {
      const res = await fetch(new URL('real/edl.json', location.href));
      if (!res.ok) return;
      const edl = await res.json();
      const shots = Array.isArray(edl.shots) ? edl.shots : [];
      if (!shots.length) return;
      const last = shots[shots.length - 1];
      const total = secs(last.t) + Number(last.len);
      if (!(total > 0)) return;
      cutTotal = total;
      scenes.forEach((s, i) => {
        const shot = shots.find((x) => x.deck === 'D' + (i + 1));
        if (shot) s.vstart = secs(shot.t);
      });
    } catch (err) {
      console.warn('deck: no edit list, progress bar uses data-vstart', err);
    }
  }

  function drawChrome(s, t) {
    const chapter = s.chapter;
    chrome.style.opacity = chapter ? '' : '0';
    railItems.forEach((el, k) => {
      el.classList.toggle('on', k + 1 === chapter);
      el.classList.toggle('done', k + 1 < chapter);
    });
    const p = clamp01((s.vstart + Math.max(0, Math.min(t, s.dur))) / cutTotal);
    progressFill.style.transform = `scaleX(${p.toFixed(5)})`;
  }

  function renderScene(k, steps, enter, T) {
    const s = scenes[k];
    const ctx = makeCtx(steps, T, enter);
    applyAnims(s.anims, ctx);
    if (s.fx && s.fx.render) s.fx.render(ctx, s);
    const out = autoMode && k < scenes.length - 1 ? ease.inOut(clamp01((ctx.t - (s.dur - FADE_OUT)) / FADE_OUT)) : 0;
    s.el.style.opacity = out > 0 ? (1 - out).toFixed(4) : '';
    drawChrome(s, ctx.t);
  }

  function frame(T) {
    const S = autoMode ? stateAt(T) : state;
    scenes.forEach((s, k) => {
      const on = k === S.i;
      if (s.on !== on) { s.el.classList.toggle('on', on); s.on = on; }
    });
    renderScene(S.i, S.steps, S.enter, T);
  }

  // ------------------------------------------------------------------ live control
  function liveNow() { return clock(); }
  function toLive() {
    if (!autoMode) return;
    const S = stateAt(liveNow() - autoOffset);
    const d = autoOffset;
    state = { i: S.i, enter: S.enter + d, steps: S.steps.map((x) => x + d) };
    autoMode = false;
  }
  function goScene(i, dir) {
    const T = liveNow();
    state = { i, enter: T, steps: dir === 'back' ? scenes[i].auto.map(() => -1e6) : [T] };
    if (MODE !== 'render') history.replaceState(null, '', '#scene-' + (i + 1));
  }
  function next() {
    const s = scenes[state.i];
    if (state.steps.length < s.auto.length) state.steps = [...state.steps, liveNow()];
    else if (state.i < scenes.length - 1) goScene(state.i + 1, 'fwd');
  }
  function back() {
    if (state.steps.length > 1) state.steps = state.steps.slice(0, -1);
    else if (state.i > 0) goScene(state.i - 1, 'back');
  }
  function onKey(e) {
    const k = e.key;
    if (['ArrowRight', ' ', 'PageDown', 'Enter', 'ArrowDown'].includes(k)) { e.preventDefault(); toLive(); next(); }
    else if (['ArrowLeft', 'PageUp', 'Backspace', 'ArrowUp'].includes(k)) { e.preventDefault(); toLive(); back(); }
    else if (/^[0-9]$/.test(k)) { const n = k === '0' ? 10 : Number(k); if (n <= scenes.length) { toLive(); goScene(n - 1, 'fwd'); } }
    else if (k === 'Home') { toLive(); goScene(0, 'fwd'); }
    else if (k === 'f' || k === 'F') { if (document.fullscreenElement) document.exitFullscreen(); else document.documentElement.requestFullscreen(); }
  }

  function fitStage() {
    const s = Math.min(innerWidth / W, innerHeight / H);
    const x = (innerWidth - W * s) / 2, y = (innerHeight - H * s) / 2;
    stage.style.transform = MODE === 'render' ? '' : `translate(${x}px, ${y}px) scale(${s})`;
    const dpr = MODE === 'render' ? 1 : Math.min(2, (window.devicePixelRatio || 1) * s);
    for (const c of document.querySelectorAll('canvas[data-hidpi]')) {
      const w = Math.round(W * Math.max(1, dpr)), h = Math.round(H * Math.max(1, dpr));
      if (c.width !== w) { c.width = w; c.height = h; }
    }
  }

  // ------------------------------------------------------------------ boot
  const api = {
    ready: false,
    mode: MODE,
    missing,
    U: { W, H, clamp01, lerp, ease, rng, bezier, val, FORMATS },
    fx(id, def) { FX[id] = def; },
    timeline: () => scenes.map((s, i) => ({ scene: i + 1, id: s.el.id, start: starts[i], duration: s.dur, steps: s.auto.length, chapter: s.chapter, vstart: s.vstart })),
    total: () => total,
    seek(T) { frame(T); return true; },
  };
  window.deck = api;

  async function boot() {
    await bindAll();
    await document.fonts.ready;
    await Promise.all(['700 40px "Inter Display"', '400 40px Inter', '500 40px "JetBrains Mono"'].map((f) => document.fonts.load(f)));
    scenes = [...document.querySelectorAll('.scene')].map((el) => ({
      el,
      dur: Number(el.dataset.dur),
      auto: [0, ...(el.dataset.auto || '').trim().split(/\s+/).filter(Boolean).map(Number)],
      chapter: Number(el.dataset.chapter || 0),
      vstart: Number(el.dataset.vstart || 0),
      fx: FX[el.id] || null,
      on: null,
    }));
    if (window.Studio) window.Studio.init();
    for (const s of scenes) { s.el.classList.add('on'); if (s.fx && s.fx.init) s.fx.init(s.el, api.U); }
    for (const s of scenes) s.anims = collectAnims(s.el);
    await readCut();
    starts = [];
    total = 0;
    for (const s of scenes) { starts.push(total); total += s.dur; }
    fitStage();
    addEventListener('resize', fitStage);

    const m = location.hash.match(/^#scene-(\d+)$/);
    const first = m ? Math.min(scenes.length, Math.max(1, Number(m[1]))) - 1 : 0;
    if (MODE === 'live') {
      state = { i: first, enter: liveNow(), steps: [liveNow()] };
      addEventListener('keydown', onKey);
      stage.addEventListener('click', () => { next(); });
    } else if (MODE === 'autoplay') {
      autoOffset = liveNow() - starts[first];
      addEventListener('keydown', onKey);
    }
    if (missing.length) console.warn('deck: not measured:', missing);
    api.ready = true;
    if (MODE === 'render') { frame(0); return; }
    const loop = () => { frame(autoMode ? liveNow() - autoOffset : liveNow()); requestAnimationFrame(loop); };
    requestAnimationFrame(loop);
  }

  // scenes.js registers its drawing before the data arrives
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', () => boot().catch((e) => { console.error(e); api.error = String(e); }));
  else setTimeout(() => boot().catch((e) => { console.error(e); api.error = String(e); }), 0);
})();
