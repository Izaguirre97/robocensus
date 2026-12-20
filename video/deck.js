/* RoboCensus · video deck engine.
 *
 * One clock drives everything. The picture at time T is a pure function of the scene, the times its build
 * steps started and T, so the same code plays live (keys), autoplays (?autoplay=1) and renders frame by
 * frame (?render=1, driven by video/render.js through deck.seek(T)).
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
  const TRANS = { fade: 0.8, slide: 0.95, wave: 1.3 };
  const GRID_PITCH = 48;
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
  const stage = document.getElementById('stage');
  const gridCanvas = document.getElementById('grid');
  const gctx = gridCanvas.getContext('2d');
  const FX = {};
  let scenes = [];
  let starts = [];
  let total = 0;
  let state = null; // live state: { i, enter, steps: [abs times], prev }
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
    const prev = i > 0 ? { i: i - 1, enter: starts[i - 1], steps: scenes[i - 1].auto.map((a) => starts[i - 1] + a), leave: starts[i], kind: s.trans } : null;
    return { i, enter: starts[i], steps, prev };
  }

  function sceneStyle(el, kind, q, role) {
    const e = ease.inOut(clamp01(q));
    let op = '', tf = '', clip = '';
    if (kind === 'fade') {
      op = role === 'in' ? e : 1 - e;
      if (role === 'in') tf = `scale(${(1.012 - 0.012 * e).toFixed(4)})`;
    } else if (kind === 'slide') {
      op = role === 'in' ? e : 1 - e;
      tf = role === 'in' ? `translateX(${(220 * (1 - e)).toFixed(1)}px)` : `translateX(${(-220 * e).toFixed(1)}px)`;
    } else if (kind === 'wave') {
      const s = 260, X = lerp(-s - 60, W + s + 60, e);
      clip = role === 'in'
        ? `polygon(0 0, ${X + s}px 0, ${X - s}px ${H}px, 0 ${H}px)`
        : `polygon(${X + s}px 0, ${W}px 0, ${W}px ${H}px, ${X - s}px ${H}px)`;
    }
    el.style.opacity = op === '' ? '' : String(op);
    el.style.transform = tf;
    el.style.clipPath = clip;
  }

  function drawGrid(T, trans) {
    gctx.setTransform(gridCanvas.width / W, 0, 0, gridCanvas.height / H, 0, 0);
    gctx.fillStyle = '#0B1B2B';
    gctx.fillRect(0, 0, W, H);
    let shift = 0, wave = null;
    if (trans && trans.kind === 'slide') shift = -GRID_PITCH * ease.inOut(trans.q);
    if (trans && trans.kind === 'wave') { const s = 260; wave = { X: lerp(-s - 60, W + s + 60, ease.inOut(trans.q)), s }; }
    for (let y = GRID_PITCH / 2; y < H; y += GRID_PITCH) {
      for (let x0 = GRID_PITCH / 2; x0 < W + GRID_PITCH; x0 += GRID_PITCH) {
        const x = x0 + shift;
        let r = 1.7, a = 0.085, amber = 0;
        if (wave) {
          const front = wave.X + wave.s - (2 * wave.s * y) / H;
          const g = Math.exp(-Math.pow((x - front) / 120, 2));
          r += 5.5 * g; a += 0.8 * g; amber = g;
        }
        gctx.fillStyle = amber > 0.05 ? `rgba(242,163,58,${a.toFixed(3)})` : `rgba(246,244,239,${a.toFixed(3)})`;
        gctx.beginPath();
        gctx.arc(x, y, r, 0, Math.PI * 2);
        gctx.fill();
      }
    }
  }

  const progress = document.getElementById('progress');
  const chrome = document.getElementById('chrome');
  function drawChrome(S, trans) {
    const n = scenes.length, at = trans && trans.q < 0.5 ? S.prev.i : S.i;
    if (progress.childElementCount !== n) {
      progress.textContent = '';
      for (let k = 0; k < n; k++) {
        const c = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
        c.setAttribute('cx', String(6 + k * 22));
        c.setAttribute('cy', '6');
        progress.appendChild(c);
      }
    }
    [...progress.children].forEach((c, k) => {
      c.setAttribute('r', k === at ? '5' : '3.2');
      c.setAttribute('fill', k === at ? '#F2A33A' : k < at ? 'rgba(242,163,58,.45)' : 'rgba(246,244,239,.25)');
    });
    const show = (k) => (scenes[k].chrome ? 1 : 0);
    const o = trans ? lerp(show(S.prev.i), show(S.i), ease.inOut(trans.q)) : show(S.i);
    chrome.style.opacity = o.toFixed(3);
  }

  function renderScene(k, steps, enter, T) {
    const s = scenes[k];
    const ctx = makeCtx(steps, T, enter);
    applyAnims(s.anims, ctx);
    if (s.fx && s.fx.render) s.fx.render(ctx, s);
  }

  function frame(T) {
    const S = autoMode ? stateAt(T) : state;
    let trans = null;
    if (S.prev && T - S.prev.leave < TRANS[S.prev.kind]) trans = { kind: S.prev.kind, q: (T - S.prev.leave) / TRANS[S.prev.kind] };
    scenes.forEach((s, k) => {
      const on = k === S.i || Boolean(trans && k === S.prev.i);
      if (s.on !== on) { s.el.classList.toggle('on', on); s.on = on; }
    });
    if (trans) {
      renderScene(S.prev.i, S.prev.steps, S.prev.enter, T);
      sceneStyle(scenes[S.prev.i].el, trans.kind, trans.q, 'out');
      sceneStyle(scenes[S.i].el, trans.kind, trans.q, 'in');
    } else {
      sceneStyle(scenes[S.i].el, null, 1, 'in');
    }
    renderScene(S.i, S.steps, S.enter, T);
    drawGrid(T, trans);
    drawChrome(S, trans);
  }

  // ------------------------------------------------------------------ live control
  function liveNow() { return clock(); }
  function toLive() {
    if (!autoMode) return;
    state = stateAt(liveNow() - autoOffset);
    // shift the stored times onto the live clock
    const d = autoOffset;
    state = { ...state, enter: state.enter + d, steps: state.steps.map((x) => x + d), prev: state.prev && { ...state.prev, enter: state.prev.enter + d, steps: state.prev.steps.map((x) => x + d), leave: state.prev.leave + d } };
    autoMode = false;
  }
  function goScene(i, dir) {
    const T = liveNow();
    const old = state;
    const done = dir === 'back';
    state = {
      i, enter: T,
      steps: done ? scenes[i].auto.map(() => -1e6) : [T],
      prev: old ? { i: old.i, enter: old.enter, steps: old.steps, leave: T, kind: done ? 'fade' : scenes[i].trans } : null,
    };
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
    else if (/^[1-9]$/.test(k) && Number(k) <= scenes.length) { toLive(); goScene(Number(k) - 1, 'fwd'); }
    else if (k === 'Home') { toLive(); goScene(0, 'fwd'); }
    else if (k === 'f' || k === 'F') { if (document.fullscreenElement) document.exitFullscreen(); else document.documentElement.requestFullscreen(); }
  }

  function fitStage() {
    const s = Math.min(innerWidth / W, innerHeight / H);
    const x = (innerWidth - W * s) / 2, y = (innerHeight - H * s) / 2;
    stage.style.transform = MODE === 'render' ? '' : `translate(${x}px, ${y}px) scale(${s})`;
    const dpr = MODE === 'render' ? 1 : Math.min(2, (window.devicePixelRatio || 1) * s);
    for (const c of [gridCanvas, ...document.querySelectorAll('canvas[data-hidpi]')]) {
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
    timeline: () => scenes.map((s, i) => ({ scene: i + 1, id: s.el.id, start: starts[i], duration: s.dur, steps: s.auto.length })),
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
      trans: el.dataset.trans || 'fade',
      chrome: el.dataset.chrome !== '0',
      fx: FX[el.id] || null,
      on: null,
    }));
    for (const s of scenes) { s.el.classList.add('on'); if (s.fx && s.fx.init) s.fx.init(s.el, api.U); }
    for (const s of scenes) s.anims = collectAnims(s.el);
    starts = [];
    total = 0;
    for (const s of scenes) { starts.push(total); total += s.dur; }
    fitStage();
    addEventListener('resize', fitStage);

    const m = location.hash.match(/^#scene-(\d+)$/);
    const first = m ? Math.min(scenes.length, Math.max(1, Number(m[1]))) - 1 : 0;
    if (MODE === 'live') {
      state = { i: first, enter: liveNow(), steps: [liveNow()], prev: null };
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
