/* RoboCensus · video deck v4: the Studio mark and grain, plus scene-specific drawing (title tile, dot field, proof
 * dots, router bars, caret). Registered with deck.fx(sceneId, { init(el, U), render(ctx) }).
 * init runs once after the data is bound and the fonts are loaded; render runs every frame and must be a pure
 * function of ctx (scene time and build-step times), so render.js can seek to any frame.
 * Dot counts are derived from bound values (1 dot = 100 datasets); nothing here types a data number.
 */
(function () {
  'use strict';
  const deck = window.deck;
  const NS = 'http://www.w3.org/2000/svg';
  const AMBER = '#F5A63C';
  const BAD = '#FF6B5E';
  const DOT_SCALE = 100; // 1 dot = 100 datasets, said on screen

  // ------------------------------------------------------------------ Studio mark and grain
  // Same geometry as brand/directions/a-studio/studio.js (direction A · Studio), kept here so the deck stands alone.
  const RINGS = new Set(['2,0', '1,1', '0,2']); // col,row: light rings on the anti-diagonal
  let uid = 0;
  function glyph(size) {
    const id = 'g' + (++uid), c = [5, 15, 25];
    let dots = '';
    for (let r = 0; r < 3; r++) for (let k = 0; k < 3; k++) {
      dots += RINGS.has(k + ',' + r)
        ? `<circle cx="${c[k]}" cy="${c[r]}" r="2.75" fill="none" stroke="url(#${id}r)" stroke-width="1.15"/>`
        : `<circle cx="${c[k]}" cy="${c[r]}" r="3.35" fill="url(#${id}a)"/>`;
    }
    return `<svg viewBox="0 0 30 30" width="${size}" height="${size}" aria-hidden="true"><defs>
      <linearGradient id="${id}a" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#FFD592"/><stop offset="1" stop-color="#E58A2B"/></linearGradient>
      <linearGradient id="${id}r" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#FFFFFF"/><stop offset="1" stop-color="#A9AEB8"/></linearGradient>
      </defs>${dots}</svg>`;
  }
  function icon(size) { // app icon: graphite glass squircle, 1 px top highlight, amber inner light
    const id = 'i' + (++uid), c = [30.5, 50, 69.5];
    let dots = '';
    for (let r = 0; r < 3; r++) for (let k = 0; k < 3; k++) {
      dots += RINGS.has(k + ',' + r)
        ? `<circle cx="${c[k]}" cy="${c[r]}" r="5.3" fill="rgba(255,255,255,0.02)" stroke="url(#${id}r)" stroke-width="1.7"/>`
        : `<circle cx="${c[k]}" cy="${c[r]}" r="6.4" fill="url(#${id}a)"/>`;
    }
    const sq = 'M25 2 H75 C88.5 2 98 11.5 98 25 V75 C98 88.5 88.5 98 75 98 H25 C11.5 98 2 88.5 2 75 V25 C2 11.5 11.5 2 25 2 Z';
    return `<svg viewBox="0 0 100 100" width="${size}" height="${size}" aria-hidden="true" style="overflow:visible"><defs>
      <linearGradient id="${id}bg" x1="0" y1="0" x2="0.35" y2="1"><stop offset="0" stop-color="#232832"/><stop offset="0.55" stop-color="#12151B"/><stop offset="1" stop-color="#0A0C10"/></linearGradient>
      <radialGradient id="${id}glow" cx="0.5" cy="0.56" r="0.5"><stop offset="0" stop-color="#F5A63C" stop-opacity="0.26"/><stop offset="1" stop-color="#F5A63C" stop-opacity="0"/></radialGradient>
      <linearGradient id="${id}edge" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#FFFFFF" stop-opacity="0.32"/><stop offset="0.35" stop-color="#FFFFFF" stop-opacity="0.06"/><stop offset="1" stop-color="#FFFFFF" stop-opacity="0.03"/></linearGradient>
      <radialGradient id="${id}a" cx="0.38" cy="0.3" r="0.75"><stop offset="0" stop-color="#FFD597"/><stop offset="0.55" stop-color="#F5A63C"/><stop offset="1" stop-color="#CF6F1E"/></radialGradient>
      <linearGradient id="${id}r" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#FFFFFF"/><stop offset="1" stop-color="#9DA3AE"/></linearGradient>
      <clipPath id="${id}clip"><path d="${sq}"/></clipPath></defs>
      <path d="${sq}" fill="url(#${id}bg)"/>
      <g clip-path="url(#${id}clip)"><rect x="0" y="0" width="100" height="100" fill="url(#${id}glow)"/>
        <path d="M2 2 L98 2 L98 40 C 70 30, 30 30, 2 44 Z" fill="rgba(255,255,255,0.025)"/></g>
      ${dots}<path d="${sq}" fill="none" stroke="url(#${id}edge)" stroke-width="0.9"/></svg>`;
  }
  function grain(el, seed) { // SVG fractal noise with a fixed seed: identical on every frame and every render
    const svg = `<svg xmlns='http://www.w3.org/2000/svg' width='256' height='256'><filter id='n' x='0' y='0'><feTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='3' seed='${seed}' stitchTiles='stitch'/><feColorMatrix type='saturate' values='0'/></filter><rect width='256' height='256' filter='url(#n)'/></svg>`;
    el.style.backgroundImage = `url("data:image/svg+xml,${encodeURIComponent(svg)}")`;
    el.style.backgroundSize = '256px 256px';
  }
  window.Studio = {
    init() {
      document.querySelectorAll('[data-glyph]').forEach((n) => { n.innerHTML = glyph(Number(n.dataset.glyph)); });
      document.querySelectorAll('[data-icon]').forEach((n) => { n.innerHTML = icon(Number(n.dataset.icon)); });
      document.querySelectorAll('.grain').forEach((n, i) => grain(n, 7 + i));
    },
  };

  function svgEl(tag, attrs, parent) {
    const el = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
    if (parent) parent.appendChild(el);
    return el;
  }
  function count(v) { return typeof v === 'number' && isFinite(v) ? Math.round(v / DOT_SCALE) : 0; }

  // ------------------------------------------------------------------ D1: the glass tile turns slowly toward the viewer
  const s1 = {};
  deck.fx('scene-1', {
    init(el) { s1.tile = el.querySelector('#s1-tile'); },
    render(ctx) {
      const { ease, clamp01 } = deck.U;
      const p = ease.out(clamp01(ctx.t / 5.5));
      const ry = -30 + 11 * p, rx = 9 - 2 * p, y = -8 * Math.sin(ctx.t * 0.9);
      s1.tile.style.transform = `translateY(${y.toFixed(2)}px) rotateY(${ry.toFixed(3)}deg) rotateX(${rx.toFixed(3)}deg)`;
    },
  });

  // ------------------------------------------------------------------ D4: one dot per 100 datasets
  const FIELD = { x0: 1000, x1: 1800, y0: 380, y1: 820 };
  const s4 = { ok: false };
  deck.fx('scene-4', {
    init(el, U) {
      const v = (k) => U.val(el, k);
      const canvas = el.querySelector('#s4-canvas');
      canvas.dataset.hidpi = '1';
      s4.canvas = canvas;
      s4.g = canvas.getContext('2d');
      const n = count(v('listed')), readable = count(v('readable')), other = count(v('partner_other'));
      s4.ok = n > 0;
      if (!s4.ok) return;
      const cols = 40, rows = Math.ceil(n / cols);
      const pitch = Math.min((FIELD.x1 - FIELD.x0) / (cols - 1), (FIELD.y1 - FIELD.y0) / (rows - 1));
      const ox = (FIELD.x0 + FIELD.x1) / 2 - ((cols - 1) * pitch) / 2;
      const R = U.rng(42);
      s4.r = pitch * 0.31;
      s4.dots = Array.from({ length: n }, (_, i) => {
        const col = i % cols, row = Math.floor(i / cols);
        return { x: ox + col * pitch, y: FIELD.y0 + row * pitch, kind: i < other ? 'other' : i < readable ? 'read' : 'unread',
          d0: 0.35 + (col / cols) * 1.5 + R() * 0.2, d1: 0.5 + (row / rows) * 1.1 + R() * 0.15 };
      });
    },
    render(ctx) {
      const { ease, W, H } = deck.U;
      const g = s4.g;
      g.setTransform(s4.canvas.width / W, 0, 0, s4.canvas.height / H, 0, 0);
      g.clearRect(0, 0, W, H);
      if (!s4.ok) return;
      for (const d of s4.dots) {
        const a = ctx.P(0, d.d0, 0.5, ease.out);
        if (a <= 0) continue;
        const q = ctx.P(1, d.d1, 0.45, ease.inOut);
        const r = s4.r * (0.4 + 0.6 * a);
        if (d.kind === 'unread') {
          g.globalAlpha = a * (0.55 * (1 - q)); g.fillStyle = '#C9CCD2';
          g.beginPath(); g.arc(d.x, d.y, r, 0, 7); g.fill();
          g.globalAlpha = a * 0.55 * q; g.strokeStyle = '#50555E'; g.lineWidth = 1.6;
          g.beginPath(); g.arc(d.x, d.y, r * 0.85, 0, 7); g.stroke();
          continue;
        }
        g.globalAlpha = a * 0.55 * (d.kind === 'other' ? 1 - q : 1);
        g.fillStyle = '#C9CCD2'; g.beginPath(); g.arc(d.x, d.y, r, 0, 7); g.fill();
        if (d.kind === 'other' && q > 0) {
          g.globalAlpha = a * q; g.fillStyle = AMBER;
          g.beginPath(); g.arc(d.x, d.y, r * 1.08, 0, 7); g.fill();
        }
      }
      g.globalAlpha = 1;
    },
  });

  // ------------------------------------------------------------------ D6: share bars sized by the bound shares
  deck.fx('scene-6', {
    init(el) {
      for (const seg of el.querySelectorAll('.seg')) {
        const share = parseFloat(seg._v);
        if (isFinite(share)) seg.style.width = `${share}%`;
      }
    },
  });

  // ------------------------------------------------------------------ D7: six real cases, before and after the fix
  const s7 = { dots: [] };
  deck.fx('scene-7', {
    init(el, U) {
      const cases = U.val(el, 'cases');
      if (!Array.isArray(cases)) return;
      const svg = el.querySelector('#s7-dots');
      const defs = svgEl('defs', {}, svg);
      const grad = svgEl('radialGradient', { id: 's7-ok', cx: 0.38, cy: 0.3, r: 0.8 }, defs);
      [['0', '#FFD597'], ['0.55', AMBER], ['1', '#CF6F1E']].forEach(([o, c]) => svgEl('stop', { offset: o, 'stop-color': c }, grad));
      // merged cases first, then the ones that failed after the fix (file order inside each group)
      const order = [...cases.map((c, i) => ({ c, i }))].sort((a, b) => (a.c.outcome === 'merged' ? 0 : 1) - (b.c.outcome === 'merged' ? 0 : 1) || a.i - b.i);
      const step = 1680 / order.length, R = 62;
      order.forEach(({ c }, k) => {
        const x = 120 + step * (k + 0.5), y = 480;
        const g = svgEl('g', { transform: `translate(${x},${y})` }, svg);
        const base = svgEl('circle', { r: R, fill: 'rgba(255,255,255,0.03)', stroke: 'rgba(255,255,255,0.22)', 'stroke-width': 3 }, g);
        const bad = svgEl('g', { opacity: 0 }, g);
        svgEl('circle', { r: R, fill: 'rgba(255,107,94,0.12)', stroke: BAD, 'stroke-width': 4 }, bad);
        svgEl('path', { d: 'M-17,-17 L17,17 M17,-17 L-17,17', stroke: BAD, 'stroke-width': 7, 'stroke-linecap': 'round' }, bad);
        const ok = svgEl('g', { opacity: 0 }, g);
        svgEl('circle', { r: R, fill: 'url(#s7-ok)' }, ok);
        svgEl('path', { d: 'M-21,1 L-6,16 L22,-14', fill: 'none', stroke: '#1A1206', 'stroke-width': 8, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }, ok);
        const merged = c.outcome === 'merged';
        let why = null;
        if (!merged) {
          why = svgEl('text', { y: R + 46, 'text-anchor': 'middle', fill: '#A2A7B1', 'font-family': 'Inter', 'font-size': 28, opacity: 0 }, g);
          why.textContent = 'dtype';
        }
        s7.dots.push({ g, base, bad, ok, why, merged, k });
      });
    },
    render(ctx) {
      const { ease } = deck.U;
      for (const d of s7.dots) {
        const a = ctx.P(0, 0.5 + d.k * 0.08, 0.5, ease.back);
        d.g.style.opacity = a > 0 ? '1' : '0';
        d.base.setAttribute('r', String(62 * Math.max(0, a)));
        const b = ctx.P(1, 0.1 + d.k * 0.1, 0.4);
        const o = d.merged ? ctx.P(2, 0.1 + d.k * 0.14, 0.45, ease.back) : 0;
        d.bad.setAttribute('opacity', (b * (1 - Math.min(1, o * 1.4))).toFixed(3));
        d.ok.setAttribute('opacity', Math.min(1, o).toFixed(3));
        d.ok.setAttribute('transform', `scale(${(0.6 + 0.4 * Math.min(1, Math.max(0, o))).toFixed(3)})`);
        if (d.why) d.why.setAttribute('opacity', ctx.P(3, 0.2 + d.k * 0.05, 0.5).toFixed(3));
      }
    },
  });

  // ------------------------------------------------------------------ D9: the caret blinks once the card is in
  const s9 = {};
  deck.fx('scene-9', {
    init(el) { s9.caret = el.querySelector('#s9-caret'); },
    render(ctx) {
      const t = ctx.t - 1.2;
      s9.caret.style.opacity = t > 0 && Math.floor(t * 1.9) % 2 === 1 ? '0' : '1';
    },
  });
})();
