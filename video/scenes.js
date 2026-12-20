/* RoboCensus · video deck: scene-specific drawing (logo assembly, dot field, pipeline edges, proof dots,
 * slot mapping, agent flow). Registered with deck.fx(sceneId, { init(el, U), render(ctx) }).
 * init runs once after the data is bound and the fonts are loaded; render runs every frame and must be a pure
 * function of ctx (scene time and build-step times), so render.js can seek to any frame.
 * Dot counts are derived from bound values (1 dot = 100 datasets); nothing here types a data number.
 */
(function () {
  'use strict';
  const deck = window.deck;
  const NS = 'http://www.w3.org/2000/svg';
  const AMBER = '#F2A33A';
  const PAPER = '#F6F4EF';
  const OK = '#6CCB8E';
  const BAD = '#FF7B6B';
  const INK = '#0B1B2B';
  const DOT_SCALE = 100; // 1 dot = 100 datasets, said on screen

  function svgEl(tag, attrs, parent) {
    const el = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
    if (parent) parent.appendChild(el);
    return el;
  }
  function shuffle(n, R) { // seeded permutation of 0..n-1
    const a = Array.from({ length: n }, (_, i) => i);
    for (let i = n - 1; i > 0; i--) { const j = Math.floor(R() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
    return a;
  }
  function phyllo(n, c, cx, cy) { // sunflower packing: a round, even cluster
    const out = [];
    for (let i = 0; i < n; i++) {
      const r = c * Math.sqrt(i + 0.5), th = i * 2.399963;
      out.push([cx + r * Math.cos(th), cy + r * Math.sin(th)]);
    }
    return out;
  }
  function count(v) { return typeof v === 'number' && isFinite(v) ? Math.round(v / DOT_SCALE) : 0; }

  // ------------------------------------------------------------------ 1 and 9: the dot grid assembles into the logo
  function logoScene(cy, seed) {
    const st = { dots: [], word: null, geo: null };
    return {
      init(el, U) {
        const svg = el.querySelector('.logo-layer');
        st.word = el.querySelector('.wordmark');
        const P = 64, r = 21.8, ring = 16.7, sw = 10.2; // brand geometry: dot r 1.5, ring 1.15 / 0.7, pitch 4.4
        const markW = 2 * P + 2 * r, gap = 58;
        const total = markW + gap + st.word.offsetWidth;
        const left = (U.W - total) / 2;
        st.geo = { cy, markCx: left + markW / 2, startCx: U.W / 2 };
        st.word.style.left = `${left + markW + gap}px`;
        st.word.style.top = `${cy - st.word.offsetHeight / 2 - 6}px`;
        const R = U.rng(seed);
        for (let i = 0; i < 9; i++) {
          const col = i % 3, row = Math.floor(i / 3), hollow = col + row === 2;
          const c = hollow ? svgEl('circle', { fill: 'none', stroke: PAPER, 'stroke-width': sw }, svg) : svgEl('circle', { fill: AMBER }, svg);
          st.dots.push({ c, dx: (col - 1) * P, dy: (row - 1) * P, r: hollow ? ring : r, sw: hollow ? sw : 0,
            sx: 24 + 48 * Math.floor(R() * 40), sy: 24 + 48 * Math.floor(R() * 22) });
        }
      },
      render(ctx) {
        const { lerp, ease, clamp01 } = deck.U;
        const shift = ctx.P(0, 1.7, 0.9, ease.inOut);
        const mx = lerp(st.geo.startCx, st.geo.markCx, shift);
        st.dots.forEach((d, i) => {
          const p = ctx.P(0, 0.15 + i * 0.075, 1.2, ease.inOut);
          d.c.setAttribute('cx', lerp(d.sx, mx + d.dx, p).toFixed(2));
          d.c.setAttribute('cy', lerp(d.sy, st.geo.cy + d.dy, p).toFixed(2));
          d.c.setAttribute('r', (d.r * (0.3 + 0.7 * p)).toFixed(2));
          if (d.sw) d.c.setAttribute('stroke-width', (d.sw * (0.3 + 0.7 * p)).toFixed(2));
          d.c.setAttribute('opacity', clamp01(p * 5).toFixed(3));
        });
        const w = ctx.P(0, 2.45, 0.8, ease.out);
        st.word.style.opacity = w.toFixed(3);
        st.word.style.transform = `translateX(${((1 - w) * -36).toFixed(1)}px)`;
      },
    };
  }
  deck.fx('scene-1', logoScene(400, 7));
  deck.fx('scene-9', logoScene(280, 11));

  // ------------------------------------------------------------------ 4: one dot per 100 datasets
  const FIELD = { x0: 700, x1: 1840, y0: 170, y1: 910 };
  function gridLayout(n, cols, colMajor) {
    const rows = Math.ceil(n / cols);
    const pitch = Math.min((FIELD.x1 - FIELD.x0) / cols, (FIELD.y1 - FIELD.y0) / rows);
    const w = (cols - 1) * pitch, h = (rows - 1) * pitch;
    const ox = (FIELD.x0 + FIELD.x1) / 2 - w / 2, oy = (FIELD.y0 + FIELD.y1) / 2 - h / 2;
    const out = [];
    for (let i = 0; i < n; i++) {
      const col = colMajor ? Math.floor(i / rows) : i % cols;
      const row = colMajor ? i % rows : Math.floor(i / cols);
      out.push({ x: ox + col * pitch, y: oy + row * pitch, col, cols, r: pitch * 0.32 });
    }
    return out;
  }
  const s4 = { ok: false };
  deck.fx('scene-4', {
    init(el, U) {
      const v = (k) => U.val(el, k);
      const canvas = el.querySelector('#s4-canvas');
      canvas.dataset.hidpi = '1';
      s4.g = canvas.getContext('2d');
      s4.canvas = canvas;
      const nListed = count(v('listed')), nRead = count(v('info_read')), nSo = count(v('so_datasets'));
      const nBig = count(v('so_largest')), nLayouts = Math.round(v('so_layouts') || 0);
      const nReadable = count(v('readable')), nOther = count(v('partner_other')), nAny = count(v('partner_any'));
      s4.ok = nListed > 0;
      if (!s4.ok) return;
      const R = U.rng(42);
      s4.listed = gridLayout(nListed, 40, false);
      const order = shuffle(nListed, R);
      const hollow = new Set(order.slice(0, Math.max(0, nListed - nRead)));
      const filled = order.slice(nListed - nRead);
      const soIdx = filled.slice(0, nSo);
      const cluster = phyllo(nSo, 13, 1270, 540);
      const bigCluster = phyllo(nBig, 13, 820, 300);
      s4.listed.forEach((d, i) => {
        d.hollow = hollow.has(i); d.so = -1;
        d.d0 = 0.35 + (d.col / d.cols) * 1.0 + R() * 0.25;
        d.d1 = R() * 0.6;
      });
      soIdx.forEach((i, k) => {
        const d = s4.listed[i];
        d.so = k; d.cx = cluster[k][0]; d.cy = cluster[k][1];
        d.d2 = 0.1 + R() * 0.5; d.d3 = 0.05 + R() * 0.45;
        d.big = k < nBig;
        if (d.big) { d.bx = bigCluster[k][0]; d.by = bigCluster[k][1]; }
      });
      // specks: one per feature layout except the largest; they burst from the other so_follower dots
      const parents = soIdx.slice(nBig).map((i) => s4.listed[i]);
      const nSpecks = Math.max(0, nLayouts - 1);
      const keepOut = (x, y) => x > 735 && x < 1215 && y > 215 && y < 385;
      let pitch = 20, cand = [];
      while (pitch > 6) {
        cand = [];
        for (let y = FIELD.y0; y <= FIELD.y1; y += pitch * 0.92) {
          for (let x = FIELD.x0; x <= FIELD.x1; x += pitch) {
            const jx = x + (R() - 0.5) * pitch * 0.6, jy = y + (R() - 0.5) * pitch * 0.6;
            if (!keepOut(jx, jy)) cand.push([jx, jy]);
          }
        }
        if (cand.length >= nSpecks) break;
        pitch -= 1;
      }
      const pick = shuffle(cand.length, R).slice(0, nSpecks);
      s4.specks = pick.map((ci, j) => ({ tx: cand[ci][0], ty: cand[ci][1], p: parents.length ? parents[j % parents.length] : null, d: R() * 0.6 }));
      s4.readable = gridLayout(nReadable, 40, true);
      s4.nOther = nOther; s4.nAny = nAny;
      const tag = el.querySelector('#s4-tag-largest');
      tag.style.left = '900px'; tag.style.top = '286px';
    },
    render(ctx) {
      const { ease, lerp, clamp01, W, H } = deck.U;
      const g = s4.g;
      g.setTransform(s4.canvas.width / W, 0, 0, s4.canvas.height / H, 0, 0);
      g.clearRect(0, 0, W, H);
      if (!s4.ok) return;
      const fadeA = 1 - ctx.P(4, 0, 0.55, ease.inOut);
      if (fadeA > 0) {
        const gone = ctx.P(2, 0, 0.7, ease.inOut);
        for (const d of s4.listed) {
          const appear = ctx.P(0, d.d0, 0.6, ease.out);
          if (appear <= 0) continue;
          let x = d.x, y = d.y, a = appear * fadeA, r = d.r * (0.4 + 0.6 * appear);
          if (d.so < 0) a *= 1 - gone;
          else {
            const m = ctx.P(2, d.d2, 1.25, ease.inOut);
            x = lerp(d.x, d.cx, m); y = lerp(d.y, d.cy, m);
            if (d.big) { const m3 = ctx.P(3, 0.15, 1.1, ease.inOut); x = lerp(x, d.bx, m3); y = lerp(y, d.by, m3); }
            else a *= 1 - ctx.P(3, d.d3, 0.45, ease.inOut);
          }
          if (a <= 0.002) continue;
          const hp = d.hollow ? ctx.P(1, d.d1, 0.5, ease.inOut) : 0;
          if (hp < 1) { g.globalAlpha = a * (1 - hp); g.fillStyle = AMBER; g.beginPath(); g.arc(x, y, r, 0, 7); g.fill(); }
          if (hp > 0) { g.globalAlpha = a * hp * 0.8; g.strokeStyle = PAPER; g.lineWidth = r * 0.42; g.beginPath(); g.arc(x, y, r * 0.78, 0, 7); g.stroke(); }
        }
        g.fillStyle = PAPER;
        for (const s of s4.specks) {
          if (!s.p) continue;
          const b = ctx.P(3, s.p.d3 + s.d * 0.4, 1.0, ease.out);
          if (b <= 0) continue;
          const x = lerp(s.p.cx, s.tx, b), y = lerp(s.p.cy, s.ty, b);
          g.globalAlpha = clamp01(b * 3) * 0.72 * fadeA;
          g.beginPath(); g.arc(x, y, 2.5, 0, 7); g.fill();
        }
      }
      s4.readable.forEach((d, i) => {
        const a = ctx.P(4, 0.45 + d.col * 0.018, 0.5, ease.out);
        if (a <= 0) return;
        const r = d.r * (0.4 + 0.6 * a);
        const toAmber = i < s4.nOther ? ctx.P(5, 0.5 + d.col * 0.03, 0.35) : 0;
        const toHalf = i >= s4.nOther && i < s4.nAny ? ctx.P(5, 1.9 + (d.col - 20) * 0.02, 0.35) : 0;
        const toRing = i >= s4.nAny ? ctx.P(5, 2.4, 0.4) : 0;
        g.globalAlpha = a * 0.3 * (1 - toAmber) * (1 - toHalf) * (1 - toRing);
        g.fillStyle = PAPER; g.beginPath(); g.arc(d.x, d.y, r, 0, 7); g.fill();
        if (toAmber > 0 || toHalf > 0) {
          g.globalAlpha = a * (toAmber + 0.42 * toHalf);
          g.fillStyle = AMBER; g.beginPath(); g.arc(d.x, d.y, r, 0, 7); g.fill();
        }
        if (toRing > 0) {
          g.globalAlpha = a * toRing * 0.7; g.strokeStyle = PAPER; g.lineWidth = r * 0.42;
          g.beginPath(); g.arc(d.x, d.y, r * 0.78, 0, 7); g.stroke();
        }
      });
      g.globalAlpha = 1;
    },
  });

  // ------------------------------------------------------------------ 5: pipeline edges and data pulses
  const s5 = { edges: [] };
  deck.fx('scene-5', {
    init(el) {
      const box = (id) => { const n = el.querySelector('#' + id); return { l: n.offsetLeft, t: n.offsetTop, w: n.offsetWidth, h: n.offsetHeight }; };
      const svg = el.querySelector('#s5-svg');
      const paths = [...el.querySelectorAll('path[data-edge]')];
      // "bus": a vertical rail at x = data-bus joining every node that feeds it or hangs from it
      const busX = Number(svg.dataset.bus);
      const midY = (b) => b.t + b.h / 2;
      const busEnds = paths.filter((p) => p.dataset.edge.includes('bus ') || p.dataset.edge.includes(' bus'))
        .map((p) => midY(box(p.dataset.edge.split(' ').find((id) => id !== 'bus'))));
      paths.forEach((p, k) => {
        const ends = p.dataset.edge.split(' ');
        let d;
        if (ends.length === 1) d = `M${busX},${Math.min(...busEnds)} V${Math.max(...busEnds)}`;
        else if (ends[1] === 'bus') { const a = box(ends[0]); d = `M${a.l + a.w},${midY(a)} H${busX}`; }
        else if (ends[0] === 'bus') { const b = box(ends[1]); d = `M${busX},${midY(b)} H${b.l}`; }
        else {
          const [from, to] = ends.map(box);
          const ax = from.l + from.w, ay = midY(from), bx = to.l, by = midY(to);
          const dx = Math.max(36, (bx - ax) * 0.55);
          d = `M${ax},${ay} C${ax + dx},${ay} ${bx - dx},${by} ${bx},${by}`;
        }
        p.setAttribute('d', d);
        p.setAttribute('fill', 'none');
        p.setAttribute('stroke', 'rgba(246,244,239,.32)');
        p.setAttribute('stroke-width', '2.5');
        const [step, delay, dur] = p.dataset.a.split(/\s+/).map(Number);
        const pulses = [0, 1].map(() => svgEl('circle', { r: 5.5, fill: AMBER, opacity: 0 }, svg));
        s5.edges.push({ p, len: p.getTotalLength(), step, done: delay + dur, pulses, k });
      });
    },
    render(ctx) {
      for (const e of s5.edges) {
        const on = ctx.P(e.step, e.done, 0.5);
        e.pulses.forEach((c, j) => {
          if (on <= 0) { c.setAttribute('opacity', '0'); return; }
          const f = (ctx.t * 0.32 + j * 0.5 + e.k * 0.137) % 1;
          const pt = e.p.getPointAtLength(e.len * f);
          c.setAttribute('cx', pt.x.toFixed(1));
          c.setAttribute('cy', pt.y.toFixed(1));
          c.setAttribute('opacity', (on * Math.sin(Math.PI * f) * 0.95).toFixed(3));
        });
      }
    },
  });

  // ------------------------------------------------------------------ 6: the six proof cases, before and after
  const s6 = { rows: [] };
  deck.fx('scene-6', {
    init(el, U) {
      const cases = U.val(el, 'cases');
      if (!Array.isArray(cases)) return;
      const mk = (svg, kind) => cases.map((c, k) => {
        const g = svgEl('g', {}, svg);
        const x = 60 + k * 128, y = 60;
        g.dataset.x = x; g.dataset.y = y;
        if (kind === 'before') {
          svgEl('circle', { r: 40, fill: 'rgba(255,123,107,.12)', stroke: BAD, 'stroke-width': 5 }, g);
          svgEl('path', { d: 'M-13,-13 L13,13 M13,-13 L-13,13', stroke: BAD, 'stroke-width': 6, 'stroke-linecap': 'round' }, g);
        } else if (c.outcome === 'merged') {
          svgEl('circle', { r: 40, fill: OK }, g);
          svgEl('path', { d: 'M-16,1 L-5,12 L16,-11', fill: 'none', stroke: INK, 'stroke-width': 7, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }, g);
        } else {
          svgEl('circle', { r: 38, fill: 'none', stroke: AMBER, 'stroke-width': 5 }, g);
          svgEl('path', { d: 'M0,-17 L0,5', stroke: AMBER, 'stroke-width': 6, 'stroke-linecap': 'round' }, g);
          svgEl('circle', { cy: 16, r: 3.8, fill: AMBER }, g);
        }
        return g;
      });
      s6.rows = [{ step: 4, base: 1.0, gs: mk(el.querySelector('#s6-row1'), 'before') },
        { step: 5, base: 0.6, gs: mk(el.querySelector('#s6-row2'), 'after') }];
    },
    render(ctx) {
      const { ease } = deck.U;
      for (const row of s6.rows) {
        row.gs.forEach((g, k) => {
          const p = ctx.P(row.step, row.base + k * 0.18, 0.5, ease.back);
          g.setAttribute('transform', `translate(${g.dataset.x},${g.dataset.y}) scale(${Math.max(0, p).toFixed(4)})`);
          g.setAttribute('opacity', p > 0 ? '1' : '0');
        });
      }
    },
  });

  // ------------------------------------------------------------------ 7: chips go to the slot the rename map names
  deck.fx('scene-7', {
    init(el, U) {
      const rename = U.val(el, 's7_rename'), tcams = U.val(el, 's7_target_cams'), mcams = U.val(el, 's7_model_cams');
      if (!rename || !tcams || !mcams) return;
      const tkeys = Object.keys(tcams), mkeys = Object.keys(mcams);
      const slotY = (i) => 426 + 122 * i;
      el.querySelectorAll('.s7-chip').forEach((chip) => {
        const k = Number(chip.dataset.cam), slot = mkeys.indexOf(rename[tkeys[k]]);
        if (slot < 0) return;
        const n = chip.dataset.fly.split(/\s+/);
        n[4] = String(slotY(k) + 17); n[6] = String(slotY(slot) + 17);
        chip.dataset.fly = n.join(' ');
        const ok = el.querySelector(`.s7-ok[data-cam="${k}"]`);
        if (ok) ok.style.top = `${slotY(slot) + 32}px`;
      });
      const used = new Set(Object.values(rename));
      const empty = mkeys.findIndex((key) => !used.has(key));
      if (empty >= 0) {
        el.querySelector('.s7-empty').style.top = `${slotY(empty) + 32}px`;
        el.querySelector('.s7-emptyflag').style.top = `${slotY(empty) + 32}px`;
      }
    },
  });

  // ------------------------------------------------------------------ 8: batch files flow through the agent
  const s8 = { links: [] };
  deck.fx('scene-8', {
    init(el, U) {
      s8.first = U.val(el, 'first_batch');
      s8.last = U.val(el, 'last_batch');
      s8.ns = [...el.querySelectorAll('.s8-n')];
      s8.caret = el.querySelector('#s8-caret');
      const svg = el.querySelector('#s8-svg');
      const link = (x0, y0, x1, y1, step, delay) => {
        const p = svgEl('path', { d: `M${x0},${y0} L${x1},${y1}`, stroke: 'rgba(246,244,239,.3)', 'stroke-width': 2.5, 'stroke-dasharray': '6 9', fill: 'none' }, svg);
        const files = [0, 1, 2].map(() => svgEl('rect', { width: 18, height: 22, rx: 3, fill: AMBER, opacity: 0 }, svg));
        s8.links.push({ p, files, x0, y0, x1, y1, step, delay });
      };
      link(380, 378, 462, 378, 1, 0.2);
      link(1098, 378, 1142, 378, 2, 0.2);
      link(1446, 378, 1502, 378, 3, 0.2);
      for (const seg of el.querySelectorAll('.seg')) {
        const share = parseFloat(seg._v);
        if (isFinite(share)) seg.style.width = `${share}%`;
      }
    },
    render(ctx) {
      const { ease, lerp, FORMATS } = deck.U;
      if (typeof s8.first === 'number' && typeof s8.last === 'number') {
        const p = ctx.P(2, 0.3, 3.4, ease.linear);
        const n = FORMATS.pad3(Math.round(lerp(s8.first, s8.last, p)));
        for (const el of s8.ns) if (el.textContent !== n) el.textContent = n;
      }
      for (const l of s8.links) {
        const on = ctx.P(l.step, l.delay, 0.5);
        l.p.setAttribute('opacity', on.toFixed(3));
        const flow = ctx.P(2, 0, 0.4);
        l.files.forEach((r, j) => {
          const f = (ctx.t * 0.55 + j / 3) % 1;
          r.setAttribute('x', (lerp(l.x0, l.x1, f) - 9).toFixed(1));
          r.setAttribute('y', (l.y0 - 11).toFixed(1));
          r.setAttribute('opacity', (on * flow * Math.sin(Math.PI * f)).toFixed(3));
        });
      }
      const fav = ctx.since(6);
      s8.caret.style.opacity = fav > 1.2 && Math.floor((fav - 1.2) * 1.7) % 2 === 1 ? '0' : '1';
    },
  });
})();
