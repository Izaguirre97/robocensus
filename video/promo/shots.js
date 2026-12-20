/* RoboCensus · promo: shot-specific drawing, registered with promo.fx(shotId, { init(el, U), render(ctx) }).
 * init runs once, after the data is bound and the fonts are loaded, with every shot laid out (boxes measurable);
 * render runs every frame and must be a pure function of ctx (shot time t), so render-promo.js can seek to any frame.
 * Positions come from the laid-out boxes, so the same code serves 16x9, 1x1 and 9x16. Nothing here types a number,
 * a color or a font: the logo dots take the classes mk-dot / mk-ring, colored in promo.css.
 */
(function () {
  'use strict';
  const promo = window.promo;
  const NS = 'http://www.w3.org/2000/svg';

  function svgEl(tag, attrs, parent) {
    const el = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
    if (parent) parent.appendChild(el);
    return el;
  }

  // ------------------------------------------------------------------ reveal: grid dots fly in and form the mark
  // Studio mark geometry (brand/mark-studio.svg: pitch 10, dot r 3.35, ring r 2.75 with stroke 1.15), scaled to a mark
  // 171.6 wide: pitch 64.27, dot r 21.53, ring r 17.67 with stroke 7.39.
  const MARK = { pitch: 64.27, r: 21.53, ring: 17.67, sw: 7.39, width: 171.6 };
  const rv = { dots: [] };
  promo.fx('reveal', {
    init(el, U) {
      const svg = el.querySelector('.fly-layer');
      svg.setAttribute('viewBox', `0 0 ${U.W} ${U.H}`);
      const b = U.box(el.querySelector('.mark-slot'));
      const k = b.w / MARK.width;
      const pitch = U.pitch();
      const cols = Math.floor(U.W / pitch), rows = Math.floor(U.H / pitch);
      const R = U.rng(7);
      for (let i = 0; i < 9; i++) {
        const col = i % 3, row = Math.floor(i / 3), hollow = col + row === 2;
        let sx, sy;
        do { // start on a grid dot, away from the mark: the dots come in from the field
          sx = pitch / 2 + Math.floor(R() * cols) * pitch;
          sy = pitch / 2 + Math.floor(R() * rows) * pitch;
        } while (Math.abs(sx - b.cx) < U.W * 0.2 && Math.abs(sy - b.cy) < U.H * 0.2);
        const c = svgEl('circle', { class: hollow ? 'mk-ring' : 'mk-dot' }, svg); // colors: --mark-ring, --mark-dot
        rv.dots.push({ c, hollow, sx, sy, tx: b.cx + (col - 1) * MARK.pitch * k, ty: b.cy + (row - 1) * MARK.pitch * k,
          r: (hollow ? MARK.ring : MARK.r) * k, sw: MARK.sw * k });
      }
      rv.lift = -0.1 * U.H;
    },
    render(ctx) {
      const { lerp, ease, clamp01, bezier } = promo.U;
      rv.dots.forEach((d, i) => {
        const light = ctx.P(0.2 + i * 0.035, 0.35, ease.out);
        const fly = ctx.P(0.5 + i * 0.055, 1.0, ease.inOut);
        const [x, y] = bezier(d.sx, d.sy, d.tx, d.ty, rv.lift, fly);
        const r = lerp(lerp(1.8, d.r * 0.35, light), d.r, fly);
        d.c.setAttribute('cx', x.toFixed(2));
        d.c.setAttribute('cy', y.toFixed(2));
        d.c.setAttribute('r', r.toFixed(2));
        if (d.hollow) d.c.setAttribute('stroke-width', (d.sw * clamp01(r / d.r)).toFixed(2));
        d.c.setAttribute('opacity', clamp01(light * 4).toFixed(3));
      });
    },
  });

  // ------------------------------------------------------------------ hook-tune: the wrist image goes to the wrong slot
  // An illustration of lerobot#5118: the image heads for its slot, then lands in the empty first slot.
  const tu = {};
  promo.fx('hook-tune', {
    init(el, U) {
      tu.chip = el.querySelector('.pchip');
      const tile = U.box(el.querySelector('.ds .tile'));
      const cw = tu.chip.offsetWidth, ch = tu.chip.offsetHeight;
      const inSlot = (slot) => { const s = U.box(slot); return [s.x + s.w - cw - 0.22 * ch, s.cy - ch / 2]; };
      tu.a = [tile.cx - cw / 2, tile.cy - ch / 2];
      tu.b = inSlot(el.querySelector('.pslot[data-slot="1"]'));
      tu.c = inSlot(el.querySelector('.pslot[data-slot="0"]'));
      tu.lift = -0.6 * ch;
    },
    render(ctx) {
      const { ease, bezier } = promo.U;
      if (!tu.chip) return;
      const go = ctx.P(1.1, 0.8, ease.inOut);
      const shift = ctx.P(2.1, 0.55, ease.inOut);
      let [x, y] = bezier(tu.a[0], tu.a[1], tu.b[0], tu.b[1], tu.lift, go);
      if (shift > 0) [x, y] = bezier(tu.b[0], tu.b[1], tu.c[0], tu.c[1], tu.lift, shift);
      tu.chip.style.transform = `translate(${x.toFixed(2)}px, ${y.toFixed(2)}px)`;
      tu.chip.style.opacity = ctx.P(0.95, 0.25).toFixed(3);
    },
  });

  // ------------------------------------------------------------------ fix: one dot per proof case, before and after
  // Built from data/fix-proof.json (cases[].attempts[step=merge_before_fix].outcome and cases[].outcome) before the
  // engine collects animations, so each dot pops in with its own data-a.
  function caseDot(kind, spec) {
    const d = document.createElement('span');
    d.className = `cd ${kind}`;
    d.dataset.a = spec;
    const svg = svgEl('svg', { viewBox: '-50 -50 100 100', 'aria-hidden': 'true' }, d);
    if (kind === 'rej') svgEl('path', { d: 'M-15,-15 L15,15 M15,-15 L-15,15' }, svg);
    else if (kind === 'ok') svgEl('path', { d: 'M-19,1 L-6,14 L19,-13' }, svg);
    else { svgEl('path', { d: 'M0,-21 L0,5' }, svg); svgEl('circle', { cy: 19, r: 4.5 }, svg); }
    return d;
  }
  promo.fx('fix', {
    init(el, U) {
      const cases = U.val(el, 'cases');
      if (!Array.isArray(cases)) return;
      const before = el.querySelector('.cases[data-row="before"]');
      const after = el.querySelector('.cases[data-row="after"]');
      const b0 = Number(before.dataset.base), a0 = Number(after.dataset.base);
      cases.forEach((c, k) => {
        const pre = (c.attempts || []).find((a) => a.step === 'merge_before_fix');
        before.appendChild(caseDot(pre && pre.outcome === 'rejected' ? 'rej' : 'unk', `${(b0 + k * 0.08).toFixed(2)} .4 pop`));
        after.appendChild(caseDot(c.outcome === 'merged' ? 'ok' : 'warn', `${(a0 + k * 0.11).toFixed(2)} .4 pop`));
      });
    },
  });
})();
