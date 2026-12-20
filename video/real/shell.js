/* RoboCensus video v4 · the Studio shell around every real shot: atmosphere, film grain (fixed seed), chapter rail,
   progress bar, headline, source caption. Deterministic: the same t always draws the same frame.
   Shell.setup({ chapters, chapter, headline, amber, source, start, total }) then Shell.progress(t) per frame. */
(function () {
  'use strict';
  let opts = null;

  function grain(el, seed) {
    const svg = `<svg xmlns='http://www.w3.org/2000/svg' width='256' height='256'><filter id='n' x='0' y='0'><feTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='3' seed='${seed}' stitchTiles='stitch'/><feColorMatrix type='saturate' values='0'/></filter><rect width='256' height='256' filter='url(#n)'/></svg>`;
    el.style.backgroundImage = `url("data:image/svg+xml,${encodeURIComponent(svg)}")`;
    el.style.backgroundSize = '256px 256px';
  }

  function el(tag, attrs, parent) {
    const n = document.createElement(tag);
    Object.assign(n, attrs || {});
    (parent || document.body).append(n);
    return n;
  }

  // The headline is plain text; `amber` (optional) is a substring of it drawn with the amber gradient.
  function headline(h, text, amber) {
    h.textContent = '';
    const i = amber ? text.indexOf(amber) : -1;
    if (i < 0) { h.textContent = text; return; }
    h.append(document.createTextNode(text.slice(0, i)));
    el('span', { className: 'amber', textContent: amber }, h);
    h.append(document.createTextNode(text.slice(i + amber.length)));
  }

  async function setup(o) {
    opts = o;
    await Promise.all([
      document.fonts.load('600 84px "Inter Display"'), document.fonts.load('600 44px "Inter Display"'),
      document.fonts.load('400 34px Inter'), document.fonts.load('500 17px "JetBrains Mono"'),
      document.fonts.load('400 20px "JetBrains Mono"'), document.fonts.load('700 20px "JetBrains Mono"'),
    ]);
    const atmos = el('div', { className: 'atmos' });
    atmos.innerHTML = '<div class="hairgrid"></div>'
      + '<div class="glow-amber" style="left:300px;top:520px;width:1300px;height:900px;opacity:.5"></div>'
      + '<div class="glow-cool" style="left:1100px;top:-300px;width:1100px;height:800px"></div>'
      + '<div class="glow-cool" style="left:-500px;top:-200px;width:1000px;height:700px;opacity:.5"></div>'
      + '<div class="vignette"></div>';
    document.body.prepend(atmos);
    const rail = el('div', { id: 'rail' });
    Object.entries(o.chapters).forEach(([num, name], i) => {
      if (i) el('i', { className: 'dot' }, rail);
      const c = el('span', { className: 'ch' + (num === o.chapter ? ' on' : '') }, rail);
      el('b', { textContent: num }, c);
      c.append(document.createTextNode(name));
    });
    el('div', { id: 'progress' }).append(document.createElement('i'));
    const src = el('div', { id: 'source' });
    src.innerHTML = o.source;
    const h = el('h1', { id: 'headline' });
    headline(h, o.headline, o.amber);
    // a long headline shrinks to the stage width (1728 px) instead of running off the right edge
    const wide = h.scrollWidth / h.clientWidth;
    if (wide > 1) h.style.fontSize = Math.floor(parseFloat(getComputedStyle(h).fontSize) / wide) + 'px';
    grain(el('div', { className: 'grain' }), 7);
    progress(0);
  }

  // t: seconds into this shot. The bar shows the position in the whole video.
  function progress(t) {
    const p = Math.max(0, Math.min(1, (opts.start + t) / opts.total));
    document.querySelector('#progress i').style.width = (p * 100).toFixed(3) + '%';
  }

  const ease = (u) => (u <= 0 ? 0 : u >= 1 ? 1 : u * u * u * (u * (u * 6 - 15) + 10));   // smootherstep
  const ramp = (t, a, d) => ease((t - a) / d);

  window.Shell = { setup, progress, ease, ramp, el };
})();
