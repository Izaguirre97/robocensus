/* RoboCensus social kit: fill every number from the committed data files, then draw the dot fields.
 *
 * render.js loads the files named in sources.json and hands them over as window.SOCIAL_DATA before the
 * page runs. Opened by hand in a browser (no SOCIAL_DATA), the page keeps the sample text typed in the HTML.
 *
 *   data-src="hub"                    source name (sources.json); inherited from the nearest ancestor
 *   data-path="totals.listed"         dotted path; digits index lists
 *   data-format="int|pct|date|host|head|raw"
 *   data-optional="link coming"       text to show when the value is null (links not live yet)
 *
 * <svg class="field" data-kind="merge" data-path-total=… data-path-any=… data-path-other=…>: one dot per
 * data-unit datasets lerobot can read, filled column by column: amber = a merge partner from another owner,
 * dim amber = partners from the same owner only, ring = no partner. tests/test_social_kit.py mirrors this.
 *
 * [data-glyph]: the RoboCensus mark of the Studio look (brand/mark-studio.svg, with gradient dots and fine rings),
 * drawn inline so the page needs no image; data-glyph="240" sets its size in px, empty fills the box.
 */
(function () {
  'use strict';
  var DATA = window.SOCIAL_DATA;
  var status = { missing: [], bound: 0, done: false };
  window.SOCIAL_STATUS = status;

  function lookup(obj, path) {
    return path.split('.').reduce(function (cur, key) {
      if (cur === null || cur === undefined) return undefined;
      if (Array.isArray(cur)) return /^\d+$/.test(key) ? cur[Number(key)] : undefined;
      return typeof cur === 'object' ? cur[key] : undefined;
    }, obj);
  }

  var FORMATS = {
    raw: function (v) { return String(v); },
    int: function (v) { return Number(v).toLocaleString('en-US'); },
    pct: function (v) { return Number(v).toFixed(1) + '\u00a0%'; },
    date: function (v) { return String(v).slice(0, 10); },
    host: function (v) { return String(v).replace(/^https?:\/\//, '').replace(/\/+$/, ''); },
    head: function (v) { return String(v).split(' (')[0]; }
  };

  function sourceOf(el) {
    var holder = el.closest('[data-src]');
    return holder ? holder.dataset.src : null;
  }

  function value(el, attr) {
    var src = sourceOf(el);
    var path = el.getAttribute(attr);
    var v = DATA && src ? lookup(DATA[src], path) : undefined;
    return { src: src, path: path, v: v };
  }

  function bind(el) {
    var r = value(el, 'data-path');
    var fmt = FORMATS[el.dataset.format || 'raw'];
    if (!fmt) { status.missing.push(r.src + ':' + r.path + ' (unknown format)'); return; }
    if (r.v === null || r.v === undefined) {
      if (el.hasAttribute('data-optional')) { el.textContent = el.dataset.optional; return; }
      status.missing.push(r.src + ':' + r.path);
      return;
    }
    el.textContent = fmt(r.v);
    status.bound += 1;
  }

  var NS = 'http://www.w3.org/2000/svg';
  var DIM_AMBER = '#85561F';
  var uid = 0;

  // gradient fills of the Studio mark: amber dot (radial) and light ring (vertical)
  function defs(id) {
    return '<defs><radialGradient id="' + id + 'a" cx="0.38" cy="0.3" r="0.75"><stop offset="0" stop-color="#FFD597"/>' +
      '<stop offset="0.55" stop-color="#F5A63C"/><stop offset="1" stop-color="#CF6F1E"/></radialGradient>' +
      '<linearGradient id="' + id + 'r" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#FFFFFF"/>' +
      '<stop offset="1" stop-color="#A9AEB8"/></linearGradient></defs>';
  }

  // census grid 3x3: amber dots, rings on the anti-diagonal (same geometry as brand/mark-studio.svg)
  function glyph(el) {
    var id = 'g' + (++uid), c = [5, 15, 25], dots = '';
    for (var r = 0; r < 3; r++) {
      for (var k = 0; k < 3; k++) {
        dots += (k + r === 2)
          ? '<circle cx="' + c[k] + '" cy="' + c[r] + '" r="2.75" fill="none" stroke="url(#' + id + 'r)" stroke-width="1.15"/>'
          : '<circle cx="' + c[k] + '" cy="' + c[r] + '" r="3.35" fill="url(#' + id + 'a)"/>';
      }
    }
    var size = el.dataset.glyph ? ' width="' + el.dataset.glyph + '" height="' + el.dataset.glyph + '"' : '';
    el.innerHTML = '<svg viewBox="0 0 30 30"' + size + ' aria-hidden="true">' + defs(id) + dots + '</svg>';
  }

  function field(svg) {
    var counts = {};
    ['total', 'any', 'other'].forEach(function (k) {
      var r = value(svg, 'data-path-' + k);
      if (typeof r.v !== 'number') status.missing.push(r.src + ':' + r.path);
      counts[k] = r.v;
    });
    if (status.missing.length) return;
    var unit = Number(svg.dataset.unit);
    var other = Math.round(counts.other / unit);
    var same = Math.round((counts.any - counts.other) / unit);
    var none = Math.round((counts.total - counts.any) / unit);
    var n = other + same + none;
    var rows = Number(svg.dataset.rows), p = Number(svg.dataset.pitch), rad = Number(svg.dataset.r);
    var cols = Math.ceil(n / rows), sw = rad * 2 * 0.2, id = 'f' + (++uid);
    svg.setAttribute('width', (cols - 1) * p + 2 * rad);
    svg.setAttribute('height', (rows - 1) * p + 2 * rad);
    svg.innerHTML = defs(id);
    for (var i = 0; i < n; i++) {
      var c = document.createElementNS(NS, 'circle');
      c.setAttribute('cx', rad + Math.floor(i / rows) * p);
      c.setAttribute('cy', rad + (i % rows) * p);
      if (i < other + same) {
        c.setAttribute('r', rad);
        c.setAttribute('fill', i < other ? 'url(#' + id + 'a)' : DIM_AMBER);
      } else {
        c.setAttribute('r', rad - sw / 2);
        c.setAttribute('fill', 'none');
        c.setAttribute('stroke', 'url(#' + id + 'r)');
        c.setAttribute('stroke-width', sw);
      }
      svg.appendChild(c);
    }
    status.dots = (status.dots || 0) + n;
    (status.fields = status.fields || []).push([other, same, none]);
  }

  Array.prototype.forEach.call(document.querySelectorAll('[data-glyph]'), glyph);
  if (DATA) {
    Array.prototype.forEach.call(document.querySelectorAll('[data-path]'), bind);
    Array.prototype.forEach.call(document.querySelectorAll('svg.field'), field);
  }
  status.done = true;
})();
