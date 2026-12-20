/* RoboCensus explorer: vanilla JS, no build step. Reads brand.json and data/census.min.json.
 * All untrusted text is written with textContent; the page never parses data as HTML.
 * Shares its helpers with views.js, robots.js and models.js through window.RoboCensus. */
(function () {
  "use strict";

  var NM = "not measured yet";
  var PAGE = 100;
  var HF = "https://huggingface.co/datasets/";
  var SVG_NS = "http://www.w3.org/2000/svg";
  var MAX_DOTS = 4000;
  var data = null;
  var shown = PAGE;

  function $(id) { return document.getElementById(id); }

  function el(tag, attrs, children) {
    var node = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (k) {
      if (k === "text") { node.textContent = attrs[k]; } else if (k === "cls") { node.className = attrs[k]; } else { node.setAttribute(k, attrs[k]); }
    });
    (children || []).forEach(function (c) { if (c) { node.appendChild(typeof c === "string" ? document.createTextNode(c) : c); } });
    return node;
  }

  function clear(node) { while (node.firstChild) { node.removeChild(node.firstChild); } }
  function isNum(v) { return typeof v === "number" && isFinite(v); }
  function fmtInt(v) { return isNum(v) ? Math.round(v).toLocaleString("en-US") : NM; }
  function fmtPct(v, digits) { return isNum(v) ? (v * 100).toFixed(digits === undefined ? 1 : digits) + " %" : NM; }

  /* ---------- shared with the other views ---------- */
  var api = window.RoboCensus = window.RoboCensus || {};
  var censusDone = null;
  api.census = new Promise(function (resolve) { censusDone = resolve; });  /* resolves after boot */
  api.NM = NM;
  api.HF = HF;
  api.$ = $;
  api.el = el;
  api.clear = clear;
  api.isNum = isNum;
  api.fmtInt = fmtInt;
  api.getJSON = function (url) { return getJSON(url); };
  /* A link into the source repository (brand.json repo_url), or null when the URL or the path is not plain. */
  api.repoLink = function (path, anchor) {
    var repo = api.brand && api.brand.repo_url;
    if (typeof repo !== "string" || !/^https:\/\/github\.com\/[\w.-]+\/[\w.-]+$/.test(repo)) { return null; }
    if (path && !/^[\w.-]+(\/[\w.-]+)*$/.test(path)) { return null; }
    return repo + (path ? "/blob/main/" + path : "") + (anchor ? "#" + anchor : "");
  };
  /* Show one census dataset in the Datasets view (filters cleared, search = its repo id). */
  api.showDataset = function (id) {
    $("filters").reset();
    $("search").value = id;
    shown = PAGE;
    render();
  };

  /* ---------- brand ---------- */
  function applyBrand(brand) {
    if (!brand) { return; }
    api.brand = brand;
    var root = document.documentElement.style;
    var c = brand.colors || {};
    Object.keys(c).forEach(function (k) { root.setProperty("--" + k.replace(/_/g, "-"), c[k]); });
    if (brand.fonts) {
      ["display", "sans", "mono"].forEach(function (k) { if (brand.fonts[k]) { root.setProperty("--" + k, brand.fonts[k]); } });
    }
    document.querySelectorAll("[data-brand]").forEach(function (node) {
      var v = brand[node.getAttribute("data-brand")];
      if (typeof v === "string") { node.textContent = v; }
    });
    if (brand.name && brand.tagline) { document.title = brand.name + " · " + brand.tagline.replace(/\.$/, ""); }
    var pillars = $("pillars");
    clear(pillars);
    (brand.pillars || []).forEach(function (p) { pillars.appendChild(el("li", { text: p })); });
    var repo = $("repo-link");
    if (repo && typeof brand.repo_url === "string" && /^https:\/\/github\.com\/[\w.-]+\/[\w.-]+$/.test(brand.repo_url)) {
      repo.href = brand.repo_url;
      repo.textContent = brand.repo_url.replace(/^https:\/\//, "");
      repo.parentNode.hidden = false;
    }
  }

  /* ---------- hero dot grid: one dot per dataset ---------- */
  function dotState(r) {
    if (!r.loads || r.status === "uninformative") { return "off"; }
    if (r.status === "usable" || r.status === "multi") { return "on"; }
    return "none";
  }

  function renderDots(rows) {
    var host = $("dotgrid");
    clear(host);
    var list = rows.slice(0, MAX_DOTS);
    var n = Math.max(list.length, 1);
    var cols = Math.ceil(Math.sqrt(n * 4 / 3));
    var lines = Math.ceil(n / cols);
    var svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("viewBox", "0 0 " + cols + " " + Math.max(lines, cols * 3 / 4));
    svg.setAttribute("preserveAspectRatio", "xMidYMid meet");
    svg.setAttribute("aria-hidden", "true");
    var order = { on: 0, none: 1, off: 2 };
    list = list.slice().sort(function (a, b) { return order[dotState(a)] - order[dotState(b)]; });
    list.forEach(function (r, i) {
      var s = dotState(r);
      var c = document.createElementNS(SVG_NS, "circle");
      c.setAttribute("cx", String((i % cols) + 0.5));
      c.setAttribute("cy", String(Math.floor(i / cols) + 0.5));
      c.setAttribute("r", s === "off" ? "0.3" : "0.36");
      if (s === "on") { c.setAttribute("fill", "var(--amber)"); }
      else if (s === "off") { c.setAttribute("fill", "none"); c.setAttribute("stroke", "var(--paper)"); c.setAttribute("stroke-width", "0.09"); }
      else { c.setAttribute("fill", "var(--dot-none)"); }
      svg.appendChild(c);
    });
    host.appendChild(svg);
    var counts = { on: 0, off: 0, none: 0 };
    rows.forEach(function (r) { counts[dotState(r)] += 1; });
    host.setAttribute("aria-label", "One dot per indexed dataset: " + counts.on + " load with a usable task, " +
      counts.off + " flagged, " + counts.none + " not labelled yet" +
      (rows.length > MAX_DOTS ? " (first " + MAX_DOTS + " drawn)" : "") + ".");
  }

  /* ---------- headline ---------- */
  function renderHeadline(items) {
    var dl = $("headline");
    clear(dl);
    (items || []).forEach(function (h) {
      var has = isNum(h.value);
      var value = has ? (h.unit === "%" ? h.value.toFixed(1) + " %" : fmtInt(h.value)) : NM;
      var dt = el("dt", { text: h.label });
      if (h.scope) { dt.appendChild(el("span", { cls: "h-scope mono", text: h.scope + (h.source ? " · " + h.source : "") })); }
      dl.appendChild(el("div", {}, [el("dd", { cls: has ? "" : "nm", text: value }), dt]));
    });
  }

  /* ---------- scope: what the hero, the search and the partner lookup cover ---------- */
  function hubScope(hub) { return hub.complete ? "Hub-wide" : "Hub scan so far (partial)"; }

  function listedTotal() {
    if (data.hub && isNum(data.hub.listed)) { return data.hub.listed; }
    var listing = data.state && data.state.listing;
    return listing && isNum(listing.listed) ? listing.listed : null;
  }

  function cliScope() {
    var hub = data && data.hub;
    if (!hub || !isNum(hub.listed)) { return "On the command line, robocensus partners <repo_id> reads any public LeRobot dataset from the Hub."; }
    return "On the command line, robocensus partners <repo_id> searches the " +
      (hub.complete ? "Hub-wide scan of all " : "Hub scan so far of ") + fmtInt(hub.listed) + " listed datasets.";
  }

  function renderScope() {
    var listed = listedTotal();
    var n = data.datasets.length;
    $("explore-scope").textContent = "This view searches the labeled slice: " + fmtInt(n) +
      (listed === null ? " datasets" : " of the " + fmtInt(listed) + " LeRobot datasets listed on the Hub") +
      " (a stratified sample). Search, filters and the merge-partner lookup cover these " + fmtInt(n) + " only. " + cliScope();
    $("partners-scope").textContent = "Paste a repo id from the labeled slice (" + fmtInt(n) + " datasets).";
  }

  function renderHeroStat(hub) {
    var p = $("hero-stat");
    var wp = hub && hub.with_partner;
    var wo = hub && hub.with_partner_other_owner;
    if (!wp || !isNum(wp.pct) || !isNum(wp.n) || !isNum(wp.of)) { p.hidden = true; return; }
    var other = wo && isNum(wo.pct) && isNum(wo.n);
    var lead = other ? wo : wp;
    clear(p);
    p.appendChild(el("strong", { cls: "hero-num mono", text: lead.pct.toFixed(1) + " %" }));
    p.appendChild(el("span", { text: hubScope(hub) + ": " + fmtInt(lead.n) + " of the " + fmtInt(wp.of) +
      " LeRobot datasets that lerobot 0.7.1 can read have a merge partner (same robot type, fps and features)" +
      (other ? " from another owner; " + wp.pct.toFixed(1) + " % counting the same owner's own uploads." : ".") }));
    p.appendChild(el("span", { cls: "hero-src mono", text: "Source: " + hub.source + (hub.generated ? " (" + hub.generated + ")" : "") }));
    p.hidden = false;
  }

  /* ---------- filters ---------- */
  function fillSelect(id, facet, labeller) {
    var sel = $(id);
    Object.keys(facet || {}).forEach(function (k) {
      sel.appendChild(el("option", { value: k, text: (labeller ? labeller(k) : k) + " (" + facet[k] + ")" }));
    });
  }

  function skillLabel(k) { return k.replace(/_/g, " "); }

  function readFilters() {
    return {
      q: $("search").value.trim().toLowerCase(),
      robot: $("f-robot").value,
      skill: $("f-skill").value,
      cams: $("f-cams").value,
      license: $("f-license").value,
      minEps: parseInt($("f-min-eps").value, 10) || 0,
      usable: $("f-usable").checked,
      loads: $("f-loads").checked
    };
  }

  function matches(r, f) {
    if (f.robot && r.robot !== f.robot) { return false; }
    if (f.skill && r.skill !== f.skill) { return false; }
    if (f.license && r.license !== f.license) { return false; }
    if (f.cams === "wrist" && !r.wrist) { return false; }
    if (f.cams === "scene" && !r.scene) { return false; }
    if (f.cams === "both" && !(r.wrist && r.scene)) { return false; }
    if (f.usable && r.status !== "usable") { return false; }
    if (f.loads && !r.loads) { return false; }
    if (f.minEps && !(isNum(r.episodes) && r.episodes >= f.minEps)) { return false; }
    if (f.q) {
      var hay = [r.id, r.robot, r.skill, r.task, r.orig, r.license,
        r.wrist ? "wrist camera" : "", r.scene ? "scene camera" : ""].join(" ").toLowerCase();
      var terms = f.q.split(/\s+/);
      for (var i = 0; i < terms.length; i += 1) { if (hay.indexOf(terms[i]) < 0) { return false; } }
    }
    return true;
  }

  function badge(text, kind) { return el("span", { cls: "badge " + kind, text: text }); }

  function row(r) {
    var meta = [r.robot || "robot not declared", isNum(r.episodes) ? fmtInt(r.episodes) + " episodes" : null,
      r.n_cams ? r.n_cams + (r.n_cams === 1 ? " camera" : " cameras") : null,
      r.license ? "license: " + r.license + " (declared)" : "no declared license"].filter(Boolean).join(" · ");
    var task;
    if (r.status === "uninformative") {
      task = el("p", { cls: "r-task" }, [el("q", { text: r.orig || "" }), " → flagged uninformative"]);
    } else if (r.task) {
      task = el("p", { cls: "r-task" }, [el("q", { text: r.task }), r.skill ? " · " + skillLabel(r.skill) : ""]);
    } else {
      task = el("p", { cls: "r-task muted", text: r.loads ? "task not labelled yet" : "metadata does not load" });
    }
    var badges = el("div", { cls: "badges" }, [
      r.loads ? badge("loads ✓", "ok") : badge("loads ✗", "bad"),
      r.status === "usable" ? badge("task usable", "hot") : r.status === "multi" ? badge("several tasks", "plain") :
        r.status === "uninformative" ? badge("task uninformative", "bad") : null,
      r.wrist ? badge("wrist cam", "plain") : null,
      r.scene ? badge("scene cam", "plain") : null,
      r.stats ? null : badge("no stats", "plain"),
      r.rejected ? badge(r.rejected + " field" + (r.rejected > 1 ? "s" : "") + " rejected", "plain") : null
    ]);
    return el("li", {}, [
      el("div", {}, [el("a", { cls: "r-id", href: HF + encodeURI(r.id), rel: "noopener", text: r.id }),
        el("div", { cls: "r-meta", text: meta }),
        r.mk ? el("a", { cls: "r-partners", href: "?p=" + encodeURIComponent(r.id) + "#partners-title",
          text: "merge partners →" }) : null]),
      task,
      badges
    ]);
  }

  var lastRender = null;  /* filters + page size of the list on screen */

  function render() {
    if (!data) { return; }
    var f = readFilters();
    /* Same filters, same page: keep the list. Rebuilding it between mousedown and mouseup would eat the click. */
    var key = JSON.stringify(f) + "|" + shown;
    if (key === lastRender) { return; }
    lastRender = key;
    var hits = data.datasets.filter(function (r) { return matches(r, f); });
    for (var i = 1; i < hits.length; i += 1) {  /* a search for an exact repo id lists that dataset first */
      if (hits[i].id.toLowerCase() === f.q) { hits.unshift(hits.splice(i, 1)[0]); break; }
    }
    var list = $("results");
    clear(list);
    var frag = document.createDocumentFragment();
    hits.slice(0, shown).forEach(function (r) { frag.appendChild(row(r)); });
    list.appendChild(frag);
    $("result-count").textContent = fmtInt(hits.length) + " of " + fmtInt(data.datasets.length) +
      " datasets in the labeled slice match";
    var more = $("more");
    more.hidden = hits.length <= shown;
    more.textContent = "Show more (" + fmtInt(Math.max(hits.length - shown, 0)) + " left)";
    writeUrl(f);
  }

  var URL_KEYS = { q: "search", robot: "f-robot", skill: "f-skill", cams: "f-cams", license: "f-license", eps: "f-min-eps" };

  function writeUrl(f) {
    var p = new URLSearchParams();
    if (f.q) { p.set("q", f.q); }
    ["robot", "skill", "cams", "license"].forEach(function (k) { if (f[k]) { p.set(k, f[k]); } });
    if (f.minEps) { p.set("eps", String(f.minEps)); }
    if (f.usable) { p.set("usable", "1"); }
    if (f.loads) { p.set("loads", "1"); }
    var keep = new URLSearchParams(location.search).get("p");
    if (keep) { p.set("p", keep); }
    var qs = p.toString();
    history.replaceState(null, "", qs ? "?" + qs + location.hash : location.pathname + location.hash);
  }

  function readUrl() {
    var p = new URLSearchParams(location.search);
    Object.keys(URL_KEYS).forEach(function (k) { if (p.has(k)) { $(URL_KEYS[k]).value = p.get(k); } });
    $("f-usable").checked = p.get("usable") === "1";
    $("f-loads").checked = p.get("loads") === "1";
  }

  /* ---------- merge partners (same rule as `robocensus partners`) ---------- */
  var LEROBOT = "0.7.1";
  var CONVERT = "python -m lerobot.scripts.convert_dataset_v21_to_v30 --repo-id=";
  var byId = null;

  function isV3(r) { return typeof r.cv === "string" && r.cv.indexOf("v3") === 0; }

  function mergeCheckSentence() {
    var mp = data && data.trust ? data.trust.merge_parity : null;
    var how = mp && isNum(mp.pairs_checked) ? "checked on " + fmtInt(mp.pairs_agree) + " of " + fmtInt(mp.pairs_checked) + " pairs"
      : "not measured";
    return "lerobot " + LEROBOT + "'s merge check would accept this group (same merge key; key parity with lerobot " + how + ").";
  }

  function samePlace(r, t) {
    return r.id !== t.id && r.loads && r.mk === t.mk && r.robot === t.robot && r.fps === t.fps && REPO_ID.test(r.id);
  }

  function byDownloads(a, b) {
    var da = isNum(a.downloads) ? a.downloads : -1;
    var db = isNum(b.downloads) ? b.downloads : -1;
    return db - da || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);
  }

  var REPO_ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}\/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$/;

  function cleanId(text) {
    return text.trim().replace(/^https?:\/\/huggingface\.co\/datasets\//, "").replace(/[/?#]+$/, "");
  }

  var EVAL_TOKEN = /^(evals?\d*|evaluations?\d*|rollouts?\d*)$/;
  function looksEval(id) {  /* same rule as `robocensus mix`: an eval/rollout token in the repo name */
    return id.split("/").pop().toLowerCase().split(/[^a-z0-9]+/).some(function (t) { return EVAL_TOKEN.test(t); });
  }

  function setPartnerUrl(id) {
    var p = new URLSearchParams(location.search);
    if (id) { p.set("p", id); } else { p.delete("p"); }
    var qs = p.toString();
    history.replaceState(null, "", (qs ? "?" + qs : location.pathname) + "#partners-title");
  }

  function partnerItem(r, note) {
    var meta = [isNum(r.episodes) ? fmtInt(r.episodes) + " episodes" : null,
      isNum(r.downloads) ? fmtInt(r.downloads) + " downloads" : null, note].filter(Boolean).join(" · ");
    return el("li", {}, [el("a", { cls: "r-id", href: HF + encodeURI(r.id), rel: "noopener", text: r.id }),
      el("span", { cls: "r-meta", text: meta })]);
  }

  /* Byte-identical copies (robocensus dupes, `twins`): keep the target and the first-ranked copy; map the rest
     to the copy they repeat. Same rule as `robocensus partners`. */
  function identicalCopies(t, hits) {
    var kept = {};
    var copyOf = {};
    kept[t.id.toLowerCase()] = t.id;
    hits.forEach(function (r) {
      var twin = (r.twins || []).map(function (x) { return kept[x.toLowerCase()]; }).filter(Boolean)[0];
      if (twin) { copyOf[r.id] = twin; } else if (!looksEval(r.id)) { kept[r.id.toLowerCase()] = r.id; }
    });
    return copyOf;
  }

  function findPartners(raw) {
    var status = $("partners-status");
    var list = $("partners-list");
    clear(list);
    if (!data) { status.textContent = "Data not loaded yet."; return; }
    if (!byId) { byId = {}; data.datasets.forEach(function (r) { byId[r.id.toLowerCase()] = r; }); }
    var id = cleanId(raw);
    var t = byId[id.toLowerCase()];  /* Hub repo ids are case-insensitive */
    if (!id) { status.textContent = "Type a repo id such as owner/name."; return; }
    if (!REPO_ID.test(id)) { status.textContent = "Not a repo id: use owner/name (letters, digits, '.', '_', '-')."; return; }
    if (!t) {
      status.textContent = id + " is not in the labeled slice (" + fmtInt(data.datasets.length) +
        " datasets) that this page searches. " + cliScope() + " Run: robocensus partners " + id;
      return;
    }
    id = t.id;
    setPartnerUrl(id);
    if (!t.loads || !t.mk) { status.textContent = id + ": metadata does not load, so it has no merge key."; return; }
    var hits = data.datasets.filter(function (r) { return samePlace(r, t) && isV3(r); }).sort(byDownloads);
    var old = data.datasets.filter(function (r) { return samePlace(r, t) && !isV3(r); }).sort(byDownloads);
    var copyOf = identicalCopies(t, hits);
    var nCopies = Object.keys(copyOf).length;
    var parts = [fmtInt(hits.length) + (hits.length === 1 ? " partner" : " partners") + " for " + id +
      " (robot " + (t.robot || "not declared") + ", " + t.fps + " fps, merge key " + t.mk + ")."];
    if (nCopies) {
      parts.push(fmtInt(nCopies) + (nCopies === 1 ? " of them is a byte-identical copy" : " of them are byte-identical copies") +
        " of another dataset here (same data file hashes on the Hub): merge only one.");
    }
    if (!hits.length) {
      parts.push((old.length ? "No codebase v3.x census dataset" : "No census dataset") + " shares this robot type, fps and merge key.");
    } else if (isV3(t)) { parts.push(mergeCheckSentence()); }
    if (old.length) { parts.push(fmtInt(old.length) + (old.length === 1 ? " more shares" : " more share") + " the key but codebase v2.x (convert first; listed last)."); }
    if (!isV3(t)) {
      parts.push("This dataset is codebase " + (t.cv || "unknown") + ": lerobot " + LEROBOT + " reads v3.x only, so convert it first (" +
        CONVERT + id + "), then check again: conversion rewrites meta/info.json.");
    }
    parts.push("Training utility: not measured.");
    status.textContent = parts.join(" ");
    var frag = document.createDocumentFragment();
    hits.forEach(function (r) {
      var notes = [looksEval(r.id) ? "looks like an eval rollout: check before training" : null,
        copyOf[r.id] ? "byte-identical copy of " + copyOf[r.id] + ": merge only one" : null].filter(Boolean);
      frag.appendChild(partnerItem(r, notes.length ? notes.join(" · ") : null));
    });
    old.forEach(function (r) { frag.appendChild(partnerItem(r, "codebase " + r.cv + ": convert first")); });
    list.appendChild(frag);
  }

  /* ---------- wall ---------- */
  function renderWall(wall) {
    var ol = $("wall");
    clear(ol);
    if (!wall || !wall.length) { ol.appendChild(el("li", { text: "No before → after pairs yet (" + NM + ")." })); return; }
    wall.forEach(function (w) {
      var flag = w.status === "uninformative";
      ol.appendChild(el("li", { cls: flag ? "flag" : "" }, [
        el("span", { cls: "w-before", text: w.before }),
        el("span", { cls: "w-arrow", text: "→", "aria-hidden": "true" }),
        el("span", { cls: "sr-only", text: " becomes " }),
        el("span", { cls: "w-after" + (flag ? " flag" : ""), text: flag ? "uninformative (abstained)" : w.after }),
        el("a", { cls: "w-src", href: HF + encodeURI(w.id), rel: "noopener", text: w.id })
      ]));
    });
  }

  /* ---------- trust ---------- */
  function card(title, big, lines, nmText) {
    var measured = big !== null && big !== undefined && big !== NM;
    return el("article", { cls: "t-card" }, [
      el("h3", { text: title }),
      el("p", { cls: "t-big" + (measured ? "" : " nm"), text: measured ? big : (nmText || NM) })
    ].concat(lines || []));
  }

  /* Only an audit file that says `human_auditor: true` is a human audit; anything else is an agent's. */
  function isHuman(a) { return !!a && a.human_auditor === true; }
  function ciText(f) { return f && f.ci95 ? " (Wilson 95 % CI " + fmtPct(f.ci95[0]) + " – " + fmtPct(f.ci95[1]) + ")" : ""; }
  function fmtKappa(v) { return isNum(v) ? String(+v.toFixed(3)) : NM; }
  function srcLine(source) { return source ? el("p", { cls: "t-src mono", text: "Source: " + source }) : null; }
  function whoLine(a) {
    return el("p", { cls: "muted", text: "Auditor: " + (a.auditor || "?") + ". n = " + fmtInt(a.n_sampled) +
      " sampled, seed " + a.seed + ", " + (a.date || "date ?") + "." });
  }

  function humanNotDone() {
    return card("Human audit", null, [el("p", { text: "No human has checked the labels. The seeded sample is committed " +
      "(data/audit/sample.json); robocensus audit sheet writes the sheet and robocensus audit score scores it, so anyone can run one." })],
      "not done");
  }

  /* data/audit/audit.json: two cards, titled by who did the audit. */
  function auditCards(a) {
    if (!a) { return [humanNotDone()]; }
    var kind = isHuman(a) ? "Human audit" : "Agent audit (not human)";
    function field(f, name) {
      if (!f || !isNum(f.raw_agreement)) { return card(kind + ": " + name, null, []); }
      return card(kind + ": " + name, fmtPct(f.raw_agreement),
        [el("p", { text: "Agreement with the auditor on " + fmtInt(f.n_decided) + " decided items" + ciText(f) + "." })]);
    }
    var k = a.status_kappa;
    var kText = !k ? "Cohen's kappa: " + NM + "." : k.applicable && isNum(k.value)
      ? "Cohen's kappa (usable vs uninformative): " + k.value.toFixed(2) + " on " + k.n + " items" +
        (k.unstable ? " — unstable: " + k.reason : "") + "."
      : "Cohen's kappa not computed: " + (k.reason || NM) + ".";
    var t = field(a.task_label, "task labels");
    t.appendChild(el("p", { text: kText }));
    var c = field(a.camera_roles, "camera roles");
    c.appendChild(whoLine(a));
    return isHuman(a) ? [t, c] : [humanNotDone(), t, c];
  }

  /* data/audit-agent/audit.json and data/audit-agent-2/audit.json: one card per agent audit of the same seeded sample. */
  function agentCard(a, i) {
    var t = a.task_label || {};
    var c = a.camera_roles || {};
    var title = isHuman(a) ? "Human audit " + (i + 1) : "Agent audit " + (i + 1) + " (not human)";
    var right = isNum(t.correct) ? fmtInt(t.correct) + " of " + fmtInt(t.n_decided) : fmtInt(t.n_decided);
    return card(title, isNum(t.raw_agreement) ? fmtPct(t.raw_agreement) : null, [
      el("p", { text: "Task labels judged right: " + right + " decided items" + ciText(t) + ". Camera roles judged right: " +
        fmtPct(c.raw_agreement) + " of " + fmtInt(c.n_decided) + "." }),
      whoLine(a),
      srcLine(a.source)
    ]);
  }

  function agreementCard(g) {
    var t = g.task_label || {};
    var c = g.camera_roles || {};
    return card("Agent vs agent agreement", isNum(t.same) ? fmtInt(t.same) + " / " + fmtInt(t.n) : null, [
      el("p", { text: "Same task-label verdict on " + fmtInt(t.same) + " of " + fmtInt(t.n) + " items, Cohen's kappa " +
        fmtKappa(t.kappa) + ". Camera roles: same verdict on " + fmtInt(c.same) + " of " + fmtInt(c.n) + ", kappa " + fmtKappa(c.kappa) + "." }),
      el("p", { cls: "muted", text: (g.note ? g.note.charAt(0).toUpperCase() + g.note.slice(1) + ". " : "") +
        "Agent audits are not a human audit." }),
      srcLine(g.source)
    ]);
  }

  function renderTrust(trust, indexed) {
    var host = $("trust");
    clear(host);
    auditCards(trust.audit).forEach(function (c) { host.appendChild(c); });
    (trust.agent_audits || []).forEach(function (a, i) { host.appendChild(agentCard(a, i)); });
    if (trust.agent_agreement) { host.appendChild(agreementCard(trust.agent_agreement)); }
    var ab = trust.abstentions || {};
    host.appendChild(card("Abstentions", ab.of ? fmtPct(ab.uninformative / ab.of) : null, [
      el("p", { text: fmtInt(ab.uninformative) + " of " + fmtInt(ab.of) + " labelled datasets: the text does not say what the robot does, so the model answered “uninformative” instead of guessing." })]));
    var rj = trust.rejections || {};
    host.appendChild(card("Rejected by the validator", fmtInt(rj.fields), [
      el("p", { text: "LLM fields that contradicted the deterministic facts and were dropped, across " + fmtInt(rj.records) + " records." })]));
    var models = trust.served_models || {};
    var names = Object.keys(models);
    host.appendChild(card("Served models", names.length ? String(names.length) : null, names.length ? [
      el("ul", {}, names.map(function (m) { return el("li", {}, [el("code", { text: m }), " · " + fmtInt(models[m]) + " records"]); }))
    ] : [el("p", { text: "No served model recorded." })]));
    var mp = trust.merge_parity;
    host.appendChild(card("Merge key vs lerobot", mp ? fmtInt(mp.pairs_agree) + " / " + fmtInt(mp.pairs_checked) : null, [
      el("p", { text: mp ? "Dataset pairs where the census merge key gives the same answer as lerobot " + mp.lerobot_version +
        "’s own merge check, on " + fmtInt(mp.datasets) + " real datasets." : "Parity with lerobot’s merge check has not been run." })]));
    var ld = trust.loadable;
    host.appendChild(card("Opened with lerobot", ld ? fmtInt(ld.passed) + " / " + fmtInt(ld.checked) : null, [
      el("p", { text: ld ? "Datasets actually opened with lerobot " + ld.lerobot_version + " (metadata plus one frame) on " + ld.date +
        ". The rest of the census is metadata only." : "No dataset has been opened with lerobot yet." })]));
  }

  /* ---------- honesty guard: no audit claim without a human audit (agent audits do not count) ---------- */
  function honestyGuard(payload) {
    if (payload.trust && isHuman(payload.trust.audit)) { return; }
    var h1 = $("hero-title");
    if (h1) { h1.textContent = h1.textContent.replace("open, audited census", "open census"); }
    document.title = document.title.replace("open, audited census", "open census");
    document.querySelectorAll("[data-brand=hero]").forEach(function (p) {
      p.textContent = p.textContent.replace("open, audited census", "open census")
        .replace("a seeded human audit says how often they are right.", "no human audit was done.");
    });
    document.querySelectorAll("#pillars li").forEach(function (li) {
      if (/^Audited/.test(li.textContent)) { li.textContent = "No human audit."; }
    });
    var tt = $("trust-title");
    if (tt) { tt.textContent = "Trust: measured, not asserted (no human audit)"; }
  }

  /* ---------- boot ---------- */
  function fail(msg) {
    $("result-count").textContent = msg;
    renderHeadline([{ label: "Indexed datasets", value: null }]);
  }

  function boot(brand, payload) {
    applyBrand(brand);
    if (!payload || !payload.datasets) {
      honestyGuard({});
      fail("Data not built yet: run `robocensus site build`, then serve this folder over HTTP.");
      censusDone(null);
      return;
    }
    data = payload;
    $("tab-datasets-n").textContent = fmtInt(payload.datasets.length);
    $("generated").textContent = "data: " + (payload.generated || "?");
    $("foot-meta").textContent = "Generated " + (payload.generated || "?") + " · schema " + payload.schema +
      " · " + fmtInt(payload.indexed.n) + " datasets indexed";
    renderDots(payload.datasets);
    renderHeroStat(payload.hub);
    renderHeadline(payload.headline);
    renderScope();
    fillSelect("f-robot", payload.facets.robot);
    fillSelect("f-skill", payload.facets.skill, skillLabel);
    fillSelect("f-license", payload.facets.license);
    readUrl();
    renderWall(payload.wall);
    renderTrust(payload.trust || {}, payload.indexed);
    honestyGuard(payload);
    render();
    var deep = new URLSearchParams(location.search).get("p");
    if (deep) {
      $("partners-id").value = deep;
      findPartners(deep);
      var target = $("partners-title");
      if (api.scrollTo) { api.scrollTo("partners-title"); } else if (target && target.scrollIntoView) { target.scrollIntoView(); }
    }
    censusDone(payload);
  }

  function getJSON(url) {
    return fetch(url, { cache: "no-cache" }).then(function (r) { return r.ok ? r.json() : null; }).catch(function () { return null; });
  }

  document.addEventListener("DOMContentLoaded", function () {
    var form = $("filters");
    form.addEventListener("input", function () { shown = PAGE; render(); });
    form.addEventListener("change", function (e) {
      /* Text and number inputs re-render on `input`. Their `change` fires on blur, i.e. in the middle of a click
         on a result link, and a re-render there would swallow the click. */
      if (e.target && e.target.matches && e.target.matches("input[type=search],input[type=number],input[type=text]")) { return; }
      shown = PAGE;
      render();
    });
    form.addEventListener("submit", function (e) { e.preventDefault(); });
    form.addEventListener("reset", function () { setTimeout(function () { shown = PAGE; render(); }, 0); });
    $("more").addEventListener("click", function () { shown += PAGE; render(); });
    $("partners-form").addEventListener("submit", function (e) { e.preventDefault(); findPartners($("partners-id").value); });
    $("results").addEventListener("click", function (e) {
      var a = e.target.closest ? e.target.closest("a.r-partners") : null;
      if (!a) { return; }
      e.preventDefault();
      var id = new URLSearchParams(a.getAttribute("href").split("#")[0].slice(1)).get("p");
      $("partners-id").value = id;
      findPartners(id);
      $("partners-title").scrollIntoView();
    });
    Promise.all([getJSON("brand.json"), getJSON("data/census.min.json")]).then(function (res) { boot(res[0], res[1]); });
  });
})();
