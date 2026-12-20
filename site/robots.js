/* RoboCensus robots view: one card per robot type, from data/robots.min.json (written by `robocensus site build`).
 * Every number on a card comes from that file; the trust line says which data files it was built from.
 * All text goes through textContent (RoboCensus.el), never parsed as HTML. */
(function () {
  "use strict";

  var RC = window.RoboCensus;
  var el = RC.el;
  var fmtInt = RC.fmtInt;
  var isNum = RC.isNum;
  var NM = RC.NM;
  var PAGE = 12;
  var LEROBOT = "0.7.1";
  var state = { data: null, shown: PAGE, open: {}, pending: null };
  var robotsDone = null;
  /* resolves once the view has filled its tab count: deep links wait for it (the tab row can change height) */
  RC.robotsLoaded = new Promise(function (resolve) { robotsDone = resolve; });

  function $(id) { return document.getElementById(id); }
  function pct(v) { return isNum(v) ? v.toFixed(1) + " %" : NM; }
  function plural(n, one, many) { return fmtInt(n) + " " + (n === 1 ? one : many); }
  function shortCam(key) { return key.replace(/^observation\.images\./, ""); }
  function shape(v) { return Array.isArray(v) && v.length ? v.join("×") : "shape not declared"; }
  function norm(s) { return String(s || "").toLowerCase().replace(/[\s_\-.]+/g, ""); }
  function hubLink(id) { return el("a", { href: RC.HF + encodeURI(id), rel: "noopener", cls: "r-id", text: id }); }
  function camKeys(cams) { return Object.keys(cams || {}).sort(); }

  function filesText(src) { return (src && src.files && src.files.length) ? src.files.join(" + ") : "no data file"; }

  /* ---------- trust line for the whole view ---------- */
  function sourceLine(data) {
    var s = data.source || {};
    if (!s.rows) {
      return "Source: " + NM + " (no Hub scan rows and no slice facts in data/). Run `robocensus hub scan`, then `robocensus site build`.";
    }
    var read = fmtInt(s.rows) + (isNum(s.listed) ? " of " + fmtInt(s.listed) + " listed datasets scanned (" + pct(s.coverage_pct) + ")"
      : " datasets scanned");
    var parts = ["Source: " + filesText(s), read];
    if (isNum(s.downloads_covered_pct)) { parts.push(pct(s.downloads_covered_pct) + " of all downloads"); }
    parts.push(s.complete ? "complete Hub scan" :
      "Hub scan in progress (most downloaded first), so counts are partial");
    parts.push("skills: " + (data.labels_source || NM) + " (labeled census slice)");
    parts.push("built " + (data.generated || "?"));
    return parts.join(" · ");
  }

  /* ---------- one card ---------- */
  function stat(label, value, measured) {
    return el("div", {}, [el("dt", { text: label }), el("dd", { cls: measured === false ? "nm" : "", text: value })]);
  }

  function statsList(c) {
    var wp = c.with_partner || {};
    return el("dl", { cls: "rb-stats" }, [
      stat("Datasets (metadata loads)", fmtInt(c.datasets)),
      stat("Readable by lerobot " + LEROBOT, fmtInt(c.readable)),
      stat("Episodes (v3.x)", fmtInt(c.episodes)),
      stat("Frames (v3.x)", fmtInt(c.frames)),
      stat("Merge groups", fmtInt(c.groups)),
      stat("Readable with a partner", isNum(wp.n) ? fmtInt(wp.n) + " · " + pct(wp.pct) : NM, isNum(wp.n))
    ]);
  }

  function groupItem(g) {
    var cams = camKeys(g.cameras);
    var camText = cams.length ? cams.map(shortCam).join(", ") + " (" + shape(g.cameras[cams[0]]) + ")" : "no cameras";
    var meta = [plural(g.owners, "owner", "owners"), "fps " + g.fps, camText,
      "state " + (isNum(g.state_dim) ? g.state_dim : "?") + " / action " + (isNum(g.action_dim) ? g.action_dim : "?"),
      plural(g.episodes, "episode", "episodes")];
    var kids = [el("strong", { cls: "mono", text: plural(g.datasets, "dataset", "datasets") }),
      el("span", { cls: "r-meta", text: " · " + meta.join(" · ") }),
      el("span", { cls: "rb-ex" }, ["e.g. ", hubLink(g.example)])];
    if (g.eval_like) { kids.push(el("span", { cls: "r-meta", text: plural(g.eval_like, "looks", "look") + " like eval rollouts" })); }
    return el("li", {}, kids);
  }

  function recordBox(c) {
    var r = c.record_like;
    var box = el("div", { cls: "rb-rec" }, [el("h4", { text: "Record to merge" })]);
    if (!r) {
      box.appendChild(el("p", { text: "No shared convention yet: no merge group holds two or more readable datasets." }));
      return box;
    }
    var cams = camKeys(r.cameras);
    var camList = el("ul", { cls: "rb-cams" }, cams.length ? cams.map(function (k) {
      return el("li", {}, [el("code", { text: k }), " " + shape(r.cameras[k])]);
    }) : [el("li", { text: "no cameras" })]);
    box.appendChild(el("dl", { cls: "rb-rec-list" }, [
      el("dt", { text: "fps" }), el("dd", { cls: "mono", text: String(r.fps) }),
      el("dt", { text: "Camera keys and shapes" }), el("dd", {}, [camList]),
      el("dt", { text: "State / action dims" }), el("dd", { cls: "mono", text: (isNum(r.state_dim) ? r.state_dim : "?") + " / " +
        (isNum(r.action_dim) ? r.action_dim : "?") }),
      el("dt", { text: "Joins" }), el("dd", { text: plural(r.joins_datasets, "dataset", "datasets") + " from " +
        plural(r.joins_owners, "owner", "owners") + " (" + plural(r.joins_episodes, "episode", "episodes") + ")" }),
      el("dt", { text: "Copy features from" }), el("dd", {}, [hubLink(r.copy_features_from),
        " (meta/info.json: same names, dtypes and shapes; robot_type " + c.robot + ")"])
    ]));
    box.appendChild(el("p", { cls: "muted", text: "The group with the most distinct owners: a shared convention, not one lab's uploads. Training utility: not measured." }));
    return box;
  }

  function skillsBlock(c) {
    var lab = c.labels || {};
    var names = Object.keys(lab.skills || {});
    var block = el("div", { cls: "rb-block" }, [el("h4", { text: "Top skills" })]);
    if (!lab.labeled) {
      block.appendChild(el("p", { cls: "muted", text: "Skills: not measured (no labeled census dataset for this robot)." }));
      return block;
    }
    if (names.length) {
      block.appendChild(el("ul", { cls: "chips" }, names.map(function (k) {
        return el("li", {}, [k.replace(/_/g, " ") + " ", el("span", { cls: "mono", text: fmtInt(lab.skills[k]) })]);
      })));
    }
    var flagged = (lab.task_status || {}).uninformative || 0;
    block.appendChild(el("p", { cls: "muted", text: "From " + plural(lab.labeled, "labeled census dataset", "labeled census datasets") +
      (flagged ? "; " + fmtInt(flagged) + " with uninformative task text (no skill)." : ".") }));
    return block;
  }

  function pairsText(pairs, unit) {
    return (pairs || []).map(function (p) { return p[0] + unit + ": " + fmtInt(p[1]); }).join(" · ") || NM;
  }

  function mapText(m, suffix) {
    return Object.keys(m || {}).map(function (k) { return k + suffix + ": " + fmtInt(m[k]); }).join(" · ") || NM;
  }

  function factsBlock(c) {
    var rows = [
      ["fps (readable)", pairsText(c.fps, " fps")],
      ["Cameras per dataset", pairsText(c.camera_count, "")],
      ["Codebase versions", mapText(c.versions, "")],
      ["Declared licenses", mapText(c.licenses, "")]
    ];
    var dl = el("dl", { cls: "rb-facts" }, []);
    rows.forEach(function (r) { dl.appendChild(el("dt", { text: r[0] })); dl.appendChild(el("dd", { cls: "mono", text: r[1] })); });
    dl.appendChild(el("dt", { text: "Most downloaded" }));
    dl.appendChild(el("dd", {}, (c.most_downloaded || []).map(function (id, i) {
      return el("span", {}, [i ? " · " : "", hubLink(id)]);
    })));
    return el("div", { cls: "rb-block" }, [el("h4", { text: "At a glance" }), dl]);
  }

  function details(c, id) {
    var kids = [recordBox(c), el("div", { cls: "rb-block" }, [el("h4", { text: "Largest merge groups" }),
      (c.largest || []).length ? el("ol", { cls: "rb-groups" }, c.largest.map(groupItem))
        : el("p", { cls: "muted", text: "No merge group yet." })])];
    if (c.after_v21) {
      kids.push(el("p", { cls: "rb-note", text: "After converting the " + fmtInt(c.v21) + " v2.1 datasets with lerobot's official converter, " +
        "the largest group would hold " + plural(c.after_v21.datasets, "dataset", "datasets") + " from " +
        plural(c.after_v21.owners, "owner", "owners") + " (" + plural(c.after_v21.episodes, "episode", "episodes") + ")." }));
    }
    kids.push(skillsBlock(c), factsBlock(c));
    kids.push(el("p", { cls: "trust-line mono", text: "Source: data/robots.min.json ← " + filesText(state.data.source) +
      "; skills ← " + (state.data.labels_source || NM) + "." }));
    return el("div", { cls: "rb-details", id: id, hidden: "" }, kids);
  }

  function card(c, idx) {
    var id = "rb-d-" + idx;
    var open = !!state.open[c.robot];
    var toggle = el("button", { type: "button", cls: "rb-toggle", "aria-expanded": open ? "true" : "false", "aria-controls": id }, [
      el("span", { cls: "rb-name mono", text: c.robot }),
      el("span", { cls: "rb-chev", "aria-hidden": "true" })
    ]);
    toggle.addEventListener("click", function () { setOpen(c.robot, toggle.getAttribute("aria-expanded") !== "true"); });
    var body = details(c, id);
    body.hidden = !open;
    var li = el("li", { cls: "rb-card" + (open ? " open" : ""), "data-robot": c.robot }, [
      el("h3", { cls: "rb-head" }, [toggle]),
      statsList(c),
      body
    ]);
    return li;
  }

  /* ---------- list ---------- */
  function matching() {
    var q = norm($("robots-search").value);
    return state.data.robots.filter(function (c) { return !q || norm(c.robot).indexOf(q) >= 0; });
  }

  function render() {
    if (!state.data) { return; }
    var all = state.data.robots;
    var hits = matching();
    var list = $("robots-list");
    RC.clear(list);
    var frag = document.createDocumentFragment();
    hits.slice(0, state.shown).forEach(function (c) { frag.appendChild(card(c, all.indexOf(c))); });
    list.appendChild(frag);
    var q = $("robots-search").value.trim();
    $("robots-count").textContent = !all.length ? "Robot cards: " + NM + "." :
      q ? fmtInt(hits.length) + " of " + plural(all.length, "robot type", "robot types") + " match “" + q + "”"
        : plural(all.length, "robot type", "robot types") + " with at least " + state.data.min_datasets + " datasets whose metadata loads";
    var more = $("robots-more");
    more.hidden = hits.length <= state.shown;
    more.textContent = "Show more (" + fmtInt(Math.max(hits.length - state.shown, 0)) + " left)";
  }

  function cardNode(robot) {
    var nodes = $("robots-list").querySelectorAll("li.rb-card");
    for (var i = 0; i < nodes.length; i += 1) { if (nodes[i].getAttribute("data-robot") === robot) { return nodes[i]; } }
    return null;
  }

  function setOpen(robot, open) {
    state.open[robot] = open;
    var node = cardNode(robot);
    if (node) {
      node.classList.toggle("open", open);
      node.querySelector(".rb-toggle").setAttribute("aria-expanded", open ? "true" : "false");
      node.querySelector(".rb-details").hidden = !open;
    }
    var hash = open ? "#robot=" + encodeURIComponent(robot) : "#robots";
    history.replaceState(null, "", location.pathname + location.search + hash);
  }

  /* #robot=<name>: open that card, make sure it is listed, scroll to it and move focus to its button. */
  function open(name) {
    if (!state.data) { state.pending = name; return; }
    var want = String(name || "").trim().toLowerCase();
    var c = state.data.robots.filter(function (r) { return r.robot.toLowerCase() === want; })[0];
    if (!c) {
      $("robots-count").textContent = "No card for robot type “" + name + "”: fewer than " + state.data.min_datasets +
        " datasets whose metadata loads, or not read by the scan yet.";
      return;
    }
    if (matching().indexOf(c) < 0) { $("robots-search").value = ""; }
    state.shown = Math.max(state.shown, matching().indexOf(c) + 1);
    state.open[c.robot] = true;
    render();
    var node = cardNode(c.robot);
    if (node) {
      var btn = node.querySelector(".rb-toggle");
      if (btn.focus) { btn.focus({ preventScroll: true }); }
      /* after the Models tab count is in: on a phone it can wrap the tab row above this card */
      Promise.resolve(RC.modelsLoaded).then(function () { if (node.scrollIntoView) { node.scrollIntoView(); } });
    }
  }

  function boot(payload) {
    state.data = payload && Array.isArray(payload.robots) ? payload : { robots: [], source: {}, min_datasets: 20 };
    $("robots-source").textContent = payload ? sourceLine(payload) : "Source: data/robots.min.json is " + NM + ". Run `robocensus site build`.";
    $("tab-robots-n").textContent = fmtInt(state.data.robots.length);
    render();
    robotsDone();
    if (state.pending) { var name = state.pending; state.pending = null; open(name); }
  }

  RC.robots = { open: open };

  document.addEventListener("DOMContentLoaded", function () {
    $("robots-search").addEventListener("input", function () { state.shown = PAGE; render(); });
    $("robots-more").addEventListener("click", function () { state.shown += PAGE; render(); });
    Promise.all([RC.getJSON("data/robots.min.json"), RC.census]).then(function (res) { boot(res[0]); });
  });
})();
