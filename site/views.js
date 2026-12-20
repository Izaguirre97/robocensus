/* RoboCensus views: Datasets / Robots / Models tabs and the deep links.
 *   #explore (or #partners-title)  -> Datasets view
 *   #robots                        -> Robots view
 *   #robot=<robot_type>            -> Robots view, that robot's card open
 *   #models                        -> Models view
 *   (no hash)                      -> Datasets view
 * Other hashes (#before-after, #trust-panel) leave the view as it is; every hash that names an element
 * is scrolled to again once the census has rendered.
 * Tabs follow the WAI-ARIA tabs pattern: arrow keys, Home and End move between tabs. */
(function () {
  "use strict";

  var RC = window.RoboCensus;
  var PANELS = ["explore", "robots", "models"];
  var DATASET_HASHES = { explore: true, "partners-title": true, search: true };

  function $(id) { return document.getElementById(id); }
  function tabs() { return Array.prototype.slice.call(document.querySelectorAll("#view-tabs [role=tab]")); }

  function select(panelId, opts) {
    var o = opts || {};
    tabs().forEach(function (tab) {
      var on = tab.getAttribute("aria-controls") === panelId;
      tab.setAttribute("aria-selected", on ? "true" : "false");
      tab.tabIndex = on ? 0 : -1;
      if (on && o.focus) { tab.focus(); }
    });
    PANELS.forEach(function (id) { $(id).hidden = id !== panelId; });
    if (o.hash) { history.replaceState(null, "", location.pathname + location.search + "#" + panelId); }
  }

  function current() {
    var on = tabs().filter(function (t) { return t.getAttribute("aria-selected") === "true"; })[0];
    return on ? on.getAttribute("aria-controls") : "explore";
  }

  /* Scroll once the census has rendered: the headline above the views changes height when it loads. */
  function jump(node) {
    var root = document.documentElement.style;
    var before = root.scrollBehavior;
    root.scrollBehavior = "auto";   /* jump, do not animate across the whole page */
    node.scrollIntoView();
    root.scrollBehavior = before;
  }

  /* The census, then the Robots and Models tab counts (they can wrap the tab row on a phone). */
  function settled() { return Promise.all([RC.census, RC.robotsLoaded, RC.modelsLoaded]); }

  function scrollTo(id) {
    settled().then(function () {
      var node = $(id);
      if (!node || !node.scrollIntoView) { return; }
      jump(node);
      /* once more on the next frame, when the other views have filled in their tabs and layout has settled */
      if (window.requestAnimationFrame) { window.requestAnimationFrame(function () { jump(node); }); }
    });
  }

  function route() {
    var hash = location.hash.slice(1);
    var name;
    try { name = decodeURIComponent(hash); } catch (e) { name = hash; }
    if (!name) { select("explore"); return; }   /* the bare URL (e.g. Back to the start) is the Datasets view */
    if (name.indexOf("robot=") === 0) {
      select("robots");
      if (RC.robots) { RC.robots.open(name.slice("robot=".length)); }
      return;
    }
    if (name === "robots" || name === "models") { select(name); scrollTo(name); return; }
    if (DATASET_HASHES[name] && current() !== "explore") { select("explore"); }
    /* The browser jumps to the anchor before the census renders and the page grows by thousands of pixels,
       so any hash that names an element (#trust-panel, #before-after, #explore, ...) scrolls again afterwards. */
    if ($(name)) { scrollTo(name); }
  }

  function onKey(e) {
    var list = tabs();
    var i = list.indexOf(document.activeElement);
    if (i < 0) { return; }
    var next = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: list.length - 1 }[e.key];
    if (next === undefined) { return; }
    e.preventDefault();
    next = (next + list.length) % list.length;
    select(list[next].getAttribute("aria-controls"), { focus: true, hash: true });
  }

  /* The Datasets view is shown for a census dataset picked elsewhere (e.g. a model's training set). */
  RC.showView = function (panelId) { select(panelId, { hash: true }); scrollTo(panelId); };
  RC.scrollTo = scrollTo;

  document.addEventListener("DOMContentLoaded", function () {
    tabs().forEach(function (tab) {
      tab.addEventListener("click", function () { select(tab.getAttribute("aria-controls"), { hash: true }); });
    });
    $("view-tabs").addEventListener("keydown", onKey);
    window.addEventListener("hashchange", route);
    route();
  });
})();
