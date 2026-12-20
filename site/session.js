/* RoboCensus "Use it from a coding agent": a real recorded MCP session, from data/nexus-mcp-session.json
 * (written by scripts/site_session.py from video/real/sessions/nexus-mcp.jsonl). Every line shown is text from the
 * transcript, only cut ("…" marks a cut). Denied calls stay visible, dimmed. Text goes through textContent only. */
(function () {
  "use strict";

  var RC = window.RoboCensus;
  var el = RC.el;
  var README_ANCHOR = "use-it-from-a-coding-agent";

  function $(id) { return document.getElementById(id); }

  function served(s) {
    var models = (s.served_models || []).join(", ") || "not in the transcript";
    return "model: " + (s.requested_model || "?") + " → served " + models;
  }

  /* The text with every highlight substring wrapped in <mark>, built from text nodes. */
  function marked(text, hl) {
    var frag = document.createDocumentFragment();
    var subs = (hl || []).filter(function (h) { return typeof h === "string" && h; });
    var i = 0;
    while (i < text.length) {
      var best = -1;
      var len = 0;
      subs.forEach(function (h) {
        var at = text.indexOf(h, i);
        if (at >= 0 && (best < 0 || at < best || (at === best && h.length > len))) { best = at; len = h.length; }
      });
      if (best < 0) { frag.appendChild(document.createTextNode(text.slice(i))); break; }
      if (best > i) { frag.appendChild(document.createTextNode(text.slice(i, best))); }
      frag.appendChild(el("mark", { text: text.slice(best, best + len) }));
      i = best + len;
    }
    return frag;
  }

  function line(row) {
    if (row.gap) { return el("span", { cls: "s-line s-gap" }, ["…", el("span", { cls: "sr-only", text: " (lines left out)" })]); }
    var span = el("span", { cls: "s-line" });
    span.appendChild(marked(row.text || "", row.hl));
    return span;
  }

  function toolItem(e, deniedLabel) {
    var kids = [el("span", { cls: "s-kind", text: "tool call" }), el("span", { cls: "s-name", text: e.name })];
    if (e.count > 1) { kids.push(el("span", { cls: "s-count", text: "×" + e.count })); }
    if (e.args) { kids.push(el("span", { cls: "s-args", text: e.args })); }
    if (e.denied) { kids.push(el("span", { cls: "s-denied", text: deniedLabel })); }
    return el("li", { cls: "s-tool" + (e.denied ? " denied" : "") }, kids);
  }

  function resultItem(e) {
    return el("li", { cls: "s-result" }, [el("span", { cls: "s-kind", text: "result" }),
      el("div", { cls: "s-lines" }, (e.lines || []).map(line))]);
  }

  function answerItem(e) {
    var box = el("li", { cls: "s-answer" }, [el("span", { cls: "s-kind", text: "final answer (excerpt)" })]);
    String(e.text || "").split("\n").forEach(function (t) {
      var p = el("p", {});
      p.appendChild(marked(t, e.hl));
      box.appendChild(p);
    });
    return box;
  }

  function promptItem(p) {
    return el("li", { cls: "s-prompt" }, [el("span", { cls: "s-chev", "aria-hidden": "true", text: "›" }),
      el("div", {}, [el("p", { text: p.text }),
        el("span", { cls: "s-from", text: p.in_transcript ? "prompt, from the transcript" :
          "prompt: not stored in the transcript file" })])]);
  }

  function repoAnchor(text, path, anchor) {
    var href = RC.repoLink(path, anchor);
    return href ? el("a", { href: href, rel: "noopener", text: text }) : el("code", { text: path || text });
  }

  function render(s) {
    var log = $("session-log");
    RC.clear(log);
    if (!s || !Array.isArray(s.events)) {
      log.appendChild(el("li", { cls: "s-note", text: "Recorded session: not available (data/nexus-mcp-session.json is missing)." }));
      return;
    }
    $("session-title").textContent = (s.client || "Claude Code") + " · via " + (s.via || "Fireworks Nexus");
    $("session-model").textContent = served(s);
    if (s.prompt && s.prompt.text) { log.appendChild(promptItem(s.prompt)); }
    s.events.forEach(function (e) {
      if (e.kind === "tool") { log.appendChild(toolItem(e, s.denied_label || "denied")); }
      else if (e.kind === "result") { log.appendChild(resultItem(e)); }
      else if (e.kind === "answer") { log.appendChild(answerItem(e)); }
    });
    var foot = $("session-foot");
    RC.clear(foot);
    foot.appendChild(el("span", { text: "Real transcript, trimmed: … marks a cut; dimmed calls were " +
      (s.denied_label || "denied") + ". Source: " }));
    foot.appendChild(repoAnchor(s.source.split("/").pop(), s.source));

    var links = $("agents-links");
    RC.clear(links);
    links.appendChild(repoAnchor("MCP setup in the README", "", README_ANCHOR));
    links.appendChild(document.createTextNode(" · "));
    links.appendChild(repoAnchor("full transcript (JSONL)", s.source));

    var label = s.label_session;
    var host = $("label-session");
    RC.clear(host);
    if (label && label.source) {
      host.appendChild(document.createTextNode("Also recorded: Claude Code on Fireworks Nexus labeling one batch of " +
        "census datasets (" + served(label) + "). "));
      host.appendChild(repoAnchor(label.source.split("/").pop(), label.source));
    }
  }

  document.addEventListener("DOMContentLoaded", function () {
    Promise.all([RC.getJSON("data/nexus-mcp-session.json"), RC.census]).then(function (res) { render(res[0]); });
  });
})();
