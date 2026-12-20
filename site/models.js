/* RoboCensus models view, from data/models.min.json (written by `robocensus site build` from data/hub/models.json).
 * When the model census has not run, the file says `measured: false` and this view shows
 * "Model census: not measured yet", never placeholder numbers. Text goes through textContent only. */
(function () {
  "use strict";

  var RC = window.RoboCensus;
  var el = RC.el;
  var fmtInt = RC.fmtInt;
  var isNum = RC.isNum;
  var NM = RC.NM;
  var HF_MODEL = "https://huggingface.co/";

  function $(id) { return document.getElementById(id); }
  function pct(v) { return isNum(v) ? v.toFixed(1) + " %" : NM; }
  function src(field, data) {
    return el("p", { cls: "trust-line mono", text: "Source: " + data.source + (field ? " · totals." + field : "") });
  }

  function notMeasured(data) {
    var file = (data && data.source) || "data/hub/models.json";
    return el("div", { cls: "nm-panel" }, [
      el("h3", { text: "Model census: not measured yet" }),
      el("p", { text: "There is no " + file + " yet, so this view shows no numbers. When the model census has run, " +
        "it shows policy types, the base checkpoints people fine-tune and the datasets they train on." }),
      el("p", { cls: "trust-line mono", text: "Source: " + file + " (missing)" + (data && data.generated ? " · checked " + data.generated : "") })
    ]);
  }

  function stat(label, value) {
    var has = value !== null && value !== undefined && value !== NM;
    return el("div", {}, [el("dd", { cls: has ? "" : "nm", text: has ? value : NM }), el("dt", { text: label })]);
  }

  function count(s) { return s && isNum(s.n) ? fmtInt(s.n) : null; }
  function ofWhat(s, what) {
    if (!s || !isNum(s.pct)) return "";
    return " · " + pct(s.pct) + " " + (isNum(s.of) ? "of " + fmtInt(s.of) + " " + what : what);
  }

  function headline(data) {
    return el("dl", { cls: "headline models-headline" }, [
      stat("Models listed", isNum(data.listed) ? fmtInt(data.listed) : null),
      stat("Config read" + ofWhat(data.config_read, isNum(data.config_read && data.config_read.of) ? "in scope" : "of listed"), count(data.config_read)),
      stat("Policy types", isNum(data.policy_types_distinct) ? fmtInt(data.policy_types_distinct) : null),
      stat("Fine-tunes of a Hub checkpoint" + ofWhat(data.fine_tunes, isNum(data.fine_tunes && data.fine_tunes.of) ? "configs read" : "of configs read"), count(data.fine_tunes))
    ]);
  }

  /* One series, one colour: ink bars, value as text next to each bar (no legend needed). */
  function bars(items, label, unit, title) {
    var total = items.reduce(function (a, b) { return a + b.n; }, 0);
    var max = items.reduce(function (a, b) { return Math.max(a, b.n); }, 0) || 1;
    return el("ol", { cls: "bars", "aria-label": title }, items.map(function (it) {
      var share100 = total ? 100 * it.n / total : 0;
      var fill = el("span", { cls: "bar-fill" });
      fill.style.width = Math.max(100 * it.n / max, 0.8).toFixed(2) + "%";
      /* a non-zero count never reads as 0.0 % */
      var shareText = it.n > 0 && share100 < 0.05 ? "<0.1 %" : share100.toFixed(1) + " %";
      var text = fmtInt(it.n) + " " + unit + " · " + shareText;
      return el("li", { title: label(it) + ": " + text + " of " + fmtInt(total) }, [
        el("span", { cls: "bar-label mono", text: label(it) }),
        el("span", { cls: "bar-track", "aria-hidden": "true" }, [fill]),
        el("span", { cls: "bar-value mono", text: text })
      ]);
    }));
  }

  function block(title, body, field, data, note) {
    return el("article", { cls: "m-block" }, [el("h3", { text: title })].concat(note ? [el("p", { cls: "muted", text: note })] : [])
      .concat([body, src(field, data)]));
  }

  function empty(text) { return el("p", { cls: "muted", text: text + ": " + NM + "." }); }

  function policyBlock(data) {
    var items = data.policy_types || [];
    return block("Policy types", items.length ? bars(items, function (it) { return it.type; }, "models", "Models per policy type")
      : empty("Policy types"), "policy_types", data);
  }

  function cameraBlock(data) {
    var items = (data.camera_count || []).map(function (p) { return { k: p[0], n: p[1] }; });
    return block("Cameras per model", items.length ? bars(items, function (it) { return it.k + (it.k === 1 ? " camera" : " cameras"); },
      "models", "Models per camera count") : empty("Camera counts"), "camera_counts", data);
  }

  function checkpointBlock(data) {
    var items = data.base_checkpoints || [];
    var body = items.length ? el("ol", { cls: "m-list" }, items.map(function (b) {
      return el("li", {}, [el("a", { cls: "r-id", href: HF_MODEL + encodeURI(b.id), rel: "noopener", text: b.id }),
        el("span", { cls: "r-meta", text: fmtInt(b.n) + (b.n === 1 ? " fine-tune" : " fine-tunes") })]);
    })) : empty("Base checkpoints");
    return block("Top base checkpoints", body, "top_base_checkpoints", data, "By number of fine-tunes on the Hub.");
  }

  function datasetBlock(data) {
    var items = data.training_datasets || [];
    var body = items.length ? el("ol", { cls: "m-list" }, items.map(function (d) {
      var kids = [el("a", { cls: "r-id", href: RC.HF + encodeURI(d.id), rel: "noopener", text: d.id }),
        el("span", { cls: "r-meta", text: fmtInt(d.n) + (d.n === 1 ? " model" : " models") })];
      if (d.in_census) {
        var link = el("a", { cls: "r-partners", href: "?q=" + encodeURIComponent(d.id) + "#explore", text: "in the census →" });
        link.addEventListener("click", function (e) {
          e.preventDefault();
          RC.showDataset(d.id);
          RC.showView("explore");
        });
        kids.push(link);
      }
      return el("li", {}, kids);
    })) : empty("Training datasets");
    return block("Top training datasets", body, "top_train_datasets", data, "By number of models trained on each dataset.");
  }

  function measured(data) {
    var line = "Source: " + data.source + (data.source_generated ? " (generated " + data.source_generated + ")" : "") +
      " · built " + (data.generated || "?") + " · scope: " + (data.scope || NM);
    return [
      el("p", { cls: "trust-line mono", text: line }),
      headline(data),
      el("div", { cls: "m-grid" }, [policyBlock(data), cameraBlock(data), checkpointBlock(data), datasetBlock(data)]),
      el("p", { cls: "muted", text: "How well these models perform: not measured." })
    ];
  }

  /* resolves once the view has filled its tab count: deep links wait for it (the tab row can change height) */
  var modelsDone = null;
  RC.modelsLoaded = new Promise(function (resolve) { modelsDone = resolve; });

  function boot(data) {
    var host = $("models-body");
    RC.clear(host);
    if (!data || data.measured !== true) {
      host.appendChild(notMeasured(data));
      $("tab-models-n").textContent = "not measured";
    } else {
      measured(data).forEach(function (n) { host.appendChild(n); });
      $("tab-models-n").textContent = isNum(data.listed) ? fmtInt(data.listed) : "";
    }
    modelsDone();
  }

  document.addEventListener("DOMContentLoaded", function () {
    Promise.all([RC.getJSON("data/models.min.json"), RC.census]).then(function (res) { boot(res[0]); });
  });
})();
