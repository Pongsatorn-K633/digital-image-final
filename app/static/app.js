// Stage 1 demo page. Talks to app/server.py: /api/state, /api/thumb, /api/inspect, /api/rebuild.
"use strict";

const $ = (sel) => document.querySelector(sel);
const num = (x) => (x == null ? "—" : Number(x).toLocaleString("en-US"));
const f2 = (x) => (x == null ? "—" : Number(x).toFixed(2));
const SVG = "http://www.w3.org/2000/svg";
const C = { normal: "#257de0", defect: "#f47230", ink: "#1f2328", ink3: "#6f7680", line: "#d5d9de", bad: "#b91c1c",
  falsebox: "#d97706", found: "#16a34a", missed: "#c026d3" };

let S = null;          // /api/state
let tau = null;        // current threshold (slider)
let tauSaved = null;   // threshold from the tuning step
let domain = [0.8, 2.4];
let last = null;       // last inspection result
let busy = false;

async function api(path, opts) {
  const r = await fetch(path, opts);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.detail || `${r.status} ${r.statusText}`);
  return body;
}

function el(tag, attrs = {}, parent) {
  const isSvg = ["svg", "g", "line", "rect", "circle", "text", "title"].includes(tag);
  const n = isSvg ? document.createElementNS(SVG, tag) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "text") n.textContent = v; else n.setAttribute(k, v);
  }
  if (parent) parent.appendChild(n);
  return n;
}

// "text <code>data/stage1/…</code> text": shows which step folder the images come from
const dir = (group) => `${S.data_dir}/${group}`;
function setWithDir(node, before, path, after = "") {
  node.replaceChildren(before, el("code", { class: "dir", text: path }), after);
}

// ---- status ---------------------------------------------------------------------------
function setStatus(text, kind) {
  const s = $("#status");
  s.textContent = text;
  s.className = "status" + (kind ? " " + kind : "");
}

// ---- 1 fit ------------------------------------------------------------------------------
function renderFit() {
  const f = S.fit;
  const g = $("#fit-gallery");
  g.replaceChildren();
  f.images.forEach((id) => el("img", { src: `/api/thumb/${id}?kind=aligned&w=200`, alt: `Normal carton ${id}`,
    loading: "lazy", width: 200, height: 137 }, g));
  $("#fit-count").textContent = `${f.images.length} normal cartons`;
  $("#fit-dir").textContent = dir(S.groups[0]);
  const [gh, gw] = f.patch_grid || [null, null];
  $("#st-grid").textContent = gh ? num(gh * gw) : "—";
  $("#st-grid-txt").textContent = gh
    ? `patch vectors per carton (${gh} × ${gw} patches of 8 × 8 px), 1,024 numbers each, from a frozen ImageNet WideResNet-50-2`
    : "patch vectors per carton";
  $("#st-pool").textContent = num(f.n_vectors);
  $("#st-pool-txt").textContent = `vectors from all ${f.images.length} normal cartons`;
  $("#st-bank").textContent = f.bank ? num(f.bank[0]) : "—";
  $("#st-bank-txt").textContent = f.bank
    ? `vectors kept by the greedy coreset: the “normal memory” (${f.bank_mb} MB)` : "vectors in the memory bank";
  $("#bank-state").innerHTML = S.loaded
    ? `<b>Memory bank ready</b>: ${S.source}.` + (f.fit_seconds ? ` Building it took ${Math.round(f.fit_seconds)} s on ${f.device}.` : "")
    : "<b>No memory bank yet.</b> Press Rebuild (or run <code>python scripts/stage1_patchcore.py</code>).";
  $("#rebuild").textContent = `Rebuild from the ${f.images.length} normal cartons`;
}

async function startRebuild() {
  if (busy) return;
  setBusy(true);
  const p = $("#progress");
  p.hidden = false; p.classList.remove("error");
  try { await api("/api/rebuild", { method: "POST" }); } catch (e) { showProgressError(e.message); setBusy(false); return; }
  pollRebuild();
}

async function pollRebuild() {
  let r;
  try { r = await api("/api/rebuild"); } catch (e) { showProgressError(e.message); setBusy(false); return; }
  const bar = $("#progress-bar");
  if (r.total) { bar.max = r.total; bar.value = r.done; } else { bar.removeAttribute("value"); }
  $("#progress-text").textContent = r.total ? `${r.phase} (${r.done} / ${r.total})` : `${r.phase}…`;
  if (r.running) { setTimeout(pollRebuild, 800); return; }
  if (r.error) { showProgressError(r.error); setBusy(false); return; }
  bar.max = 1; bar.value = 1;
  $("#progress-text").textContent = `Done in ${Math.round(r.seconds)} s. τ was placed again from the tuning cartons.`;
  await loadState();
  setBusy(false);
}

function showProgressError(msg) {
  $("#progress").classList.add("error");
  $("#progress-text").textContent = `Rebuild failed: ${msg}`;
}

// ---- 2 tune -------------------------------------------------------------------------------
// The plot is drawn in real pixels (viewBox = rendered width) so text stays readable on phones.
let PX = { W: 1000, left: 120, right: 970, top: 34, rowN: 78, rowD: 132, axis: 170, narrow: false };
const xOf = (v) => PX.left + ((v - domain[0]) / (domain[1] - domain[0])) * (PX.right - PX.left);

function plotGeometry(svg) {
  const W = Math.max(300, Math.round(svg.getBoundingClientRect().width || 1000));
  const narrow = W < 560;
  return { W, left: narrow ? 84 : 120, right: W - (narrow ? 16 : 30), top: 34, rowN: 78, rowD: 132, axis: 170, narrow };
}

function computeDomain() {
  const vals = [...S.tune, ...S.test].map((p) => p.score).filter((v) => v != null);
  if (S.tau != null) vals.push(S.tau);
  if (!vals.length) return;
  const lo = Math.min(...vals), hi = Math.max(...vals), pad = (hi - lo) * 0.06;
  domain = [lo - pad, hi + pad];
}

function drawPlot() {
  const svg = $("#plot");
  PX = plotGeometry(svg);
  svg.setAttribute("viewBox", `0 0 ${PX.W} 220`);
  const wrap = $(".slider-wrap");  // line the slider up with the x-axis (11 px = half the thumb)
  wrap.style.paddingLeft = `${PX.left - 11}px`;
  wrap.style.paddingRight = `${PX.W - PX.right - 11}px`;
  [...svg.querySelectorAll("g")].forEach((n) => n.remove());
  const g = el("g", {}, svg);
  // flagged region (right of tau)
  const xt = xOf(tau);
  el("rect", { x: xt, y: PX.top - 8, width: Math.max(0, PX.right - xt), height: PX.axis - PX.top + 8, fill: C.bad, opacity: 0.06 }, g);
  // axis + ticks
  el("line", { x1: PX.left, x2: PX.right, y1: PX.axis, y2: PX.axis, stroke: C.line, "stroke-width": 1.5 }, g);
  const step = PX.narrow ? 0.4 : 0.2;
  for (let t = Math.ceil(domain[0] / step) * step; t <= domain[1]; t += step) {
    const x = xOf(t);
    el("line", { x1: x, x2: x, y1: PX.top, y2: PX.axis, stroke: "#eef0f2", "stroke-width": 1 }, g);
    el("text", { x, y: PX.axis + 20, "text-anchor": "middle", "font-size": 13, fill: C.ink3, text: t.toFixed(1) }, g);
  }
  el("text", { x: (PX.left + PX.right) / 2, y: PX.axis + 40, "text-anchor": "middle", "font-size": 12.5, fill: C.ink3,
    text: PX.narrow ? "anomaly score (most unusual patch)"
      : "anomaly score (distance of the most unusual patch to its nearest normal patch)" }, g);
  // row labels
  const nN = S.tune.filter((p) => p.label === "normal").length, nD = S.tune.length - nN;
  const fs = PX.narrow ? 13 : 15;
  el("text", { x: PX.left - 12, y: PX.rowN + 5, "text-anchor": "end", "font-size": fs, fill: C.ink, text: `normal (${nN})` }, g);
  el("text", { x: PX.left - 12, y: PX.rowD + 5, "text-anchor": "end", "font-size": fs, fill: C.ink, text: `defect (${nD})` }, g);
  // dots
  S.tune.forEach((p, i) => {
    if (p.score == null) return;
    const isD = p.label !== "normal";
    const jitter = ((i * 37) % 11 - 5) * 2.4;
    const c = el("circle", { class: "dot", cx: xOf(p.score), cy: (isD ? PX.rowD : PX.rowN) + jitter, r: PX.narrow ? 6.5 : 8,
      fill: isD ? C.defect : C.normal }, g);
    el("title", { text: `${p.image} · ${p.label} · score ${p.score.toFixed(3)}` }, c);
  });
  // tau line
  el("line", { x1: xt, x2: xt, y1: PX.top - 8, y2: PX.axis, stroke: C.ink, "stroke-width": 2, "stroke-dasharray": "6 5" }, g);
  const long = !PX.narrow && xt < PX.right - 230;
  const right = xt < PX.right - (long ? 230 : 70);
  el("text", { x: xt + (right ? 8 : -8), y: PX.top + 6, "text-anchor": right ? "start" : "end", "font-size": 14,
    "font-weight": 700, fill: C.ink, text: `τ = ${tau.toFixed(2)}${long ? "  → flagged as anomaly" : ""}` }, g);
}

function updateTune() {
  const tn = S.tune.filter((p) => p.label === "normal" && p.score != null);
  const td = S.tune.filter((p) => p.label !== "normal" && p.score != null);
  const caught = td.filter((p) => p.score >= tau).length;
  const fa = tn.filter((p) => p.score >= tau).length;
  $("#r-tau").textContent = `τ = ${tau.toFixed(2)}`;
  const rc = $("#r-caught"), rf = $("#r-fa");
  rc.textContent = `${caught} / ${td.length}`; rc.classList.toggle("warn", caught < td.length);
  rf.textContent = `${fa} / ${tn.length}`; rf.classList.toggle("warn", fa > 0);
  const missed = td.length - caught;
  let msg;
  if (!missed && !fa) msg = "τ sits in the gap: every defective carton is caught and no normal carton is flagged.";
  else if (missed && !fa) msg = `τ is too high: ${missed} defective carton${missed > 1 ? "s" : ""} would pass as normal and never reach Stage 2.`;
  else if (!missed && fa) msg = `τ is low: every defect is still caught, but ${fa} normal carton${fa > 1 ? "s" : ""} would be flagged (false alarm${fa > 1 ? "s" : ""}). Stage 2 can still veto them.`;
  else msg = `${missed} missed defect${missed > 1 ? "s" : ""} and ${fa} false alarm${fa > 1 ? "s" : ""}.`;
  $("#tune-explain").textContent = msg;
  $("#reset").textContent = `Reset to τ = ${tauSaved.toFixed(2)} (middle of the gap)`;
  $("#reset").disabled = Math.abs(tau - tauSaved) < 1e-9;
  drawPlot();
  if (last) renderDecision();
}

function renderTune() {
  const nN = S.tune.filter((p) => p.label === "normal").length;
  setWithDir($("#tune-count"), `${nN} normal + ${S.tune.length - nN} defect cartons from `, dir("2_tune"), " (normal/, defect/)");
  const s = $("#tau");
  s.min = domain[0].toFixed(3); s.max = domain[1].toFixed(3); s.value = tau;
  const m = S.test_metrics;
  const b = S.box;
  $("#box-note").textContent = b
    ? `Per patch (for the boxes in step 3): from every patch of the ${nN} tune normals, ` +
      `a seed line ${f2(b.seed)} (only 1 normal patch in 10,000 is higher) and a grow line ${f2(b.grow)} ` +
      `(1 in 1,000); a region of the smoothed map grows from a seed patch (raw score, before the blur) down to the grow line, one box per region` +
      (b.merge_px ? `, and regions closer than ${b.merge_px} px are joined.` : ".")
    : "Per patch: no box lines yet (run scripts/stage1_patchcore.py once to save the patch maps).";
  $("#test-note").textContent = m
    ? `Final test with τ = ${f2(S.tau_saved)} (${m.n_normal} held-out normal + ${m.n_defect} defective, used once): ` +
      `AUROC ${f2(m.auroc)} · ${m.tp} / ${m.n_defect} defective cartons caught · ${m.fp} / ${m.n_normal} false alarms.`
    : "";
  const bt = S.box_test;
  if (bt) {
    const pc = bt.per_class || {}, cls = (c) => (pc[c] ? `${c} ${pc[c].found} / ${pc[c].n}` : null);
    const found = Math.round(bt.found * bt.n_labels);
    $("#test-note").textContent += ` Boxes on the same test cartons, against ${bt.n_labels} hand-labelled defects: ` +
      `${found} / ${bt.n_labels} found (${Math.round(100 * bt.found)} %; ` + [cls("scratch"), cls("ink")].filter(Boolean).join(", ") +
      `) · ${Math.round(100 * bt.precision)} % of the ${bt.n_boxes} boxes hold a real defect · ` +
      `${f2(bt.false_boxes_per_defect_carton)} false boxes per defective carton · ${f2(bt.false_boxes_per_normal_carton)} per normal carton.`;
  }
  updateTune();
}

// ---- 3 inspect --------------------------------------------------------------------------
function renderPicker() {
  const fill = (box, list) => {
    box.replaceChildren();
    list.forEach((p) => {
      const b = el("button", { type: "button", class: "pick", "data-id": p.image, "aria-pressed": "false",
        "aria-label": `Inspect ${p.image} (${p.label})` }, box);
      el("img", { src: `/api/thumb/${p.image}?kind=raw&w=160`, alt: "", width: 160, height: 134 }, b);
      el("span", { text: p.image }, b);
      b.addEventListener("click", () => inspectKnown(p.image));
    });
  };
  const normals = S.test.filter((p) => p.label === "normal"), defects = S.test.filter((p) => p.label !== "normal");
  fill($("#picks-normal"), normals);
  fill($("#picks-defect"), defects);
  setWithDir($("#g-normal"), `Held-out normal (${normals.length}) `, dir(normals[0] ? normals[0].folder : ""));
  setWithDir($("#g-defect"), `Cam2 Test, all defective (${defects.length}) `, dir(defects[0] ? defects[0].folder : ""));
}

function setBusy(on) {
  busy = on;
  document.querySelectorAll(".pick, #rebuild").forEach((b) => (b.disabled = on));
  $("label[for=upload]").classList.toggle("disabled", on);
  $("#upload").disabled = on;
}

function markPicked(id) {
  document.querySelectorAll(".pick").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.id === id)));
}

async function run(label, call, pickedId) {
  if (busy) return;
  if (!S.loaded) { showResultError("No memory bank yet. Build it in step 1 first."); return; }
  setBusy(true);
  markPicked(pickedId);
  const box = $("#result");
  box.innerHTML = `<p class="loading">Inspecting ${label}: aligning, turning ${num(gridSize())} patches into vectors, comparing each with ${num(S.fit.bank && S.fit.bank[0])} normal ones…</p>`;
  try { last = await call(); renderResult(); }
  catch (e) { last = null; showResultError(e.message); }
  finally { setBusy(false); }
}

const gridSize = () => (S.fit.patch_grid ? S.fit.patch_grid[0] * S.fit.patch_grid[1] : null);
const inspectKnown = (id) => run(id, () => api(`/api/inspect/${id}`, { method: "POST" }), id);

function inspectUpload(file) {
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  run(file.name, () => api("/api/inspect-upload", { method: "POST", body: fd }), null);
}

function showResultError(msg) {
  $("#result").innerHTML = "";
  el("p", { class: "err", text: `Could not inspect this carton. ${msg}` }, $("#result"));
}

function renderResult() {
  const r = last, box = $("#result");
  box.replaceChildren();
  const head = el("div", { class: "res-head" }, box);
  el("h3", { text: r.name }, head);
  const from = r.truth ? `${dir(r.source)}/${r.name}.bmp` : r.source;  // known carton: its step folder
  el("span", { text: r.truth ? `${from} · label: ${r.truth}` : `${from} · no label` }, head);
  const steps = el("div", { class: "steps" }, box);
  const fig = (src, cap, alt) => {
    const f = el("figure", {}, steps);
    el("img", { src, alt }, f);
    el("figcaption", { text: cap }, f);
  };
  fig(r.images.original, "1 · Original photo (2448 × 2048)", `Original photo of ${r.name}`);
  el("span", { class: "arr", "aria-hidden": "true", text: "→" }, steps);
  fig(r.images.aligned, "2 · Aligned + flat-field (what the CNN sees)", `Aligned carton ${r.name}`);
  el("span", { class: "arr", "aria-hidden": "true", text: "→" }, steps);
  fig(r.images.heat, `3 · Where it looks unusual (red = far from every normal patch; outline = patch ≥ τ ${r.tau_outline.toFixed(2)})`,
    `Heat-map of ${r.name}`);
  el("div", { class: "decision", id: "decision" }, box);
  el("div", { class: "boxes-view", id: "boxes-view" }, box);
  renderDecision();
}

// Step 3, last part: boxes from the heat-map, only for a flagged carton (follows the τ slider)
function renderBoxes() {
  const r = last, v = $("#boxes-view");
  if (!v) return;
  v.replaceChildren();
  const head = el("div", { class: "bx-head" }, v);
  el("h4", { text: "Where to look: boxes" }, head);
  if (!r.box_rule) {
    el("p", { class: "bx-note", text: "No box settings: run scripts/stage1_patchcore.py once to save the patch maps." }, v);
    return;
  }
  if (r.score < tau) {
    el("span", { text: "Skipped: the carton is normal, so nothing is boxed or sent on." }, head);
    return;
  }
  const n = r.boxes.length, L = r.labels;
  el("span", { text: `${n} suspect box${n === 1 ? "" : "es"} → each crop goes to Stage 2 (real or false box?), then Stage 2.2 (ink, scratch or both)` }, head);
  if (L) {  // a hand-labelled carton: compare with the labels, as in scripts/eval_boxes.py
    const nf = L.filter((g) => g.found).length, nfalse = r.boxes.filter((b) => !b.real).length;
    const sum = el("p", { class: "bx-sum" }, v);
    sum.innerHTML = `Hand labels: <b>${nf} / ${L.length}</b> defects found` +
      (nf < L.length ? ` (<b class="miss">${L.length - nf} missed</b>)` : "") +
      ` · <b>${nfalse}</b> false box${nfalse === 1 ? "" : "es"} (no label inside)`;
    const lg = el("p", { class: "bx-legend" }, v);
    lg.innerHTML = `<i style="border-color:${C.bad}"></i>our box &nbsp; <i class="dash" style="border-color:${C.falsebox}"></i>false box` +
      ` &nbsp; <i class="thin" style="border-color:${C.found}"></i>label, found &nbsp; <i style="border-color:${C.missed}"></i>label, missed`;
  }
  const body = el("div", { class: "bx-body" }, v);
  const fig = el("figure", { class: "bx-fig" }, body);
  el("img", { src: r.images.aligned, alt: `Aligned carton ${r.name} with ${n} boxes` }, fig);
  const [W, H] = r.size;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none", "aria-hidden": "true" }, fig);
  (L || []).forEach((l) => {  // labels under the boxes: thin green when found, thick magenta when missed
    const g = el("g", {}, svg);
    el("title", { text: `Label: ${l.name}, ${l.found ? "found" : "missed"}` }, g);
    el("rect", { x: l.x, y: l.y, width: l.w, height: l.h, fill: "none", stroke: l.found ? C.found : C.missed,
      "stroke-width": l.found ? 5 : 12 }, g);
  });
  r.boxes.forEach((b, i) => {
    const col = b.real === false ? C.falsebox : C.bad;
    const g = el("g", {}, svg);
    el("title", { text: `Box ${i + 1}: peak ${b.score.toFixed(2)}, ${b.w} × ${b.h} px` + (b.real === false ? " · false box (no label inside)" : "") }, g);
    el("rect", { x: b.x, y: b.y, width: b.w, height: b.h, fill: "none", stroke: "#fff", "stroke-width": 14 }, g);
    el("rect", { x: b.x, y: b.y, width: b.w, height: b.h, fill: "none", stroke: col, "stroke-width": 7,
      ...(b.real === false ? { "stroke-dasharray": "28 16" } : {}) }, g);
    const ty = b.y > 70 ? b.y - 8 : b.y + b.h + 62;
    el("text", { x: b.x, y: ty, "font-size": 56, "font-weight": 700, fill: col, stroke: "#fff", "stroke-width": 10,
      "paint-order": "stroke", text: String(i + 1) }, g);
  });
  const crops = el("div", { class: "bx-crops", role: "list", "aria-label": "Crops sent to Stage 2" }, body);
  r.boxes.forEach((b, i) => {
    const f = el("figure", { role: "listitem" }, crops);
    el("img", { src: b.crop, alt: `Crop ${i + 1} of ${r.name}` }, f);
    el("figcaption", { text: `${i + 1} · peak ${b.score.toFixed(2)}` + (b.real === false ? " · false" : "") }, f);
  });
  const k = r.box_rule;
  el("p", { class: "bx-note", text: `Box lines from step 2 (10 tune normals, no labels): keep regions above ${k.grow.toFixed(2)} ` +
    `(1 normal patch in 1,000) that hold a patch scoring ${k.seed.toFixed(2)} or more before the blur (1 in 10,000); one box per region` +
    (k.merge_px ? `, regions closer than ${k.merge_px} px joined. ` : ". ") +
    "Extra boxes are expected: Stage 2 removes them." }, v);
}

function renderDecision() {
  const r = last, d = $("#decision");
  if (!d) return;
  d.replaceChildren();
  const anomaly = r.score >= tau;
  // score bar on the same scale as step 2, drawn in real pixels
  const svg = el("svg", { class: "scorebar", role: "img",
    "aria-label": `Score ${r.score.toFixed(2)} against threshold ${tau.toFixed(2)}` }, d);
  const W = Math.max(260, Math.round(svg.getBoundingClientRect().width || 800));
  svg.setAttribute("viewBox", `0 0 ${W} 86`);
  const lo = Math.min(domain[0], r.score - 0.05), hi = Math.max(domain[1], r.score + 0.05);
  const x = (v) => 20 + ((v - lo) / (hi - lo)) * (W - 40);
  el("rect", { x: 20, y: 34, width: x(tau) - 20, height: 14, rx: 7, fill: "#ecf7ef" }, svg);
  el("rect", { x: x(tau), y: 34, width: W - 20 - x(tau), height: 14, rx: 7, fill: "#fbeded" }, svg);
  el("line", { x1: x(tau), x2: x(tau), y1: 22, y2: 60, stroke: C.ink, "stroke-width": 2, "stroke-dasharray": "5 4" }, svg);
  el("text", { x: x(tau), y: 78, "text-anchor": "middle", "font-size": 14, fill: C.ink, text: `τ = ${tau.toFixed(2)}` }, svg);
  el("text", { x: 20, y: 78, "font-size": 13, fill: C.ink3, text: "← normal" }, svg);
  el("text", { x: W - 20, y: 78, "text-anchor": "end", "font-size": 13, fill: C.ink3, text: "anomaly →" }, svg);
  el("circle", { cx: x(r.score), cy: 41, r: 11, fill: anomaly ? C.bad : "#15803d", stroke: "#fff", "stroke-width": 3 }, svg);
  el("text", { x: x(r.score), y: 16, "text-anchor": "middle", "font-size": 15, "font-weight": 700, fill: C.ink,
    text: `score ${r.score.toFixed(2)}` }, svg);

  const v = el("div", { class: `verdict ${anomaly ? "anomaly" : "normal"}` }, d);
  el("b", { text: anomaly ? "✕ ANOMALY" : "✓ NORMAL" }, v);
  el("span", { text: anomaly ? "box the suspect regions and send them to Stage 2" : "count as Negative +1" }, v);

  const facts = el("p", { class: "facts" }, d);
  facts.innerHTML = `<span>score <b>${r.score.toFixed(3)}</b> ${anomaly ? "≥" : "<"} τ <b>${tau.toFixed(3)}</b></span>` +
    `<span>time <b>${r.seconds.preprocess.toFixed(2)} s</b> align + <b>${r.seconds.model.toFixed(2)} s</b> model</span>`;
  if (r.truth) {
    const ok = anomaly === (r.truth !== "normal");
    el("span", { class: ok ? "match" : "mismatch", text: ok ? `✓ matches the label (${r.truth})` : `✕ does not match the label (${r.truth})` }, facts);
  }
  renderBoxes();
}

// ---- boot -------------------------------------------------------------------------------
async function loadState() {
  S = await api("/api/state");
  tauSaved = S.tau;
  tau = S.tau ?? 1;
  computeDomain();
  renderFit();
  if (S.tau != null) renderTune();
  renderPicker();
  setStatus(S.loaded ? `Model ready on ${S.fit.device || "this computer"} · memory bank loaded` : "No memory bank yet: build it in step 1",
    S.loaded ? "ready" : "");
  if (last) renderResult();
}

async function boot() {
  $("#tau").addEventListener("input", (e) => { tau = Number(e.target.value); updateTune(); });
  $("#reset").addEventListener("click", () => { tau = tauSaved; $("#tau").value = tau; updateTune(); });
  $("#rebuild").addEventListener("click", startRebuild);
  $("#upload").addEventListener("change", (e) => { inspectUpload(e.target.files[0]); e.target.value = ""; });
  let t;
  window.addEventListener("resize", () => {
    clearTimeout(t);
    t = setTimeout(() => { if (S && tau != null) { drawPlot(); if (last) renderDecision(); } }, 150);
  });
  try { await loadState(); }
  catch (e) { setStatus(`Cannot reach the model server (${e.message}). Is python app/server.py running?`, "error"); return; }
  const r = await api("/api/rebuild").catch(() => null);
  if (r && r.running) { setBusy(true); $("#progress").hidden = false; pollRebuild(); }
}

boot();
