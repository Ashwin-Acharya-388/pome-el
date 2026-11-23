"use strict";
/* Factory Structure Advisor — vanilla JS front end for the FastAPI backend in api.py */

const SHAPES = ["pyramid", "column", "diamond", "contract_hollow"];
const NAME = { pyramid: "Pyramid", column: "Column", diamond: "Diamond", contract_hollow: "Contract-hollow" };
const DESC = {
  pyramid: "wide production base, thin supervisory layer",
  column: "balanced layers",
  diamond: "thicker supervisory, technical and support middle",
  contract_hollow: "production base relies heavily on contract workers",
};
const LOG_MEASURES = new Set(["gva_pp", "output_pp"]);
const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const col = (s) => `var(--${s})`;
const fmt = (x, d = 3) => {
  if (x === null || x === undefined || Number.isNaN(x)) return "—";
  if (Math.abs(x) < 0.5 * 10 ** -d) return (0).toFixed(d);
  return (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(d);
};
const pct = (x) => (x === null || x === undefined ? "" : `≈ ${(Math.exp(x) - 1) >= 0 ? "+" : "−"}${Math.abs((Math.exp(x) - 1) * 100).toFixed(0)}%`);
const fnum = (x, d = 2) => (x === null || x === undefined ? "—" : Number(x).toLocaleString(undefined, { maximumFractionDigits: d }));

let FORM = null;
let RULE = null;

async function api(path, opts) {
  const r = await fetch(path, opts);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail || j));
  return j;
}

/* ---------------- form ---------------- */
function buildForm(spec) {
  const form = $("#form");
  form.innerHTML = "";
  const byBlock = {};
  spec.fields.forEach((f) => (byBlock[f.block] = byBlock[f.block] || []).push(f));
  Object.entries(spec.blocks).forEach(([b, title], i) => {
    const fs = byBlock[b] || [];
    if (!fs.length) return;
    const det = document.createElement("details");
    det.className = "block";
    if (i < 4) det.open = true;
    det.innerHTML = `<summary>${esc(title)}</summary><div class="fields"></div>`;
    const box = $(".fields", det);
    fs.forEach((f) => {
      const id = `f_${f.key}`;
      let input;
      if (f.options) {
        const opts = Object.entries(f.options).sort((a, b) => (f.type === "year" ? b[0] - a[0] : a[1].localeCompare(b[1])))
          .map(([v, l]) => `<option value="${esc(v)}">${esc(f.type === "year" ? l : `${v} – ${l}`)}</option>`).join("");
        input = `<select id="${id}" name="${esc(f.key)}">${f.type === "year" ? "" : '<option value="">—</option>'}${opts}</select>`;
      } else {
        const step = f.type === "pct" ? "0.01" : "any";
        const ph = { money: "Rs", count: "persons", qty: "kWh", pct: "%", int: "" }[f.type] || "";
        input = `<input id="${id}" name="${esc(f.key)}" type="number" step="${step}" min="0" inputmode="decimal" placeholder="${ph}">`;
      }
      const div = document.createElement("div");
      div.className = "field";
      div.innerHTML = `<label for="${id}"><span class="code">${esc(f.key)}</span>${esc(f.label)}${f.required ? ' <span class="req" title="required">●</span>' : ""}</label>${input}${f.help ? `<div class="help">${esc(f.help)}</div>` : ""}`;
      box.appendChild(div);
    });
    form.appendChild(det);
  });
}

function readForm() {
  const rec = {};
  FORM.fields.forEach((f) => {
    const el = document.getElementById(`f_${f.key}`);
    if (el && el.value !== "") rec[f.key] = Number(el.value);
  });
  return rec;
}

function fillForm(rec) {
  FORM.fields.forEach((f) => {
    const el = document.getElementById(`f_${f.key}`);
    if (!el) return;
    el.value = rec[f.key] ?? (f.type === "year" ? el.value : "");
  });
}

function setStatus(msg, err = false, busy = false) {
  const s = $("#status");
  s.className = "status" + (err ? " err" : "");
  s.innerHTML = (busy ? '<span class="spinner"></span>' : "") + esc(msg);
}

/* ---------------- rendering helpers ---------------- */
function meter(value, marks, zones, ticks) {
  const pos = (x) => `${Math.max(0, Math.min(1, x)) * 100}%`;
  return `<div class="meter">${zones.map((z) => `<div class="zone" style="left:${pos(z[0])};width:calc(${pos(z[1])} - ${pos(z[0])});background:${z[2]};opacity:.22"></div>`).join("")}
    ${marks.filter((m) => m[2] === undefined || m[2] >= 0.09).map((m) => `<div class="lab" style="left:${pos(m[0])}">${esc(m[1])}</div>`).join("")}
    ${ticks.map((t) => `<div class="tick" style="left:${pos(t)}">${t.toFixed(2)}</div>`).join("")}
    <div class="mark" style="left:${pos(value)}" title="${value.toFixed(3)}"></div></div>`;
}

function shapeRows(res) {
  const m = res.decision_measure;
  const out = res.predicted_outcomes_by_shape[m];
  const gain = res.gain_vs_current;
  const minN = RULE?.min_comparable ?? 30;
  const minG = RULE?.min_gain ?? 0.05;
  let lo = -minG, hi = minG;
  SHAPES.forEach((s) => { lo = Math.min(lo, gain[s].interval[0], gain[s].gain); hi = Math.max(hi, gain[s].interval[1], gain[s].gain); });
  const pad = (hi - lo) * 0.08; lo -= pad; hi += pad;
  const p = (x) => `${((x - lo) / (hi - lo)) * 100}%`;
  return `<div class="shape-rows">${SHAPES.map((s) => {
    const o = out[s], g = gain[s], n = res.n_comparable_by_shape[s];
    const isCur = s === res.current_shape;
    const cls = ["srow", isCur ? "current" : "", n < minN ? "muted" : ""].join(" ");
    const gtxt = isCur ? "<small>reference</small>" :
      `${fmt(g.gain)}<small>${LOG_MEASURES.has(m) ? pct(g.gain) + " · " : ""}from ${fmt(g.interval[0], 2)}</small>`;
    return `<div class="${cls}">
      <div class="name"><span class="dot" style="background:${col(s)}"></span>${NAME[s]}</div>
      <div class="track" title="gain ${g.gain.toFixed(3)} (interval ${g.interval[0].toFixed(3)} to ${g.interval[1].toFixed(3)}); predicted level ${o.predicted.toFixed(3)}; ${n} comparable factories">
        <div class="zero" style="left:${p(0)}"></div>
        <div class="zero" style="left:${p(minG)};border-left:1px dashed var(--muted);background:none"></div>
        ${isCur ? "" : `<div class="ci" style="left:${p(g.interval[0])};width:calc(${p(g.interval[1])} - ${p(g.interval[0])});background:${col(s)};opacity:.55;height:8px;top:7px"></div>`}
        <div class="pt" style="left:${p(g.gain)};background:${col(s)}"></div>
      </div>
      <div class="val">${gtxt}</div></div>`;
  }).join("")}</div>
  <div class="legend"><span>● predicted gain vs your current shape · bar = ${((RULE?.interval_level ?? 0.9) * 100).toFixed(0)}% uncertainty interval</span>
  <span>solid line = 0 · dashed line = minimum gain ${minG}</span></div>`;
}

function shapBars(rows, unit = "") {
  const max = Math.max(1e-9, ...rows.map((r) => Math.abs(r.shap)));
  return `<div class="shap">${rows.map((r) => {
    const w = (Math.abs(r.shap) / max) * 50;
    const side = r.shap >= 0 ? `left:50%;width:${w}%` : `left:${50 - w}%;width:${w}%`;
    const v = r.value === null || r.value === undefined ? "" : `<small>value: ${esc(typeof r.value === "number" ? fnum(r.value, 3) : NAME[r.value] || r.value)}</small>`;
    return `<div class="shap-row"><div class="lbl" title="${esc(r.feature)}">${esc(r.label)}${v}</div>
      <div class="bar"><span class="${r.shap >= 0 ? "pos" : "neg"}" style="${side}"></span></div>
      <div class="num">${fmt(r.shap)}${unit}</div></div>`;
  }).join("")}</div>`;
}

/* ---------------- results ---------------- */
function render(res) {
  const R = $("#results");
  const m = res.decision_measure;
  const mlabel = res.measures[m].label;
  const cur = res.current_shape;
  const tgt = res.target_shape;
  const alt = res.explained_alternative;
  const st = res.structure, rule = res.shape_rule;
  const move = res.recommendation === "MOVE_TO";
  const g = move ? res.gain_vs_current[tgt] : null;

  const verdict = `<div class="verdict ${move ? "move" : ""}">
    <div class="kicker">Recommendation</div>
    <h2>${move ? `Move toward <span style="color:${col(tgt)}">${NAME[tgt]}</span>` : `Stay a <span style="color:${col(cur)}">${NAME[cur]}</span>`}</h2>
    <p>${move ? `Comparable factories with a <b>${DESC[tgt]}</b> are associated with <b>${fmt(g.gain)}</b> higher ${esc(mlabel)} (${pct(g.gain)}), with the uncertainty interval starting at ${fmt(g.interval[0])}.`
      : `No other shape clears all three tests: a gain of at least ${RULE ? RULE.min_gain : "0.05"}, an uncertainty interval above zero, and at least ${RULE ? RULE.min_comparable : 30} comparable factories with that shape.`}</p>
    <ul class="reasons">${res.reasons.map((r) => `<li>${esc(r)}</li>`).join("")}</ul></div>`;

  const warn = res.warnings?.length ? `<div class="callout warn"><b>Check your input</b><ul>${res.warnings.map((w) => `<li>${esc(w)}</li>`).join("")}</ul></div>` : "";

  const current = `<div class="card"><h3>Your current shape: <span class="chip" style="color:${col(cur)}"><span class="dot" style="background:${col(cur)}"></span>${NAME[cur]}</span></h3>
    <p class="note">${DESC[cur]}. Decided by the frozen rule for industry group <code>${esc(rule.group)}</code> (cut-offs fitted on 2016-19).</p>
    <dl class="kv"><dt>Persons engaged</dt><dd>${fnum(res.persons, 0)}</dd>
      <dt>Base share</dt><dd>${st.base_share.toFixed(3)} <small>(production workers ÷ workers + supervisory + other)</small></dd>
      <dt>Contract share</dt><dd>${st.contract_share.toFixed(3)} <small>(contract ÷ production workers)</small></dd></dl>
    <h4 style="font-size:13px;margin-top:14px">Base share</h4>
    ${meter(st.base_share, [[rule.base_share_low_cutoff / 2, "Diamond", rule.base_share_low_cutoff], [(rule.base_share_low_cutoff + rule.base_share_high_cutoff) / 2, "Column", rule.base_share_high_cutoff - rule.base_share_low_cutoff], [(rule.base_share_high_cutoff + 1) / 2, "Pyramid", 1 - rule.base_share_high_cutoff]],
      [[0, rule.base_share_low_cutoff, col("diamond")], [rule.base_share_low_cutoff, rule.base_share_high_cutoff, col("column")], [rule.base_share_high_cutoff, 1, col("pyramid")]],
      [rule.base_share_low_cutoff, rule.base_share_high_cutoff])}
    <div class="legend">${SHAPES.slice(0, 3).map((s) => `<span><i style="background:${col(s)};opacity:.5"></i>${NAME[s]} zone</span>`).join("")}</div>
    <h4 style="font-size:13px">Contract share</h4>
    ${meter(st.contract_share, [[(rule.contract_share_cutoff + 1) / 2, "Contract-hollow"]], [[rule.contract_share_cutoff, 1, col("contract_hollow")]], [rule.contract_share_cutoff])}
    <p class="note">Contract-hollow is checked first: if the contract share is above its cut-off, the factory is contract-hollow whatever its base share.</p></div>`;

  const outcomes = `<div class="card"><h3>Predicted change in ${esc(mlabel)} if you had each shape</h3>
    <p class="note">Everything else about the factory held fixed. Faded rows have fewer than ${RULE ? RULE.min_comparable : 30} comparable factories with that shape and are not considered. Predicted levels with 90% prediction intervals are in the table below.</p>
    ${shapeRows(res)}
    <p class="note" style="margin-top:12px">Comparable factories (${esc(res.comparison_level || "none")}): ${SHAPES.map((s) => `${NAME[s]} ${res.n_comparable_by_shape[s]}`).join(" · ")}</p></div>`;

  const sa = res.shap_advice;
  const shapGap = `<div class="card"><h3>Why ${NAME[alt]} differs from ${NAME[cur]} for you <small style="color:var(--muted);font-weight:400">(SHAP)</small></h3>
    <p class="note">SHAP splits the predicted difference into parts. "Workforce shape" is the shape's own part; the other rows show how this factory's characteristics enlarge or shrink the difference.${move ? "" : ` ${NAME[alt]} is the best alternative, shown even though it was not recommended.`}</p>
    ${shapBars(sa.gap.contributions.map((r) => r.feature === "shape" ? { ...r, label: `Workforce shape (${NAME[cur]} → ${NAME[alt]})`, value: null } : r))}
    <div class="shap-total"><span>Total predicted difference</span><span>${fmt(sa.gap.gap)} ${LOG_MEASURES.has(m) ? pct(sa.gap.gap) : ""}</span></div>
    <div class="legend"><span><i style="background:var(--pos)"></i>raises the gain</span><span><i style="background:var(--neg)"></i>lowers the gain</span></div></div>`;

  const shapOut = `<div class="card"><h3>What drives your predicted ${esc(mlabel)} <small style="color:var(--muted);font-weight:400">(SHAP)</small></h3>
    <p class="note">${esc(sa.outcome.note)}</p>
    ${shapBars(sa.outcome.contributions)}
    <div class="shap-total"><span>Average factory ${fmt(sa.outcome.base_value)} → you</span><span>${fmt(sa.outcome.prediction)}</span></div>
    <div class="legend"><span><i style="background:var(--pos)"></i>raises the prediction</span><span><i style="background:var(--neg)"></i>lowers it</span></div></div>`;

  const sc = res.shap_classifier;
  const probs = SHAPES.map((s) => `<div class="prob"><span class="chip"><span class="dot" style="background:${col(s)}"></span>${NAME[s]}</span>
    <div class="bg"><div class="fill" style="width:${(sc.probabilities[s] * 100).toFixed(1)}%;background:${col(s)}"></div></div><span>${(sc.probabilities[s] * 100).toFixed(0)}%</span></div>`).join("");
  const clf = `<div class="card"><h3>Which shape do factories like yours usually have?</h3>
    <p class="note">The shape classifier (gradient boosting) sees only firm characteristics, never worker counts. ${sc.predicted === cur ? "It agrees with your actual shape." : `It expects <b>${NAME[sc.predicted]}</b>; you are <b>${NAME[cur]}</b>.`}</p>
    <div class="probs">${probs}</div>
    <h4 style="font-size:13px;margin-bottom:6px">Why ${NAME[sc.predicted]} (SHAP, log-odds)</h4>
    ${shapBars(sc.by_shape[sc.predicted].contributions)}</div>`;

  const obs = res.observed_measures;
  const table = `<div class="card"><h3>All performance measures</h3>
    <p class="note">Relative to the median factory of the same industry and year (0 = typical). Value added and output are log points.</p>
    <div class="scroll"><table class="tbl"><thead><tr><th>Measure</th>${obs ? "<th>Observed</th>" : ""}${SHAPES.map((s) => `<th>${NAME[s]}</th>`).join("")}<th>Better</th></tr></thead><tbody>
    ${Object.entries(res.measures).map(([k, v]) => `<tr><td>${esc(v.label)}</td>${obs ? `<td>${fmt(obs[k])}</td>` : ""}${SHAPES.map((s) => {
      const o = res.predicted_outcomes_by_shape[k][s];
      return `<td${s === cur ? ' style="font-weight:700"' : ""}>${fmt(o.predicted)}<br><small>${o.interval[0].toFixed(2)} … ${o.interval[1].toFixed(2)}</small></td>`;
    }).join("")}<td>${esc(v.better)}</td></tr>`).join("")}</tbody></table></div></div>`;

  const cav = `<div class="callout"><b>How to read this</b><ul>${res.caveats.map((c) => `<li>${esc(c)}</li>`).join("")}</ul></div>`;

  R.innerHTML = verdict + warn + `<div class="grid2">${current}${outcomes}</div><div class="grid2">${shapGap}${shapOut}</div>` + clf + table + cav;
  R.scrollTop = 0;
  if (window.innerWidth < 960) R.scrollIntoView({ behavior: "smooth" });
}

/* ---------------- about tab ---------------- */
async function renderAbout() {
  const el = $("#tab-about");
  el.innerHTML = '<div class="panel" style="padding:18px"><span class="spinner"></span>Loading…</div>';
  try {
    const mi = await api("/api/model_info");
    const MLAB = { gva_pp: "Value added per person (decision)", surplus_pp: "Surplus per person (proxy)", labour_cost_share: "Labour cost share", output_pp: "Output per person" };
    const LLAB = { s_learner: "one model, shape as input", t_learner: "one model per shape" };
    const av = mi.advisor.validation || {}, at = mi.advisor.test || {};
    const rows = Object.keys(av).map((k) => `<tr><td>${esc(MLAB[k] || k)}</td><td>${esc(LLAB[av[k].learner] || av[k].learner)}</td><td>${av[k].r2.toFixed(3)}</td><td>${at[k] ? at[k].r2.toFixed(3) : "—"}</td>
      <td>${av[k].mae.toFixed(3)}</td><td>${at[k] ? at[k].mae.toFixed(3) : "—"}</td><td>${(av[k].coverage * 100).toFixed(1)}%</td><td>${at[k] ? (at[k].coverage * 100).toFixed(1) + "%" : "—"}</td></tr>`).join("");
    const sens = Object.entries(mi.advisor.sensitivity || {}).map(([k, v]) => `<tr><td>${esc(k.replaceAll("_", " "))}</td><td>${v.r2?.toFixed(3) ?? "—"}</td><td>${(v.move_share * 100).toFixed(1)}%</td><td>${v.mean_abs_gain.toFixed(3)}</td></tr>`).join("");
    const pl = mi.advisor.placebo, mt = mi.advisor.matching;
    const gs = mi.global_shap;
    const glob = gs ? shapBars(gs.mean_abs_shap.slice(0, 12).map((r) => ({ ...r, shap: r.value, value: null }))).replace(/>\+(\d)/g, ">$1") : "<p class='note'>Run <code>advisor-explain</code> to compute.</p>";

    const clf = mi.classifier;
    el.innerHTML = `
      <div class="panel" style="padding:18px"><h2 style="font-size:18px">Two models behind the advice</h2>
        <p class="note" style="color:var(--muted)">1) The <b>shape classifier</b> predicts which of the four shapes a factory's characteristics usually go with.
        2) The <b>structure advisor</b> predicts performance under each shape (gradient-boosting regression, shape as an input) and recommends STAY or MOVE.</p></div>
      <div class="grid2">
        <div class="card"><h3>Shape classifier (gradient boosting, 4 classes)</h3>
          <p class="note">Macro-F1: average of per-shape F1; chance ≈ 0.25, most-common-shape baseline = 0.13.</p>
          <table class="tbl"><tr><th>Model</th><th>Validation 2022-23</th></tr>${Object.entries(clf.validation_macro_f1).map(([k, v]) => `<tr><td>${esc(k)}</td><td>${v.toFixed(3)}</td></tr>`).join("")}
          <tr><td><b>Serving model, test 2023-24 (used once)</b></td><td><b>${clf.final_test.test_macro_f1 ? clf.final_test.test_macro_f1.toFixed(3) : "—"}</b></td></tr></table></div>
        <div class="card"><h3>Checks on the advice</h3>
          <dl class="kv"><dt>Matching vs real twins</dt><dd>${mt ? `${(mt.same_sign_share * 100).toFixed(0)}% of shape pairs agree in direction; correlation ${mt.corr_model_vs_matched.toFixed(2)}` : "—"}</dd>
          <dt>Placebo (shapes shuffled)</dt><dd>${pl ? `MOVE share ${(pl.move_share * 100).toFixed(1)}%, mean gain ${pl.mean_abs_gain.toFixed(3)}` : "—"}</dd>
          <dt>Decision rule</dt><dd>gain ≥ ${mi.rule.min_gain}, ${(mi.rule.interval_level * 100).toFixed(0)}% interval above 0, ≥ ${mi.rule.min_comparable} comparable factories</dd></dl>
          <div class="scroll" style="margin-top:10px"><table class="tbl"><thead><tr><th>Sensitivity</th><th>R²</th><th>MOVE share</th><th>Mean |gain|</th></tr></thead><tbody>${sens}</tbody></table></div>
          <p class="note">With average pay added as an input, most of the advantage of thicker middle layers disappears: it travels with a skilled, better-paid workforce.</p></div>
      </div>
      <div class="card"><h3>Structure advisor: prediction quality</h3>
        <p class="note">R² = share of differences between factories explained; MAE = typical error; coverage = share of true values inside the 90% interval (target 90%).</p>
        <div class="scroll"><table class="tbl"><thead><tr><th>Measure</th><th>Model</th><th>R² valid</th><th>R² test</th><th>MAE valid</th><th>MAE test</th><th>Coverage valid</th><th>Coverage test</th></tr></thead><tbody>${rows}</tbody></table></div></div>
      <div class="card"><h3>What matters most overall (mean |SHAP|, ${gs ? esc(gs.measure) : ""}, validation sample)</h3>
        <p class="note">Average size of each input's push on predicted value added per person.</p>${glob}</div>`;
  } catch (e) {
    el.innerHTML = `<div class="callout warn">Could not load model information: ${esc(e.message)}</div>`;
  }
}

/* ---------------- wiring ---------------- */
async function init() {
  try {
    FORM = await api("/api/form");
    buildForm(FORM);
    api("/api/model_info").then((mi) => (RULE = mi.rule)).catch(() => {});
  } catch (e) {
    setStatus("Backend not reachable: " + e.message, true);
    return;
  }
  $("#btn-example").onclick = async (ev) => {
    ev.preventDefault();
    const ex = await api("/api/example");
    fillForm(ex.record);
    setStatus("Example loaded (made-up factory).");
  };
  $("#btn-clear").onclick = (ev) => { ev.preventDefault(); $("#form").reset(); setStatus(""); };
  $("#btn-json").onclick = (ev) => {
    ev.preventDefault();
    $("#json-text").value = JSON.stringify(readForm(), null, 2);
    $("#json-dlg").showModal();
  };
  $("#json-apply").onclick = (ev) => {
    try { fillForm(JSON.parse($("#json-text").value)); setStatus("JSON applied."); }
    catch (e) { ev.preventDefault(); alert("Not valid JSON: " + e.message); }
  };
  $("#btn-advise").onclick = async (ev) => {
    ev.preventDefault();
    const b = $("#btn-advise");
    b.disabled = true;
    setStatus("Computing advice and SHAP explanations…", false, true);
    try {
      const res = await api("/api/advise_asi", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ record: readForm() }) });
      render(res);
      setStatus("Done.");
    } catch (e) {
      setStatus(e.message, true);
    } finally {
      b.disabled = false;
    }
  };
  document.querySelectorAll(".tab").forEach((t) => (t.onclick = () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
    const about = t.dataset.tab === "about";
    $("#tab-advice").classList.toggle("hidden", about);
    $("#tab-about").classList.toggle("hidden", !about);
    if (about && !$("#tab-about").dataset.loaded) { renderAbout(); $("#tab-about").dataset.loaded = "1"; }
  }));
  if (location.hash === "#demo") { await $("#btn-example").onclick(new Event("click")); $("#btn-advise").click(); }
  if (location.hash === "#about") document.querySelector('.tab[data-tab="about"]').click();
}
init();
