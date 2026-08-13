/* Cognitive Action Model — test client for /api/v1.
 *
 * Deliberately thin: every action here is a plain HTTP call against the public API, and
 * the API tab shows the curl equivalent of whatever the page just did.
 *
 * Completion is detected by POLLING GET /plans/{id}. The SSE stream is progress only.
 * An earlier version relied on a single streamed "finished" message and hung whenever a
 * browser deprioritised the tab, so whichever signal arrives first settles the run.
 */

const API = "/api/v1";
const $ = (id) => document.getElementById(id);

const EXAMPLES = [
  "close the box", "open the box", "remove the book from the box",
  "make me a drink", "cut the tape and open the box", "press the green button",
];

const STAGES = [
  ["prepare", "Image"], ["understand", "Understand"], ["perceive", "Perceive"],
  ["compose", "Compose"], ["ground", "Ground"], ["render", "Render"], ["export", "Export"],
];

const ENDPOINTS = [
  ["GET", "/api/v1/health", "device, models, embodiment"],
  ["GET", "/api/v1/embodiments", "robots this service can plan for"],
  ["GET", "/api/v1/embodiments/{name}", "actors, tools, skills, doctrine"],
  ["POST", "/api/v1/plans", "create a run (multipart or JSON with image_url)"],
  ["GET", "/api/v1/plans", "recent runs"],
  ["GET", "/api/v1/plans/{id}", "result — 202 while running (authoritative)"],
  ["GET", "/api/v1/plans/{id}/events", "SSE progress stream"],
  ["GET", "/api/v1/plans/{id}/artifacts", "files this run produced"],
  ["POST", "/api/v1/models/warmup", "preload models"],
];

let current = null;      // last result payload
let active = null;       // {id, settled}
let stream = null;
let poller = null;
let mode = "autonomous";
let imageSource = "upload";
const esc = (v) => (v === null || v === undefined || v === "" ? "—" : String(v));

/* ------------------------------------------------------------------ health */

async function refreshHealth() {
  try {
    const h = await (await fetch(`${API}/health`)).json();
    const gpu = h.gpu ? `${h.gpu.name.replace("NVIDIA GeForce ", "")} · ${h.gpu.used_gb}/${h.gpu.total_gb} GB` : h.device;
    chip("chipDevice", gpu, h.device === "cuda" ? "ok" : "warn");
    const r = h.models?.reasoning || {};
    chip("chipModels", `${(r.model || "model").split("/").pop()} · ${r.quantization || "?"} · ${r.loaded ? "loaded" : "cold"}`, r.loaded ? "ok" : "");
    chip("chipEmbodiment", h.embodiment, "ok");
    const ready = h.models?.ready;
    $("warmupBtn").textContent = ready ? "Models ready" : (h.warmup?.running ? "Loading…" : "Load models");
    $("warmupBtn").disabled = Boolean(ready || h.warmup?.running);
  } catch {
    chip("chipDevice", "service unreachable", "bad");
  }
}

function chip(id, text, cls = "") {
  const el = $(id);
  el.textContent = text;
  el.className = `chip ${cls}`;
}

/* -------------------------------------------------------------------- form */

function buildExamples() {
  EXAMPLES.forEach((text) => {
    const chipEl = document.createElement("span");
    chipEl.className = "example";
    chipEl.textContent = text;
    chipEl.onclick = () => { $("task").value = text; };
    $("examples").appendChild(chipEl);
  });
}

function addStepRow(value = "") {
  const row = document.createElement("div");
  row.className = "step-row";
  row.innerHTML = `<input type="text" class="step-input" placeholder="e.g. hold the box steady" />
                   <button type="button" class="btn btn-ghost btn-sm remove">×</button>`;
  row.querySelector(".step-input").value = value;
  row.querySelector(".remove").onclick = () => row.remove();
  $("stepList").appendChild(row);
}

function collectSteps() {
  return [...document.querySelectorAll(".step-input")].map((i) => i.value.trim()).filter(Boolean);
}

function setupControls() {
  document.querySelectorAll("#modeSwitch .seg").forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll("#modeSwitch .seg").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      mode = btn.dataset.mode;
      $("stepsBlock").hidden = mode !== "guided";
      $("modeHint").textContent = mode === "guided"
        ? "Your steps are bound to actors, tools and measured geometry — never reordered or invented."
        : "The model decides the steps itself.";
      if (mode === "guided" && !collectSteps().length) { addStepRow(); addStepRow(); }
    };
  });
  $("addStep").onclick = () => addStepRow();

  document.querySelectorAll("#imageSwitch .seg").forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll("#imageSwitch .seg").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      imageSource = btn.dataset.source;
      $("uploadPane").hidden = imageSource !== "upload";
      $("urlPane").hidden = imageSource !== "url";
    };
  });

  $("dropzone").onclick = () => $("image").click();
  $("dropzone").ondragover = (e) => { e.preventDefault(); $("dropzone").classList.add("drag"); };
  $("dropzone").ondragleave = () => $("dropzone").classList.remove("drag");
  $("dropzone").ondrop = (e) => {
    e.preventDefault();
    $("dropzone").classList.remove("drag");
    if (e.dataTransfer.files.length) { $("image").files = e.dataTransfer.files; showThumb(); }
  };
  $("image").onchange = showThumb;
  $("runForm").onsubmit = startRun;
  $("warmupBtn").onclick = warmup;
  $("copyPlan").onclick = () => navigator.clipboard.writeText($("planJson").textContent);
  $("downloadPlan").onclick = download;
}

function showThumb() {
  const file = $("image").files[0];
  if (!file) return;
  $("thumb").src = URL.createObjectURL(file);
  $("thumbWrap").hidden = false;
  $("dropText").textContent = file.name;
}

async function warmup() {
  $("warmupBtn").disabled = true;
  $("warmupBtn").textContent = "Loading…";
  await fetch(`${API}/models/warmup`, { method: "POST" });
  const timer = setInterval(async () => {
    const s = await (await fetch(`${API}/models/warmup`)).json();
    if (s.log?.length) logLine({ category: "METRIC", message: s.log[s.log.length - 1] });
    if (s.status === "ready" || s.error) {
      clearInterval(timer);
      if (s.error) logLine({ category: "ERROR", message: s.error });
      refreshHealth();
    }
  }, 2000);
}

/* --------------------------------------------------------------------- run */

function resetStages() {
  $("stages").innerHTML = "";
  STAGES.forEach(([key, label]) => {
    const pill = document.createElement("span");
    pill.className = "stage-pill";
    pill.id = `stage-${key}`;
    pill.textContent = label;
    $("stages").appendChild(pill);
  });
}

function markStage(stage, state) {
  const pill = $(`stage-${stage}`);
  if (!pill) return;
  document.querySelectorAll(".stage-pill.active").forEach((p) => {
    p.classList.remove("active");
    p.classList.add("done");
  });
  pill.classList.remove("done");
  pill.classList.add(state);
}

function logLine(event) {
  const box = $("console");
  box.querySelector(".muted")?.remove();
  const row = document.createElement("div");
  const category = (event.category || "DEBUG").toLowerCase();
  row.className = `line ${category}`;
  const t = event.t !== undefined ? `${Number(event.t).toFixed(1)}s` : "";
  row.innerHTML = `<span class="t">${t}</span><span class="cat">${(event.category || "").padEnd(7)}</span><span class="m"></span>`;
  row.querySelector(".m").textContent = event.message || "";
  box.appendChild(row);
  box.scrollTop = box.scrollHeight;
}

async function startRun(e) {
  e.preventDefault();
  const task = $("task").value.trim();
  if (!task) return;

  $("runBtn").disabled = true;
  $("runBtn").textContent = "Planning…";
  $("console").innerHTML = "";
  resetStages();
  current = null;

  const steps = mode === "guided" ? collectSteps() : [];
  let response;
  let curl;
  try {
    if (imageSource === "upload" && $("image").files[0]) {
      const form = new FormData();
      form.append("task", task);
      form.append("mode", mode);
      steps.forEach((s) => form.append("steps", s));
      form.append("image", $("image").files[0]);
      curl = `curl -F task='${task}' -F mode=${mode}${steps.map((s) => ` -F steps='${s}'`).join("")} -F image=@${$("image").files[0].name} ${location.origin}${API}/plans`;
      response = await fetch(`${API}/plans`, { method: "POST", body: form });
    } else {
      const body = { task, mode, steps: steps.length ? steps : null };
      if (imageSource === "url") body.image_url = $("imageUrl").value.trim();
      curl = `curl -H 'Content-Type: application/json' -d '${JSON.stringify(body)}' ${location.origin}${API}/plans`;
      response = await fetch(`${API}/plans`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
      });
    }
    $("lastCurl").textContent = curl;
    const payload = await response.json();
    if (!response.ok) throw new Error(`${payload.code || response.status}: ${payload.message || ""}`);
    active = { id: payload.run_id, settled: false };
    logLine({ t: 0, category: "STAGE", message: `run ${payload.run_id} accepted (${payload.mode})` });
    openStream(payload.run_id);
    startPolling(payload.run_id);
  } catch (err) {
    logLine({ t: 0, category: "ERROR", message: `could not start: ${err.message}` });
    finish();
  }
}

function openStream(runId) {
  stream?.close();
  stream = new EventSource(`${API}/plans/${runId}/events`);
  stream.onmessage = (msg) => {
    let event;
    try { event = JSON.parse(msg.data); } catch { return; }
    if (event.category === "final") {
      if (event.status === "done") settle(runId, "fetch");
      else settle(runId, "error", event.error?.message || "run failed");
      return;
    }
    if (event.category === "STAGE") markStage(event.stage, "active");
    if (event.category === "ERROR") markStage(event.stage, "error");
    logLine(event);
  };
  stream.onerror = () => {
    if (active && !active.settled) logLine({ category: "WARNING", message: "progress stream dropped — still polling" });
    stream?.close();
  };
}

function startPolling(runId) {
  clearInterval(poller);
  poller = setInterval(() => check(runId), 2500);
  setTimeout(() => check(runId), 1500);
}

async function check(runId) {
  if (!active || active.id !== runId || active.settled) return;
  try {
    const res = await fetch(`${API}/plans/${runId}`);
    if (res.status === 202) return;
    const payload = await res.json();
    if (res.ok && payload.status === "done") settle(runId, "done", null, payload);
    else if (!res.ok) settle(runId, "error", payload.message || "run failed");
  } catch { /* next tick retries */ }
}

async function settle(runId, how, message, payload) {
  if (!active || active.id !== runId || active.settled) return;
  if (how === "fetch") {
    try {
      const res = await fetch(`${API}/plans/${runId}`);
      payload = await res.json();
      how = payload.status === "done" ? "done" : "error";
      message = payload.message;
    } catch (err) { how = "error"; message = err.message; }
  }
  if (!active || active.settled) return;
  active.settled = true;
  clearInterval(poller);
  stream?.close();

  if (how === "done") {
    document.querySelectorAll(".stage-pill").forEach((p) => { p.classList.remove("active"); p.classList.add("done"); });
    current = payload;
    try { render(payload); } catch (err) { logLine({ category: "ERROR", message: `render failed: ${err.message}` }); }
  } else {
    logLine({ category: "ERROR", message: `run failed: ${message || "unknown"}` });
  }
  finish();
}

function finish() {
  $("runBtn").disabled = false;
  $("runBtn").textContent = "Plan action";
  refreshHealth();
}

/* ------------------------------------------------------------------ render */

function render(payload) {
  const plan = payload.plan || {};
  renderOverview(plan, payload);
  renderSteps(plan);
  renderImages(payload);
  $("planJson").textContent = JSON.stringify(plan, null, 2);
  $("exportJson").textContent = JSON.stringify(payload.export, null, 2);
  $("exportHint").textContent = `Formatted by the '${payload.export_format}' adapter, selected by the embodiment profile.`;
  $("passUnderstanding").textContent = payload.model_output?.understanding || "—";
  $("passActions").textContent = payload.model_output?.actions || "—";
}

function renderOverview(plan, payload) {
  const safety = plan.safety || {};
  const feasibility = plan.feasibility || {};
  const stats = [
    ["Task", plan.task], ["Mode", plan.mode], ["Embodiment", plan.embodiment],
    ["Type", plan.task_type], ["Target", plan.scene?.target_object],
    ["Obstruction", plan.scene?.obstruction || "none"], ["Confidence", plan.confidence],
    ["Steps", (plan.steps || []).length],
    ["Grounded", `${(plan.steps || []).filter((s) => s.grounding?.status === "grounded").length}/${(plan.steps || []).length}`],
    ["Total time", `${payload.timings?.total_seconds ?? "?"}s`],
  ];

  let html = `<div class="summary-grid">${stats.map(([k, v]) => `<div class="stat"><div class="k">${k}</div><div class="v">${esc(v)}</div></div>`).join("")}</div>`;
  if (plan.scene?.description) html += `<div class="section"><h3>Scene</h3><div class="list-row">${esc(plan.scene.description)}</div></div>`;

  html += `<div class="section"><h3>Feasibility</h3><div class="safety ${feasibility.possible === false ? "blocked" : ""}">
    <b>${feasibility.possible === false ? "Not possible in this scene" : "Possible"}</b>${feasibility.already_satisfied ? " — already in the requested state" : ""}
    ${feasibility.reason ? `<div>${esc(feasibility.reason)}</div>` : ""}
    ${(feasibility.missing || []).length ? `<div>Not visible: ${feasibility.missing.map(esc).join(", ")}</div>` : ""}</div></div>`;

  const assignments = plan.coordination?.assignments || {};
  html += `<div class="section"><h3>Who does what</h3><div class="actor-grid">`;
  Object.entries(assignments).forEach(([actor, a]) => {
    html += `<div class="actor ${a.involved ? "" : "idle"}">
      <h4>${esc(actor)}<span class="badge ${a.involved ? "on" : "off"}">${a.involved ? "involved" : "not used"}</span></h4>
      <div class="kv"><span class="k">Role</span><span>${esc(a.role)}</span></div>
      <div class="kv"><span class="k">Tool</span><span class="mono">${esc(a.tool)}</span></div>
      <div class="kv"><span class="k">Target</span><span>${esc(a.target)}</span></div>
      <div class="kv"><span class="k">Contact</span><span>${esc(a.contact_region)}</span></div>
      ${a.why ? `<div class="why">${esc(a.why)}</div>` : ""}</div>`;
  });
  html += `</div></div>`;

  html += `<div class="section"><h3>Execution safety</h3><div class="safety ${safety.executable_in_2d ? "" : "blocked"}">
    <div><b>2D plan:</b> ${safety.executable_in_2d ? "consistent with perception" : "not executable"}</div>
    <div><b>3D execution:</b> blocked — ${esc(safety.reason_3d)}</div>
    ${(safety.blockers || []).length ? `<div><b>Blockers</b><ul>${safety.blockers.map((b) => `<li>${esc(b)}</li>`).join("")}</ul></div>` : ""}
    ${(safety.warnings || []).length ? `<div><b>Warnings</b><ul>${safety.warnings.map((w) => `<li>${esc(w)}</li>`).join("")}</ul></div>` : ""}
    <div class="muted">Next: ${(safety.next_stage || []).join(" → ")}</div></div></div>`;

  $("view-overview").innerHTML = html;
}

function renderSteps(plan) {
  const steps = plan.steps || [];
  if (!steps.length) { $("view-steps").innerHTML = `<div class="placeholder">No steps.</div>`; return; }
  $("view-steps").innerHTML = steps.map((s) => {
    const p = s.primitive || {};
    const e = s.envelope || {};
    const meta = [
      ["Tool", s.tool], ["Motion", p.type], ["Waypoints", s.motion?.waypoints],
      ["Span", s.motion?.span_px ? `${s.motion.span_px} px` : null],
      ["Standoff", e.standoff_m ? `${e.standoff_m} m` : null],
      ["Approach", e.approach_axis],
      ["Angle", p.angle_deg ? `${p.angle_deg}° ${p.sense || ""}` : null],
      ["Depends on", (s.depends_on || []).join(", ") || null],
      ["Ends when", s.termination],
    ].filter(([, v]) => v !== null && v !== undefined && v !== "");
    const grounded = s.grounding?.status === "grounded";
    return `<div class="step">
      <div class="num">${s.step}</div>
      <div>
        <div class="head">
          <span class="tag actor">${esc(s.actor)}</span>
          <span class="skill">${esc(s.skill)}</span>
          <span class="tag">${esc(s.target)}</span>
          <span class="tag ${grounded ? "grounded" : "ungrounded"}">${grounded ? "grounded" : "not grounded"}</span>
          ${p.type ? `<span class="tag prim">${p.type}</span>` : ""}
        </div>
        <div class="desc">${esc(s.description)}</div>
        <div class="meta">${meta.map(([k, v]) => `<span>${k}: <b>${esc(v)}</b></span>`).join("")}</div>
        ${grounded ? `<div class="meta">matched <b>${esc(s.grounding.detected_label)}</b>${s.grounding.note ? ` — ${esc(s.grounding.note)}` : ""}</div>`
                   : `<div class="meta bad">${esc(s.grounding?.reason)}</div>`}
      </div></div>`;
  }).join("");
}

const CAPTIONS = {
  composite: "Everything together: masks and planned motion.",
  trajectory: "Dashed = approach/retract · ring = contact · solid+arrow = manipulation · square = release · yellow X = hinge.",
  detections: "Open-vocabulary detections after de-duplication.",
  masks: "Segmentation masks, contours and centroids.",
  input: "The scene as the model sees it.",
};
const ORDER = ["composite", "trajectory", "detections", "masks", "input"];

function renderImages(payload) {
  const images = payload.images || {};
  const keys = ORDER.filter((k) => k in images).concat(Object.keys(images).filter((k) => !ORDER.includes(k)));
  if (!keys.length) { $("gallery").innerHTML = `<div class="placeholder">No renders.</div>`; return; }
  const bust = `?t=${Date.now()}`;
  $("gallery").innerHTML = keys.map((key) => `<figure class="shot">
      <figcaption class="shot-head"><span class="shot-title">${key}</span>
        <a href="${images[key]}" target="_blank" rel="noopener">open full size</a></figcaption>
      <a href="${images[key]}" target="_blank" rel="noopener"><img src="${images[key]}${bust}" alt="${key}" loading="lazy" /></a>
      <figcaption class="shot-caption">${CAPTIONS[key] || ""}</figcaption></figure>`).join("");
}

function download() {
  if (!current) return;
  const blob = new Blob([JSON.stringify(current.plan, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `cam_plan_${current.run_id}.json`;
  a.click();
}

/* -------------------------------------------------------------------- tabs */

function setupTabs() {
  document.querySelectorAll("#tabs .tab").forEach((tab) => {
    tab.onclick = () => {
      document.querySelectorAll("#tabs .tab").forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");
      ["overview", "steps", "images", "plan", "export", "model", "api"].forEach((name) => {
        $(`view-${name}`).hidden = name !== tab.dataset.tab;
      });
    };
  });
  $("apiList").innerHTML = ENDPOINTS.map(([verb, path, note]) =>
    `<div class="api-row"><span class="verb ${verb.toLowerCase()}">${verb}</span><code>${path}</code><span class="muted">${note}</span></div>`
  ).join("");
}

/* Restore the most recent finished run so a reload never loses a result. */
async function restoreLast() {
  try {
    const { runs } = await (await fetch(`${API}/plans`)).json();
    const last = (runs || []).find((r) => r.status === "done");
    if (!last) return;
    const payload = await (await fetch(`${API}/plans/${last.run_id}`)).json();
    if (payload.status !== "done" || !payload.plan) return;
    current = payload;
    render(payload);
    document.querySelectorAll(".stage-pill").forEach((p) => p.classList.add("done"));
    logLine({ t: last.elapsed, category: "STAGE", message: `restored run ${last.run_id}: "${last.task}"` });
  } catch { /* nothing to restore */ }
}

buildExamples();
setupControls();
setupTabs();
resetStages();
refreshHealth();
restoreLast();
setInterval(refreshHealth, 15000);
