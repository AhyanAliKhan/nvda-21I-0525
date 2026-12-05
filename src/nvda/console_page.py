"""Operator console served at GET / (single self-contained page, no external assets).

All values that come from the server or a remote machine are inserted with textContent, never
as HTML. The console access key is kept only in this browser tab's sessionStorage.
"""

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NVDA Market Intelligence — Operator Console</title>
<style>
  :root { --bg:#f5f7fa; --card:#fff; --ink:#1b2430; --mute:#5b6878; --line:#dde3ea; --brand:#1f6feb;
          --ok:#1a7f37; --okbg:#e6f4ea; --bad:#c62828; --badbg:#fdecea; --warn:#9a6700; --warnbg:#fff4d6; }
  * { box-sizing:border-box; }
  body { margin:0; font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--ink); }
  header { background:#0d1b2a; color:#fff; padding:14px 24px; display:flex; align-items:center; gap:16px; flex-wrap:wrap; }
  header h1 { font-size:17px; margin:0; font-weight:600; }
  header .sub { color:#9fb3c8; font-size:12px; }
  header .sp { flex:1; }
  main { max-width:1200px; margin:0 auto; padding:20px 24px 40px; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 16px; }
  .k { color:var(--mute); font-size:12px; text-transform:uppercase; letter-spacing:.04em; }
  .v { font-size:18px; font-weight:600; margin-top:4px; word-break:break-all; }
  section { margin-top:18px; }
  section > .card > h2 { margin:0 0 4px; font-size:15px; }
  .desc { color:var(--mute); margin:0 0 12px; }
  .row { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
  button { font:inherit; border-radius:7px; border:1px solid var(--line); background:#fff; padding:7px 14px; cursor:pointer; }
  button.primary { background:var(--brand); border-color:var(--brand); color:#fff; }
  button.danger { color:var(--bad); }
  button:disabled { opacity:.55; cursor:progress; }
  .pill { display:inline-block; padding:3px 10px; border-radius:999px; font-weight:600; font-size:12px; }
  .pill.ok { background:var(--okbg); color:var(--ok); } .pill.bad { background:var(--badbg); color:var(--bad); }
  .pill.idle { background:#eef1f5; color:var(--mute); } .pill.warn { background:var(--warnbg); color:var(--warn); }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th, td { text-align:left; padding:6px 8px; border-bottom:1px solid var(--line); vertical-align:top; }
  th { color:var(--mute); font-weight:600; font-size:12px; }
  pre { background:#0d1b2a; color:#d6e2ef; padding:10px 12px; border-radius:8px; overflow:auto; max-height:260px; font-size:12px; margin:8px 0 0; }
  .two { display:grid; grid-template-columns:1fr 1fr; gap:12px; } @media (max-width:800px){ .two{grid-template-columns:1fr;} }
  .muted { color:var(--mute); }
  /* modal */
  .backdrop { position:fixed; inset:0; background:rgba(13,27,42,.55); display:none; align-items:center; justify-content:center; padding:16px; z-index:10; }
  .backdrop.open { display:flex; }
  .modal { background:#fff; border-radius:12px; width:min(560px,100%); box-shadow:0 20px 60px rgba(0,0,0,.25); }
  .modal header { background:none; color:var(--ink); border-bottom:1px solid var(--line); padding:16px 20px; }
  .modal .body { padding:16px 20px; }
  .modal footer { padding:12px 20px 18px; display:flex; gap:8px; justify-content:flex-end; flex-wrap:wrap; }
  label { display:block; font-weight:600; font-size:13px; margin:10px 0 4px; }
  label .opt { color:var(--mute); font-weight:400; }
  input { width:100%; font:inherit; padding:8px 10px; border:1px solid var(--line); border-radius:7px; }
  input:focus { outline:2px solid #b6d0fb; border-color:var(--brand); }
  .hint { color:var(--mute); font-size:12px; margin-top:3px; }
  .result { margin-top:14px; border-radius:8px; padding:10px 12px; display:none; }
  .result.ok { display:block; background:var(--okbg); color:#0f5323; } .result.bad { display:block; background:var(--badbg); color:#8e1c1c; }
  .result.busy { display:block; background:#eef1f5; color:var(--mute); }
</style>
</head>
<body>
<header>
  <div><h1>NVDA Market Intelligence — Operator Console</h1>
  <div class="sub">Roll <span id="h-roll">…</span> · simulated research service, not investment advice</div></div>
  <div class="sp"></div>
  <span id="h-conn" class="pill idle">…</span>
  <button class="primary" id="open-modal">Connect remote machine</button>
</header>
<main>
  <div class="grid">
    <div class="card"><div class="k">Mode</div><div class="v" id="c-mode">…</div></div>
    <div class="card"><div class="k">Agent state</div><div class="v" id="c-state">…</div></div>
    <div class="card"><div class="k">Serving model</div><div class="v" id="c-model">…</div></div>
    <div class="card"><div class="k">Drift detected</div><div class="v" id="c-drift">…</div></div>
    <div class="card"><div class="k">Drift statistic / h</div><div class="v" id="c-stat">…</div></div>
    <div class="card"><div class="k">Last event</div><div class="v" id="c-event">…</div></div>
    <div class="card"><div class="k">Latest probability_up</div><div class="v" id="c-prob">…</div></div>
    <div class="card"><div class="k">Training</div><div class="v" id="c-train">…</div></div>
  </div>

  <section><div class="card">
    <h2>Remote machine connection</h2>
    <p class="desc">The cloud server connects to the remote API (bearer token), fetches its session and bars,
      and runs the agent against it: fetch, validate, drift check, predict or abstain, submit.</p>
    <div class="row"><span class="muted">Endpoint:</span> <b id="r-url">none</b>
      <span class="muted">Session:</span> <b id="r-sid">—</b> <span class="muted">Phase:</span> <b id="r-phase">—</b></div>
    <div class="row" style="margin-top:6px"><span class="muted">Last test:</span> <span id="r-last">—</span></div>
    <div class="row" style="margin-top:10px">
      <button class="primary" id="open-modal-2">Connect / Test connection</button>
      <button class="danger" id="disconnect">Disconnect</button>
      <span class="muted" id="r-err"></span>
    </div>
  </div></section>

  <section class="two">
    <div class="card">
      <h2>Data quality</h2>
      <p class="desc">Each bar is validated, and invalid bars are rejected (never repaired). The agent abstains with INVALID_DATA when the as_of bar is invalid.</p>
      <div class="row"><button id="dq-run">Run validation demo</button><span id="dq-sum" class="muted"></span></div>
      <table id="dq-table" style="margin-top:8px"></table>
    </div>
    <div class="card">
      <h2>Data drift</h2>
      <p class="desc">Two-sided CUSUM on log|return|, log range and log volume, with fixed thresholds k=<span id="p-k"></span> and h=<span id="p-h"></span>.
        The demo runs the same code on the dev data, unchanged and with an injected shift.</p>
      <div class="row">
        <label style="margin:0">Last sessions <input id="dd-n" type="number" value="8" min="3" max="15" style="width:70px"></label>
        <label style="margin:0">Volatility × <input id="dd-v" type="number" value="2" step="0.5" style="width:70px"></label>
        <label style="margin:0">Volume × <input id="dd-x" type="number" value="3" step="0.5" style="width:70px"></label>
        <button id="dd-run">Run drift demo</button>
      </div>
      <table id="dd-table" style="margin-top:8px"></table>
      <div class="muted" style="margin-top:8px">Latest live drift check by the agent:</div>
      <pre id="dd-live">…</pre>
    </div>
  </section>

  <section><div class="card">
    <h2>Model training and retraining</h2>
    <p class="desc">Every drift or bias alert starts a retrain automatically. A candidate must pass the quality gate
      (Brier ≤ <span id="p-gb"></span> × baseline, ≤ incumbent + <span id="p-gi"></span>, |logit| ≤ <span id="p-gl"></span>)
      before it is promoted. A rejected candidate leaves the incumbent serving. "Retrain now" runs the same path.</p>
    <div class="row"><button class="primary" id="retrain">Retrain now</button><span id="rt-msg" class="muted"></span></div>
    <table id="m-table" style="margin-top:10px"></table>
    <div class="muted" style="margin-top:12px">Recent lifecycle decisions (drift checks, retrain requests, training, quality gate, promotion or rejection):</div>
    <table id="ev-table" style="margin-top:6px"></table>
  </div></section>

  <p class="muted" style="margin-top:18px">API: <a href="/docs">/docs</a> · <a href="/agent/status">/agent/status</a> ·
    <a href="/prediction/latest">/prediction/latest</a> · <a href="/metrics">/metrics</a> · Grafana on port 3000</p>
</main>

<div class="backdrop" id="modal" role="dialog" aria-modal="true" aria-labelledby="m-title">
  <div class="modal">
    <header><h1 id="m-title" style="font-size:16px;margin:0">Connect to a remote machine</h1></header>
    <div class="body">
      <label for="f-url">API base URL</label>
      <input id="f-url" placeholder="https://your-machine.example.com:9000" autocomplete="off">
      <div class="hint">Public URL of the machine serving /v1/session and /v1/bars (leave out /v1).
        localhost does not work, because the cloud server cannot reach your localhost. For a laptop, use a tunnel such as ngrok.</div>
      <label for="f-key">API key / bearer token <span class="opt">(if required)</span></label>
      <input id="f-key" type="password" autocomplete="off">
      <label for="f-sid">Session ID <span class="opt">(optional: taken from the remote /v1/session if left empty)</span></label>
      <input id="f-sid" autocomplete="off">
      <label for="f-ck">Console access key</label>
      <input id="f-ck" type="password" autocomplete="off">
      <div class="hint">Given by the service owner. It authorizes connection changes on this server.</div>
      <div class="result" id="m-result"></div>
    </div>
    <footer>
      <button id="m-cancel">Close</button>
      <button id="m-test">Test connection</button>
      <button class="primary" id="m-connect">Connect</button>
    </footer>
  </div>
</div>

<script>
const $ = id => document.getElementById(id);
const txt = (id, v) => { $(id).textContent = (v === null || v === undefined || v === "") ? "—" : String(v); };
function pill(el, cls, label) { el.className = "pill " + cls; el.textContent = label; }
async function j(url, opts) {
  const r = await fetch(url, opts);
  let body = null; try { body = await r.json(); } catch (e) {}
  return { status: r.status, body: body || {} };
}
function row(table, cells, head) {
  const tr = document.createElement("tr");
  cells.forEach(c => { const td = document.createElement(head ? "th" : "td"); td.textContent = c === null || c === undefined ? "—" : String(c); tr.appendChild(td); });
  table.appendChild(tr); return tr;
}
const ck = () => $("f-ck").value || sessionStorage.getItem("ck") || "";

async function refresh() {
  try {
    const [st, cs, pr] = await Promise.all([j("/agent/status"), j("/console/state"), j("/prediction/latest")]);
    const a = st.body, c = cs.body;
    txt("h-roll", a.roll_no); txt("c-mode", (c.mode || "").toUpperCase() + (c.source === "console" ? " (console)" : ""));
    txt("c-state", a.state); txt("c-model", a.model_version); txt("c-drift", a.drift_detected ? "YES" : "NO");
    txt("c-stat", a.drift_statistic === null || a.drift_statistic === undefined ? "—" : Number(a.drift_statistic).toFixed(2) + " / " + (a.drift_threshold ?? c.policy.cusum_h));
    txt("c-event", a.last_event_id); txt("c-train", a.training ? "in progress" : "idle");
    txt("c-prob", pr.status === 200 && pr.body.probability_up !== null && pr.body.probability_up !== undefined ? pr.body.probability_up : (pr.body.status || "—"));
    const p = c.policy || {};
    txt("p-k", p.cusum_k); txt("p-h", p.cusum_h); txt("p-gb", p.gate_max_brier_vs_baseline); txt("p-gi", p.gate_max_brier_vs_incumbent); txt("p-gl", p.gate_max_abs_logit);
    if (c.mode === "replay" && c.remote) {
      txt("r-url", c.remote.url); txt("r-sid", c.remote.session_id); txt("r-phase", a.phase);
      const err = a.state === "ERROR";
      pill($("h-conn"), err ? "bad" : "ok", err ? "Remote: error" : "Remote: connected");
      txt("r-err", err ? a.last_error : "");
    } else {
      txt("r-url", "none (offline mode, local dataset)"); txt("r-sid", ""); txt("r-phase", ""); txt("r-err", "");
      pill($("h-conn"), "idle", "Offline");
    }
    const lt = c.last_test;
    $("r-last").textContent = lt ? `${lt.status} · ${lt.url} · ${lt.message} · ${lt.tested_utc}` : "—";
    if (!c.console_enabled) $("r-err").textContent = "Remote connection is disabled on this server (CONSOLE_ACCESS_KEY not set).";
  } catch (e) { pill($("h-conn"), "bad", "Service unreachable"); }
}

async function loadModels() {
  const m = (await j("/console/models")).body, t = $("m-table"); t.textContent = "";
  row(t, ["Model", "Status", "Family", "Trained through", "Holdout Brier", "Baseline", "Gate", "MLflow run"], true);
  (m.models || []).forEach(x => {
    const tr = row(t, [x.model_version + (x.model_version === m.serving ? "  (serving)" : ""), x.status, x.family, x.trained_through,
      x.holdout_brier?.toFixed?.(4), x.baseline_brier?.toFixed?.(4), x.gate_passed === undefined ? "—" : (x.gate_passed ? "PASS" : "FAIL"), (x.mlflow_run_id || "").slice(0, 8)]);
    if (x.model_version === m.serving) tr.style.fontWeight = "600";
  });
  const ev = (await j("/console/events?limit=25&action=DRIFT_CHECK,RETRAIN_REQUESTED,TRAIN,QUALITY_CHECK,PROMOTE,REJECT,VALIDATE")).body.events || [];
  const e = $("ev-table"); e.textContent = "";
  row(e, ["Time (UTC)", "Event", "Action", "Outcome", "Model", "Key details"], true);
  ev.forEach(r => {
    const d = r.details || {}; let k = "";
    if (r.action === "DRIFT_CHECK") k = `statistic ${d.data?.statistic?.toFixed?.(2) ?? "—"} vs h ${d.data?.threshold ?? "—"}; signals ${(d.data?.drifted_signals || []).join(",") || "none"}`;
    else if (r.action === "QUALITY_CHECK") k = `candidate ${d.candidate?.brier?.toFixed?.(4) ?? "—"} · baseline ${d.baseline?.brier?.toFixed?.(4) ?? "—"} · incumbent ${d.incumbent?.brier?.toFixed?.(4) ?? "—"}`;
    else if (r.action === "PROMOTE") k = `${d.old_version ?? "none"} → ${d.new_version} · hash verified ${d.serving_hash_verified}`;
    else if (r.action === "REJECT") k = `${d.candidate_version} rejected: ${d.reason}`;
    else if (r.action === "TRAIN") k = `${d.candidate_version || ""} ${d.family || ""} rows ${d.train_rows ?? d.visible_valid_rows ?? "—"} ${d.reason || ""}`;
    else if (r.action === "RETRAIN_REQUESTED") k = `${d.type || d.trigger?.type || ""} ${d.reason || ""}`;
    else if (r.action === "VALIDATE") k = `${d.valid_rows ?? "—"} valid / ${d.invalid_rows ?? 0} invalid`;
    row(e, [(r.timestamp_utc || "").replace("T", " ").replace("Z", ""), r.event_id, r.action, r.outcome, r.model_version, k]);
  });
  const live = (await j("/console/events?limit=1&action=DRIFT_CHECK")).body.events || [];
  $("dd-live").textContent = live.length ? JSON.stringify({ time: live[0].timestamp_utc, outcome: live[0].outcome, data: live[0].details?.data, performance: live[0].details?.performance }, null, 2) : "no drift check yet";
}

$("dq-run").onclick = async () => {
  const b = $("dq-run"); b.disabled = true;
  const r = (await j("/console/demo/data-quality", { method: "POST" })).body; b.disabled = false;
  $("dq-sum").textContent = `Dev dataset: ${r.dataset.valid_rows}/${r.dataset.total_rows} valid, ${r.dataset.invalid_rows} invalid`;
  const t = $("dq-table"); t.textContent = ""; row(t, ["Case", "Verdict", "Reasons"], true);
  r.samples.forEach(s => { const tr = row(t, [s.case, s.valid ? "ACCEPTED" : "REJECTED", s.reasons.join(", ")]); tr.children[1].style.color = s.valid ? "var(--ok)" : "var(--bad)"; });
};
$("dd-run").onclick = async () => {
  const b = $("dd-run"); b.disabled = true;
  const q = `sessions=${encodeURIComponent($("dd-n").value)}&vol=${encodeURIComponent($("dd-v").value)}&volume=${encodeURIComponent($("dd-x").value)}`;
  const r = (await j("/console/demo/drift?" + q, { method: "POST" })).body; b.disabled = false;
  const t = $("dd-table"); t.textContent = ""; row(t, ["Data", "Max CUSUM", "Threshold h", "Verdict", "Drifted signals"], true);
  [["Dev data (unchanged)", r.clean], [`Injected: last ${r.injected.last_sessions}, vol ×${r.injected.volatility_x}, volume ×${r.injected.volume_x}`, r.shifted]].forEach(([n, d]) => {
    const tr = row(t, [n, d.statistic?.toFixed?.(2), d.threshold, d.status, (d.drifted_signals || []).join(", ") || "none"]);
    tr.children[3].style.color = d.detected ? "var(--bad)" : "var(--ok)";
  });
};
$("retrain").onclick = async () => {
  let key = ck(); if (!key) { key = prompt("Console access key") || ""; if (key) sessionStorage.setItem("ck", key); }
  const b = $("retrain"); b.disabled = true;
  const r = await j("/console/retrain", { method: "POST", headers: { "X-Console-Key": key } }); b.disabled = false;
  $("rt-msg").textContent = r.body.message || ("HTTP " + r.status);
  setTimeout(loadModels, 3000); setTimeout(loadModels, 15000);
};

function openModal() { $("modal").classList.add("open"); $("f-ck").value = sessionStorage.getItem("ck") || ""; $("f-url").focus(); }
function closeModal() { $("modal").classList.remove("open"); }
$("open-modal").onclick = openModal; $("open-modal-2").onclick = openModal; $("m-cancel").onclick = closeModal;
document.addEventListener("keydown", e => { if (e.key === "Escape") closeModal(); });

function showResult(cls, msg, extra) {
  const el = $("m-result"); el.className = "result " + cls; el.textContent = "";
  const p = document.createElement("div"); p.style.fontWeight = "600";
  p.textContent = cls === "ok" ? "Connected" : cls === "bad" ? "Failed" : "Working…"; el.appendChild(p);
  const m = document.createElement("div"); m.textContent = msg || ""; el.appendChild(m);
  if (extra) { const pre = document.createElement("pre"); pre.textContent = JSON.stringify(extra, null, 2); el.appendChild(pre); }
}
async function remote(path) {
  const url = $("f-url").value.trim();
  if (!/^https?:\/\/[^\s]+$/i.test(url)) { showResult("bad", "Enter a full URL starting with http:// or https://"); return; }
  if (!$("f-ck").value) { showResult("bad", "Enter the console access key"); return; }
  sessionStorage.setItem("ck", $("f-ck").value);
  ["m-test", "m-connect"].forEach(i => $(i).disabled = true);
  showResult("busy", path.endsWith("connect") ? "Testing, then switching the agent to the remote machine…" : "Cloud server is calling the remote machine…");
  try {
    const r = await j(path, { method: "POST", headers: { "Content-Type": "application/json", "X-Console-Key": $("f-ck").value },
      body: JSON.stringify({ url, api_key: $("f-key").value, session_id: $("f-sid").value.trim() }) });
    const b = r.body;
    showResult(b.ok ? "ok" : "bad", b.message || ("HTTP " + r.status), b.remote_session ? { remote_session: b.remote_session, latency_ms: b.latency_ms, bars_received: b.bars_received } : null);
  } catch (e) { showResult("bad", "Request to this server failed: " + e); }
  ["m-test", "m-connect"].forEach(i => $(i).disabled = false);
  refresh();
}
$("m-test").onclick = () => remote("/console/test");
$("m-connect").onclick = () => remote("/console/connect");
$("disconnect").onclick = async () => {
  let key = ck(); if (!key) { key = prompt("Console access key") || ""; if (key) sessionStorage.setItem("ck", key); }
  const r = await j("/console/disconnect", { method: "POST", headers: { "X-Console-Key": key } });
  $("r-err").textContent = r.body.message || ("HTTP " + r.status); refresh();
};

refresh(); loadModels();
setInterval(refresh, 5000); setInterval(loadModels, 20000);
</script>
</body>
</html>
"""
