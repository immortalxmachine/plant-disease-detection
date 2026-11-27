/* app.js — front-end for the Multimodal Plant Disease Detection demo.
   Vanilla ES2020, no build step, no CDN: the page works with zero network access
   so the one-click launcher is reliable offline. */

const $  = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];

const STATE = {
  meta: null,
  samples: [],
  filter: 'all',
  selected: null,       // { rel } | { dataUrl }
  useEnv: true,         // false ⇒ image-only, environment marginalised out
  arch: null,           // /api/architecture payload
  layerFilter: 'all',
  layerView: 'simple',
  busy: false,
  lastResult: null,
};

/* Per-class colours, ordered to match CFG.CLASS_NAMES (alphabetical). */
const PALETTE = {
  pepper_bacterial_spot: '#f0b429',
  pepper_healthy:        '#3ddc84',
  potato_early_blight:   '#fb8b24',
  potato_healthy:        '#2dd4bf',
  potato_late_blight:    '#5aa9e6',
  tomato_early_blight:   '#f4726d',
  tomato_healthy:        '#a3e635',
  tomato_late_blight:    '#a78bfa',
  tomato_leaf_mold:      '#e879b9',
};
const colorOf = c => PALETTE[c] || '#9db5a8';
const pct = (x, d = 1) => (x * 100).toFixed(d) + '%';
const pretty = c => (STATE.meta?.pretty?.[c]) || c;

/* ══════════════════════════ boot ══════════════════════════ */

async function boot() {
  pollHealth();
  try {
    const [meta, samples] = await Promise.all([
      fetch('/api/meta').then(r => r.json()),
      fetch('/api/samples').then(r => r.json()),
    ]);
    STATE.meta = meta;
    STATE.samples = samples.items || [];

    renderHeroStats();
    renderFilters();
    renderGallery();
    renderHyper();
    renderEnvTable();
    drawEnvScatter();
    renderScores();
    drawCurve();
    renderCompare();
    renderFigures();
    renderClassGrid();
    renderFooter();
    loadArchitecture();

    if (STATE.samples.length) selectSample(STATE.samples[0]);
  } catch (err) {
    console.error(err);
    $('#engine-text').textContent = 'failed to load project data';
  }
  wireControls();
}

/* ── model warm-up indicator ─────────────────────────────── */
async function pollHealth() {
  const pill = $('#engine-pill'), txt = $('#engine-text');
  try {
    const h = await fetch('/api/health').then(r => r.json());
    if (h.state === 'ready') {
      pill.className = 'pill ready';
      txt.textContent = `model ready · ${h.device.toUpperCase()} · ${(h.params / 1e6).toFixed(1)}M params`;
      $('#s-params').textContent = (h.params / 1e6).toFixed(1) + 'M';
      $('#btn-predict').disabled = !STATE.selected;
      return;
    }
    if (h.state === 'error') {
      pill.className = 'pill error';
      txt.textContent = 'model failed — see console';
      $('#runmeta').textContent = h.message;
      return;
    }
    pill.className = 'pill loading';
    txt.textContent = h.message || 'loading model…';
  } catch {
    $('#engine-text').textContent = 'server unreachable';
  }
  setTimeout(pollHealth, 700);
}

/* ══════════════════════════ hero ══════════════════════════ */

function renderHeroStats() {
  const m = STATE.meta;
  if (m.best_epoch) $('#s-acc').textContent = pct(m.best_epoch.val_acc, 2);
  $('#s-imgs').textContent = m.total_images.toLocaleString();
  $('#s-classes').textContent = m.classes.length;
}

function renderFooter() {
  const m = STATE.meta, h = m.hyper;
  $('#footmeta').textContent =
    `${h.backbone} · ${h.image_size}px · batch ${h.batch_size} · ` +
    `${h.epochs} epochs · seed ${h.seed} · ` +
    `${m.total_images.toLocaleString()} images · ${m.classes.length} classes`;
}

/* ══════════════════════════ gallery ══════════════════════════ */

function renderFilters() {
  const wrap = $('#class-filter');
  const mk = (key, label) => {
    const b = document.createElement('button');
    b.className = 'chip' + (STATE.filter === key ? ' on' : '');
    b.textContent = label;
    b.onclick = () => { STATE.filter = key; renderFilters(); renderGallery(); };
    return b;
  };
  wrap.replaceChildren(mk('all', 'All classes'),
    ...STATE.meta.classes.map(c => mk(c, pretty(c).replace(' — ', ' · '))));
}

function renderGallery() {
  const g = $('#gallery');
  const items = STATE.samples.filter(s => STATE.filter === 'all' || s.label === STATE.filter);
  g.replaceChildren(...items.map(s => {
    const d = document.createElement('div');
    d.className = 'thumb' + (STATE.selected?.rel === s.rel ? ' on' : '');
    d.title = `${s.pretty}\ntypical: ${s.typical_temp} °C, ${s.typical_hum}% RH`;
    d.innerHTML =
      `<img loading="lazy" src="/file?p=${encodeURIComponent(s.rel)}" alt="${s.pretty}">` +
      `<div class="tag">${s.pretty.split(' — ')[1]}</div>`;
    d.onclick = () => selectSample(s);
    return d;
  }));
}

function selectSample(s) {
  STATE.selected = { rel: s.rel, label: s.label, pretty: s.pretty };
  $('#sel-img').src = `/file?p=${encodeURIComponent(s.rel)}`;
  $('#sel-name').textContent = s.pretty;
  $('#sel-hint').innerHTML =
    `Ground truth. Literature-typical conditions for this class: ` +
    `<b>${s.typical_temp} °C</b>, <b>${s.typical_hum}% RH</b> — ` +
    `<a href="#" id="apply-typical" style="color:var(--gr)">apply</a>`;
  $('#apply-typical').onclick = e => {
    e.preventDefault();
    setEnv(s.typical_temp, s.typical_hum);
  };
  renderGallery();
  $('#btn-predict').disabled = $('#engine-pill').classList.contains('ready') === false;
}

function selectUpload(dataUrl, name) {
  STATE.selected = { dataUrl, pretty: name };
  $('#sel-img').src = dataUrl;
  $('#sel-name').textContent = name;
  $('#sel-hint').textContent = 'Uploaded image — ground truth unknown.';
  $$('.thumb').forEach(t => t.classList.remove('on'));
  $('#btn-predict').disabled = !$('#engine-pill').classList.contains('ready');
}

/* ══════════════════════════ controls ══════════════════════════ */

function setEnv(t, h) {
  $('#temp').value = t; $('#hum').value = h;
  syncEnvLabels();
}
function syncEnvLabels() {
  $('#temp-out').textContent = (+$('#temp').value).toFixed(1) + ' °C';
  $('#hum-out').textContent  = Math.round(+$('#hum').value) + ' %';
}

function setMode(useEnv) {
  STATE.useEnv = useEnv;
  $('#mode-env').classList.toggle('on', useEnv);
  $('#mode-noenv').classList.toggle('on', !useEnv);
  $('#envcontrols').classList.toggle('off', !useEnv);
  $('#modenote').innerHTML = useEnv
    ? 'The full multimodal path: your temperature and humidity go through the MLP branch ' +
      'and are fused with the visual features.'
    : 'No sensor reading, so nothing is invented. The leaf is classified at <b>every</b> point ' +
      'of the weather plane and the 441 distributions are averaged — the environment branch is ' +
      'integrated out rather than fed a made-up number.';
  if (STATE.selected && !STATE.busy && STATE.lastResult) predict();
}

function wireControls() {
  $('#mode-env').onclick   = () => setMode(true);
  $('#mode-noenv').onclick = () => setMode(false);

  $('#temp').addEventListener('input', syncEnvLabels);
  $('#hum').addEventListener('input', syncEnvLabels);
  syncEnvLabels();

  $$('.preset').forEach(b => b.onclick = () => {
    setEnv(+b.dataset.t, +b.dataset.h);
    if (STATE.selected && !STATE.busy) predict();
  });

  $('#btn-random').onclick = () => {
    const pool = STATE.samples.filter(s => STATE.filter === 'all' || s.label === STATE.filter);
    if (pool.length) selectSample(pool[Math.floor(Math.random() * pool.length)]);
  };

  $('#upload').addEventListener('change', e => {
    const f = e.target.files?.[0];
    if (!f) return;
    // base64 inflates by ~4/3, so keep the source well under the server's cap
    const LIMIT_MB = 8;
    if (f.size > LIMIT_MB * 1024 * 1024) {
      $('#sel-hint').innerHTML =
        `<span style="color:var(--red)">That image is ` +
        `${(f.size / 1024 / 1024).toFixed(1)} MB — please use one under ${LIMIT_MB} MB.</span>`;
      e.target.value = '';
      return;
    }
    const fr = new FileReader();
    fr.onerror = () => { $('#sel-hint').textContent = 'Could not read that file.'; };
    fr.onload = () => selectUpload(fr.result, f.name);
    fr.readAsDataURL(f);
  });

  $('#btn-predict').onclick = predict;

  // lightbox
  $('#lightbox').onclick = () => $('#lightbox').classList.add('hidden');
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape') $('#lightbox').classList.add('hidden');
  });
}

/* ══════════════════════════ inference ══════════════════════════ */

async function predict() {
  if (!STATE.selected || STATE.busy) return;
  STATE.busy = true;
  const btn = $('#btn-predict');
  btn.disabled = true; btn.textContent = 'Running forward pass…';
  $('#runmeta').textContent = 'encoding image → fusing environment → 441-point sweep';

  const body = {
    temperature: +$('#temp').value,
    humidity: +$('#hum').value,
    use_env: STATE.useEnv,
    sweep: true,
  };
  if (STATE.selected.rel) body.rel = STATE.selected.rel;
  else body.data_url = STATE.selected.dataUrl;

  try {
    const t0 = performance.now();
    const res = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.message || data.error || 'request failed');

    STATE.lastResult = data;
    renderResult(data);
    drawSweep(data);
    renderTrace(data);
    $('#runmeta').textContent =
      `${Math.round(performance.now() - t0)} ms round-trip · ` +
      `CNN encode ${data.timing_ms.cnn} ms · 442 forward passes · ${data.device.toUpperCase()}`;
  } catch (err) {
    // Never leave a stale diagnosis on screen after a failed run.
    STATE.lastResult = null;
    $('#result-body').classList.add('hidden');
    $('#result-empty').classList.remove('hidden');
    $('#result-empty').innerHTML =
      `<div class="empty-icon">⚠️</div>` +
      `<p style="color:var(--red)">Inference failed</p>` +
      `<p class="tiny">${err.message}</p>`;
    $('#sweep-empty').classList.remove('hidden');
    $('#sweep-empty').textContent = 'No decision map — the last run did not complete.';
    $('#trace-body').classList.add('hidden');
    $('#trace-empty').classList.remove('hidden');
    $('#runmeta').textContent = 'error: ' + err.message;
  } finally {
    STATE.busy = false;
    btn.disabled = false; btn.textContent = 'Diagnose';
  }
}

function renderResult(d) {
  $('#result-empty').classList.add('hidden');
  $('#result-body').classList.remove('hidden');

  const top = d.predicted_class;
  $('#v-label').textContent = pretty(top);
  const path = STATE.meta.pathogen[top];
  $('#v-path').textContent = path === '—' ? 'no pathogen — healthy tissue' : path;

  $('#v-conf').textContent = pct(d.confidence, 1);
  // 2πr = 264 for r = 42
  requestAnimationFrame(() => {
    $('#v-ring').style.strokeDashoffset = String(264 * (1 - d.confidence));
  });

  const truth = STATE.selected?.label;
  const note = truth
    ? (truth === top
        ? '✓ Matches the ground-truth label of the selected sample.'
        : `✗ Ground truth is <b>${pretty(truth)}</b> — this one is wrong.`)
    : 'Uploaded image — no ground truth to check against.';
  $('#v-note').innerHTML = note + '<br>' + (d.used_env
    ? `Multimodal: image + ${d.input.temperature} °C / ${d.input.humidity}% RH.`
    : `Image only — environment marginalised over 441 weather states.`);

  // full probability distribution
  const bars = $('#bars');
  bars.replaceChildren(...d.ranking.map((idx, rank) => {
    const cls = d.classes[idx], p = d.probs[idx];
    const el = document.createElement('div');
    el.className = 'bar' + (rank === 0 ? ' top' : '');
    el.innerHTML =
      `<div class="nm">${pretty(cls)}</div>` +
      `<div class="pc">${p < 0.001 ? '<0.1%' : pct(p, 1)}</div>` +
      `<div class="track"><div class="fill"></div></div>`;
    requestAnimationFrame(() => {
      el.querySelector('.fill').style.width = Math.max(p * 100, p > 0 ? 0.6 : 0) + '%';
    });
    return el;
  }));

  // ablation: env-marginalised vs. actual reading
  const abl = $('.ablation');
  if (!d.used_env) {
    abl.style.display = 'none';
    return;
  }
  abl.style.display = '';
  $('#ab-env').textContent = `${d.input.temperature} °C / ${d.input.humidity}% RH`;
  const list = $('#ablation-list');
  const shown = d.ranking.slice(0, 4);
  list.replaceChildren(...shown.map(idx => {
    const cls = d.classes[idx];
    const base = d.env_marginal[idx], now = d.env_probs[idx], delta = now - base;
    const cd = Math.abs(delta) < 0.005 ? 'flat' : (delta > 0 ? 'up' : 'down');
    const sign = delta > 0 ? '+' : '';
    const row = document.createElement('div');
    row.className = 'abrow';
    row.innerHTML =
      `<div class="abname"><span>${pretty(cls)}</span>` +
      `<span class="abdelta ${cd}">${sign}${(delta * 100).toFixed(1)} pts</span></div>` +
      `<div class="abtrack"><div class="abbase" style="width:${(base * 100).toFixed(2)}%"></div>` +
      `<div class="abnew"></div></div>`;
    requestAnimationFrame(() => {
      row.querySelector('.abnew').style.width = (now * 100).toFixed(2) + '%';
    });
    return row;
  }));
}

/* ══════════════════════════ decision map ══════════════════════════ */

function drawSweep(d) {
  const s = d.sweep;
  if (!s) return;
  $('#sweep-empty').classList.add('hidden');

  const cv = $('#sweep'), ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height;
  const PL = 62, PR = 16, PT = 16, PB = 46;
  const gw = W - PL - PR, gh = H - PT - PB;
  const nT = s.temps.length, nH = s.humidities.length;
  const cw = gw / nT, ch = gh / nH;

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#0f1a16';
  ctx.fillRect(PL, PT, gw, gh);

  const tally = {};
  for (let j = 0; j < nH; j++) {
    for (let i = 0; i < nT; i++) {
      const k = j * nT + i;
      const cls = d.classes[s.argmax[k]];
      const conf = s.confidence[k];
      tally[cls] = (tally[cls] || 0) + 1;
      // humidity increases upward
      const x = PL + i * cw;
      const y = PT + gh - (j + 1) * ch;
      ctx.globalAlpha = 0.24 + 0.76 * Math.min(1, Math.max(0, (conf - 0.11) / 0.89));
      ctx.fillStyle = colorOf(cls);
      ctx.fillRect(Math.round(x), Math.round(y), Math.ceil(cw) + 1, Math.ceil(ch) + 1);
    }
  }
  ctx.globalAlpha = 1;

  // axes
  ctx.strokeStyle = '#2d4a3c'; ctx.lineWidth = 1;
  ctx.strokeRect(PL + .5, PT + .5, gw, gh);
  ctx.fillStyle = '#6c8a7b';
  ctx.font = '12px ui-monospace, Consolas, monospace';
  ctx.textAlign = 'center';
  for (let i = 0; i < nT; i += 4) {
    const x = PL + (i + .5) * cw;
    ctx.fillText(s.temps[i].toFixed(0), x, H - PB + 18);
    ctx.beginPath(); ctx.moveTo(x, PT + gh); ctx.lineTo(x, PT + gh + 4); ctx.stroke();
  }
  ctx.textAlign = 'right';
  for (let j = 0; j < nH; j += 4) {
    const y = PT + gh - (j + .5) * ch;
    ctx.fillText(s.humidities[j].toFixed(0) + '%', PL - 9, y + 4);
    ctx.beginPath(); ctx.moveTo(PL - 4, y); ctx.lineTo(PL, y); ctx.stroke();
  }
  ctx.fillStyle = '#9db5a8';
  ctx.font = '13px "Segoe UI", system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('temperature (°C)', PL + gw / 2, H - 8);
  ctx.save();
  ctx.translate(15, PT + gh / 2); ctx.rotate(-Math.PI / 2);
  ctx.fillText('relative humidity', 0, 0);
  ctx.restore();

  // current reading marker (only meaningful when a reading was actually supplied)
  if (d.used_env) {
    const tMin = s.temps[0], tMax = s.temps[nT - 1];
    const hMin = s.humidities[0], hMax = s.humidities[nH - 1];
    const mx = PL + ((d.input.temperature - tMin) / (tMax - tMin)) * gw;
    const my = PT + gh - ((d.input.humidity - hMin) / (hMax - hMin)) * gh;
    ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 2.4;
    ctx.beginPath();
    ctx.moveTo(mx - 11, my); ctx.lineTo(mx + 11, my);
    ctx.moveTo(mx, my - 11); ctx.lineTo(mx, my + 11);
    ctx.stroke();
    ctx.beginPath(); ctx.arc(mx, my, 7, 0, 2 * Math.PI); ctx.stroke();
  }

  // legend
  const total = nT * nH;
  const entries = Object.entries(tally).sort((a, b) => b[1] - a[1]);
  $('#sweep-legend').replaceChildren(
    ...entries.map(([cls, n]) => {
      const el = document.createElement('div');
      el.className = 'legitem';
      el.innerHTML =
        `<i class="legswatch" style="background:${colorOf(cls)}"></i>` +
        `<b>${pretty(cls)}</b><span class="legpct">${(n / total * 100).toFixed(0)}%</span>`;
      return el;
    }),
    (() => {
      const p = document.createElement('p');
      p.className = 'tiny';
      p.style.marginTop = '6px';
      p.textContent = entries.length === 1
        ? 'One class wins everywhere — the visual evidence alone is decisive for this leaf.'
        : `${entries.length} different classes win somewhere on this plane. The weather flips ` +
          `the diagnosis, which is exactly the behaviour the fusion head was built for.`;
      return p;
    })(),
  );
}

/* ══════════════════════════ hyperparameters ══════════════════════════ */

function renderHyper() {
  const h = STATE.meta.hyper;
  const cells = [
    ['backbone', h.backbone],
    ['image size', h.image_size + ' px'],
    ['batch size', h.batch_size],
    ['epochs (phase 2)', h.epochs],
    ['learning rate', h.lr],
    ['weight decay', h.weight_decay],
    ['dropout', h.dropout],
    ['image feature dim', h.cnn_feat_dim],
    ['env feature dim', h.env_feat_dim],
    ['fusion hidden', h.fusion_hidden],
    ['train / val / test', h.splits.map(x => Math.round(x * 100)).join(' / ')],
    ['seed', h.seed],
  ];
  $('#hyper').replaceChildren(...cells.map(([k, v]) => {
    const d = document.createElement('div');
    d.className = 'hcell';
    d.innerHTML = `<div class="hk">${k}</div><div class="hv">${v}</div>`;
    return d;
  }));
}

/* ══════════════════════════ architecture ══════════════════════════ */

const BRANCH_COLOR = { image: '#5aa9e6', env: '#f0b429', fusion: '#a78bfa' };
const BRANCH_NAME  = { image: 'Vision branch', env: 'Environment branch', fusion: 'Fusion head' };

async function loadArchitecture(retry = 0) {
  let a;
  try {
    a = await fetch('/api/architecture').then(r => r.json());
  } catch { return; }
  if (a.error) {                       // model still warming up
    if (retry < 20) setTimeout(() => loadArchitecture(retry + 1), 1000);
    return;
  }
  STATE.arch = a;
  renderParamBar(a);
  renderLayerFilter();
  renderLayerTable();
}

function renderParamBar(a) {
  const total = a.total_params;
  const order = ['image', 'fusion', 'env'];
  const bar = $('#parambar');
  bar.replaceChildren(...order.map(b => {
    const n = a.by_branch[b] || 0, share = n / total * 100;
    const d = document.createElement('div');
    d.style.background = BRANCH_COLOR[b];
    d.title = `${BRANCH_NAME[b]}: ${n.toLocaleString()} params (${share.toFixed(2)}%)`;
    d.textContent = share > 7 ? share.toFixed(1) + '%' : '';
    requestAnimationFrame(() => { d.style.width = Math.max(share, 0.35) + '%'; });
    return d;
  }));
  $('#paramlegend').replaceChildren(...order.map(b => {
    const n = a.by_branch[b] || 0;
    const el = document.createElement('div');
    el.className = 'plegend';
    el.innerHTML = `<i style="background:${BRANCH_COLOR[b]}"></i>` +
      `<b>${BRANCH_NAME[b]}</b> <span class="mono">${n.toLocaleString()} ` +
      `(${(n / total * 100).toFixed(2)}%)</span>`;
    return el;
  }), (() => {
    const p = document.createElement('p');
    p.className = 'tiny'; p.style.width = '100%'; p.style.margin = '10px 0 0';
    p.innerHTML = `Total <b>${total.toLocaleString()}</b> parameters. The environment branch ` +
      `is <b>${(a.by_branch.env / total * 100).toFixed(2)}%</b> of them — about ` +
      `<b>${Math.round(a.by_branch.image / a.by_branch.env).toLocaleString()}×</b> smaller than ` +
      `the vision branch — yet the image-only toggle in the demo shows it changing the answer. ` +
      `Two inputs are enough to move a decision when they are the <i>right</i> two.`;
    return p;
  })());
}

function renderLayerFilter() {
  const wrap = $('#layerfilter');
  const mk = (key, label, group) => {
    const cur = group === 'view' ? (STATE.layerView || 'simple') : (STATE.layerFilter || 'all');
    const b = document.createElement('button');
    b.className = 'chip' + (cur === key ? ' on' : '');
    b.textContent = label;
    b.onclick = () => {
      if (group === 'view') STATE.layerView = key; else STATE.layerFilter = key;
      renderLayerFilter(); renderLayerTable();
    };
    return b;
  };
  const sep = () => { const s = document.createElement('span'); s.className = 'chipsep'; return s; };
  wrap.replaceChildren(
    mk('simple', 'Layers only', 'view'),
    mk('detailed', 'Every operation', 'view'),
    sep(),
    mk('all', 'Both branches', 'filter'),
    ...['image', 'env', 'fusion'].map(b => mk(b, BRANCH_NAME[b], 'filter')),
  );
}

function renderLayerTable() {
  const a = STATE.arch;
  if (!a) return;
  const f = STATE.layerFilter || 'all';
  const simple = (STATE.layerView || 'simple') === 'simple';

  let rows = a.layers.filter(r => f === 'all' || r.branch === f);
  if (simple) rows = rows.filter(r => r.core);

  let body = '', lastBranch = null;
  for (const r of rows) {
    if (r.branch !== lastBranch) {
      const n = rows.filter(x => x.branch === r.branch && x.core).length;
      body += `<tr class="branchrow"><td colspan="6">
        <span class="bdot" style="background:${BRANCH_COLOR[r.branch]}"></span>
        ${BRANCH_NAME[r.branch]} <span class="bcount">${n} layers</span></td></tr>`;
      lastBranch = r.branch;
    }
    const shape = r.out_shape ? r.out_shape.slice(1).join(' × ') : '—';
    const num = r.core
      ? `<span class="lnum">${r.layer_no}</span>`
      : `<span class="lnum sub">·</span>`;
    const name = r.core
      ? `<b>${r.role}</b>`
      : `<span class="lsupport">${r.type}</span>`;
    body += `<tr class="${r.core ? '' : 'supportrow'}">
      <td class="lno">${num}</td>
      <td class="lname">${name}</td>
      <td class="mono lmod">${r.label}</td>
      <td class="mono">${shape}</td>
      <td class="pcount ${r.params ? '' : 'zero'}">${r.params.toLocaleString()}</td>
      <td class="lnote">${r.note || ''}</td>
    </tr>`;
  }

  $('#layertable').innerHTML =
    `<thead><tr><th>#</th><th>Layer</th><th>Module</th><th>Output shape</th>
       <th style="text-align:right">Params</th><th>What it does</th></tr></thead>
     <tbody>${body}</tbody>`;

  const core = a.layers.filter(r => r.core).length;
  $('#layercount').innerHTML = simple
    ? `Showing the <b>${core}</b> layers a textbook would count. ` +
      `Switch to <i>Every operation</i> to also see the ${a.layers.length - core} ` +
      `BatchNorm, ReLU and Dropout steps between them.`
    : `Showing all <b>${a.layers.length}</b> operations, including the ` +
      `${a.layers.length - core} normalisation, activation and dropout steps that sit ` +
      `between the numbered layers.`;
}

/* ══════════════════════════ live forward-pass trace ══════════════════════ */

const TRACE_STAGES = [
  ['input', 'image', 'Input tensor',
   'Resized to 246 px, centre-cropped to 224, then normalised with ImageNet channel statistics — the same transform used during training.'],
  ['img_feat', 'image', 'Vision features',
   'EfficientNet-B0 pools to 1280-d, then the projection head compresses to 512 with BatchNorm, ReLU and dropout.'],
  ['env_feat', 'env', 'Environment features',
   'Temperature and humidity are z-scored, then widened 2 → 64 → 32 so this tiny signal reaches the fusion point on a comparable scale to the image features.'],
  ['fused', 'fusion', 'Fused vector',
   'Plain concatenation: 512 image dimensions followed by 32 environmental ones, giving the classifier a single 544-d joint representation.'],
  ['logits', 'fusion', 'Class logits',
   'Three fully-connected layers reduce 544 → 256 → 128 → 9. These raw scores become probabilities under a softmax.'],
];

function renderTrace(d) {
  const t = d.trace;
  if (!t) return;
  $('#trace-empty').classList.add('hidden');
  $('#trace-body').classList.remove('hidden');

  const feed = $('#tracefeed');
  feed.replaceChildren(...TRACE_STAGES.map(([key, branch, name, what]) => {
    const s = t[key];
    const shape = s.shape.slice(1).join(' × ');
    const el = document.createElement('div');
    el.className = 'tstage';
    const extra = key === 'env_feat'
      ? `<div class="tstage-what" style="margin-top:4px">Your reading ${t.env_raw.temperature} °C / ` +
        `${t.env_raw.humidity}% RH normalises to <b>${t.env_norm.temperature}</b>, ` +
        `<b>${t.env_norm.humidity}</b>.</div>` : '';
    el.innerHTML =
      `<div class="tstage-l">
         <div class="tstage-n"><i style="background:${BRANCH_COLOR[branch]}"></i>${name}</div>
         <div class="tstage-shape">${shape}</div>
       </div>
       <div class="tstage-r">
         <div class="tstage-what">${what}${extra}</div>
         <div class="tmetrics">
           <span>mean <b>${s.mean}</b></span>
           <span>std <b>${s.std}</b></span>
           <span>range <b>${s.min}</b> … <b>${s.max}</b></span>
           <span>‖x‖₂ <b>${s.l2}</b></span>
           <span>active <b>${s.active_pct}%</b></span>
         </div>
         <div class="tact"><div></div></div>
       </div>`;
    requestAnimationFrame(() => {
      el.querySelector('.tact div').style.width = s.active_pct + '%';
    });
    return el;
  }));
}

/* ══════════════════════════ environment section ══════════════════════════ */

function renderEnvTable() {
  const m = STATE.meta;
  const rows = m.classes.map(c => {
    const e = m.env_params[c];
    const [tm, ts] = e.temp, [hm, hs] = e.humidity;
    return `<tr>
      <td><span class="swatch-cell" style="background:${colorOf(c)}"></span>${pretty(c)}</td>
      <td class="pathogen">${m.pathogen[c]}</td>
      <td class="mono">${tm.toFixed(1)} ± ${ts.toFixed(1)}</td>
      <td class="mono">${hm.toFixed(1)} ± ${hs.toFixed(1)}</td>
      <td class="mono">${(tm - 2 * ts).toFixed(0)}–${(tm + 2 * ts).toFixed(0)} °C</td>
      <td class="mono">${(hm - 2 * hs).toFixed(0)}–${Math.min(100, hm + 2 * hs).toFixed(0)} %</td>
      <td class="mono">${m.counts[c].toLocaleString()}</td>
    </tr>`;
  }).join('');

  $('#envtable').innerHTML =
    `<thead><tr>
       <th>Class</th><th>Pathogen</th><th>Temp μ ± σ</th><th>Humidity μ ± σ</th>
       <th>95% temp band</th><th>95% RH band</th><th>Images</th>
     </tr></thead><tbody>${rows}</tbody>`;
}

/* Reproduce the generator client-side (seeded) so the plane is drawn from the
   same distributions config.py specifies. */
function mulberry32(a) {
  return function () {
    a |= 0; a = a + 0x6D2B79F5 | 0;
    let t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}
function gauss(rnd) {
  let u = 0, v = 0;
  while (u === 0) u = rnd();
  while (v === 0) v = rnd();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function drawEnvScatter() {
  const m = STATE.meta;
  const cv = $('#envcanvas'), ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height;
  const PL = 66, PR = 18, PT = 18, PB = 52;
  const gw = W - PL - PR, gh = H - PT - PB;
  const T0 = 8, T1 = 38, H0 = 25, H1 = 102;
  const sx = t => PL + (t - T0) / (T1 - T0) * gw;
  const sy = h => PT + gh - (h - H0) / (H1 - H0) * gh;

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#0d1714'; ctx.fillRect(PL, PT, gw, gh);

  // grid
  ctx.strokeStyle = 'rgba(45,74,60,.55)'; ctx.lineWidth = 1;
  for (let t = 10; t <= 36; t += 5) {
    ctx.beginPath(); ctx.moveTo(sx(t), PT); ctx.lineTo(sx(t), PT + gh); ctx.stroke();
  }
  for (let h = 30; h <= 100; h += 10) {
    ctx.beginPath(); ctx.moveTo(PL, sy(h)); ctx.lineTo(PL + gw, sy(h)); ctx.stroke();
  }

  // points
  const rnd = mulberry32(42);
  m.classes.forEach(c => {
    const [tm, ts] = m.env_params[c].temp, [hm, hs] = m.env_params[c].humidity;
    ctx.fillStyle = colorOf(c);
    ctx.globalAlpha = 0.42;
    for (let i = 0; i < 180; i++) {
      const t = Math.min(45, Math.max(0, tm + gauss(rnd) * ts));
      const h = Math.min(100, Math.max(0, hm + gauss(rnd) * hs));
      ctx.beginPath(); ctx.arc(sx(t), sy(h), 2.1, 0, 2 * Math.PI); ctx.fill();
    }
    // 1σ ellipse
    ctx.globalAlpha = 0.95;
    ctx.strokeStyle = colorOf(c); ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.ellipse(sx(tm), sy(hm),
      Math.abs(sx(tm + ts) - sx(tm)), Math.abs(sy(hm + hs) - sy(hm)),
      0, 0, 2 * Math.PI);
    ctx.stroke();
  });
  ctx.globalAlpha = 1;

  // axes
  ctx.strokeStyle = '#2d4a3c';
  ctx.strokeRect(PL + .5, PT + .5, gw, gh);
  ctx.fillStyle = '#6c8a7b';
  ctx.font = '12px ui-monospace, Consolas, monospace';
  ctx.textAlign = 'center';
  for (let t = 10; t <= 36; t += 5) ctx.fillText(t, sx(t), PT + gh + 18);
  ctx.textAlign = 'right';
  for (let h = 30; h <= 100; h += 10) ctx.fillText(h + '%', PL - 9, sy(h) + 4);
  ctx.fillStyle = '#9db5a8';
  ctx.font = '13px "Segoe UI", system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('temperature (°C)', PL + gw / 2, H - 12);
  ctx.save();
  ctx.translate(16, PT + gh / 2); ctx.rotate(-Math.PI / 2);
  ctx.fillText('relative humidity', 0, 0);
  ctx.restore();

  $('#envlegend').replaceChildren(
    ...m.classes.map(c => {
      const el = document.createElement('div');
      el.className = 'legitem';
      el.innerHTML = `<i class="legswatch" style="background:${colorOf(c)}"></i><b>${pretty(c)}</b>`;
      return el;
    }),
    (() => {
      const p = document.createElement('p');
      p.className = 'tiny'; p.style.marginTop = '8px';
      p.textContent = '180 samples drawn per class from the config.py distributions, ' +
        'with 1σ ellipses. Note how the two late blights sit in the cool-saturated corner ' +
        'while the early blights sit hot — but also how heavily the healthy classes overlap. ' +
        'Environment alone cannot separate these nine classes; that is why it is a second ' +
        'branch and not the whole model.';
      return p;
    })(),
  );
}

/* ══════════════════════════ results ══════════════════════════ */

function renderScores() {
  const m = STATE.meta;
  const best = m.best_epoch, base = m.baseline;
  const last = m.training_log[m.training_log.length - 1];
  const cards = [
    ['best val accuracy', pct(best.val_acc, 2), `epoch ${best.epoch} of ${m.training_log.length}`],
    ['final train accuracy', pct(last.train_acc, 2), `epoch ${last.epoch}`],
    ['image-only baseline', base.accuracy ? pct(base.accuracy, 2) : '—', 'test set, no env branch'],
    ['baseline macro F1', base.macro_f1 ? base.macro_f1.toFixed(4) : '—', '9-class average'],
    ['train / val gap', ((last.train_acc - best.val_acc) * 100).toFixed(2) + ' pts',
      'negative ⇒ no overfitting'],
  ];
  $('#scorerow').replaceChildren(...cards.map(([k, v, n]) => {
    const d = document.createElement('div');
    d.className = 'score';
    d.innerHTML = `<div class="sv">${v}</div><div class="sk">${k}</div><div class="sn">${n}</div>`;
    return d;
  }));
}

function drawCurve() {
  const log = STATE.meta.training_log;
  if (!log.length) return;
  const cv = $('#curve'), ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height;
  const PL = 62, PR = 18, PT = 18, PB = 40;
  const gw = W - PL - PR, gh = H - PT - PB;

  const all = log.flatMap(r => [r.train_acc, r.val_acc]);
  const lo = Math.floor(Math.min(...all) * 200) / 200 - 0.002;
  const hi = 1.0;
  const sx = e => PL + (e - 1) / (log.length - 1) * gw;
  const sy = a => PT + gh - (a - lo) / (hi - lo) * gh;

  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = 'rgba(45,74,60,.5)'; ctx.lineWidth = 1;
  ctx.fillStyle = '#6c8a7b';
  ctx.font = '11px ui-monospace, Consolas, monospace';
  ctx.textAlign = 'right';
  const steps = 5;
  for (let i = 0; i <= steps; i++) {
    const a = lo + (hi - lo) * i / steps;
    const y = sy(a);
    ctx.beginPath(); ctx.moveTo(PL, y); ctx.lineTo(PL + gw, y); ctx.stroke();
    ctx.fillText((a * 100).toFixed(1) + '%', PL - 9, y + 4);
  }
  ctx.textAlign = 'center';
  for (let e = 1; e <= log.length; e += 4) ctx.fillText(e, sx(e), PT + gh + 18);
  ctx.fillStyle = '#9db5a8';
  ctx.font = '12px "Segoe UI", system-ui, sans-serif';
  ctx.fillText('epoch', PL + gw / 2, H - 6);

  const line = (key, color, fill) => {
    ctx.beginPath();
    log.forEach((r, i) => i ? ctx.lineTo(sx(r.epoch), sy(r[key])) : ctx.moveTo(sx(r.epoch), sy(r[key])));
    if (fill) {
      ctx.save();
      ctx.lineTo(sx(log.length), PT + gh); ctx.lineTo(sx(1), PT + gh); ctx.closePath();
      const g = ctx.createLinearGradient(0, PT, 0, PT + gh);
      g.addColorStop(0, color + '38'); g.addColorStop(1, color + '00');
      ctx.fillStyle = g; ctx.fill();
      ctx.restore();
      ctx.beginPath();
      log.forEach((r, i) => i ? ctx.lineTo(sx(r.epoch), sy(r[key])) : ctx.moveTo(sx(r.epoch), sy(r[key])));
    }
    ctx.strokeStyle = color; ctx.lineWidth = 2.2; ctx.stroke();
  };
  line('train_acc', '#5aa9e6', false);
  line('val_acc', '#3ddc84', true);

  const best = STATE.meta.best_epoch;
  ctx.fillStyle = '#f0b429';
  ctx.beginPath(); ctx.arc(sx(best.epoch), sy(best.val_acc), 5, 0, 2 * Math.PI); ctx.fill();
  ctx.strokeStyle = 'rgba(240,180,41,.45)'; ctx.setLineDash([4, 4]); ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(sx(best.epoch), sy(best.val_acc)); ctx.lineTo(sx(best.epoch), PT + gh);
  ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = '#f0b429';
  ctx.font = '11px ui-monospace, Consolas, monospace';
  ctx.textAlign = sx(best.epoch) > PL + gw * .7 ? 'right' : 'left';
  ctx.fillText(` best ${(best.val_acc * 100).toFixed(2)}% @ epoch ${best.epoch}`,
    sx(best.epoch), sy(best.val_acc) - 11);
}

function renderCompare() {
  const m = STATE.meta;
  const multi = m.best_epoch.val_acc;
  const base = m.baseline.accuracy;
  if (!base) return;
  const rows = [
    ['multi', 'Multimodal — image + temperature + humidity', multi,
     `best validation accuracy, epoch ${m.best_epoch.epoch}`],
    ['base', 'Image-only baseline — EfficientNet-B0 alone', base,
     'held-out test accuracy, identical backbone and protocol'],
  ];
  // zoom the axis so a sub-point difference is actually visible
  const floor = 0.985;
  $('#comparebars').replaceChildren(...rows.map(([k, label, v, note]) => {
    const d = document.createElement('div');
    d.className = 'cmp ' + k;
    d.innerHTML =
      `<div class="cmphead"><b>${label}</b><span class="cmpval">${pct(v, 2)}</span></div>` +
      `<div class="cmptrack"><div class="cmpfill"></div></div>` +
      `<div class="cmpnote">${note}</div>`;
    requestAnimationFrame(() => {
      d.querySelector('.cmpfill').style.width =
        Math.max(4, (v - floor) / (1 - floor) * 100).toFixed(1) + '%';
    });
    return d;
  }), (() => {
    const p = document.createElement('p');
    p.className = 'tiny'; p.style.marginTop = '4px';
    p.innerHTML = `Bars are scaled from ${pct(floor, 1)} to 100% so the margin is legible — ` +
      `the absolute difference is <b>${((multi - base) * 100).toFixed(2)} percentage points</b>, ` +
      `roughly a ${((1 - multi) / (1 - base)).toFixed(2)}× change in error rate. ` +
      `Note the two numbers come from different splits (validation vs. test), so treat this as ` +
      `indicative rather than a controlled head-to-head.`;
    return p;
  })());
}

function figCard(base, name, title, caption) {
  const d = document.createElement('div');
  d.className = 'fig';
  const url = `/file?p=${encodeURIComponent(base + '/' + name)}`;
  d.innerHTML =
    `<img loading="lazy" src="${url}" alt="${title}">` +
    `<div class="figcap"><b>${title}</b><span>${caption || ''}</span></div>`;
  d.onclick = () => {
    $('#lb-img').src = url;
    $('#lb-cap').textContent = title + (caption ? ' — ' + caption : '');
    $('#lightbox').classList.remove('hidden');
  };
  return d;
}

function renderFigures() {
  const f = STATE.meta.figures;
  $('#fig-results').replaceChildren(...f.results.map(x => figCard('results', ...x)));
  $('#fig-baseline').replaceChildren(...f.baseline.map(x => figCard('results/baseline', ...x)));
  $('#fig-dataset').replaceChildren(...f.dataset.map(x => figCard('results/report_assets', ...x)));
  $('#fig-arch').replaceChildren(...f.architecture.map(x => figCard('results/generated', ...x)));
}

function renderClassGrid() {
  const m = STATE.meta;
  const max = Math.max(...Object.values(m.counts));
  $('#classgrid').replaceChildren(...m.classes.map(c => {
    const n = m.counts[c];
    const sp = m.splits;
    const tr = sp.Train?.[c], va = sp.Validation?.[c], te = sp.Test?.[c];
    const d = document.createElement('div');
    d.className = 'cls';
    d.style.borderLeftColor = colorOf(c);
    d.innerHTML =
      `<div class="cn">${pretty(c)}</div>` +
      `<div class="cp">${m.pathogen[c]}</div>` +
      `<div class="cbar"><div class="cbf" style="width:${(n / max * 100).toFixed(1)}%;` +
        `background:${colorOf(c)}"></div></div>` +
      `<div class="cmeta"><span>${n.toLocaleString()} images</span>` +
      `<span>${tr ? `${tr} / ${va} / ${te}` : ''}</span></div>`;
    return d;
  }));
}

boot();
