// Federated CSI Feedback — interactive laboratory.
//
// Four separate workflows, each doing what its button says:
//   - Run new simulation      : generates a fresh channel realisation from
//                               physical parameters and runs encode -> decode
//   - Reconstruct a sample    : replays one of the 20 shipped Python samples
//   - Compare training methods: runs all four regimes on the same input
//   - Verify against PyTorch  : checks the ONNX graphs and the channel pipeline
//
// Every number shown is computed in the page at the moment it is shown, except
// where it is labelled as a stored measurement from the project's experiments.

'use strict';

const S = {
  sessions: {},          // regime -> {encoder, decoder}
  manifest: null,
  samples: null,         // {data: Float32Array, n, shape}
  refMetrics: null,      // reference_metrics.json (stored)
  perScenario: null,     // per_scenario_metrics.json (stored)
  channelCfg: null,      // channel_vectors.json
  current: null,         // the sample currently loaded in the lab
  browserLatency: {},    // regime -> measured ms/sample in THIS browser
};

const REGIMES = ['centralised', 'federated-iid', 'federated-noniid', 'local'];
const REGIME_LABEL = {
  'centralised': 'Centralised',
  'federated-iid': 'Federated (IID)',
  'federated-noniid': 'Federated (non-IID)',
  'local': 'Local only',
};
const NT = 16, KEEP = 16, N = NT * KEEP;

const $ = s => document.querySelector(s);
const $$ = s => Array.from(document.querySelectorAll(s));

// ---------------------------------------------------------------- status ---
function setStatus(msg, kind) {
  const el = $('#status');
  el.textContent = msg;
  el.className = kind || '';
}
function progress(frac, msg) {
  const b = $('#progress'), f = $('#progress-fill'), t = $('#progress-text');
  if (frac === null) { b.style.display = 'none'; return; }
  b.style.display = 'block';
  f.style.width = `${Math.round(100 * frac)}%`;
  t.textContent = msg || '';
}
function toast(msg, kind) {
  const el = $('#toast');
  el.textContent = msg;
  el.className = 'toast show ' + (kind || '');
  clearTimeout(el._t);
  el._t = setTimeout(() => { el.className = 'toast'; }, 4200);
}

// -------------------------------------------------------------- heatmaps ---
/**
 * Draw a 16x16 map with axis labels, a numerical colour bar, and per-cell
 * inspection on hover. `mode` picks the colour scale: 'mag' is sequential from
 * zero, 'signed' is diverging about zero.
 */
function drawMap(host, values, opts) {
  const {title, mode = 'mag', vmax = null, unit = '', subtitle = ''} = opts || {};
  host.innerHTML = '';

  const wrap = document.createElement('div');
  wrap.className = 'map';

  const head = document.createElement('div');
  head.className = 'map-title';
  head.innerHTML = `<span>${title}</span>` +
    (subtitle ? `<span class="map-sub">${subtitle}</span>` : '');
  wrap.appendChild(head);

  const grid = document.createElement('div');
  grid.className = 'map-grid';

  const ylab = document.createElement('div');
  ylab.className = 'axis-y';
  ylab.textContent = 'antenna index';
  grid.appendChild(ylab);

  const yt = document.createElement('div');
  yt.className = 'ticks-y';
  [0, 4, 8, 12, 15].forEach(i => {
    const s = document.createElement('span');
    s.style.top = `${(i + 0.5) / NT * 100}%`;
    s.textContent = i;
    yt.appendChild(s);
  });
  grid.appendChild(yt);

  const cv = document.createElement('canvas');
  cv.width = NT; cv.height = KEEP; cv.className = 'map-canvas';
  const ctx = cv.getContext('2d');
  const img = ctx.createImageData(NT, KEEP);

  let mx = vmax;
  if (mx === null) {
    mx = 0;
    for (const v of values) { const a = Math.abs(v); if (a > mx) mx = a; }
  }
  if (!(mx > 0)) mx = 1e-12;

  for (let k = 0; k < NT; k++) {
    for (let l = 0; l < KEEP; l++) {
      const v = values[k * KEEP + l];
      const o = 4 * (k * KEEP + l);
      let r, g, b;
      if (mode === 'signed') {
        const t = Math.max(-1, Math.min(1, v / mx));
        if (t >= 0) { r = Math.round(255 * t); g = Math.round(90 * t); b = Math.round(40 * t); }
        else { const u = -t; r = Math.round(40 * u); g = Math.round(110 * u); b = Math.round(255 * u); }
      } else {
        const t = Math.max(0, Math.min(1, Math.abs(v) / mx));
        // perceptually ordered dark -> blue -> cyan -> white
        r = Math.round(255 * Math.pow(t, 2.2));
        g = Math.round(255 * Math.pow(t, 1.3));
        b = Math.round(255 * Math.pow(t, 0.6));
      }
      img.data[o] = r; img.data[o + 1] = g; img.data[o + 2] = b; img.data[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  grid.appendChild(cv);

  // colour bar with numbers
  const bar = document.createElement('div');
  bar.className = 'cbar';
  const grad = document.createElement('div');
  grad.className = 'cbar-grad ' + (mode === 'signed' ? 'signed' : 'mag');
  bar.appendChild(grad);
  const nums = document.createElement('div');
  nums.className = 'cbar-nums';
  const fmt = x => Math.abs(x) >= 100 || (Math.abs(x) < 0.01 && x !== 0)
    ? x.toExponential(1) : x.toFixed(3);
  if (mode === 'signed') {
    nums.innerHTML = `<span>${fmt(mx)}</span><span>0</span><span>${fmt(-mx)}</span>`;
  } else {
    nums.innerHTML = `<span>${fmt(mx)}</span><span>${fmt(mx / 2)}</span><span>0</span>`;
  }
  bar.appendChild(nums);
  if (unit) {
    const u = document.createElement('div');
    u.className = 'cbar-unit'; u.textContent = unit;
    bar.appendChild(u);
  }
  grid.appendChild(bar);

  const xt = document.createElement('div');
  xt.className = 'ticks-x';
  [0, 4, 8, 12, 15].forEach(i => {
    const s = document.createElement('span');
    s.style.left = `${(i + 0.5) / KEEP * 100}%`;
    s.textContent = i;
    xt.appendChild(s);
  });
  grid.appendChild(xt);

  const xlab = document.createElement('div');
  xlab.className = 'axis-x';
  xlab.textContent = 'delay bin';
  grid.appendChild(xlab);

  wrap.appendChild(grid);

  const read = document.createElement('div');
  read.className = 'map-read';
  read.textContent = 'hover a cell to read its value';
  wrap.appendChild(read);

  cv.addEventListener('mousemove', e => {
    const r = cv.getBoundingClientRect();
    const l = Math.min(KEEP - 1, Math.max(0, Math.floor((e.clientX - r.left) / r.width * KEEP)));
    const k = Math.min(NT - 1, Math.max(0, Math.floor((e.clientY - r.top) / r.height * NT)));
    const v = values[k * KEEP + l];
    read.textContent = `antenna ${k}, delay bin ${l} → ${v.toExponential(4)}${unit ? ' ' + unit : ''}`;
  });
  cv.addEventListener('mouseleave', () => {
    read.textContent = 'hover a cell to read its value';
  });

  host.appendChild(wrap);
}

// ----------------------------------------------------------------- maths ---
function magnitude(t) {
  const m = new Float64Array(N);
  for (let i = 0; i < N; i++) m[i] = Math.hypot(t[i], t[N + i]);
  return m;
}
function metrics(orig, rec) {
  let num = 0, den = 0;
  for (let i = 0; i < 2 * N; i++) { const d = orig[i] - rec[i]; num += d * d; den += orig[i] * orig[i]; }
  const nmse = 10 * Math.log10(num / (den || 1e-12));
  // cosine from the magnitude of the COMPLEX inner product; a plain real dot
  // product disagrees with PyTorch by up to 0.014 and was wrong here once.
  let ipr = 0, ipi = 0, na = 0, nb = 0;
  for (let i = 0; i < N; i++) {
    const ar = orig[i], ai = orig[N + i], br = rec[i], bi = rec[N + i];
    ipr += ar * br + ai * bi;
    ipi += ai * br - ar * bi;
    na += ar * ar + ai * ai; nb += br * br + bi * bi;
  }
  const cos = Math.hypot(ipr, ipi) / (Math.sqrt(na) * Math.sqrt(nb) + 1e-12);
  return {nmse, cos};
}

// ------------------------------------------------------------- inference ---
async function encodeDecode(regime, tensor) {
  const s = S.sessions[regime];
  // Feed by the graph's own declared input name rather than a guessed one; these
  // graphs call it 'csi', and a hardcoded 'input' fails at run time.
  const encIn = s.encoder.inputNames[0], decIn = s.decoder.inputNames[0];
  const t0 = performance.now();
  const code = await s.encoder.run({[encIn]: new ort.Tensor('float32', tensor, [1, 2, NT, KEEP])});
  const codeT = code[s.encoder.outputNames[0]];
  const out = await s.decoder.run({[decIn]: codeT});
  const rec = out[s.decoder.outputNames[0]].data;
  const ms = performance.now() - t0;
  return {code: codeT.data, rec, ms};
}

// =============================================================== workflows ===

/** 1. Run a new simulation: generate a channel, then encode and decode it. */
async function runNewSimulation() {
  const btn = $('#btn-simulate');
  btn.disabled = true;
  try {
    const numPaths = +$('#paths').value;
    const spread = +$('#spread').value;
    const delay = +$('#delay').value;
    const seed = +$('#seed').value;
    const regime = $('#sim-regime').value;

    progress(0.1, 'generating a channel realisation…');
    await new Promise(r => setTimeout(r, 0));
    const t0 = performance.now();
    const gen = CSIChannel.generate({numPaths, angularSpreadDeg: spread,
                                     rmsDelaySpread: delay, seed});
    const genMs = performance.now() - t0;

    progress(0.5, 'running the encoder and decoder…');
    const {code, rec, ms} = await encodeDecode(regime, gen.tensor);
    const {nmse, cos} = metrics(gen.tensor, rec);

    S.current = {source: 'generated', tensor: gen.tensor, rec, code, regime,
                 params: {numPaths, spread, delay, seed}, paths: gen.paths, scale: gen.scale};

    progress(0.85, 'drawing…');
    renderReconstruction(gen.tensor, rec, code, {
      regime, nmse, cos, ms, genMs,
      caption: `generated in this browser · ${numPaths} paths · ${spread.toFixed(1)}° spread · ` +
               `delay spread ${delay.toFixed(1)} · seed ${seed}`,
      paths: gen.paths,
    });
    progress(null);
    toast(`Simulation complete — NMSE ${nmse.toFixed(2)} dB in ${ms.toFixed(1)} ms`, 'ok');
  } catch (e) {
    progress(null);
    toast('Simulation failed: ' + e.message, 'bad');
    $('#sim-error').textContent = 'The simulation did not complete: ' + e.message;
    $('#sim-error').style.display = 'block';
  } finally {
    btn.disabled = false;
  }
}

/** 2. Reconstruct one of the shipped Python samples. */
async function reconstructSample() {
  const btn = $('#btn-reconstruct');
  btn.disabled = true;
  try {
    const idx = +$('#sample-idx').value;
    const regime = $('#sim-regime').value;
    progress(0.3, 'loading the stored sample…');
    const tensor = S.samples.data.slice(idx * 2 * N, (idx + 1) * 2 * N);
    progress(0.6, 'running the encoder and decoder…');
    const {code, rec, ms} = await encodeDecode(regime, tensor);
    const {nmse, cos} = metrics(tensor, rec);

    S.current = {source: 'shipped', tensor, rec, code, regime, index: idx};
    const sm = S.samples.meta.samples ? S.samples.meta.samples[idx] : null;
    const scen = sm ? sm.scenario.replace(/_/g, ' ') : null;
    renderReconstruction(tensor, rec, code, {
      regime, nmse, cos, ms,
      caption: `stored sample #${idx}` + (scen ? ` · scenario ${scen}` : '') +
               ' · generated in Python, shipped with this page',
    });
    progress(null);
    toast(`Reconstructed sample #${idx} — NMSE ${nmse.toFixed(2)} dB`, 'ok');
  } catch (e) {
    progress(null);
    toast('Reconstruction failed: ' + e.message, 'bad');
  } finally {
    btn.disabled = false;
  }
}

function renderReconstruction(orig, rec, code, info) {
  const mo = magnitude(orig), mr = magnitude(rec);
  const err = new Float64Array(N);
  for (let i = 0; i < N; i++) err[i] = Math.abs(mo[i] - mr[i]);
  // Original and reconstruction share a scale so they are visually comparable;
  // the error map gets its own, because it is a different quantity.
  const shared = Math.max(...mo, ...mr);

  drawMap($('#map-orig'), mo, {title: 'Original |H| (angular-delay)',
    subtitle: 'shared scale', vmax: shared});
  drawMap($('#map-rec'), mr, {title: 'Reconstructed |H|',
    subtitle: 'shared scale', vmax: shared});
  drawMap($('#map-err'), err, {title: 'Absolute reconstruction error',
    subtitle: 'own scale'});
  drawMap($('#map-re'), orig.subarray(0, N), {title: 'Original — real part',
    mode: 'signed'});
  drawMap($('#map-im'), orig.subarray(N), {title: 'Original — imaginary part',
    mode: 'signed'});
  const recRe = new Float64Array(N);
  for (let i = 0; i < N; i++) recRe[i] = rec[i];
  drawMap($('#map-rec-re'), recRe, {title: 'Reconstructed — real part',
    mode: 'signed'});

  $('#recon-caption').textContent = info.caption;
  $('#sim-error').style.display = 'none';

  const rows = [
    ['Model', REGIME_LABEL[info.regime]],
    ['NMSE', `${info.nmse.toFixed(3)} dB`],
    ['Cosine similarity', info.cos.toFixed(4)],
    ['Input', `512 real values (2 × 16 × 16)`],
    ['Codeword', `${code.length} real values`],
    ['Compression ratio', `${(code.length / (2 * N)).toFixed(4)} — fixed by the trained models`],
    ['Inference time', `${info.ms.toFixed(2)} ms (encode + decode, this browser)`],
  ];
  if (info.genMs !== undefined) {
    rows.push(['Channel generation', `${info.genMs.toFixed(2)} ms (this browser)`]);
  }
  $('#recon-metrics').innerHTML = rows
    .map(([k, v]) => `<tr><th>${k}</th><td>${v}</td></tr>`).join('');

  // codeword
  const host = $('#codeword');
  host.innerHTML = '';
  let cmax = 0;
  for (const v of code) { const a = Math.abs(v); if (a > cmax) cmax = a; }
  for (let i = 0; i < code.length; i++) {
    const v = code[i];
    const d = document.createElement('div');
    d.className = 'cw' + (v < 0 ? ' neg' : '');
    d.style.height = `${Math.max(2, 100 * Math.abs(v) / (cmax || 1))}%`;
    d.title = `element ${i}: ${v.toFixed(5)}`;
    host.appendChild(d);
  }
  $('#codeword-note').textContent =
    `${code.length} numbers. This is everything the receiver gets: the decoder ` +
    `reconstructs the 512-value map above from these ${code.length} values alone. ` +
    `Bars above the line are positive, below are negative; height is magnitude ` +
    `(largest ${cmax.toFixed(4)}).`;

  // path table, only for generated channels
  const pt = $('#paths-table');
  if (info.paths) {
    pt.style.display = '';
    pt.innerHTML = '<tr><th>path</th><th>|gain|</th><th>angle of departure</th><th>delay</th></tr>' +
      info.paths.map((p, i) => `<tr><td>${i}</td><td>${p.gain.toFixed(4)}</td>` +
        `<td>${p.aod_deg.toFixed(2)}°</td><td>${p.delay.toFixed(3)}</td></tr>`).join('');
  } else {
    pt.style.display = 'none';
  }
}

/** 3. Compare all four training methods on the same input. */
async function compareMethods() {
  const btn = $('#btn-compare');
  btn.disabled = true;
  try {
    if (!S.current) { toast('Run a simulation or reconstruct a sample first', 'bad'); return; }
    const tensor = S.current.tensor;
    const out = {};
    let i = 0;
    for (const r of REGIMES) {
      progress(i / REGIMES.length, `running ${REGIME_LABEL[r]}…`);
      await new Promise(res => setTimeout(res, 0));
      const {rec, code, ms} = await encodeDecode(r, tensor);
      out[r] = {...metrics(tensor, rec), ms, code: code.length};
      i++;
    }
    progress(0.95, 'drawing…');
    renderComparison(out);
    progress(null);
    const best = REGIMES.reduce((a, b) => out[a].nmse <= out[b].nmse ? a : b);
    toast(`Compared four models on this channel — best: ${REGIME_LABEL[best]}`, 'ok');
  } catch (e) {
    progress(null);
    toast('Comparison failed: ' + e.message, 'bad');
  } finally {
    btn.disabled = false;
  }
}

function renderComparison(out) {
  const src = S.current.source === 'generated'
    ? `the channel generated in this browser (${S.current.params.numPaths} paths, ` +
      `${S.current.params.spread.toFixed(1)}° spread, delay spread ` +
      `${S.current.params.delay.toFixed(1)}, seed ${S.current.params.seed})`
    : `stored sample #${S.current.index}`;
  $('#cmp-caption').textContent = `Live measurement on ${src}. One channel, so this is a ` +
    `single draw, not an average over a test set — the stored per-scenario results below ` +
    `are the averaged ones.`;

  const lo = Math.min(...REGIMES.map(r => out[r].nmse), 0);
  $('#cmp-bars').innerHTML = REGIMES.map(r => {
    const v = out[r].nmse;
    const w = 100 * Math.abs(v) / Math.abs(lo || 1);
    return `<div class="cmp-row">
      <span class="cmp-name">${REGIME_LABEL[r]}</span>
      <span class="cmp-track"><span class="cmp-fill" style="width:${w.toFixed(1)}%"></span></span>
      <span class="cmp-val">${v.toFixed(3)} dB</span></div>`;
  }).join('');

  $('#cmp-table').innerHTML =
    '<tr><th>Model</th><th>NMSE (dB)</th><th>Cosine</th><th>Codeword</th>' +
    '<th>Encode+decode (ms)</th></tr>' +
    REGIMES.map(r => `<tr><td>${REGIME_LABEL[r]}</td><td>${out[r].nmse.toFixed(3)}</td>` +
      `<td>${out[r].cos.toFixed(4)}</td><td>${out[r].code}</td>` +
      `<td>${out[r].ms.toFixed(2)}</td></tr>`).join('');
  REGIMES.forEach(r => { S.browserLatency[r] = out[r].ms; });
  renderStored();
}

/** 4. Numerical verification against PyTorch. */
async function runVerification() {
  const btn = $('#btn-verify');
  btn.disabled = true;
  const log = $('#verify-log');
  log.textContent = '';
  const say = s => { log.textContent += s + '\n'; };
  try {
    // 4a. the channel pipeline, with the RNG removed from the comparison
    progress(0.1, 'checking the channel pipeline…');
    await new Promise(r => setTimeout(r, 0));
    const cv = S.channelCfg;
    const vres = CSIChannel.verifyAgainstPython(cv.vectors, cv.num_antennas,
                                                cv.num_subcarriers, cv.truncate_delay_bins);
    let worstPipe = 0;
    say('CHANNEL PIPELINE  (DFT, truncation, normalisation — path parameters pinned,');
    say('                   so the browser RNG is not part of this comparison)');
    for (const r of vres) {
      say(`  ${r.num_paths} paths, ${r.n} values   worst |JS − PyTorch| = ${r.worst_abs.toExponential(3)}`);
      if (r.worst_abs > worstPipe) worstPipe = r.worst_abs;
    }
    say(`  worst overall: ${worstPipe.toExponential(3)}`);
    say('');

    // 4b. the ONNX graphs against the stored PyTorch outputs
    const nSamples = Math.min(20, S.samples.n);
    let worstM = 0, count = 0;
    const perRegime = {};
    say('ONNX INFERENCE  (encode + decode in this browser vs the stored PyTorch metrics)');
    for (let ri = 0; ri < REGIMES.length; ri++) {
      const r = REGIMES[ri];
      let wr = 0;
      for (let i = 0; i < nSamples; i++) {
        progress(0.2 + 0.75 * (ri * nSamples + i) / (REGIMES.length * nSamples),
                 `${REGIME_LABEL[r]}: sample ${i + 1}/${nSamples}`);
        const tensor = S.samples.data.slice(i * 2 * N, (i + 1) * 2 * N);
        const {rec} = await encodeDecode(r, tensor);
        const {nmse, cos} = metrics(tensor, rec);
        const ref = S.refMetrics[r].per_sample[i];
        const d = Math.max(Math.abs(nmse - ref[0]), Math.abs(cos - ref[1]));
        if (d > wr) wr = d;
        count++;
      }
      perRegime[r] = wr;
      say(`  ${REGIME_LABEL[r].padEnd(22)} ${nSamples} samples   worst disagreement ${wr.toExponential(3)}`);
      if (wr > worstM) worstM = wr;
    }
    say(`  ${count} encode+decode passes run here. Worst overall: ${worstM.toExponential(3)}`);
    say('');

    const okPipe = worstPipe < 1e-5, okM = worstM < 1e-3;
    const verdict = okPipe && okM;
    say(verdict
      ? 'VERDICT: both the channel pipeline and the ONNX graphs reproduce PyTorch.'
      : 'VERDICT: a check did not pass. The numbers above say which.');
    $('#verify-verdict').className = 'check ' + (verdict ? 'pass' : 'fail');
    $('#verify-verdict').textContent = verdict
      ? `Passed. ${count} encode+decode passes and ${vres.length} pipeline vectors, ` +
        `all computed in this browser just now. Worst disagreement with PyTorch: ` +
        `${Math.max(worstM, worstPipe).toExponential(2)}.`
      : `Failed. Worst pipeline ${worstPipe.toExponential(2)}, worst inference ` +
        `${worstM.toExponential(2)}. See the log.`;
    progress(null);
    toast(verdict ? `Verification passed — ${count} passes checked` : 'Verification failed', verdict ? 'ok' : 'bad');
  } catch (e) {
    progress(null);
    say('ERROR: ' + e.message);
    $('#verify-verdict').className = 'check fail';
    $('#verify-verdict').textContent = 'The verification could not run: ' + e.message;
    toast('Verification error: ' + e.message, 'bad');
  } finally {
    btn.disabled = false;
  }
}


// ------------------------------------------------------------- charts ---
const REGIME_COLOUR = {'centralised': '#58a6ff', 'federated-iid': '#3fb950',
                       'federated-noniid': '#a371f7', 'local': '#f0883e'};

function chartAxes(ctx, W, H, pad, yTicks, xTicks, xLabel, yLabel) {
  ctx.strokeStyle = 'rgba(230,237,243,.14)'; ctx.lineWidth = 1;
  ctx.fillStyle = '#8b949e'; ctx.font = '11px ui-sans-serif, system-ui';
  ctx.textAlign = 'right';
  yTicks.forEach(([lab, y]) => {
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillText(lab, pad.l - 7, y + 4);
  });
  ctx.textAlign = 'center';
  xTicks.forEach(([lab, x]) => {
    ctx.save(); ctx.translate(x, H - pad.b + 8); ctx.rotate(-Math.PI / 7);
    ctx.textAlign = 'right'; ctx.fillText(lab, 0, 0); ctx.restore();
  });
  ctx.textAlign = 'center';
  if (xLabel) ctx.fillText(xLabel, (pad.l + W - pad.r) / 2, H - 5);
  ctx.save(); ctx.translate(13, (pad.t + H - pad.b) / 2); ctx.rotate(-Math.PI / 2);
  ctx.fillText(yLabel, 0, 0); ctx.restore();
}

/** Grouped bars: one group per channel scenario, one bar per training regime. */
function drawScenarioChart(metric) {
  const cv = $('#chart-scen'); if (!cv || !S.perScenario) return;
  const ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height, pad = {l: 62, r: 14, t: 16, b: 74};
  ctx.clearRect(0, 0, W, H);
  const names = Object.keys(S.perScenario.per_scenario);
  const key = metric === 'cosine' ? 'cosine' : 'nmse_db';
  const vals = names.flatMap(n => REGIMES.map(r => S.perScenario.per_scenario[n][r][key]));
  let lo = Math.min(...vals, 0), hi = Math.max(...vals, 0);
  if (key === 'cosine') { lo = 0; hi = 1; }
  if (hi - lo < 1e-9) hi = lo + 1;
  const py = v => pad.t + (1 - (v - lo) / (hi - lo)) * (H - pad.t - pad.b);
  const groupW = (W - pad.l - pad.r) / names.length;
  const barW = Math.max(4, groupW / (REGIMES.length + 1.4));

  chartAxes(ctx, W, H, pad,
    [0, 0.25, 0.5, 0.75, 1].map(f => {
      const v = lo + f * (hi - lo);
      return [key === 'cosine' ? v.toFixed(2) : v.toFixed(1), py(v)];
    }),
    names.map((n, i) => [n.replace(/_/g, ' '), pad.l + groupW * (i + 0.5)]),
    '', key === 'cosine' ? 'cosine similarity  (1 = perfect)' : 'mean NMSE  (dB, lower is better)');

  const zeroY = py(0);
  ctx.strokeStyle = 'rgba(230,237,243,.35)';
  ctx.beginPath(); ctx.moveTo(pad.l, zeroY); ctx.lineTo(W - pad.r, zeroY); ctx.stroke();

  names.forEach((n, i) => {
    REGIMES.forEach((r, j) => {
      const v = S.perScenario.per_scenario[n][r][key];
      const x = pad.l + groupW * i + barW * (j + 0.7);
      const y = py(v);
      ctx.fillStyle = REGIME_COLOUR[r];
      ctx.fillRect(x, Math.min(y, zeroY), barW * 0.86, Math.abs(zeroY - y));
    });
  });
  $('#chart-scen-cap').textContent = key === 'cosine'
    ? `Cosine similarity between the original and reconstructed channel, averaged over ` +
      `${S.perScenario.n_per_scenario} held-out samples per scenario. Higher is better.`
    : `Mean NMSE in dB over ${S.perScenario.n_per_scenario} held-out samples per scenario. ` +
      `Bars hang downward because NMSE is negative and lower is better; a longer bar is a ` +
      `better reconstruction.`;
}

/** Inference time: the stored PyTorch CPU figure beside this browser's own. */
function drawLatencyChart() {
  const cv = $('#chart-lat'); if (!cv || !S.perScenario) return;
  const ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height, pad = {l: 62, r: 14, t: 16, b: 74};
  ctx.clearRect(0, 0, W, H);
  const stored = S.perScenario.pytorch_cpu_latency_ms_per_sample || {};
  const vals = REGIMES.flatMap(r => [stored[r] || 0, S.browserLatency[r] || 0]);
  const hi = Math.max(...vals, 0.001) * 1.15;
  const py = v => pad.t + (1 - v / hi) * (H - pad.t - pad.b);
  const groupW = (W - pad.l - pad.r) / REGIMES.length;
  const barW = groupW / 3.2;
  chartAxes(ctx, W, H, pad,
    [0, 0.25, 0.5, 0.75, 1].map(f => [(f * hi).toFixed(2), py(f * hi)]),
    REGIMES.map((r, i) => [REGIME_LABEL[r], pad.l + groupW * (i + 0.5)]),
    '', 'milliseconds per sample');
  REGIMES.forEach((r, i) => {
    [[stored[r], '#8b949e'], [S.browserLatency[r], '#58a6ff']].forEach(([v, c], j) => {
      if (v === undefined || v === null) return;
      const x = pad.l + groupW * i + barW * (j + 0.6);
      ctx.fillStyle = c;
      ctx.fillRect(x, py(v), barW * 0.86, py(0) - py(v));
    });
  });
  const haveLive = REGIMES.some(r => S.browserLatency[r] !== undefined);
  $('#chart-lat-cap').textContent = haveLive
    ? 'Grey is the stored PyTorch CPU measurement; blue is this browser, measured when you ' +
      'ran the comparison. They are different machines running different runtimes, so the two ' +
      'are not comparable to each other — each is only comparable across the four models.'
    : 'Grey is the stored PyTorch CPU measurement. Run the comparison on the previous tab to ' +
      'fill in this browser\'s own timings.';
}

function renderScenLegend() {
  const el = $('#scen-legend');
  if (el) el.innerHTML = REGIMES.map(r =>
    `<span><i style="background:${REGIME_COLOUR[r]}"></i>${REGIME_LABEL[r]}</span>`).join('');
}

function drawCharts() {
  renderScenLegend();
  drawScenarioChart($('#scen-metric') ? $('#scen-metric').value : 'nmse');
  drawLatencyChart();
}

// ------------------------------------------------- stored (historical) ----
function renderStored() {
  const ps = S.perScenario;
  if (!ps) return;
  const names = Object.keys(ps.per_scenario);

  $('#scen-table').innerHTML =
    '<tr><th>Channel scenario</th>' + REGIMES.map(r => `<th>${REGIME_LABEL[r]}</th>`).join('') + '</tr>' +
    names.map(nm => {
      const row = ps.per_scenario[nm];
      const best = REGIMES.reduce((a, b) => row[a].nmse_db <= row[b].nmse_db ? a : b);
      return `<tr><td>${nm.replace(/_/g, ' ')}</td>` +
        REGIMES.map(r => `<td${r === best ? ' class="best"' : ''}>${row[r].nmse_db.toFixed(2)}</td>`).join('') +
        '</tr>';
    }).join('');

  const p = ps.pooled;
  if (p) {
    $('#ci-table').innerHTML =
      '<tr><th>Model</th><th>Mean NMSE (dB)</th><th>95% CI</th><th>vs centralised</th></tr>' +
      REGIMES.map(r => {
        const a = p.arms[r];
        const c = p.paired_contrasts_vs_centralised[`${r} - centralised`];
        const cell = r === 'centralised' ? '<span class="dim">reference</span>'
          : `${c.delta_db >= 0 ? '+' : ''}${c.delta_db.toFixed(3)} dB ` +
            `[${c.ci95[0] >= 0 ? '+' : ''}${c.ci95[0].toFixed(3)}, ` +
            `${c.ci95[1] >= 0 ? '+' : ''}${c.ci95[1].toFixed(3)}] ` +
            `<span class="${c.excludes_zero ? 'tag-res' : 'tag-unres'}">` +
            `${c.excludes_zero ? 'resolved' : 'not resolved'}</span>`;
        return `<tr><td>${REGIME_LABEL[r]}</td><td>${a.mean_nmse_db.toFixed(3)}</td>` +
               `<td>[${a.ci95[0].toFixed(3)}, ${a.ci95[1].toFixed(3)}]</td><td>${cell}</td></tr>`;
      }).join('');
    $('#ci-note').textContent = p.note +
      ` Paired bootstrap, ${p.bootstrap_resamples} resamples over ${p.n_samples} test samples.`;
  }

  const lat = ps.pytorch_cpu_latency_ms_per_sample || {};
  $('#lat-table').innerHTML =
    '<tr><th>Model</th><th>PyTorch CPU (stored)</th><th>This browser (live)</th></tr>' +
    REGIMES.map(r => `<tr><td>${REGIME_LABEL[r]}</td>` +
      `<td>${lat[r] !== undefined ? lat[r].toFixed(3) + ' ms' : '—'}</td>` +
      `<td>${S.browserLatency[r] !== undefined ? S.browserLatency[r].toFixed(2) + ' ms' : '<span class="dim">run the comparison</span>'}</td>` +
      '</tr>').join('');
  $('#lat-note').textContent = ps.latency_measured_on || '';

  $('#training-data').innerHTML = Object.entries(ps.training_data || {})
    .map(([r, d]) => `<tr><td>${REGIME_LABEL[r] || r}</td><td>${d}</td></tr>`).join('');

  drawCharts();
}

// ------------------------------------------------------------------ boot ---
function bindUI() {
  $$('.tab').forEach(t => t.addEventListener('click', () => {
    $$('.tab').forEach(x => x.classList.remove('on'));
    $$('.panel-tab').forEach(x => x.classList.remove('on'));
    t.classList.add('on');
    $('#' + t.dataset.panel).classList.add('on');
  }));

  [['paths', 'paths-v', v => v], ['spread', 'spread-v', v => (+v).toFixed(1) + '°'],
   ['delay', 'delay-v', v => (+v).toFixed(1)], ['seed', 'seed-v', v => v],
   ['sample-idx', 'sample-idx-v', v => '#' + v]].forEach(([id, out, fmt]) => {
    const el = $('#' + id);
    if (el) el.addEventListener('input', e => { $('#' + out).textContent = fmt(e.target.value); });
  });

  $('#scenario').addEventListener('change', e => {
    const i = e.target.value;
    if (i === 'custom') return;
    const sc = S.channelCfg.scenarios[+i];
    $('#paths').value = sc.num_paths;   $('#paths-v').textContent = sc.num_paths;
    $('#spread').value = sc.angular_spread_deg;
    $('#spread-v').textContent = sc.angular_spread_deg.toFixed(1) + '°';
    $('#delay').value = sc.rms_delay_spread;
    $('#delay-v').textContent = sc.rms_delay_spread.toFixed(1);
  });
  ['paths', 'spread', 'delay'].forEach(id =>
    $('#' + id).addEventListener('input', () => { $('#scenario').value = 'custom'; }));

  $('#btn-simulate').addEventListener('click', runNewSimulation);
  $('#btn-reconstruct').addEventListener('click', reconstructSample);
  $('#btn-compare').addEventListener('click', compareMethods);
  $('#btn-verify').addEventListener('click', runVerification);
  const sm = $('#scen-metric');
  if (sm) sm.addEventListener('change', () => drawScenarioChart(sm.value));
  $('#btn-newseed').addEventListener('click', () => {
    const s = Math.floor(Math.random() * 100000);
    $('#seed').value = s; $('#seed-v').textContent = s;
    runNewSimulation();
  });
  $('#btn-reset').addEventListener('click', () => {
    $('#scenario').value = '1';
    $('#scenario').dispatchEvent(new Event('change'));
    $('#seed').value = 0; $('#seed-v').textContent = 0;
    $('#sim-regime').value = 'centralised';
    toast('Reset to the training scenario of record (urban_macro_medium, seed 0)');
    runNewSimulation();
  });
}

async function boot() {
  try {
    setStatus('checking the runtime…');
    await OrtBoot.boot({
      extraAssets: ['onnx_manifest.json', 'csi_samples.f32', 'reference_metrics.json',
                    'per_scenario_metrics.json', 'channel_vectors.json'],
      onProgress: m => setStatus(m),
    });

    setStatus('loading data…');
    const [man, meta, ref, ps, cv] = await Promise.all([
      fetch('onnx_manifest.json', {cache: 'no-store'}).then(r => r.json()),
      fetch('csi_samples.json', {cache: 'no-store'}).then(r => r.json()),
      fetch('reference_metrics.json', {cache: 'no-store'}).then(r => r.json()),
      fetch('per_scenario_metrics.json', {cache: 'no-store'}).then(r => r.json()),
      fetch('channel_vectors.json', {cache: 'no-store'}).then(r => r.json()),
    ]);
    S.manifest = man; S.refMetrics = ref; S.perScenario = ps; S.channelCfg = cv;

    const buf = await fetch('csi_samples.f32', {cache: 'no-store'}).then(r => r.arrayBuffer());
    S.samples = {data: new Float32Array(buf), n: meta.shape[0], meta};

    setStatus('loading 8 ONNX graphs…');
    let done = 0;
    for (const r of REGIMES) {
      const [enc, dec] = await Promise.all([
        ort.InferenceSession.create(`${r}_encoder.onnx`),
        ort.InferenceSession.create(`${r}_decoder.onnx`),
      ]);
      S.sessions[r] = {encoder: enc, decoder: dec};
      done += 2;
      setStatus(`loading ONNX graphs… ${done}/8`);
    }

    // populate controls from the shipped config
    $('#scenario').innerHTML = cv.scenarios
      .map((s, i) => `<option value="${i}">${s.name.replace(/_/g, ' ')}</option>`).join('') +
      '<option value="custom">custom</option>';
    $('#scenario').value = '1';
    $('#scenario').dispatchEvent(new Event('change'));
    $('#sample-idx').max = S.samples.n - 1;

    bindUI();
    renderStored();

    setStatus(`ready — 8 models (4 encoders + 4 decoders), ${S.samples.n} stored channel ` +
              `samples, and a channel generator, all running in this browser`, 'ok');
    await runNewSimulation();
  } catch (e) {
    console.error(e);
    setStatus('could not start: ' + e.message, 'err');
    $$('button').forEach(b => b.disabled = true);
  }
}

boot();
