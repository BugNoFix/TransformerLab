import {
  S,
  $,
  esc,
  visible,
  trainContext,
  copy,
  icon,
  btn,
  ib,
  badge,
  help,
  field,
  opts,
  num,
  sel,
  toggle,
  fmt,
  pct,
  bytes,
  stat,
  title,
  api,
  dirty,
  duration,
  modal,
  close,
  go,
  alertUser,
  debounce,
  withErrors,
  actions,
  changes,
  pages,
  baseName,
  loader,
  setPath,
  total,
  spec,
  sources,
  methods,
  statuses,
  tokNames,
  download,
  downloadJSON,
  refresh,
  standard,
} from './ui.js';
import { splitInfo, tokFields } from './data.js';

const descriptions = {
  scratch: 'Pesi casuali. Il modello impara a prevedere il token successivo con la cross entropy.',
  tune: 'Parte dai pesi compatibili del modello corrente e prosegue l’apprendimento sul nuovo corpus.',
  selective:
    'Allenamento dei soli pesi sbloccati. Usa i lucchetti nell’editor per scegliere quali congelare.',
  lora: 'Congela i pesi originali. Allena matrici di rango ridotto sulle proiezioni lineari sbloccate.',
  curriculum: 'Pesi casuali. In ogni blocco di dati le sequenze più corte vengono presentate per prime.',
  distill:
    'Uno studente inizializzato da zero impara sia dai token reali sia dalle distribuzioni del docente di partenza.',
  dpo: 'Usa coppie di risposte preferite e scartate rispetto a un riferimento fisso. Importa prompt, chosen e rejected.',
};
const optimizer = { adamw: 'AdamW', adam: 'Adam', sgd: 'SGD' };
const active = (r) => r && ['queued', 'preparing', 'running', 'paused', 'stopping'].includes(r.status);
const value = (n, d = 3) => (n === undefined || n === null || !Number.isFinite(n) ? '–' : fmt(n, d));
const status = (r) => badge(statuses[r.status] || r.status, r.status);
const palette = ['#078879', '#6564c4', '#d47b2f', '#3b85cd'];
let pendingName = '',
  lastProject = null,
  trackId = 0,
  lastEstimate = 0,
  compared = [],
  activeSweep = 'lr',
  experimentReply = 0;
const getName = () => {
  const source = sources()[0];
  const label = S.p.name === 'Capitali europee' && source?.id !== 'capitali' ? source?.name : S.p.name;
  return pendingName.trim() || label + ' · ' + methods[S.p.training.method];
};
function input(name, k, min, max, step = 1) {
  return num(name, 'training.' + k, S.p.training[k], min, max, step, k === 'lr' ? 'required' : '');
}
function trainPage() {
  if (S.p !== lastProject) {
    pendingName = '';
    lastProject = S.p;
  }
  const t = S.p.training,
    g = S.p.graph;
  const locked = g.nodes.filter((n) => n.freeze).length,
    heads = g.nodes.reduce((a, n) => a + (n.locked || []).length, 0);
  let methodFields = '';
  if (t.method === 'lora') methodFields = input('Rango LoRA', 'rank', 1, 32);
  if (t.method === 'dpo') methodFields = input('Beta DPO', 'beta', 0.01, 10, 0.01);
  if (t.method === 'distill')
    methodFields = `<div class="fields">${input('Peso docente α', 'alpha', 0, 1, 0.01)}${input('Temperatura T', 'temperature', 0.1, 20, 0.1)}</div>`;
  const isNew = ['scratch', 'curriculum'].includes(t.method);
  const data = sources()
    .map((s) => s.name)
    .join(', ');
  const last = S.env.runs.find(active) || S.env.runs[0];
  if (!S.job && last) S.job = last.id;
  $('#workspace').innerHTML = `<div class="page">
    ${title('Training', 'Configura una prova o metti più varianti in coda.', btn('sweep', 'flask', 'Crea serie', '') + btn('run', 'play', 'Avvia training', 'primary', 'id="run-btn" disabled'))}
    <div class="cols training-cols">
      <div class="stack">
        <section class="card" id="config">
          <div class="card-head"><h2>Configurazione</h2>${badge(locked + ' nodi · ' + heads + ' teste congelati')}</div>
          ${field('Nome della prova', `<input id="run-name" value="${esc(pendingName)}" placeholder="${esc(getName())}" maxlength="96">`)}
          <div class="fields">${sel('Metodo', 'training.method', t.method, methods)}${sel('Ottimizzatore', 'training.optimizer', t.optimizer, optimizer)}</div>
          <p class="small">${descriptions[t.method]}</p>
          ${methodFields}
          <div class="fields three">${input('Epoche', 'epochs', 1, 10000)}${input('Batch size', 'batch', 1, 2048)}${input('Learning rate', 'lr', 1e-8, 2, 'any')}</div>
          <div class="fields">${sel(
            'Dispositivo',
            'training.device',
            t.device,
            S.env.devices.map((d) => [d, d === 'mps' ? 'MPS · Apple GPU' : d.toUpperCase()]),
          )}
          ${sel('Precisione', 'training.precision', t.precision, t.device === 'cuda' ? { fp32: 'FP32', fp16: 'FP16', bf16: 'BF16' } : { fp32: 'FP32' })}</div>
          ${isNew ? num('Contesto della prova · token', 'trial.ctx', trainContext(), 2, 1024) : ''}
          ${trainContext() !== g.context ? '<small>Il grafo originale conserva ' + g.context + ' posizioni. Il contesto qui sopra vale solo per il nuovo modello.</small>' : ''}
          ${toggle('Mescola i dati a ogni epoca', 'training.shuffle', t.shuffle)}
          ${toggle('Pausa prima del primo batch', 'training.startPaused', !!t.startPaused)}
          <details id="advanced"><summary>Parametri avanzati</summary>
            <div class="fields">
            ${sel('Piano del learning rate', 'training.scheduler', t.scheduler, { constant: 'Costante', cosine: 'Coseno', linear: 'Lineare' })}
            ${input('Warmup · passi', 'warmup', 0, 1e7)}
            ${input('Weight decay', 'weightDecay', 0, 2, 'any')}
            ${input('Gradient clipping', 'clip', 0, 100, 'any')}
            ${input('Label smoothing', 'smoothing', 0, 0.5, 'any')}
            ${input('Seed dei pesi', 'seed', 0, 2147483647)}
            ${input('Thread CPU', 'threads', 1, 8)}
            ${input('Passi massimi', 'maxSteps', 0, 1e9)}
            ${input('Checkpoint ogni N passi', 'saveEvery', 0, 1e6)}
            ${input('Batch di valutazione', 'evalBatches', 0, 1e6)}
            </div>
            <p class="small sub">0 disattiva il limite di passi, il clipping o l’intervallo in passi. I checkpoint automatici restano attivi ogni 90 s. Con 0 batch di valutazione si legge l’intera partizione.</p>
            ${field('Prompt di controllo', `<input data-bind="probe" maxlength="512" value="${esc(S.p.probe ?? S.p.prompt)}">`)}
          </details>
        </section>
        <section class="card">
          <div class="card-head"><h2>Dati e vocabolario</h2>${btn('nav', 'data', 'Modifica', 'quiet sm', 'data-page="data"')}</div>
          <strong class="ds-name">${esc(data)}</strong>
          <div class="three-stat">${['Training', 'Validazione', 'Test'].map((l, i) => stat(l, fmt(splitInfo()[i]))).join('')}</div>
          ${isNew ? tokFields(S.p.tokenizer) : help('Tokenizer vincolato al modello «' + baseName() + '». Servono gli stessi ID dei pesi di partenza.')}
        </section>
      </div>
      <div class="stack">
        <section class="card" id="estimate">${loader('Verifica della configurazione…')}</section>
        <section class="card monitor" id="monitor">
          <div class="between"><h2>Andamento</h2>${btn('nav', 'flask', 'Esperimenti', 'quiet sm', 'data-page="experiments"')}</div>
          <div id="run-view">${S.job ? loader('Caricamento…') : `<div class="empty">${icon('train', 32)}<h3>Pronto per la prima prova</h3><p>Qui compariranno la loss, il numero di token elaborati e la previsione sul prompt di controllo.</p></div>`}</div>
        </section>
      </div>
    </div></div>`;
  $('#run-name').oninput = (e) => (pendingName = e.target.value);
  estimate();
  monitor();
}
function renderEstimate(d) {
  const t = S.p.training,
    source = sources(),
    dataSource = source.map((a) => a.name).join(', ');
  const tok = S.p.tokenizer;
  const warn = d.approximate
    ? 'Le stime usano il limite del vocabolario. Il numero di passi può crescere se una frase occupa più finestre.'
    : 'I passi aumentano se una frase occupa più finestre. La memoria stimata esclude il runtime.';
  return `<div class="card-head"><h2>Prima di partire</h2>${badge(fmt(d.rows) + ' record', 'good')}</div>
    <div class="summary-lines">
      <div><small>Dataset</small><b>${esc(dataSource)}</b></div>
      <div><small>Vocabolario</small><b>${esc(tokNames[tok.kind])} · ${d.approximate ? '≤ ' : ''}${fmt(d.vocab)}</b></div>
      <div><small>Contesto</small><b>${fmt(trainContext())} token</b></div>
    </div>
    <div class="three-stat">${stat('Parametri', fmt(d.params))}${stat('Passi stimati', fmt(d.steps))}${stat('Memoria ≈', bytes(d.memory))}</div>
    <small>${warn} L’ETA appare con i primi batch.</small>
    ${tok.kind === 'model' && S.p.base === 'demo' && source.some((a) => !['capitali', 'preferenze'].includes(a.id)) ? help('Il vocabolario della demo accetta solo 15 parole. Per nuovi testi scegli un nuovo tokenizer e il training da zero.', 'amber') : ''}
    ${d.steps > 1e6 ? help('La configurazione supera un milione di passi. Puoi limitare i passi nei parametri avanzati.', 'amber') : ''}`;
}
async function estimate() {
  const id = ++lastEstimate;
  if (S.page !== 'training') return;
  const el = $('#estimate'),
    b = $('#run-btn');
  b.disabled = true;
  const invalid = $('#config input:invalid, .training-cols input:invalid');
  if (invalid) {
    el.innerHTML = help('Controlla i valori dei campi numerici.', 'error');
    return;
  }
  try {
    const d = await api('estimate', spec());
    if (id !== lastEstimate) return;
    el.innerHTML = renderEstimate(d);
    b.disabled = false;
  } catch (e) {
    if (id === lastEstimate)
      el.innerHTML =
        help(e.message, 'error') + btn('nav', 'graph', 'Controlla architettura', 'sm', 'data-page="graph"');
  }
}
const estimateSoon = debounce(estimate, 150);
function methodChange(method) {
  const p = S.p;
  if (['scratch', 'curriculum'].includes(method)) {
    if (sources()[0].kind === 'preference') {
      p.data = standard().data;
      delete p.probe;
    }
    if (
      p.base === 'demo' &&
      p.data.sources.some((src) => src.id !== 'capitali') &&
      p.tokenizer.kind === 'model'
    )
      p.tokenizer = { kind: 'word', size: 2048, sample: 50000 };
  } else {
    p.tokenizer = { kind: 'model' };
    if (method === 'dpo' && sources()[0].kind !== 'preference') {
      p.data = { sources: [{ id: 'preferenze', take: 8 }], validation: 0, test: 0, seed: 42 };
      delete p.probe;
    }
    if (method !== 'dpo' && sources()[0].kind === 'preference') p.data = standard().data;
  }
  if (p.training.lr >= 0.01 && ['tune', 'selective', 'dpo', 'lora'].includes(method)) p.training.lr = 0.001;
}
function pill(k, icon, label, cl = '') {
  return btn('control', icon, label, 'sm ' + cl, `data-command="${k}"`);
}
function controls(r) {
  const paused = r.status === 'paused',
    running = r.status === 'running',
    done = r.status === 'completed';
  return `<div class="row run-controls">
    ${paused ? pill('resume', 'play', 'Riprendi', 'primary') + (r.canStep ? pill('step', 'step', 'Un passo') : '') : ''}
    ${running ? pill('pause', 'pause', 'Pausa') + pill('snapshot', 'save', 'Checkpoint') : ''}
    ${active(r) ? pill('stop', 'stop', 'Ferma', 'danger') : !done ? pill('resume', 'play', 'Riprendi') : ''}
    ${r.available ? btn('load-model', 'cube', 'Apri modello', 'sm ' + (done ? 'primary' : ''), `data-id="${r.id}"`) : ''}
    </div>`;
}
function graph(series, label = 'Loss') {
  const valid = series.filter((s) => s.points?.length);
  if (!valid.length) return '';
  const values = valid.flatMap((s) => s.points.map((p) => p[1]));
  const low = Math.min(...values),
    high = Math.max(...values);
  const bottom = Math.max(0, low - (high - low) * 0.09 - 0.005),
    top = high + (high - low) * 0.07 + 0.005;
  const end = Math.max(1, ...valid.flatMap((s) => s.points.map((p) => p[0])));
  const xx = (i) => 52 + (i / end) * 483,
    yy = (v) => 202 - (182 * (v - bottom)) / (top - bottom);
  const grid = Array.from({ length: 5 }, (_, i) => {
    const v = bottom + ((top - bottom) * i) / 4;
    return `<path d="M52 ${yy(v)}H535" stroke="#e6ebf1"/><text text-anchor="end" x="42" y="${yy(v) + 4}">${fmt(v, high > 100 ? 0 : 2)}</text>`;
  }).join('');
  const ticks = [0, 0.25, 0.5, 0.75, 1]
    .filter((t, i, a) => i === 0 || Math.round(t * end) !== Math.round(a[i - 1] * end))
    .map((t) => {
      const s = Math.round(t * end);
      return `<text text-anchor="middle" x="${xx(s)}" y="223">${s > 9999 ? (s / 1000).toFixed(0) + 'k' : s}</text>`;
    })
    .join('');
  const paths = valid
    .map((s) => {
      const last = s.points.at(-1);
      return `<polyline points="${s.points.map(([i, n]) => xx(i) + ',' + yy(n)).join(' ')}" fill="none" stroke="${s.color}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
      <circle cx="${xx(last[0])}" cy="${yy(last[1])}" r="3.5" fill="${s.color}"/>`;
    })
    .join('');
  return `<div class="chart"><div class="row chart-legend">${valid.map((s) => `<span><i style="background:${s.color}"></i>${esc(s.name)}</span>`).join('')}</div>
    <svg viewBox="0 0 557 235" role="img" aria-label="${esc(label)} per aggiornamento">${grid}${ticks}${paths}</svg><div class="x-label">Aggiornamenti</div></div>`;
}
const points = (r, k = 'loss') => (r.history || []).filter((p) => p[k] != null).map((p) => [p.step, p[k]]);
function renderRun(r) {
  const dpo = r.method === 'dpo',
    percent = r.total ? Math.min(1, r.step / r.total) : 0;
  const series = ['loss', 'val'].map((key, i) => ({
    name: i ? 'Validazione' : 'Training',
    color: palette[i],
    points: points(r, key),
  }));
  return `<div class="stack">
    <div class="between"><strong class="run-title">${esc(r.name)}</strong>${status(r)}</div>
    <div class="progress-label"><span>${r.status === 'completed' ? 'Aggiornamenti' : esc(r.stage)}</span><b>${fmt(r.step)} / ${fmt(r.total)}</b></div>
    <div class="track"><i style="width:${percent * 100}%"></i></div>
    ${controls(r)}
    ${r.error ? help(r.error, 'error') : ''}
    ${
      r.loss != null
        ? `<div class="three-stat">${stat('Loss', value(r.loss, 4))}${stat(dpo ? 'Pref. corrette' : 'Perplessità', dpo ? pct(r.measure) : value(Math.exp(r.measure), 2))}${stat('Token/s', value(r.rate, 0))}</div>
      ${graph(series)}
      <div class="summary-lines">
      <div><small>Epoca · Token elaborati</small><b>${r.epoch} · ${fmt(r.tokens)}</b></div>
      <div><small>Gradiente · Learning rate</small><b>${value(r.grad)} · ${r.lr?.toPrecision(3).replace('.', ',')}</b></div>
      <div><small>Validazione · Test (loss)</small><b>${value(r.validation?.loss)} · ${value(r.test?.loss)}</b></div>
      ${r.validation || r.test ? `<div><small>Copertura · ${dpo ? 'coppie' : 'token'}</small><b>${fmt(r.validation?.seen ?? 0)} · ${fmt(r.test?.seen ?? 0)}</b></div>` : ''}
      <div><small>Tempo · Residuo stimato</small><b>${duration(r.elapsed)} · ${active(r) ? duration(r.eta) : '–'}</b></div>
      <div><small>Pesi addestrabili</small><b>${fmt(r.trainable)} / ${fmt(r.params)}</b></div>
      ${r.resources?.peak ? `<div><small>RAM di picco · processo</small><b>${bytes(r.resources.peak)}</b></div>` : ''}
      ${r.resources?.gpu != null ? `<div><small>Memoria GPU allocata</small><b>${bytes(r.resources.gpu)}</b></div>` : ''}
      ${r.resources?.cpu != null ? `<div><small>CPU · 100% per core</small><b>${value(r.resources.cpu, 1)}%</b></div>` : ''}
      <div><small>Ultimo checkpoint</small><b>${fmt(r.checkpoint)}</b></div></div>
`
        : ''
    }
      ${r.probe ? (r.probe.error ? help(r.probe.error, 'amber') : `<div class="probe"><small>Token di controllo</small><strong>${esc(visible(r.probe.token))} · ${pct(r.probe.prob)}</strong></div>`) : ''}
      ${r.corpus?.unknown ? help('Token sconosciuti nel corpus · ' + fmt(r.corpus.unknown), 'amber') : ''}
  </div>`;
}
async function monitor() {
  const id = ++trackId,
    rid = S.job;
  if (!rid) return;
  const check = () => id === trackId && S.job === rid && S.page === 'training';
  if (!check()) return;
  try {
    const { run } = await api('run/' + rid);
    if (!check()) return;
    const el = $('#run-view');
    el.innerHTML = renderRun(run);
    const old = S.env.runs.find((r) => r.id === rid);
    if (old) Object.assign(old, run);
    else S.env.runs.unshift(run);
    actions.indicator();
    if (active(run))
      setTimeout(() => {
        if (check()) monitor();
      }, 620);
    else {
      const rs = await api('runs');
      if (!check()) return;
      S.env.runs = rs.runs;
      actions.indicator();
    }
  } catch (e) {
    if (check()) $('#run-view').innerHTML = help(e.message, 'error');
  }
}
async function submit(specs) {
  const r = await api('train', { specs });
  close();
  S.job = r.ids[0];
  await refresh();
  pendingName = '';
  if (S.page !== 'training') {
    go('training');
    return;
  }
  trainPage();
  $('#monitor').scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  alertUser(r.ids.length === 1 ? 'Esperimento avviato.' : r.ids.length + ' esperimenti in coda.');
}
async function run(b) {
  const invalid = $('.training-cols input:invalid');
  if (invalid) {
    invalid.reportValidity();
    return;
  }
  const sp = spec();
  sp.name = getName();
  b.disabled = true;
  try {
    await submit([sp]);
  } finally {
    b.disabled = false;
  }
}
async function control(b) {
  b.disabled = true;
  try {
    const command = b.dataset.command;
    await api('control', { id: S.job, action: command });
    if (command === 'snapshot') alertUser('Checkpoint richiesto.');
    setTimeout(monitor, 150);
  } finally {
    b.disabled = false;
  }
}
const sweepOptions = {
  lr: 'Learning rate',
  batch: 'Batch size',
  epochs: 'Epoche',
  optimizer: 'Ottimizzatore',
  seed: 'Seed dei pesi',
  rows: 'Quantità di frasi',
};
function suggestions(k) {
  const t = S.p.training;
  if (k === 'lr') return [0.5, 1, 2].map((m) => +(m * t.lr).toPrecision(4)).join(', ');
  if (k === 'optimizer') return 'adamw, adam, sgd';
  if (k === 'rows')
    return [...new Set([0.25, 0.5, 1].map((x) => Math.max(1, Math.floor(x * sources()[0].take))))].join(', ');
  if (k === 'seed') return '7, 37, 42';
  return [1, 2, 4].map((n) => n * t[k]).join(', ');
}
function sweep() {
  modal(
    'Crea una serie di esperimenti',
    `<div class="stack">
    ${sel('Parametro da variare', 'series.key', activeSweep, sweepOptions)}
    ${field('Valori separati da virgole', `<input id="sweep-values" value="${esc(suggestions(activeSweep))}">`)}
    <small>Usa il punto come separatore decimale. Il server eseguirà da 2 a 12 esperimenti in sequenza.</small>
    ${help(activeSweep === 'rows' ? 'Variando la quantità cambiano anche le partizioni. Usa una sola sorgente. Per un confronto su dati identici varia invece un parametro di training.' : 'La sorgente dei dati, la divisione in partizioni e il grafo restano invariati.')}
    <div id="series-error"></div></div>`,
    btn('submit-series', 'play', 'Avvia serie', 'primary'),
  );
}
async function submitSeries(b) {
  b.disabled = true;
  try {
    const vals = [
      ...new Set(
        $('#sweep-values')
          .value.split(',')
          .map((x) => x.trim())
          .filter(Boolean),
      ),
    ];
    if (vals.length < 2 || vals.length > 12) throw Error('Scegli da 2 a 12 valori distinti.');
    const configs = vals.map((v) => {
      const sp = spec();
      sp.name = getName() + ' · ' + sweepOptions[activeSweep] + ' ' + v;
      if (activeSweep === 'rows') {
        if (sp.data.sources.length !== 1) throw Error('La serie per quantità richiede una sola sorgente.');
        sp.data.sources[0].take = Number(v);
      } else sp.training[activeSweep] = activeSweep === 'optimizer' ? v.toLowerCase() : Number(v);
      return sp;
    });
    await submit(configs);
  } catch (e) {
    if ($('#series-error')) $('#series-error').innerHTML = help(e.message, 'error');
    else throw e;
  } finally {
    b.disabled = false;
  }
}
Object.assign(changes, {
  training: (bind, v) => {
    setPath(bind, v);
    if (bind === 'training.method') {
      methodChange(v);
      dirty();
      trainPage();
    } else if (bind === 'training.device') {
      if (v !== 'cuda') S.p.training.precision = 'fp32';
      dirty();
      trainPage();
    } else estimateSoon();
  },
  trial: (_, v) => {
    S.p.trainContext = v;
    dirty();
    estimateSoon();
  },
  probe: (_, v) => {
    S.p.probe = v;
    dirty();
  },
  tokenizer: (bind, v) => {
    setPath(bind, v);
    const t = S.p.tokenizer;
    if (bind.endsWith('.kind')) {
      if (v === 'saved') t.id = S.env.tokenizers[0]?.id;
      if (v === 'bpe') t.size = Math.min(4096, t.size || 512);
      dirty();
      trainPage();
    } else estimateSoon();
  },
  series: (_, v) => {
    activeSweep = v;
    sweep();
  },
});
Object.assign(actions, { run, control, sweep, 'submit-series': submitSeries });
pages.training = trainPage;

const pick = (id) => S.env.runs.find((r) => r.id === id);
function runRows() {
  const rs = S.env.runs;
  if (!rs.length)
    return `<div class="empty">${icon('flask', 34)}<h2>Il primo esperimento</h2><p>Avvia un training singolo o scegli un parametro da variare per creare una serie.</p>${btn('nav', 'train', 'Configura una prova', 'primary', 'data-page="training"')}</div>`;
  return `<div class="table-wrap"><table class="runs"><thead><tr><th></th><th>Esperimento</th><th>Stato</th><th>Frasi</th><th>Passi</th><th>Loss</th><th>Test</th><th></th></tr></thead><tbody>
    ${rs
      .map(
        (r) => `<tr>
      <td><input type="checkbox" aria-label="Confronta ${esc(r.name)}" data-bind="compare.${r.id}" ${compared.includes(r.id) ? 'checked' : ''}></td>
      <td><button class="run-link" data-act="run-info" data-id="${r.id}">${esc(r.name)}</button><small>${methods[r.method]} · ${esc(r.optimizer)} · ${esc(r.device.toUpperCase())}</small></td>
      <td>${status(r)}</td><td>${fmt(r.rows)}</td><td>${fmt(r.step)} / ${fmt(r.total)}</td><td>${value(r.loss)}</td><td>${value(r.test?.loss)}</td>
      <td><div class="row nowrap tight">${ib('watch', 'eye', 'Monitora prova', `data-id="${r.id}"`)}
        ${ib('clone-run', 'copy', 'Riusa configurazione', `data-id="${r.id}"`)}
        ${ib('load-model', 'cube', 'Carica pesi', `data-id="${r.id}" ${r.available ? '' : 'disabled'}`)}</div></td>
    </tr>`,
      )
      .join('')}
  </tbody></table></div>`;
}
let metric = 'loss';
async function compareRuns() {
  const tick = ++experimentReply;
  const view = $('#comparison');
  if (!view) return;
  if (!compared.length) {
    view.hidden = true;
    return;
  }
  const responses = await Promise.all(compared.map((id) => api('run/' + id)));
  if (tick !== experimentReply || S.page !== 'experiments') return;
  const series = responses.map(({ run: r }, i) => ({
    name: r.name,
    color: palette[i],
    points: points(r, metric),
  }));
  const dataKeys = responses.map(({ spec }) =>
    JSON.stringify([spec.data, spec.tokenizer, spec.graph.context, spec.training.evalBatches]),
  );
  const mixed =
    new Set(dataKeys).size > 1 ||
    new Set(
      responses.map(({ run }) => (run.method === 'dpo' || run.method === 'distill' ? run.method : 'lm')),
    ).size > 1;
  view.hidden = false;
  view.innerHTML = `<div class="between"><h2>${compared.length === 1 ? 'Dettagli della prova' : 'Confronto · ' + compared.length + ' prove'}</h2>
    <div class="row"><select id="metric" aria-label="Metrica" data-bind="metric.value">${opts({ loss: 'Loss di training', val: 'Loss di validazione', grad: 'Norma gradiente', lr: 'Learning rate', prob: 'Probabilità del primo token' }, metric)}</select>
      ${btn('csv', 'download', 'CSV', 'sm')}</div></div>
    ${mixed ? help('Dati, contesto, tokenizer o obiettivi differenti. Confronta le metriche con cautela.', 'amber') : ''}
    <div class="comparison-grid"><div>${graph(series, metric) || help('Nessuna misurazione per questa metrica.')}</div>
    <div class="stack small-gap">${responses
      .map(
        ({ run: r, spec: sp }, i) => `<div class="compare-detail" style="--c:${palette[i]}">
      <b>${esc(r.name)}</b><small>${methods[r.method]} · ${esc(sp.training.optimizer)} · LR ${sp.training.lr} · batch ${sp.training.batch} · seed ${sp.training.seed}</small>
      <small>${fmt(r.params)} parametri · ${fmt(r.tokens || 0)} token · ${duration(r.elapsed)}</small>
      <small>Validazione ${value(r.validation?.loss)} · Test ${value(r.test?.loss)}</small></div>`,
      )
      .join('')}</div></div>`;
}
async function experimentPage() {
  const epoch = S.epoch;
  $('#workspace').innerHTML = `<div class="page">
    ${title('Esperimenti', 'Seleziona fino a quattro prove per confrontare le metriche.', btn('sweep', 'flask', 'Crea serie') + btn('nav', 'plus', 'Nuovo training', 'primary', 'data-page="training"'))}
    <section class="card" id="runs">${loader('Lettura delle prove…')}</section>
    <section class="card" id="comparison" hidden></section>
    </div>`;
  async function refreshTable(first) {
    if (epoch !== S.epoch) return;
    const data = await api('runs');
    if (epoch !== S.epoch) return;
    S.env.runs = data.runs;
    actions.indicator();
    compared = compared.filter((id) => pick(id));
    if (first && !compared.length)
      compared = data.runs
        .filter((r) => r.step > 0)
        .slice(0, 2)
        .map((r) => r.id);
    $('#runs').innerHTML = runRows();
    await compareRuns();
    if (data.runs.some(active))
      setTimeout(
        withErrors(() => refreshTable(false)),
        1800,
      );
  }
  await withErrors(() => refreshTable(true))();
}
async function runInfo(b) {
  const { spec: sp, run: r } = await api('run/' + b.dataset.id);
  modal(
    r.name,
    `<div class="stack">
    <div class="summary-lines"><div><small>Metodo</small><b>${methods[r.method]} · ${sp.training.optimizer} · ${sp.training.device.toUpperCase()}</b></div>
      <div><small>Batch · LR · Epoche</small><b>${sp.training.batch} · ${sp.training.lr} · ${sp.training.epochs}</b></div>
      <div><small>Dataset</small><b>${sp.data.sources.map((s) => esc(S.env.datasets.find((d) => d.id === s.id)?.name) + ' × ' + fmt(s.take)).join(', ')}</b></div>
      <div><small>Tokenizer · Vocab.</small><b>${tokNames[sp.tokenizer.kind]} · ${fmt(r.vocab)}</b></div>
      <div><small>Prompt di controllo</small><b>${esc(sp.training.probe || '–')}</b></div></div>
      ${renderRun(r).replace(/<div class="row run-controls">[\s\S]*?<\/div>/, '')}
    </div>`,
    btn('run-json', 'download', 'Report JSON', '', `data-id="${r.id}"`) +
      btn('watch', 'eye', 'Monitora', 'primary', `data-id="${r.id}"`),
  );
}
async function csv() {
  const rows = ['run_id,step,train_loss,validation_loss,grad_norm,learning_rate,measure,top_probability'];
  for (const id of compared) {
    const { run } = await api('run/' + id);
    for (const p of run.history || [])
      rows.push([run.id, p.step, p.loss, p.val, p.grad, p.lr, p.measure, p.prob].join(','));
  }
  download(new Blob([rows.join('\n')], { type: 'text/csv' }), 'esperimenti.csv');
}
Object.assign(changes, {
  compare: async (bind, v, el) => {
    const id = bind.split('.')[1];
    if (v && compared.length >= 4) {
      el.checked = false;
      throw Error('Puoi confrontare quattro prove alla volta.');
    }
    compared = v ? [...compared, id] : compared.filter((r) => r !== id);
    await compareRuns();
  },
  metric: (_, v) => {
    metric = v;
    return compareRuns();
  },
});
Object.assign(actions, {
  csv,
  'run-info': runInfo,
  'run-json': async (b) => downloadJSON(await api('run/' + b.dataset.id), b.dataset.id + '.json'),
  'clone-run': async (b) => {
    const { spec: sp } = await api('run/' + b.dataset.id);
    S.p = Object.assign(standard(), sp, { positions: {}, name: sp.name + ' · copia' });
    S.p.probe = sp.training.probe;
    S.p.trainContext = sp.graph.context;
    delete S.p.id;
    S.selected = S.p.graph.nodes[0].id;
    actions['clear-history']();
    dirty();
    go('training');
  },
  watch: (b) => {
    S.job = b.dataset.id;
    go('training');
  },
});
pages.experiments = experimentPage;
