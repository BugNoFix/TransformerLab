import { icon } from './icons.js';
export { icon };
export const $ = (s, el = document) => el.querySelector(s);
export const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
export const esc = (v) =>
  String(v ?? '').replace(
    /[&<>"']/g,
    (k) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[k],
  );
export const copy = (x) => structuredClone(x);
export const fmt = (n, d = 0) =>
  Number.isFinite(+n)
    ? Number(n).toLocaleString('it-IT', {
        maximumFractionDigits: d,
        minimumFractionDigits: d,
        useGrouping: 'always',
      })
    : '–';
export const pct = (n) => fmt(n * 100, 1) + '%';
export const bytes = (b) =>
  b >= 1e9
    ? fmt(b / 1e9, 2) + ' GB'
    : b >= 1e6
      ? fmt(b / 1e6, 1) + ' MB'
      : b >= 1e3
        ? fmt(b / 1e3, 1) + ' kB'
        : fmt(b) + ' B';
export const duration = (s) =>
  !Number.isFinite(s)
    ? '–'
    : s < 60
      ? fmt(s, 1) + ' s'
      : s < 3600
        ? Math.floor(s / 60) + ' min ' + Math.floor(s % 60) + ' s'
        : Math.floor(s / 3600) + ' h ' + Math.floor((s % 3600) / 60) + ' min';
export const visible = (s) => String(s).replaceAll(' ', '␣').replaceAll('\n', '↵');
export const S = {
  env: null,
  page: 'graph',
  p: null,
  selected: 'l1',
  epoch: 0,
  job: null,
  dirty: false,
  details: {},
  graphTab: 'node',
};
export const nav = {
  graph: ['graph', 'Architettura'],
  data: ['data', 'Dataset'],
  tokenizer: ['token', 'Tokenizer'],
  training: ['train', 'Training'],
  inference: ['predict', 'Inferenza'],
  tensors: ['grid', 'Tensori'],
  experiments: ['flask', 'Esperimenti'],
};
export const pages = {},
  actions = {},
  changes = {};
export const methods = {
  scratch: 'Da zero',
  tune: 'Fine-tuning',
  selective: 'Selettivo',
  lora: 'LoRA',
  curriculum: 'Curriculum',
  distill: 'Distillazione',
  dpo: 'DPO',
};
export const tokNames = {
  model: 'Del modello',
  demo: 'Capitali',
  word: 'Parole',
  char: 'Caratteri',
  bpe: 'BPE Unicode',
  saved: 'Salvato',
};
export const statuses = {
  queued: 'In coda',
  preparing: 'Preparazione',
  running: 'In corso',
  paused: 'In pausa',
  completed: 'Completato',
  stopped: 'Interrotto',
  error: 'Errore',
};
export function standard() {
  return {
    name: 'Capitali europee',
    base: 'demo',
    prompt: S.env.prompts[4],
    graph: copy(S.env.graph),
    positions: {},
    seed: 37,
    data: { sources: [{ id: 'capitali', take: 8 }], validation: 0, test: 0, seed: 42 },
    tokenizer: { kind: 'model', size: 512, sample: 50000 },
    training: {
      method: 'scratch',
      device: 'cpu',
      precision: 'fp32',
      optimizer: 'adamw',
      scheduler: 'constant',
      batch: 8,
      epochs: 165,
      seed: 37,
      lr: 0.025,
      smoothing: 0.035,
      weightDecay: 0.02,
      clip: 1,
      shuffle: true,
      rank: 4,
      maxSteps: 0,
      saveEvery: 500,
      evalBatches: 32,
      warmup: 0,
      alpha: 0.5,
      temperature: 2,
      beta: 0.1,
      threads: 1,
    },
  };
}
export const baseName = () =>
  S.p.base === 'demo'
    ? 'Capitali · demo'
    : S.p.base === 'animali'
      ? 'Animali · demo'
      : S.env.runs.find((r) => r.id === S.p.base)?.name || 'Checkpoint';
export const sources = () =>
  S.p.data.sources.map((src) => ({ ...S.env.datasets.find((d) => d.id === src.id), ...src }));
export const total = () => sources().reduce((a, b) => a + (+b.take || 0), 0);
export function selectedRun() {
  return S.env.runs.find((r) => r.id === S.job);
}
export function req() {
  return { base: S.p.base, graph: S.p.graph, prompt: S.p.prompt, seed: S.p.seed };
}
export function trainContext() {
  const { training: t, tokenizer: tok, graph: g } = S.p;
  if (!['scratch', 'curriculum'].includes(t.method)) return g.context;
  if (S.p.trainContext != null) return S.p.trainContext;
  if (g.context !== 5 || tok.kind === 'model') return g.context;
  return tok.kind === 'word' && S.p.data.sources.length === 1 && sources()[0].generated ? 10 : 32;
}
export function spec() {
  const p = copy(S.p);
  p.training.probe = p.probe ?? p.prompt;
  delete p.probe;
  p.graph.context = trainContext();
  delete p.trainContext;
  delete p.positions;
  delete p.id;
  return p;
}
export function opts(options, value) {
  const pairs = Array.isArray(options)
    ? options.map((k) => (Array.isArray(k) ? k : [k, k]))
    : Object.entries(options);
  return pairs
    .map(
      ([k, label]) =>
        `<option value="${esc(k)}" ${String(value) === String(k) ? 'selected' : ''}>${esc(label)}</option>`,
    )
    .join('');
}
export const btn = (a, ico, label = '', cl = '', extra = '') =>
  `<button type="button" data-act="${a}" class="btn ${cl}" ${extra}>${ico ? icon(ico, 16) : ''}${label ? '<span>' + esc(label) + '</span>' : ''}</button>`;
export const ib = (a, ico, title, extra = '', cl = '') =>
  btn(a, ico, '', 'icon ' + cl, `title="${esc(title)}" aria-label="${esc(title)}" ${extra}`);
export const badge = (text, cl = '') => `<span class="badge ${cl}">${esc(text)}</span>`;
export const help = (msg, kind = '') =>
  `<div class="notice ${kind}">${icon(kind === 'error' ? 'warn' : 'info', 16)}<div>${esc(msg)}</div></div>`;
export const field = (name, control, desc = '') =>
  `<label class="field"><span>${esc(name)}</span>${control}${desc ? '<small>' + esc(desc) + '</small>' : ''}</label>`;
export const num = (name, bind, val, min, max, step = 1, extra = '') =>
  field(
    name,
    `<input data-bind="${bind}" type="number" value="${esc(val)}" min="${min}" max="${max}" step="${step}" ${extra}>`,
  );
export const sel = (name, bind, val, options, extra = '') =>
  field(name, `<select data-bind="${bind}" ${extra}>${opts(options, val)}</select>`);
export const textInput = (name, bind, val, extra = '') =>
  field(name, `<input type="text" data-bind="${bind}" value="${esc(val)}" ${extra}>`);
export const toggle = (name, bind, val, extra = '', cl = '') =>
  `<label class="toggle ${cl}"><span>${esc(name)}</span><input type="checkbox" role="switch" aria-label="${esc(name)}" data-bind="${bind}" ${val ? 'checked' : ''} ${extra}></label>`;
export const stat = (name, val, sub = '') =>
  `<div class="stat"><small>${esc(name)}</small><strong>${esc(val)}</strong>${sub ? '<small>' + esc(sub) + '</small>' : ''}</div>`;
export const title = (title, desc = '', right = '') =>
  `<div class="page-title"><div><h1>${esc(title)}</h1><p>${esc(desc)}</p></div>${right ? '<div class="row">' + right + '</div>' : ''}</div>`;
export const loader = (msg) => `<div class="loading"><div class="spinner"></div>${esc(msg)}</div>`;
export function alertUser(msg, kind = '') {
  const el = document.createElement('div');
  el.className = 'toast ' + kind;
  el.innerHTML = icon(kind === 'error' ? 'warn' : 'check', 17) + '<span>' + esc(msg) + '</span>';
  $('#alerts').append(el);
  setTimeout(() => el.remove(), kind === 'error' ? 7200 : 3500);
}
export function modal(title, body, foot = '', wide = false) {
  const dlg = $('#dialog');
  dlg.className = wide ? 'wide' : '';
  dlg.innerHTML = `<div class="dialog-head"><h2>${esc(title)}</h2>${ib('close-dialog', 'close', 'Chiudi')}</div><div class="dialog-body">${body}</div>${foot ? '<div class="dialog-foot">' + foot + '</div>' : ''}`;
  if (!dlg.open) dlg.showModal();
}
export function close() {
  $('#dialog').close();
}
export async function api(route, body = undefined, binary = false) {
  const init = { headers: { 'X-Transformer-Lab': '1' } };
  if (body !== undefined) {
    init.method = 'POST';
    init.headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(body);
  }
  let r;
  try {
    r = await fetch('/api/' + route, init);
  } catch {
    throw Error('Server locale non raggiungibile. Verifica la finestra del Terminale.');
  }
  if (binary && r.ok) return r.blob();
  const json = await r.json();
  if (!r.ok) throw Error(json.error || r.statusText);
  return json;
}
export async function refresh() {
  S.env = await api('state');
}
export function download(file, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(file);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 8000);
}
export function downloadJSON(obj, name) {
  download(new Blob([JSON.stringify(obj, null, 2)], { type: 'application/json' }), name);
}
export function debounce(fn, ms = 200) {
  let id;
  return (...args) => {
    clearTimeout(id);
    id = setTimeout(() => Promise.resolve(fn(...args)).catch((e) => alertUser(e.message, 'error')), ms);
  };
}
export function remember() {
  try {
    localStorage.setItem('tl-draft:' + S.env.home, JSON.stringify({ p: S.p, dirty: S.dirty }));
  } catch {}
}
export function dirty() {
  S.dirty = true;
  if ($('#save-dot')) $('#save-dot').hidden = false;
  remember();
}
export function go(page) {
  close();
  document.body.classList.remove('open-nav');
  if (!nav[page]) page = 'graph';
  if (location.hash !== '#' + page) location.hash = page;
  else render();
}
export function render() {
  S.epoch++;
  S.page = nav[location.hash.slice(1)] ? location.hash.slice(1) : 'graph';
  document.title = nav[S.page][1] + ' · Transformer Lab';
  $('#workspace').className = 'page-' + S.page;
  $('#workspace').scrollTop = 0;
  actions.chrome();
  pages[S.page]();
}
export function loadProject(project, selected = 'l1') {
  S.p = project;
  S.selected = selected;
  S.graphTab = 'node';
  S.dirty = false;
  S.job = null;
  S.details = {};
  delete S.inspectNode;
  actions['clear-history']?.();
  remember();
  go('graph');
}
export function setPath(path, v) {
  const keys = path.split('.'),
    last = keys.pop();
  let obj = S.p;
  for (const k of keys) obj = obj[k];
  obj[last] = v;
  dirty();
}
export function inputValue(el) {
  if (el.type === 'checkbox') return el.checked;
  if (el.type === 'number' || el.type === 'range' || el.hasAttribute('data-num')) return +el.value;
  return el.value;
}
export function withErrors(fn) {
  return async (...args) => {
    try {
      await fn(...args);
    } catch (e) {
      alertUser(e.message || String(e), 'error');
      console.error(e);
    }
  };
}
export function hook() {
  document.addEventListener(
    'click',
    withErrors(async (e) => {
      const b = e.target.closest('[data-act]');
      if (!b || b.disabled) return;
      const fn = actions[b.dataset.act];
      if (fn) {
        e.preventDefault();
        await fn(b, e);
      }
    }),
  );
  document.addEventListener(
    'change',
    withErrors(async (e) => {
      const el = e.target,
        bind = el.dataset.bind;
      if (!bind) return;
      if (el.type === 'number' && !el.checkValidity()) {
        el.reportValidity();
        return;
      }
      const v = inputValue(el);
      const name = bind.split('.')[0];
      if (changes[name]) await changes[name](bind, v, el);
      else setPath(bind, v);
    }),
  );
  window.addEventListener('hashchange', render);
  document.addEventListener(
    'keydown',
    withErrors((e) => {
      if (e.key === 'Escape') document.body.classList.remove('open-nav');
      if ((e.metaKey || e.ctrlKey) && e.key === 's') {
        e.preventDefault();
        actions.save();
      }
      if ($('#dialog').open || /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) return;
      if (S.page === 'graph' && (e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        actions[e.shiftKey ? 'redo' : 'undo']();
      }
    }),
  );
}
