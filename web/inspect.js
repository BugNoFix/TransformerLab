import {
  S,
  $,
  esc,
  btn,
  badge,
  help,
  field,
  opts,
  num,
  sel,
  toggle,
  fmt,
  pct,
  api,
  dirty,
  modal,
  close,
  title,
  visible,
  req,
  actions,
  changes,
  pages,
  baseName,
  loader,
} from './ui.js';
import { nodeName, types } from './builder.js';
import { explainCell } from './math.js';
import { gradient } from './gradient.js';
let previousInput = null;

const generation = { temp: 1, topk: 0, topp: 1, sampling: false, seed: 42, count: 1 };
let ticket = 0,
  tensor = null,
  matrix = { step: null, head: 0, row: 0, col: 0, edits: {} },
  lastKey = '';
const promptBox = () => `<div class="prompt-box">
  <input type="text" id="prompt" aria-label="Prompt" value="${esc(S.p.prompt)}" list="prompts" maxlength="8192" spellcheck="false">
  <datalist id="prompts">${S.env.prompts.map((p) => `<option value="${esc(p)}"></option>`).join('')}</datalist>
  ${btn('calculate', 'arrow', 'Calcola', 'primary')}</div>`;
const tokens = (r) =>
  `<div class="tokens">${r.tokens
    .slice(-56)
    .map(
      (s, i) =>
        `<span class="token c${i % 4}"><b>${esc(visible(s))}</b><small>${r.ids[Math.max(0, r.ids.length - 56) + i]}</small></span>`,
    )
    .join('')}</div>`;
function warnings(r) {
  const msgs = [];
  if (r.match.fresh.length)
    msgs.push(
      fmt(r.info.params - r.match.loaded) +
        ' parametri inizializzati dal seed. I moduli modificati sono ancora da addestrare.',
    );
  if (r.truncated)
    msgs.push(
      r.truncated === 1
        ? 'Contesto pieno. Escluso il primo token.'
        : 'Contesto pieno. Esclusi i primi ' + fmt(r.truncated) + ' token.',
    );
  if (r.unknown) msgs.push('Il tokenizer ha prodotto ' + r.unknown + ' token sconosciuti.');
  return msgs.length ? help(msgs.join(' '), 'amber') : '';
}
const node = (id) => S.p.graph.nodes.find((n) => n.id === id);
const name = (s) => nodeName(node(s.node));
function op(s) {
  const n = node(s.node);
  if (s.kind === 'prob') return 'Probabilità';
  if (s.label === n?.type || n?.label === s.label) return s.kind === 'logits' ? 'Logit' : name(s);
  return s.label;
}
function inputEvents() {
  $('#prompt').oninput = (e) => {
    S.p.prompt = e.target.value;
    dirty();
  };
  $('#prompt').onkeydown = (e) => {
    if (e.key === 'Enter') actions.calculate();
  };
}
function inferencePage() {
  const g = generation;
  $('#workspace').innerHTML = `<div class="page">
    ${title('Inferenza', 'Calcola la distribuzione del prossimo token e genera una continuazione.', btn('nav', 'grid', 'Apri tensori', '', 'data-page="tensors"'))}
    <section class="card"><div class="between"><h2>Prompt</h2>${badge(baseName(), 'blue')}</div>
      ${promptBox()}<div id="token-ids"></div><div id="warn" hidden></div></section>
    <div class="cols wide-left">
      <section class="card" id="candidates">${loader('Calcolo del prossimo token…')}</section>
      <div class="stack">
        <section class="card">
          <div class="card-head"><h2>Generazione</h2>${badge('Fino a 64 token')}</div>
          ${toggle('Campionamento casuale', 'gen.sampling', g.sampling)}
          <div class="fields">${num('Nuovi token', 'gen.count', g.count, 1, 64)}${num('Seed campione', 'gen.seed', g.seed, 0, 2147483647)}
            ${num('Temperatura', 'gen.temp', g.temp, 0.01, 5, 0.01)}${num('Top K · 0 = tutti', 'gen.topk', g.topk, 0, 32768)}
            ${num('Top P', 'gen.topp', g.topp, 0.01, 1, 0.01)}</div>
          <small id="sampling-hint"></small>
          ${btn('generate', 'play', 'Genera', 'primary')}
          <div id="continuation"></div>
        </section>
      </div>
    </div></div>`;
  inputEvents();
  samplingHint();
  calculate();
}
function samplingHint() {
  const on = generation.sampling;
  for (const k of ['temp', 'topk', 'topp', 'seed']) $('[data-bind="gen.' + k + '"]').disabled = !on;
  $('#sampling-hint').textContent = on
    ? 'Il seed rende ripetibile la scelta. Temperatura e filtri si applicano al campione.'
    : 'Greedy sceglie il token ammesso più probabile. Attiva il campionamento per variare il risultato.';
}
async function calculate(gen = false) {
  if (S.page === 'tensors') {
    if (view === 'gradient') return gradient();
    matrix = { step: null, head: 0, row: 0, col: 0, edits: {} };
    return inspect();
  }
  const id = ++ticket;
  const target = $('#candidates'),
    cont = $('#continuation');
  cont.innerHTML = gen ? loader('Generazione…') : '';
  const task = {
    ...req(),
    temp: generation.temp,
    topk: generation.topk,
    topp: generation.topp,
    sampling: generation.sampling,
    sampleSeed: generation.seed,
    generate: gen ? generation.count : 0,
  };
  if (!task.sampling) {
    task.temp = 1;
    task.topk = 0;
    task.topp = 1;
  }
  try {
    const [r, base] = await Promise.all([
      api('infer', task),
      api('infer', { base: task.base, prompt: task.prompt }).catch(() => null),
    ]);
    if (S.page !== 'inference' || id !== ticket) return;
    S.details = r;
    previousInput = task;
    const diff =
      base &&
      r.top.some((item, i) => item.id !== base.top[i]?.id || Math.abs(item.prob - base.top[i].prob) > 1e-6);
    $('#token-ids').innerHTML = tokens(r);
    $('#warn').innerHTML = warnings(r);
    $('#warn').hidden = !warnings(r);
    const rows = r.top
      .slice(0, 8)
      .map((item, i) => {
        const prev = base?.top.find((o) => o.id === item.id);
        return `<button type="button" class="prob-row ${i === 0 ? 'best' : ''}" data-act="derive" data-step="${r.steps.length - 1}" data-at="0,${item.id}" title="Mostra il calcolo per ${esc(visible(item.token))}">
        <span title="${esc(item.token)}">${esc(visible(item.token))}</span><span class="track"><i style="width:${item.prob * 100}%"></i></span>
        <b>${pct(item.prob)}</b><small>${diff ? (prev ? pct(prev.prob) : '–') : fmt(item.logit, 2)}</small></button>`;
      })
      .join('');
    target.innerHTML = `<div class="between"><h2>Prossimo token</h2>${badge('Softmax · ' + fmt(r.vocab) + ' token', 'good')}</div>
      <div class="probabilities">
        <div class="prob-row labels"><span>Token</span><span></span><span>Attuale</span><span>${diff ? 'Origine' : 'Logit'}</span></div>${rows}</div>
      <small>Tocca un token per vedere il calcolo della probabilità prima del campionamento. ${diff ? 'Origine indica il modello di partenza senza modifiche.' : 'I logit sono i punteggi prima della Softmax.'}</small>
      ${btn('nav', 'graph', 'Modifica blocchi', 'wide', 'data-page="graph"')}`;
    if (gen)
      cont.innerHTML = `<div class="output-text"><b>Sequenza risultante</b><div>${esc(r.generated)}</div></div>
      <div class="tokens generated">${r.chain.map((item) => `<div class="token c0"><b>${esc(visible(item.token))}</b><small>${pct(item.p)}</small></div>`).join('')}</div>
      <small>Probabilità di ciascun passo dopo i filtri. Il token &lt;eos&gt; termina la sequenza.</small>`;
  } catch (e) {
    if (id !== ticket || S.page !== 'inference') return;
    target.innerHTML = help(e.message, 'error');
    cont.innerHTML = '';
    $('#token-ids').innerHTML = '';
    $('#warn').hidden = true;
  }
}
let view = 'trace',
  weight = { row: 0, col: 0, selected: null };
function tensorPage() {
  if (S.inspectNode) view = 'trace';
  const key = JSON.stringify(req());
  if (key !== lastKey) {
    matrix = { step: null, head: 0, row: 0, col: 0, edits: {} };
    lastKey = key;
  }
  $('#workspace').innerHTML = `<div class="page">
    ${title('Tensori', 'Segui un token nel grafo e ispeziona i calcoli effettuati da PyTorch.', btn('nav', 'graph', 'Architettura', '', 'data-page="graph"'))}
    <div class="between"><div class="segment"><button data-act="activations" class="${view === 'trace' ? 'on' : ''}">Attivazioni</button><button data-act="weights" class="${view === 'weights' ? 'on' : ''}">Pesi del modello</button><button data-act="gradient" class="${view === 'gradient' ? 'on' : ''}">Gradienti</button></div>
    ${badge(baseName(), 'blue')}</div>
    ${view !== 'weights' ? promptBox() : ''}<div id="trace">${loader('Calcolo delle attivazioni…')}</div></div>`;
  if (view === 'trace') {
    inputEvents();
    inspect();
  } else if (view === 'gradient') {
    inputEvents();
    gradient();
  } else inspectWeights();
}
async function inspect() {
  const id = ++ticket,
    el = $('#trace');
  if (!el) return;
  if (lastKey !== JSON.stringify(req())) {
    matrix = { step: null, head: 0, row: 0, col: 0, edits: {} };
    lastKey = JSON.stringify(req());
  }
  try {
    const input = { ...req(), ...matrix };
    const r = await api('infer', input);
    if (id !== ticket || S.page !== 'tensors') return;
    if (S.inspectNode) {
      const i = r.steps.findIndex((s) => s.node === S.inspectNode && s.kind === 'attention');
      const pos = i < 0 ? r.steps.findIndex((s) => s.node === S.inspectNode) : i;
      delete S.inspectNode;
      if (pos >= 0 && r.step !== pos) {
        matrix.step = pos;
        return inspect();
      }
    }
    tensor = r;
    previousInput = input;
    S.details = r;
    matrix.step = r.step;
    matrix.head = r.matrix.head;
    matrix.row = r.matrix.row;
    matrix.col = r.matrix.col;
    drawTrace(r);
  } catch (e) {
    if (id === ticket) el.innerHTML = help(e.message, 'error') + btn('reset-trace', 'reset', 'Ripristina');
  }
}
function drawTrace(r) {
  const m = r.matrix,
    s = r.steps[r.step],
    top = r.top[0],
    n = node(s.node);
  const attention = s.kind === 'attention',
    masked = s.kind === 'mask';
  const square =
    attention ||
    masked ||
    s.label === 'Prodotto scalare' ||
    ['score', 'multi', 'causal', 'masked', 'prob', 'weights'].includes(r.info.nodes[s.node].kind);
  const explainable = attention || s.kind === 'prob';
  const editable = !attention && !masked && s.kind !== 'prob' && s.label !== 'Bypass';
  const labels = Array.from({ length: m.values[0].length }, (_, j) => {
    const k = j + m.col;
    return ['logits', 'prob'].includes(s.kind)
      ? visible(r.labels[j])
      : square || n.type === 'transpose'
        ? visible(r.tokens[k])
        : 'd' + (k + 1);
  });
  const thead = labels.map((l, i) => `<th title="${esc(l)}">${esc(l)}</th>`).join('');
  const max = Math.max(...m.values.flat().map((x) => Math.abs(x || 0)), 0.0000001);
  const body = m.values
    .map((vals, i) => {
      const k = m.row + i;
      const label =
        m.rows === r.tokens.length && s.kind !== 'prob' && n.type !== 'transpose'
          ? visible(r.tokens[k])
          : s.kind === 'prob'
            ? 'p'
            : 'd' + (k + 1);
      const cells = vals
        .map((x, j) => {
          const alpha = x == null ? 0 : Math.abs(x) / (attention || s.kind === 'prob' ? 1 : max);
          const color = x >= 0 ? '18,159,139' : '114,80,186';
          const text = x == null ? '−∞' : attention || s.kind === 'prob' ? pct(x) : fmt(x, 3);
          const at = s.shape.length === 3 ? [m.head, k, j + m.col] : [k, j + m.col];
          const active = matrix.edits[r.step]?.at.join() === at.join();
          return `<td class="${active ? 'changed' : ''}" style="background:${x == null ? '#f1f3f7' : 'rgba(' + color + ',' + (0.046 + 0.48 * alpha) + ')'}">
        <button ${explainable ? `data-act="derive" data-step="${r.step}" data-at="${at.join(',')}"` : editable ? `data-act="edit-cell" data-at="${at.join(',')}" data-value="${x}"` : 'disabled'} title="${esc(label + ' × ' + labels[j] + ' · ' + (x ?? '−∞'))}">${text}</button></td>`;
        })
        .join('');
      return `<tr><th title="${esc(label)}">${esc(label)}</th>${cells}</tr>`;
    })
    .join('');
  const stepOptions = r.steps.map((o, i) => [
    i,
    `${i + 1}. ${name(o)} · ${op(o)}${matrix.edits[i] ? ' *' : ''}`,
  ]);
  const head =
    m.heads > 1
      ? sel(
          'Testa',
          'trace.head',
          m.head,
          Array.from({ length: m.heads }, (_, i) => [i, 'Testa ' + (i + 1)]),
          'data-num',
        )
      : '';
  const pages = (dim, total) =>
    total > 24
      ? sel(
          dim === 'row' ? 'Righe' : 'Colonne',
          'trace.' + dim,
          matrix[dim],
          Array.from({ length: Math.ceil(total / 24) }, (_, i) => [
            i * 24,
            i * 24 + 1 + ' – ' + Math.min(total, (i + 1) * 24),
          ]),
          'data-num',
        )
      : '';
  const muted = attention && n.mute?.includes(m.head);
  let guide = attention
    ? 'Ogni riga distribuisce il peso tra il token corrente e quelli precedenti. Le colonne future hanno peso zero.'
    : masked
      ? 'La maschera assegna −∞ alle posizioni future. La Softmax trasformerà questi valori in zeri.'
      : s.kind === 'prob'
        ? 'Probabilità del prossimo token calcolate dai logit dell’ultima posizione.'
        : s.kind === 'logits'
          ? 'Solo l’ultima riga determina il prossimo token. Prova a modificare il punteggio di una parola.'
          : s.label === 'Query'
            ? 'Le Query rappresentano ciò che ciascuna posizione cerca nelle Key delle posizioni visibili.'
            : s.label === 'Key'
              ? 'Le Key vengono confrontate con le Query tramite un prodotto scalare.'
              : s.label === 'Value'
                ? 'I Value trasportano il contenuto che la testa combina usando i pesi di attenzione.'
                : types[n.type]?.[3] || '';
  if (muted)
    guide +=
      ' La testa è disattivata. La matrice mostra i pesi calcolati prima che il contributo venga azzerato.';
  const edits = Object.keys(matrix.edits).length;
  $('#trace').innerHTML = `<div class="stack">${warnings(r)}
    <section class="card">
      <div class="between">
        <div class="step-counter"><span>Passaggio ${r.step + 1} di ${r.steps.length}</span><div class="track"><i style="width:${(100 * (r.step + 1)) / r.steps.length}%"></i></div></div>
        <div class="row">${btn('trace-prev', 'left', 'Indietro', 'sm', !r.step ? 'disabled' : '')}${btn('trace-next', 'right', 'Avanti', 'sm primary', r.step === r.steps.length - 1 ? 'disabled' : '')}</div>
      </div>
      <div class="trace-controls">${sel('Operazione', 'trace.step', r.step, stepOptions, 'data-num')}${head}${pages('row', m.rows)}${pages('col', m.cols)}</div>
      <div class="between"><div class="row"><h2>${esc(op(s))}</h2>${badge(s.shape.join(' × '), 'blue')}${muted ? badge('Contributo azzerato', 'amber') : ''}</div><code>${esc(s.formula)}</code></div>
      <div class="matrix-wrap"><table class="heatmap"><thead><tr><th>${square ? 'Q / K' : '#'}</th>${thead}</tr></thead><tbody>${body}</tbody></table></div>
      <div class="matrix-foot"><small>${attention || s.kind === 'prob' ? 'Peso in percentuale' : 'Viola · valori negativi / Verde · valori positivi'}</small>${explainable ? '<small>Clicca una cella per vedere il calcolo</small>' : editable ? '<small>Clicca una cella per modificarla</small>' : ''}</div>
      <p class="small">${esc(guide)}</p>
    </section>
    <section class="card trace-pred"><div class="between"><div class="row"><h3>Previsione finale</h3><strong>${esc(visible(top.token))}</strong>${badge(pct(top.prob), 'good')}</div>
      ${r.before ? `<span class="small">Prima · ${esc(visible(r.before.token))} ${pct(r.before.prob)}</span>` : ''}
      ${edits ? btn('reset-trace', 'reset', edits === 1 ? 'Annulla modifica' : 'Annulla ' + edits + ' modifiche', 'sm') : btn('nav', 'predict', 'Distribuzione', 'sm', 'data-page="inference"')}</div>
      ${edits ? '<small>Le modifiche sono locali a questa prova. Pesi e checkpoint rimangono invariati.</small>' : ''}
    </section></div>`;
}
function jump(val) {
  Object.assign(matrix, { step: val, head: 0, row: 0, col: 0 });
  inspect();
}
function editCell(b) {
  const at = b.dataset.at.split(',').map(Number);
  const body = `<div class="stack"><p>${esc(name(tensor.steps[tensor.step]))} · ${esc(op(tensor.steps[tensor.step]))} · [${at.join(', ')}]</p>
    ${field('Valore per questo passaggio', `<input id="cell-value" type="number" step="any" min="-10000" max="10000" value="${esc(b.dataset.value)}">`)}
    <small>Puoi fissare una cella per passaggio. Il calcolo successivo usa il nuovo valore. Il modello rimane invariato.</small></div>`;
  modal(
    'Modifica attivazione',
    body,
    (matrix.edits[tensor.step] ? btn('discard-cell', 'reset', 'Ripristina') : '') +
      btn('apply-cell', 'check', 'Ricalcola', 'primary', `data-at="${at.join(',')}"`),
  );
  $('#cell-value').select();
}
Object.assign(changes, {
  gen: (bind, v) => {
    generation[bind.split('.')[1]] = v;
    samplingHint();
  },
  trace: (bind, v) => {
    const k = bind.split('.')[1];
    if (k === 'step') jump(v);
    else {
      matrix[k] = v;
      inspect();
    }
  },
});
Object.assign(actions, {
  derive: (b) => explainCell(b, previousInput),
  calculate: () => calculate(),
  generate: () => calculate(true),
  'trace-prev': () => jump(matrix.step - 1),
  'trace-next': () => jump(matrix.step + 1),
  'reset-trace': () => {
    matrix.edits = {};
    inspect();
  },
  'edit-cell': editCell,
  'discard-cell': () => {
    delete matrix.edits[matrix.step];
    close();
    inspect();
  },
  'apply-cell': (b) => {
    const el = $('#cell-value');
    if (!el.value || !el.checkValidity()) {
      el.reportValidity();
      return;
    }
    matrix.edits[matrix.step] = { at: b.dataset.at.split(',').map(Number), value: el.valueAsNumber };
    close();
    inspect();
  },
});
pages.inference = inferencePage;
pages.tensors = tensorPage;

function weightControl(key, total, name) {
  if (total <= 24) return '';
  const selOpts = Array.from({ length: Math.ceil(total / 24) }, (_, j) => [
    j * 24,
    fmt(j * 24 + 1) + ' – ' + fmt(Math.min(total, (j + 1) * 24)),
  ]);
  return sel(name, 'weight.' + key, weight[key], selOpts, 'data-num');
}
async function inspectWeights() {
  const id = ++ticket,
    el = $('#trace');
  try {
    const r = await api('weights', { ...req(), ...weight, node: S.selected });
    if (id !== ticket || view !== 'weights' || S.page !== 'tensors') return;
    const m = r.matrix;
    weight = { row: m.row, col: m.col, selected: r.selected };
    const opts = r.options.map((o) => [
      o.id,
      nodeName(node(o.node)) + ' · ' + o.name.replace('.weight', '') + ' · ' + o.shape.join(' × '),
    ]);
    const head = m.values[0].map((_, j) => '<th>d' + (m.col + j + 1) + '</th>').join('');
    const body = m.values
      .map((vals, i) => {
        const key = r.labels
          ? visible(r.labels[i])
          : (r.selected.endsWith('position.weight') ? 'p' : 'r') + (i + m.row + 1);
        const cells = vals
          .map((v) => {
            const color = v >= 0 ? '18,159,139' : '114,80,186';
            const opacity = 0.05 + (0.5 * Math.abs(v)) / (r.stats.max || 1);
            return `<td style="background:rgba(${color},${opacity})"><button disabled title="${v}">${fmt(v, 3)}</button></td>`;
          })
          .join('');
        return `<tr><th>${esc(key)}</th>${cells}</tr>`;
      })
      .join('');
    const n = node(r.node);
    el.innerHTML = `<section class="card">
      <div class="between"><h2>${esc(nodeName(n))}</h2>${badge(r.fresh ? 'Pesi iniziali' : 'Pesi caricati', r.fresh ? 'amber' : 'good')}</div>
      <div class="trace-controls">${sel('Matrice', 'weight.selected', r.selected, opts)}${weightControl('row', m.rows, 'Righe')}${weightControl('col', m.cols, 'Colonne')}</div>
      <div class="stat-grid">${statWeight('Valori', fmt(r.params))}${statWeight('Media', fmt(r.stats.mean, 4))}${statWeight('Dev. standard', fmt(r.stats.std, 4))}${statWeight('Massimo assoluto', fmt(r.stats.max, 4))}</div>
      <div class="matrix-wrap"><table class="heatmap"><thead><tr><th>${m.rows} × ${m.cols}</th>${head}</tr></thead><tbody>${body}</tbody></table></div>
      <small>Viola · valori negativi / Verde · valori positivi. Intensità relativa al massimo assoluto della matrice.</small>
      <p class="small">${n.type === 'embed' ? 'Ogni riga è il vettore di un token o di una posizione.' : 'Le righe sono le componenti di uscita, le colonne quelle di ingresso. PyTorch calcola la proiezione X Wᵀ.'}</p>
    </section>`;
  } catch (e) {
    if (id === ticket) el.innerHTML = help(e.message, 'error');
  }
}
function statWeight(name, value) {
  return `<div class="stat"><small>${esc(name)}</small><strong>${esc(value)}</strong></div>`;
}
changes.weight = (bind, v) => {
  const k = bind.split('.')[1];
  if (k === 'selected') weight = { row: 0, col: 0, selected: v };
  else weight[k] = v;
  inspectWeights();
};
actions.weights = () => {
  view = 'weights';
  weight = { row: 0, col: 0, selected: null };
  tensorPage();
};
actions.gradient = () => {
  view = 'gradient';
  tensorPage();
};
actions.activations = () => {
  view = 'trace';
  tensorPage();
};
