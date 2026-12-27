import {
  S,
  $,
  $$,
  esc,
  visible,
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
  api,
  dirty,
  modal,
  close,
  go,
  alertUser,
  debounce,
  req,
  actions,
  changes,
  pages,
  baseName,
} from './ui.js';

export const types = {
  embed: [
    'Embedding',
    'embed',
    'blue',
    'Trasforma gli ID in vettori e, se prevista, somma la posizione.',
    'X = E[id] + P',
  ],
  block: [
    'Transformer',
    'layers',
    'teal',
    'Normalizzazione, attenzione causale, MLP e percorsi residui. Espandi per ispezionare ogni operazione.',
    'H = X + Attn(Norm(X))\nY = H + MLP(Norm(H))',
  ],
  attention: [
    'Attenzione',
    'branch',
    'teal',
    'Ogni posizione combina i Value delle posizioni visibili. MHA usa una coppia K,V per testa, GQA e MQA condividono K e V.',
    'A = softmax(QKᵀ / √dₖ + M)\nY = concat(A V) Wₒ',
  ],
  mlp: [
    'MLP',
    'graph',
    'violet',
    'Rete feed-forward applicata separatamente a ciascun token.',
    'Y = f(X W₁) W₂',
  ],
  norm: [
    'Normalizzazione',
    'norm',
    'violet',
    'LayerNorm sottrae la media e divide per la deviazione standard. RMSNorm scala per la radice della media quadratica.',
    'Y = (X − μ) / √(σ² + ε)',
  ],
  head: [
    'LM Head',
    'head',
    'orange',
    'Proietta lo stato in un punteggio per ogni elemento del vocabolario. In inferenza la Softmax converte i logit in probabilità.',
    'z = X W · p = softmax(z)',
  ],
  linear: [
    'Lineare',
    'diag',
    'blue',
    'Proiezione appresa senza bias. Imposta 0 per mantenere la dimensione.',
    'Y = X W',
  ],
  activation: [
    'Attivazione',
    'bolt',
    'orange',
    'Una funzione non lineare applicata elemento per elemento.',
    'Y = f(X)',
  ],
  add: ['Somma', 'plus', 'orange', 'Somma due rami con la stessa forma. Utile per i residui.', 'Y = A + B'],
  mul: [
    'Moltiplicazione',
    'close',
    'orange',
    'Moltiplica elemento per elemento due tensori della stessa forma.',
    'Y = A ⊙ B',
  ],
  split: [
    'Dividi teste',
    'branch',
    'blue',
    'Separa la rappresentazione nelle sue teste.',
    '[T, D] → [H, T, D/H]',
  ],
  merge: [
    'Concatena teste',
    'layers',
    'blue',
    'Riunisce tutte le teste in un vettore per token.',
    '[H, T, d] → [T, H×d]',
  ],
  transpose: [
    'Trasponi',
    'layout',
    'violet',
    'Scambia le ultime due dimensioni di una proiezione Key.',
    'K → Kᵀ',
  ],
  matmul: [
    'Prodotto matriciale',
    'grid',
    'violet',
    'Calcola il prodotto Q per K trasposta oppure pesi di attenzione per V.',
    'Y = A @ B',
  ],
  scale: [
    'Scala',
    'sliders',
    'orange',
    'Ridimensiona il prodotto scalare usando la larghezza della testa.',
    'Y = S / √dₖ',
  ],
  mask: [
    'Maschera causale',
    'grid',
    'orange',
    'Impedisce ai token di guardare il futuro prima della Softmax.',
    'Mᵢⱼ = −∞ se j > i',
  ],
  softmax: [
    'Softmax',
    'norm',
    'teal',
    'Converte i punteggi mascherati in una distribuzione su ogni riga.',
    'pᵢ = exp(zᵢ) / Σ exp(zⱼ)',
  ],
  dropout: [
    'Dropout',
    'grid',
    'blue',
    'Durante il training azzera alcune attivazioni con probabilità p. In inferenza è inattivo.',
    'Y = dropout(X, p)',
  ],
  identity: ['Identità', 'arrow', 'blue', 'Mantiene invariato il tensore e può fungere da snodo.', 'Y = X'],
};
const labels = {
  layer: 'LayerNorm',
  rms: 'RMSNorm',
  silu: 'SiLU',
  gelu: 'GELU',
  relu: 'ReLU',
  swiglu: 'SwiGLU',
};
const act = { silu: 'SiLU', gelu: 'GELU', relu: 'ReLU', swiglu: 'SwiGLU' };
const fixed = ['embed', 'head'],
  binary = ['add', 'mul', 'matmul'],
  primitives = ['split', 'merge', 'transpose', 'matmul', 'mask', 'softmax', 'scale'];
const W = 264,
  H = 68,
  GAP = 40,
  STEP = W + 58;
const graph = () => S.p.graph,
  nodes = () => graph().nodes,
  byId = (id) => nodes().find((n) => n.id === id);
export function nodeName(n) {
  if (!n) return 'Nessun nodo';
  if (n.label) return n.label;
  if (n.type === 'block')
    return (
      'Blocco ' +
      (nodes()
        .filter((a) => a.type === 'block')
        .indexOf(n) +
        1)
    );
  if (n.type === 'norm') return labels[n.norm || 'layer'];
  return types[n.type]?.[0] || n.type;
}
const headCount = (n) => n.heads || 2;
const headLabel = (n) => (headCount(n) === (n.kv || headCount(n)) ? 'MHA' : n.kv === 1 ? 'MQA' : 'GQA');
function sub(n) {
  const d = graph().dim,
    t = n.type,
    h = headCount(n),
    info = S.details?.info?.nodes?.[n.id];
  if (n.off) return 'Escluso · bypass';
  if (t === 'embed') return (S.details?.vocab || 15) + ' token · ' + d + ' dimensioni';
  if (t === 'block')
    return (
      [
        n.noAttention ? '' : h - (n.mute?.length || 0) + ' teste',
        n.noMlp ? '' : 'MLP ×' + (n.ff || 2),
        n.residual === false ? '' : 'residui',
      ]
        .filter(Boolean)
        .join(' · ') || 'Identità'
    );
  if (t === 'attention') return headLabel(n) + ' · ' + h + ' teste Q · ' + (n.kv || h) + ' KV';
  if (t === 'mlp') return '×' + (n.ff || 2) + ' · ' + labels[n.act || 'silu'];
  if (t === 'activation') return labels[n.act || 'silu'];
  if (t === 'norm') return 'Normalizzazione · ' + (info?.dim || d) + 'D';
  if (t === 'head') return (info?.dim || d) + ' → ' + (S.details?.vocab || 15) + ' logit';
  return info ? info.shape.join(' × ') : types[t]?.[4] || t;
}
let shift = { x: 0, y: 0, z: 1 },
  port = null,
  history = [],
  future = [],
  resizeObserver = null,
  call = 0,
  fitWhen = true;
const snapshot = () => copy({ graph: graph(), positions: S.p.positions, selected: S.selected });
function record() {
  history.push(snapshot());
  if (history.length > 60) history.shift();
  future = [];
}
function restore(from, to) {
  if (!from.length) return;
  to.push(snapshot());
  const item = from.pop();
  S.p.graph = item.graph;
  S.p.positions = item.positions;
  S.selected = item.selected;
  update(false, true);
}
function layout() {
  const depths = {},
    visiting = new Set(),
    groups = {};
  function depth(n) {
    if (depths[n.id] != null) return depths[n.id];
    if (visiting.has(n.id)) return 0;
    visiting.add(n.id);
    const v = n.inputs.length ? 1 + Math.max(...n.inputs.map((id) => (byId(id) ? depth(byId(id)) : -1))) : 0;
    visiting.delete(n.id);
    depths[n.id] = v;
    return v;
  }
  for (const n of nodes()) (groups[depth(n)] ??= []).push(n);
  const pos = {};
  Object.entries(groups).forEach(([row, group]) =>
    group.forEach((n, i) => {
      pos[n.id] = { x: (i - (group.length - 1) / 2) * STEP, y: Number(row) * (H + GAP) };
    }),
  );
  S.p.positions = pos;
}
const pos = (n) => S.p.positions[n.id];
function applyTransform() {
  const c = $('#canvas');
  if (!c) return;
  $('#world').style.transform = `translate(${shift.x}px,${shift.y}px) scale(${shift.z})`;
  const tile = Math.max(13, 20 * shift.z);
  c.style.backgroundSize = tile + 'px ' + tile + 'px';
  c.style.backgroundPosition = `${shift.x}px ${shift.y}px`;
  $('#zoom-val').textContent = Math.round(shift.z * 100) + '%';
}
function fit() {
  const c = $('#canvas');
  if (!c || !c.clientWidth || !c.clientHeight) return;
  const ps = nodes().map(pos),
    loX = Math.min(...ps.map((p) => p.x)),
    loY = Math.min(...ps.map((p) => p.y));
  const w = Math.max(...ps.map((p) => p.x)) - loX + W,
    h = Math.max(...ps.map((p) => p.y)) - loY + H;
  const w0 = c.clientWidth,
    h0 = c.clientHeight;
  const pad = h0 > 540 ? 38 : 23;
  const z = Math.max(0.045, Math.min(1.12, (w0 - 48) / w, (h0 - pad * 2) / h));
  shift = { z, x: w0 / 2 - z * (loX + w / 2), y: h0 / 2 - z * (loY + h / 2) };
  fitWhen = true;
  applyTransform();
}
function focusNode(id, expanded = false) {
  const c = $('#canvas'),
    n = byId(id);
  if (!c || !n) return;
  const p = pos(n),
    z = expanded ? Math.max(0.65, Math.min(0.94, (c.clientWidth - 30) / (3 * STEP - 58))) : 1;
  const mid = expanded ? 0 : p.x;
  shift = {
    x: c.clientWidth / 2 - (mid + W / 2) * z,
    y: c.clientHeight * (expanded ? 0.26 : 0.5) - (p.y + H / 2) * z,
    z,
  };
  fitWhen = false;
  applyTransform();
}
function zoom(factor, cx, cy) {
  const c = $('#canvas'),
    x = cx ?? c.clientWidth / 2,
    y = cy ?? c.clientHeight / 2;
  const z = Math.max(0.045, Math.min(2, shift.z * factor));
  shift.x = x + ((shift.x - x) * z) / shift.z;
  shift.y = y + ((shift.y - y) * z) / shift.z;
  shift.z = z;
  fitWhen = false;
  applyTransform();
}
function drawEdges() {
  const svg = $('#wires');
  if (!svg) return;
  const out = [];
  for (const n of nodes()) {
    n.inputs.forEach((id, i) => {
      const src = byId(id);
      if (!src) return;
      const a = pos(src),
        b = pos(n);
      const x = a.x + W / 2,
        y = a.y + H,
        u = b.x + (W * (i + 1)) / (n.inputs.length + 1),
        v = b.y;
      const bend = Math.max(19, Math.abs(v - y) * 0.5);
      const sel = S.selected === n.id || S.selected === id;
      let d = `M${x} ${y} C${x} ${y + bend} ${u} ${v - bend} ${u} ${v}`;
      if (v - y > GAP + 2 && Math.abs(x - u) < W * 0.75) {
        const blockers = nodes().filter((b) => pos(b).y > y && pos(b).y < v - H);
        const detour = Math.min(x - W * 0.74, ...blockers.map((b) => pos(b).x - 31));
        d = `M${x} ${y} C${x} ${y + 32} ${detour} ${y + 8} ${detour} ${y + 52} L${detour} ${v - 48} C${detour} ${v - 8} ${u} ${v - 31} ${u} ${v}`;
      }
      out.push(`<path class="wire ${sel ? 'linked' : ''}" d="${d}"/>`);
    });
  }
  svg.innerHTML = out.join('');
}
function draw() {
  $('#nodes').innerHTML = nodes()
    .map((n) => {
      const { x, y } = pos(n),
        t = n.type,
        definition = types[t],
        id = esc(n.id);
      const sockets = n.inputs
        .map(
          (from, i) =>
            `<button class="socket in ${!from ? 'missing' : ''}" style="left:${(100 * (i + 1)) / (n.inputs.length + 1)}%" data-act="socket" data-id="${id}" data-i="${i}" title="Ingresso ${i + 1} di ${esc(nodeName(n))}" aria-label="Collega ingresso ${i + 1} di ${esc(nodeName(n))}"></button>`,
        )
        .join('');
      const plug =
        t === 'head'
          ? ''
          : `<button class="socket out ${port === n.id ? 'chosen' : ''}" data-act="socket" data-id="${id}" data-i="out" title="Uscita · avvia un collegamento" aria-label="Uscita di ${esc(nodeName(n))}"></button>`;
      const sw =
        fixed.includes(t) || primitives.includes(t)
          ? ''
          : `<input type="checkbox" role="switch" aria-label="Attiva ${esc(nodeName(n))}" data-bind="card.${id}" ${n.off ? '' : 'checked'}>`;
      return `<div class="node ${S.selected === n.id ? 'current' : ''} ${n.off ? 'off' : ''}" data-node="${id}" style="left:${x}px;top:${y}px">
      ${sockets}${plug}<button class="node-select" data-act="pick" data-id="${id}" aria-pressed="${S.selected === n.id}">
      <span class="node-glyph ${definition[2]}">${icon(definition[1], 20)}</span>
      <span class="node-name"><b>${esc(nodeName(n))} ${n.freeze ? icon('lock', 12) : ''}</b><small>${esc(sub(n))}</small></span></button>${sw}</div>`;
    })
    .join('');
  $('#canvas').classList.toggle('connecting', !!port);
  $('#wiring').hidden = !port;
  $('#undo').disabled = !history.length;
  $('#redo').disabled = !future.length;
  drawEdges();
  applyTransform();
}
function canvasEvents() {
  const canvas = $('#canvas');
  let drag = null,
    rejectClick = false;
  canvas.addEventListener('pointerdown', (e) => {
    if (e.button !== 0 || e.target.closest('.socket,input,.canvas-hint')) return;
    const el = e.target.closest('.node'),
      item = el ? byId(el.dataset.node) : null;
    const start = item ? pos(item) : shift;
    drag = { el, item, x: start.x, y: start.y, px: e.clientX, py: e.clientY, id: e.pointerId, moved: false };
    rejectClick = false;
  });
  canvas.addEventListener('pointermove', (e) => {
    if (!drag || drag.id !== e.pointerId) return;
    const dx = e.clientX - drag.px,
      dy = e.clientY - drag.py;
    if (!drag.moved && Math.hypot(dx, dy) < 4) return;
    if (!drag.moved) {
      if (drag.item) record();
      drag.moved = true;
      canvas.setPointerCapture(e.pointerId);
      canvas.classList.add('moving');
      fitWhen = false;
    }
    if (drag.el) {
      const p = pos(drag.item);
      p.x = drag.x + dx / shift.z;
      p.y = drag.y + dy / shift.z;
      drag.el.style.left = p.x + 'px';
      drag.el.style.top = p.y + 'px';
      drawEdges();
    } else {
      shift.x = drag.x + dx;
      shift.y = drag.y + dy;
      applyTransform();
    }
  });
  function finish() {
    if (!drag) return;
    if (drag.moved) {
      rejectClick = true;
      if (drag.item) {
        dirty();
        $('#undo').disabled = false;
        $('#redo').disabled = true;
      }
    } else if (!drag.item && port) {
      port = null;
      draw();
    }
    drag = null;
    canvas.classList.remove('moving');
  }
  canvas.onpointerup = canvas.onpointercancel = finish;
  canvas.addEventListener(
    'click',
    (e) => {
      if (rejectClick) {
        e.stopPropagation();
        rejectClick = false;
      }
    },
    true,
  );
  canvas.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault();
      if (e.ctrlKey || e.metaKey) {
        const r = canvas.getBoundingClientRect();
        zoom(Math.exp(-e.deltaY * 0.012), e.clientX - r.left, e.clientY - r.top);
      } else {
        shift.x -= e.deltaX;
        shift.y -= e.deltaY;
        fitWhen = false;
        applyTransform();
      }
    },
    { passive: false },
  );
  canvas.ondragover = (e) => {
    if (e.dataTransfer.types.includes('application/x-tl')) e.preventDefault();
  };
  canvas.ondrop = (e) => {
    e.preventDefault();
    const kind = e.dataTransfer.getData('application/x-tl');
    if (!types[kind]) return;
    const r = canvas.getBoundingClientRect();
    insert(kind, 'free', {
      x: (e.clientX - r.left - shift.x) / shift.z - W / 2,
      y: (e.clientY - r.top - shift.y) / shift.z - H / 2,
    });
  };
  resizeObserver?.disconnect();
  resizeObserver = new ResizeObserver(() => {
    if (fitWhen) fit();
  });
  resizeObserver.observe(canvas);
}
function select(id, tab = 'node') {
  S.selected = id;
  S.graphTab = tab;
  draw();
  inspector();
  if (shift.z < 0.55) focusNode(id);
}
function update(reflow = false, refit = false) {
  port = null;
  S.details = {};
  call++;
  dirty();
  if (reflow || nodes().some((n) => !pos(n))) layout();
  draw();
  inspector();
  if (reflow || refit) fit();
  $('#valid').innerHTML = 'Verifica…';
  $('#valid').className = 'valid';
  previewSoon();
}
async function preview() {
  const ticket = ++call,
    epoch = S.epoch;
  if (S.page !== 'graph') return;
  const p = req();
  const ok = () => ticket === call && epoch === S.epoch;
  const result = $('#quick-result');
  let check;
  try {
    check = await api('build', p);
  } catch (e) {
    if (!ok()) return;
    $('#valid').innerHTML = icon('warn', 15) + '<span>Grafo incompleto</span>';
    $('#valid').className = 'valid bad';
    result.innerHTML = help(e.message, 'error');
    return;
  }
  if (!ok()) return;
  S.details = check;
  $('#valid').innerHTML = icon('check', 15) + `<span>${fmt(check.info.params)} parametri</span>`;
  $('#valid').className = 'valid good';
  for (const el of $$('.node-name small')) el.textContent = sub(byId(el.closest('.node').dataset.node));
  const fact = $('#node-fact');
  if (fact) fact.innerHTML = nodeFact(byId(S.selected));
  try {
    const r = await api('infer', p);
    if (!ok()) return;
    S.details = r;
    const first = r.top[0];
    result.innerHTML = `<div class="quick-word"><strong>${esc(visible(first.token))}</strong><b>${pct(first.prob)}</b></div>
      <div class="track"><i style="width:${first.prob * 100}%"></i></div>
      ${r.match.fresh.length ? '<small class="warn-text">Pesi iniziali · ' + fmt(r.info.params - r.match.loaded) + ' parametri da allenare.</small>' : r.truncated ? '<small>Usati gli ultimi ' + r.ids.length + ' token.</small>' : ''}`;
  } catch (e) {
    if (ok()) result.innerHTML = help(e.message, 'amber');
  }
}
const previewSoon = debounce(preview, 150);
function nodeFact(n) {
  const v = S.details.info?.nodes?.[n.id];
  return v ? `<span>${esc(v.shape.join(' × '))}</span><i>·</i><span>${fmt(v.params)} parametri</span>` : '';
}
function inspector() {
  const n = byId(S.selected) || nodes()[0],
    t = n.type,
    id = esc(n.id),
    g = graph();
  S.selected = n.id;
  const isNode = S.graphTab === 'node',
    hasAttn = ['block', 'attention'].includes(t),
    hasMLP = ['block', 'mlp'].includes(t);
  const fields = [];
  if (hasAttn || t === 'split') {
    const h = headCount(n);
    fields.push(num('Teste Q', 'node.heads', h, 1, 32));
    if (hasAttn)
      fields.push(
        sel(
          'Teste KV',
          'node.kv',
          n.kv || h,
          Array.from({ length: h }, (_, i) => i + 1)
            .filter((x) => h % x === 0)
            .map((x) => [x, x + ' · ' + (x === h ? 'MHA' : x === 1 ? 'MQA' : 'GQA')]),
          'data-num',
        ),
      );
  }
  if (hasMLP || t === 'activation')
    fields.push(
      sel(
        'Attivazione',
        'node.act',
        n.act || 'silu',
        hasMLP ? act : { silu: 'SiLU', gelu: 'GELU', relu: 'ReLU' },
      ),
    );
  if (hasMLP) fields.push(num('Espansione MLP', 'node.ff', n.ff || 2, 1, 8));
  if (t === 'norm' || t === 'block')
    fields.push(sel('Norma', 'node.norm', n.norm || 'layer', { layer: 'LayerNorm', rms: 'RMSNorm' }));
  if (t === 'linear') fields.push(num('Uscita (0 = uguale)', 'node.width', n.width || 0, 0, 1024));
  const wired = n.inputs
    .map((src, i) =>
      sel(n.inputs.length === 1 ? 'Ingresso' : 'Ingresso ' + (i + 1), 'link.' + i, src, [
        ['', 'Scollegato'],
        ...nodes()
          .filter((o) => o.id !== n.id && o.type !== 'head')
          .map((o) => [o.id, nodeName(o) + ' · ' + o.id]),
      ]),
    )
    .join('');
  const h = headCount(n);
  const heads = hasAttn
    ? `<div class="heads">${Array.from(
        { length: h },
        (_, j) => `<div class="head-line">
    ${toggle('Testa ' + (j + 1), 'mute.' + j, !n.mute?.includes(j), n.noAttention ? 'disabled' : '')}
    ${ib('lock-head', n.locked?.includes(j) ? 'lock' : 'unlock', n.locked?.includes(j) ? 'Sblocca i pesi della testa' : 'Congela i pesi della testa', `data-index="${j}" aria-pressed="${!!n.locked?.includes(j)}"`)}
    </div>`,
      ).join('')}</div>`
    : '';
  const controls =
    t === 'block'
      ? `<div class="head-line">${toggle('Rete MLP', 'node.noMlp', !n.noMlp)}</div>
    <div class="head-line">${toggle('Residui', 'node.residual', n.residual !== false)}</div>`
      : '';
  const glyph = types[t];
  const connections = `<div class="stack small-gap">${wired}${field('Etichetta', `<input data-bind="node.label" maxlength="40" placeholder="${esc(nodeName(n))}" value="${esc(n.label || '')}">`)}</div>`;
  const nodeForm = `<div class="node-intro">
    <span class="node-glyph ${glyph[2]}">${icon(glyph[1], 20)}</span><div class="grow"><h2>${esc(nodeName(n))}</h2><div id="node-fact">${nodeFact(n)}</div></div>
    ${ib('node-help', 'info', 'Cosa fa questo modulo?')}
    </div>
    ${n.off ? help('Nodo escluso dal calcolo. Riattivalo nel grafo.', 'amber') : ''}
    ${hasAttn ? '<div class="subhead"><b>Attenzione</b>' + badge(headLabel(n)) + '</div>' : ''}
    ${heads}${controls}
    ${hasAttn ? btn('expand', 'branch', 'Espandi ' + (t === 'block' ? 'blocco' : 'attenzione'), 'wide tinted') : ''}
    ${!hasAttn && glyph[3] ? '<p class="sub">' + esc(glyph[3]) + '</p>' : ''}
    ${fields.length ? `<details class="ins-detail" ${hasAttn ? '' : 'open'}><summary>Parametri</summary><div class="fields">${fields.join('')}</div>${t === 'block' ? toggle('Attenzione', 'node.noAttention', !n.noAttention) : ''}</details>` : ''}
    <details class="ins-detail" ${!fixed.includes(t) && !hasAttn ? 'open' : ''}><summary>Collegamenti e nome</summary>${connections}</details>
    ${fixed.includes(t) ? '' : btn('module-dialog', 'layers', 'Salva come modulo', 'wide quiet sm')}
    <div class="node-actions">${btn('freeze', n.freeze ? 'lock' : 'unlock', n.freeze ? 'Congelato' : 'Congela', 'sm ' + (n.freeze ? 'tinted' : 'quiet'), `title="Congela i pesi in training"`)}
    <div class="grow"></div>${fixed.includes(t) ? '' : ib('duplicate', 'copy', 'Duplica nodo') + ib('remove', 'trash', 'Rimuovi nodo', '', 'danger')}</div>`;
  const netForm = `<div class="stack">
    <h2>Rete</h2>
    ${field('Pesi di partenza', `<button class="base-select" data-act="projects">${icon('cpu', 16)}<span>${esc(baseName())}</span>${icon('down', 14)}</button>`)}
    <div class="fields">${num('Dimensione', 'net.dim', g.dim, 2, 1024)}${num('Contesto', 'net.context', g.context, 2, 1024)}</div>
    ${sel('Posizione', 'net.position', g.position, { learned: 'Appresa', sin: 'Sinusoidale', rope: 'RoPE', none: 'Nessuna' })}
    <div class="fields">${num('Dropout', 'net.dropout', g.dropout, 0, 0.9, 0.01)}${num('Seed iniziale', 'net.seed', S.p.seed, 0, 2147483647)}</div>
    ${help('T è la lunghezza della sequenza. Se cambi dimensioni, i pesi incompatibili vengono inizializzati di nuovo.')}
    ${btn('nav', 'train', 'Configura training', 'primary', 'data-page="training"')}
    </div>`;
  $('#inspector').innerHTML =
    `<div class="segment ins-tab"><button class="${isNode ? 'on' : ''}" data-act="node-tab">${icon('sliders', 14)} Nodo</button><button class="${!isNode ? 'on' : ''}" data-act="net-tab">${icon('graph', 14)} Rete</button></div><div class="ins-scroll">${isNode ? nodeForm : netForm}</div>`;
}

function stage() {
  port = null;
  if (!byId(S.selected)) S.selected = nodes()[0].id;
  if (!S.p.positions || nodes().some((n) => !pos(n))) layout();
  $('#workspace').innerHTML = `<div class="builder"><div class="board">
    <div class="tools">
      ${btn('palette', 'plus', 'Aggiungi', 'primary', 'aria-expanded="false" id="add-btn"')}
      <div class="toolset">${ib('undo', 'undo', 'Annulla (⌘ Z)', 'id="undo"')}${ib('redo', 'redo', 'Ripeti (⌘ ⇧ Z)', 'id="redo"')}</div>
      ${ib('layout', 'layout', 'Riordina il grafo')}
      <div class="grow"></div>
      ${btn('code', 'code', 'Python', 'sm', 'title="Mostra il codice PyTorch"')}
    </div>
    <div id="canvas">
      <div id="world"><svg id="wires" width="1" height="1" aria-hidden="true"></svg><div id="nodes"></div></div>
      <button class="canvas-hint" hidden id="wiring" data-act="cancel-wire">Seleziona un ingresso ${icon('close', 15)}</button>
    </div>
    <div class="canvas-foot"><div id="valid" class="valid">Verifica…</div>
      <div class="zoom">${ib('zoom-out', 'minus', 'Riduci')}<button id="zoom-val" data-act="zoom-one" title="Zoom al 100%">100%</button>${ib('zoom-in', 'plus', 'Ingrandisci')}${ib('focus-node', 'eye', 'Centra il nodo attivo')}${ib('fit', 'fit', 'Adatta alla vista')}</div>
    </div>
    <div id="palette" hidden></div>
    </div>
    <aside class="right-rail"><div id="inspector"></div>
    <section id="quick"><div class="between"><h3>Prossimo token</h3>${btn('nav', 'diag', 'Dettagli', 'quiet sm', 'data-page="inference"')}</div>
      <div class="quick-field"><input id="q-prompt" list="capital-prompts" aria-label="Prompt" value="${esc(S.p.prompt)}" maxlength="8192" spellcheck="false"><button type="button" data-act="preview" title="Calcola" aria-label="Calcola">${icon('arrow', 16)}</button></div>
      <datalist id="capital-prompts">${S.env.prompts.map((p) => `<option value="${esc(p)}"></option>`).join('')}</datalist>
      <div id="quick-result" aria-live="polite"></div>
    </section>
    </aside></div>`;
  $('#q-prompt').oninput = (e) => {
    S.p.prompt = e.target.value;
    call++;
    dirty();
    previewSoon();
  };
  $('#q-prompt').onkeydown = (e) => {
    if (e.key === 'Enter') preview();
  };
  draw();
  canvasEvents();
  inspector();
  fit();
  preview();
}
function showPalette() {
  const panel = $('#palette');
  panel.hidden = !panel.hidden;
  $('#add-btn').setAttribute('aria-expanded', String(!panel.hidden));
  if (panel.hidden) return;
  const entries = (list) =>
    list
      .map(
        (k) =>
          `<button class="palette-entry" data-act="insert" data-kind="${k}" draggable="true"><span class="node-glyph ${types[k][2]}">${icon(types[k][1], 16)}</span><span>${types[k][0]}</span>${icon('plus', 14)}</button>`,
      )
      .join('');
  panel.innerHTML = `<div class="pal-top"><div class="between"><h3>Moduli</h3>${ib('palette', 'close', 'Chiudi')}</div>
      <select id="insert-mode" aria-label="Modalità di inserimento"><option value="after">Inserisci in serie</option><option value="branch">Crea un ramo</option><option value="free">Lascia scollegato</option></select>
      <small>${esc(nodeName(byId(S.selected)))} · trascina per posizionare un nodo libero</small></div>
    <div class="pal-list">
    ${S.p.modules?.length ? '<div class="eyebrow">I miei moduli</div>' + S.p.modules.map((m, i) => `<button class="palette-entry" data-act="insert-module" data-index="${i}"><span class="node-glyph teal">${icon('layers', 16)}</span><span>${esc(m.name)} · ${m.nodes.length}</span>${icon('plus', 14)}</button>`).join('') : ''}
    <div class="eyebrow">Rete</div>${entries(['block', 'attention', 'mlp', 'norm', 'linear', 'activation', 'dropout'])}
    <div class="eyebrow">Operazioni</div>${entries(['add', 'mul', 'matmul', 'split', 'transpose', 'scale', 'mask', 'softmax', 'merge', 'identity'])}</div>`;
  $$('.palette-entry[data-kind]').forEach(
    (b) =>
      (b.ondragstart = (e) => {
        e.dataTransfer.setData('application/x-tl', b.dataset.kind);
        e.dataTransfer.effectAllowed = 'copy';
      }),
  );
}
function insert(kind, mode = 'after', point = null, duplicate = false) {
  if (nodes().length >= 128) return alertUser('Limite di 128 nodi raggiunto.', 'error');
  record();
  const active = byId(S.selected);
  let id = kind + 1,
    k = 1;
  while (byId(id)) id = kind + ++k;
  const anchor = active.type === 'head' ? byId(active.inputs[0]) || nodes()[0] : active;
  const node = duplicate
    ? {
        ...copy(active),
        id,
        origin: active.origin || active.id,
        aliases: [active.id, ...(active.aliases || [])].slice(0, 8),
      }
    : { id, type: kind };
  const from = mode === 'free' ? '' : anchor.id;
  node.inputs = binary.includes(kind) ? [from, mode === 'after' ? anchor.inputs[0] || '' : ''] : [from];
  if (['block', 'attention', 'split'].includes(kind) && !duplicate) {
    node.heads = graph().dim % 2 === 0 ? 2 : 1;
    node.kv = node.heads;
  }
  if (mode === 'after') {
    for (const n of nodes()) {
      if (active.type !== 'head' || active === n) n.inputs = n.inputs.map((j) => (j === anchor.id ? id : j));
    }
  }
  nodes().splice(nodes().indexOf(anchor) + 1, 0, node);
  S.selected = id;
  S.graphTab = 'node';
  const a = pos(anchor);
  S.p.positions[id] = point || { x: a.x + STEP, y: a.y + (mode === 'branch' ? 108 : 0) };
  if (!$('#palette').hidden) showPalette();
  update(mode === 'after', !point);
}
function remove() {
  const active = byId(S.selected);
  if (fixed.includes(active.type)) return;
  record();
  const next = active.inputs[0] || '';
  nodes().splice(nodes().indexOf(active), 1);
  nodes().forEach((n) => (n.inputs = n.inputs.map((id) => (id === active.id ? next : id))));
  delete S.p.positions[active.id];
  S.selected = next || nodes()[0].id;
  update(true);
}
function socket(b) {
  const id = b.dataset.id,
    i = b.dataset.i;
  if (i === 'out') {
    port = id === port ? null : id;
    draw();
    return;
  }
  if (!port) {
    select(id);
    const f = $('[data-bind="link.' + i + '"]');
    if (f) {
      f.closest('details').open = true;
      f.focus();
    }
    return;
  }
  if (port === id) return alertUser('Scegli due nodi diversi.', 'error');
  record();
  byId(id).inputs[Number(i)] = port;
  S.selected = id;
  update();
}
async function expand() {
  const ticket = S.epoch,
    old = S.selected;
  const result = await api('expand', { ...req(), id: old });
  if (ticket !== S.epoch) return;
  record();
  const ids = new Set(nodes().map((n) => n.id));
  S.p.graph = result.graph;
  const added = nodes().filter((n) => !ids.has(n.id));
  S.selected = (added.find((n) => n.type === 'attention') || added[0]).id;
  update(true);
  if (shift.z < 0.66) focusNode(S.selected, true);
  alertUser('Espansi ' + added.length + ' nodi con i pesi originali.');
}
function listToggle(n, field, i, on) {
  const set = new Set(n[field] || []);
  if (on) set.add(i);
  else set.delete(i);
  n[field] = [...set];
}
async function code() {
  const { code } = await api('code', req());
  modal(
    'Forward · PyTorch',
    `<p>Questo è il file model.py generato dal grafo. L’esportazione include anche il motore dei moduli, i pesi e il tokenizer.</p><pre class="python">${esc(code)}</pre>`,
    btn('download-model', 'download', 'Esporta modello', 'primary'),
    true,
  );
}
function nodeHelp() {
  const n = byId(S.selected),
    d = types[n.type];
  const formula = n.type === 'norm' && n.norm === 'rms' ? 'X / √(media(X²) + ε)' : d[4];
  modal(
    nodeName(n),
    `<div class="stack"><p>${esc(d[3])}</p><pre class="python">${esc(formula)}</pre>
    <div class="small">${nodeFact(n)}</div>${n.type === 'block' || n.type === 'attention' ? help('Spegnere una testa azzera il suo contributo dopo il prodotto A × V. Il lucchetto congela le proiezioni Q e O e le K/V associate, anche quando sono condivise.') : ''}</div>`,
    btn('node-tensors', 'grid', 'Ispeziona tensori', 'primary'),
  );
}
Object.assign(changes, {
  node: (bind, v) => {
    const k = bind.split('.')[1],
      n = byId(S.selected);
    record();
    if (k === 'heads') {
      n.heads = v;
      n.kv = v;
      n.locked = [];
      n.mute = [];
    } else if (k === 'noMlp' || k === 'noAttention') n[k] = !v;
    else n[k] = v;
    update();
    if (['heads', 'kv', 'ff', 'act', 'norm', 'noAttention'].includes(k)) $('.ins-detail').open = true;
  },
  card: (bind, v) => {
    record();
    byId(bind.split('.')[1]).off = !v;
    update();
  },
  net: (bind, v) => {
    record();
    const k = bind.split('.')[1];
    if (k === 'seed') S.p.seed = v;
    else graph()[k] = v;
    if (k === 'context') delete S.p.trainContext;
    update();
  },
  link: (bind, v) => {
    record();
    byId(S.selected).inputs[Number(bind.split('.')[1])] = v;
    update();
  },
  mute: (bind, v) => {
    record();
    listToggle(byId(S.selected), 'mute', Number(bind.split('.')[1]), !v);
    update();
  },
});
Object.assign(actions, {
  pick: (b) => select(b.dataset.id),
  'node-tab': () => select(S.selected),
  'net-tab': () => select(S.selected, 'net'),
  expand,
  remove,
  code,
  socket,
  'cancel-wire': () => {
    port = null;
    draw();
  },
  palette: showPalette,
  duplicate: () => insert(byId(S.selected).type, 'after', null, true),
  insert: (b) => insert(b.dataset.kind, $('#insert-mode').value),
  'lock-head': (b) => {
    const n = byId(S.selected),
      i = +b.dataset.index;
    record();
    listToggle(n, 'locked', i, !n.locked?.includes(i));
    update();
  },
  freeze: () => {
    record();
    const n = byId(S.selected);
    n.freeze = !n.freeze;
    update();
  },
  'node-help': nodeHelp,
  'node-tensors': () => {
    S.inspectNode = S.selected;
    go('tensors');
  },
  undo: () => restore(history, future),
  redo: () => restore(future, history),
  'clear-history': () => {
    history = [];
    future = [];
    fitWhen = true;
    port = null;
  },
  preview,
  fit,
  'focus-node': () => focusNode(S.selected),
  layout: () => {
    record();
    layout();
    dirty();
    draw();
    fit();
  },
  'zoom-in': () => zoom(1.2),
  'zoom-out': () => zoom(1 / 1.2),
  'zoom-one': () => zoom(1 / shift.z),
});
pages.graph = stage;

// Un modulo del progetto conserva un sottografo con un ingresso esterno e un'uscita.
// L'inserimento crea nodi veri e indipendenti, così ogni componente resta ispezionabile.
function collectModule(start, end) {
  const chosen = new Set(),
    visiting = new Set();
  function visit(id) {
    if (id === start || chosen.has(id)) return;
    const n = byId(id);
    if (!n || fixed.includes(n.type) || visiting.has(id))
      throw Error('Scegli un unico ingresso comune a tutti i rami del modulo.');
    visiting.add(id);
    n.inputs.forEach(visit);
    visiting.delete(id);
    chosen.add(id);
  }
  visit(end);
  if (!chosen.size) throw Error('Scegli almeno un nodo da includere.');
  return [...chosen].map((id) => copy(byId(id)));
}
function moduleDialog() {
  if (!S.details.info) throw Error('Completa i collegamenti del grafo prima di creare il modulo.');
  const end = byId(S.selected);
  if (fixed.includes(end.type)) throw Error('Seleziona l’ultimo nodo del modulo, prima di LM Head.');
  const idx = S.details.info.order.indexOf(end.id);
  const candidates = S.details.info.order
    .slice(0, idx)
    .reverse()
    .filter((id) => {
      try {
        collectModule(id, end.id);
        return true;
      } catch {
        return false;
      }
    });
  if (!candidates.length) throw Error('Non trovo un ingresso unico per questo sottografo.');
  modal(
    'Salva modulo nel progetto',
    `<div class="stack">
    ${field('Nome del modulo', '<input id="template-name" maxlength="50" value="Modulo ' + ((S.p.modules?.length || 0) + 1) + '">')}
    ${field(
      'Ingresso esterno · escluso',
      `<select id="template-start">${opts(
        candidates.map((id) => [id, nodeName(byId(id)) + ' · ' + id]),
        candidates[0],
      )}</select>`,
    )}
    <div><small>Uscita inclusa</small><h3>${esc(nodeName(end))} · ${esc(end.id)}</h3></div>
    <div id="template-preview" class="row tight"></div>
    ${help('La copia avrà pesi separati. Salva il progetto per ritrovare la libreria in Aggiungi.')}</div>`,
    btn('store-module', 'save', 'Salva modulo', 'primary'),
  );
  const view = () => {
    $('#template-preview').innerHTML = collectModule($('#template-start').value, end.id)
      .map((n) => badge(nodeName(byId(n.id)), 'blue'))
      .join('');
  };
  $('#template-start').onchange = view;
  view();
}
function storeModule() {
  const name = $('#template-name').value.trim(),
    start = $('#template-start').value,
    end = S.selected;
  if (!name) throw Error('Inserisci un nome.');
  const modules = (S.p.modules ??= []);
  if (modules.length >= 30) throw Error('Ogni progetto può contenere fino a 30 moduli.');
  modules.push({ name, start, end, nodes: collectModule(start, end) });
  dirty();
  close();
  alertUser('Modulo disponibile in Aggiungi.');
}
function insertModule(b) {
  const item = S.p.modules[+b.dataset.index];
  if (!item || !item.nodes.length || item.nodes.length + nodes().length > 128)
    throw Error('Il grafo può avere al massimo 128 nodi.');
  const current = byId(S.selected),
    anchor = current.type === 'head' ? byId(current.inputs[0]) : current;
  if (!anchor) throw Error('Collega prima l’uscita.');
  const mode = $('#insert-mode').value;
  const mapping = new Map([[item.start, mode === 'free' ? '' : anchor.id]]);
  const used = new Set(nodes().map((n) => n.id));
  let cnt = 1;
  for (const n of item.nodes) {
    let id;
    do {
      id = 'm' + cnt++ + '_' + n.type;
    } while (used.has(id));
    used.add(id);
    mapping.set(n.id, id);
  }
  const created = item.nodes.map((n) => ({
    ...copy(n),
    id: mapping.get(n.id),
    origin: n.origin || n.id,
    aliases: [n.id, ...(n.aliases || [])].slice(0, 8),
    inputs: n.inputs.map((id) => mapping.get(id) || ''),
  }));
  const end = mapping.get(item.end);
  if (!end) throw Error('Uscita del modulo mancante.');
  record();
  if (mode === 'after') {
    for (const n of nodes()) {
      if (current.type !== 'head' || current === n)
        n.inputs = n.inputs.map((j) => (j === anchor.id ? end : j));
    }
  }
  nodes().splice(nodes().indexOf(anchor) + 1, 0, ...created);
  S.selected = end;
  S.graphTab = 'node';
  showPalette();
  update(true);
  if (shift.z < 0.55) focusNode(end);
}
Object.assign(actions, {
  'module-dialog': moduleDialog,
  'store-module': storeModule,
  'insert-module': insertModule,
});
