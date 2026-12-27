import { S, $, esc, fmt, visible, sel, num, stat, help, badge, api, req, actions, changes } from './ui.js';
import { nodeName } from './builder.js';

let cfg = {},
  project,
  current,
  ticket = 0;
const show = (x) =>
  Math.abs(x) > 0 && Math.abs(x) < 1e-5 ? x.toExponential(2).replace('.', ',') : fmt(x, 6);
const percent = (x) => fmt(100 * x, 3) + '%';

function pager(k, total) {
  if (total <= 24) return '';
  const items = Array.from({ length: Math.ceil(total / 24) }, (_, j) => [
    j * 24,
    fmt(j * 24 + 1) + ' – ' + fmt(Math.min(total, (j + 1) * 24)),
  ]);
  return sel(k === 'row' ? 'Righe' : 'Colonne', 'grad.' + k, cfg[k], items, 'data-num');
}

function label(r, i) {
  return r.labels ? visible(r.labels[i]) : 'r' + (i + r.matrix.row + 1);
}

function cellDetails(i, j) {
  const r = current;
  const grad = r.matrix.values[i][j],
    original = r.original.values[i][j],
    updated = r.updated.values[i][j];
  const key = esc(label(r, i)) + ' · d' + (j + r.matrix.col + 1);
  $('#sgd-math').innerHTML = `<div class="between"><b>${key}</b><small>w′ = w − η × ∂L/∂w</small></div>
    <div class="math-line total">${show(original)} − ${String(r.lr).replace('.', ',')} × (${show(grad)}) ≈ <b>${show(updated)}</b></div>`;
  const active = $('.heatmap td.chosen');
  if (active) active.classList.remove('chosen');
  $('button[data-grad="' + i + '-' + j + '"]').parentElement.classList.add('chosen');
}

function display(r, root) {
  const m = r.matrix;
  let first = [0, 0],
    max = -1;
  const cells = m.values
    .map((row, i) => {
      const content = row
        .map((x, j) => {
          const opacity = 0.04 + (0.54 * Math.abs(x)) / (r.peak || 1);
          if (Math.abs(x) > max) {
            max = Math.abs(x);
            first = [i, j];
          }
          return `<td style="background:rgba(${x >= 0 ? '18,159,139' : '114,80,186'},${opacity})"><button data-act="grad-cell" data-grad="${i}-${j}" title="${esc(label(r, i))} · d${j + 1 + m.col} · ${x}">${fmt(x, 4)}</button></td>`;
        })
        .join('');
      return `<tr><th>${esc(label(r, i))}</th>${content}</tr>`;
    })
    .join('');
  const headers = m.values[0].map((_, j) => `<th>d${m.col + j + 1}</th>`).join('');
  const matrices = r.options.map((o) => [
    o.id,
    nodeName(S.p.graph.nodes.find((n) => n.id === o.node)) +
      ' · ' +
      o.name.replace('.weight', '') +
      ' · ' +
      o.shape.join(' × '),
  ]);
  const candidates = r.top.map((t) => [t.id, visible(t.token) + ' · ' + t.id]);
  if (!r.top.some((t) => t.id === r.target))
    candidates.unshift([r.target, visible(r.token) + ' · ' + r.target]);
  root.innerHTML = `<div class="stack">
    <section class="card">
      <div class="between"><h2>Un passo di discesa del gradiente</h2>${badge('Prova temporanea', 'blue')}</div>
      <p class="small">Scegli quale token vorresti dopo il prompt. Calcoliamo la loss su quel token e aggiorniamo una sola matrice con SGD. Ogni prova riparte dai pesi originali, con dropout disattivato.</p>
      <div class="fields three">
        ${sel('Token obiettivo', 'grad.target', r.target, candidates, 'data-num')}
        ${num('Oppure ID del token', 'grad.target', r.target, 0, r.vocab - 1)}
        ${num('Learning rate η', 'grad.lr', r.lr, 0.000001, 1, 'any')}
      </div>
      <div class="trace-controls">${sel('Matrice da aggiornare', 'grad.selected', r.selected, matrices)}${pager('row', m.rows)}${pager('col', m.cols)}</div>
      ${r.inactive ? help('La matrice è congelata o esclusa dal percorso attivo. L’aggiornamento è nullo.', 'amber') : ''}
      ${r.fresh ? help('Il nodo contiene parametri inizializzati dal seed.', 'amber') : ''}
      ${r.truncated || r.unknown ? help('Token esclusi a sinistra · ' + r.truncated + '   /   Token sconosciuti · ' + r.unknown, 'amber') : ''}
      <div class="stat-grid">${stat('Prob. iniziale', percent(r.before))}${stat('Dopo un passo', percent(r.after))}${stat('Loss iniziale', fmt(r.loss, 5))}${stat('Nuova loss', fmt(r.newLoss, 5))}</div>
      <small>Loss = −ln P(«${esc(visible(r.token))}» | prompt). La previsione si ricalcola con tutta la matrice aggiornata. Se la loss sale, prova a ridurre η.</small>
    </section>
    <section class="card">
      <div class="between"><h2>Gradiente dei pesi</h2>${badge('Norma L2 · ' + show(r.norm))}</div>
      <div id="sgd-math"></div>
      <div class="matrix-wrap"><table class="heatmap"><thead><tr><th>${m.rows} × ${m.cols}</th>${headers}</tr></thead><tbody>${cells}</tbody></table></div>
      <small>Tocca una cella per leggere l’aggiornamento. Un gradiente positivo (verde) riduce il peso, uno negativo (viola) lo aumenta. I numeri mostrati sono arrotondati.</small>
    </section>
  </div>`;
  cellDetails(...first);
}

export async function gradient() {
  const root = $('#trace');
  if (!root) return;
  if (project !== S.p) {
    cfg = { selected: null, target: null, row: null, col: 0, lr: 0.05 };
    project = S.p;
  }
  const id = ++ticket;
  try {
    const r = await api('gradient', { ...req(), ...cfg });
    if (id !== ticket || !root.isConnected) return;
    current = r;
    Object.assign(cfg, { selected: r.selected, target: r.target, row: r.matrix.row, col: r.matrix.col });
    display(r, root);
  } catch (e) {
    if (id === ticket && root.isConnected) root.innerHTML = help(e.message, 'error');
  }
}

changes.grad = (bind, v) => {
  const key = bind.split('.')[1];
  cfg[key] = v;
  if (['selected', 'target'].includes(key)) {
    cfg.row = null;
    cfg.col = 0;
  }
  return gradient();
};
actions['grad-cell'] = (b) => cellDetails(...b.dataset.grad.split('-').map(Number));
