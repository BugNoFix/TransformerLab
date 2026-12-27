import { $, api, badge, btn, esc, fmt, help, modal, visible } from './ui.js';

const decimal = (x, digits = 5) =>
  x !== 0 && Math.abs(x) < 10 ** -digits ? x.toExponential(3).replace('.', ',') : fmt(x, digits);

function derivation(d) {
  const attn = d.kind === 'attention';
  const [a, b] = d.names.map((w) => esc(visible(w)));
  const title = attn ? 'Calcolo di un peso di attenzione' : 'Calcolo di un token';
  const desc = attn
    ? `Quanto pesa la posizione ${d.at.at(-1) + 1} <b>${b}</b> per la posizione ${d.at.at(-2) + 1} <b>${a}</b>?`
    : `Qual è la probabilità di <b>«${b}»</b> dopo il prompt che termina con <b>«${a}»</b>?`;
  const terms = d.terms
    .map(
      ([x, w, p], i) =>
        `<tr><th>d${i + 1}</th><td>${decimal(x)}</td><td>${decimal(w)}</td><td class="${p < 0 ? 'negative' : 'positive'}">${decimal(p)}</td></tr>`,
    )
    .join('');
  const summary =
    d.size > d.terms.length
      ? `<tr><th colspan="3">Altri ${d.size - d.terms.length} prodotti</th><td>${decimal(d.rest)}</td></tr>`
      : '';
  const scale =
    attn && d.scale !== 1
      ? `<div class="math-line">${decimal(d.raw)} / √${d.size} = <b>${decimal(d.raw / d.scale)}</b></div>`
      : '';
  const score = d.masked ? '−∞' : decimal(d.score);
  const fraction = `<div class="math-line">exp(${score} − (${decimal(d.maximum)})) = <b>${decimal(d.numerator)}</b></div>
  <div class="math-line total">${decimal(d.numerator)} / ${decimal(d.denominator)} = <b>${decimal(d.probability * 100, 3)}%</b></div>`;
  const caption = attn ? `Q · testa ${d.head + 1} × K · testa ${d.kv + 1}` : 'Stato finale × pesi di uscita';
  const body = `<div class="stack math-steps">
    <div class="between"><p>${desc}</p>${badge(decimal(d.probability * 100, 3) + '%', 'good')}</div>
    <div><h3>1 · Prodotto scalare</h3><p class="small">${caption}. Moltiplica le componenti della stessa riga e somma i prodotti.</p></div>
    <div class="matrix-wrap"><table class="arithmetic"><thead><tr><th></th><th>${attn ? 'Query' : 'Stato'}</th><th>${attn ? 'Key' : 'Peso'}</th><th>Prodotto</th></tr></thead><tbody>
    ${terms}${summary}<tr><th colspan="3">${attn ? 'Somma' : 'Logit calcolato'}</th><td>${decimal(d.dot)}</td></tr></tbody></table></div>
    ${d.changed ? help('Hai forzato un valore in questo passaggio. La Softmax usa il punteggio modificato, dopo l’eventuale maschera.', 'amber') : ''}
    ${
      attn
        ? `<div><h3>2 · Scala e maschera</h3>
      <p class="small">${d.scale !== 1 ? 'Dividi per la radice del numero di componenti della testa.' : 'Questo grafo usa i punteggi senza ridimensionarli.'}</p>
      ${scale}
      <p class="small">${d.masked ? 'Posizione futura. La maschera sostituisce il punteggio con −∞ e il peso diventa zero.' : 'Posizione visibile. Il punteggio usato è ' + score + '.'}</p></div>`
        : ''
    }
    <div><h3>${attn ? '3' : '2'} · Softmax</h3>
      <p class="small">Per stabilità numerica, sottrai il massimo della riga prima di calcolare gli esponenziali. Al denominatore somma ${attn ? (d.valid === 1 ? 'il solo termine visibile' : 'quelli delle ' + fmt(d.valid) + ' posizioni visibili') : 'quelli dei ' + fmt(d.count) + ' token del vocabolario'}.</p>
      ${fraction}</div>
    <small>Valori arrotondati per la lettura. La rete usa i valori completi in FP32. ${attn ? 'Il peso è calcolato prima dell’interruttore della testa.' : 'La probabilità precede i filtri di generazione.'}</small>
  </div>`;
  modal(title, body, btn('close-dialog', 'check', 'Chiudi calcolo', 'primary'));
  $('#dialog').scrollTop = 0;
}

export async function explainCell(b, request) {
  const at = b.dataset.at.split(',').map(Number);
  const step = Number(b.dataset.step);
  b.disabled = true;
  try {
    const r = await api('infer', { ...request, generate: 0, step, explain: at });
    if (b.isConnected) derivation(r.detail);
  } finally {
    b.disabled = false;
  }
}
