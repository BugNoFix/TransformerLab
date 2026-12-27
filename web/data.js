import {
  S,
  $,
  $$,
  esc,
  visible,
  icon,
  btn,
  ib,
  badge,
  help,
  field,
  sel,
  num,
  toggle,
  stat,
  title,
  fmt,
  pct,
  bytes,
  api,
  refresh,
  dirty,
  total,
  sources,
  alertUser,
  loader,
  modal,
  close,
  actions,
  changes,
  pages,
  setPath,
  tokNames,
  baseName,
  debounce,
} from './ui.js';
let selected = null,
  uploadFile = null,
  tokId = '',
  txt = '',
  offset = 0,
  merge = 1,
  request = 0;
const dataset = (id) => S.env.datasets.find((d) => d.id === id);
const isSelected = (id) => S.p.data.sources.find((s) => s.id === id);
const dataSize = (n) => fmt(n) + ' record';
export function splitInfo() {
  const n = total(),
    d = S.p.data;
  const split = (x) => {
    const z = (n * x) / 100;
    return z % 1 === 0.5 ? 2 * Math.round(z / 2) : Math.round(z);
  };
  const val = split(d.validation),
    test = split(d.test);
  return [n - val - test, val, test];
}
function redrawIfNeeded(id) {
  const s = dataset(id),
    p = S.p;
  if (s.kind === 'preference') {
    p.training.method = 'dpo';
    p.tokenizer = { kind: 'model' };
    p.training.lr = 0.0005;
  } else {
    if (p.training.method === 'dpo') {
      p.training.method = 'scratch';
      p.training.lr = 0.01;
    }
    if (
      id !== 'capitali' &&
      p.base === 'demo' &&
      p.tokenizer.kind === 'model' &&
      ['scratch', 'curriculum'].includes(p.training.method)
    ) {
      p.tokenizer = { kind: 'word', size: 2048, sample: 50000 };
    }
  }
}
function useDataset(id, mix = false) {
  const p = S.p,
    d = dataset(id);
  selected = id;
  if (mix && sources()[0]?.kind !== d.kind)
    throw Error('Testo e coppie di preferenza richiedono training separati.');
  if (mix && isSelected(id)) {
    p.data.sources = p.data.sources.filter((s) => s.id !== id);
  } else {
    const left = S.env.maxRows - (mix ? total() : 0);
    if (left <= 0) throw Error('Riduci prima il numero di record in uso.');
    if (!mix) p.data.sources = [];
    p.data.sources.push({ id, take: Math.min(d.generated ? 10000 : d.rows, left) });
    redrawIfNeeded(id);
    if (!mix) {
      delete p.probe;
      const trainsFresh = ['scratch', 'curriculum'].includes(p.training.method);
      if (d.kind === 'text' && id !== 'capitali' && trainsFresh) {
        const words = d.sample[0].trim().split(' ');
        p.probe = d.generated
          ? 'Luca porta due tazze rosse'
          : id === 'animali'
            ? 'Ogni giorno il gatto'
            : words
                .slice(0, Math.max(1, Math.min(8, words.length - 1)))
                .join(' ')
                .slice(0, 180);
      }
      if (d.kind === 'preference' && !d.builtin) p.probe = d.sample[0].split('\t')[0];
      p.data.validation = d.rows >= 20 ? 10 : 0;
      p.data.test = d.rows >= 20 ? 10 : 0;
      if (id === 'capitali' && p.base === 'demo') p.tokenizer = { kind: 'model' };
      if (p.training.method === 'scratch') {
        if (
          d.generated &&
          p.base === 'demo' &&
          p.tokenizer.kind === 'word' &&
          p.graph.dim === 8 &&
          p.graph.context === 5
        ) {
          p.tokenizer = { kind: 'word', size: 128, sample: 50000 };
          Object.assign(p.training, {
            epochs: 1,
            batch: 512,
            lr: 0.003,
            smoothing: 0,
            weightDecay: 0.01,
            saveEvery: 5000,
          });
        } else if (d.rows > 10000) {
          p.training.epochs = 1;
          p.training.batch = 64;
          p.training.lr = 0.003;
        } else if (d.rows >= 100) {
          p.training.epochs = 10;
          p.training.batch = 32;
          p.training.lr = 0.005;
        }
      }
    }
  }
  dirty();
  dataPage();
}
function dataPage() {
  const d = S.p.data,
    n = total(),
    max = S.env.maxRows;
  if (!dataset(selected)) selected = d.sources[0]?.id || 'capitali';
  const ds = dataset(selected);
  const library = S.env.datasets
    .map((item) => {
      const chosen = !!isSelected(item.id);
      return `<div class="ds-line ${item.id === selected ? 'viewing' : ''}">
      <button class="ds-pick" data-act="preview-set" data-id="${item.id}">
        <span class="node-glyph ${item.kind === 'text' ? 'blue' : 'violet'}">${icon(item.kind === 'text' ? 'data' : 'branch')}</span>
        <span class="ds-meta"><b>${esc(item.name)}</b><small>${dataSize(item.rows)} · ${item.generated ? 'Su richiesta' : bytes(item.bytes) + (item.builtin ? ' · Esempio' : '')}</small></span>
      </button>
      ${chosen ? badge('In uso', 'good') : btn('use', '', 'Usa', 'sm', `data-id="${item.id}"`)}
      ${chosen && d.sources.length === 1 ? '' : ib('mix', chosen ? 'minus' : 'plus', chosen ? 'Togli dalla miscela' : 'Aggiungi alla miscela', `data-id="${item.id}"`)}
    </div>`;
    })
    .join('');
  const quotas = sources()
    .map((s, i) => {
      const limit = Math.min(s.rows, max - n + s.take);
      return `<div class="quota"><div class="between"><b>${esc(s.name)}</b><small>${pct(s.take / n)} del totale</small></div>
      <div class="row nowrap"><input type="range" min="1" max="${limit}" data-bind="take.${i}" value="${s.take}" aria-label="Quota ${esc(s.name)}"><input type="number" min="1" max="${limit}" step="1" data-bind="take.${i}" value="${s.take}" aria-label="Numero di record per ${esc(s.name)}"></div>
      <small>${fmt(s.take)} di ${fmt(s.rows)} disponibili</small>
      ${
        s.rows >= 10000
          ? `<div class="row quick-quotas">${[10000, 100000, 1000000, 10000000]
              .filter((q) => q <= limit)
              .map((q) =>
                btn(
                  'quota',
                  '',
                  fmt(q),
                  'sm ' + (q === s.take ? 'tinted' : ''),
                  `data-i="${i}" data-value="${q}"`,
                ),
              )
              .join('')}</div>`
          : ''
      }
      </div>`;
    })
    .join('');
  const [train, val, test] = splitInfo();
  const valid = train > 0 && d.validation + d.test < 100;
  $('#workspace').innerHTML = `<div class="page">
    ${title('Dataset', 'Scegli i testi e quante frasi leggere da ogni sorgente.', btn('import-data', 'upload', 'Importa dati', 'primary'))}
    <div class="cols">
      <div class="stack">
        <section class="card">
          <div class="card-head"><h2>Libreria locale</h2>${badge(S.env.datasets.length + ' dataset')}</div>
          <div class="library">${library}</div>
          <small>“Usa” sostituisce la selezione. Con + aggiungi una sorgente e ne scegli la quota.</small>
        </section>
        <section class="card">
          <div class="card-head"><h2>Anteprima</h2>${badge(ds.kind === 'text' ? 'Testo' : 'Preferenze', 'blue')}</div>
          <div class="ds-name">${esc(ds.name)}</div>
          <div class="preview-list">${ds.sample.map((s, i) => `<div><small>${i + 1}</small><span>${esc(s).replaceAll('\t', ' · ')}</span></div>`).join('')}</div>
          ${ds.generated ? help('Sette gruppi da dieci parole formano 10 milioni di combinazioni distinte. Le frasi sono sintetiche e vengono create sul Mac in fase di lettura. L’anteprima mostra il seed 42.') : ''}
          ${ds.duplicates ? help(fmt(ds.duplicates) + ' duplicati rimossi.') : ''}
          ${ds.truncated ? help('Importati soltanto i primi 10 milioni di record.', 'amber') : ''}
        </section>
      </div>
      <div class="stack">
        <section class="card">
          <div class="card-head"><h2>Frasi selezionate</h2>${badge('Max 10 milioni')}</div>
          <div class="dataset-total"><strong>${fmt(n)}</strong><span>/ ${fmt(max)}</span></div>
          ${quotas}
          <small>Testo UTF-8 equivalente ≈ ${bytes(sources().reduce((sum, s) => sum + (s.bytes * s.take) / s.rows, 0))}. ${sources().some((s) => s.generated) ? 'Le frasi sintetiche non occupano spazio come file di testo. ' : ''}La cache dei token occupa altro spazio durante il training.</small>
          <hr>
          <h3>Partizioni</h3>
          <div class="fields three">${num('Validazione %', 'split.validation', d.validation, 0, 90)}${num('Test %', 'split.test', d.test, 0, 90)}${num('Seed dati', 'split.seed', d.seed, 0, 2147483647)}</div>
          ${
            valid
              ? `<div class="split-bar" aria-label="Partizioni"><i style="width:${(100 * train) / n}%"></i><i style="width:${(100 * val) / n}%"></i><i style="width:${(100 * test) / n}%"></i></div>
            <div class="three-stat">${stat('Training', fmt(train))}${stat('Validazione', fmt(val))}${stat('Test', fmt(test))}</div>`
              : help('Riduci validazione o test per lasciare frasi al training.', 'error')
          }
          ${!val && !test && valid ? help('Tutti i record sono usati nel training. Per misurare la generalizzazione riserva esempi mai visti.') : ''}
          <small>Le partizioni dipendono dal seed, dalle sorgenti, dal loro ordine e dalle quote. Ogni epoca ripete i record di training.</small>
          <div class="row">${btn('nav', 'token', 'Tokenizer', 'grow', 'data-page="tokenizer"')}${btn('nav', 'arrow', 'Training', 'primary grow', 'data-page="training"')}</div>
        </section>
      </div>
    </div></div>`;
  $$('input[type=range]').forEach(
    (el) =>
      (el.oninput = () => {
        el.nextElementSibling.value = el.value;
      }),
  );
}
function importDialog() {
  uploadFile = null;
  modal(
    'Importa dati',
    `<div class="stack">
    <label id="dropzone" class="dropzone">${icon('upload', 24)}<b id="file-title">Scegli o trascina un file</b><small>TXT, CSV, JSON, JSONL · UTF-8 · fino a 8 GiB</small><input type="file" accept=".txt,.csv,.json,.jsonl" id="upload-file" hidden></label>
    ${field('Oppure scrivi una frase per riga', '<textarea id="paste-data" placeholder="La prima frase…"></textarea>')}
    <div class="fields">${field('Nome del dataset', '<input id="ds-name" maxlength="100" placeholder="Le mie frasi">')}${field('Colonna testo (facoltativa)', '<input id="ds-col" placeholder="text, frase, ...">')}</div>
    <label class="toggle">Rimuovi righe duplicate<input type="checkbox" id="dedup" role="switch"></label>
    <small>TXT usa un esempio per riga. CSV richiede l’intestazione. JSON richiede un array. Per DPO usa campi prompt, chosen e rejected. Il limite è di 10 milioni di record non vuoti.</small>
    <div id="import-status" role="status"></div></div>`,
    btn('do-import', 'upload', 'Importa e usa', 'primary'),
  );
  const choose = (file) => {
    if (!file) return;
    uploadFile = file;
    $('#file-title').textContent = file.name + ' · ' + bytes(file.size);
    $('#ds-name').value = file.name.replace(/\.[^.]+$/, '');
    $('#paste-data').value = '';
    $('#paste-data').disabled = true;
  };
  $('#upload-file').onchange = (e) => choose(e.target.files[0]);
  $('#dropzone').ondragover = (e) => e.preventDefault();
  $('#dropzone').ondrop = (e) => {
    e.preventDefault();
    choose(e.dataTransfer.files[0]);
  };
}
async function taskResult(id, el) {
  while (true) {
    const t = await api('task/' + id);
    if (t.status === 'done') return t.result;
    if (t.status === 'error') throw Error(t.error);
    if (el) el.innerHTML = loader(t.message);
    await new Promise((resolve) => setTimeout(resolve, 450));
  }
}
async function doImport(b) {
  const sel = $('#import-status');
  const file = uploadFile || new Blob([$('#paste-data').value], { type: 'text/plain' });
  const fmtFile = uploadFile ? uploadFile.name.split('.').at(-1).toLowerCase() : 'txt';
  const q = new URLSearchParams({
    fmt: fmtFile,
    column: $('#ds-col').value.trim(),
    dedup: $('#dedup').checked ? '1' : '0',
    name: $('#ds-name').value.trim() || 'Le mie frasi',
  });
  b.disabled = true;
  try {
    if (!file.size) throw Error('Scegli un file oppure inserisci qualche frase.');
    const task = await new Promise((resolve, reject) => {
      const x = new XMLHttpRequest();
      x.open('POST', '/api/upload?' + q);
      x.responseType = 'json';
      x.setRequestHeader('X-Transformer-Lab', '1');
      x.upload.onprogress = (e) => {
        if (e.lengthComputable) sel.innerHTML = loader('Copia locale · ' + pct(e.loaded / e.total));
      };
      x.onerror = () =>
        reject(Error('Importazione interrotta. Verifica dimensione e connessione al server locale.'));
      x.onload = () =>
        x.status === 200
          ? resolve(x.response.task)
          : reject(Error(x.response?.error || 'Importazione non riuscita.'));
      x.send(file);
    });
    const d = await taskResult(task, sel);
    await refresh();
    if (sel.isConnected && $('#dialog').open) {
      close();
      useDataset(d.id);
    }
    alertUser(
      fmt(d.rows) + ' record importati.' + (d.truncated ? ' Limite raggiunto, altri record esclusi.' : ''),
    );
  } catch (e) {
    sel.innerHTML = help(e.message, 'error');
  } finally {
    b.disabled = false;
  }
}
export function tokFields(cfg, prefix = 'tokenizer', full = false) {
  const choices = full
    ? { word: 'Parole', char: 'Caratteri', bpe: 'BPE Unicode' }
    : {
        model: 'Del modello corrente',
        word: 'Nuovo · Parole',
        char: 'Nuovo · Caratteri',
        bpe: 'Nuovo · BPE Unicode',
      };
  if (!full && S.env.tokenizers.length) choices.saved = 'Tokenizer salvato';
  let extra = '';
  if (cfg.kind === 'saved')
    extra = sel(
      'Vocabolario',
      prefix + '.id',
      cfg.id,
      S.env.tokenizers.map((t) => [t.id, t.name + ' · ' + t.size]),
    );
  else if (cfg.kind !== 'model')
    extra = `<div class="fields">${num('Limite vocabolario', prefix + '.size', cfg.size || 512, 8, cfg.kind === 'bpe' ? 4096 : 32768)}${num('Campione (frasi)', prefix + '.sample', cfg.sample || 50000, 1, 1000000)}</div>`;
  return sel('Tokenizer', prefix + '.kind', cfg.kind, choices) + extra;
}
let fitCfg = { kind: 'bpe', size: 256, sample: 50000 },
  activeProject = null;
function tokenizerPage() {
  if (activeProject !== S.p) {
    activeProject = S.p;
    tokId = '';
    txt = S.p.prompt;
    offset = 0;
    merge = 1;
  }
  if (!S.env.tokenizers.some((t) => t.id === tokId))
    tokId = S.p.tokenizer.kind === 'saved' ? S.p.tokenizer.id : '';
  if (!txt) txt = S.p.prompt;
  const choices = [['', baseName()], ...S.env.tokenizers.map((t) => [t.id, t.name + ' · ' + fmt(t.size)])];
  $('#workspace').innerHTML = `<div class="page">
    ${title('Tokenizer', 'Trasforma il testo in ID e osserva come si costruisce il vocabolario.', btn('nav', 'arrow', 'Training', 'primary', 'data-page="training"'))}
    <div class="cols wide-left">
      <div class="stack">
        <section class="card"><div class="card-head"><h2>Codifica e decodifica</h2><div id="tok-meta"></div></div>
          ${sel('Modello o tokenizer salvato', 'tokenLab.id', tokId, choices)}
          ${field('Testo di prova', `<textarea id="tok-prompt" maxlength="8192">${esc(txt)}</textarea>`)}
          <div id="tok-result"></div>
          <div class="between"><small>␣ indica uno spazio.</small>${btn('apply-tokenizer', 'check', 'Usa nel training', 'tinted')}</div>
        </section>
        <section class="card" id="merges" hidden></section>
      </div>
      <div class="stack">
        <section class="card"><div class="card-head"><h2>Addestra un tokenizer</h2>${badge(fmt(splitInfo()[0]) + ' frasi', 'good')}</div>
          ${tokFields(fitCfg, 'fit', true)}
          ${field('Nome facoltativo', '<input id="tok-name" maxlength="80" placeholder="Vocabolario italiano">')}
          <small>Solo il set di training. Limite di 8 milioni di caratteri. Il vocabolario include quattro token speciali.</small>
          <div class="row">${btn('nav', 'data', 'Dati', 'grow', 'data-page="data"')}${btn('train-tokenizer', 'play', 'Addestra', 'grow primary')}</div>
          <div id="tok-status" role="status" hidden></div>
        </section>
        <section class="card" id="vocabulary"></section>
      </div>
    </div></div>`;
  $('#tok-prompt').oninput = (e) => {
    txt = e.target.value;
    encodeSoon();
  };
  encode();
}
let tokenData = null;
const encodeSoon = debounce(encode, 160);
function renderMerges() {
  if (!$('#merges')) return;
  const merges = tokenData.merges,
    el = $('#merges');
  el.hidden = !merges.length;
  if (!merges.length) return;
  merge = Math.min(merge, merges.length);
  const m = merges[merge - 1];
  el.innerHTML = `<div class="between"><h2>Fusioni BPE</h2>${badge(merge + ' / ' + merges.length, 'good')}</div>
    <div class="merge-demo"><code>${esc(visible(m.a))}</code>+<code>${esc(visible(m.b))}</code>${icon('arrow', 16)}<code>${esc(visible(m.c))}</code></div>
    <div class="row nowrap">${ib('merge-prev', 'left', 'Fusione precedente', merge === 1 ? 'disabled' : '')}<input type="range" min="1" max="${merges.length}" value="${merge}" data-bind="tokenLab.merge" aria-label="Fusione">${ib('merge-next', 'right', 'Fusione successiva', merge === merges.length ? 'disabled' : '')}</div>
    <p class="small">${fmt(m.freq)} occorrenze della coppia al passo ${merge}. Il testo di prova è codificato con tutte le fusioni.</p>`;
}
async function encode() {
  const n = ++request;
  if (S.page !== 'tokenizer') return;
  try {
    let err = '';
    const ask = (t) => api('tokenize', { id: tokId, base: S.p.base, text: t, offset });
    const d = await ask(txt).catch(async (e) => {
      err = e.message;
      return ask('');
    });
    if (n !== request || S.page !== 'tokenizer') return;
    tokenData = d;
    $('#tok-meta').innerHTML = badge(tokNames[d.kind] + ' · ' + fmt(d.size), 'blue');
    $('#tok-result').innerHTML = err
      ? help(err, 'amber')
      : `<div class="stack"><div class="tokens">${d.tokens
          .slice(0, 200)
          .map(
            (t, i) =>
              `<div class="token c${i % 4}"><b>${esc(visible(t))}</b><small>${d.ids[i]}</small></div>`,
          )
          .join('')}</div>
      <small>${fmt(d.ids.length)} token${d.ids.length > 200 ? ' · mostrati i primi 200' : ''}${d.unknown ? ' · ' + d.unknown + ' sconosciuti' : ''}</small>
      <div class="output-text"><b>Testo ricostruito</b><div>${esc(d.decoded)}</div></div></div>`;
    $('#vocabulary').innerHTML =
      `<div class="between"><h2>Vocabolario</h2><small>${offset + 1}–${offset + d.vocab.length} di ${fmt(d.size)}</small></div>
      <div class="vocabulary">${d.vocab.map((v, i) => `<span><small>${offset + i}</small>${esc(visible(v))}</span>`).join('')}</div>
      <div class="between">${ib('vocab-prev', 'left', 'Token precedenti', !offset ? 'disabled' : '')}<small>${fmt(d.learned)} frasi di origine</small>${ib('vocab-next', 'right', 'Token successivi', offset + d.vocab.length >= d.size ? 'disabled' : '')}</div>`;
    renderMerges();
  } catch (e) {
    if (n === request && $('#tok-result')) $('#tok-result').innerHTML = help(e.message, 'error');
  }
}
async function trainTokenizer(b) {
  const el = $('#tok-status');
  el.hidden = false;
  b.disabled = true;
  try {
    const name = $('#tok-name').value || tokNames[fitCfg.kind] + ' · ' + sources()[0].name;
    const { task } = await api('fit', { name, tokenizer: fitCfg, data: S.p.data });
    const t = await taskResult(task, el);
    await refresh();
    tokId = t.id;
    offset = 0;
    merge = 1;
    if (S.page === 'tokenizer') tokenizerPage();
    alertUser('Tokenizer salvato · ' + fmt(t.size) + ' token.');
  } catch (e) {
    el.innerHTML = help(e.message, 'error');
  } finally {
    b.disabled = false;
  }
}
Object.assign(changes, {
  take: (bind, v, el) => {
    const src = S.p.data.sources[+bind.split('.')[1]];
    src.take = Math.min(+el.max, Math.max(1, v));
    dirty();
    dataPage();
  },
  split: (bind, v) => {
    setPath('data.' + bind.split('.')[1], v);
    dataPage();
  },
  tokenLab: (bind, v) => {
    if (bind === 'tokenLab.id') {
      tokId = v;
      offset = 0;
      merge = 1;
      encode();
    } else {
      merge = +v;
      renderMerges();
    }
  },
  fit: (bind, v) => {
    const k = bind.split('.')[1];
    fitCfg[k] = v;
    if (k === 'kind') {
      if (v === 'bpe') fitCfg.size = Math.min(fitCfg.size, 4096);
      tokenizerPage();
    }
  },
});
Object.assign(actions, {
  'preview-set': (b) => {
    selected = b.dataset.id;
    dataPage();
  },
  use: (b) => useDataset(b.dataset.id),
  quota: (b) => {
    S.p.data.sources[+b.dataset.i].take = +b.dataset.value;
    dirty();
    dataPage();
  },
  mix: (b) => useDataset(b.dataset.id, true),
  'import-data': importDialog,
  'do-import': doImport,
  'train-tokenizer': trainTokenizer,
  'vocab-prev': () => {
    offset = Math.max(0, offset - 120);
    encode();
  },
  'vocab-next': () => {
    offset += 120;
    encode();
  },
  'merge-prev': () => {
    merge--;
    renderMerges();
  },
  'merge-next': () => {
    merge++;
    renderMerges();
  },
  'apply-tokenizer': () => {
    if (!['scratch', 'curriculum'].includes(S.p.training.method) && tokId)
      throw Error('Un nuovo vocabolario richiede training da zero o curriculum.');
    S.p.tokenizer = tokId ? { kind: 'saved', id: tokId } : { kind: 'model' };
    dirty();
    alertUser('Tokenizer scelto per il prossimo training.');
  },
});
pages.data = dataPage;
pages.tokenizer = tokenizerPage;
