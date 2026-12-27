import {
  S,
  $,
  esc,
  copy,
  icon,
  btn,
  ib,
  help,
  field,
  api,
  refresh,
  modal,
  close,
  download,
  downloadJSON,
  alertUser,
  withErrors,
  dirty,
  remember,
  loadProject,
  hook,
  actions,
  nav,
  standard,
  go,
  render,
  baseName,
  req,
} from './ui.js';
import './builder.js';
import './data.js';
import './training.js';
import './inspect.js';

function chrome() {
  const items = Object.entries(nav)
    .map(
      ([key, [ico, label]], i) =>
        `${i === 4 ? '<div class="nav-caption">Analisi</div>' : ''}<a href="#${key}" class="nav-item ${key === S.page ? 'active' : ''}" aria-label="${label}" title="${label}">${icon(ico, 18)}<span>${label}</span>${key === 'training' ? '<b id="job-indicator" hidden></b>' : ''}</a>`,
    )
    .join('');
  $('#sidebar').innerHTML =
    `<div class="brand"><img src="/mark.svg" width="31" height="31" alt=""><span>Transformer<span> Lab</span></span></div>
    <nav><div class="nav-caption">Laboratorio</div>${items}</nav>
    <div class="nav-foot">
      <button class="nav-item" data-act="projects" title="Progetti">${icon('folder')}<span>Progetti</span></button>
      <button class="nav-item" data-act="guide" title="Guida rapida">${icon('book')}<span>Guida rapida</span></button>
      <div class="local" title="PyTorch ${esc(S.env.torch)} · ${esc(S.env.devices.join(', '))}"><i></i><div>Motore locale<div>PyTorch ${esc(S.env.torch.split('+')[0])} · ${esc(S.env.devices.join(' / ').toUpperCase())}</div></div></div>
    </div>`;
  $('#top').innerHTML =
    `${ib('open-menu', 'menu', 'Menu', '', 'menu-btn')}<div class="crumb"><button data-act="projects" title="Apri o crea progetto" class="project-name">${icon('folder', 18)}<span>${esc(S.p.name)}</span>${icon('down', 14)}</button><i>/</i><span>${nav[S.page][1]}</span></div>
    <div class="top-actions">${btn('save', 'save', 'Salva', 'quiet', 'title="Salva progetto (⌘ S)"')}<i id="save-dot" ${S.dirty ? '' : 'hidden'}></i>${btn('export', 'download', 'Esporta', 'ink', 'aria-label="Esporta"')}</div>`;
  actions.indicator();
}
function indicator() {
  const el = $('#job-indicator');
  if (el)
    el.hidden = !S.env.runs.some((x) => ['preparing', 'running', 'paused', 'queued'].includes(x.status));
}
function projectRow(i, name, desc, action, ico = 'folder') {
  return `<button class="list-option" data-act="${action}" data-id="${esc(i)}">${icon(ico, 19)}<span><b>${esc(name)}</b><small>${esc(desc)}</small></span>${icon('right', 15)}</button>`;
}
async function projects() {
  await refresh();
  const saved = S.env.projects
    .map((p) => projectRow(p.id, p.name, new Date(p.time * 1000).toLocaleString('it-IT'), 'load-project'))
    .join('');
  const runs = S.env.runs
    .filter((r) => r.available)
    .map((r) => projectRow(r.id, r.name, 'Aggiornamento ' + (r.checkpoint || 0), 'load-model', 'cpu'))
    .join('');
  modal(
    'Progetti e modelli',
    `<div class="stack small-gap">
    ${S.dirty ? help('Le modifiche non salvate andranno perse aprendo un altro progetto. Salvale prima di continuare.', 'amber') : ''}
    <h3>Inizia</h3>
    ${projectRow('demo', 'Capitali europee', 'Esempio addestrato · 2 layer, 8 frasi', 'preset', 'layers')}
    ${projectRow('blank', 'Nuovo grafo', 'Embedding e LM Head da collegare ai tuoi moduli', 'preset', 'plus')}
    ${projectRow('small', 'Animali e versi', '4 layer · 768 frasi di training, 192 di valutazione', 'preset', 'flask')}
    <h3>Progetti salvati</h3>${saved || '<p>Nessun progetto salvato.</p>'}
    ${runs ? '<h3>Checkpoint locali</h3>' + runs : ''}
    <label class="file-pick">${icon('upload', 16)} Importa progetto JSON<input id="import-file" type="file" accept=".json,application/json" hidden></label></div>`,
  );
  $('#import-file').onchange = withErrors(async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    if (file.size > 4000000) throw Error('File di progetto troppo grande.');
    const p = JSON.parse(await file.text());
    if (!p?.graph?.nodes || !Array.isArray(p?.data?.sources) || !p?.training || !p?.tokenizer)
      throw Error('Il file non è un progetto Transformer Lab.');
    const result = await api('build', { graph: p.graph, base: p.base });
    if (!result.info) throw Error('Grafo non valido.');
    for (const src of p.data.sources)
      if (!S.env.datasets.some((d) => d.id === src.id))
        throw Error('Questo progetto fa riferimento a un dataset non disponibile in locale.');
    if (p.tokenizer.kind === 'saved' && !S.env.tokenizers.some((t) => t.id === p.tokenizer.id))
      throw Error('Il tokenizer salvato non è disponibile su questo computer.');
    if (
      !p.positions ||
      p.graph.nodes.some(
        (n) => !Number.isFinite(p.positions[n.id]?.x) || !Number.isFinite(p.positions[n.id]?.y),
      )
    )
      p.positions = {};
    if (
      p.modules &&
      (!Array.isArray(p.modules) ||
        p.modules.some(
          (m) =>
            !m?.nodes?.every(
              (n) => Array.isArray(n.inputs) && typeof n.type === 'string' && /^[a-z]+$/.test(n.type),
            ),
        ))
    )
      throw Error('Moduli nel file non validi.');
    delete p.id;
    loadProject(p, p.graph.nodes[0].id);
    dirty();
  });
}
function save() {
  modal(
    'Salva progetto',
    `<form id="save-form">${field('Nome del progetto', `<input id="project-title" value="${esc(S.p.name)}" maxlength="96" autofocus required>`)}
    <p class="sub">Il progetto conserva grafo, sorgenti, configurazione e riferimento ai pesi locali.</p></form>`,
    (S.p.id ? btn('save-copy', 'copy', 'Salva una copia', 'quiet') : '') +
      btn('save-now', 'save', 'Salva', 'primary'),
  );
  $('#save-form').onsubmit = withErrors((e) => {
    e.preventDefault();
    return saveNow();
  });
  $('#project-title').select();
}
async function saveNow(asCopy = false) {
  const p = copy(S.p);
  if (asCopy) delete p.id;
  p.name = $('#project-title').value.trim();
  if (!p.name) throw Error('Scegli un nome.');
  const meta = await api('project', p);
  Object.assign(S.p, meta);
  S.dirty = false;
  remember();
  close();
  chrome();
  alertUser('Progetto salvato sul Mac.');
}
function exportDialog() {
  modal(
    'Esporta',
    `<div class="stack small-gap">
    ${projectRow('zip', 'Modello PyTorch', 'Codice eseguibile, grafo, tokenizer e pesi correnti in ZIP', 'download-model', 'cpu')}
    ${projectRow('json', 'Progetto JSON', 'Impostazioni e riferimenti alle risorse locali', 'download-project', 'code')}
    ${S.details.match?.fresh?.length ? help('I moduli aggiunti o ridimensionati hanno pesi iniziali. Addestrali per ottenere previsioni significative.', 'amber') : ''}
    <p>Il modello base è «${esc(baseName())}». I dati di training non sono inclusi.</p></div>`,
  );
}
async function downloadModel(b) {
  b.disabled = true;
  try {
    const blob = await api('export', req(), true);
    download(blob, 'transformer-lab-modello.zip');
    close();
  } finally {
    b.disabled = false;
  }
}
function guide() {
  modal(
    'Prima esplorazione',
    `<div class="stack guide">
    <h3>1. Togli una testa</h3><p>Apri Capitali europee. Seleziona il primo blocco e spegni la Testa 1. Sul prompt «In Spagna la capitale è» Madrid passa dal 94,15% al 25,71%. Riattiva la testa per ripristinare il calcolo.</p>
    <h3>2. Guarda le matrici</h3><p>Apri Tensori e scorri i passaggi. Tocca una cella di attenzione o una probabilità per vedere i prodotti che la determinano. Ogni riga di attenzione corrisponde a una posizione del testo. La maschera esclude le posizioni future. Un peso alto indica attenzione, il test di disattivazione misura come cambia il risultato.</p>
    <h3>3. Costruisci una rete</h3><p>In Architettura trascina i blocchi e usa “Aggiungi” per inserire un modulo dopo quello selezionato. Per creare un ramo, tocca la porta di uscita di un nodo e poi la porta di ingresso del successivo. Puoi anche modificare gli ingressi nel pannello laterale. Trascina lo sfondo per spostarti e usa “Adatta” per inquadrare tutto.</p>
    <h3>4. Allena e confronta</h3><p>Scegli un dataset, un tokenizer e il metodo in Training. Per parole nuove usa “Da zero” con un nuovo vocabolario. Il modello Capitali accetta solo 15 parole. In Dataset puoi usare anche “Frasi sintetiche” e scegliere da 1 a 10 milioni di esempi generati localmente. Confronta gli esperimenti sullo stesso test e con lo stesso tokenizer.</p>
    <h3>Dati locali</h3><p>Il server ascolta solo su questo computer. Il training continua se chiudi la scheda. Usa Ctrl+C nel Terminale per arrestare il server. La cartella dei dati è</p><code class="path">${esc(S.env.home)}</code></div>`,
  );
}
Object.assign(actions, {
  chrome,
  indicator,
  projects,
  save,
  guide,
  export: exportDialog,
  'download-model': downloadModel,
  'close-dialog': close,
  'open-menu': () => document.body.classList.toggle('open-nav'),
  'save-now': () => saveNow(),
  'save-copy': () => saveNow(true),
  'download-project': () => {
    downloadJSON(S.p, 'transformer-lab.json');
    close();
  },
  nav: (b) => go(b.dataset.page),
  'load-project': async (b) => {
    const p = await api('project/' + b.dataset.id);
    loadProject(p, p.graph.nodes[0].id);
  },
  'load-model': async (b) => {
    const id = b.dataset.id;
    const { spec: sp, run } = await api('run/' + id);
    const p = Object.assign(standard(), sp, { base: id, positions: {}, name: run.name });
    p.prompt = sp.training.probe || S.env.prompts[4];
    p.tokenizer = { kind: 'model' };
    p.training.method = 'tune';
    if (p.data.sources.some((s) => S.env.datasets.find((d) => d.id === s.id)?.kind === 'preference'))
      p.training.method = 'dpo';
    delete p.id;
    loadProject(p, p.graph.nodes.find((n) => n.type === 'block')?.id || p.graph.nodes[0].id);
    S.job = id;
    alertUser('Caricati i pesi al passo ' + run.checkpoint + '.');
  },
  preset: (b) => {
    const p = standard(),
      name = b.dataset.id;
    if (name === 'blank') {
      p.name = 'Nuovo Transformer';
      p.graph.nodes = p.graph.nodes.filter((n) => ['head', 'embed'].includes(n.type));
      p.graph.nodes[1].inputs = ['input'];
    } else if (name === 'small') {
      const preset = copy(S.env.animals);
      preset.training = { ...p.training, ...preset.training };
      Object.assign(p, preset, { base: 'animali' });
    }
    loadProject(p, p.graph.nodes[name === 'blank' ? 0 : 1].id);
  },
});
async function init() {
  hook();
  $('#shade').onclick = () => document.body.classList.remove('open-nav');
  $('#sidebar').addEventListener('click', (e) => {
    if (e.target.closest('a,button')) document.body.classList.remove('open-nav');
  });
  await refresh();
  S.p = standard();
  try {
    const draft = JSON.parse(localStorage.getItem('tl-draft:' + S.env.home)),
      p = draft?.p;
    if (
      p?.graph?.nodes?.length &&
      (['demo', 'animali'].includes(p.base) || S.env.runs.some((r) => r.id === p.base)) &&
      p.data.sources.every((src) => S.env.datasets.some((d) => d.id === src.id))
    ) {
      S.p = p;
      S.selected = p.graph.nodes.find((n) => n.type === 'block')?.id || p.graph.nodes[0].id;
      S.dirty = !!draft.dirty;
    }
  } catch {}
  render();
}
init().catch((e) => {
  $('#workspace').innerHTML = help(e.message, 'error');
  console.error(e);
});
