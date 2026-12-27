"""Gestione di modelli, riuso dei pesi, ispezione dei tensori ed esportazione autonoma."""

import json
import math
import tempfile
import zipfile
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .common import EXAMPLES, HOME, ROOT, check, key, number, read_json
from .details import explain
from .generate import python_source
from .network import GraphModel, default_graph, validate
from .tokenizer import Tokenizer

RUNS = HOME / "runs"
TOKENS = HOME / "tokenizers"
PROJECTS = HOME / "projects"
# ID fissi per l’esempio a vocabolario chiuso. Sono indipendenti dai pesi inclusi.
PROMPTS = [
    s.rsplit(" ", 1)[0]
    for s in (EXAMPLES / "capitali.txt").read_text(encoding="utf-8").splitlines()
    if s.strip()
]
DEMO_TOK = dict(
    kind="demo",
    vocab="In la capitale è si trova in Italia Francia Spagna Germania Roma Parigi Madrid Berlino".split(),
    learned=len(PROMPTS),
)


def demo_weights():
    data = read_json(EXAMPLES / "capitali.json")
    check(data["tokenizer"] == DEMO_TOK, "Vocabolario della demo incompatibile.")
    return {name: torch.tensor(values, dtype=torch.float32) for name, values in data["weights"].items()}


def source(base, with_weights=True):
    if base == "demo":
        return default_graph(), Tokenizer(DEMO_TOK), demo_weights() if with_weights else None
    if base == "animali":
        demo = read_json(EXAMPLES / "animali.json")
        weights = None
        if with_weights:
            with np.load(EXAMPLES / "animali.npz", allow_pickle=False) as arrays:
                weights = {k: torch.from_numpy(arrays[k]) for k in arrays.files}
        return demo["spec"]["graph"], Tokenizer(demo["tokenizer"]), weights
    folder = RUNS / key(base)
    check((folder / "weights.pt").is_file(), "Il modello non ha ancora un checkpoint disponibile.")
    spec = read_json(folder / "spec.json")
    tok = Tokenizer(read_json(folder / "tokenizer.json"))
    weights = (
        torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
        if with_weights
        else None
    )
    return spec["graph"], tok, weights


def transfer(model, weights):
    """Copia solo parametri con nomi e forme compatibili. Mantiene le origini dei moduli espansi."""
    accepted = {}
    fresh = []
    for k, param in model.named_parameters():
        layer, node, name = k.split(".", 2)
        idx = node[2:]
        n = model.nodes[idx]
        origin = n.get("origin", idx)
        names = [*n.get("aliases", []), origin]
        keys = [k] + ["ops.n_" + path + "." + name for path in names]
        old = next((weights[s] for s in keys if s in weights and weights[s].shape == param.shape), None)
        if old is not None:
            accepted[k] = old
        else:
            fresh.append(idx)
    model.load_state_dict(accepted, strict=False)
    return {"loaded": sum(x.numel() for x in accepted.values()), "fresh": sorted(set(fresh))}


def make(graph, tok, weights=None, seed=37):
    torch.manual_seed(seed)
    model = GraphModel(graph, tok.size)
    match = transfer(model, weights or {})
    return model, match


def expand(graph, idx, vocab):
    """Scomposizione esatta di un blocco o di una multi-head attention in primitivi."""
    graph = deepcopy(graph)
    validate(graph, vocab)
    old = next((s for s in graph["nodes"] if s["id"] == idx), None)
    check(old and old["type"] in ("block", "attention"), "Espandi un blocco oppure l’attenzione.")
    check(not old.get("off"), "Riattiva il nodo prima di espanderlo.")
    previous = old["inputs"][0]
    origin = old.get("origin", idx)
    ids = {s["id"] for s in graph["nodes"]}
    added = []

    def create(kind, label, *parents, **props):
        base = idx[:28] + "_" + kind
        name = base
        suffix = 1
        while name in ids:
            suffix += 1
            name = base + str(suffix)
        ids.add(name)
        if "origin" in props:
            # Un checkpoint può essere stato salvato tra due espansioni del grafo.
            suffix = props["origin"][len(origin) :]
            aliases = [a + suffix for a in (idx, *old.get("aliases", [])) if a != origin]
            if aliases:
                props["aliases"] = aliases[:8]
        added.append(
            dict(
                id=name,
                type=kind,
                label=label,
                inputs=list(parents),
                freeze=bool(old.get("freeze")),
                **props,
            )
        )
        return name

    if old["type"] == "block":
        x = previous
        for k, kind, label, flag in [
            ("attn", "attention", "Attenzione", "noAttention"),
            ("mlp", "mlp", "MLP", "noMlp"),
        ]:
            if old.get(flag):
                continue
            z = create("norm", "Norm · " + label, x, norm=old.get("norm", "layer"))
            attrs = ("heads", "kv", "mute", "locked") if k == "attn" else ("ff", "act")
            kwargs = {attr: old[attr] for attr in attrs if attr in old}
            y = create(kind, label, z, origin=origin + "." + k, **kwargs)
            if graph.get("dropout", 0):
                y = create("dropout", "Dropout", y)
            x = create("add", "Somma residua", x, y) if old.get("residual", True) else y
        if not added:
            x = create("identity", "Identità", previous)
    else:
        h = old.get("heads", 2)
        check(
            h == old.get("kv", h) and graph.get("position") != "rope",
            "Per espandere usa attenzione MHA con posizioni diverse da RoPE.",
        )
        check(
            not old.get("mute") and not old.get("locked"),
            "Riattiva e sblocca le teste prima di espandere.",
        )
        qkv = []
        for k, label in [("q", "Query"), ("k", "Key"), ("v", "Value")]:
            z = create("linear", label, previous, origin=origin + "." + k)
            qkv.append(create("split", "Teste " + k.upper(), z, heads=h))
        q, k, v = qkv
        kt = create("transpose", "K trasposta", k)
        dot = create("matmul", "Q × Kᵀ", q, kt)
        scaled = create("scale", "Scala", dot)
        masked = create("mask", "Maschera causale", scaled)
        probs = create("softmax", "Softmax", masked)
        mix = create("matmul", "Pesi × V", probs, v)
        concat = create("merge", "Concatena teste", mix)
        x = create("linear", "Proiezione", concat, origin=origin + ".out")
    for n in graph["nodes"]:
        n["inputs"] = [x if j == idx else j for j in n.get("inputs", [])]
    pos = graph["nodes"].index(old)
    graph["nodes"][pos : pos + 1] = added
    validate(graph, vocab)
    return graph


def safety(graph, batch, length, vocab, training=False):
    """Limite sullo spazio di lavoro di un batch. La stima non comprende il runtime."""
    info = validate(graph, vocab)
    elements = 0
    for node in graph["nodes"]:
        t = node["type"]
        desc = info["nodes"][node["id"]]
        d = desc["dim"]
        if t in ("block", "attention"):
            elements += 3 * node.get("heads", 2) * length * length + 7 * length * d
        if t in ("block", "mlp"):
            elements += length * d * (3 + 2 * node.get("ff", 2))
        elements += math.prod(length if i == "T" else i for i in desc["shape"])
    scratch = 4 * batch * (elements + length * vocab * 2) * (2 if training else 1)
    check(
        scratch < 1_600_000_000,
        "Batch troppo grande per il laboratorio. Riduci batch, contesto, vocabolario o teste.",
    )
    return scratch


def distribution(scores, temp, k, p, forbidden=()):
    logits = scores.float().clone()
    for i in forbidden:
        logits[i] = -torch.inf
    logits /= temp
    vals, ids = torch.sort(logits, descending=True)
    if 0 < k < len(ids):
        vals[k:] = -torch.inf
    probs = F.softmax(vals, dim=0)
    if p < 1:
        vals[(probs.cumsum(0) - probs) >= p] = -torch.inf
        probs = F.softmax(vals, dim=0)
    check(
        torch.isfinite(probs).all().item(),
        "Probabilità non finite. Controlla i pesi o il learning rate.",
    )
    return ids, probs


def window(tensor, head, row, col):
    x = tensor[0].detach().float()
    heads = x.size(0) if x.ndim == 3 else 1
    head = min(head, heads - 1)
    if x.ndim == 3:
        x = x[head]
    row = min(row, max(0, x.size(0) - 1))
    col = min(col, max(0, x.size(1) - 1))
    y = x[row : row + 24, col : col + 24]
    arr = [[round(v, 6) if math.isfinite(v) else None for v in r] for r in y.tolist()]
    return dict(head=head, heads=heads, row=row, col=col, rows=x.size(0), cols=x.size(1), values=arr)


def build(req):
    base = req.get("base", "demo")
    original, tok, _ = source(base, False)
    graph = req.get("graph") or original
    info = validate(graph, tok.size)
    return dict(info=info, vocab=tok.size, kind=tok.kind)


@torch.no_grad()
def infer(req):
    original, tok, weights = source(req.get("base", "demo"))
    graph = req.get("graph") or original
    prompt = req.get("prompt", "")
    check(
        isinstance(prompt, str) and 0 < len(prompt) <= 8192,
        "Inserisci un prompt da 1 a 8.192 caratteri.",
    )
    seed = number(req.get("seed", 37), 0, 2**31 - 1, "Seed")
    model, match = make(graph, tok, weights, seed)
    model.eval()
    ctx = graph["context"]
    prefix = ([tok.bos] if tok.special else []) + tok.encode(prompt)
    check(prefix, "Il prompt non contiene token.")
    limit = number(req.get("generate", 0), 0, 64, "Token da generare")
    safety(graph, 1, min(ctx, len(prefix) + limit), tok.size)
    trace = []
    current = prefix[-ctx:]
    inputs = torch.tensor([current])
    patches = req.get("edits", {})
    check(isinstance(patches, dict) and len(patches) <= 128, "Troppe modifiche.")
    edits = {int(i): item for i, item in patches.items()}
    before = None
    if edits:
        standard = model(inputs)[0, -1].softmax(-1)
        j = int(standard.argmax())
        before = dict(token=tok.vocab[j], prob=float(standard[j]))
        check(limit <= 1, "Le modifiche ai tensori riguardano un singolo passo.")
    logits = model(inputs, trace, edits)[0, -1]
    check(all(0 <= i < len(trace) for i in edits), "Passaggio modificato fuori intervallo.")
    probs = F.softmax(logits, dim=0)
    check(torch.isfinite(probs).all().item(), "Il modello produce valori non finiti.")
    ranked = probs.argsort(descending=True).tolist()
    temp = number(req.get("temp", 1), 0.01, 5, "Temperatura", float)
    k = number(req.get("topk", 0), 0, 32768, "Top K")
    p = number(req.get("topp", 1), 0.01, 1, "Top P", float)
    forbid = (0, 2) if tok.special else ()
    ids, dist = distribution(logits, temp, k, p, forbid)
    gen = torch.Generator().manual_seed(
        number(req.get("sampleSeed", seed), 0, 2**31 - 1, "Seed campione")
    )
    tail = []
    chain = []
    for j in range(limit):
        if j:
            logits2 = model(torch.tensor([(prefix + tail)[-ctx:]]))[0, -1]
            ids, dist = distribution(logits2, temp, k, p, forbid)
        rank = int(torch.multinomial(dist, 1, generator=gen)) if req.get("sampling") else 0
        selected = int(ids[rank])
        chain.append(dict(id=selected, token=tok.vocab[selected], p=float(dist[rank])))
        if selected == tok.eos:
            break
        tail.append(selected)
    trace.append((model.info["order"][-1], "Probabilità", "prob", "softmax(z)", probs[None, None, :]))
    steps = [
        dict(node=node, label=label, kind=kind, formula=formula, shape=list(v.shape)[1:])
        for node, label, kind, formula, v in trace
    ]
    step = req.get("step")
    if step is None:
        step = next((i for i, s in enumerate(steps) if s["kind"] == "attention"), 0)
    step = min(number(step, 0, 10000, "Passaggio"), len(steps) - 1)
    matrix = window(
        trace[step][-1], *[number(req.get(k, 0), 0, 65536, k) for k in ("head", "row", "col")]
    )
    vocab_window = tok.vocab[matrix["col"] : matrix["col"] + 24]
    detail = None
    if req.get("explain") is not None:
        detail = explain(
            trace, step, req["explain"], model, [tok.vocab[i] for i in current], tok.vocab, edits
        )
    return dict(
        info=model.info,
        detail=detail,
        match=match,
        before=before,
        tokens=[tok.vocab[i] for i in current],
        ids=current,
        truncated=len(prefix) - len(current),
        unknown=prefix.count(1) if tok.special else 0,
        step=step,
        steps=steps,
        matrix=matrix,
        vocab=tok.size,
        labels=vocab_window,
        kind=tok.kind,
        generated=tok.decode(prefix + tail, True),
        chain=chain,
        top=[
            dict(id=i, token=tok.vocab[i], prob=float(probs[i]), logit=float(logits[i]))
            for i in ranked[: min(tok.size, 30)]
        ],
    )


def export_zip(req, path):
    graph, tok, weights = source(req.get("base", "demo"))
    graph = req.get("graph") or graph
    model, match = make(graph, tok, weights, number(req.get("seed", 37), 0, 2**31 - 1, "Seed"))
    prompt = req.get("prompt", "") or ("In Spagna la capitale è" if not tok.special else "In")
    try:
        if not tok.encode(prompt):
            raise ValueError("empty")
    except ValueError:
        prompt = "In Spagna la capitale è" if not tok.special else "In"
    model_data = {"graph": model.graph, "tokenizer": tok.spec, "prompt": prompt, "transfer": match}
    with tempfile.TemporaryDirectory() as temp:
        pt = Path(temp) / "weights.pt"
        torch.save(model.merged(), pt)
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as z:
            z.write(pt, pt.name)
            z.write(ROOT / "lab/network.py", "network.py")
            z.write(ROOT / "lab/tokenizer.py", "tokenizer.py")
            z.write(ROOT / "lab/predict.py.in", "predict.py")
            z.writestr("model.py", python_source(graph, tok.size))
            z.writestr("requirements.txt", "torch>=2.2,<3\n")
            z.writestr("model.json", json.dumps(model_data, ensure_ascii=False, indent=2))
            z.writestr(
                "README.md",
                '# Modello Transformer Lab\n\nPython 3.9+ e PyTorch. Esegui python3 predict.py oppure python3 predict.py "Testo".\n\n'
                "I dati del modello sono in model.json. Il forward è in model.py, le implementazioni dei singoli moduli in network.py. "
                "Il campo transfer.fresh elenca i nodi con pesi inizializzati al momento della generazione.\n",
            )


@torch.no_grad()
def weights_view(req):
    """Restituisce una finestra di una matrice appresa senza spedire tutti i pesi alla UI."""
    original, tok, weights = source(req.get("base", "demo"))
    graph = req.get("graph") or original
    seed = number(req.get("seed", 37), 0, 2**31 - 1, "Seed")
    model, match = make(graph, tok, weights, seed)
    return describe_weights(req, model, tok, match)


def select_weight(req, model):
    params = dict(model.named_parameters())
    options = []
    for k, v in params.items():
        _, node, name = k.split(".", 2)
        options.append(dict(id=k, node=node[2:], name=name, shape=list(v.shape)))
    selected = req.get("selected")
    if selected not in params:
        selected = next((d["id"] for d in options if d["node"] == req.get("node")), options[0]["id"])
    return selected, params[selected], options


@torch.no_grad()
def describe_weights(req, model, tok, match):
    selected, w, options = select_weight(req, model)
    row = number(req.get("row", 0), 0, 32768, "Riga")
    col = number(req.get("col", 0), 0, 32768, "Colonna")
    m = window(w.unsqueeze(0), 0, row, col)
    node = selected.split(".")[1][2:]
    nt = model.nodes[node]["type"]
    labels = None
    if nt == "head" or selected.endswith(".token.weight"):
        labels = tok.vocab[m["row"] : m["row"] + 24]
    return dict(
        options=options,
        selected=selected,
        matrix=m,
        labels=labels,
        params=w.numel(),
        node=node,
        fresh=node in match["fresh"],
        stats=dict(mean=float(w.mean()), std=float(w.std(unbiased=False)), max=float(w.abs().max())),
    )
