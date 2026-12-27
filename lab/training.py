"""Strategie di addestramento e configurazione condivisa fra UI e worker."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .common import check, choice, key, number, read_json
from .data import Plan
from .models import TOKENS, make, safety, source, validate
from .network import Attention, Block, Projection
from .tokenizer import Tokenizer, fit

METHODS = ("scratch", "tune", "selective", "lora", "curriculum", "distill", "dpo")
OPTIMIZERS = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam, "sgd": torch.optim.SGD}


def devices():
    result = ["cpu"]
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        result.append("mps")
    if torch.cuda.is_available():
        result.append("cuda")
    return result


def config(raw):
    method = choice(raw.get("method", "scratch"), METHODS, "Metodo")
    device = choice(raw.get("device", "cpu"), devices(), "Dispositivo")
    precision = choice(raw.get("precision", "fp32"), ("fp32", "fp16", "bf16"), "Precisione")
    check(
        precision == "fp32" or device == "cuda",
        "FP16 e BF16 richiedono CUDA in questa versione. Su CPU e Metal usa FP32.",
    )
    if precision == "bf16":
        check(torch.cuda.is_bf16_supported(), "BF16 non disponibile sulla GPU.")
    t = dict(
        method=method,
        device=device,
        precision=precision,
        optimizer=choice(raw.get("optimizer", "adamw"), OPTIMIZERS, "Ottimizzatore"),
        scheduler=choice(
            raw.get("scheduler", "constant"), ("constant", "cosine", "linear"), "Piano learning rate"
        ),
        shuffle=bool(raw.get("shuffle", True)),
        startPaused=bool(raw.get("startPaused", False)),
        probe=str(raw.get("probe", ""))[:512],
    )
    for name, lo, hi, default in [
        ("epochs", 1, 10000, 75),
        ("batch", 1, 2048, 8),
        ("seed", 0, 2**31 - 1, 37),
        ("rank", 1, 32, 4),
        ("saveEvery", 0, 1000000, 500),
        ("maxSteps", 0, 1000000000, 0),
        ("evalBatches", 0, 1000000, 32),
        ("warmup", 0, 10000000, 0),
        ("threads", 1, 8, 1),
    ]:
        t[name] = number(raw.get(name, default), lo, hi, name)
    for name, lo, hi, default in [
        ("lr", 1e-8, 2, 0.015),
        ("weightDecay", 0, 2, 0.01),
        ("clip", 0, 100, 1),
        ("smoothing", 0, 0.5, 0),
        ("alpha", 0, 1, 0.5),
        ("temperature", 0.1, 20, 2),
        ("beta", 0.01, 10, 0.1),
    ]:
        t[name] = number(raw.get(name, default), lo, hi, name, float)
    return t


def tokenizer_config(raw):
    kind = choice(raw.get("kind", "model"), ("model", "saved", "word", "char", "bpe"), "Tokenizer")
    if kind == "saved":
        ident = key(raw.get("id"))
        check((TOKENS / ident / "tokenizer.json").is_file(), "Tokenizer salvato non disponibile.")
        return dict(kind=kind, id=ident)
    if kind == "model":
        return dict(kind=kind)
    return dict(
        kind=kind,
        size=number(raw.get("size", 512), 8, 4096 if kind == "bpe" else 32768, "Vocabolario"),
        sample=number(raw.get("sample", 50000), 1, 1000000, "Campione"),
    )


def train_tokenizer(plan, cfg, notify=None):
    if cfg["kind"] == "saved":
        return Tokenizer(read_json(TOKENS / cfg["id"] / "tokenizer.json"))
    check(plan.kind == "text", "Il tokenizer richiede un corpus di testo.")

    def text():
        def scan(n):
            if notify:
                notify(f"Lettura dati del tokenizer · {n:,}".replace(",", "."))

        for split, row in plan.iterate(scan):
            if split == 0:
                yield row

    return fit(text(), cfg["kind"], cfg["size"], cfg["sample"], notify)


def inspect_spec(spec):
    plan = Plan(spec["data"])
    t = config(spec.get("training", {}))
    method = t["method"]
    check(
        (plan.kind == "preference") == (method == "dpo"),
        "DPO richiede record prompt/chosen/rejected. Gli altri metodi richiedono testo semplice.",
    )
    base = key(spec.get("base", "demo"))
    original, base_tok, _ = source(base, False)
    tc = tokenizer_config(spec.get("tokenizer", {}))
    if method not in ("scratch", "curriculum"):
        check(
            tc["kind"] == "model", "Per riutilizzare i pesi o un docente serve il tokenizer del modello."
        )
    graph = spec["graph"]
    if method in ("distill", "dpo"):
        check(
            graph["context"] <= original["context"],
            "Il contesto non può superare quello del modello di riferimento.",
        )
    if tc["kind"] == "model":
        vocab = base_tok.size
    elif tc["kind"] == "saved":
        vocab = train_tokenizer(plan, tc).size
    else:
        vocab = tc["size"]
    info = validate(graph, vocab)
    bs = t["batch"]
    scratch = safety(graph, bs * (2 if method == "dpo" else 1), graph["context"], vocab, True)
    steps = t["epochs"] * math.ceil(plan.sizes[0] / t["batch"])
    steps = min(steps, t["maxSteps"]) if t["maxSteps"] else steps
    # Controlla vincoli e incompatibilità evidenti prima di preparare milioni di record.
    weighted = [
        n
        for n in graph["nodes"]
        if info["nodes"][n["id"]]["params"]
        and not n.get("off")
        and not (n["type"] == "block" and n.get("noAttention") and n.get("noMlp"))
    ]
    if method == "selective":
        check(
            any(n.get("freeze") or (n.get("locked") and not n.get("noAttention")) for n in weighted),
            "Congela almeno un modulo con pesi o una testa attiva nell’editor.",
        )
    if method == "lora":
        check(
            not any(n.get("locked") and not n.get("freeze") for n in weighted),
            "LoRA richiede di sbloccare le singole teste o congelare il modulo intero.",
        )
    check(
        any(not n.get("freeze") and (method != "lora" or n["type"] != "embed") for n in weighted),
        "Nessun parametro addestrabile. Sblocca un modulo con pesi.",
    )
    if tc["kind"] == "model" and base == "demo":
        check(
            not any(ident in ("animali", "sintetiche") for ident, _, _ in plan.sources),
            "Le 15 parole di Capitali non coprono questi testi. Usa Da zero con un nuovo tokenizer.",
        )
    return dict(
        rows=plan.count,
        split=plan.sizes,
        params=info["params"],
        vocab=vocab,
        steps=steps,
        approximate=tc["kind"] not in ("model", "saved"),
        memory=info["params"] * (12 if t["optimizer"] == "sgd" else 16) + scratch,
    )


def configure_weights(model, t):
    """Applica i blocchi del grafo. Un vincolo conserva anche il valore contro il weight decay."""
    protected = []
    for i, n in model.nodes.items():
        mod = model.ops["n_" + i]
        if n.get("freeze") or n.get("off"):
            mod.requires_grad_(False)
            continue
        if isinstance(mod, Block):
            if n.get("noAttention"):
                mod.attn.requires_grad_(False)
            if n.get("noMlp"):
                mod.mlp.requires_grad_(False)
        if t["method"] == "lora":
            check(
                not n.get("locked"),
                "LoRA supporta blocchi congelati. Sblocca le teste individuali o congela l’intero nodo.",
            )
            for child in list(mod.modules()):
                if isinstance(child, Projection) and child.weight.requires_grad:
                    child.adapt(t["rank"])
                elif isinstance(child, nn.Embedding):
                    child.requires_grad_(False)
        elif n.get("locked") or n.get("mute"):
            a = mod.attn if isinstance(mod, Block) else mod
            if isinstance(a, Attention) and a.q.weight.requires_grad:
                heads = set(n.get("locked", [])) | set(n.get("mute", []))
                if len(heads) == a.heads:
                    a.requires_grad_(False)
                    continue
                kv_locked = {idx // (a.heads // a.kv) for idx in n.get("locked", [])}
                kv_locked.update(
                    group
                    for group in range(a.kv)
                    if all(
                        head in heads
                        for head in range(group * (a.heads // a.kv), (group + 1) * (a.heads // a.kv))
                    )
                )
                for param, axis, fixed in (
                    (a.q.weight, 0, heads),
                    (a.out.weight, 1, heads),
                    (a.k.weight, 0, kv_locked),
                    (a.v.weight, 0, kv_locked),
                ):
                    if not fixed:
                        continue
                    if len(fixed) * a.width == param.size(axis):
                        param.requires_grad_(False)
                        continue
                    selector = torch.ones_like(param)
                    for head in fixed:
                        selector.narrow(axis, head * a.width, a.width).zero_()
                    param.register_hook(lambda grad, mask=selector: grad * mask)
                    protected.append((param, selector == 0, param.detach().clone()))
    params = [p for p in model.parameters() if p.requires_grad]
    check(params, "Nessun parametro addestrabile. Sblocca almeno un nodo con pesi.")
    count = sum(p.numel() for p in params) - sum(int(mask.sum().item()) for _, mask, _ in protected)
    return params, protected, count


@torch.no_grad()
def enforce(protected):
    for p, mask, original in protected:
        p.copy_(torch.where(mask, original, p))


def setup(spec, t, tok):
    method = t["method"]
    teacher = None
    weights = None
    if method not in ("scratch", "curriculum"):
        original, bt, initial = source(spec.get("base", "demo"))
        check(bt.spec == tok.spec, "Il tokenizer del modello è cambiato.")
        if method in ("distill", "dpo"):
            teacher, _ = make(original, tok, initial)
            teacher = teacher.to(t["device"]).eval().requires_grad_(False)
        if method != "distill":
            weights = initial
    model, match = make(spec["graph"], tok, weights, t["seed"])
    if weights is not None:
        check(match["loaded"] > 0, "Nessun peso compatibile con la sorgente. Usa training da zero.")
    if method == "dpo":
        check(not match["fresh"], "DPO richiede un modello iniziale con tutti i pesi compatibili.")
    model.to(t["device"])
    params, protected, count = configure_weights(model, t)
    optimizer = OPTIMIZERS[t["optimizer"]](params, lr=t["lr"], weight_decay=t["weightDecay"])
    return model, teacher, params, protected, count, optimizer, match


def learning_rate(t, step, total):
    if step < t["warmup"]:
        return t["lr"] * (step + 1) / max(t["warmup"], 1)
    u = (step - t["warmup"]) / max(total - t["warmup"], 1)
    if t["scheduler"] == "cosine":
        return t["lr"] * 0.5 * (1 + math.cos(math.pi * u))
    if t["scheduler"] == "linear":
        return t["lr"] * (1 - u)
    return t["lr"]


def logp(z, y):
    selected = z.float().log_softmax(-1).gather(-1, y.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    return (selected * (y != -100)).sum(dim=-1)


def objective(z, y, t, ref=None):
    """(Loss ottimizzata, entropia incrociata non smussata o accuratezza delle preferenze)."""
    if t["method"] == "dpo":
        a, b = (logp(z, y) - logp(ref, y)).chunk(2)
        margin = t["beta"] * (a - b)
        return -F.logsigmoid(margin).mean(), (margin > 0).float().mean()
    flat = z.flatten(0, 1)
    labels = y.flatten()
    ce = F.cross_entropy(flat, labels)
    loss = F.cross_entropy(flat, labels, label_smoothing=t["smoothing"]) if t["smoothing"] else ce
    if t["method"] == "distill":
        temp = t["temperature"]
        mask = y != -100
        kl = F.kl_div(
            F.log_softmax(z[mask].float() / temp, -1),
            F.softmax(ref[mask].float() / temp, -1),
            reduction="batchmean",
        )
        loss = (1 - t["alpha"]) * loss + t["alpha"] * kl * temp**2
    return loss, ce.detach()


@torch.no_grad()
def evaluate(model, teacher, t, cache, interrupt=None):
    if not cache.n:
        return None
    model.eval()
    total = measure = seen = 0
    for i, ids in enumerate(cache.batches(t["batch"], t["seed"], shuffle=False)):
        if t["evalBatches"] and i >= t["evalBatches"]:
            break
        if i % 25 == 0 and interrupt:
            interrupt()
        x, y, nt = cache.batch(ids, t["device"])
        z = model(x)
        ref = teacher(x) if teacher is not None else None
        loss, raw = objective(z, y, t, ref)
        weight = len(ids) if cache.pref else nt
        total += float(loss) * weight
        measure += float(raw) * weight
        seen += weight
    model.train()
    return dict(loss=total / seen, measure=measure / seen, seen=seen)
