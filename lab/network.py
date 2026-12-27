"""Decoder componibile. Questo file è anche il motore PyTorch dell'esportazione autonoma."""

import math
import re
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

KINDS = {
    "embed",
    "block",
    "attention",
    "mlp",
    "norm",
    "head",
    "linear",
    "activation",
    "add",
    "mul",
    "split",
    "transpose",
    "matmul",
    "scale",
    "mask",
    "softmax",
    "merge",
    "dropout",
    "identity",
}
BINARY = {"add", "mul", "matmul"}
FIXED = {"embed", "head"}
MAX_PARAMS = 32_000_000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def integer(x, lo, hi, label):
    require(type(x) is int and lo <= x <= hi, f"{label} deve essere un intero tra {lo} e {hi}.")
    return x


def decimal(x, lo, hi, label):
    require(type(x) in (int, float) and lo <= x <= hi, f"{label} deve essere tra {lo} e {hi}.")
    return float(x)


def default_graph():
    return dict(
        dim=8,
        context=5,
        position="learned",
        dropout=0,
        nodes=[
            dict(id="input", type="embed", inputs=[]),
            dict(id="l1", type="block", inputs=["input"], heads=2, kv=2, ff=2, norm="layer", act="silu"),
            dict(id="l2", type="block", inputs=["l1"], heads=2, kv=2, ff=2, norm="layer", act="silu"),
            dict(id="norm", type="norm", inputs=["l2"], norm="layer"),
            dict(id="output", type="head", inputs=["norm"]),
        ],
    )


def validate(graph, vocab):
    """Ordine topologico e inferenza simbolica. Le matrici di attenzione devono essere causali."""
    require(isinstance(graph, dict), "Serve un progetto a grafo.")
    integer(vocab, 2, 32768, "Vocabolario")
    dim = integer(graph.get("dim"), 2, 1024, "Dimensione")
    ctx = integer(graph.get("context"), 2, 1024, "Contesto")
    pos = graph.get("position", "learned")
    require(pos in ("learned", "sin", "rope", "none"), "Posizione non riconosciuta.")
    decimal(graph.get("dropout", 0), 0, 0.9, "Dropout")
    nodes = graph.get("nodes")
    require(isinstance(nodes, list) and 2 <= len(nodes) <= 128, "Servono da 2 a 128 nodi.")
    by_id = {}
    outputs = []
    for n in nodes:
        require(isinstance(n, dict), "Nodo non valido.")
        ident = n.get("id")
        require(
            isinstance(ident, str) and re.fullmatch("[A-Za-z][a-zA-Z0-9_-]{0,47}", ident),
            "ID di nodo non valido.",
        )
        require(ident not in by_id, f"ID ripetuto · {ident}.")
        ntype = n.get("type")
        require(ntype in KINDS, f"{ident} · tipo di nodo sconosciuto.")
        links = n.get("inputs", [])
        arity = 0 if ntype == "embed" else (2 if ntype in BINARY else 1)
        require(
            isinstance(links, list)
            and len(links) == arity
            and all(isinstance(x, str) and x for x in links),
            f"{ident} · collega tutti gli ingressi ({arity}).",
        )
        if ntype == "head":
            outputs.append(ident)
        require(
            isinstance(n.get("label", ""), str) and len(n.get("label", "")) <= 80,
            "Etichetta del nodo non valida.",
        )
        require(
            isinstance(n.get("origin", ""), str) and len(n.get("origin", "")) <= 150,
            "Origine dei pesi non valida.",
        )
        aliases = n.get("aliases", [])
        require(
            isinstance(aliases, list)
            and len(aliases) <= 8
            and all(isinstance(a, str) and len(a) <= 150 for a in aliases),
            "Riferimenti dei pesi non validi.",
        )
        by_id[ident] = n
    require(
        len(outputs) == 1 and sum(n["type"] == "embed" for n in nodes) == 1,
        "Il grafo richiede un solo Embedding e una sola uscita LM Head.",
    )
    seen, stack, order = set(), set(), []

    def walk(i):
        require(i in by_id, f"Ingresso mancante · {i}.")
        require(i not in stack, f"Ciclo rilevato presso {i}. Rimuovi un collegamento.")
        if i in seen:
            return
        stack.add(i)
        for dep in by_id[i].get("inputs", []):
            walk(dep)
        stack.remove(i)
        seen.add(i)
        order.append(i)

    walk(outputs[0])
    orphan = [i for i in by_id if i not in seen]
    require(not orphan, "Nodi fuori dal percorso verso LM Head · " + ", ".join(orphan[:5]) + ".")
    # Ogni forma interna contiene tipo, numero di teste e ampiezza per testa.
    states, info, total = {}, {}, 0
    for i in order:
        n = by_id[i]
        t = n["type"]
        parents = [states[p] for p in n.get("inputs", [])]
        state = parents[0] if parents else ("x", 1, dim)
        tag, h, d = state
        params = 0

        def err(ok, msg, name=i):
            require(ok, f"{name} · {msg}")

        if t in ("block", "attention", "norm", "mlp", "head", "linear"):
            err(tag == "x", "serve un tensore [T, D].")
        if t in ("block", "attention", "split"):
            heads = integer(n.get("heads", 2), 1, 32, f"{i} · teste")
            err(d % heads == 0, "la dimensione deve essere divisibile per le teste.")
            kv = integer(n.get("kv", heads), 1, 32, f"{i} · teste KV")
            err(heads % kv == 0, "le teste KV devono dividere il numero di teste Q.")
            for k in ("mute", "locked"):
                idx = n.get(k, [])
                err(
                    isinstance(idx, list) and all(type(a) is int and 0 <= a < heads for a in idx),
                    "indice testa non valido.",
                )
            if pos == "rope" and t != "split":
                err((d // heads) % 2 == 0, "RoPE richiede una dimensione pari per testa.")
        if t in ("norm", "block"):
            err(n.get("norm", "layer") in ("layer", "rms"), "normalizzazione non riconosciuta.")
        if t in ("block", "mlp", "activation"):
            ff = integer(n.get("ff", 2), 1, 8, f"{i} · espansione")
            err(
                n.get("act", "silu") in ("silu", "gelu", "relu", "swiglu"),
                "attivazione non riconosciuta.",
            )
            err(t != "activation" or n.get("act") != "swiglu", "usa SwiGLU nel modulo MLP.")
        if t == "embed":
            params = dim * vocab + (ctx * dim if pos == "learned" else 0)
        elif t == "head":
            params = d * vocab
            state = ("logits", 1, vocab)
        elif t in ("attention", "mlp", "block"):
            if t in ("block", "attention"):
                params += 2 * d * d + 2 * d * (d // heads) * kv
            if t in ("block", "mlp"):
                params += d * d * ff * (3 if n.get("act") == "swiglu" else 2)
        elif t == "linear":
            out = integer(n.get("width") or d, 1, 1024, f"{i} · uscita")
            params = d * out
            state = ("x", 1, out)
        elif t in ("add", "mul"):
            err(
                state == parents[1] and tag in ("x", "h"),
                "i due ingressi devono avere la stessa forma [T,D] o [H,T,D].",
            )
        elif t == "split":
            err(tag == "x", "Split richiede [T,D].")
            state = ("h", heads, d // heads)
        elif t == "merge":
            err(tag == "h", "Merge richiede [H,T,D].")
            state = ("x", 1, h * d)
        elif t == "transpose":
            err(tag in ("x", "h"), "trasponi una proiezione K.")
            state = ("kt" if tag == "x" else "ht", h, d)
        elif t == "matmul":
            other, h2, d2 = parents[1]
            err(h == h2, "teste non allineate.")
            if (tag, other) in (("x", "kt"), ("h", "ht")):
                err(d == d2, "Q e K richiedono la stessa ampiezza.")
                state = ("score" if tag == "x" else "multi", h, d)
            elif (tag, other) in (("prob", "x"), ("weights", "h")):
                state = (other, h, d2)
            else:
                err(False, "usa Q × Kᵀ oppure Softmax causale × V.")
        elif t == "scale":
            err(tag in ("score", "multi"), "Scale richiede punteggi Q × Kᵀ.")
        elif t == "mask":
            err(tag in ("score", "multi"), "la maschera causale richiede punteggi Q × Kᵀ.")
            state = ("causal" if tag == "score" else "masked", h, d)
        elif t == "softmax":
            err(tag in ("causal", "masked"), "inserisci la maschera causale prima di Softmax.")
            state = ("prob" if tag == "causal" else "weights", h, d)
        elif t in ("activation", "dropout", "identity"):
            err(tag in ("x", "h"), "serve un tensore di attivazioni.")
        if n.get("off"):
            err(
                t not in FIXED and state == parents[0] and tag in ("x", "h"),
                "esclusione possibile solo a forma invariata.",
            )
        states[i] = state
        kind, heads_out, width = state
        if kind in ("x", "logits"):
            shape = ["T", width]
        elif kind in ("h", "ht"):
            shape = [heads_out, "T", width] if kind == "h" else [heads_out, width, "T"]
        elif kind == "kt":
            shape = [width, "T"]
        else:
            shape = ([heads_out] if kind in ("multi", "masked", "weights") else []) + ["T", "T"]
        info[i] = dict(shape=shape, params=params, dim=d, heads=h, kind=kind)
        total += params
    require(
        total <= MAX_PARAMS,
        "Il progetto supera 32 milioni di parametri. Riduci vocabolario, dimensione o profondità.",
    )
    return dict(order=order, nodes=info, params=total)


def norm(x, kind):
    if kind == "rms":
        return x * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + 1e-5).to(x.dtype)
    return F.layer_norm(x, (x.size(-1),), eps=1e-5)


def activate(x, kind):
    return {"gelu": F.gelu, "relu": F.relu, "silu": F.silu, "swiglu": F.silu}[kind](x)


def causal(scores):
    n = scores.size(-1)
    future = torch.ones(n, n, dtype=torch.bool, device=scores.device).triu(1)
    return scores.masked_fill(future, float("-inf"))


def rotary(x):
    # Rotazioni sulle coppie pari/dispari, stessa frequenza per Q e K.
    ticks = torch.arange(x.size(-2), device=x.device, dtype=torch.float32)
    inv = torch.arange(0, x.size(-1), 2, device=x.device, dtype=torch.float32)
    angles = ticks[:, None] * (10000.0 ** (-inv / x.size(-1)))
    c, s = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * c - b * s, a * s + b * c], dim=-1).flatten(-2)


class Projection(nn.Linear):
    def __init__(self, inp, out):
        super().__init__(inp, out, bias=False)
        self.rank = 0

    def adapt(self, rank):
        self.weight.requires_grad_(False)
        self.rank = rank
        self.lora_a = nn.Parameter(self.weight.new_empty(rank, self.in_features))
        self.lora_b = nn.Parameter(self.weight.new_zeros(self.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x):
        y = F.linear(x, self.weight)
        if self.rank:
            y = y + F.linear(F.linear(x, self.lora_a), self.lora_b)
        return y


class Embedding(nn.Module):
    def __init__(self, config, vocab):
        super().__init__()
        self.dim = config["dim"]
        self.mode = config.get("position", "learned")
        self.token = nn.Embedding(vocab, self.dim)
        if self.mode == "learned":
            self.position = nn.Embedding(config["context"], self.dim)

    def forward(self, ids, emit):
        x = self.token(ids)
        if emit:
            x = emit("Token embedding", x, "hidden", "E[token_id]")
        p = torch.arange(ids.size(1), device=ids.device)
        if self.mode == "learned":
            x = x + self.position(p)
        elif self.mode == "sin":
            j = torch.arange(self.dim, device=ids.device)
            phase = p[:, None] * (10000.0 ** (-2 * (j // 2).float() / self.dim))
            x = x + torch.where(j % 2 == 0, phase.sin(), phase.cos()).to(x.dtype)
        if emit and self.mode in ("learned", "sin"):
            x = emit("Posizione", x, "hidden", "X = E + P")
        return x


class Attention(nn.Module):
    def __init__(self, d, n, position):
        super().__init__()
        self.heads = n.get("heads", 2)
        self.kv = n.get("kv", self.heads)
        self.width = d // self.heads
        self.rope = position == "rope"
        self.q = Projection(d, d)
        self.k = Projection(d, self.kv * self.width)
        self.v = Projection(d, self.kv * self.width)
        self.out = Projection(d, d)
        gate = torch.ones(1, self.heads, 1, 1)
        gate[:, n.get("mute", [])] = 0
        self.register_buffer("enabled", gate, persistent=False)

    def forward(self, x, emit):
        b, t, d = x.shape

        def shape(y):
            return y.view(b, t, -1, self.width).transpose(1, 2)

        q, k, v = shape(self.q(x)), shape(self.k(x)), shape(self.v(x))
        if self.rope:
            q, k = rotary(q), rotary(k)
        if emit:
            q = emit("Query", q, "heads", "Q = RoPE(X Wqᵀ)" if self.rope else "Q = X Wqᵀ")
            k = emit("Key", k, "heads", "K = RoPE(X Wkᵀ)" if self.rope else "K = X Wkᵀ")
            v = emit("Value", v, "heads", "V = X Wvᵀ")
        if self.kv != self.heads:
            k = k.repeat_interleave(self.heads // self.kv, dim=1)
            v = v.repeat_interleave(self.heads // self.kv, dim=1)
        dot = q @ k.transpose(-2, -1)
        if emit:
            dot = emit("Prodotto scalare", dot, "heads", "S = Q Kᵀ")
        masked = causal(dot / math.sqrt(self.width))
        weights = F.softmax(masked, dim=-1)
        mixed = (weights @ v) * self.enabled.to(v.dtype)
        if emit:
            emit("Scala e maschera", masked, "mask", "S / √dₖ + M")
            emit("Pesi di attenzione", weights, "attention", "A = softmax(S / √dₖ + M)")
            mixed = emit("Mix per testa", mixed, "heads", "H = (A V) × interruttore")
        y = self.out(mixed.transpose(1, 2).reshape(b, t, d))
        if emit:
            y = emit("Proiezione", y, "hidden", "Y = concat(H₁ … Hₙ) Wₒᵀ")
        return y


class FeedForward(nn.Module):
    def __init__(self, d, n):
        super().__init__()
        self.act = n.get("act", "silu")
        mid = d * n.get("ff", 2)
        self.up = Projection(d, mid)
        if self.act == "swiglu":
            self.gate = Projection(d, mid)
        self.down = Projection(mid, d)

    def forward(self, x, emit):
        h = self.up(x)
        if emit:
            h = emit("Espansione", h, "hidden", "U = X W₁ᵀ")
        a = activate(h, self.act)
        if self.act == "swiglu":
            a = a * self.gate(x)
        if emit:
            a = emit(
                self.act.upper(), a, "hidden", "f(U)" if self.act != "swiglu" else "SiLU(U) × (X Wgᵀ)"
            )
        y = self.down(a)
        if emit:
            y = emit("Uscita MLP", y, "hidden", "Y = A W₂ᵀ")
        return y


class Block(nn.Module):
    def __init__(self, d, n, config):
        super().__init__()
        self.n = n
        self.attn = Attention(d, n, config.get("position", "learned"))
        self.mlp = FeedForward(d, n)
        self.drop = nn.Dropout(config.get("dropout", 0))

    def forward(self, x, emit):
        residual = self.n.get("residual", True)
        for label, flag, module in [
            ("Attenzione", "noAttention", self.attn),
            ("MLP", "noMlp", self.mlp),
        ]:
            if self.n.get(flag):
                continue
            z = norm(x, self.n.get("norm", "layer"))
            if emit:
                z = emit("Norm · " + label, z, "hidden", "Norm(X)")
            y = self.drop(module(z, emit))
            x = x + y if residual else y
            if emit and residual:
                x = emit("Residuo · " + label, x, "hidden", "X + Y")
        return x


class GraphModel(nn.Module):
    def __init__(self, graph, vocab):
        super().__init__()
        self.graph = deepcopy(graph)
        self.info = validate(self.graph, vocab)
        self.nodes = {n["id"]: n for n in self.graph["nodes"]}
        self.ops = nn.ModuleDict()
        self.vocab = vocab
        for i in self.info["order"]:
            n = self.nodes[i]
            t = n["type"]
            d = self.info["nodes"][i]["dim"]
            if t == "embed":
                module = Embedding(graph, vocab)
            elif t == "head":
                module = Projection(d, vocab)
            elif t == "block":
                module = Block(d, n, graph)
            elif t == "attention":
                module = Attention(d, n, graph.get("position", "learned"))
            elif t == "mlp":
                module = FeedForward(d, n)
            elif t == "linear":
                module = Projection(d, n.get("width") or d)
            elif t == "dropout":
                module = nn.Dropout(graph.get("dropout", 0))
            else:
                module = nn.Identity()
            self.ops["n_" + i] = module

    def forward(self, ids, trace=None, edits=None):
        require(0 < ids.size(1) <= self.graph["context"], "Lunghezza oltre il contesto.")
        stash = {}
        for i in self.info["order"]:
            n = self.nodes[i]
            t = n["type"]
            module = self.ops["n_" + i]
            args = [stash[p] for p in n.get("inputs", [])]
            x = args[0] if args else ids
            emit = None
            if trace is not None:

                def emit(label, val, kind="hidden", formula="", node=i):
                    patch = (edits or {}).get(len(trace))
                    if patch is not None:
                        require(
                            kind not in ("attention", "mask", "prob"),
                            "Modifica Q o K prima della Softmax.",
                        )
                        index = tuple(patch["at"])
                        require(
                            len(index) == val.ndim - 1
                            and all(type(j) is int and 0 <= j < k for j, k in zip(index, val.shape[1:])),
                            "Cella non disponibile in questo passaggio.",
                        )
                        val = val.clone()
                        val[(0,) + index] = decimal(patch["value"], -10000, 10000, "Valore della cella")
                    trace.append((node, label, kind, formula, val.detach()))
                    return val

            if n.get("off"):
                y = x
            elif t in ("block", "attention", "mlp", "embed"):
                y = module(x, emit)
            elif t == "norm":
                y = norm(x, n.get("norm", "layer"))
            elif t == "add":
                y = x + args[1]
            elif t == "mul":
                y = x * args[1]
            elif t == "activation":
                y = activate(x, n.get("act", "silu"))
            elif t == "split":
                y = x.view(x.size(0), x.size(1), n.get("heads", 2), -1).transpose(1, 2)
            elif t == "merge":
                y = x.transpose(1, 2).flatten(2)
            elif t == "transpose":
                y = x.transpose(-2, -1)
            elif t == "matmul":
                y = x @ args[1]
            elif t == "scale":
                y = x / math.sqrt(self.info["nodes"][i]["dim"])
            elif t == "mask":
                y = causal(x)
            elif t == "softmax":
                y = F.softmax(x, dim=-1)
            else:
                y = module(x)
            if emit and (n.get("off") or t not in ("block", "attention", "mlp", "embed")):
                label = "Bypass" if n.get("off") else n.get("label", t)
                kind = {"head": "logits", "mask": "mask", "softmax": "attention"}.get(t, "hidden")
                y = emit(label, y, kind, "z = X Wᵀ" if t == "head" else t)
            stash[i] = y
        return y

    def merged(self):
        """Stato privo degli adattatori, direttamente caricabile con load_state_dict."""
        out = {k: v.detach().cpu().clone() for k, v in self.state_dict().items() if ".lora_" not in k}
        for name, mod in self.named_modules():
            if isinstance(mod, Projection) and mod.rank:
                out[name + ".weight"] += mod.lora_b.detach().cpu() @ mod.lora_a.detach().cpu()
        return out
