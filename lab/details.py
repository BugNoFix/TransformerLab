"""Scomposizione numerica di una cella letta dal forward effettivo della prova."""

import math

import torch

from .common import check


def explain(trace, step, at, model, tokens, vocab, edits):
    node_id, _, kind, _, output = trace[step]
    check(kind in ("attention", "prob"), "Seleziona un peso di attenzione o una probabilità finale.")
    check(
        isinstance(at, list)
        and len(at) == output.ndim - 1
        and all(type(n) is int and 0 <= n < m for n, m in zip(at, output.shape[1:])),
        "Indici fuori dalla matrice corrente.",
    )
    row, col = at[-2:]
    head = at[0] if len(at) == 3 else 0
    kv = head
    n = model.nodes[node_id]
    # Gli elementi della traccia includono eventuali interventi dell'utente.
    by_node = {node: (pos, t) for pos, (node, *_, t) in enumerate(trace[:step])}

    def prior(i):
        while i not in by_node:
            # Blocco con entrambi i sottolayer disattivati.
            i = model.nodes[i]["inputs"][0]
        return by_node[i]

    def view(x):
        return x[0, head] if x.ndim == 4 else x[0]

    def altered(index, coords):
        return index in edits and list(edits[index]["at"]) == coords

    if kind == "prob":
        # La riga i del peso PyTorch è il vettore associato al token i di uscita.
        left = prior(n["inputs"][0])[1][0, -1]
        right = model.ops["n_" + node_id].weight[col]
        raw_step, outs = prior(node_id)
        scores = outs[0, -1]
        raw = scores[col]
        changed = altered(raw_step, [len(tokens) - 1, col])
        names = [tokens[-1], vocab[col]]
        scale = 1
    elif n["type"] in ("block", "attention"):
        # Le Key di GQA sono condivise tra più Query. La traccia le salva prima della ripetizione.
        pieces = {s[1]: (j, s[4]) for j, s in enumerate(trace[:step]) if s[0] == node_id}
        q = pieces["Query"][1]
        k = pieces["Key"][1]
        kv = head // (q.size(1) // k.size(1))
        left, right = q[0, head, row], k[0, kv, col]
        raw_step, dots = pieces["Prodotto scalare"]
        raw = dots[0, head, row, col]
        scores = pieces["Scala e maschera"][1][0, head, row]
        changed = altered(raw_step, at)
        names = [tokens[row], tokens[col]]
        scale = math.sqrt(left.numel())
    else:
        # Stesso calcolo per le primitive collegate a mano o ottenute espandendo una testa.
        mask_id = n["inputs"][0]
        scores = view(prior(mask_id)[1])[row]
        parent = model.nodes[model.nodes[mask_id]["inputs"][0]]
        changed = False
        scaled = parent["type"] == "scale"
        if scaled:
            changed = altered(prior(parent["id"])[0], at)
            parent = model.nodes[parent["inputs"][0]]
        raw_step, dots = prior(parent["id"])
        raw = view(dots)[row, col]
        changed |= altered(raw_step, at)
        q_id, kt_id = parent["inputs"]
        left = view(prior(q_id)[1])[row]
        right = view(prior(kt_id)[1])[:, col]
        scale = math.sqrt(left.numel()) if scaled else 1
        names = [tokens[row], tokens[col]]

    # Softmax stabile. Sottrarre il massimo non cambia il rapporto.
    maximum = scores.max()
    weights = torch.exp(scores - maximum)
    denom = weights.sum()
    products = left * right
    check(
        torch.isfinite(products).all().item() and torch.isfinite(denom).item(),
        "Valori non finiti nella scomposizione.",
    )
    size = products.numel()
    limit = min(16, size)
    masked = torch.isneginf(scores[col]).item()
    return dict(
        kind=kind,
        names=names,
        at=at,
        head=head,
        kv=kv,
        size=size,
        terms=torch.stack((left, right, products), dim=1)[:limit].tolist(),
        rest=float(products[limit:].sum()),
        dot=float(products.sum()),
        raw=float(raw),
        scale=scale,
        changed=changed,
        masked=masked,
        score=None if masked else float(scores[col]),
        maximum=float(maximum),
        numerator=float(weights[col]),
        denominator=float(denom),
        count=len(scores),
        valid=int(torch.isfinite(scores).sum()),
        probability=float(output[(0,) + tuple(at)]),
    )
