"""Un passo di discesa del gradiente su una matrice, con una copia usa e getta del modello."""

import torch

from .common import check, number
from .models import describe_weights, make, safety, select_weight, source, window
from .training import configure_weights


def preview_gradient(req):
    original, tok, weights = source(req.get("base", "demo"))
    graph = req.get("graph") or original
    seed = number(req.get("seed", 37), 0, 2**31 - 1, "Seed")
    lr = number(req.get("lr", 0.05), 1e-6, 1, "Learning rate", float)
    prompt = req.get("prompt", "")
    check(
        isinstance(prompt, str) and 0 < len(prompt) <= 8192,
        "Inserisci un prompt da 1 a 8.192 caratteri.",
    )
    prefix = ([tok.bos] if tok.special else []) + tok.encode(prompt)
    check(prefix, "Il prompt non contiene token.")
    ids = prefix[-graph["context"] :]
    safety(graph, 1, len(ids), tok.size, True)
    model, match = make(graph, tok, weights, seed)
    del weights
    model.eval()
    # Usiamo gli stessi vincoli del training, inclusi i blocchi sulle singole teste.
    configure_weights(model, {"method": "tune"})
    req = dict(req)
    req.setdefault("node", model.info["order"][-1])
    param_id, w, _ = select_weight(req, model)
    for p in model.parameters():
        if p is not w:
            p.requires_grad_(False)
    x = torch.tensor([ids])
    scores = model(x)[0, -1]
    log_probs = scores.log_softmax(-1)
    check(torch.isfinite(log_probs).all().item(), "Valori numerici non finiti. Verifica il grafo.")
    top = scores.detach().argsort(descending=True)[:20].tolist()
    target = req.get("target")
    if target is None:
        target = top[0]
    target = number(target, 0, tok.size - 1, "ID obiettivo")
    loss = -log_probs[target]
    if param_id.endswith(".weight") and param_id.split(".")[1][2:] == model.info["order"][-1]:
        if req.get("row") is None:
            req["row"] = target // 24 * 24
    if req.get("row") is None:
        req["row"] = 0
    result = describe_weights(req, model, tok, match)
    result["original"] = result.pop("matrix")
    gradient = torch.autograd.grad(loss, w, allow_unused=True)[0] if loss.requires_grad else None
    inactive = gradient is None
    if inactive:
        gradient = torch.zeros_like(w)
    check(torch.isfinite(gradient).all().item(), "Gradiente non finito.")
    with torch.no_grad():
        row, col = result["original"]["row"], result["original"]["col"]
        w.add_(gradient, alpha=-lr)
        new_loss = -model(x)[0, -1].log_softmax(-1)[target]
        check(torch.isfinite(new_loss).item(), "Aggiornamento non finito. Riduci il learning rate.")
        result.update(
            matrix=window(gradient.unsqueeze(0), 0, row, col),
            updated=window(w.unsqueeze(0), 0, row, col),
            inactive=inactive,
            target=target,
            token=tok.vocab[target],
            vocab=tok.size,
            top=[dict(id=i, token=tok.vocab[i]) for i in top],
            truncated=len(prefix) - len(ids),
            unknown=prefix.count(1) if tok.special else 0,
            before=float((-loss).exp()),
            after=float((-new_loss).exp()),
            loss=float(loss),
            newLoss=float(new_loss),
            lr=lr,
            norm=float(gradient.norm()),
            peak=float(gradient.abs().max()),
        )
    return result
