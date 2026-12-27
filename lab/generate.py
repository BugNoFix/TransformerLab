"""Generazione di un forward leggibile dal grafo validato. Nessun eval o exec nel server."""

from .network import validate


def python_source(graph, vocab):
    checked = validate(graph, vocab)
    nodes = {node["id"]: node for node in graph["nodes"]}
    var = {key: "x" + str(i) for i, key in enumerate(checked["order"])}
    code = [
        '"""Transformer Lab · forward generato dal progetto."""',
        "import math",
        "from torch.nn import functional as F",
        "from network import GraphModel, activate, causal, norm",
        "",
        "",
        "class Transformer(GraphModel):",
        "    def forward(self, ids, trace=None, edits=None):",
        "        if trace is not None or edits:",
        "            return super().forward(ids, trace, edits)",
        '        if not 0 < ids.size(1) <= self.graph["context"]:',
        '            raise ValueError("Contesto non valido")',
    ]
    for key in checked["order"]:
        n = nodes[key]
        op = f'self.ops["n_{key}"]'
        info = checked["nodes"][key]
        d = info["dim"]
        x, y = ([var[a] for a in n.get("inputs", [])] + ["ids", ""])[:2]
        kind = n["type"]
        if n.get("off"):
            expression = x
        elif kind in ("embed", "block", "attention", "mlp"):
            expression = f"{op}({x}, None)"
        elif kind in ("add", "mul", "matmul"):
            symbol = {"add": "+", "mul": "*", "matmul": "@"}[kind]
            expression = f"{x} {symbol} {y}"
        elif kind == "activation":
            expression = f'activate({x}, "{n.get("act", "silu")}")'
        elif kind == "norm":
            expression = f'norm({x}, "{n.get("norm", "layer")}")'
        elif kind == "split":
            expression = f"{x}.view(*{x}.shape[:2], {n.get('heads', 2)}, -1).transpose(1, 2)"
        elif kind == "merge":
            expression = f"{x}.transpose(1, 2).flatten(2)"
        elif kind == "transpose":
            expression = f"{x}.transpose(-2, -1)"
        elif kind == "scale":
            expression = f"{x} / math.sqrt({d})"
        elif kind == "mask":
            expression = f"causal({x})"
        elif kind == "softmax":
            expression = f"F.softmax({x}, dim=-1)"
        else:
            expression = f"{op}({x})"
        shape = " × ".join(map(str, info["shape"]))
        code.extend(["", f"        # {key} · {kind} · {shape}", f"        {var[key]} = {expression}"])
    code.append("        return " + var[checked["order"][-1]])
    return "\n".join(code) + "\n"
