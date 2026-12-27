"""Ricrea entrambi gli esempi con lo stesso training usato dall'interfaccia."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def animals():
    from lab.network import default_graph

    graph = default_graph()
    graph.update(dim=32, context=24, position="rope")
    graph["nodes"][1:3] = [
        dict(
            id=f"b{i}",
            type="block",
            inputs=[f"b{i - 1}" if i > 1 else "input"],
            heads=4,
            kv=2,
            norm="rms",
            act="swiglu",
            ff=2,
        )
        for i in range(1, 5)
    ]
    graph["nodes"][-2]["inputs"] = ["b4"]
    return dict(
        name="Animali e versi",
        base="demo",
        graph=graph,
        seed=37,
        prompt="Ogni giorno il gatto",
        data=dict(sources=[dict(id="animali", take=960)], validation=10, test=10, seed=42),
        tokenizer=dict(kind="word", size=512, sample=50_000),
        training=dict(
            method="scratch",
            device="cpu",
            epochs=10,
            batch=32,
            lr=0.003,
            weightDecay=0.02,
            seed=37,
            clip=1,
            threads=1,
            smoothing=0,
            probe="Ogni giorno il gatto",
            evalBatches=32,
        ),
    )


def capitals():
    from lab.network import default_graph

    return dict(
        name="Capitali europee",
        base="demo",
        graph=default_graph(),
        seed=37,
        prompt="In Spagna la capitale è",
        data=dict(sources=[dict(id="capitali", take=8)], validation=0, test=0, seed=42),
        tokenizer=dict(kind="model"),
        training=dict(
            method="scratch",
            device="cpu",
            epochs=165,
            batch=8,
            lr=0.025,
            weightDecay=0.02,
            seed=37,
            clip=1,
            threads=1,
            smoothing=0.035,
            probe="In Spagna la capitale è",
        ),
    )


def train(name, spec, out):
    from lab.common import save_json
    from lab.worker import Worker

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        save_json(path / "spec.json", spec)
        save_json(path / "meta.json", {"id": name})
        w = Worker(path)
        if not w.execute():
            raise SystemExit(w.meta.get("error", "Errore di training"))
        out.mkdir(exist_ok=True, parents=True)
        stats = {k: w.meta[k] for k in ("params", "step", "tokens", "validation", "test", "probe")}
        data = dict(spec=spec, tokenizer=w.tok.spec, stats=stats)
        weights = w.model.merged()
        if name == "animali":
            np.savez_compressed(out / "animali.npz", **{k: v.numpy() for k, v in weights.items()})
        else:
            data.update(weights={k: v.tolist() for k, v in weights.items()})
        save_json(out / (name + ".json"), data)
        print(spec["name"], json.dumps(stats, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / ".local" / "esempi",
        help="Cartella di destinazione dei pesi e delle configurazioni",
    )
    args = parser.parse_args()
    train("capitali", capitals(), args.out)
    train("animali", animals(), args.out)
    print(f"Modelli e tokenizer salvati in {args.out}")


if __name__ == "__main__":
    main()
