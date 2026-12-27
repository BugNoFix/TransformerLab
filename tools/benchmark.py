"""Prova di scala riproducibile su frasi sintetiche, senza scaricare dati."""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--distinct", action="store_true", help="scrive e legge un TXT di combinazioni uniche"
    )
    p.add_argument("--rows", type=int, default=10000, help="da 8 a 10000000")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--steps", type=int, default=0, help="0 per tutta l’epoca")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--work-dir", type=Path)
    args = p.parse_args()
    if not (8 <= args.rows <= 10_000_000):
        p.error("Intervallo consentito 8 … 10000000.")
    with tempfile.TemporaryDirectory(dir=args.work_dir) as folder:
        os.environ["TL_DATA_DIR"] = folder
        from lab.common import read_json, save_json
        from lab.data import ingest
        from lab.models import RUNS, default_graph
        from lab.synthetic import sample
        from lab.worker import Worker

        lines = (ROOT / "examples/capitali.txt").read_text(encoding="utf-8").splitlines(True)

        class Corpus:
            pos = 0

            def readline(self, _):
                if self.pos >= args.rows:
                    return ""
                s = lines[self.pos % len(lines)]
                self.pos += 1
                return s

        txt = Path(folder) / "benchmark.txt"
        if args.distinct:
            with txt.open("w", encoding="utf-8") as f:
                f.writelines(text + "\n" for text in sample(args.rows))
            print("TXT creato", txt.stat().st_size, "byte", flush=True)
        start = time.monotonic()
        if args.distinct:
            with txt.open(encoding="utf-8") as f:
                data = ingest(f, "Benchmark", "txt")
            txt.unlink()
        else:
            data = ingest(Corpus(), "Benchmark", "txt")
        assert data["rows"] == args.rows
        seconds = time.monotonic() - start
        print(f"Importati {data['rows']:,} record in {seconds:.2f} s", flush=True)
        run = RUNS / "rtest"
        spec = dict(
            graph=default_graph(),
            base="demo",
            data=dict(sources=[dict(id=data["id"])]),
            tokenizer=dict(kind="model"),
            training=dict(
                method="scratch",
                lr=0.003,
                epochs=1,
                batch=args.batch,
                maxSteps=args.steps,
                threads=args.threads,
                saveEvery=5000,
                probe="In Spagna la capitale è",
            ),
        )
        if args.distinct:
            spec["graph"]["context"] = 10
            spec["tokenizer"] = dict(kind="word", size=128, sample=50000)
            spec["training"]["probe"] = "Luca porta due tazze rosse"
        save_json(run / "spec.json", spec)
        save_json(run / "meta.json", dict(id="rtest"))

        class LogWorker(Worker):
            def emit(self, status, stage, **updates):
                super().emit(status, stage, **updates)
                if time.monotonic() - getattr(self, "printed", 0) > 10 or status == "completed":
                    self.printed = time.monotonic()
                    print(stage, self.meta.get("step", 0), self.meta.get("tokens", 0), flush=True)

        if not LogWorker(run).execute():
            raise SystemExit(1)
        meta = read_json(run / "meta.json")
        assert meta["corpus"]["counts"] == [args.rows, 0, 0]
        if args.distinct and args.rows >= 50000:
            assert meta["corpus"]["unknown"] == 0
        if not args.steps:
            assert meta["tokens"] == meta["corpus"]["tokens"][0]
        total = {
            "distinct": args.distinct,
            "params": meta["params"],
            "unknown": meta["corpus"]["unknown"],
            "rows": args.rows,
            "batch": args.batch,
            "source_bytes": data["bytes"],
            "ingest_s": round(seconds, 3),
            "cache_bytes": meta["corpus"]["disk"],
            "worker_s": meta["elapsed"],
            "steps": meta["step"],
            "tokens": meta["tokens"],
            "rate": round(meta["rate"]),
            "loss": meta["loss"],
            "probe": meta["probe"],
        }
        if sys.platform in ("darwin", "linux"):
            import resource

            total["peak_MiB"] = round(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                / (2**20 if sys.platform == "darwin" else 1024),
                1,
            )
        print(json.dumps(total, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
