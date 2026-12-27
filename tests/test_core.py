import io
import itertools
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import torch

from lab.common import MAX_ROWS, save_json
from lab.corpus import Cache, prepare
from lab.data import Plan, ingest, records, rows
from lab.models import (
    DEMO_TOK,
    PROMPTS,
    demo_weights,
    distribution,
    expand,
    export_zip,
    infer,
    make,
    safety,
)
from lab.network import GraphModel, default_graph, validate
from lab.tokenizer import Tokenizer, fit

torch.set_num_threads(1)


class DataTests(unittest.TestCase):
    def setUp(self):
        sandbox = tempfile.TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        self.root = Path(sandbox.name)

    def test_streaming_formats_and_dedup(self):
        examples = {
            "txt": "  uno due   \n\n uno due \n tre quattro",
            "csv": 'testo;id\nuno due;1\nuno due;2\n"tre\nquattro";3',
            "jsonl": '{"text":"uno due"}\n{"text":"uno due"}\n{"text":"tre quattro"}',
            "json": '[ "uno due", {"frase":"uno due"}, "tre quattro" ]',
        }
        for fmt, data in examples.items():
            d = ingest(io.StringIO(data), "demo", fmt, dedup=True, dest=self.root)
            self.assertEqual(d["duplicates"], 1)
            self.assertEqual(list(rows(d["id"], self.root)), ["uno due", "tre quattro"])
            self.assertFalse((self.root / d["id"] / "seen.sqlite").exists())

    def test_json_stream_boundary_and_failures(self):
        values = ["à" * 68000, "b" * 70000]
        self.assertEqual([x for x, _ in records(io.StringIO(json.dumps(values)), "json")], values)
        for text in ['["a",]', "[", "[1,2]", '{"text":"xx"}', '["x"]bad']:
            with self.assertRaises(ValueError):
                ingest(io.StringIO(text), "demo", "json", dest=self.root)
        self.assertFalse(list(self.root.glob("*/meta.json")))

    def test_plan(self):
        data = "".join(f"campione {i}\n" for i in range(127))
        d = ingest(io.StringIO(data), "demo", "txt", dest=self.root)
        cfg = dict(
            sources=[dict(id=d["id"], take=75), dict(id="capitali", take=5)],
            seed=4,
            validation=15,
            test=10,
        )
        p = Plan(cfg, self.root)
        self.assertEqual(p.sizes, [60, 12, 8])
        a = list(p.iterate())
        self.assertEqual(a, list(Plan(cfg, self.root).iterate()))
        self.assertNotEqual(a, list(Plan(dict(cfg, seed=5), self.root).iterate()))
        self.assertEqual(len(set(s for _, s in a)), 80)
        for j in range(3):
            self.assertEqual(sum(i == j for i, _ in a), p.sizes[j])

    def test_synthetic_source(self):
        from lab.synthetic import COUNT, DATASET, TEXT_BYTES, sample, sentence

        self.assertEqual(COUNT, MAX_ROWS)
        self.assertEqual(TEXT_BYTES, 516_000_000)
        self.assertEqual(len(set(sample(10000))), 10000)
        self.assertEqual(sentence(COUNT), sentence(0))
        cfg = dict(sources=[dict(id=DATASET, take=10000)], seed=42, validation=10, test=10)
        a = Plan(cfg, self.root)
        self.assertEqual(a.sizes, [8000, 1000, 1000])
        self.assertEqual(Plan(dict(sources=[dict(id=DATASET)])).count, MAX_ROWS)
        records = list(a.iterate())
        self.assertEqual([s for _, s in records], list(sample(10000)))
        self.assertNotEqual(records, list(Plan(dict(cfg, seed=1), self.root).iterate()))
        tok = fit((row for k, row in records if k == 0), "word", 128)
        self.assertEqual(tok.size, 75)
        self.assertEqual(prepare(a, tok, 10, self.root)["tokens"], [72000, 9000, 9000])
        self.assertFalse((self.root / DATASET).exists())

    def test_limit_without_large_fixture(self):
        self.assertEqual(MAX_ROWS, 10_000_000)
        save_json(self.root / "dtest" / "meta.json", dict(id="dtest", rows=MAX_ROWS, kind="text"))
        self.assertEqual(Plan({"sources": [{"id": "dtest"}]}, self.root).count, MAX_ROWS)
        with self.assertRaisesRegex(ValueError, "10 milioni"):
            Plan({"sources": [{"id": "dtest"}, {"id": "capitali"}]}, self.root)
        with self.assertRaises(ValueError):
            Plan({"sources": [{"id": "capitali", "take": 9}]})
        with self.assertRaises(ValueError):
            Plan({"sources": [{"id": "../data"}]})

    def test_windows_are_lossless(self):
        tok = fit(rows("capitali"), "word")
        p = Plan(dict(sources=[dict(id="capitali")]))
        info = prepare(p, tok, 3, self.root)
        self.assertGreater(info["windows"][0], 8)
        c = Cache(self.root, 0)
        all_targets = []
        for ids in c.batches(5, 10, shuffle=False):
            x, y, n = c.batch(ids)
            self.assertEqual(int((y != -100).sum()), n)
            all_targets.extend(y[y != -100].tolist())
        targets = [v for row in rows("capitali") for v in tok.sequence(row)[1:]]
        self.assertEqual(all_targets, targets)
        self.assertEqual(len(targets), info["tokens"][0])

    def test_dpo_only_completions(self):
        tok = Tokenizer(DEMO_TOK)
        plan = Plan(dict(sources=[dict(id="preferenze")]))
        prepare(plan, tok, 5, self.root)
        x, y, n = Cache(self.root, 0).batch(np.arange(8))
        self.assertEqual(n, 16)
        for i in range(8):
            self.assertTrue(torch.equal(x[i], x[i + 8]))
            self.assertNotEqual(y[i].max(), y[i + 8].max())

    def test_shuffle_and_resume_cross_chunks(self):
        c = Cache.__new__(Cache)
        c.n = 171001
        ids = np.concatenate(list(c.batches(67, 42)))
        self.assertTrue(np.array_equal(np.sort(ids), np.arange(c.n)))
        resumed = np.concatenate(list(c.batches(67, 42, start=1000)))
        self.assertTrue(np.array_equal(resumed, ids[67000:]))


class TokenTests(unittest.TestCase):
    def test_three_tokenizers(self):
        for kind in ["word", "char", "bpe"]:
            t = fit(rows("animali"), kind)
            for s in itertools.islice(rows("animali"), 12):
                self.assertEqual(t.decode(t.encode(s)), s)
            self.assertEqual(t.sequence("")[0], 2)
            self.assertEqual(t.encode("🐦"), [1])
            self.assertGreater(t.size, 10)

    def test_bpe_reproducible_and_lossless(self):
        text = " caffè! caffè, 🪴\n  alcun   1234"
        a = fit([text] * 8, "bpe", 128)
        b = fit([text] * 8, "bpe", 128)
        self.assertEqual(a.spec, b.spec)
        self.assertEqual(a.decode(a.encode(text)), text)
        self.assertGreater(len(a.ranks), 0)

    def test_unknown_in_closed_demo(self):
        with self.assertRaisesRegex(ValueError, "fuori dal vocabolario"):
            infer({"prompt": "In Portogallo la capitale è"})


class GraphTests(unittest.TestCase):
    def test_reference(self):
        expected = ["Roma", "Italia", "Parigi", "Francia", "Madrid", "Spagna", "Berlino", "Germania"]
        for prompt, y in zip(PROMPTS, expected):
            r = infer({"prompt": prompt})
            self.assertEqual(r["top"][0]["token"], y)
            self.assertEqual(r["info"]["params"], 1304)
            self.assertEqual(r["match"]["loaded"], 1304)
            self.assertAlmostEqual(sum(p["prob"] for p in r["top"]), 1, places=5)
        full = infer({"prompt": PROMPTS[4]})
        g = default_graph()
        g["nodes"][1]["mute"] = [0]
        r = infer({"prompt": PROMPTS[4], "graph": g})
        self.assertAlmostEqual(full["top"][0]["prob"], 0.94150, places=4)
        self.assertEqual(r["top"][0]["token"], "Parigi")
        self.assertAlmostEqual(r["top"][1]["prob"], 0.2571, places=4)

    def test_animals_checkpoint(self):
        r = infer(dict(base="animali", prompt="Ogni giorno il gatto"))
        self.assertEqual(r["top"][0]["token"], "miagola")
        self.assertGreater(r["top"][0]["prob"], 0.95)
        self.assertEqual(r["match"], {"loaded": 41024, "fresh": []})
        self.assertEqual(r["unknown"], 0)
        self.assertEqual(r["matrix"]["heads"], 4)

    def test_splitting_preserves_outputs(self):
        tok = Tokenizer(DEMO_TOK)
        g = expand(default_graph(), "l1", 15)
        g = expand(g, "l1_attention", 15)
        g = expand(g, "l2", 15)
        g = expand(g, "l2_attention", 15)
        model, matches = make(g, tok, demo_weights())
        self.assertFalse(matches["fresh"])
        baseline, _ = make(default_graph(), tok, demo_weights())
        for s in PROMPTS:
            ids = torch.tensor([tok.encode(s)])
            torch.testing.assert_close(model(ids), baseline(ids), atol=1e-6, rtol=1e-6)

    def test_second_expansion_of_previously_trained_graph(self):
        tok = Tokenizer(DEMO_TOK)
        graph = expand(default_graph(), "l1", 15)
        saved, _ = make(graph, tok, seed=361)
        expanded = expand(graph, "l1_attention", 15)
        model, match = make(expanded, tok, saved.merged())
        self.assertEqual(match["fresh"], [])
        x = torch.tensor([tok.encode(PROMPTS[4])])
        torch.testing.assert_close(saved(x), model(x))

    def test_all_64_ablations_finite(self):
        for flags in itertools.product((True, False), repeat=6):
            g = default_graph()
            for i in range(2):
                layer = g["nodes"][i + 1]
                layer["noMlp"] = flags[3 * i + 2]
                layer["mute"] = [h for h in range(2) if flags[3 * i + h]]
            m, _ = make(g, Tokenizer(DEMO_TOK), demo_weights())
            v = m(torch.tensor([[0, 9, 1, 2, 3]]))
            self.assertTrue(torch.isfinite(v).all())

    def test_causality_all_configs(self):
        for pos in ["rope", "learned", "sin", "none"]:
            for kv in [1, 2, 4]:
                g = default_graph()
                g["position"] = pos
                g["nodes"][1].update(heads=4, kv=kv, act="swiglu", norm="rms")
                model = GraphModel(g, 15).eval()
                inp = torch.tensor([[0, 8, 1, 2, 3], [0, 8, 1, 5, 10]])
                y = model(inp)
                torch.testing.assert_close(y[0, :3], y[1, :3])
                self.assertEqual(model.info["params"], sum(p.numel() for p in model.parameters()))

    def test_invalid_graphs_fail_before_training(self):
        for patch in [
            dict(heads=3),
            dict(kv=3),
            dict(inputs=["l2"]),
            dict(inputs=["missing"]),
            dict(type="unknown"),
        ]:
            g = default_graph()
            g["nodes"][1].update(patch)
            with self.assertRaises(ValueError):
                validate(g, 15)
        g = expand(expand(default_graph(), "l1", 15), "l1_attention", 15)
        mask = next(n for n in g["nodes"] if n["type"] == "mask")
        mask["type"] = "identity"
        with self.assertRaises(ValueError):
            GraphModel(g, 15)
        with self.assertRaises(ValueError):
            safety(default_graph(), 2048, 1024, 32768, True)

    def test_explained_cells(self):
        req = dict(prompt=PROMPTS[4])
        r = infer(req)
        lid = len(r["steps"]) - 1
        a = infer(dict(req, step=lid, explain=[0, 13]))["detail"]
        self.assertEqual(a["names"], ["è", "Madrid"])
        self.assertAlmostEqual(sum(v[0] * v[1] for v in a["terms"]), a["raw"], places=5)
        self.assertAlmostEqual(a["numerator"] / a["denominator"], r["top"][0]["prob"], places=6)
        b = infer(dict(req, explain=[0, 4, 1]))["detail"]
        self.assertEqual(b["names"], ["è", "Spagna"])
        self.assertEqual(b["valid"], 5)
        self.assertAlmostEqual(b["dot"] / 2, b["score"], places=6)
        self.assertAlmostEqual(b["numerator"] / b["denominator"], b["probability"], places=6)
        c = infer(dict(req, explain=[0, 1, 4]))["detail"]
        self.assertTrue(c["masked"])
        self.assertEqual(c["probability"], 0)
        self.assertIsNone(c["score"])
        g = expand(expand(default_graph(), "l1", 15), "l1_attention", 15)
        d = infer(dict(req, graph=g, explain=[0, 4, 1]))["detail"]
        self.assertEqual(d, b)
        changed = infer(
            dict(req, step=lid, explain=[0, 13], edits={str(lid - 1): dict(at=[4, 13], value=-20)})
        )["detail"]
        self.assertEqual(changed["raw"], -20)
        self.assertTrue(changed["changed"])
        with self.assertRaises(ValueError):
            infer(dict(req, explain=[0, -1, 4]))

    def test_explained_grouped_attention(self):
        req = dict(base="animali", prompt="Ogni giorno il gatto")
        g = infer(dict(req, explain=[3, 4, 1]))["detail"]
        self.assertEqual(g["kv"], 1)
        self.assertAlmostEqual(g["dot"], g["raw"], places=5)
        result = infer(req)
        choice = result["top"][0]
        detail = infer(dict(req, step=len(result["steps"]) - 1, explain=[0, choice["id"]]))["detail"]
        self.assertEqual(len(detail["terms"]), 16)
        self.assertAlmostEqual(
            sum(t[2] for t in detail["terms"]) + detail["rest"], choice["logit"], places=5
        )

    def test_patch_does_not_change_weights(self):
        req = dict(prompt=PROMPTS[4])
        r = infer(req)
        k = next(i for i, s in enumerate(r["steps"]) if s["kind"] == "logits")
        modified = infer(dict(req, step=k, edits={str(k): dict(at=[4, 11], value=80)}))
        self.assertEqual(modified["before"]["token"], "Madrid")
        self.assertEqual(modified["top"][0]["token"], "Roma")
        self.assertEqual(infer(req)["top"], r["top"])

    def test_weight_cells_and_model_code(self):
        from lab.models import python_source, weights_view

        r = weights_view(dict(base="demo", node="output"))
        self.assertEqual(r["labels"][13], "Madrid")
        self.assertEqual(r["params"], 120)
        self.assertEqual(r["matrix"]["cols"], 8)
        self.assertIn("x4 = self.ops", python_source(default_graph(), 15))

    def test_gradient_matches_analytic_head(self):
        from lab.gradients import preview_gradient

        req = dict(prompt=PROMPTS[4])
        original = infer(req)
        g = preview_gradient(req)
        self.assertEqual(g["token"], "Madrid")
        self.assertLess(g["newLoss"], g["loss"])
        self.assertGreater(g["after"], g["before"])
        position = (
            original["steps"].index(next(s for s in original["steps"] if s["kind"] == "logits")) - 1
        )
        hidden = infer(dict(req, step=position))["matrix"]["values"][-1]
        for j, h in enumerate(hidden):
            grad = g["matrix"]["values"][13][j]
            old = g["original"]["values"][13][j]
            self.assertAlmostEqual(grad, (g["before"] - 1) * h, places=5)
            self.assertAlmostEqual(g["updated"]["values"][13][j], old - g["lr"] * grad, places=5)
        self.assertEqual(infer(req)["top"], original["top"])
        graph = default_graph()
        graph["nodes"][-1]["freeze"] = True
        frozen = preview_gradient(dict(req, graph=graph))
        self.assertEqual(frozen["before"], frozen["after"])
        self.assertTrue(frozen["inactive"])
        graph["nodes"][1]["locked"] = [0]
        group = preview_gradient(dict(req, graph=graph, selected="ops.n_l1.attn.q.weight"))
        self.assertEqual(sum(abs(e) for row in group["matrix"]["values"][:4] for e in row), 0)
        self.assertGreater(group["norm"], 0)

    def test_sampling(self):
        ids, p = distribution(torch.tensor([1.0, 2.0, 3.0]), 1, 1, 1)
        self.assertEqual(int(ids[0]), 2)
        self.assertEqual(float(p[0]), 1.0)
        req = dict(prompt=PROMPTS[2], sampling=True, sampleSeed=51, temp=3, generate=12)
        self.assertEqual(infer(req)["chain"], infer(req)["chain"])

    def test_export_independent(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "export.zip"
            g = expand(expand(default_graph(), "l1", 15), "l1_attention", 15)
            export_zip(dict(base="demo", prompt=PROMPTS[4], graph=g), path)
            with zipfile.ZipFile(path) as z:
                self.assertIsNone(z.testzip())
                z.extractall(folder)
            p = subprocess.run(
                [sys.executable, "-B", "predict.py"],
                cwd=folder,
                text=True,
                capture_output=True,
                timeout=60,
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("Madrid", p.stdout.splitlines()[0])


if __name__ == "__main__":
    unittest.main()
