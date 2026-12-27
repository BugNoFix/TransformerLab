import math
import tempfile
import unittest
from pathlib import Path

import torch

from lab.common import read_json, save_json
from lab.models import PROMPTS, GraphModel, default_graph, demo_weights
from lab.training import METHODS, inspect_spec
from lab.worker import Stop, Worker

torch.set_num_threads(1)


def case(method="scratch", **settings):
    g = default_graph()
    ds = "preferenze" if method == "dpo" else "capitali"
    if method == "selective":
        g["nodes"][1]["locked"] = [0]
        g["nodes"][2]["freeze"] = True
    t = dict(method=method, lr=0.007, epochs=4, batch=3, weightDecay=0.25, seed=17, probe=PROMPTS[4])
    t.update(settings)
    return dict(
        graph=g,
        base="demo",
        name="Test",
        tokenizer=dict(kind="model"),
        data=dict(sources=[dict(id=ds)], validation=13, test=13),
        training=t,
    )


class TrainingTests(unittest.TestCase):
    def setUp(self):
        sandbox = tempfile.TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        self.root = Path(sandbox.name)

    def worker(self, spec, folder="run", cls=Worker):
        path = self.root / folder
        save_json(path / "spec.json", spec)
        save_json(path / "meta.json", dict(id=folder))
        return cls(path)

    def test_all_training_methods(self):
        for method in METHODS:
            with self.subTest(method=method):
                w = self.worker(case(method), method)
                self.assertTrue(w.execute())
                r = read_json(w.folder / "meta.json")
                self.assertEqual(r["status"], "completed")
                self.assertEqual(r["step"], 8)
                self.assertEqual(r["checkpoint"], 8)
                for d in ("test", "validation"):
                    self.assertTrue(math.isfinite(r[d]["loss"]))
                self.assertTrue((w.folder / "weights.pt").is_file())
                self.assertFalse((w.folder / "cache").exists())
                if method == "lora":
                    self.assertLess(r["trainable"], r["params"])
                    g = GraphModel(w.model.graph, 15)
                    g.load_state_dict(torch.load(w.folder / "weights.pt", weights_only=True))
                    t = torch.tensor([[0, 9, 1, 2, 3]])
                    torch.testing.assert_close(g(t), w.model(t), atol=2e-5, rtol=1e-5)

    @unittest.skipUnless(
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available(), "GPU Metal non disponibile"
    )
    def test_mps_all_methods_and_checkpoint(self):
        for method in METHODS:
            with self.subTest(method=method):
                config = case(method, device="mps", epochs=1, batch=4)
                w = self.worker(config, method)
                self.assertTrue(w.execute())
                self.assertEqual(w.meta["step"], 2)
                self.assertTrue(math.isfinite(w.meta["test"]["loss"]))
                g = GraphModel(w.model.graph, w.tok.size).eval()
                g.load_state_dict(
                    torch.load(w.folder / "weights.pt", weights_only=True, map_location="cpu")
                )
                x = torch.tensor([[0, 9, 1, 2, 3]])
                with torch.no_grad():
                    torch.testing.assert_close(
                        g(x), w.model.eval()(x.to("mps")).cpu(), atol=1e-3, rtol=1e-3
                    )

    def test_freeze_head_and_whole_layer(self):
        w = self.worker(case("selective"))
        self.assertTrue(w.execute())
        original = demo_weights()
        after = w.model.merged()
        for name in original:
            if "n_l2." in name:
                self.assertTrue(torch.equal(original[name], after[name]))
            if "n_l1.attn" in name:
                axis = 1 if ".out." in name else 0
                self.assertTrue(
                    torch.equal(original[name].narrow(axis, 0, 4), after[name].narrow(axis, 0, 4))
                )
                self.assertFalse(
                    torch.equal(original[name].narrow(axis, 4, 4), after[name].narrow(axis, 4, 4))
                )

    def test_optimizers_and_schedules(self):
        for optimizer, scheduler in [("adam", "linear"), ("sgd", "cosine"), ("adamw", "constant")]:
            w = self.worker(case(optimizer=optimizer, scheduler=scheduler, warmup=2), optimizer)
            self.assertTrue(w.execute())
            self.assertLess(w.history[0]["lr"], w.history[1]["lr"])
            self.assertLessEqual(w.history[-1]["lr"], w.history[1]["lr"])

    def test_train_fresh_word_char_bpe(self):
        for kind in ["char", "word", "bpe"]:
            config = case()
            config["graph"]["context"] = 32
            config["tokenizer"] = dict(kind=kind, size=100)
            w = self.worker(config, kind)
            self.assertTrue(w.execute())
            self.assertEqual(w.meta["vocab"], w.tok.size)
            self.assertEqual(w.tok.spec["learned"], 6)
            self.assertEqual(w.meta["corpus"]["counts"], [6, 1, 1])

    def test_stop_and_replay_matches_uninterrupted(self):
        class StopAtThree(Worker):
            def optimize(self, batch):
                if self.step == 3:
                    raise Stop()
                return super().optimize(batch)

        for method in ("scratch", "selective", "lora"):
            sp = case(method, scheduler="cosine")
            sp["graph"]["dropout"] = 0.15
            full = self.worker(sp, "full" + method)
            self.assertTrue(full.execute())
            interrupted = self.worker(sp, "partial" + method, StopAtThree)
            self.assertTrue(interrupted.execute())
            self.assertEqual(interrupted.meta["status"], "stopped")
            self.assertEqual(interrupted.meta["step"], 3)
            resumed = Worker(interrupted.folder)
            self.assertTrue(resumed.execute())
            self.assertEqual(resumed.history, full.history)
            for k, v in full.model.merged().items():
                self.assertTrue(torch.equal(resumed.model.merged()[k], v), k)

    def test_stop_in_final_validation_honours_maxsteps(self):
        class StopEvaluating(Worker):
            def interrupt_eval(self):
                if self.step == self.total:
                    raise Stop()

        w = self.worker(case(maxSteps=3), cls=StopEvaluating)
        self.assertTrue(w.execute())
        self.assertEqual(w.meta["status"], "stopped")
        self.assertEqual(w.step, 3)
        saved = w.model.merged()
        resumed = Worker(w.folder)
        self.assertTrue(resumed.execute())
        self.assertEqual(resumed.step, 3)
        self.assertEqual(resumed.history[-1]["step"], 3)
        self.assertIsNotNone(resumed.history[-1]["val"])
        for k, v in saved.items():
            self.assertTrue(torch.equal(resumed.model.merged()[k], v))

    def test_limited_steps_and_invalid_setups(self):
        w = self.worker(case(maxSteps=2))
        self.assertTrue(w.execute())
        self.assertEqual(w.meta["step"], 2)
        for method in ["tune", "lora", "distill", "dpo"]:
            sp = case(method)
            sp["tokenizer"] = dict(kind="word")
            with self.assertRaises(ValueError):
                inspect_spec(sp)
        sp = case("dpo")
        sp["data"] = case()["data"]
        with self.assertRaises(ValueError):
            inspect_spec(sp)

    def test_preflight_before_large_preparation(self):
        sp = case("selective")
        sp["graph"] = default_graph()
        sp["graph"]["nodes"][-2]["freeze"] = True
        with self.assertRaisesRegex(ValueError, "modulo con pesi"):
            inspect_spec(sp)
        sp = case("lora")
        sp["graph"]["nodes"][1]["locked"] = [0]
        with self.assertRaisesRegex(ValueError, "LoRA"):
            inspect_spec(sp)
        sp = case()
        sp["data"] = dict(sources=[dict(id="sintetiche")])
        with self.assertRaisesRegex(ValueError, "15 parole"):
            inspect_spec(sp)
        sp["tokenizer"] = dict(kind="word", size=128)
        self.assertEqual(inspect_spec(sp)["rows"], 10_000_000)

    def test_demo_from_zero(self):
        sp = case(lr=0.025, smoothing=0.035, weightDecay=0.02, seed=37, epochs=165, batch=8)
        sp["data"].update(validation=0, test=0)
        w = self.worker(sp)
        self.assertTrue(w.execute())
        self.assertEqual(w.meta["step"], 165)
        self.assertEqual(w.meta["tokens"], 165 * 36)
        self.assertEqual(w.meta["probe"]["token"], "Madrid")
        self.assertGreater(w.meta["probe"]["prob"], 0.8)
        self.assertEqual(w.meta["match"]["loaded"], 0)
        self.assertIsNone(w.meta["test"])


if __name__ == "__main__":
    unittest.main()
