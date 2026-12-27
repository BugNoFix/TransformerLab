"""Processo isolato per un esperimento. I messaggi di controllo e gli snapshot sono atomici."""

import math
import os
import shutil
import sys
import time
import traceback
from contextlib import nullcontext
from pathlib import Path

import torch

from .common import check, key, now, read_json, save_json
from .corpus import Cache, prepare
from .data import Plan
from .models import RUNS, safety, source
from .tokenizer import Tokenizer
from .training import (
    config,
    enforce,
    evaluate,
    inspect_spec,
    learning_rate,
    objective,
    setup,
    tokenizer_config,
    train_tokenizer,
)


class Stop(Exception):
    pass


def atomic_save(data, path):
    tmp = path.with_suffix(".new")
    try:
        torch.save(data, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class Worker:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.meta = read_json(self.folder / "meta.json")
        self.spec = read_json(self.folder / "spec.json")
        self.control = self.folder / "control.json"
        self.last_control = None
        self.control_time = 0
        self.trained = False
        self.last_emit = 0
        self.started = time.monotonic()
        self.prior = 0
        self.pause_start = None
        self.cpu_time = time.process_time()
        self.clock_time = time.monotonic()

    def memory(self):
        usage = {}
        if sys.platform in ("linux", "darwin"):
            import resource

            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            usage["peak"] = int(rss * (1 if sys.platform == "darwin" else 1024))
        device = self.spec.get("training", {}).get("device", "cpu")
        if device == "cuda" and torch.cuda.is_available():
            usage["gpu"] = torch.cuda.memory_allocated()
        if (
            device == "mps"
            and hasattr(torch.mps, "current_allocated_memory")
            and torch.backends.mps.is_available()
        ):
            usage["gpu"] = torch.mps.current_allocated_memory()
        cpu = time.process_time()
        wall = time.monotonic()
        if wall - self.clock_time > 0.2:
            self.cpu_pct = round((cpu - self.cpu_time) / (wall - self.clock_time) * 100, 1)
            self.cpu_time = cpu
            self.clock_time = wall
        if hasattr(self, "cpu_pct"):
            usage["cpu"] = self.cpu_pct
        return usage

    def elapsed(self):
        return self.prior + (self.pause_start or time.monotonic()) - self.started

    def emit(self, status, stage, **updates):
        self.meta.update(
            resources=self.memory(),
            status=status,
            stage=stage,
            updated=now(),
            elapsed=round(self.elapsed(), 3),
            **updates,
        )
        save_json(self.folder / "meta.json", self.meta)
        self.last_emit = time.monotonic()

    def command(self, force=False):
        now_t = time.monotonic()
        if not force and now_t - self.control_time < 0.06:
            return None
        self.control_time = now_t
        if os.environ.get("TL_PARENT") and os.getppid() != int(os.environ["TL_PARENT"]):
            return "stop"
        if not self.control.exists():
            return None
        data = read_json(self.control)
        if data["time"] == self.last_control:
            return None
        self.last_control = data["time"]
        return data["action"]

    def notify(self, msg):
        cmd = self.command()
        if cmd == "stop":
            raise Stop()
        if cmd == "pause":
            self.pause_loop(False)
        if time.monotonic() - self.last_emit > 0.2:
            self.emit("preparing", msg)

    def snapshot(self):
        if not self.trained:
            return
        atomic_save(self.model.merged(), self.folder / "weights.pt")
        self.meta.update(checkpoint=self.step, available=True)
        state = dict(
            model=self.model.state_dict(),
            optimizer=self.optim.state_dict(),
            step=self.step,
            tokens=self.tokens,
            history=self.history,
            elapsed=self.elapsed(),
            rng=torch.get_rng_state(),
        )
        if self.t["device"] == "cuda":
            state.update(gpu_rng=torch.cuda.get_rng_state(), scaler=self.scaler.state_dict())
        if self.t["device"] == "mps" and hasattr(torch.mps, "get_rng_state"):
            state["gpu_rng"] = torch.mps.get_rng_state()
        atomic_save(state, self.folder / "checkpoint.pt")
        self.last_save = time.monotonic()

    def pause_loop(self, can_step):
        self.snapshot()
        self.pause_start = time.monotonic()
        if can_step:
            self.meta["probe"] = self.probe()
        self.emit("paused", "In pausa", canStep=can_step)
        while True:
            cmd = self.command(force=True)
            if cmd in ("resume", "step", "stop"):
                self.started += time.monotonic() - self.pause_start
                self.pause_start = None
                if cmd == "stop":
                    raise Stop()
                self.emit("running" if can_step else "preparing", "Ripresa", canStep=False)
                return cmd == "step" and can_step
            time.sleep(0.1)

    def init(self, plan):
        spec = self.spec
        t = self.t
        torch.set_num_threads(t["threads"])
        cache = self.folder / "cache"
        tokpath = self.folder / "tokenizer.json"
        if tokpath.exists():
            self.tok = Tokenizer(read_json(tokpath))
        else:
            tc = tokenizer_config(spec.get("tokenizer", {}))
            self.tok = (
                source(spec.get("base", "demo"), False)[1]
                if tc["kind"] == "model"
                else train_tokenizer(plan, tc, self.notify)
            )
            save_json(tokpath, self.tok.spec)
        ctx = spec["graph"]["context"]
        self.emit("preparing", "Codifica dei record", vocab=self.tok.size)
        info = prepare(plan, self.tok, ctx, cache, self.notify)
        self.train, self.val, self.test = [Cache(cache, j) for j in range(3)]
        self.per_epoch = math.ceil(self.train.n / t["batch"])
        self.total = self.per_epoch * t["epochs"]
        if t["maxSteps"]:
            self.total = min(self.total, t["maxSteps"])
        self.interval = max(1, math.ceil(self.total / 250))
        self.eval_period = max(1, math.ceil(self.total / 20))
        self.emit(
            "preparing",
            "Inizializzazione della rete",
            corpus=info,
            total=self.total,
            perEpoch=self.per_epoch,
        )
        batch = min(self.train.n, t["batch"]) * (2 if self.train.pref else 1)
        safety(spec["graph"], batch, ctx, self.tok.size, True)
        self.model, self.teacher, self.params, self.protected, count, self.optim, match = setup(
            spec, t, self.tok
        )
        if self.teacher is not None:
            safety(self.teacher.graph, batch, ctx, self.tok.size, True)
        self.meta.update(trainable=count, params=self.model.info["params"], match=match)
        self.scaler = (
            torch.cuda.amp.GradScaler(enabled=t["precision"] == "fp16")
            if t["device"] == "cuda"
            else None
        )
        self.step = 0
        self.tokens = 0
        self.history = []
        path = self.folder / "checkpoint.pt"
        if path.is_file():
            state = torch.load(path, map_location="cpu", weights_only=True)
            self.model.load_state_dict(state["model"])
            self.optim.load_state_dict(state["optimizer"])
            self.step, self.tokens, self.history = state["step"], state["tokens"], state["history"]
            self.prior = state["elapsed"]
            torch.set_rng_state(state["rng"])
            if t["device"] == "cuda":
                torch.cuda.set_rng_state(state["gpu_rng"])
                self.scaler.load_state_dict(state["scaler"])
            if t["device"] == "mps" and "gpu_rng" in state:
                torch.mps.set_rng_state(state["gpu_rng"])
            del state
        self.trained = True
        self.meta.update(step=self.step, tokens=self.tokens, history=self.history)
        self.last_save = time.monotonic()
        self.model.train()
        self.snapshot()

    def probe(self):
        text = self.t["probe"]
        if not text:
            return None
        try:
            prefix = ([2] if self.tok.special else []) + self.tok.encode(text)
            if not prefix:
                return None
            ids = torch.tensor([prefix[-self.model.graph["context"] :]], device=self.t["device"])
            self.model.eval()
            with torch.no_grad():
                probs = self.model(ids)[0, -1].softmax(-1)
                idx = int(probs.argmax())
                return dict(token=self.tok.vocab[idx], prob=float(probs[idx]))
        except ValueError as e:
            return dict(error=str(e))
        finally:
            self.model.train()

    def optimize(self, ids):
        t = self.t
        lr = learning_rate(t, self.step, self.total)
        for group in self.optim.param_groups:
            group["lr"] = lr
        x, y, nt = self.train.batch(ids, t["device"])
        self.optim.zero_grad(set_to_none=True)
        amp = (
            nullcontext()
            if t["precision"] == "fp32"
            else torch.autocast(
                "cuda", dtype=torch.float16 if t["precision"] == "fp16" else torch.bfloat16
            )
        )
        with amp:
            ref = self.teacher(x) if self.teacher is not None else None
            output = self.model(x)
            check(
                output.requires_grad,
                "I moduli attivi non ricevono gradienti. Verifica i blocchi e le teste congelate.",
            )
            loss, raw = objective(output, y, t, ref)
        value = float(loss.detach())
        check(math.isfinite(value), "Loss non finita. Riduci il learning rate o il batch.")
        if self.scaler:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optim)
        else:
            loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            self.params, t["clip"] or math.inf, error_if_nonfinite=not self.scaler
        )
        if self.scaler:
            self.scaler.step(self.optim)
            self.scaler.update()
        else:
            self.optim.step()
        enforce(self.protected)
        self.step += 1
        self.tokens += nt
        self.meta.update(
            step=self.step,
            tokens=self.tokens,
            lr=lr,
            loss=value,
            measure=float(raw),
            grad=float(grad) if math.isfinite(float(grad)) else None,
            epoch=math.ceil(self.step / self.per_epoch),
        )
        return value

    def record_metrics(self, evaluated):
        point = dict(
            step=self.step,
            loss=self.meta["loss"],
            lr=self.meta["lr"],
            grad=self.meta["grad"],
            val=(self.meta.get("validation") or {}).get("loss") if evaluated else None,
            measure=self.meta["measure"],
            probe=self.meta["probe"],
        )
        point["prob"] = (point["probe"] or {}).get("prob")
        self.history.append(point)

    def interrupt_eval(self):
        cmd = self.command()
        if cmd == "stop":
            raise Stop()
        if cmd == "pause":
            self.pause_loop(False)
        if cmd == "snapshot":
            self.snapshot()

    def run(self):
        t = self.t = config(self.spec.get("training", {}))
        plan = Plan(self.spec["data"])
        self.emit(
            "preparing", "Preparazione del tokenizer", error=None, method=t["method"], rows=plan.count
        )
        inspect_spec(self.spec)
        self.init(plan)
        self.emit("running", "Training in corso")
        speed_t = self.elapsed()
        speed_s = self.step
        speed_n = self.tokens
        single = self.pause_loop(True) if t["startPaused"] and self.step == 0 else False
        for epoch in range(self.step // self.per_epoch, t["epochs"]):
            if self.step >= self.total:
                break  # Arresto durante la valutazione finale con maxSteps entro un’epoca.
            start = self.step % self.per_epoch
            for ids in self.train.batches(
                t["batch"], t["seed"] + epoch, t["shuffle"], t["method"] == "curriculum", start
            ):
                cmd = self.command()
                if cmd == "stop":
                    raise Stop()
                if cmd == "snapshot":
                    self.snapshot()
                if cmd == "pause":
                    single = self.pause_loop(True)
                self.optimize(ids)
                final = self.step >= self.total
                log = self.step == 1 or self.step % self.interval == 0 or final or single
                ev = self.step % self.eval_period == 0 or final
                if ev:
                    self.meta["validation"] = evaluate(
                        self.model, self.teacher, t, self.val, self.interrupt_eval
                    )
                if log or ev:
                    self.meta["probe"] = self.probe()
                    self.record_metrics(ev)
                elapsed = self.elapsed() - speed_t
                if elapsed > 0.001:
                    self.meta.update(
                        rate=(self.tokens - speed_n) / elapsed,
                        eta=(self.total - self.step) * elapsed / max(1, self.step - speed_s),
                    )
                if not final and (
                    (t["saveEvery"] and self.step % t["saveEvery"] == 0)
                    or time.monotonic() - self.last_save >= 90
                ):
                    self.snapshot()
                if time.monotonic() - self.last_emit >= 0.25 or final:
                    self.emit("running", "Training in corso")
                if final:
                    break
                if single:
                    single = self.pause_loop(True)
            if self.step >= self.total:
                break
        if not self.history or self.history[-1]["step"] != self.step:
            # La validazione può essere stata interrotta dopo l’ultimo aggiornamento.
            self.meta["validation"] = evaluate(
                self.model, self.teacher, t, self.val, self.interrupt_eval
            )
            self.meta["probe"] = self.probe()
            self.record_metrics(True)
        self.emit("running", "Valutazione finale")
        test = evaluate(self.model, self.teacher, t, self.test, self.interrupt_eval)
        self.snapshot()
        del self.train, self.val, self.test
        shutil.rmtree(self.folder / "cache", ignore_errors=True)
        self.emit("completed", "Completato", test=test, eta=0, canStep=False)

    def execute(self):
        try:
            self.run()
        except (Stop, KeyboardInterrupt):
            self.snapshot()
            self.emit("stopped", "Interrotto", canStep=False)
        except Exception as exc:
            traceback.print_exc()
            self.emit(
                "error", "Errore di training", error=str(exc)[:1000] or type(exc).__name__, canStep=False
            )
            return False
        return True


if __name__ == "__main__":
    worker = Worker(RUNS / key(sys.argv[1]))
    sys.exit(0 if worker.execute() else 1)
