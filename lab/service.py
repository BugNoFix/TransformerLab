"""API locale e coda seriale di esecuzione. Nessun servizio esterno e nessun codice utente eseguito."""

import os
import subprocess
import sys
import threading
import time
import traceback
from collections import deque

import torch

from . import data, models, training
from .common import (
    HOME,
    MAX_ROWS,
    ROOT,
    check,
    key,
    list_meta,
    now,
    read_json,
    save_json,
    uid,
)
from .gradients import preview_gradient
from .models import PROJECTS, PROMPTS, RUNS, TOKENS, default_graph

ACTIVE = {"queued", "preparing", "running", "paused", "stopping"}


def brief(r):
    return {k: v for k, v in r.items() if k not in ("history", "match")}


def get_run(ident):
    path = RUNS / key(ident)
    check((path / "meta.json").is_file(), "Esperimento non trovato.")
    return path


def send_control(folder, action):
    save_json(folder / "control.json", dict(action=action, time=time.time_ns()))


class Scheduler:
    def __init__(self):
        self.lock = threading.RLock()
        self.pending = deque()
        self.process = None
        self.current = None
        self.closed = False
        for r in list_meta(RUNS):
            if r["status"] in ACTIVE:
                r.update(status="stopped", stage="Sessione interrotta")
                save_json(RUNS / key(r["id"]) / "meta.json", r)

    def submit(self, specs):
        check(isinstance(specs, list) and 1 <= len(specs) <= 12, "Invia da 1 a 12 esperimenti.")
        with self.lock:
            check(len(self.pending) + len(specs) <= 32, "Coda piena. Attendi la fine degli esperimenti.")
            estimates = [training.inspect_spec(spec) for spec in specs]
            ids = []
            for spec, est in zip(specs, estimates):
                ident = uid("r")
                folder = RUNS / ident
                t = training.config(spec.get("training", {}))
                name = str(spec.get("name", "")).strip()[:96] or "Esperimento"
                spec.update(name=name, training=t)
                save_json(folder / "spec.json", spec)
                save_json(
                    folder / "meta.json",
                    dict(
                        id=ident,
                        time=now(),
                        updated=now(),
                        status="queued",
                        name=name,
                        stage="In coda",
                        step=0,
                        method=t["method"],
                        optimizer=t["optimizer"],
                        device=t["device"],
                        rows=est["rows"],
                        params=est["params"],
                        total=est["steps"],
                        available=False,
                    ),
                )
                self.pending.append(ident)
                ids.append(ident)
            self.start()
            return dict(ids=ids)

    def start(self):
        if self.process is not None or self.closed or not self.pending:
            return
        ident = self.pending.popleft()
        folder = RUNS / ident
        (folder / "control.json").unlink(missing_ok=True)
        with (folder / "process.log").open("ab") as log:
            self.process = subprocess.Popen(
                [sys.executable, "-B", "-m", "lab.worker", ident],
                start_new_session=True,
                cwd=str(ROOT),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=dict(os.environ, TL_DATA_DIR=str(HOME), TL_PARENT=str(os.getpid())),
            )
        self.current = ident
        threading.Thread(target=self.wait, args=(self.process, ident), daemon=True).start()

    def wait(self, proc, ident):
        code = proc.wait()
        with self.lock:
            path = RUNS / ident / "meta.json"
            r = read_json(path)
            if r["status"] in ACTIVE:
                r.update(
                    status="error",
                    stage="Interruzione",
                    error=f"Il processo si è fermato (codice {code}). Consulta process.log nella cartella della prova.",
                )
                save_json(path, r)
            self.current = None
            self.process = None
            self.start()

    def action(self, ident, action):
        with self.lock:
            folder = get_run(ident)
            r = read_json(folder / "meta.json")
            if action == "resume" and r["status"] in ("stopped", "error"):
                check(self.current != ident, "Processo in chiusura. Riprova tra un istante.")
                check(ident not in self.pending, "Esperimento già in coda.")
                r.update(status="queued", stage="In coda", error=None)
                save_json(folder / "meta.json", r)
                self.pending.append(ident)
                self.start()
            elif action == "stop" and ident in self.pending:
                self.pending.remove(ident)
                r.update(status="stopped", stage="Rimosso dalla coda")
                save_json(folder / "meta.json", r)
            else:
                check(
                    ident == self.current and r["status"] in ACTIVE,
                    "Nessuna esecuzione attiva per questo comando.",
                )
                check(action in ("pause", "step", "resume", "stop", "snapshot"), "Comando sconosciuto.")
                send_control(folder, action)
        return dict(ok=True)

    def shutdown(self):
        with self.lock:
            self.closed = True
            proc = self.process
            if self.current:
                send_control(RUNS / self.current, "stop")
            for ident in self.pending:
                path = RUNS / ident / "meta.json"
                r = read_json(path)
                r.update(status="stopped", stage="Sessione chiusa")
                save_json(path, r)
            self.pending.clear()
        if proc:
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=10)


class Service:
    def __init__(self):
        HOME.mkdir(exist_ok=True, parents=True)
        self.scheduler = Scheduler()
        self.tasks = {}
        self.lock = threading.Lock()
        self.analysis = threading.Lock()

    def background(self, fn):
        with self.lock:
            check(
                sum(t["status"] == "running" for t in self.tasks.values()) < 2,
                "Attendi la fine di una delle importazioni.",
            )
            if len(self.tasks) >= 120:
                finished = next((k for k, v in self.tasks.items() if v["status"] != "running"), None)
                if finished:
                    del self.tasks[finished]
            tid = uid("j")
            self.tasks[tid] = dict(status="running", message="Preparazione")

            def notify(msg):
                self.tasks[tid] = dict(status="running", message=msg)

            def do():
                try:
                    result = fn(notify)
                    self.tasks[tid] = dict(status="done", result=result)
                except Exception as e:
                    traceback.print_exc()
                    self.tasks[tid] = dict(status="error", error=str(e)[:1000])

            threading.Thread(target=do, daemon=True).start()
        return dict(task=tid)

    def upload(self, path, query):
        def ingest(notify):
            try:
                with path.open(encoding="utf-8-sig") as source:
                    return data.ingest(
                        source,
                        query.get("name", ""),
                        query.get("fmt", "txt"),
                        query.get("column", ""),
                        query.get("dedup") == "1",
                        lambda n: notify(f"{n:,} record importati".replace(",", ".")),
                    )
            finally:
                path.unlink(missing_ok=True)

        return self.background(ingest)

    def fit(self, req):
        def job(notify):
            cfg = training.tokenizer_config(req["tokenizer"])
            check(cfg["kind"] in ("bpe", "char", "word"), "Seleziona un tokenizer da addestrare.")
            tok = training.train_tokenizer(data.Plan(req["data"]), cfg, notify)
            ident = uid("t")
            meta = dict(
                id=ident,
                time=now(),
                kind=tok.kind,
                size=tok.size,
                learned=tok.spec["learned"],
                name=(str(req.get("name", "")).strip() or tok.kind.upper())[:80],
            )
            save_json(TOKENS / ident / "tokenizer.json", tok.spec)
            save_json(TOKENS / ident / "meta.json", meta)
            return meta

        return self.background(job)

    def get(self, route):
        if route == "state":
            return dict(
                datasets=data.catalog(),
                maxRows=MAX_ROWS,
                tokenizers=list_meta(TOKENS),
                runs=[brief(r) for r in list_meta(RUNS)],
                projects=list_meta(PROJECTS),
                prompts=PROMPTS,
                graph=default_graph(),
                animals=read_json(models.EXAMPLES / "animali.json")["spec"],
                devices=training.devices(),
                torch=str(torch.__version__),
                python=sys.version.split()[0],
                threads=os.cpu_count(),
                home=str(HOME),
            )
        if route == "runs":
            return dict(runs=[brief(r) for r in list_meta(RUNS)])
        kind, sep, ident = route.partition("/")
        if kind == "task":
            check(ident in self.tasks, "Attività non trovata.")
            return self.tasks[ident]
        if kind == "run":
            path = get_run(ident)
            return dict(run=read_json(path / "meta.json"), spec=read_json(path / "spec.json"))
        if kind == "project":
            return read_json(PROJECTS / key(ident) / "project.json")
        if kind == "model":
            graph, tok, _ = models.source(key(ident), False)
            return dict(graph=graph, kind=tok.kind, size=tok.size)
        raise KeyError("Risorsa non disponibile.")

    def post(self, route, req):
        if route == "build":
            return models.build(req)
        if route == "code":
            info = models.build(req)
            return dict(code=models.python_source(req["graph"], info["vocab"]))
        if route == "gradient":
            with self.analysis:
                return preview_gradient(req)
        if route == "weights":
            with self.analysis:
                return models.weights_view(req)
        if route == "infer":
            with self.analysis:
                return models.infer(req)
        if route == "expand":
            info = models.build(req)
            return dict(graph=models.expand(req["graph"], req["id"], info["vocab"]))
        if route == "tokenize":
            if req.get("id"):
                tok = models.Tokenizer(read_json(TOKENS / key(req["id"]) / "tokenizer.json"))
            else:
                tok = models.source(req.get("base", "demo"), False)[1]
            text = req.get("text", "")
            check(isinstance(text, str) and len(text) <= 8192, "Testo di prova fino a 8.192 caratteri.")
            offset = max(0, min(tok.size - 1, int(req.get("offset", 0))))
            return tok.info(text, offset)
        if route == "fit":
            return self.fit(req)
        if route == "project":
            check(isinstance(req.get("graph", {}).get("nodes"), list), "Progetto incompleto.")
            ident = key(req["id"]) if req.get("id") else uid("p")
            meta = dict(id=ident, name=(str(req.get("name", "")).strip() or "Progetto")[:96], time=now())
            save_json(PROJECTS / ident / "project.json", dict(req, **meta))
            save_json(PROJECTS / ident / "meta.json", meta)
            return meta
        if route == "estimate":
            return training.inspect_spec(req)
        if route == "train":
            return self.scheduler.submit(req["specs"])
        if route == "control":
            return self.scheduler.action(req["id"], req["action"])
        raise KeyError("Comando non disponibile.")
