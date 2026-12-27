#!/usr/bin/env python3
"""Transformer Lab · applicazione web solo su loopback."""

import argparse
import json
import mimetypes
import os
import shutil
import signal
import sys
import tempfile
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import torch

from lab import models
from lab.common import HOME, WEB, check
from lab.service import Service


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 32

    def __init__(self, port):
        super().__init__(("127.0.0.1", port), Handler)
        self.service = Service()
        self.url = "http://127.0.0.1:" + str(self.server_port)


class Handler(BaseHTTPRequestHandler):
    server_version = "TransformerLab/1.0"

    def log_message(self, fmt, *args):
        if getattr(self.server, "verbose", False):
            super().log_message(fmt, *args)

    def headers_for(self, mime, length, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; connect-src 'self'",
        )
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")

    def json(self, obj, status=200):
        data = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        self.headers_for("application/json; charset=utf-8", len(data), status)
        self.end_headers()
        self.wfile.write(data)

    def file(self, path, download=None):
        if not path.is_file():
            return self.json(dict(error="File non disponibile."), 404)
        mime = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        if path.suffix in (".js", ".mjs"):
            mime = "text/javascript"
        if path.suffix in (".js", ".mjs", ".css", ".html", ".txt"):
            mime += "; charset=utf-8"
        with path.open("rb") as f:
            self.headers_for(mime, os.fstat(f.fileno()).st_size)
            if download:
                self.send_header("Content-Disposition", f'attachment; filename="{download}"')
            self.end_headers()
            shutil.copyfileobj(f, self.wfile, length=256 * 1024)

    def receive(self, n, query):
        check(0 < n <= 8 * 1024**3, "Il file di importazione deve occupare da 1 byte a 8 GiB.")
        check(
            shutil.disk_usage(HOME).free > 2 * n + 256 * 1024**2,
            "Spazio su disco insufficiente per importare il file.",
        )
        path = None
        try:
            with tempfile.NamedTemporaryFile(dir=HOME, delete=False, suffix=".upload") as out:
                path = Path(out.name)
                while n:
                    part = self.rfile.read(min(n, 1024 * 1024))
                    check(part, "Upload incompleto.")
                    n -= len(part)
                    out.write(part)
            return self.server.service.upload(path, query)
        except BaseException:
            if path:
                path.unlink(missing_ok=True)
            raise

    def dispatch(self, post=False):
        u = urlsplit(self.path)
        port = self.server.server_port
        allowed = [f"127.0.0.1:{port}", f"localhost:{port}"]
        if self.headers.get("Host") not in allowed or self.headers.get("Origin") not in [None] + [
            "http://" + h for h in allowed
        ]:
            return self.json(dict(error="Richiesta solo locale."), 403)
        if u.path.startswith("/api/"):
            route = u.path[5:]
            if self.headers.get("X-Transformer-Lab") != "1":
                return self.json(dict(error="Usa l’interfaccia del laboratorio."), 403)
            if not post:
                return self.json(self.server.service.get(route))
            length = int(self.headers.get("Content-Length", 0))
            if route == "upload":
                query = {k: v[0] for k, v in parse_qs(u.query).items()}
                return self.json(self.receive(length, query))
            check(1 <= length <= 4 * 1024**2, "Dimensione della richiesta non valida.")
            req = json.loads(self.rfile.read(length))
            check(isinstance(req, dict), "Input JSON non valido.")
            if route == "export":
                with tempfile.TemporaryDirectory(dir=HOME) as d:
                    path = Path(d) / "modello.zip"
                    with self.server.service.analysis:
                        models.export_zip(req, path)
                    return self.file(path, "transformer-lab-modello.zip")
            return self.json(self.server.service.post(route, req))
        if post:
            return self.json(dict(error="Percorso non valido."), 404)
        target = (WEB / (u.path.lstrip("/") or "index.html")).resolve()
        if WEB not in target.parents:
            return self.json(dict(error="Percorso non valido."), 404)
        return self.file(target)

    def handle_route(self, post):
        try:
            self.dispatch(post)
        except (BrokenPipeError, ConnectionResetError):
            return
        except (ValueError, KeyError, TypeError, FileNotFoundError, IndexError) as exc:
            self.json(dict(error=str(exc)[:800]), 400)
        except Exception as exc:
            traceback.print_exc()
            self.json(dict(error=str(exc)[:800] or "Errore inatteso del laboratorio."), 500)

    def do_GET(self):
        self.handle_route(False)

    def do_POST(self):
        self.handle_route(True)


def instance_lock():
    # Due server con la stessa cartella potrebbero scambiarsi i checkpoint.
    HOME.mkdir(exist_ok=True, parents=True)
    lock = (HOME / "session.lock").open("a+b")
    try:
        if os.name == "posix":
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        elif os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        lock.close()
        sys.exit(
            "Transformer Lab usa già questa cartella. Apri il server attivo oppure imposta TL_DATA_DIR."
        )
    return lock


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8765, help="porta locale, 0 per porta libera")
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    instance = instance_lock()
    torch.set_num_threads(1)
    try:
        srv = Server(args.port)
    except OSError as exc:
        sys.exit(
            f"Impossibile avviare la porta {args.port}. {exc}. Controlla se Transformer Lab è già aperto."
        )
    srv.verbose = args.verbose
    print(
        f"Transformer Lab · {srv.url}\nDati locali · {HOME}\nCTRL+C per arrestare il laboratorio.",
        flush=True,
    )
    if not args.no_browser:
        threading.Timer(0.4, webbrowser.open, args=(srv.url,)).start()

    def close(signum, frame):
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, close)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("Salvataggio e chiusura…")
    finally:
        srv.service.scheduler.shutdown()
        srv.server_close()
        instance.close()


if __name__ == "__main__":
    main()
