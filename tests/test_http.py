"""End-to-end della API locale su porta effimera, con directory temporanea privata."""

import http.client
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

from tests.test_training import case

ROOT = Path(__file__).resolve().parents[1]


class HTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.server = subprocess.Popen(
            [sys.executable, "-B", "app.py", "--no-browser", "--port", "0"],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=dict(os.environ, TL_DATA_DIR=cls.tmp.name),
        )
        line = cls.server.stdout.readline().strip()
        if "http://127.0.0.1:" not in line:
            cls.server.terminate()
            cls.server.wait(timeout=5)
            cls.server.stdout.close()
            cls.tmp.cleanup()
            raise RuntimeError("Il test richiede una porta loopback locale. " + line)
        cls.port = urlsplit(line.split()[-1]).port

    @classmethod
    def tearDownClass(cls):
        cls.server.terminate()
        cls.server.wait(timeout=30)
        cls.server.stdout.close()
        cls.tmp.cleanup()

    def call(self, path, body=None, status=200, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        if headers is None:
            headers = {"X-Transformer-Lab": "1"}
        if isinstance(body, dict):
            body = json.dumps(body).encode()
        conn.request("GET" if body is None else "POST", path, body, headers)
        res = conn.getresponse()
        out = res.read()
        conn.close()
        self.assertEqual(res.status, status, out[:400])
        return (
            json.loads(out) if res.getheader("Content-Type", "").startswith("application/json") else out
        )

    def wait(self, route, condition, timeout=22):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            r = self.call(route)
            if condition(r):
                return r
            if r.get("run", r).get("status") == "error":
                self.fail(str(r)[:1000])
            time.sleep(0.06)
        self.fail("Timeout · " + str(r)[:1000])

    def test_boundaries(self):
        self.assertIn(b"Transformer Lab", self.call("/"))
        self.call("/api/state", headers={}, status=403)
        self.call(
            "/api/state", headers={"X-Transformer-Lab": "1", "Origin": "https://example.org"}, status=403
        )
        self.call("/../app.py", status=404)
        self.call("/api/train", dict(specs=[]), status=400)
        state = self.call("/api/state")
        self.assertEqual(state["maxRows"], 10_000_000)
        self.assertEqual(len(state["prompts"]), 8)

    def test_import_and_tokenizer(self):
        req = self.call(
            "/api/upload?fmt=txt&dedup=1&name=Test", b"alpha beta\nalpha beta\ngamma delta\n"
        )
        d = self.wait("/api/task/" + req["task"], lambda r: r["status"] == "done")["result"]
        self.assertEqual(d["rows"], 2)
        sp = case()
        sp.update(data={"sources": [{"id": d["id"]}]}, tokenizer={"kind": "bpe"})
        job = self.call("/api/fit", sp)
        t = self.wait("/api/task/" + job["task"], lambda r: r["status"] == "done")["result"]
        out = self.call("/api/tokenize", dict(id=t["id"], text="alpha beta"))
        self.assertEqual(out["decoded"], "alpha beta")
        sp["tokenizer"] = dict(kind="saved", id=t["id"])
        sp["graph"]["context"] = 24
        rid = self.call("/api/train", dict(specs=[sp]))["ids"][0]
        self.wait("/api/run/" + rid, lambda r: r["run"]["status"] == "completed")
        self.assertEqual(self.call("/api/infer", dict(base=rid, prompt="alpha"))["unknown"], 0)

    def test_graph_and_project(self):
        sp = case()
        sp["prompt"] = "In Italia la capitale è"
        self.assertEqual(self.call("/api/build", sp)["info"]["params"], 1304)
        sp["graph"] = self.call("/api/expand", dict(sp, id="l1"))["graph"]
        self.assertEqual(self.call("/api/infer", sp)["top"][0]["token"], "Roma")
        gradient = self.call("/api/gradient", sp)
        self.assertEqual(gradient["token"], "Roma")
        self.assertTrue(gradient["after"] > gradient["before"])
        saved = self.call("/api/project", sp)
        self.assertEqual(self.call("/api/project/" + saved["id"])["graph"], sp["graph"])
        data = self.call("/api/export", sp)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            self.assertIn("predict.py", z.namelist())
            self.assertNotIn("rows.txt", z.namelist())

    def test_queue_pause_step_stop_and_resume(self):
        first = case(startPaused=True, epochs=10)
        second = case("lora")
        a, b = self.call("/api/train", dict(specs=[first, second]))["ids"]

        def wait_status(ident, status, step=0):
            return self.wait(
                "/api/run/" + ident, lambda r: r["run"]["status"] == status and r["run"]["step"] >= step
            )["run"]

        self.assertEqual(wait_status(a, "paused")["step"], 0)
        self.assertEqual(wait_status(b, "queued")["step"], 0)
        self.call("/api/control", dict(id=a, action="step"))
        self.assertEqual(wait_status(a, "paused", 1)["step"], 1)
        self.call("/api/control", dict(id=a, action="stop"))
        self.assertEqual(wait_status(a, "stopped")["checkpoint"], 1)
        self.assertTrue(wait_status(b, "completed")["available"])
        self.call("/api/control", dict(id=a, action="resume"))
        done = wait_status(a, "completed")
        self.assertEqual(done["step"], done["total"])
        out = self.call("/api/infer", dict(base=a, prompt="In Germania la capitale è"))
        self.assertEqual(out["match"]["fresh"], [])


if __name__ == "__main__":
    unittest.main()
