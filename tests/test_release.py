"""Controlli di portabilità del progetto e dell'esportazione di un modello."""

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from lab.models import export_zip

ROOT = Path(__file__).resolve().parents[1]


class ReleaseTests(unittest.TestCase):
    def test_distribution_contents(self):
        with tempfile.TemporaryDirectory() as t:
            output = Path(t) / "progetto di prova.zip"
            subprocess.run(
                [sys.executable, "-B", "tools/package.py", "--out", str(output)],
                cwd=ROOT,
                capture_output=True,
                check=True,
                timeout=30,
            )
            with zipfile.ZipFile(output) as archive:
                self.assertIsNone(archive.testzip())
                names = archive.namelist()
                self.assertEqual(len(names), len(set(names)))
                for filename in names:
                    path = Path(filename)
                    self.assertEqual(path.parts[0], "TransformerLab")
                    self.assertFalse(set(path.parts) & {".git", "..", ".local", ".venv", "__pycache__"})
                    self.assertNotIn(
                        path.suffix, {".pt", ".pth", ".sqlite", ".upload", ".log", ".bin", ".zip"}
                    )
                    self.assertEqual(archive.read(filename), ROOT.joinpath(*path.parts[1:]).read_bytes())
                for name in (
                    "app.py",
                    ".gitignore",
                    "web/main.js",
                    "examples/animali.npz",
                    "examples/capitali.json",
                    "lab/predict.py.in",
                    "README.md",
                ):
                    self.assertIn("TransformerLab/" + name, names)
                self.assertTrue(
                    archive.getinfo("TransformerLab/Avvia.command").external_attr >> 16 & 0o111
                )

    def test_documentation_links(self):
        for source in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
            for link in re.findall(r"\]\(([^)]+)\)", source.read_text(encoding="utf-8")):
                if not link.startswith(("http://", "https://", "#")):
                    self.assertTrue((source.parent / link).exists(), f"{source.name} · {link}")

    def test_export_of_grouped_attention(self):
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / "modello.zip"
            export_zip(dict(base="animali", prompt="Ogni giorno il gatto"), path)
            with zipfile.ZipFile(path) as z:
                cfg = json.loads(z.read("model.json"))
                self.assertEqual(cfg["graph"]["position"], "rope")
                self.assertEqual(cfg["transfer"]["fresh"], [])
                self.assertNotIn("animali.txt", z.namelist())
                z.extractall(t)
            clean_env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "TL_DATA_DIR")}
            result = subprocess.run(
                [sys.executable, "-B", "predict.py"],
                cwd=t,
                env=clean_env,
                capture_output=True,
                check=True,
                text=True,
                timeout=60,
            )
            self.assertIn("miagola", result.stdout.splitlines()[0])


if __name__ == "__main__":
    unittest.main()
