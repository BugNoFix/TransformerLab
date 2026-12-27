"""Crea l’archivio del progetto, includendo soltanto i percorsi di distribuzione."""

import argparse
import os
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "TransformerLab"
PATTERNS = (
    ".gitattributes",
    ".gitignore",
    "Avvia.command",
    "app.py",
    "README.md",
    "requirements.txt",
    "docs/*.md",
    "docs/risultati.json",
    "examples/capitali.txt",
    "examples/capitali.json",
    "examples/animali.txt",
    "examples/animali.json",
    "examples/animali.npz",
    "examples/preferenze.jsonl",
    "lab/*.py",
    "lab/predict.py.in",
    "tests/*.py",
    "tools/*.py",
    "web/*.css",
    "web/*.js",
    "web/*.html",
    "web/*.svg",
)


def files():
    for pattern in PATTERNS:
        paths = sorted(ROOT.glob(pattern))
        if not paths:
            raise ValueError(f"Manca una risorsa · {pattern}")
        for path in paths:
            if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
                raise ValueError(f"File non valido · {path}")
            yield path


def build(out, replace=False):
    if out.exists() and not replace:
        raise FileExistsError(f"{out} esiste già. Scegli un altro percorso o usa --replace.")
    if out.suffix.lower() != ".zip":
        raise ValueError("La destinazione deve essere un file .zip")
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        tmp = Path(folder) / "archive.zip"
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=8) as z:
            for path in files():
                arc = NAME + "/" + path.relative_to(ROOT).as_posix()
                info = zipfile.ZipInfo(arc, (2026, 12, 27, 0, 0, 0))
                info.create_system = 3
                info.external_attr = (0o100755 if path.name == "Avvia.command" else 0o100644) << 16
                z.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=8)
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None:
                raise ValueError("Archivio non valido.")
            count = len(z.infolist())
        os.replace(tmp, out)
    print(f"{out} · {count} file · {out.stat().st_size} byte")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT.parent / (NAME + ".zip"))
    p.add_argument("--replace", action="store_true", help="Sostituisce l’archivio di destinazione")
    a = p.parse_args()
    build(a.out, a.replace)


if __name__ == "__main__":
    main()
