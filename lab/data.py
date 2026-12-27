"""Importazione progressiva e campionamento riproducibile senza caricare il corpus in RAM."""

import csv
import json
import math
import random
import shutil
import sqlite3
from pathlib import Path

from . import synthetic
from .common import (
    EXAMPLES,
    HOME,
    MAX_LINE,
    MAX_ROWS,
    check,
    key,
    list_meta,
    now,
    number,
    read_json,
    save_json,
    uid,
)

csv.field_size_limit(MAX_LINE)
DATA = HOME / "datasets"
BUILTINS = {
    "capitali": ("Capitali europee", "capitali.txt"),
    "animali": ("Animali e versi", "animali.txt"),
    "preferenze": ("Preferenze · capitali", "preferenze.jsonl"),
}


def clean(text):
    return " ".join(text.split())


def entry(item, column=""):
    if isinstance(item, dict):
        if all(k in item for k in ("prompt", "chosen", "rejected")):
            fields = []
            for k in ("prompt", "chosen", "rejected"):
                check(
                    isinstance(item[k], str) and clean(item[k]), f"Campo {k} mancante nella preferenza."
                )
                fields.append(clean(item[k]))
            check(fields[1] != fields[2], "Le risposte preferita e scartata devono essere diverse.")
            return "\t".join(fields), "preference"
        names = [column] if column else ["text", "testo", "sentence", "frase", "content"]
        item = next((item[k] for k in names if k in item), None)
    check(isinstance(item, str), "Serve testo oppure un campo text, testo, sentence, frase o content.")
    return clean(item), "text"


def _json_array(f):
    """Decoder incrementale per array di stringhe od oggetti, con limite per record."""
    decoder = json.JSONDecoder()
    buf = ""
    ended = False

    def take():
        nonlocal buf, ended
        more = f.read(65536)
        if not more:
            ended = True
        buf += more

    def trim():
        nonlocal buf
        buf = buf.lstrip()
        while not buf and not ended:
            take()
            buf = buf.lstrip()

    trim()
    check(
        buf.startswith("["), "Un file JSON deve contenere un array. Per un oggetto per riga usa JSONL."
    )
    buf = buf[1:]
    trim()
    if not buf.startswith("]"):
        while True:
            while True:
                try:
                    item, pos = decoder.raw_decode(buf)
                    break
                except json.JSONDecodeError:
                    check(not ended and len(buf) <= MAX_LINE, "JSON non valido o record oltre 1 MiB.")
                    take()
            yield item
            buf = buf[pos:]
            trim()
            if buf.startswith("]"):
                break
            check(buf.startswith(","), "Separatore mancante nel file JSON.")
            buf = buf[1:]
            trim()
    buf = buf[1:]
    trim()
    check(not buf, "Contenuto imprevisto dopo la fine del file JSON.")


def _bounded_lines(f):
    while True:
        s = f.readline(MAX_LINE + 1)
        if not s:
            return
        check(len(s) <= MAX_LINE, "Riga troppo lunga. Dividi il documento in frasi da massimo 1 MiB.")
        yield s


def records(f, fmt, column=""):
    if fmt == "txt":
        for s in _bounded_lines(f):
            yield clean(s), "text"
    elif fmt == "jsonl":
        for i, line in enumerate(_bounded_lines(f), 1):
            if line.strip():
                try:
                    yield entry(json.loads(line), column)
                except ValueError as exc:
                    raise ValueError(f"Riga {i} · {exc}") from None
    elif fmt == "json":
        for item in _json_array(f):
            yield entry(item, column)
    elif fmt == "csv":
        lines = iter(_bounded_lines(f))
        first = next(lines, "")
        sep = max([",", ";", "\t"], key=first.count)
        import itertools

        for item in csv.DictReader(itertools.chain([first], lines), delimiter=sep):
            yield entry(item, column)
    else:
        raise ValueError("Formati supportati: TXT, CSV, JSON, JSONL.")


def ingest(source, name, fmt, column="", dedup=False, progress=None, dest=DATA):
    """Scrive un record per riga. La presenza di meta.json indica un import completo."""
    dataset_id = uid("d")
    folder = Path(dest) / dataset_id
    folder.mkdir(parents=True)
    db = None
    try:
        if dedup:
            db = sqlite3.connect(folder / "seen.sqlite")
            db.execute("PRAGMA journal_mode=OFF")
            db.execute("PRAGMA synchronous=OFF")
            db.execute("CREATE TABLE seen(t TEXT PRIMARY KEY) WITHOUT ROWID")
        n = duplicates = skipped = 0
        truncated = False
        kind = None
        sample = []
        with (folder / "rows.txt").open("wb", buffering=1024 * 1024) as out:
            for i, (text, tp) in enumerate(records(source, fmt, column), 1):
                if i % 25000 == 0 and progress:
                    progress(n)
                if not text:
                    skipped += 1
                    continue
                check("\x00" not in text, "Carattere nullo nel corpus. Verifica che sia UTF-8.")
                check(
                    kind is None or kind == tp,
                    "Misto di testo e preferenze. Importa i due file separatamente.",
                )
                kind = tp
                record = text.encode("utf-8")
                check(len(record) <= MAX_LINE, "Ogni record può occupare al massimo 1 MiB.")
                if db is not None:
                    if not db.execute("INSERT OR IGNORE INTO seen(t) VALUES(?)", (text,)).rowcount:
                        duplicates += 1
                        continue
                if n == MAX_ROWS:
                    truncated = True
                    break
                out.write(record + b"\n")
                n += 1
                if n <= 5:
                    sample.append(text[:300])
            size = out.tell()
        if db:
            db.close()
            db = None
            (folder / "seen.sqlite").unlink(missing_ok=True)
        check(n > 0, "Nessun record nel file. Controlla il contenuto e la colonna selezionata.")
        result = dict(
            id=dataset_id,
            name=(name.strip() or "Senza titolo")[:120],
            rows=n,
            bytes=size,
            sample=sample,
            kind=kind,
            duplicates=duplicates,
            skipped=skipped,
            truncated=truncated,
            time=now(),
            builtin=False,
        )
        save_json(folder / "meta.json", result)
        return result
    except BaseException:
        if db:
            db.close()
        shutil.rmtree(folder, ignore_errors=True)
        raise


def metadata(dataset_id, dest=DATA):
    dataset_id = key(dataset_id)
    if dataset_id == synthetic.DATASET:
        return synthetic.description()
    if dataset_id in BUILTINS:
        name, path = BUILTINS[dataset_id]
        path = EXAMPLES / path
        kind = "preference" if dataset_id == "preferenze" else "text"
        with path.open(encoding="utf-8") as f:
            lines = [t for t, _ in records(f, path.suffix[1:])]
        return dict(
            id=dataset_id,
            name=name,
            rows=len(lines),
            bytes=path.stat().st_size,
            kind=kind,
            sample=lines[:5],
            builtin=True,
            time=0,
        )
    path = Path(dest) / dataset_id / "meta.json"
    check(path.is_file(), "Dataset non disponibile in questa installazione.")
    return read_json(path)


def catalog():
    return [metadata(k) for k in BUILTINS] + [synthetic.description()] + list_meta(DATA)


def rows(dataset_id, dest=DATA):
    if dataset_id == synthetic.DATASET:
        yield from synthetic.sample(synthetic.COUNT)
    elif dataset_id in BUILTINS:
        path = EXAMPLES / BUILTINS[dataset_id][1]
        with path.open(encoding="utf-8") as f:
            for text, _ in records(f, path.suffix[1:]):
                yield text
    else:
        with (Path(dest) / key(dataset_id) / "rows.txt").open(
            encoding="utf-8", buffering=1024 * 1024
        ) as f:
            for line in f:
                yield line.rstrip("\n")


class Plan:
    """Sorgenti con quote esplicite. Una permutazione affine assegna split di misura esatta."""

    def __init__(self, config, dest=DATA):
        self.dest = dest
        self.seed = number(config.get("seed", 42), 0, 2**31 - 1, "Seed")
        self.sources = []
        kinds = set()
        sources = config.get("sources") or []
        check(isinstance(sources, list) and 0 < len(sources) <= 32, "Seleziona almeno un dataset.")
        seen = set()
        for src in sources:
            d = metadata(src["id"], dest)
            check(d["id"] not in seen, "Una sorgente è stata selezionata due volte.")
            seen.add(d["id"])
            take = number(src.get("take", d["rows"]), 1, d["rows"], "Numero di record")
            self.sources.append((d["id"], d["rows"], take))
            kinds.add(d["kind"])
        check(len(kinds) == 1, "Usa soltanto testo oppure soltanto preferenze.")
        self.kind = kinds.pop()
        self.count = sum(q for _, _, q in self.sources)
        check(self.count <= MAX_ROWS, "Il limite complessivo è 10 milioni di record.")
        val = number(config.get("validation", 0), 0, 90, "Validazione")
        test = number(config.get("test", 0), 0, 90, "Test")
        check(val + test < 100, "Lascia almeno l’1% dei dati al training.")
        nv = round(self.count * val / 100)
        nt = round(self.count * test / 100)
        check(nv + nt < self.count, "Troppi pochi dati. Riduci le percentuali di validazione o test.")
        self.sizes = [self.count - nv - nt, nv, nt]
        rng = random.Random(self.seed)
        self.a = rng.randrange(1, max(2, self.count))
        while math.gcd(self.count, self.a) != 1:
            self.a += 1
        self.b = rng.randrange(self.count)

    def iterate(self, progress=None):
        rng = random.Random(self.seed + 107)
        slot, scanned = self.b, 0
        for ds, total, take in self.sources:
            # Le frasi sintetiche sono già in ordine permutato e accessibili per indice.
            # Sui file fisici usiamo un campionamento uniforme senza sostituzione.
            if ds == synthetic.DATASET:
                source = synthetic.sample(take, self.seed)
                total = take
            else:
                source = rows(ds, self.dest)
            left = take
            for i, text in enumerate(source):
                scanned += 1
                if progress and scanned % 20000 == 0:
                    progress(scanned)
                if not left:
                    break
                if left < total - i and rng.randrange(total - i) >= left:
                    continue
                left -= 1
                split = 0 if slot < self.sizes[0] else (1 if slot < self.sizes[0] + self.sizes[1] else 2)
                yield split, text
                slot = (slot + self.a) % self.count
            check(left == 0, "Dataset incompleto o modificato durante la lettura.")
