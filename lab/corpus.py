"""Cache compatta su disco. Offset int64, token uint16, mini-batch a lunghezza dinamica."""

import math
import random
import shutil
import struct
from contextlib import ExitStack
from functools import lru_cache

import numpy as np
import torch

from .common import check, read_json, save_json


def prepare(plan, tok, context, folder, notify=None):
    folder.mkdir(exist_ok=True, parents=True)
    ready = folder / "ready.json"
    if ready.exists():
        return read_json(ready)
    preference = plan.kind == "preference"
    windows, positions, tokens = [0] * 3, [0] * 3, [0] * 3
    unknown = 0
    counts = [0] * 3

    @lru_cache(maxsize=8192)
    def encoded(text):
        if preference:
            prompt, pos, neg = text.split("\t")
            prefix = ([tok.bos] if tok.special else []) + tok.encode(prompt)
            suffixes = []
            for s in (pos, neg):
                out = tok.encode(" " + s if tok.kind in ("char", "bpe") else s)
                if tok.special:
                    out.append(tok.eos)
                check(0 < len(out) <= context, "Risposta DPO troppo lunga. Aumenta il contesto.")
                suffixes.append(out)
            check(
                prefix and suffixes[0] != suffixes[1], "Preferenze indistinguibili con questo tokenizer."
            )
            prefix = prefix[-(context + 1 - max(map(len, suffixes))) :]
            a, b = suffixes
            unk = (prefix.count(1) + a.count(1) + b.count(1)) if tok.special else 0
            return [(len(prefix), len(a), *prefix, *a, *b)], len(a) + len(b), unk
        ids = tok.sequence(text)
        check(len(ids) >= 2, "Serve almeno una coppia di token per esempio.")
        chunks = [ids[i : i + context + 1] for i in range(0, len(ids) - 1, context)]
        return chunks, len(ids) - 1, ids.count(1) if tok.special else 0

    def scan(n):
        if notify:
            notify(f"Lettura sorgenti · {n:,} righe".replace(",", "."))

    with ExitStack() as stack:
        files = []
        for j in range(3):
            pair = []
            for ext in ("idx", "bin"):
                pair.append(
                    stack.enter_context((folder / f"{j}.{ext}").open("wb", buffering=1024 * 1024))
                )
            files.append(pair)
        for n, (split, text) in enumerate(plan.iterate(scan), 1):
            idx, data = files[split]
            counts[split] += 1
            fn = encoded if len(text) <= 512 else encoded.__wrapped__
            chunks, nt, unk = fn(text)
            unknown += unk
            tokens[split] += nt
            for seq in chunks:
                idx.write(struct.pack("<Q", positions[split]))
                data.write(struct.pack(f"<{len(seq)}H", *seq))
                positions[split] += len(seq)
                windows[split] += 1
            if n % 20000 == 0:
                if notify:
                    notify(f"Codifica · {n:,} / {plan.count:,} frasi".replace(",", "."))
                if n % 100000 == 0:
                    check(
                        shutil.disk_usage(folder).free > 512 * 1024**2,
                        "Disco quasi pieno. Preparazione interrotta.",
                    )
        for j, (idx, _) in enumerate(files):
            idx.write(struct.pack("<Q", positions[j]))
    encoded.cache_clear()
    check(counts == plan.sizes, "Numero di record inatteso nella partizione.")
    info = dict(
        counts=counts,
        windows=windows,
        tokens=tokens,
        unknown=unknown,
        preference=preference,
        disk=sum(p.stat().st_size for p in folder.iterdir() if p.is_file()),
    )
    save_json(ready, info)
    return info


class Cache:
    def __init__(self, folder, split):
        info = read_json(folder / "ready.json")
        self.n = info["windows"][split]
        self.pref = info["preference"]
        self.index = np.memmap(folder / f"{split}.idx", mode="r", dtype="<u8")
        self.data = np.memmap(folder / f"{split}.bin", mode="r", dtype="<u2") if self.n else None

    def batch(self, ids, device="cpu"):
        offsets = self.index[ids].astype(np.int64)
        sizes = self.index[ids + 1].astype(np.int64) - offsets
        if self.pref:
            n = self.data[offsets].astype(np.int64)
            a = self.data[offsets + 1].astype(np.int64)
            b = sizes - 2 - n - a
            width = int((n + np.maximum(a, b)).max())
            k = np.arange(width)
            pos = offsets[:, None] + 2 + k
            pick = np.concatenate([pos, np.where(k < n[:, None], pos, pos + a[:, None])])
            valid = np.concatenate([n + a, n + b])[:, None]
            seq = self.data[np.where(k < valid, pick, 0)].astype(np.int64)
            target = np.where((k < valid) & (k >= np.tile(n, 2)[:, None]), seq, -100)
            seq = np.where(k < valid - 1, seq, 0)
        else:
            k = np.arange(sizes.max())
            ok = k < sizes[:, None]
            seq = self.data[np.where(ok, offsets[:, None] + k, 0)].astype(np.int64)
            target = np.where(ok, seq, -100)
            seq = np.where(k < sizes[:, None] - 1, seq, 0)
        x = torch.from_numpy(np.ascontiguousarray(seq[:, :-1])).to(device)
        y = torch.from_numpy(np.ascontiguousarray(target[:, 1:])).to(device)
        return x, y, int(np.count_nonzero(target[:, 1:] != -100))

    def batches(self, batch, seed, shuffle=True, curriculum=False, start=0):
        # Il blocco è multiplo di batch. Ordine casuale dei blocchi e permutazione interna.
        chunk = batch * max(1, 65536 // batch)
        count = math.ceil(self.n / chunk)
        order = list(range(count))
        if shuffle and count > 1:
            blocks = order[:-1]
            random.Random(seed).shuffle(blocks)
            order = blocks + [order[-1]]
        offset = 0
        for c in order:
            lo, hi = c * chunk, min(self.n, (c + 1) * chunk)
            steps = math.ceil((hi - lo) / batch)
            if offset + steps <= start:
                offset += steps
                continue
            ids = np.arange(lo, hi, dtype=np.int64)
            if shuffle:
                np.random.default_rng(seed + c * 104729).shuffle(ids)
            if curriculum:
                lengths = self.index[ids + 1] - self.index[ids]
                ids = ids[np.argsort(lengths, kind="stable")]
            for j in range(max(0, start - offset) * batch, len(ids), batch):
                yield ids[j : j + batch]
            offset += steps
