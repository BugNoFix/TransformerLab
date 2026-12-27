"""Tokenizer didattici esportabili. BPE su caratteri Unicode, con fusioni entro le parole."""

import heapq
import re
from collections import Counter, defaultdict
from functools import lru_cache

SPECIAL = ["<pad>", "<unk>", "<bos>", "<eos>"]
PIECE = re.compile(r" ?\w+| ?[^\s\w]|\s", re.UNICODE)
WORD = re.compile(r"\w+|[^\w\s]", re.UNICODE)
LIMIT_CHARS = 8_000_000


def units(text):
    for m in PIECE.finditer(text):
        s = m.group()
        for pos in range(0, len(s), 96):
            yield s[pos : pos + 96]


def merge(seq, pair, target):
    result = []
    i = 0
    while i < len(seq):
        if i + 1 < len(seq) and seq[i] == pair[0] and seq[i + 1] == pair[1]:
            result.append(target)
            i += 2
        else:
            result.append(seq[i])
            i += 1
    return result


class Tokenizer:
    def __init__(self, spec):
        self.spec = spec
        self.kind = spec["kind"]
        self.vocab = spec["vocab"]
        self.size = len(self.vocab)
        self.ids = {s: i for i, s in enumerate(self.vocab)}
        self.special = self.kind != "demo"
        self.unk = 1 if self.special else None
        self.bos = 2 if self.special else None
        self.eos = 3 if self.special else None
        self.ranks = {(a, b): (i, c) for i, (a, b, c, _) in enumerate(spec.get("merges", []))}
        self.encode_unit = lru_cache(maxsize=16384)(self._encode_unit)

    def _encode_unit(self, word):
        ids = [self.ids.get(ch, 1) for ch in word]
        while len(ids) > 1:
            best = min(
                (self.ranks.get(pair, (10**9, None)) for pair in zip(ids, ids[1:])), default=(0, None)
            )
            if best[1] is None:
                break
            a, b, target, _ = self.spec["merges"][best[0]]
            ids = merge(ids, (a, b), target)
        return tuple(ids)

    def encode(self, text, strict=False):
        if self.kind == "demo":
            result = []
            for w in text.split():
                if w not in self.ids:
                    raise ValueError(
                        f"«{w[:40]}» è fuori dal vocabolario del modello Capitali. Scegli una delle otto frasi o addestra un modello con il tuo tokenizer."
                    )
                result.append(self.ids[w])
        elif self.kind == "word":
            result = [self.ids.get(w, 1) for w in WORD.findall(text)]
        elif self.kind == "char":
            result = [self.ids.get(ch, 1) for ch in text]
        else:
            result = [i for word in units(text) for i in self.encode_unit(word)]
        if strict and 1 in result and self.special:
            raise ValueError("Il testo contiene token sconosciuti.")
        return result

    def decode(self, ids, skip_special=False):
        tokens = [self.vocab[i] for i in ids if not (self.special and skip_special and i in (0, 2, 3))]
        if self.kind == "demo":
            return " ".join(tokens)
        if self.kind == "word":
            return re.sub(r"\s+([.,!?;:])", r"\1", " ".join(tokens))
        return "".join(tokens)

    def sequence(self, text):
        ids = self.encode(text)
        return [2] + ids + [3] if self.special else ids

    def info(self, text="", offset=0, limit=120):
        ids = self.encode(text)
        return dict(
            kind=self.kind,
            size=self.size,
            vocab=self.vocab[offset : offset + limit],
            offset=offset,
            ids=ids,
            tokens=[self.vocab[i] for i in ids],
            decoded=self.decode(ids),
            unknown=ids.count(1) if self.special else 0,
            merges=[
                dict(a=self.vocab[a], b=self.vocab[b], c=self.vocab[c], freq=n)
                for a, b, c, n in self.spec.get("merges", [])
            ],
            learned=self.spec.get("learned", 0),
            chars=self.spec.get("chars", 0),
        )


def _bpe(pieces, vocab, size, notify):
    """Aggiornamenti locali delle frequenze, senza rileggere il corpus a ogni fusione."""
    lookup = {s: i for i, s in enumerate(vocab)}
    terms = []
    counts = []
    freq = Counter()
    refs = defaultdict(set)
    for text, n in pieces.items():
        if len(text) < 2 or any(ch not in lookup for ch in text):
            continue
        i = len(terms)
        ids = [lookup[c] for c in text]
        terms.append(ids)
        counts.append(n)
        for pair in zip(ids, ids[1:]):
            freq[pair] += n
            refs[pair].add(i)
    heap = [(-n, pair) for pair, n in freq.items() if n >= 2]
    heapq.heapify(heap)
    merges = []
    while len(vocab) < size and heap:
        neg, pair = heapq.heappop(heap)
        if -neg != freq[pair] or -neg < 2:
            continue
        a, b = pair
        token = vocab[a] + vocab[b]
        if token in lookup:
            target = lookup[token]
        else:
            target = len(vocab)
            lookup[token] = target
            vocab.append(token)
        merges.append([a, b, target, -neg])
        affected = set()
        for i in list(refs[pair]):
            old = terms[i]
            new = merge(old, pair, target)
            for p in zip(old, old[1:]):
                freq[p] -= counts[i]
                refs[p].discard(i)
                affected.add(p)
            for p in zip(new, new[1:]):
                freq[p] += counts[i]
                refs[p].add(i)
                affected.add(p)
            terms[i] = new
        for p in affected:
            if freq[p] >= 2:
                heapq.heappush(heap, (-freq[p], p))
        if notify and len(merges) % 25 == 0:
            notify(f"BPE · {len(merges)} fusioni")
    return merges


def fit(texts, kind="word", size=2048, sample=50000, notify=None):
    if kind not in ("word", "char", "bpe"):
        raise ValueError("Tokenizer non riconosciuto.")
    if not (8 <= size <= 32768) or (kind == "bpe" and size > 4096):
        raise ValueError("Vocabolario da 8 a 32.768 token, fino a 4.096 per BPE.")
    if not 1 <= sample <= 1_000_000:
        raise ValueError("Campione del tokenizer tra 1 e 1.000.000 di record.")
    freq = Counter()
    pieces = Counter()
    learned = chars = 0
    for text in texts:
        text = text[: LIMIT_CHARS - chars]
        chars += len(text)
        learned += 1
        if kind == "word":
            freq.update(WORD.findall(text))
        else:
            freq.update(text)
            if kind == "bpe":
                pieces.update(units(text))
        if learned % 10000 == 0 and notify:
            notify(f"Tokenizer · {learned:,} esempi".replace(",", "."))
        if learned >= sample or chars >= LIMIT_CHARS or len(freq) >= 250000 or len(pieces) >= 80000:
            break
    if learned == 0 or not freq:
        raise ValueError("Servono dati di training per costruire il vocabolario.")
    vocab = SPECIAL.copy() + [word for word, _ in freq.most_common(size - len(SPECIAL))]
    merges = _bpe(pieces, vocab, size, notify) if kind == "bpe" else []
    return Tokenizer(dict(kind=kind, vocab=vocab, merges=merges, learned=learned, chars=chars))
