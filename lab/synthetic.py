"""Dieci milioni di frasi generate per indice. Nessun file di testo necessario."""

import random

COUNT = 10_000_000
DATASET = "sintetiche"


def sentence(i):
    # Permutazione di 10^7 combinazioni. Il moltiplicatore è coprimo con dieci milioni.
    n = (i * 3_417_779 + 71) % COUNT
    parts = []
    for choices in SLOTS:
        n, k = divmod(n, 10)
        parts.append(choices[k])
    parts.insert(5, "a")
    return " ".join(parts)


SLOTS = [
    s.split()
    for s in [
        "Luca Emma Ada Eva Maria Fabio Giovanni Andrea Sara Lucia",
        "compra vende ordina cerca consegna spedisce porta trova conserva trasporta",
        "due tre quattro cinque sei sette otto nove dieci venti",
        "tazze sedie scatole camicie barche scarpe biciclette penne borse matite",
        "rosse gialle azzurre verdi nere bianche grandi piccole nuove colorate",
        "Roma Venezia Bari Milano Bologna Torino Genova Napoli Firenze Palermo",
        "oggi domani spesso raramente sempre presto regolarmente talvolta quotidianamente settimanalmente",
    ]
]


# Ogni alternativa appare un milione di volte nel corpus completo.
# Sette spazi, la preposizione «a» e un carattere di fine riga.
TEXT_BYTES = 9 * COUNT + (COUNT // 10) * sum(
    len(word.encode("utf-8")) for slot in SLOTS for word in slot
)


def sample(take, seed=42):
    """Un segmento ciclico della permutazione, identificato dal seed dati."""
    offset = 0 if seed == 42 else random.Random(seed).randrange(COUNT)
    for j in range(take):
        yield sentence(j + offset)


def description():
    return dict(
        id=DATASET,
        name="Frasi sintetiche",
        rows=COUNT,
        bytes=TEXT_BYTES,
        kind="text",
        sample=list(sample(5)),
        builtin=True,
        generated=True,
        time=0,
    )
