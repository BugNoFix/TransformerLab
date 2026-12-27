#!/bin/zsh
# Avvio locale da Finder. Il server e la coda di training restano legati al Terminale.
set -eu
cd "${0:A:h}"

function mostra_errore() {
    print -r -- "$1"
    print "Premi Invio per chiudere."
    read -r risposta
    exit 1
}

if [[ -x .venv/bin/python ]]; then
    interprete="$PWD/.venv/bin/python"
elif command -v python3 >/dev/null; then
    interprete="$(command -v python3)"
else
    mostra_errore "Installa Python 3.11 o 3.12 e riapri Avvia.command."
fi

if ! "$interprete" -B -c 'import sys; assert sys.version_info >= (3,9)' 2>/dev/null; then
    mostra_errore "Serve Python 3.9 o successivo. Consulta README.md."
fi

print "Verifica di Python, PyTorch e NumPy…"
if ! "$interprete" -B -c 'import torch,numpy; assert tuple(map(int,torch.__version__.split(".")[:2])) >= (2,2)' >/dev/null 2>&1; then
    print "Creo un ambiente locale e installo le dipendenze di requirements.txt."
    print "Per la prima installazione serve una connessione a Internet."
    [[ -x .venv/bin/python ]] || "$interprete" -m venv .venv || mostra_errore "Creazione dell’ambiente non riuscita."
    interprete="$PWD/.venv/bin/python"
    "$interprete" -m pip install -r requirements.txt || mostra_errore "Installazione non riuscita. Consulta README.md."
fi

if [[ "${1:-}" == "--check" ]]; then
    "$interprete" -B -c "from lab.training import devices; from lab.models import infer; print(devices(),infer({'prompt':'In Spagna la capitale è'})['top'][0])"
    exit 0
fi

"$interprete" -B app.py "$@" || mostra_errore "Controlla i messaggi qui sopra. Se il programma è già aperto, usa la finestra esistente."
