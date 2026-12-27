# Transformer Lab

Un laboratorio locale in italiano per costruire, addestrare e smontare un piccolo Transformer. Il grafo che disegni diventa un modello PyTorch. Puoi spegnere una testa, cambiare una cella e seguire il risultato fino alla probabilità della prossima parola.

**[Guida pratica](docs/guida.md)** · **[Com’è fatto il motore](docs/architettura.md)** · **[Prova con 10 milioni di frasi](docs/benchmark.md)**

## Avvio sul Mac

1. Estrai l’archivio, se necessario, in una cartella in cui puoi scrivere.
2. Fai doppio clic su **Avvia.command**. Al primo avvio, se servono PyTorch o NumPy, lo script crea `.venv` dentro il progetto e scarica le dipendenze da PyPI.
3. Si apre il browser all’indirizzo locale [127.0.0.1:8765](http://127.0.0.1:8765). Lascia aperto il Terminale mentre lavori. Per fermare il server premi **Ctrl+C** in quella finestra.

Se preferisci il Terminale, entra nella cartella con `cd` e digita `zsh Avvia.command`. Con `zsh Avvia.command --check` controlli le dipendenze, i dispositivi e la prima previsione.

Servono Python 3.9 o successivo, una versione di PyTorch compatibile con il tuo sistema e un browser recente. Per una nuova installazione puoi usare Python 3.11 o 3.12. Una volta installate le dipendenze il laboratorio funziona offline. I due piccoli modelli di esempio sono inclusi.

## Il primo esperimento

Apri **Progetti → Capitali europee**. Con il prompt `In Spagna la capitale è`, prova a spegnere **Testa 1** del **Blocco 1** in **Architettura**.

| Configurazione | Primo token | Probabilità di Madrid |
| --- | --- | ---: |
| Tutte le teste attive | Madrid | 94,15% |
| Prima testa del primo blocco spenta | Parigi | 25,71% |

Riaccendi la testa. In **Inferenza** clicca su **Madrid**. Puoi verificare gli otto prodotti, il punteggio finale di circa 6,17559 e il denominatore della Softmax. In **Tensori** clicca su una percentuale della matrice di attenzione per vedere come si confrontano Query e Key.

Le otto frasi sulle capitali sono anche le frasi di addestramento. Le risposte corrette mostrano cosa ha memorizzato la rete. Per studiare esempi tenuti fuori dal training, apri **Progetti → Animali e versi** e prova `Ogni giorno il gatto`.

## Cosa puoi fare

| Sezione | Esperimento |
| --- | --- |
| Architettura | Collega blocchi, crea rami, congela pesi, riusa moduli ed espandi l’attenzione nelle sue operazioni. Visualizza il codice PyTorch del grafo. |
| Dataset | Incolla frasi, leggi TXT, CSV, JSON e JSONL, mescola sorgenti e scegli quante righe usare. |
| Tokenizer | Costruisci un vocabolario a parole, caratteri o BPE Unicode. Segui le fusioni e verifica gli ID. |
| Training | Scegli fra addestramento da zero, fine-tuning, selettivo, LoRA, curriculum, distillazione e DPO. Avanza anche di un solo batch. |
| Inferenza e Tensori | Calcola distribuzioni e continuazioni, esplora pesi e attivazioni e calcola il gradiente di una matrice. Prova un passo SGD temporaneo. |
| Esperimenti | Metti varianti in coda, confronta le curve, riapri i checkpoint ed esporta risultati CSV e JSON. |

Il laboratorio gestisce fino a **10.000.000 di record per esperimento**, comprese validazione e test. In **Dataset → Frasi sintetiche → Usa** parti da 10.000 combinazioni e puoi selezionare il totale desiderato. Il testo viene generato sul computer. Puoi anche importare un corpus tuo.

La prova di scala ha completato un’epoca su dieci milioni di frasi distinte con un decoder da 2.304 parametri. I tempi dipendono soprattutto da lunghezza, vocabolario, rete e hardware. Il progetto è pensato per modelli didattici con al massimo 32 milioni di parametri di base. [Misure e limiti](docs/benchmark.md)

## Installazione manuale

Dalla radice del progetto su macOS o Linux, con una versione di Python che disponga di `venv` e `pip`, esegui

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Su Windows puoi usare `py -m venv .venv` e poi `.venv\Scripts\python.exe` per i due comandi che iniziano con `python`. Il launcher `Avvia.command` è specifico per macOS.

- `python app.py --no-browser --port 0` stampa un indirizzo su una porta libera.
- `TL_DATA_DIR=/percorso/dati python app.py` sceglie una cartella dati diversa su sistemi POSIX.
- `python -B tools/train_examples.py` riaddestra da zero i due esempi e scrive una copia dei risultati in `.local/esempi/`.
- `python -B -m unittest discover -s tests -v` esegue tutta la suite. I test HTTP richiedono una porta locale temporanea.
- `python -B -m unittest tests.test_core tests.test_training tests.test_release` esegue i test del motore senza aprire il server.

## Condividere il progetto

La radice della cartella è pronta per Git. Includi anche `.gitignore` e `.gitattributes`. I sorgenti, le frasi sintetiche di esempio e i pesi didattici in `examples/` bastano per eseguire l’app. La directory `.local/` contiene i tuoi dataset importati, i tokenizer, i progetti e i checkpoint. È esclusa da Git insieme all’ambiente Python. Se usi un’altra cartella dati, tienila fuori dal repository.

**Salva** conserva il progetto sul computer. **Esporta → Progetto JSON** salva la struttura e i riferimenti locali. **Esporta → Modello PyTorch** crea uno ZIP autonomo con codice, tokenizer e pesi per l’inferenza. Per pubblicare il programma su GitHub usa i file di questa cartella. Prima di condividere modelli o risultati controlla anche i prompt e i dati che potrebbero aver memorizzato.

Per ricreare l’archivio dopo aver usato l’app, esegui `python3 -B tools/package.py --out ../TransformerLab-pulito.zip`. Lo script raccoglie codice, documentazione, esempi e test. La cartella dati e gli ambienti Python rimangono esclusi. Per caricare il repository su GitHub estrai lo ZIP e versiona il contenuto della cartella.

Il server è per uso personale su `127.0.0.1`. Non include autenticazione per l’esposizione in rete.
