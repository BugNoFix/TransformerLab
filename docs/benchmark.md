# Quanto occupano 10 milioni di frasi

[Torna al progetto](../README.md) · [Misure in JSON](risultati.json) · [Programma della prova](../tools/benchmark.py)

**Il file di testo da 10.000.000 di frasi sintetiche distinte occupa 516.000.000 byte, cioè 516 MB.** La stessa sorgente si può scegliere nell’app senza creare il TXT. In quel caso si generano le righe per indice e durante il training si scrive la cache dei token.

Il peso di un file reale dipende dal numero medio di byte UTF-8 per record, inclusi i separatori. Per stimare un corpus moltiplica la dimensione media della riga per il numero di righe. I caratteri accentati, i metadati JSON e le frasi lunghe cambiano il risultato.

| Frasi | 51,6 byte per riga, come nell’esempio | 100 byte per riga | 250 byte per riga |
| ---: | ---: | ---: | ---: |
| 10.000 | 516 kB | 1 MB | 2,5 MB |
| 100.000 | 5,16 MB | 10 MB | 25 MB |
| 1.000.000 | 51,6 MB | 100 MB | 250 MB |
| 10.000.000 | 516 MB | 1 GB | 2,5 GB |

La dimensione del modello dipende dai parametri e dalla precisione. Con 2.304 parametri FP32 i valori dei pesi occupano 9.216 byte, a cui si aggiungono i metadati di serializzazione. Il checkpoint per riprendere include anche l’ottimizzatore e altri stati.

## Tre prove eseguite sul Mac

macOS su Apple Silicon, Python 3.9.6, PyTorch 2.8.0, NumPy 2.0.2. CPU, un thread di calcolo PyTorch, FP32, AdamW, learning rate 0,003, batch 512, un’epoca completa. Tutte le prove usano due blocchi, due teste per blocco e dimensione 8. I risultati sono singole misure indicative.

| Voce | TXT distinto | Generatore dall’interfaccia | Capitali ripetute |
| --- | ---: | ---: | ---: |
| Frasi disponibili | 10.000.000 | 10.000.000 | 10.000.000 |
| Frasi di training | 10.000.000 | 8.000.000 | 10.000.000 |
| Frasi di validazione | 0 | 1.000.000 | 0 |
| Frasi di test | 0 | 1.000.000 | 0 |
| Vocabolario | 75 | 75 | 15 |
| Contesto | 10 | 10 | 5 |
| Parametri | 2.304 | 2.304 | 1.304 |
| Aggiornamenti | 19.532 | 15.625 | 19.532 |
| Token obiettivo di training | 90.000.000 | 72.000.000 | 45.000.000 |
| Cache temporanea | 280 MB | 280 MB | 190 MB |
| Importazione | 8,494 s | generazione inclusa | 8,384 s |
| Preparazione, training e valutazione | 161,475 s | 261,991 s | 73,505 s |
| Picco di memoria del processo | 476,3 MiB | 532,2 MiB | 425,6 MiB |

Le misure del TXT escludono la scrittura iniziale del file e la copia dal browser. Nell’ultima colonna le otto frasi vengono ripetute da uno stream e occupano 295 MB come testo normalizzato. La memoria è il massimo RSS del processo della prova, con runtime e pagine mappate. Browser e altri processi possono richiedere altra memoria.

## Ripeti la prova nell’interfaccia

1. Apri **Progetti → Capitali europee** per ripartire dal grafo piccolo.
2. In **Dataset** usa **Frasi sintetiche**. Lascia 10.000 per una prova rapida oppure premi **10.000.000**. Mantieni seed dati 42, validazione 10% e test 10%.
3. In **Training** verifica **Da zero**, **Nuovo · Parole**, limite 128, campione 50.000, contesto 10, CPU, batch 512, un’epoca, learning rate 0,003. Il conteggio iniziale dei parametri usa il limite del vocabolario. Dopo il calcolo del vocabolario effettivo scende a 2.304.
4. In **Parametri avanzati** imposta **Batch di valutazione** a 0 per leggere ogni volta tutta la partizione. Lascia **Passi massimi** a 0. Avvia il training.
5. Al termine controlla il conteggio e scegli **Apri modello**. Nel test con `Luca porta due tazze rosse` il token `a` aveva probabilità 99,9983%.

Questa prova legge **9 milioni di token obiettivo** per ogni validazione completa e altri 9 milioni nel test finale. La validazione viene ripetuta circa venti volte. Questo spiega la durata maggiore rispetto alla prova su file. Loss di validazione 1,792227 e loss di test 1,792227 arrotondate a sei decimali.

## Ripeti la prova da Terminale

Con l’ambiente Python attivo, dalla radice del progetto, prova prima una corsa breve.

```sh
python3 tools/benchmark.py --distinct --rows 10000 --steps 5
```

Per scrivere il TXT da 516 MB, reimportarlo con il lettore del laboratorio e addestrare su tutti i 10 milioni di record usa

```sh
python3 tools/benchmark.py --distinct --rows 10000000 --batch 512 --threads 1
```

Per la prova con le otto frasi ripetute usa

```sh
python3 tools/benchmark.py --rows 10000000 --batch 512 --threads 1
```

I file di prova si trovano in una cartella temporanea rimossa a fine esecuzione. Puoi impostare `--work-dir` su una cartella esistente con spazio libero. Tieni disponibili alcuni GB per i test più grandi. Il programma controlla il numero di record, il numero di token effettivamente letti nelle epoche complete e l’assenza di token ignoti nel caso sintetico con campione sufficiente.

## Cosa dimostrano questi numeri

Il [generatore](../lab/synthetic.py) ha sette gruppi con dieci scelte ciascuno e una preposizione fissa. Ci sono 10⁷ combinazioni distinte. Il moltiplicatore 3.417.779 è coprimo con 10⁷ e produce una permutazione completa degli indici. Ogni riga ha otto parole. Aggiungendo inizio e fine della sequenza si ottengono dieci ID e nove predizioni.

La parola `a` è deterministica in quella posizione. Con tutte le combinazioni uniformemente distribuite ci sono sette scelte fra dieci e due posizioni prevedibili, compresa la fine della sequenza. La loss teorica media di un predittore che conosce questa struttura è `7 × ln(10) / 9 ≈ 1,7909`. La vicinanza ai valori misurati è coerente con l’apprendimento della struttura.

La prova verifica importazione, generazione, tokenizzazione, suddivisione, ottimizzazione e recupero del modello. Non fornisce una misura di comprensione generale della lingua. Con contesti lunghi l’attenzione cresce quadraticamente nella lunghezza. Vocabolari grandi, BPE, reti larghe, DPO e distillazione possono allungare molto i tempi e aumentare la memoria richiesta.
