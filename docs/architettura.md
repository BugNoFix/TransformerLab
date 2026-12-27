# Dal grafo al calcolo

[Torna al progetto](../README.md) · [Esercizi](guida.md) · [Prestazioni e dimensioni](benchmark.md)

## Mappa del codice

```mermaid
flowchart LR
    UI[Interfaccia web] --> Server[Server locale]
    Server --> Graph[Validazione del grafo]
    Graph --> Model[Decoder PyTorch]
    Model --> Trace[Logit, attivazioni e gradienti]
    Server --> Queue[Coda di training]
    Queue --> Worker[Processo di training]
    File[File o generatore] --> Plan[Quote e partizioni]
    Plan --> Tok[Tokenizer]
    Tok --> Cache[Cache su disco]
    Cache --> Worker
    Worker --> Model
    Worker --> State[Checkpoint e misure]
    State --> Server
```

| File | Responsabilità |
| --- | --- |
| [app.py](../app.py) | Server HTTP della libreria standard su loopback, file statici, caricamenti e arresto. |
| [lab/service.py](../lab/service.py) | API JSON, importazioni in background, salvataggio e coda seriale. |
| [lab/network.py](../lab/network.py) | Validazione di tipi e forme, moduli PyTorch e passaggio in avanti. |
| [lab/models.py](../lab/models.py) | Pesi, espansioni del grafo, distribuzione del prossimo token, generazione ed esportazione. |
| [lab/details.py](../lab/details.py) e [lab/gradients.py](../lab/gradients.py) | Derivazione numerica di una cella e prova di discesa del gradiente. |
| [lab/generate.py](../lab/generate.py) | Traduzione dell’ordine topologico in codice Python di inferenza. |
| [lab/data.py](../lab/data.py) e [lab/synthetic.py](../lab/synthetic.py) | Lettura per record, campionamento e generazione locale deterministica. |
| [lab/tokenizer.py](../lab/tokenizer.py) | Tokenizzazione, dizionari e fusioni BPE Unicode. |
| [lab/corpus.py](../lab/corpus.py) | Cache mappata in memoria, finestre, indici e batch. |
| [lab/training.py](../lab/training.py) e [lab/worker.py](../lab/worker.py) | Obiettivi, parametri allenabili, ottimizzatori, valutazione e ripresa. |
| [web/](../web/) | Moduli JavaScript, HTML, CSS e SVG locali. Il frontend non richiede un passaggio di compilazione. |
| [tests/](../tests/) | Verifiche sul motore, sui dati, sulle API e sui modelli esportati. |

## I due modelli inclusi

| Proprietà | Capitali europee | Animali e versi |
| --- | --- | --- |
| Parametri | 1.304 | 41.024 |
| Blocchi | 2 | 4 |
| Dimensione nascosta | 8 | 32 |
| Teste Q / KV | 2 / 2 | 4 / 2 |
| Posizioni | apprese | RoPE |
| Contesto | 5 | 24 |
| Blocco | LayerNorm, SiLU, residui | RMSNorm, SwiGLU, residui |
| MLP interna | 16 | 64 |
| Vocabolario | 15 parole fisse | 65 token inclusi 4 speciali |
| Training / validazione / test | 8 / 0 / 0 | 768 / 96 / 96 |
| Epoche × batch per epoca | 165 × 1 | 10 × 24 |

Per rigenerare gli esempi in una cartella locale separata esegui

```sh
python3 -B tools/train_examples.py
```

Il programma usa i testi in `examples/`, lo stesso motore del laboratorio e un seed fisso. Scrive i risultati in `.local/esempi/`. Con `--out` puoi scegliere la destinazione. I valori possono cambiare leggermente con altre versioni delle librerie o altri dispositivi. I pesi di Capitali sono leggibili in JSON. Quelli di Animali sono matrici NumPy compresse, accompagnate dal JSON con grafo, vocabolario e risultati.

## Esecuzione del grafo

Il decoder è autoregressivo. La convalida parte dalla LM Head e visita gli ingressi ricorsivamente. Rifiuta collegamenti mancanti, cicli, nodi isolati e forme incompatibili prima di allocare la rete. Ogni nodo ha un ID stabile. La posizione visiva dei nodi non influenza il calcolo.

Nelle formule `B` è la dimensione del batch, `T` il numero di posizioni, `D` la dimensione nascosta, `H` il numero di teste Query, `d = D / H` e `V` la dimensione del vocabolario. L’interfaccia omette l’asse del batch quando mostra una singola sequenza.

1. L’Embedding porta gli ID da `[B,T]` a `[B,T,D]`. Le posizioni apprese e sinusoidali si sommano qui. RoPE ruota coppie delle componenti Q e K dentro l’attenzione.
2. Il blocco standard normalizza prima di ciascun sottolayer. LayerNorm e RMSNorm usano ε pari a 10⁻⁵, senza parametri affini. Le proiezioni lineari sono senza bias.
3. In MHA ogni testa dispone delle proprie Key e Value. GQA condivide Key e Value tra gruppi di Query. MQA ha una sola testa KV. Il motore calcola `S = Q Kᵀ / √d` e imposta a −∞ le posizioni future. `A = softmax(S)` sull’ultimo asse e `A V` combina i Value.
4. L’interruttore della testa azzera il suo contributo prima della concatenazione. Si applicano la proiezione di uscita e, nel blocco standard, il dropout e il residuo. La MLP segue lo stesso schema. SwiGLU usa una terza proiezione per il prodotto elemento per elemento.
5. La LM Head produce `[B,T,V]`. L’ultima riga del prompt determina il prossimo token. In training tutte le posizioni con un obiettivo valido contribuiscono alla loss.

Le matrici lineari sono memorizzate con forma `[uscite, ingressi]`. La proiezione è `X Wᵀ`. Embedding e LM Head hanno pesi distinti. Le primitive permettono di riscrivere anche le singole operazioni dell’attenzione, mantenendo una maschera causale obbligatoria prima della Softmax.

Le modifiche alle attivazioni sostituiscono celle nel passaggio in avanti temporaneo. Maschera e probabilità sono di sola lettura. Per cambiarle puoi intervenire sui punteggi precedenti. Le tabelle sono inviate a pagine di 24 × 24 celle. Il dettaglio numerico mostra fino a 16 prodotti e somma separatamente i successivi.

## Da una riga a un aggiornamento

La selezione di una quota ridotta su un file fisico avviene senza sostituzione in una scansione sequenziale. Per il generatore si usa un segmento di una permutazione delle combinazioni, con offset determinato dal seed. Una seconda permutazione affine assegna le partizioni raggiungendo le quantità richieste con arrotondamento all’intero più vicino. Duplicati in sorgenti diverse possono appartenere a partizioni diverse.

Un tokenizer nuovo legge un campione della sola partizione di training. Si ferma alla soglia impostata, a 8 milioni di caratteri o alle soglie interne di circa 250.000 simboli distinti o 80.000 frammenti per BPE. Campione massimo di un milione di righe. Con sorgenti molto sbilanciate o ordinate, il campione iniziale può essere poco rappresentativo. Mescola preventivamente i testi o addestra un tokenizer adatto alle sorgenti.

Il limite del vocabolario è 32.768 voci, 4.096 per BPE. Il BPE parte dai caratteri Unicode osservati e lavora entro frammenti di parola lunghi al massimo 96 caratteri. Mantiene le frequenze locali delle coppie e aggiorna solo i frammenti interessati da una fusione. Non dispone di una codifica di riserva per byte.

La cache usa token `uint16` e offset `uint64`. NumPy la legge con `memmap`. Una frase più lunga del contesto viene divisa in sequenze di al massimo `contesto + 1` ID, con una posizione condivisa fra due finestre. La prima posizione è l’ingresso iniziale, l’ultima fornisce l’ultimo obiettivo. Ogni predizione viene conteggiata una volta. La storia precedente alla finestra non è disponibile al modello. Il padding a destra è ignorato nell’obiettivo e la causalità protegge le posizioni valide.

La permutazione per epoca muove blocchi da circa 65.536 finestre e rimescola ogni blocco. Il blocco finale resta in coda per consentire la ripresa per indice di batch. Il curriculum ordina per lunghezza all’interno dei blocchi. I passi per epoca sono `ceil(finestre di training / batch)`.

## Strategie e metriche

- La loss linguistica è l’entropia incrociata sul token successivo. Si può aggiungere label smoothing. La perplessità usa l’esponenziale dell’entropia incrociata senza smoothing.
- Il fine-tuning recupera parametri compatibili per nome, origine e forma. Le parti nuove vengono inizializzate dal seed. Cambiare il significato dei nodi può alterare il risultato anche quando le forme restano uguali.
- I lucchetti sulle teste mascherano i gradienti delle righe Q, K, V e delle colonne della proiezione finale coinvolte. Il ripristino dopo il passo impedisce aggiornamenti dovuti al weight decay. Congelare una testa GQA protegge anche le sue proiezioni KV condivise.
- LoRA usa `W + B A` con B inizialmente nulla e fattore di scala unitario. Le matrici lineari di base e gli embedding restano fissi. Per l’inferenza si esportano i pesi fusi.
- La distillazione combina `(1 − α) CE + α T² KL(docente || studente)`. Il docente è il modello aperto con il proprio grafo originale.
- DPO considera solo le continuazioni, includendo il token di fine nei tokenizer che lo prevedono. Per ogni risposta calcola la differenza tra log-probabilità del modello e del riferimento fisso. Ottimizza `−log σ(β (Δpreferita − Δscartata))`. Le due risposte condividono lo stesso prefisso, eventualmente troncato a sinistra. Una continuazione più lunga del contesto o due risposte con gli stessi ID causano un errore esplicito.

## Stato, limiti e ripresa

La coda esegue un processo di training alla volta. Si possono accodare più prove, anche in serie da 2 a 12. La UI interroga il server a intervalli. L’inferenza interattiva e la prova SGD usano la CPU in FP32. Per il training puoi usare CPU o Metal tramite MPS su Mac compatibili. Su sistemi CUDA il codice supporta anche precisione mista FP16 o BF16 se disponibile. Le prove sul Mac hanno coperto CPU e MPS. CUDA e Windows restano da verificare.

I limiti del laboratorio sono 128 nodi, 32 milioni di parametri di base, dimensione e contesto fra 2 e 1.024, al massimo 32 teste e 2.048 esempi per batch. Il controllo preliminare rifiuta stime di spazio per i tensori di lavoro del batch da 1,6 GB in su. La stima esclude parte della memoria del processo, dei dati mappati, dell’acceleratore e delle eventuali reti di riferimento. Riduci batch, contesto o vocabolario in caso di esaurimento della memoria.

Si conservano lo stato più recente per la ripresa e i pesi più recenti per l’inferenza. I checkpoint vengono scritti a inizio training, in pausa, su richiesta, a intervalli di passi o di tempo durante gli aggiornamenti e alla fine. Un arresto improvviso può perdere il lavoro dopo l’ultimo salvataggio. Un esperimento interrotto può essere ripreso dal pannello **Esperimenti → Monitora**. La cache viene rimossa dopo il completamento. Conserva le sorgenti e gli eventuali modelli di riferimento per poter riprendere una prova. Se vuoi confrontare due istanti di uno stesso training, esporta il modello in pausa prima di proseguire.
