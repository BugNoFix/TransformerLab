# Guida pratica

[Torna al progetto](../README.md) · [Motore e codice](architettura.md) · [Prova di scala](benchmark.md)

Le prime tre prove usano i pesi inclusi. Puoi ripeterle anche senza avviare un training. Le percentuali dipendono dal modello e dal prompt. Per tornare al punto di partenza apri **Progetti → Capitali europee**.

## 1. Segui un token

1. Scrivi `In Spagna la capitale è` in **Inferenza** e premi **Calcola**. Sotto il prompt trovi token e ID. L’ultimo vettore nascosto descrive l’ultima posizione del prompt dopo i due blocchi e la normalizzazione finale.
2. Seleziona **Madrid** nella tabella. La testa di uscita moltiplica quello stato per la riga di pesi di Madrid e somma gli otto prodotti. Il risultato è un punteggio, il *logit*.
3. Leggi la Softmax. Per evitare esponenziali troppo grandi il calcolo sottrae il massimo della riga. Il numeratore è 1 perché in questa prova Madrid ha il punteggio più alto. Il denominatore include tutti i 15 token.

```text
logit(Madrid) ≈ 6,17559
exp(6,17559 − 6,17559) = 1
P(Madrid | prompt) ≈ 1 / 1,06213 ≈ 94,15%
```

La schermata elenca fino a otto candidati. In **Tensori → Attivazioni**, seleziona l’ultima operazione per vedere tutta la distribuzione, paginata se serve. Nel passaggio precedente, **Logit**, prova a impostare a 12 la cella di **Roma** nell’ultima riga. Osserva il cambiamento, poi premi **Annulla modifica**. Puoi imporre una cella per passaggio. Le modifiche valgono solo per questa prova.

### Come cambia la generazione

**Genera** sceglie il token ammesso più probabile oppure estrae un campione se attivi il campionamento casuale. Ogni token scelto entra nel contesto del passo seguente. Puoi generare da 1 a 64 token. Prova a cambiare il seed e a confrontare temperature 0,5 e 1,2.

- **Temperatura** divide i logit. Un valore basso concentra la distribuzione.
- **Top K** conserva i K punteggi più alti. Con 0 li conserva tutti.
- **Top P** conserva il prefisso di candidati ordinati che raggiunge la massa richiesta dopo Top K. Con 1 conserva tutti i candidati rimasti.

La tabella mostra le probabilità grezze. Sotto la continuazione compaiono quelle usate dopo i filtri. I nuovi tokenizer escludono `<pad>` e `<bos>` dalla generazione e si arrestano su `<eos>`. Oltre la lunghezza di contesto il modello usa gli ultimi token disponibili. L’esempio delle capitali conosce soltanto 15 parole e non ha un simbolo di fine frase. Prova un solo token per volta.

## 2. Spegni una testa e verifica l’effetto

Apri **Tensori → Attivazioni**. Seleziona **Blocco 1**, operazione **Pesi di attenzione**, **Testa 1**. Ogni riga è una Query, ogni colonna una Key. Clicca sull’incrocio della riga `è` con la colonna `Spagna`. Con i pesi originali dovresti leggere circa questi valori.

| Passaggio | Valore |
| --- | ---: |
| Prodotto scalare delle quattro componenti | 4,90259 |
| Divisione per √4 | 2,45130 |
| Peso dopo la Softmax della riga | 88,70% |

Clicca su una cella sopra la diagonale. La posizione futura è mascherata con −∞ e riceve peso zero. Il vettore prodotto dalla testa è la somma dei Value ponderati con questi pesi.

In **Architettura**, seleziona il primo blocco e spegni **Testa 1**. Madrid scende al 25,71% e Parigi diventa la prima scelta. **Inferenza** permette di confrontare le probabilità con quelle all’origine. La matrice di attenzione resta ispezionabile perché l’interruttore agisce sul contributo della testa dopo il prodotto con V.

Riaccendi la testa e prova separatamente il secondo blocco, la MLP e i residui. L’intensità dell’attenzione indica il peso relativo di una posizione. Per misurare l’effetto della testa sul risultato devi ripetere il calcolo con la testa esclusa.

## 3. Dal peso al gradiente

1. Ripristina la demo e apri **Tensori → Pesi del modello**. Seleziona la matrice di uscita. PyTorch conserva un vettore di otto pesi per ciascuna delle 15 parole.
2. Apri **Gradienti**. Scegli Madrid come token obiettivo, la matrice **LM Head** e un learning rate di 0,05. Su questa copia del modello la probabilità passa da circa 94,151% a 94,293%. La loss diminuisce da 0,06028 a 0,05877.
3. Clicca una cella del gradiente. Il pannello ricostruisce come cambia quel peso. Poi scegli un’altra parola obiettivo e osserva come cambiano i segni.

La loss è `−ln P(obiettivo | prompt)`. Per la matrice finale, la derivata rispetto alla cella di riga `i` e colonna `j` è `(pᵢ − yᵢ) × hⱼ`. Il valore `yᵢ` è 1 per la parola corretta e 0 per le altre. `h` è lo stato finale.

Nella prova ogni peso della matrice selezionata viene aggiornato con `w′ = w − η × gradiente`. Le altre matrici sono fisse. Si usano il prompt corrente, una sola posizione obiettivo, SGD semplice e dropout spento. Le teste congelate mantengono i vincoli del grafo. Il passo è temporaneo e indipendente dalle prove precedenti. Per accumulare aggiornamenti usa **Training**.

## 4. Costruisci un Transformer

### Scomporre il modello incluso

- In **Architettura** seleziona il primo blocco e scegli **Espandi blocco**. Riconoscerai i due percorsi **Norm → Attenzione → Somma** e **Norm → MLP → Somma**. I rami che saltano un sottolayer sono le connessioni residue.
- Seleziona il nuovo nodo **Attenzione** e scegli **Espandi attenzione**. Segui le tre proiezioni Q, K e V, la divisione in teste, il prodotto Q × Kᵀ, la scala, la maschera e la Softmax. Il prodotto con V viene ricomposto e proiettato.
- Verifica che la previsione sia rimasta la stessa. Il programma conserva l’origine dei pesi durante l’espansione. Per la seconda espansione servono lo stesso numero di teste Q e KV, tutte attive e sbloccate, e posizioni diverse da RoPE.

### Disegnare da zero

Apri **Progetti → Nuovo grafo**. All’inizio Embedding e LM Head sono collegati direttamente. Seleziona Embedding e inserisci **Aggiungi → Transformer** in serie. Seleziona il blocco, aggiungi una normalizzazione prima dell’uscita e controlla il conteggio dei parametri.

- **Nodo** configura la singola operazione. Puoi cambiare ingressi, funzione di attivazione, espansione della MLP, numero di teste o tipo di normalizzazione secondo il nodo selezionato.
- **Rete** imposta dimensione, contesto, posizione, dropout e seed di inizializzazione. Il seed dei pesi in **Training** serve all’esperimento di addestramento.
- Con **Crea un ramo** aggiungi una seconda strada in uscita dal nodo scelto. Per unirla al percorso principale usa una somma o un prodotto e collega i due ingressi. Le forme devono coincidere.
- Per collegare due nodi fai clic prima sulla porta di uscita e poi su quella di ingresso. Puoi anche scegliere le sorgenti nei campi del nodo. Trascinare un nodo cambia la disposizione sullo schermo. Sono i collegamenti a stabilire l’ordine di calcolo.
- Scegli **Salva come modulo** sull’ultimo nodo del gruppo e indica l’ingresso comune. Il modulo compare in **Aggiungi**. Le copie hanno parametri separati. Salva il progetto per conservarlo.
- Usa **⌘ Z** e **⌘ ⇧ Z** per annullare e ripetere modifiche al grafo. Il pulsante **Python** mostra il codice generato.

Mantieni un solo Embedding, una sola LM Head e un percorso valido per ogni nodo. La rete non può contenere cicli. La dimensione deve essere divisibile per il numero di teste Q. Le teste KV devono dividere le teste Q. RoPE richiede un numero pari di componenti per testa. Nuovi pesi o forme incompatibili richiedono addestramento.

## 5. Prepara i dati e il tokenizer

In **Dataset** il pulsante **Usa** sostituisce la selezione. Il segno **+** unisce più sorgenti dello stesso tipo. Puoi impostare esattamente la quota di ogni sorgente scrivendo un numero nel campo accanto al cursore. La somma include training, validazione e test.

Per iniziare con i tuoi testi scegli **Importa dati**, incolla una frase per riga oppure trascina un file UTF-8. Attiva la rimozione dei duplicati se la ripetizione di una riga è accidentale. Indica il nome di una colonna se il file usa un campo personalizzato.

| Formato | Contenuto di esempio |
| --- | --- |
| TXT | Una frase per riga, come in [capitali.txt](../examples/capitali.txt) |
| CSV | Intestazione `testo,id` seguita da righe come `Il gatto miagola,1` |
| JSON | `["Il gatto miagola", "Il cane abbaia"]` oppure un array di oggetti |
| JSONL | Un oggetto per riga, per esempio `{"text":"Il gatto miagola"}` |
| Preferenze | Una terna `prompt`, `chosen`, `rejected` per record, come in [preferenze.jsonl](../examples/preferenze.jsonl) |

I campi riconosciuti per il testo sono `text`, `testo`, `sentence`, `frase` e `content`. Il separatore CSV viene stimato dall’intestazione tra virgola, punto e virgola e tabulazione. Le righe vuote vengono saltate e le sequenze di spazi normalizzate. L’unità di conteggio è il record. Se una riga TXT contiene tre periodi, conta come una frase nel laboratorio.

Un file può occupare al massimo 8 GiB. Prepara record da meno di 1 MiB. Se il file supera 10 milioni di record utili, l’app ne importa i primi 10 milioni e segnala il taglio. Per il primo inserimento lascia spazio anche per la copia temporanea, l’eventuale indice SQLite dei duplicati e il testo ripulito.

### Vocabolario

In **Tokenizer**, seleziona la tecnica, il limite di vocabolario e il campione. Premi **Addestra**, prova il testo, poi **Usa nel training**. Puoi anche far costruire automaticamente un tokenizer all’avvio del training.

| Scelta | Cosa osservare |
| --- | --- |
| Del modello corrente | Mantiene gli ID usati per apprendere i pesi. La demo Capitali rifiuta le parole fuori dalle sue 15 voci. |
| Parole | Distingue maiuscole e minuscole, separa parole e punteggiatura. Una parola assente diventa `<unk>`. La ricostruzione può modificare gli spazi. |
| Caratteri | Ogni carattere noto, compresi gli spazi, è un token. Il contesto si consuma più rapidamente. |
| BPE Unicode | Unisce coppie ricorrenti di simboli. Il cursore mostra le fusioni apprese. Può rappresentare una parola nuova usando componenti già note. I caratteri mai appresi possono ancora diventare `<unk>`. |

I nuovi vocabolari riservano quattro ID a `<pad>`, `<unk>`, `<bos>` e `<eos>`. Il simbolo `␣` nell’interfaccia rende visibile uno spazio. Il campione usato per apprendere il tokenizer è separato dalla quantità di frasi con cui alleni la rete. Se scegli un campione di 50.000 frasi e un dataset da 10 milioni, il modello può comunque leggere tutta la sua partizione di training.

Il browser può continuare a mostrarti il modello aperto mentre configuri una prova con testi diversi. Per valutare le parole nuove scegli **Da zero** o **Curriculum** con il nuovo tokenizer, avvia il training e premi **Apri modello** al termine.

## 6. Scegli come addestrare

Il modello aperto determina i pesi di partenza quando il metodo li richiede. Il grafo attuale determina la rete da addestrare. I vincoli di congelamento si applicano anche partendo da zero, quindi controlla i lucchetti.

| Metodo | Che cosa impara | Come provarlo |
| --- | --- | --- |
| Da zero | Inizializza i pesi dal seed e predice il prossimo token. | Apri **Capitali europee**, lascia 165 epoche, batch 8 e i valori proposti. |
| Fine-tuning | Continua dai pesi compatibili. | Carica un checkpoint e riduci il learning rate. Usa testi riconoscibili dal suo tokenizer. |
| Selettivo | Aggiorna solo la parte lasciata libera. | Congela un blocco o una testa intera prima di avviare la prova. |
| LoRA | Allena due piccole matrici aggiuntive per proiezione. | Scegli rango 1 o 2 per la demo. Sono supportati i blocchi congelati. Sblocca i lucchetti delle singole teste. |
| Curriculum | Parte da zero e ordina le finestre per lunghezza crescente entro ciascun blocco di dati. | Usa frasi di lunghezza diversa. Su finestre tutte uguali l’ordine cambia poco. |
| Distillazione | Uno studente nuovo imita la distribuzione del modello aperto e apprende anche le etichette. | Apri Animali e versi, togli un blocco allo studente e mantieni il tokenizer. Prova α 0,5 e temperatura 2. |
| DPO | Confronta una continuazione preferita con una scartata, rispetto a una copia fissa del modello di riferimento. | Apri Capitali europee e seleziona **Preferenze · capitali**. Il grafo deve poter caricare tutti i pesi necessari. |

### Guarda il primo aggiornamento

Attiva **Pausa prima del primo batch** e premi **Avvia training**. Dopo la preparazione premi **Un passo** e ispeziona il token di controllo. Puoi aprire il checkpoint anche in pausa. Con **Riprendi** il processo prosegue. **Ferma** libera la coda e conserva lo stato disponibile. Se lo interrompi durante la prima preparazione, al riavvio può essere necessario ricostruire la cache.

Un’epoca attraversa tutte le finestre di training. Una frase lunga può produrre più finestre. Il numero effettivo di aggiornamenti si conosce dopo la tokenizzazione. **Passi massimi** limita gli aggiornamenti della rete, mentre la preparazione riguarda comunque tutto il dataset scelto. Per una prova veloce riduci anche la quota in **Dataset**.

In **Parametri avanzati** trovi piano del learning rate, warmup, weight decay, clipping, label smoothing, seed, thread CPU e frequenza dei checkpoint. Il prompt di controllo permette di seguire la previsione su un esempio fisso. Con **Batch di valutazione** a 32 le metriche possono riferirsi solo ai primi 32 batch. Imposta 0 per valutare l’intera partizione e controlla la copertura riportata.

### Confronta due prove

In **Training → Crea serie** scegli, per esempio, il learning rate e inserisci `0.001, 0.003, 0.01`. Usa il punto decimale. Puoi mettere in coda da 2 a 12 configurazioni. In **Esperimenti** seleziona fino a quattro righe, confronta le curve e scarica i dati.

Conserva lo stesso dataset, gli stessi split e lo stesso tokenizer quando confronti la loss. Cambiare il numero di frasi modifica anche le partizioni. La loss di training è quella del batch osservato. La validazione serve a scegliere l’esperimento, il test a controllare il risultato finale. La probabilità del primo token può riferirsi a token diversi fra due prove.

## 7. Salva e condividi

- **Salva** o **⌘ S** conserva grafo, posizioni, moduli personalizzati, prompt e impostazioni. La bozza automatica del browser dipende dall’indirizzo e dalla cartella dati. Per passare a un altro browser usa il progetto salvato.
- **Progetti** riapre i progetti e gli ultimi checkpoint disponibili. Se apri un modello ancora in training, i checkpoint successivi possono cambiare i pesi letti. Metti il processo in pausa per fermarti a un passo preciso.
- **Esporta → Progetto JSON** salva la configurazione. Un altro computer deve avere le stesse risorse locali indicate dagli ID. Gli esempi inclusi si possono riaprire su un’altra copia del laboratorio.
- **Esporta → Modello PyTorch** crea uno ZIP separato per l’inferenza, con i pesi caricati, le eventuali matrici LoRA fuse, il codice e il tokenizer. Controlla l’avviso su eventuali pesi nuovi dopo una modifica strutturale.

Per provare il modello esportato, estrai il suo ZIP, entra nella cartella estratta e usa un Python con le dipendenze installate.

```sh
python3 predict.py
python3 predict.py "In Spagna la capitale è"
```

Il primo comando usa il prompt salvato. Il secondo è un esempio per il modello Capitali. Il programma stampa i cinque candidati più probabili. In `model.py` trovi il metodo `forward` corrispondente ai collegamenti disegnati.
