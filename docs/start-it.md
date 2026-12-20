# Primi passi con TabRivet

Imparerai a riconoscere i fiori e a consigliare libri. Installa Git, Rust
1.90 o una versione successiva e Cargo. L’addestramento su CPU usa Rust.
I dati sono inclusi nel progetto.

## 1. Controlla i dati

```sh
{{#include ../design/start.txt:check}}
```

Verifica che ci siano 90 righe per l’addestramento e 30 per la validazione.
Il modello distingue tre specie usando quattro misure. Conserva le altre
30 righe per il test finale.

Per i dati più voluminosi, [usa un disco esterno](config.md#use-an-external-drive).
Imposta `TABRIVET_DATA_ROOT` sul percorso assoluto di una cartella esistente.
Verificalo con `cargo xtask data-root`. Nel file YAML scrivi `"@data/bike/train.csv"`.

## 2. Sospendi e riprendi l’addestramento

```sh
{{#include ../design/start.txt:train}}
```

Il primo comando si ferma dopo sette aggiornamenti. `resume` ripristina
i pesi e l’ordine delle righe. Non modificare i CSV durante la pausa.
Scegli una nuova cartella per ogni esperimento.

## 3. Valuta il modello e salva le previsioni

```sh
{{#include ../design/start.txt:score}}
```

`best.safetensors` contiene il modello con la `log_loss` più bassa sui dati
di validazione. Questa perdita penalizza di più gli errori commessi con
elevata sicurezza. `accuracy` indica la quota di risposte corrette:
più è alta, meglio è.
Apri `runs/flowers/predictions.csv`: troverai la classe e tre probabilità
per ogni riga, nello stesso ordine dei dati originali.

In `confusion_matrix` le righe indicano la specie reale e le colonne
quella prevista. I valori fuori dalla diagonale contano gli errori.

In `top2.csv` trovi le due specie più probabili per ogni fiore.
In `top_k_accuracy`, cerca `k = 2` per vedere quante volte la specie
corretta era tra le due proposte. [Prova con 26 lettere](classification.md#shortlist-three-letters).

[Prova tre previsioni per una cifra scritta a mano](ensemble-review.md#shortlist-three-digits).
Per l’immagine 414 del set di validazione, porta l’elenco da due a tre voci.
Quale cifra compare? Le prime due probabilità sono cambiate?

[Suggerisci tre sezioni di notizie](class-session.md#follow-one-reader).
Per il visitatore 13 del set di validazione, confronta **Seed 42**, **Seed 7** e **Seed 123** con **Mean**.
Quale sezione compare solo quando calcoli la media delle tre probabilità per ciascuna sezione?
Il lettore l’ha scelta?

[Misura quanto tempo ci vuole per suggerire le stesse tre sezioni](class-speed.md#time-the-same-list).
Con **MSNBC · Mean**, scegli **Dense · 512** e dividi **Rows/s** per **Calls/s**.
Perché il risultato è inferiore a 512?

[Condividi una lista tra più lettori](row-groups.md#compare-the-batches).
Con **MSNBC** e **CSR**, confronta i valori di **Retained bytes** per **Whole file** e **32**.
Perché **Grouped** può usare più memoria con batch piccoli?

### Tre previsioni con un solo addestramento

```sh
{{#include ../design/start.txt:shared}}
```

In `runs/petals`, confronta `probability_2` per il primo fiore di validazione.
`first.csv` mostra la probabilità che sia virginica secondo il membro 0.
`mean.csv` riporta [la media dei tre](ensemble.md#train-three-members-together).

Apri `widths.svg`. [Trova i due errori](groups.md#two-missed-flowers)
tra i fiori con petali larghi 1,5 e 1,6 cm. Quanti fiori ci sono in ogni gruppo?

Esegui `cargo notebooks petals`. Nella [lezione 38](shared-ensemble.md#try-two-flowers),
cambia `row` da `1` a `13`. Tutti e tre i membri hanno sbagliato specie.
Se fai la media delle loro probabilità, ottieni la specie giusta?
[Confronta le dimensioni dei modelli](shared-ensemble.md#compare-file-size-and-ram) per Digits:
398.880 → 142.680 byte. La perdita logaritmica ↓ sui dati di test è salita o scesa?

Sui dati delle auto, [confronta una rete con tre reti che condividono i pesi](tuning.md#compare-one-network-with-three-shared-members).
Scegli **42 + 7**, poi **All three**. Quale modello ha la perdita logaritmica
media ↓ più bassa in validazione nei due casi? Quanto cambia il risultato
aggiungendo il seme **123**?

### Regola le probabilità

Per riconoscere le lettere, [calibra le probabilità](classification.md#adjust-the-probabilities)
con `calibration.csv`. L’ordine delle classi rimane invariato. Confronta
la perdita logaritmica (**log loss ↓**) prima e dopo su `test.csv`,
riservato alla valutazione. Più è bassa, meglio è.

```sh
{{#include ../design/start.txt:probabilities}}
```

Apri `before.svg` e `after.svg` in `runs/probabilities/`. Per ogni fascia,
confronta la confidenza media (cerchio) con la percentuale di risposte
corrette (rombo). [Come leggere il grafico di affidabilità](classification.md#plot-reliability).

[Confronta due cifre scritte a mano](shared-temperature.md#try-the-same-guess-twice).
Con il seme **42**, scegli **Fitted**. Il modello prevede **9** per le
righe 6 e 10. Quale delle due mostra un **5**? Perché la perdita
logaritmica di quella riga aumenta quando il modello è più sicuro?
Esegui `cargo notebooks prism` e apri `digit.svg`. Nella [riga 679](shared-temperature.md#can-the-first-two-guesses-both-gain-probability)
aumentano le probabilità del 4 e del 5. Per quale cifra la probabilità diminuisce di più?

[Confronta due dimensioni del lotto](shared-scratch.md#try-two-batch-sizes).
In **Spambase**, scegli **Heap requests** e passa da **Dense · 1**
a **Dense · 32**. Perché a **Reuse** bastano 439 richieste di memoria
per 425 messaggi?

[Misura il tempo necessario per elaborare gli stessi messaggi](shared-speed.md#compare-one-call-with-a-batch).
Mantieni **Scaled · full** e **Dense · 32**.
Confronta **Rows/s** e **Calls/s**.
Perché in media ci sono meno di 32 righe per chiamata?
Quanti messaggi contiene l’ultima chiamata?

[Prova una larghezza fissa](residual-speed.md#compare-the-two-builds).
Per **Spambase**, scegli **Scaled · top 1** e **Rows · 32**.
Confronta **Warm call** e **p99**.
**Fixed** ha vinto tutti e sei i round su entrambe le metriche?

[Segui la chiave di un acquirente](shared-categories.md#compare-the-input-buffers).
Mantieni **Mean** e **Direct · 1**. Riduci i gruppi da **256** a **128**.
Perché ora a **Dense scratch** basta una sola allocazione di memoria per chiamata?

## 4. Consiglia libri con YAML

```yaml
{{#include ../examples/shelf/recommend.yaml}}
```

`target` indica la rilevanza, `group` identifica la visita e `categorical`
elenca le colonne di testo. Ordina le righe per visita e tieni insieme
tutte le righe della stessa visita quando dividi i dati.

```sh
{{#include ../design/start.txt:books}}
```

`runs/books/books.csv` contiene due titoli per lettore. `vectors.csv`
fornisce 16 valori per candidato. Per prevedere un numero, prova
`examples/mpg/regression.yaml`.

```sh
{{#include ../design/start.txt:bookmarks}}
```

Nella [lezione 34](rank-map.md#move-the-second-bookmark), entrambe le liste
iniziano con un libro che piace al lettore. Se l’altro passa dal quinto al
secondo posto, **MAP@5 ↑** sale da **0,70 a 1,00** e MRR@5 resta a 1.
Al passo 2, imposta `second = 3`. Come cambia MAP@3?

In `cargo notebooks regression`, **RMSE ↓** misura l’errore in miglia
per gallone e dà più peso agli errori grandi. Più è basso, meglio è.
[Vedi risultati e grafici](evaluation.md).

In [Bench Atlas](bench-atlas.md) confronta TabRivet, XGBoost e scikit-learn.
Scegli **Bike Sharing** e poi **Warm p95**. Quanto dura una richiesta di
64 righe? Controlla anche l’errore e il picco di memoria.

Su [IEEE-CIS](bench-atlas.md#how-many-frauds-can-reviewers-catch), confronta
**Frauds found** e **ROC-AUC**. Lo storico è utile se puoi verificare solo
l’1% delle transazioni?

Su [Olist](bench-atlas.md#which-orders-will-arrive-late), quale modello
ottiene il valore più alto di **Average precision**? È anche quello che
individua più ritardi se puoi controllare solo 96 ordini?
Quante altre consegne in ritardo sono emerse aspettando
[quattro settimane](bench-atlas.md#what-if-we-wait-four-weeks)?
[Quali etichette](bench-atlas.md#which-labels-changed-the-winner) hanno cambiato il vincitore con Route?
Con le [rampe lineari](bench-atlas.md#do-ramps-help-on-olist), quale modello individua 16 consegne in ritardo?

Su [Concrete](bench-atlas.md#what-if-you-train-again), scegli **Seed 123**.
Quale versione di XGBoost ha l’RMSE più basso? Confrontala con **Ramps 32**.
Per le [miscele nuove](bench-atlas.md#do-ramps-still-help-with-extra-features),
il modello con l’errore di validazione più basso vince anche sul test?

```sh
{{#include ../design/start.txt:analyze}}
```

Apri la [mappa delle correlazioni](analysis.md) in `runs/cars.svg`.
Le auto più pesanti tendevano a percorrere meno miglia per gallone
(**r = −0,89**). Nelle celle relative alla potenza compaiono solo
278 auto perché mancano due misurazioni.

Apri `runs/calendar.svg` per i [noleggi di biciclette](analysis.md#plot-category-shift).
Tra luglio e settembre ricadono 92 dei 547 giorni di addestramento e
tutti i 92 giorni di validazione. L’**83,18%** misura il cambiamento
nella distribuzione dei giorni per mese, non l’errore di previsione.

Spostando insieme peso e potenza della stessa auto, l’RMSE è aumentato
in media di 5,30 mpg sulle 58 auto di validazione, in 10 rimescolamenti.
Un RMSE più basso è migliore. Questa misura indica quanto il modello si
affida a queste variabili, non un rapporto di causa-effetto.
[Rimescolare insieme gli input correlati](embeddings.md#shuffle-related-inputs-together).

```sh
{{#include ../design/start.txt:shuffle}}
```

Nella [validazione Microsoft Web](msweb.md#when-a-shuffle-helps), mescolare il testo ha aumentato NDCG@10 ↑ in media di 0,00045; l’aumento riportato della perdita di ordinamento è quindi negativo.

Come passo successivo, `cargo playbook --peer-votes` permette a ogni visitatore di riferimento di distribuire un voto tra le altre aree visitate. Sostituendo la confidenza media con questo metodo, NDCG@10 ↑ è passato da 0,54914 a 0,56576 nella [validazione Microsoft Web](msweb.md#when-a-shuffle-helps) (seed 42). [Ricetta dei voti tra pari](peer-votes.md).

Prova la sola regola con `cargo xtask peer-links --archive`. Con [dieci collegamenti per area](peer-votes.md#how-many-links-do-you-need), il grafo occupa il 15% dello spazio originale e recupera 2.622 visite nascoste invece di 2.625.

Esegui `cargo xtask sparse-inputs --archive` e [confronta sulla CPU i formati di input](sparse-inputs.md#follow-one-visitor)
per gli stessi visitatori del set di validazione di MSNBC: denso e sparso
compresso per righe (CSR). Con batch da 8.192 e un solo thread, la mediana
dei picchi di utilizzo della RAM ↓ dell’intero processo è scesa da 10,33
a 7,24 MiB. Le previsioni sono rimaste identiche.

Esegui `cargo xtask embedding-reuse --archive` e [riutilizza gli embedding originali non normalizzati](embedding-reuse.md#keep-the-original-vector)
anziché attraversare due volte gli strati nascosti. Per gli stessi 37.053
visitatori, con le impostazioni CSR di prima, la mediana del tempo totale ↓
per calcolare embedding e previsioni è scesa da 21,91 a 14,40 ms.
Le previsioni sono rimaste identiche.

Esegui `cargo notebooks shuffle`. Il file inizia a gennaio. Tra i primi 32 giorni
estratti può esserci un giorno di luglio? [Mescola 1, 4 o 18 lotti](packing.md#which-days-can-meet).
Solo con 18 si arriva a luglio. È anche la scelta con la devianza media più bassa in validazione ↓.

Nell’[esperimento MSNBC](suffix.md#follow-five-clicks), scegli il visitatore 91 e imposta la
profondità a 5. Il percorso termina con `misc`. Nell’unico esempio di
addestramento con lo stesso percorso completo, il clic successivo era
ancora su `misc`. Aumenta l’intensità da 1 a 100. La previsione più
probabile passa da `misc` (83,92%) a `local` (58,74%), il clic successivo
osservato nei dati di validazione. [Le frequenze dei percorsi più brevi](clicks.md#fit-and-reuse-history-counts)
possono pesare più di un solo esempio. Qui è utile, ma non sempre.

Esegui `cargo notebooks similar` e [segui una lettera nella lezione 19](letter-neighbors.md#follow-a-letter).
La riga 9 dei dati di validazione rappresenta una D. La riga più vicina
tra i dati di addestramento è una H con gli input standardizzati e una D
con gli embedding appresi. Prova la riga 12: stavolta trovi la lettera
giusta con gli input.

Esegui `cargo notebooks digits` e [segui una cifra nella lezione 20](digit-votes.md#follow-a-digit). Fai votare tre esempi di addestramento. Nella riga 205 di validazione, combinare i voti cambia un 8 sbagliato nell’1 corretto; nella riga 337, cambia un 2 corretto in un 1 sbagliato. Confronta le righe, poi 48 e 769 ricerche: la perdita logaritmica ↓ (più bassa è meglio) cambia anche se entrambe danno 760 risposte corrette?

Esegui `cargo xtask compact-index --archive` e [guarda due lettere scambiarsi di posto](compact-index.md#when-two-letters-swap). Alla riga 1169 dei dati di validazione di Letters, l’arrotondamento con `--index-precision int8` cambia il terzo voto: la risposta passa da E (corretta) a S (sbagliata).

Esegui `cargo notebooks links` e [confronta i grafi della lezione 15](graph-sweep.md).
Con 128 prodotti e un voto per cliente, 50 collegamenti per prodotto danno il
miglior recall@50 ↑ in validazione (70,84%). Con 5 collegamenti gli acquisti
salgono nella classifica iniziale (NDCG@10 ↑ di 0,3180). Per entrambe le
metriche è preferibile un valore più alto.

Esegui `cargo notebooks trolley`. Se cerchi tra i 128 prodotti inclusi e poi
filtri i primi cinque risultati, il cliente 0 resta senza suggerimenti.
Se cerchi solo tra i 102 prodotti idonei, ne riceve cinque. Quale prodotto passa
dal quinto al quarto posto con Int8? [Prova la lezione 39](dense-filter.md#try-the-search-in-rust).
Al passo 7, le righe sparse danno gli stessi punteggi.
[Occupano sempre meno spazio?](csr-cosine.md#when-does-csr-save-space)

Esegui `cargo xtask repeats --archive` e [conta i primi acquisti previsti](repeats.md).
Con 2.877 prodotti e un bonus di riacquisto di 1, i primi dieci suggerimenti
ne hanno individuati 28. Riservando un posto su tre a un prodotto che il
cliente non aveva mai acquistato, il totale è salito a 297.
Con 128 prodotti, esegui `cargo notebooks repeats` e [prova la stessa
regola con RankNet](repeats.md#let-ranknet-fill-the-shelf). I primi
acquisti previsti nei dieci suggerimenti passano da 366 a 463.

[Segui il cliente 0](retail.md#follow-one-shopper-across-windows) con `cargo run --example history`.
Nei 30 giorni prima del 1º agosto ha comprato 10 dei 21 prodotti nella sua cronologia.
Quanti ne conti se aggiungi `-- --within-days 8`?

[Richiedi tre righe della cronologia](retail.md#look-up-one-shopper) al 1º ottobre.
Perché `1,3976,,` compare tra due copie degli acquisti del cliente 0?

```sh
{{#include ../design/start.txt:counts}}
```

Aggiungi `--products 128` per [leggere solo gli acquisti](retail.md#work-from-events-alone).
Ottieni lo stesso CSV senza i nomi dei prodotti?
Ora aggiungi `--max-events 79149`. [Quale record supera il limite?](purchase-csv.md#try-eight-receipts)

Nell’[esempio degli otto scontrini](purchase-csv.md#export-every-earlier-buyer),
prova `--all-shoppers`. Perché il cliente 8 cambia riga tra il giorno 2 e il giorno 5?

[Genera una lista per ogni richiesta](live-profiles.md#move-the-date).
Sostituisci `--before 304` con `--before 365`. Perché ora il prodotto 116
è in cima alla lista del cliente 3976? Prova il giorno 372.
Che differenza c’è tra `no_candidates` e `no_profile`?

```sh
{{#include ../design/start.txt:live}}
```

[Segui le parole del profilo del cliente 9](inverted-cosine.md#follow-one-word).
Tra i prodotti disponibili che non ha mai comprato, solo 36 hanno una
parola in comune con il profilo. Perché lo zerbino (ID 0) è al 37º posto
con un punteggio pari a zero? Prova `--explain 22`.

```sh
{{#include ../design/start.txt:postings}}
```

[Mantieni solo i punteggi positivi](live-profiles.md#stop-at-the-last-positive-score).
Perché il cliente 598 riceve `no_positive` invece di `no_profile`?

[Riduci la larghezza del blocco](inverted-cosine.md#reuse-32-product-sums)
da 32 a 1. Perché lo zerbino rimane al 37º posto anche se la ricerca
consulta le liste 3.120 volte anziché 104?

Esegui `cargo notebooks buckets` e [segui due prodotti](hash-buckets.md#follow-two-products)
nella lezione 31. Con 256 gruppi, le due chiavi del cliente 203 finiscono
nel gruppo 159. Scegli **Hash 1,024**. Quale prodotto ha più probabilità
di essere riacquistato? Gli alberi di XGBoost danno la stessa risposta?

Esegui `cargo xtask decay --archive` e [dai più peso agli acquisti recenti](decay.md#compare-the-same-buyers).
A ottobre e novembre, su 2.877 prodotti, per 38 clienti i dieci suggerimenti
hanno previsto almeno un primo acquisto invece di nessuno.
Seleziona **Over 30 days ago**: 36 di loro non compravano da più di 30 giorni.
Perché l’NDCG@10 ↑ è sceso?

Prova con [otto prodotti disponibili](features.md#recommend-only-available-products).
Il primo suggerimento per il cliente 0 è una borsa portapranzo.
Togli `4` da `--within` e ripeti l’esempio. Quale prodotto entra nei primi tre?

[Confronta la similarità del coseno con BM25](buyer-bm25.md#who-gets-a-match).
Mantieni i 2.877 prodotti, **All** e **First-time**. Scegli **Top 20**.
Ogni metodo prevede correttamente per 617 persone l’acquisto di un prodotto
mai comprato prima. Per quante persone indovinano entrambi?

Esegui `cargo notebooks snap`. Per il [cliente 2738](buyer-bm25.md#follow-shopper-2738),
passa da **Top 4** a **Top 5**. Quale metodo trova il mazzo di carte?

Prova [l’esempio dei tre clienti e del piatto mancante](sparse-reports.md#try-three-shoppers).
Perché la recall ↑ raddoppia, passando dal **16,7% al 33,3%**, anche se
il terzo suggerimento ha un punteggio di **−1**?

```sh
{{#include ../design/start.txt:sparse_reports}}
```

[Confronta i tempi dei report](sparse-reports.md#how-long-does-a-report-take).
Con 2.877 prodotti e **Full**, passa da **Discovery** a **Ranking**.
A quali clienti corrispondono i 300.039 punteggi che CSR può ignorare?

Esegui `cargo xtask hybrid-age --archive` e [modifica solo la ricerca testuale](hybrid-age.md#change-one-search).
Con 2.877 prodotti, seleziona **Text** e **Recall@50** ↑.
Dando più peso agli acquisti recenti solo nella ricerca testuale, la recall è salita dal 30,35% al 31,23%.
Aumenta anche quando passi a 128 prodotti?

Esegui `cargo notebooks diversity` e segui l’orologio rosso nella
[lezione 18](diversity.md#move-the-red-clock). Con una penalità di 8 per
testi simili, l’orologio passa dal 2º al 5º posto per un cliente.
Su tutti gli scaffali di validazione, la sovrapposizione media dei testi ↓
scende da 0,1195 a 0,1012. I prodotti sullo stesso scaffale si somigliano
meno, ma la classifica perde un po’ di precisione: l’NDCG@10 ↑ in
validazione scende da 0,5131 a 0,5071.

## 5. Verifica un intervallo di previsione

Il modello stima il numero di anelli sul guscio di un abalone. Usa
`calibration.csv` per stabilire l’ampiezza dell’intervallo e riserva
`test.csv` alla misura della copertura. Escludi entrambi i file
dall’addestramento e dalla scelta del modello.

```sh
{{#include ../design/start.txt:intervals}}
```

In `runs/rings/regions.csv`, `lower` e `upper` indicano i limiti.
`coverage` è la frazione di valori reali che rientrano nell’intervallo.
L’obiettivo del 90% riguarda l’insieme dei dati, non ogni singolo caso.

Per adattare l’ampiezza dell’intervallo a ogni conchiglia, combina
[due modelli di regressione quantile](calibration.md#vary-the-width-by-row) con `--upper-model`.

Esegui `cargo notebooks robust` per la [prova di robustezza della lezione 17](robust.md).
In questa prova artificiale, moltiplica per dieci il numero di anelli di un esempio di addestramento ogni venti (122 etichette).
Confronta l’RMSE medio di validazione su tre seed per gli stessi 453 gusci non alterati: l’addestramento con MSE dà 4,32 anelli, quello con Huber δ=0,25 ne dà 2,09; più basso è l’RMSE ↓, meglio è.
Con le etichette originali ha vinto MSE.

Con le stesse etichette alterate e Huber δ=0,25, la [scalatura robusta](scaling.md) ha ridotto l’RMSE medio di validazione da 2,086 a 2,017 anelli. Verifica con `cargo xtask robust --scaling --archive`.

Ora, invece di fissare δ, aggiungi `huber_cutoff: 1.0` sotto `training` per [fissare la soglia di Huber a un anello](scaling.md#hold-the-cutoff-at-one-ring). Con gli stessi conteggi alterati, l’RMSE medio di validazione (più basso è, meglio è) è sceso da 2,058 anelli con la scalatura standard a 2,017 con quella robusta. La scalatura robusta ha dato risultati migliori con tutti e tre i seed.

Esegui `cargo notebooks classification` per vedere gli errori per specie.
Nei [notebook Rust](notebooks.md) puoi anche [confrontare le impostazioni](tuning.md)
con gli stessi semi casuali, senza usare i dati di test.

## 6. Confronta segnali e classifiche

```sh
{{#include ../design/start.txt:signals}}
```

Nella [lezione 23 di Rust](energy.md#follow-a-reading), confronta due
letture di validazione: `t=1011` (870 Wh) e `t=1017` (110 Wh).
Quando si prevede la seconda? A `t-6`, l’istante della prima lettura.
Più basso è l’RMSE ↓, meglio è.

Nella [lezione 24](motion.md#follow-a-window), passa da `row = 173` a
`row = 0` nei dati di validazione. In entrambe le finestre la stessa
persona è in piedi. Alla riga 173 il modello la crede seduta.
Più alta è l’accuratezza ↑, meglio è.

Chi compare in entrambi gli insiemi? Guarda l’anteprima di `group-folds`.
Nel fold 0 si riservano alla validazione 1.078 finestre di tre persone.
Le 4.884 finestre di addestramento provengono tutte dalle altre 14 persone.
[Confronta la suddivisione per persona con quella casuale per riga](folds.md).

In [`audit-labels`](time-folds.md#which-labels-are-missing), sostituisci
`--test-start 20` con `--test-start 21`. Quale consegna fa salire dallo
0% al 50% la quota di consegne in ritardo osservata in fase di validazione?

In `time-folds` la previsione per le 16:30 si fa alle 15:30.
[Riduci entrambi gli intervalli a quattro righe](time-folds.md#move-the-clock).
L’ultima lettura usata per scegliere il modello arriva alle 15:40,
dieci minuti troppo tardi.

Riporta entrambi gli intervalli a cinque righe ed esegui `backtest`.
Nel [resoconto delle cinque settimane](time-folds.md#fit-and-score-all-five-weeks)
confronta `pooled` con `equal_fold`. Perché l’RMSE ↓ passa da 90,03
a 89,60 Wh mentre il MAE ↓ resta a 48,58 Wh?

Esegui [`score-folds`](time-folds.md#rescore-the-saved-forecasts) sul CSV
originale. Perché la valutazione parte dalla riga 7.630? Le prime 7.629
letture formano lo storico. Verifica che `rows` conti solo le 5.040 previsioni.

[Trova il record 2.017 nel file esportato](score-folds.md#match-a-prediction-to-a-reading).
Passa da **Expanding** a **Rolling**. Perché la previsione cambia
mentre la lettura resta di 640 Wh?

Cerca [Online Retail nell’atlante dei benchmark](atlas-ranking.md#online-retail).
I 428.928 candidati del test formano 3.351 liste. Solo le 1.521 con
acquisti contano per l’NDCG@10 ↑. Più alto è, meglio è.

## 7. Quanti messaggi puoi controllare?

```sh
{{#include ../design/start.txt:review}}
```

Per entrambe le lezioni usa solo i dati di validazione con seed 42.
Nella [lezione 25](spam.md#choose-a-review-budget), controlla il 10% degli
875 messaggi di Spambase. Degli 87 messaggi selezionati, 86 sono spam
(precisione ↑), ma rappresentano solo il 25,83% dei 333 messaggi di spam
(richiamo ↑). Con `review_percent = 20` ne trovi 173 su 333.

Nella [lezione 26](bank.md#follow-the-calls), il modello su Bank raggiunge
un’accuratezza ↑ dell’88,93% senza mai prevedere `yes`. Eppure nelle
8.238 chiamate successive si contano 912 sottoscrizioni. Sostituisci
`parts = 3` con `parts = 2` e confronta il numero di sottoscrizioni
previste con quello effettivo.

[Confronta una lista con cinque](groups.md#one-queue-or-five).
Controllando il 10% dei contatti, le liste per giorno trovano 109 adesioni,
la lista unica 107. Quale metodo ne trova di più al 50%?

Nel [confronto dei tempi di lettura del CSV](analysis.md#compare-the-same-csv-twice),
scegli **Bank · Grouped**. La versione **Reuse** è più veloce sia nella
prima prova sia nella quarta? Esegui `cargo xtask csv-speed --archive`
per vedere tutte e sei le coppie di misure.

Ora calcola la media delle probabilità di tre modelli addestrati separatamente su Spambase.

```sh
{{#include ../design/start.txt:inbox}}
```

Apri `runs/inbox/budgets.svg`. Controllando il 10% di [un’unica lista](ensemble-review.md#where-did-20-places-go),
trovi 86 messaggi di spam su 87. Perché, se applichi il 10% a ciascuno
degli 81 gruppi, controlli solo 67 messaggi in tutto?

## 8. Quali ristoranti confronta RankNet?

```sh
{{#include ../design/start.txt:preferences}}
```

Con il seed 42, il primo aggiornamento usa i voti del cliente `U1010`.
Gli otto ristoranti formano 28 coppie. RankNet scarta le 11 coppie
a pari merito e usa i 17 confronti in un unico aggiornamento.

La prima coppia, `[71, 74]`, indica due righe di dati numerate a partire
da zero. La riga 71 (voto 1) batte la riga 74 (voto 0). Nella
[lezione 05](rank-pairs.md#follow-one-update), prova a impostare
`update = 72` per vedere un blocco di soli otto clienti.

Esegui `cargo xtask rank-weighting --archive` e [prova entrambi i metodi sulle stesse coppie](rank-weighting.md#try-the-same-pairs).
Dare più peso agli scambi di posizione in cima alla lista non sempre
migliora la classifica. Su Online Retail la validazione ha favorito Swap,
ma sul test il valore medio di NDCG@10 ↑ per tre seed è sceso leggermente
da 0,45724 (Uniform) a 0,45666 (Swap). Più alto è il valore, meglio è.

### Quando conviene interrompere l’addestramento?

```sh
{{#include ../design/start.txt:stopping}}
```

In `runs/diner-stopping/report.json` cerca il seed 123 in entrambe le
prove. `best_epoch` indica l’epoca scelta, mentre `completed_epochs`
conta anche le epoche di attesa. Con `min_delta: 0.01` l’addestramento
si è fermato dopo 6 epoche anziché 16. In validazione **NDCG@10 ↑** è
sceso da 0,8821 a 0,8573. Più alto è il punteggio, meglio è.
[Com’è andata con i nuovi clienti?](stopping.md#did-shorter-training-help)

Il secondo comando [rilegge il registro di esempio](stopping.md#replay-a-saved-run)
senza ripetere l’addestramento. Con `patience: 0` serve l’epoca 17.
Il registro si ferma alla 16, quindi compare `insufficient_history`.

### Quanti modelli verranno addestrati?

```sh
{{#include ../design/start.txt:search}}
```

L’anteprima non avvia l’addestramento. Il seme di ricerca `2026` estrae
le configurazioni **1, 3, 6 e 8** fra le dodici possibili. Con gli stessi
tre semi per ogni configurazione, `fits` indica **12** addestramenti
anziché 36. [Cosa si perde provandone solo quattro?](tuning.md#what-did-four-trials-miss)

Prova a [completare la ricerca in due sessioni](tuning.md#finish-a-search-in-stages):

```sh
{{#include ../design/start.txt:recovery}}
```

Il primo comando si ferma dopo sei addestramenti. Controlla i valori
`next_trial: 6` e `next_seed: 42`. Il secondo verifica i sei modelli,
addestra gli altri sei e sceglie la configurazione **6**.
Cerca `recovery: "reused"` nelle configurazioni 1 e 3.

[Confronta tempo e memoria](tuning.md#how-much-work-does-recovery-save).
Riprendendo la ricerca invece di ricominciare, il risparmio mediano è stato
di **2,93 s**. Perché i sei modelli salvati hanno richiesto solo 30 delle 88 epoche?

[Estendi la ricerca a sei configurazioni](tuning.md#grow-a-completed-search).
I 12 modelli vengono copiati nella nuova cartella. Restano da addestrare
solo le configurazioni 4 e 10. Quale supera la vincitrice precedente?

```sh
{{#include ../design/start.txt:extend}}
```

[Confronta le due vincitrici](tuning.md#is-it-faster-to-extend-the-search).
Estendere la ricerca ha richiesto **1,72 s**, contro **4,19 s** per ripetere
da zero l’addestramento. La configurazione 10 vince in media. Quale ordina
meglio i ristoranti con il seed 42?

Usa i tre modelli della configurazione 10 per assegnare un punteggio a
ogni ristorante, poi [ordina i ristoranti per punteggio medio](ensemble.md#rank-the-mean-score).

```sh
{{#include ../design/start.txt:rankmean}}
```

In validazione, l’NDCG@10 ↑ della classifica combinata è **0,8687**,
contro una media di **0,8658** per i tre modelli. Più alto è, meglio è.
In `runs/diner-six/top3.csv`, quale ristorante è primo per il cliente `U1004`?

[Riutilizza una sola sessione Rust](ensemble.md#serve-one-diner-at-a-time)
per tutti i 28 clienti. Confronta gli 84 suggerimenti con il file CSV.
Quali due ristoranti hanno lo stesso punteggio per `U1004`?

```sh
{{#include ../design/start.txt:rankserve}}
```

[Confronta gli stessi tre modelli con `k=10`](ensemble-session.md#compare-one-request).
Seleziona **Restaurants · Rows**. Con i modelli già caricati, il tempo
per richiesta è sceso da 6,63 a 5,76 µs. Passa a **Peak RAM**. Quale
metodo ha usato meno memoria in tutte e sei le prove? Per entrambe le
misure è meglio un valore più basso.

### Consiglia tre ristoranti a ogni cliente

Addestra il modello, poi [ordina la lista di ciascun cliente separatamente](ranking.md#serve-one-list-at-a-time).

```sh
cargo tabrivet train examples/restaurants/ranking.yaml --run runs/dining
cargo run --no-default-features --example rank_session -- runs/dining/best.safetensors
```

Guarda il primo risultato per `U1004`. Il ristorante `135106` è in testa,
anche se era ottavo nella lista iniziale (`index = 7`). A parità di
punteggio, ha la precedenza la riga che compare prima nella lista iniziale.

Ora [aggiungi l’identificativo del ristorante](rank-inputs.md#try-two-restaurant-models)
con `venue.yaml`. Confronta la prima e l’ultima riga: i canali passano
da 38 a 169, ma su un Mac a 64 bit ogni sessione riserva sempre 224 byte.

## 9. Quale prodotto entra nei primi dieci?

```sh
{{#include ../design/start.txt:shoppers}}
```

[Lezione 27](shoppers.md#follow-the-purchase): Online Retail (validazione,
seed 42). Confronta le posizioni aggiungendo i voti di al massimo
200 clienti simili: cliente 1754, prodotto 115 (bicchiere da tè), 17 → 9;
cliente 1512, prodotto 53 (borsa portapranzo), 10 → 12.

Contano solo le prime dieci posizioni. Più alto è NDCG@10 ↑, meglio è.
Passa da `Gain` a `Loss` nel visualizzatore oppure modifica `shopper`,
`product` e `k` al passo 2. Cambia solo la visualizzazione dei voti.

## 10. A quale frequenza il rumore è più forte?

Esegui `cargo notebooks airfoil`. Nella [scansione di frequenza 15](airfoil.md#follow-a-sweep)
dei dati di validazione, quale curva raggiunge il massimo a 4.000 Hz come
i valori misurati, `Raw` o `Logged`? Al passo 5 della [lezione 28](notebooks.md),
imposta `sweep = 12` ed esegui di nuovo solo quella cella. Quale previsione
si avvicina di più alla misura a 200 Hz?

Esegui `cargo notebooks ramps` e [segui la misura a 500 Hz di Airfoil](piecewise.md)
nella lezione 32. In `examples/airfoil/ramp5.yaml`, `piecewise_bins` definisce
cinque rampe per la frequenza. Al passo 4, passa a `i = 3` (400 Hz).
Quale rampa cambia valore?

Verifica i limiti al passo 5: sotto il minimo osservato durante
l’addestramento le cinque rampe restano a 0, sopra il massimo restano a 1.
Se manca la frequenza (`None` in `examples/piecewise.rs`), le rampe
valgono tutte 0, ma l’indicatore del dato
mancante passa da 0 a 1. Confronta gli RMSE ↓ di validazione in dB:
più basso è l’errore, meglio è.

Esegui `cargo notebooks ensemble` e [confronta tre previsioni](ensemble.md)
al passo 3 della lezione 33. Cambia `row` da `1` a `17` ed esegui di nuovo
quella cella. Quale valore si avvicina di più ai 110,515 dB misurati dal
microfono alla riga 17: la previsione con seed 42 o la media delle tre
previsioni? Più piccolo è l’errore assoluto, meglio è.

## 11. Un robot entra nella band. In quale sezione va la notizia?

Esegui `cargo notebooks headlines`. I 16 titoli della [lezione 29](notebooks.md)
sono inventati. [Riscrivi il titolo](headlines.md#rewrite-the-headline):
togli `on stage` da `Robot joins band on stage`. Quale parola scompare
dall’elenco delle parole note? Quale argomento supera `entertainment`?

Controlla la tua risposta: `stage` scompare e `technology` passa in testa.

## 12. Due pareri sulla zuppa. Il modello li distingue?

Esegui `cargo notebooks reviews`. Nella [lezione 30](notebooks.md),
[prova due recensioni inventate di un ristorante](reviews.md#try-a-review):
`Delightful soup` e `Disappointing soup`. Con le sole parole, entrambe
hanno la stessa probabilità di essere positive (**50,37%**) perché il
modello non riconosce nessuna parola in nessuna delle due. Quale ottiene
la probabilità più alta se aggiungi le terne di caratteri? Perché?

Controlla la tua risposta: vince `Delightful soup`, **94,01%** contro **3,14%**.
`Delightful` ha in comune `del`, `eli` e `lig` con `delights`, una parola
incontrata durante l’addestramento.

```sh
{{#include ../design/start.txt:bundle}}
```

[Esamina il modello salvato](bundles.md). Usa **84 parole** e **349 terne
di caratteri**. In `labels`, `positive` è al secondo posto. Apri
`runs/soup.csv` e controlla i primi due valori di `p_positive`.

[Prova tre messaggi](messages.md#try-three-messages) nella stessa sessione Rust.
Il primo messaggio si ripete alla fine. I valori di `p_positive` del primo
e del terzo messaggio coincidono?

```sh
{{#include ../design/start.txt:messages}}
```

Sì, entrambi sono pari al **94,01%**. Il secondo messaggio ottiene il **3,14%**.

[Ottieni probabilità e vettori in un solo passaggio](text-pair.md#read-the-two-scores).
Confronta `embedding_0` ed `embedding_1` in `runs/soup-vectors.csv`.
Quale punteggio è più alto nella seconda recensione?

```sh
{{#include ../design/start.txt:withvector}}
```

Vince `embedding_0`: **1,71** per la classe negativa contro **−1,71**
per quella positiva. [Confronta una chiamata con due](text-pair.md#compare-one-message).
Sui titoli di giugno, con ReLU 32, una sola chiamata ha ridotto del
**37,25%** il tempo per messaggio a regime.

```sh
{{#include ../design/start.txt:groups}}
```

Apri `runs/focus.svg` e [confronta le sei recensioni per tema](groups.md#six-reviews).
Il modello ha classificato correttamente tutte e quattro le recensioni
di `dish`, ma solo una delle due di `mixed`. Quale gruppo ha la
**perdita logaritmica ↓** più alta?

**Quale titolo compare per primo?**

[Cerca tra sei titoli inventati con BM25](story-search.md#try-three-queries).
Apri `runs/harbor.csv`. Quando cerchi `Ferry`, perché nella colonna `index`
il 2 compare prima del 4? Perché non c’è nessuna riga per `Orchard`?

```sh
{{#include ../design/start.txt:story}}
```

I due titoli sul traghetto ottengono entrambi **1,112357** punti. A parità
di punteggio, prevale la riga che viene prima nel catalogo. Nessun titolo
contiene `Orchard`, quindi `empty_lists` vale **1**.

[Confronta due elenchi di notizie reali](story-search.md#follow-one-query).
Per la ricerca 0 di giugno, entrambi i metodi trovano due titoli sullo
stesso evento tra i primi cinque. Quale ne trova altri due se ne mostri dieci?

[Segui il titolo 14936 in tre motori BM25](story-engines.md#follow-one-title).
Perché sale dal decimo al nono posto? Solo la libreria `bm25` gli
assegna un punteggio più alto di quello del titolo 3859. Negli altri
due motori c’è parità e viene prima l’identificativo più piccolo.

[Prova il limite di 3 MiB con il catalogo Unique](story-build.md#choose-a-limit).
L’indice BM25 rientra nel limite. Perché TF-IDF richiede 395.272 byte in più per gli stessi titoli?

[Salva l’indice e ripeti la ricerca](story-search.md#save-the-index-for-later).
`text query` legge l’indice al posto del catalogo. Confronta `runs/reopened.csv`
con `runs/harbor.csv`. I quattro risultati dovrebbero coincidere, compresi
i punteggi e l’ordine a parità di punteggio.

```sh
{{#include ../design/start.txt:savedstory}}
{{#include ../design/start.txt:harbor}}
```

Al passo 5 della [lezione 37](story-search.md#try-three-queries), sostituisci
`Ferry` con `Harbor lighthouse`. Hai già letto le notizie delle righe 0 e 2.
Se escludi queste righe, quali titoli pensi di trovare ai primi due posti?

Ora [cerca solo nelle righe 1, 3 e 4](story-search.md#search-only-available-titles).
In `runs/available.csv`, quale titolo è al secondo posto?

```sh
{{#include ../design/start.txt:within}}
```

## 13. Quanto dura il suono della campana?

Una campana immaginaria suona per 6, 6, 2 e 10 secondi. L’ingresso è
sempre lo stesso. Quale durata prevederesti per tutti e quattro i casi?

```sh
{{#include ../design/start.txt:bells}}
```

Confronta i due file `seconds.csv`. Senza pesi abbiamo ottenuto **6 s**.
Con `training.weight_column: share` le quattro righe formano un unico
batch. Le prime due hanno peso zero e i 10 s contano il triplo dei 2 s.
La durata ottimale è **(2 + 3 × 10) / 4 = 8 s**.

Perché l’**RMSE ↓** è salito da 3 a circa 3,61 s? In validazione,
3 e 9 s hanno lo stesso peso. [Modifica i pesi](row-weights.md#change-one-weight).
In `skip.yaml` le prime due righe formano un batch a parte. Dovresti
vedere un batch saltato e un solo aggiornamento.

Nella [lezione 35](weighted-evaluation.md#count-the-listeners) le due
previsioni restano fisse. Se dai un voto a ogni registrazione, l’**RMSE ↓**
per la previsione di 8 s è di 3,606 s. Una persona ha ascoltato la
registrazione di 3 s e tre hanno ascoltato quella di 9 s. Se dai un voto
a ogni ascoltatore, l’RMSE scende a 2,646 s. Prova `--prediction short`.
Perché con la previsione di 6 s ottieni un RMSE di 3 s in entrambi i casi?

```sh
{{#include ../design/start.txt:listeners}}
```

Nella [lezione 36](cross-validation.md#nine-trips-two-stops) il
tabellone indica sempre 4 minuti di attesa per l’autobus. A Market
sbaglia di 1 minuto tutte e otto le volte, a Hill di 7 minuti nell’unica
attesa. L’**RMSE ↓** complessivo è di 2,517 minuti, la media degli RMSE
delle due fermate è di 4 minuti. Se diamo lo stesso peso alle fermate
prima di estrarre la radice quadrata, otteniamo 5 minuti.
`--equal-groups stop` conta le corse per ogni fermata. Nell’esercizio
interattivo, porta l’errore a Hill a 1 minuto. I tre risultati coincidono?

```sh
{{#include ../design/start.txt:stops}}
```

Esegui `cargo xtask sections --archive --by-section` e [confronta due sezioni di notizie](sections.md#follow-one-section).
Nei dati di addestramento, al quinto clic **29.826** visitatori erano su
`frontpage` e **401** su `bbs`. Se dai lo stesso peso totale a ogni sezione,
la **perdita logaritmica ↓** al sesto clic diminuisce per entrambi i gruppi?

[Intervalli e classi](calibration.md) · [Altri esempi](recipes.md) · [Configurazione](config.md) · [Lingue](languages.md)
