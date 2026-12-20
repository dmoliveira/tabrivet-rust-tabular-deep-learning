# Erste Schritte mit TabRivet

Hier bestimmst du Blumenarten und empfiehlst Bücher. Installiere Git,
Rust ab Version 1.90 und Cargo. Das CPU-Training läuft in Rust.
Die Beispieldaten sind im Projekt enthalten.

## 1. Daten prüfen

```sh
{{#include ../design/start.txt:check}}
```

Erwarte 90 Zeilen für das Training und 30 für die Validierung. Das Modell
unterscheidet drei Arten anhand von vier Messwerten. Hebe die 30 Testzeilen
für die abschließende Prüfung auf.

Für größere Datensätze kannst du [ein externes Laufwerk verwenden](config.md#use-an-external-drive).
Setze `TABRIVET_DATA_ROOT` auf den absoluten Pfad eines vorhandenen Ordners.
Prüfe ihn mit `cargo xtask data-root`. In der YAML-Datei steht dann etwa `"@data/bike/train.csv"`.

## 2. Training unterbrechen und fortsetzen

```sh
{{#include ../design/start.txt:train}}
```

Der erste Befehl stoppt nach sieben Schritten. `resume` stellt die Gewichte
und die Reihenfolge der Zeilen wieder her. Ändere die CSV-Dateien während
der Pause nicht. Wähle für jeden neuen Versuch ein eigenes Verzeichnis.

## 3. Modell bewerten und Vorhersagen speichern

```sh
{{#include ../design/start.txt:score}}
```

`best.safetensors` enthält das Modell mit dem niedrigsten `log_loss` auf
den Validierungsdaten. Besonders stark zählen Fehler, bei denen das
Modell sehr sicher war. Für `accuracy`, den Anteil richtiger Vorhersagen,
gilt: je höher, desto besser.
`runs/flowers/predictions.csv` enthält für jede Zeile die Klasse und drei
Wahrscheinlichkeiten in der ursprünglichen Zeilenfolge.

In `confusion_matrix` stehen die Zeilen für die tatsächliche Art und
die Spalten für die vorhergesagte Art. Außerhalb der Diagonale siehst du die Fehler.

In `top2.csv` stehen die beiden wahrscheinlichsten Arten für jede Blume.
Der Eintrag `k = 2` unter `top_k_accuracy` zeigt, wie oft die richtige Art
dabei war. [Probiere es mit 26 Buchstaben aus](classification.md#shortlist-three-letters).

[Probiere drei Vorhersagen für eine handgeschriebene Ziffer aus](ensemble-review.md#shortlist-three-digits).
Erweitere für Bild 414 aus den Validierungsdaten die Liste von zwei auf drei Einträge.
Welche Ziffer kommt hinzu? Haben sich die ersten beiden Wahrscheinlichkeiten geändert?

[Schlage drei Nachrichtenressorts vor](class-session.md#follow-one-reader).
Vergleiche für Besucher 13 aus den Validierungsdaten die Ergebnisse von **Seed 42**, **Seed 7** und **Seed 123** mit dem von **Mean**.
Welches Ressort erscheint erst, wenn du die drei Wahrscheinlichkeiten je Ressort mittelst?
Hat der Leser dieses Ressort gewählt?

[Miss, wie lange es dauert, dieselben drei Ressorts vorzuschlagen](class-speed.md#time-the-same-list).
Wähle bei **MSNBC · Mean** die Einstellung **Dense · 512** und teile **Rows/s** durch **Calls/s**.
Warum liegt das Ergebnis unter 512?

[Nutze eine Liste für mehrere Leser](row-groups.md#compare-the-batches).
Vergleiche bei **MSNBC** und **CSR** die Werte von **Retained bytes** für **Whole file** und **32**.
Warum kann **Grouped** bei kleinen Batches mehr Speicher benötigen?

### Drei Vorhersagen aus einem Trainingslauf

```sh
{{#include ../design/start.txt:shared}}
```

Vergleiche in `runs/petals` für die erste Blume im Validierungssatz den
Wert `probability_2`. `first.csv` zeigt die Schätzung von Mitglied 0 für
die Art virginica, `mean.csv` den [Mittelwert aller drei](ensemble.md#train-three-members-together).

Öffne `widths.svg`. [Finde die beiden Fehler](groups.md#two-missed-flowers)
bei Blütenblattbreiten von 1,5 und 1,6 cm. Wie viele Blumen sind in jeder Gruppe?

Führe `cargo notebooks petals` aus. Ändere in [Lektion 38](shared-ensemble.md#try-two-flowers)
`row` von `1` auf `13`. Alle drei Mitglieder lagen bei der Blumenart falsch.
Ergibt der Mittelwert ihrer Wahrscheinlichkeiten die richtige Art?
[Vergleiche die Modellgrößen](shared-ensemble.md#compare-file-size-and-ram) für Digits:
398.880 → 142.680 Byte. Ist der Log Loss ↓ auf den Testdaten gestiegen oder gesunken?

[Vergleiche ein Netz mit drei Netzen, die sich Gewichte teilen](tuning.md#compare-one-network-with-three-shared-members).
Wähle für die Autodaten erst **42 + 7**, dann **All three**. Welches Modell
hat jeweils den niedrigeren mittleren Log Loss ↓ auf den Validierungsdaten?
Wie stark verändert der Startwert **123** das Ergebnis?

### Klassenwahrscheinlichkeiten anpassen

[Kalibriere die Wahrscheinlichkeiten](classification.md#adjust-the-probabilities)
für die Buchstabenerkennung mit `calibration.csv`. Die Reihenfolge der
Klassen bleibt gleich. Vergleiche den **Log Loss ↓** vor und nach der
Kalibrierung auf den separaten Testdaten in `test.csv`. Je kleiner, desto besser.

```sh
{{#include ../design/start.txt:probabilities}}
```

Öffne `runs/probabilities/before.svg` und `after.svg` und vergleiche für jedes Band die mittlere Konfidenz (Kreis) mit der Genauigkeit (Raute). [Mehr zum Zuverlässigkeitsdiagramm](classification.md#plot-reliability).

[Vergleiche zwei handgeschriebene Ziffern](shared-temperature.md#try-the-same-guess-twice).
Wähle bei Seed **42** die Einstellung **Fitted**. Das Modell sagt für
die Zeilen 6 und 10 jeweils eine **9** voraus. Wo steht tatsächlich eine **5**?
Warum steigt der Log Loss für diese Zeile, wenn das Modell sicherer wird?
Führe `cargo notebooks prism` aus und öffne `digit.svg`. In [Zeile 679](shared-temperature.md#can-the-first-two-guesses-both-gain-probability)
steigen die Wahrscheinlichkeiten für 4 und 5. Bei welcher Ziffer sinkt die Wahrscheinlichkeit am stärksten?

[Vergleiche zwei Stapelgrößen](shared-scratch.md#try-two-batch-sizes).
Wähle bei **Spambase** die Messgröße **Heap requests** und wechsle von
**Dense · 1** zu **Dense · 32**. Warum braucht **Reuse** für 425
Nachrichten nur 439 Speicheranforderungen?

[Miss die Verarbeitungszeit für dieselben Nachrichten](shared-speed.md#compare-one-call-with-a-batch).
Behalte **Scaled · full** und **Dense · 32** bei.
Vergleiche **Rows/s** und **Calls/s**.
Warum sind es im Schnitt weniger als 32 Zeilen pro Aufruf?
Wie viele Nachrichten enthält der letzte Aufruf?

[Probiere eine feste Breite aus](residual-speed.md#compare-the-two-builds).
Wähle für **Spambase** die Einstellungen **Scaled · top 1** und **Rows · 32**.
Vergleiche **Warm call** und **p99**.
Hat **Fixed** bei beiden Zeitmessungen alle sechs Runden gewonnen?

[Verfolge den Schlüssel eines Käufers](shared-categories.md#compare-the-input-buffers).
Lass **Mean** und **Direct · 1** eingestellt. Verringere die Zahl der Hash-Buckets
von **256** auf **128**. Warum muss **Dense scratch** jetzt pro Aufruf nur einmal Speicher anfordern?

## 4. Bücher mit YAML empfehlen

```yaml
{{#include ../examples/shelf/recommend.yaml}}
```

`target` steht für die Relevanz, `group` für den Besuch und `categorical`
für die Textspalten. Sortiere die Zeilen nach Besuch. Halte alle Zeilen
eines Besuchs beim Aufteilen der Daten zusammen.

```sh
{{#include ../design/start.txt:books}}
```

In `runs/books/books.csv` stehen zwei Titel pro Person. `vectors.csv` enthält
16 Werte pro Kandidat. Für die Vorhersage einer Zahl probiere
`examples/mpg/regression.yaml` aus.

```sh
{{#include ../design/start.txt:bookmarks}}
```

In [Lektion 34](rank-map.md#move-the-second-bookmark) steht in beiden Listen
ein passendes Buch an erster Stelle. Rückt der zweite Treffer von Platz
fünf auf Platz zwei vor, steigt **MAP@5 ↑** von **0,70 auf 1,00**.
MRR@5 bleibt bei 1. Setze in Schritt 2 `second = 3`. Wie ändert sich MAP@3?

In `cargo notebooks regression` misst der **RMSE ↓** den Fehler in Meilen
pro Gallone. Große Abweichungen wiegen schwerer. Je kleiner der Wert,
desto besser. [Ergebnisse und Diagramme](evaluation.md).

Vergleiche TabRivet, XGBoost und scikit-learn in [Bench Atlas](bench-atlas.md).
Wähle **Bike Sharing**, dann **Warm p95**. Wie lange dauert eine Anfrage
mit 64 Zeilen? Prüfe auch den Vorhersagefehler und den Spitzenwert des Speicherverbrauchs.

Vergleiche bei [IEEE-CIS](bench-atlas.md#how-many-frauds-can-reviewers-catch)
**Frauds found** und **ROC-AUC**. Helfen frühere Transaktionen, wenn du
nur 1 % aller Zahlungen prüfen kannst?

Welches Modell erreicht bei [Olist](bench-atlas.md#which-orders-will-arrive-late)
die höchste **Average precision**? Erkennt es auch die meisten verspäteten
Lieferungen, wenn du nur 96 Bestellungen prüfst?
Wie viele weitere verspätete Lieferungen waren nach
[vier Wochen](bench-atlas.md#what-if-we-wait-four-weeks) bekannt?
[Welche zusätzlichen Daten](bench-atlas.md#which-labels-changed-the-winner) brachten bei Route das andere Modell in Führung?
Welches Modell erkennt mit [linearen Rampen](bench-atlas.md#do-ramps-help-on-olist) 16 verspätete Lieferungen?

Wähle bei [Concrete](bench-atlas.md#what-if-you-train-again) **Seed 123**.
Welche XGBoost-Version hat den niedrigeren RMSE? Vergleiche sie mit **Ramps 32**.
Hat bei [neuen Mischungen](bench-atlas.md#do-ramps-still-help-with-extra-features)
das Modell mit dem kleinsten Validierungsfehler auch den kleinsten Testfehler?

```sh
{{#include ../design/start.txt:analyze}}
```

Öffne die [Korrelationsmatrix](analysis.md) in `runs/cars.svg`. Schwerere
Autos fuhren mit einer Gallone Kraftstoff meist weniger Meilen
(**r = −0,89**). Für zwei Autos fehlt die Motorleistung. Die betreffenden
Zellen berücksichtigen daher nur 278 Autos.

Öffne `runs/calendar.svg` für die [Fahrradvermietung](analysis.md#plot-category-shift).
Auf Juli bis September entfallen 92 der 547 Trainingstage und alle 92
Validierungstage. Die **83,18 %** geben an, wie stark sich die Verteilung
der Tage auf die Monate ändert. Das ist kein Vorhersagefehler.

Verschiebst du Gewicht und PS gemeinsam für dasselbe Auto, steigt der RMSE
für die 58 Validierungsautos über 10 zufällige Durchläufe im Mittel um 5,30 mpg.
Ein niedrigerer RMSE ist besser. Das misst, wie stark sich das Modell darauf
stützt, nicht Ursache und Wirkung. [Zusammengehörige Merkmale gemeinsam verschieben](embeddings.md#shuffle-related-inputs-together).

```sh
{{#include ../design/start.txt:shuffle}}
```

Bei der [Validierung von Microsoft Web](msweb.md#when-a-shuffle-helps) erhöhte das Mischen des Texts NDCG@10 ↑ im Mittel um 0,00045; der berichtete Anstieg des Ranking-Verlusts ist daher negativ.

Probiere `cargo playbook --peer-votes` aus. Jede Person im Referenzdatensatz
[verteilt eine Stimme auf die anderen besuchten Bereiche](peer-votes.md).
Mit diesem Merkmal anstelle der mittleren Konfidenz stieg der NDCG@10 ↑
auf den Validierungsdaten von Microsoft Web von 0,54914 auf 0,56576 (Seed 42).

Teste die Regel allein mit `cargo xtask peer-links --archive`.
Mit [zehn Links pro Bereich](peer-votes.md#how-many-links-do-you-need)
braucht der Graph 15 % des ursprünglichen Speicherplatzes und findet 2.622 statt 2.625 ausgeblendete Besuche.

Starte `cargo xtask sparse-inputs --archive` und [vergleiche auf der CPU die Eingabeformate](sparse-inputs.md#follow-one-visitor)
für dieselben Besucher im MSNBC-Validierungssatz: dichte Matrix und
zeilenweise komprimierte dünn besetzte Matrix (CSR). Bei einer Batchgröße
von 8.192 und einem Thread sank der Spitzenverbrauch an RAM ↓
für den gesamten Prozess im Median von
10,33 auf 7,24 MiB. Die Vorhersagen blieben gleich.

Starte `cargo xtask embedding-reuse --archive` und [verwende die ursprünglichen, nicht normalisierten Embeddings erneut](embedding-reuse.md#keep-the-original-vector),
statt die verborgenen Schichten zweimal zu durchlaufen. Für dieselben
37.053 Besucher sank mit den CSR-Einstellungen von oben die Gesamtzeit ↓
für Embedding und Vorhersage im Median von 21,91 auf 14,40 ms.
Die Vorhersagen blieben gleich.

Starte `cargo notebooks shuffle`. Die Datei beginnt im Januar. Kann unter den
ersten 32 gezogenen Tagen ein Julitag sein? [Mische 1, 4 oder 18 Batches](packing.md#which-days-can-meet).
Nur der Block mit 18 Batches reicht bis Juli. Er hat auch die niedrigste mittlere
Poisson-Devianz auf den Validierungsdaten ↓.

Wähle im [MSNBC-Experiment](suffix.md#follow-five-clicks) Besucher 91 und Tiefe 5.
Der Pfad endet mit `misc`. Im einzigen Trainingsbeispiel mit genau diesem
Pfad folgte erneut `misc`. Erhöhe die Stärke von 1 auf 100.
Die wahrscheinlichste Vorhersage wechselt von `misc` (83,92 %) zu
`local` (58,74 %), dem tatsächlichen nächsten Klick in den Validierungsdaten.
[Häufigkeiten kürzerer Pfade](clicks.md#fit-and-reuse-history-counts) können
mehr wiegen als ein einzelnes Beispiel. Hier hilft das, aber nicht immer.

Starte `cargo notebooks similar` und [folge einem Buchstaben in Lektion 19](letter-neighbors.md#follow-a-letter).
Zeile 9 der Validierungsdaten zeigt ein D. Die nächste Zeile im Trainingssatz
zeigt bei standardisierten Eingaben ein H, bei gelernten Embeddings ein D.
Probier Zeile 12 aus: Diesmal liefern die Eingaben den richtigen Buchstaben.

Starte `cargo notebooks digits` und [folge einer Ziffer in Lektion 20](digit-votes.md#follow-a-digit). Lass drei Trainingsbeispiele abstimmen. In Zeile 205 der Validierungsdaten macht das Mischen der Stimmen aus einer falschen 8 die richtige 1; in Zeile 337 wird aus einer richtigen 2 eine falsche 1. Vergleiche die Zeilen und dann 48 mit 769 Suchvorgängen: Ändert sich der Log-Loss ↓ (niedriger ist besser), obwohl beide 760 richtige Ergebnisse liefern?

Starte `cargo xtask compact-index --archive` und [beobachte, wie zwei Buchstaben die Plätze tauschen](compact-index.md#when-two-letters-swap). In Zeile 1169 der Validierungsdaten von Letters ändert die Rundung mit `--index-precision int8` die dritte Stimme. Aus einem richtigen E wird ein falsches S.

Starte `cargo notebooks links` und [vergleiche die Graphen aus Lektion 15](graph-sweep.md).
Bei 128 Produkten und einer Stimme pro Käufer ergaben 50 Verbindungen pro Produkt
den höchsten Recall@50 ↑ auf den Validierungsdaten (70,84 %). Vor der Neusortierung
war NDCG@10 ↑ mit 5 Verbindungen am höchsten (0,3180). Für beide Werte gilt: höher ist besser.

Starte `cargo notebooks trolley`. Wenn du alle 128 mitgelieferten Produkte
durchsuchst und dann die ersten fünf Treffer filterst, erhält Käufer 0 keine
Vorschläge. Beschränkst du die Suche auf die 102 infrage kommenden Produkte,
erhält er fünf. Welches Produkt rückt mit Int8 von Platz fünf auf Platz vier vor?
[Probiere Lektion 39 aus](dense-filter.md#try-the-search-in-rust).
In Schritt 7 liefern dünn besetzte Zeilen dieselben Werte.
[Brauchen sie immer weniger Speicher?](csr-cosine.md#when-does-csr-save-space)

Starte `cargo xtask repeats --archive` und [zähle die Treffer bei Erstkäufen](repeats.md).
Bei 2.877 Produkten und einem Wiederkaufsbonus von 1 gab es unter den
ersten zehn Vorschlägen 28 solcher Treffer. Reserviert man jeden dritten
Platz für ein bisher nicht gekauftes Produkt, steigt die Zahl auf 297.
Starte `cargo notebooks repeats` für 128 Produkte und [teste dieselbe
Regel mit RankNet](repeats.md#let-ranknet-fill-the-shelf). Die Zahl der
Treffer bei Erstkäufen unter den ersten zehn Vorschlägen stieg von 366 auf 463.

[Verfolge die Einkäufe von Kunde 0](retail.md#follow-one-shopper-across-windows) mit `cargo run --example history`.
In den 30 Tagen vor dem 1. August kaufte er 10 der 21 Produkte aus seiner Kaufhistorie.
Wie viele zählen noch, wenn du `-- --within-days 8` anhängst?

[Rufe drei Zeilen der Kaufhistorie ab](retail.md#look-up-one-shopper), Stand 1. Oktober.
Warum steht `1,3976,,` zwischen zwei identischen Listen der Einkäufe von Kunde 0?

```sh
{{#include ../design/start.txt:counts}}
```

Füge `--products 128` hinzu, um [nur die Käufe einzulesen](retail.md#work-from-events-alone).
Erhältst du ohne die Produktnamen dieselbe CSV-Datei?
Füge nun `--max-events 79149` hinzu. [Welcher Datensatz überschreitet die Grenze?](purchase-csv.md#try-eight-receipts)

Probiere `--all-shoppers` im [Beispiel mit acht Kassenbons](purchase-csv.md#export-every-earlier-buyer).
Warum steht Kunde 8 an Tag 5 in einer anderen Zeile als an Tag 2?

[Erstelle für jede Anfrage eine Liste](live-profiles.md#move-the-date).
Ersetze `--before 304` durch `--before 365`. Warum steht Produkt 116
jetzt bei Kunde 3976 an erster Stelle? Probiere Tag 372 aus.
Was unterscheidet `no_candidates` von `no_profile`?

```sh
{{#include ../design/start.txt:live}}
```

[Folge den Wörtern im Profil von Kunde 9](inverted-cosine.md#follow-one-word).
Nur 36 der infrage kommenden Produkte haben ein Wort mit dem Profil
gemeinsam. Warum liegt die Fußmatte (ID 0) mit null Punkten auf Platz 37?
Probiere `--explain 22` aus.

```sh
{{#include ../design/start.txt:postings}}
```

[Behalte nur positive Werte](live-profiles.md#stop-at-the-last-positive-score).
Warum erhält Kunde 598 `no_positive` statt `no_profile`?

[Ändere die Blockbreite](inverted-cosine.md#reuse-32-product-sums)
von 32 auf 1. Warum bleibt die Fußmatte auf Platz 37, obwohl die Suche
jetzt 3.120-mal statt 104-mal auf die Listen zugreift?

Starte `cargo notebooks buckets` und [vergleiche zwei Produkte](hash-buckets.md#follow-two-products)
in Lektion 31. Bei 256 Gruppen landen beide Schlüssel von Kunde 203 in
Gruppe 159. Wähle **Hash 1,024**. Welches Produkt kauft der Kunde mit
höherer Wahrscheinlichkeit erneut? Sehen die Bäume von XGBoost das genauso?

Starte `cargo xtask decay --archive` und [gewichte jüngere Käufe stärker](decay.md#compare-the-same-buyers).
Bei 2.877 Produkten hatten im Oktober und November 38 Käufer in den ersten
zehn Vorschlägen nun mindestens einen Treffer bei Erstkäufen statt zuvor
keinen. Wähle **Over 30 days ago**: Bei 36 von ihnen lag der letzte Kauf
mehr als 30 Tage zurück. Warum sank der NDCG@10 ↑?

Probiere es mit [acht lieferbaren Produkten](features.md#recommend-only-available-products).
Kunde 0 bekommt zuerst eine Mittagstasche vorgeschlagen. Entferne `4`
aus der Liste hinter `--within` und starte das Beispiel erneut. Welches
Produkt rückt unter die ersten drei?

[Vergleiche Kosinusähnlichkeit und BM25](buyer-bm25.md#who-gets-a-match).
Lass 2.877 Produkte, **All** und **First-time** eingestellt und wähle **Top 20**.
Beide Verfahren sagen für jeweils 617 Personen den erstmaligen Kauf eines
Produkts richtig voraus. Bei wie vielen Personen liegen beide richtig?

Führe `cargo notebooks snap` aus. Wechsle bei [Kunde 2738](buyer-bm25.md#follow-shopper-2738)
von **Top 4** zu **Top 5**. Welches Verfahren empfiehlt das Kartenspiel?

Probiere das [Beispiel mit drei Kunden und dem fehlenden Teller](sparse-reports.md#try-three-shoppers)
aus. Warum verdoppelt sich der Recall ↑ von **16,7 % auf 33,3 %**,
obwohl der dritte Vorschlag den Wert **−1** hat?

```sh
{{#include ../design/start.txt:sparse_reports}}
```

[Vergleiche die Laufzeit pro Bericht](sparse-reports.md#how-long-does-a-report-take).
Lass 2.877 Produkte und **Full** ausgewählt. Wechsle von **Discovery**
zu **Ranking**. Zu welchen Kunden gehören die 300.039 Werte, die CSR überspringen kann?

Starte `cargo xtask hybrid-age --archive` und [ändere nur die Textsuche](hybrid-age.md#change-one-search).
Wähle bei 2.877 Produkten **Text** und **Recall@50** ↑.
Als jüngere Käufe nur bei der Textsuche stärker gewichtet wurden, stieg der Recall von 30,35 % auf 31,23 %.
Steigt er auch, wenn du auf 128 Produkte wechselst?

Starte `cargo notebooks diversity` und verfolge die rote Uhr in
[Lektion 18](diversity.md#move-the-red-clock). Setze den Strafwert für
ähnliche Texte auf 8. Bei einem Kunden rutscht die Uhr von Platz 2 auf 5.
Über alle Regale im Validierungssatz sinkt die mittlere Textüberlappung ↓
von 0,1195 auf 0,1012. Die Produkte im selben Regal ähneln sich weniger,
aber die Rangfolge wird etwas ungenauer: NDCG@10 ↑ sinkt bei der
Validierung von 0,5131 auf 0,5071.

## 5. Prüfe ein Vorhersageintervall

Das Modell schätzt die Anzahl der Ringe an der Schale einer Seeohrschnecke.
Bestimme mit `calibration.csv` die Intervallbreite und miss die Abdeckung
mit `test.csv`. Verwende beide Dateien weder zum Training noch zur
Modellauswahl.

```sh
{{#include ../design/start.txt:intervals}}
```

In `runs/rings/regions.csv` stehen die Grenzen `lower` und `upper`.
`coverage` zeigt, welcher Anteil der tatsächlichen Werte im Intervall
liegt. Die angestrebten 90 % gelten im Mittel, nicht für jeden Einzelfall.

Um die Intervallbreite an jede Schale anzupassen, kombiniere mit
`--upper-model` [zwei Quantilmodelle](calibration.md#vary-the-width-by-row).

Starte `cargo notebooks robust` für den [Robustheitstest aus Lektion 17](robust.md).
Multipliziere in diesem künstlichen Stresstest bei jedem 20. Trainingsbeispiel die Ringzahl mit zehn (122 Labels).
Vergleiche den mittleren Validierungs-RMSE über drei Seeds für dieselben 453 unveränderten Schalen: Das Training mit MSE ergibt 4,32 Ringe, mit Huber δ=0,25 sind es 2,09 Ringe; je niedriger der RMSE ↓, desto besser.
Bei den ursprünglichen Labels gewann MSE.

Bei denselben veränderten Labels und Huber δ=0,25 senkte die [robuste Skalierung](scaling.md) den mittleren Validierungs-RMSE von 2,086 auf 2,017 Ringe. Prüfe das mit `cargo xtask robust --scaling --archive`.

Setze nun unter `training` den Wert `huber_cutoff: 1.0`, um statt δ [den Huber-Übergang bei einem Ring festzulegen](scaling.md#hold-the-cutoff-at-one-ring). Bei denselben veränderten Muscheldaten sank der mittlere Validierungs-RMSE (je niedriger, desto besser) von 2,058 Ringen mit Standardskalierung auf 2,017 mit robuster Skalierung. Die robuste Skalierung schnitt bei allen drei Seeds besser ab.

Mit `cargo notebooks classification` siehst du die Fehler je Art.
In den [Rust-Notebooks](notebooks.md) kannst du auch [Einstellungen vergleichen](tuning.md).
Verwende dieselben Startwerte für den Zufallsgenerator und lass die Testdaten außen vor.

## 6. Signale und Rangfolgen vergleichen

```sh
{{#include ../design/start.txt:signals}}
```

Vergleiche in [Rust-Lektion 23](energy.md#follow-a-reading) zwei Messwerte
aus den Validierungsdaten: `t=1011` (870 Wh) und `t=1017` (110 Wh).
Wann wird der zweite Wert vorhergesagt? Zum Zeitpunkt `t-6`, also genau
bei der ersten Messung. Je kleiner der RMSE ↓, desto besser.

Wechsle in [Lektion 24](motion.md#follow-a-window) in den Validierungsdaten
von `row = 173` zu `row = 0`. In beiden Zeitfenstern steht dieselbe Person.
In Zeile 173 sagt das Modell fälschlich „Sitzen“ voraus. Je höher der
Anteil richtiger Vorhersagen ↑, desto besser.

Wer kommt in beiden Datensätzen vor? Sieh dir die Vorschau von `group-folds` an.
In Fold 0 sind 1.078 Zeitfenster von drei Personen für die Validierung
reserviert. Alle 4.884 Trainingsfenster stammen von den übrigen 14 Personen.
[Vergleiche die Aufteilung nach Personen mit der zufälligen Verteilung der Zeilen](folds.md).

Ändere bei [`audit-labels`](time-folds.md#which-labels-are-missing)
`--test-start 20` in `--test-start 21`. Durch welche Lieferung steigt
der Anteil verspäteter Lieferungen in der Validierung von 0 % auf 50 %?

In `time-folds` erstellst du um 15:30 Uhr die Vorhersage für 16:30 Uhr.
[Verkürze beide Abstände auf vier Zeilen](time-folds.md#move-the-clock).
Der letzte Messwert für die Modellauswahl liegt erst um 15:40 Uhr vor,
also zehn Minuten zu spät.

Setze beide Abstände wieder auf fünf Zeilen und führe `backtest` aus.
Vergleiche `pooled` und `equal_fold` im [Bericht für die fünf Wochen](time-folds.md#fit-and-score-all-five-weeks).
Warum ändert sich der RMSE ↓ von 90,03 auf 89,60 Wh, während der
MAE ↓ bei 48,58 Wh bleibt?

Führe [`score-folds`](time-folds.md#rescore-the-saved-forecasts) mit der
ursprünglichen CSV-Datei aus. Warum beginnt die Auswertung bei Datenzeile
7.630? Die 7.629 früheren Messwerte bilden die Vorgeschichte. Prüfe, ob
`rows` nur die 5.040 Vorhersagen zählt.

[Suche Datensatz 2.017 in der Exportdatei](score-folds.md#match-a-prediction-to-a-reading).
Wechsle von **Expanding** zu **Rolling**. Warum ändert sich die
Vorhersage, obwohl der Messwert bei 640 Wh bleibt?

Suche [Online Retail im Benchmark-Atlas](atlas-ranking.md#online-retail).
Die 428.928 Kandidaten im Testsatz bilden 3.351 Listen. Nur die 1.521
Listen mit einem Kauf zählen für den NDCG@10 ↑. Je höher der Wert, desto besser.

## 7. Wie viel kannst du prüfen?

```sh
{{#include ../design/start.txt:review}}
```

Verwende für beide Lektionen nur die Validierungsdaten mit Seed 42.
Prüfe in [Lektion 25](spam.md#choose-a-review-budget) 10 % der 875 E-Mails
aus Spambase. Von den 87 ausgewählten sind 86 Spam (Präzision ↑).
Das sind aber nur 25,83 % aller 333 Spam-Mails (Recall ↑).
Mit `review_percent = 20` findest du 173 von 333.

In [Lektion 26](bank.md#follow-the-calls) liegt das Modell bei Bank
zu 88,93 % richtig (Genauigkeit ↑), ohne ein einziges Mal `yes` vorherzusagen.
Dabei gab es bei den 8.238 späteren Anrufen 912 Abschlüsse. Ändere
`parts = 3` in `parts = 2` und vergleiche die Zahl der vorhergesagten
Abschlüsse mit der tatsächlichen Zahl.

[Vergleiche eine Liste mit fünf](groups.md#one-queue-or-five).
Bei 10 % findest du mit getrennten Listen für die Wochentage 109 Abschlüsse,
mit einer gemeinsamen Liste 107. Welche Variante findet bei 50 % mehr?

Wähle im [Vergleich der CSV-Lesezeiten](analysis.md#compare-the-same-csv-twice)
**Bank · Grouped**. Ist **Reuse** sowohl in Runde 1 als auch in Runde 4
schneller? Mit `cargo xtask csv-speed --archive` siehst du alle sechs Messpaare.

Bilde nun den Mittelwert der Wahrscheinlichkeiten von drei getrennt auf Spambase trainierten Modellen.

```sh
{{#include ../design/start.txt:inbox}}
```

Öffne `runs/inbox/budgets.svg`. Prüfst du 10 % [einer gemeinsamen Liste](ensemble-review.md#where-did-20-places-go),
findest du unter 87 E-Mails 86 Spam-Nachrichten. Warum prüfst du insgesamt
nur 67 E-Mails, wenn du für jede der 81 Gruppen 10 % ansetzt?

## 8. Welche Restaurants vergleicht RankNet?

```sh
{{#include ../design/start.txt:preferences}}
```

Mit Seed 42 kommen beim ersten Update die Bewertungen von Gast `U1010`
zum Einsatz. Aus acht Restaurants ergeben sich 28 Paare. RankNet
überspringt die 11 Paare mit gleicher Bewertung und nutzt die übrigen
17 Vergleiche für ein einziges Update.

Das erste Paar `[71, 74]` verweist auf Datenzeilen, die ab null
nummeriert sind. Zeile 71 (1 Punkt) gewinnt gegen Zeile 74 (0 Punkte).
Setze in [Lektion 05](rank-pairs.md#follow-one-update) `update = 72`
und sieh dir den kurzen Block mit nur acht Gästen an.

Führe `cargo xtask rank-weighting --archive` aus und [probiere beide Methoden mit denselben Paaren aus](rank-weighting.md#try-the-same-pairs).
Wenn du Platzwechsel weit oben stärker gewichtest, wird die Rangfolge
nicht immer besser. Bei Online Retail lag Swap in der Validierung vorn.
Im Test sank der mittlere NDCG@10 ↑ über drei Seeds jedoch leicht
von 0,45724 (Uniform) auf 0,45666 (Swap). Höher ist besser.

### Wann lohnt es sich, das Training zu beenden?

```sh
{{#include ../design/start.txt:stopping}}
```

Suche in `runs/diner-stopping/report.json` bei beiden Einstellungen
nach dem Seed 123. `best_epoch` nennt die ausgewählte Epoche.
`completed_epochs` zählt auch die Wartezeit in Epochen mit.
Mit `min_delta: 0.01` endete das Training nach 6 statt 16 Epochen.
Auf den Validierungsdaten sank **NDCG@10 ↑** von 0,8821 auf 0,8573.
Höhere Werte sind besser.
[Wie gut waren die Empfehlungen für neue Gäste?](stopping.md#did-shorter-training-help)

Der zweite Befehl [liest das mitgelieferte Protokoll](stopping.md#replay-a-saved-run)
ohne erneutes Training. Bei `patience: 0` fehlt der Wert für Epoche 17.
Das Protokoll endet bei Epoche 16, daher erscheint `insufficient_history`.

### Wie viele Trainingsläufe sind geplant?

```sh
{{#include ../design/start.txt:search}}
```

Die Vorschau startet kein Training. Mit dem Startwert `2026` zieht die
Suche aus zwölf Einstellungen die Nummern **1, 3, 6 und 8**. Für jede gelten
dieselben drei Startwerte fürs Training. Daher zeigt `fits` **12** Läufe
statt 36 an. [Was entgeht der Suche mit nur vier Einstellungen?](tuning.md#what-did-four-trials-miss)

Probiere die [Suche in zwei Etappen](tuning.md#finish-a-search-in-stages) aus:

```sh
{{#include ../design/start.txt:recovery}}
```

Der erste Befehl hält nach sechs Trainingsläufen an. Prüfe `next_trial: 6`
und `next_seed: 42`. Der zweite prüft die sechs Modelle, trainiert die
übrigen sechs und wählt Einstellung **6**. Bei den Einstellungen 1 und 3
steht `recovery: "reused"`.

[Vergleiche Laufzeit und Speicherbedarf](tuning.md#how-much-work-does-recovery-save).
Gegenüber einem Neustart sparte die Fortsetzung im Median **2,93 s**.
Warum entfielen auf die sechs gespeicherten Modelle nur 30 der 88 Epochen?

[Erweitere die Suche auf sechs Einstellungen](tuning.md#grow-a-completed-search).
Die 12 Modelle werden in den neuen Ordner kopiert. Nur für die Einstellungen
4 und 10 ist neues Training nötig. Welche schlägt die bisher beste?

```sh
{{#include ../design/start.txt:extend}}
```

[Vergleiche die beiden Sieger](tuning.md#is-it-faster-to-extend-the-search).
Die Erweiterung dauerte **1,72 s**, ein kompletter Neustart **4,19 s**.
Im Mittel gewinnt Einstellung 10. Welche sortiert die Restaurants mit
Seed 42 besser?

Lass die drei Modelle aus Einstellung 10 jedes Restaurant bewerten.
[Sortiere dann die Restaurants nach ihrem mittleren Punktwert](ensemble.md#rank-the-mean-score).

```sh
{{#include ../design/start.txt:rankmean}}
```

Bei der Validierung erreicht die gemeinsame Liste einen NDCG@10 ↑ von
**0,8687**. Der Mittelwert der drei Einzelwerte liegt bei **0,8658**.
Höher ist besser. Welches Restaurant steht in `runs/diner-six/top3.csv`
für Gast `U1004` an erster Stelle?

[Nutze dieselbe Rust-Sitzung](ensemble.md#serve-one-diner-at-a-time) für alle
28 Gäste. Vergleiche die 84 Empfehlungen mit der CSV-Datei. Welche beiden
Restaurants haben für `U1004` die gleiche Punktzahl?

```sh
{{#include ../design/start.txt:rankserve}}
```

[Vergleiche dieselben drei Modelle mit `k=10`](ensemble-session.md#compare-one-request).
Wähle **Restaurants · Rows**. Bei bereits geladenen Modellen sank die
Zeit pro Anfrage von 6,63 auf 5,76 µs. Wechsle zu **Peak RAM**. Welche
Methode brauchte in allen sechs Runden weniger Arbeitsspeicher?
Bei beiden Messwerten gilt: Je niedriger, desto besser.

### Drei Restaurants pro Gast empfehlen

Trainiere das Modell und [sortiere für jeden Gast die Liste separat](ranking.md#serve-one-list-at-a-time).

```sh
cargo tabrivet train examples/restaurants/ranking.yaml --run runs/dining
cargo run --no-default-features --example rank_session -- runs/dining/best.safetensors
```

Schau dir das erste Ergebnis für `U1004` an. Restaurant `135106` liegt
vorn, obwohl es in der Eingabe an achter Stelle stand (`index = 7`).
Bei gleicher Punktzahl hat die frühere Eingabezeile Vorrang.

[Füge die Restaurant-ID hinzu](rank-inputs.md#try-two-restaurant-models).
Verwende dazu `venue.yaml` und vergleiche die erste und die letzte
Zeile der Ausgabe. Die Zahl der Kanäle steigt von 38 auf 169. Auf einem
64-Bit-Mac reservieren beide Sitzungen jeweils 224 Byte.

## 9. Was kommt unter die ersten zehn?

```sh
{{#include ../design/start.txt:shoppers}}
```

[Lektion 27](shoppers.md#follow-the-purchase): Online Retail (Validierung,
Seed 42). Vergleiche die Platzierungen, wenn bis zu 200 ähnliche Kunden
mitstimmen: Kunde 1754, Produkt 115 (Teeglas), 17 → 9; Kunde 1512,
Produkt 53 (Lunchbag), 10 → 12.

Nur die Plätze 1–10 zählen. Je höher NDCG@10 ↑, desto besser. Wechsle im Viewer
zwischen `Gain` und `Loss` oder ändere in Schritt 2 `shopper`, `product`
und `k`. Das ändert nur die Stimmenansicht.

## 10. Bei welcher Frequenz ist der Flügel am lautesten?

Führe `cargo notebooks airfoil` aus. Welche Kurve erreicht in der
[15. Messreihe](airfoil.md#follow-a-sweep) der Validierungsdaten wie
die Messwerte ihr Maximum bei 4.000 Hz: `Raw` oder `Logged`?
Setze in [Lektion 28](notebooks.md), Schritt 5, `sweep = 12` und führe
nur diese Zelle erneut aus. Welche Vorhersage liegt bei 200 Hz näher am Messwert?

Starte `cargo notebooks ramps` und [verfolge in Lektion 32 den Airfoil-Messwert bei 500 Hz](piecewise.md).
In `examples/airfoil/ramp5.yaml` legt `piecewise_bins` fünf Rampen für die
Frequenz fest. Wechsle in Schritt 4 zu `i = 3` (400 Hz). Welche Rampe
ändert ihren Wert?

Teste die Grenzen in Schritt 5: Unterhalb der kleinsten
Trainingsfrequenz bleiben alle fünf Rampen bei 0, oberhalb der größten bei 1.
Fehlt die Frequenz (`None` in `examples/piecewise.rs`), sind ebenfalls
alle fünf Werte 0, aber das Kennzeichen
für fehlende Werte wechselt von 0 auf 1. Vergleiche den Validierungs-RMSE ↓
in dB: je kleiner, desto besser.

Starte `cargo notebooks ensemble` und [vergleiche drei Vorhersagen](ensemble.md)
in Schritt 3 von Lektion 33. Ändere `row` von `1` auf `17` und führe diese
Zelle erneut aus. Was liegt näher am Messwert des Mikrofons in Zeile 17
(110,515 dB): die Vorhersage mit Seed 42 oder der Mittelwert der drei
Vorhersagen? Je kleiner der absolute Fehler, desto besser.

## 11. Ein Roboter spielt in der Band. In welches Ressort gehört die Meldung?

Führe `cargo notebooks headlines` aus. Alle 16 Schlagzeilen in [Lektion 29](notebooks.md)
sind erfunden. [Schreib die Schlagzeile um](headlines.md#rewrite-the-headline):
Streiche `on stage` aus `Robot joins band on stage`. Welches Wort fehlt
jetzt in der Liste der bekannten Wörter? Welches Thema überholt `entertainment`?

Zum Vergleich: `stage` verschwindet und `technology` geht in Führung.

## 12. Zwei Meinungen zur Suppe. Erkennt das Modell den Unterschied?

Führe `cargo notebooks reviews` aus. In [Lektion 30](notebooks.md)
kannst du [zwei erfundene Restaurantkritiken testen](reviews.md#try-a-review):
`Delightful soup` und `Disappointing soup`. Beide enthalten kein einziges
bekanntes Wort. Mit Wörtern allein ist die Wahrscheinlichkeit für eine
positive Bewertung daher bei beiden gleich (**50,37 %**). Bei welcher
ist sie höher, wenn du Dreiergruppen von Zeichen hinzunimmst? Warum?

Zum Vergleich: `Delightful soup` liegt vorn (**94,01 %** gegenüber **3,14 %**).
Die Zeichenfolgen `del`, `eli` und `lig` aus `Delightful` stecken auch
in `delights`, einem Wort aus den Trainingsdaten.

```sh
{{#include ../design/start.txt:bundle}}
```

[Prüfe das gespeicherte Modell](bundles.md). Es verwendet **84 Wörter** und
**349 Dreiergruppen von Zeichen**. In `labels` steht `positive` an zweiter
Stelle. Öffne `runs/soup.csv` und prüfe die ersten beiden Werte in `p_positive`.

[Teste drei Nachrichten](messages.md#try-three-messages) in derselben Rust-Sitzung.
Die erste Nachricht kommt am Ende noch einmal. Stimmen der erste und der
dritte Wert für `p_positive` überein?

```sh
{{#include ../design/start.txt:messages}}
```

Ja, beide liegen bei **94,01 %**, der mittlere bei **3,14 %**.

[Berechne Wahrscheinlichkeiten und Vektoren in einem Durchlauf](text-pair.md#read-the-two-scores).
Vergleiche `embedding_0` und `embedding_1` in `runs/soup-vectors.csv`.
Welcher Wert ist bei der zweiten Bewertung höher?

```sh
{{#include ../design/start.txt:withvector}}
```

`embedding_0` ist höher: **1,71** für negativ gegenüber **−1,71**
für positiv. [Vergleiche einen Aufruf mit zwei Aufrufen](text-pair.md#compare-one-message).
Bei den Schlagzeilen vom Juni sparte ein einzelner Aufruf mit ReLU 32
nach der Aufwärmphase **37,25 %** der Zeit pro Nachricht.

```sh
{{#include ../design/start.txt:groups}}
```

Öffne `runs/focus.svg` und [vergleiche die sechs Rezensionen nach Thema](groups.md#six-reviews).
Bei `dish` ordnet das Modell alle vier Rezensionen richtig ein, bei
`mixed` nur eine von zwei. Welche Gruppe hat den höheren **Log Loss ↓**?

**Welche Schlagzeile steht an erster Stelle?**

[Durchsuche sechs erfundene Schlagzeilen mit BM25](story-search.md#try-three-queries).
Öffne `runs/harbor.csv`. Warum steht bei `Ferry` in der Spalte `index` die 2 vor der 4?
Warum gibt es für `Orchard` keine Zeile?

```sh
{{#include ../design/start.txt:story}}
```

Beide Schlagzeilen zur Fähre erhalten **1,112357** Punkte. Bei Gleichstand
steht die frühere Katalogzeile vorn. Keine Schlagzeile enthält `Orchard`,
also hat `empty_lists` den Wert **1**.

[Vergleiche zwei Listen mit echten Nachrichten](story-search.md#follow-one-query).
Bei der Juni-Suchanfrage 0 finden beide Verfahren unter den ersten fünf
Treffern zwei Schlagzeilen zum selben Ereignis. Welches findet zwei weitere,
wenn du zehn Treffer anzeigen lässt?

[Verfolge die Schlagzeile 14936 in drei BM25-Suchmaschinen](story-engines.md#follow-one-title).
Warum rückt sie von Platz zehn auf Platz neun vor? Nur die Bibliothek
`bm25` gibt ihr mehr Punkte als der Schlagzeile 3859. Bei den beiden
anderen entscheidet bei Punktgleichheit die kleinere ID.

[Teste ein Limit von 3 MiB für den Katalog Unique](story-build.md#choose-a-limit).
Der BM25-Index passt. Warum braucht TF-IDF für dieselben Schlagzeilen 395.272 Byte mehr?

[Speichere den Index und durchsuche ihn erneut](story-search.md#save-the-index-for-later).
`text query` liest den Index statt des Katalogs. Vergleiche `runs/reopened.csv`
mit `runs/harbor.csv`. Alle vier Treffer sollten übereinstimmen, auch die
Punktzahlen und die Reihenfolge bei Gleichstand.

```sh
{{#include ../design/start.txt:savedstory}}
{{#include ../design/start.txt:harbor}}
```

Ersetze in Schritt 5 von [Lektion 37](story-search.md#try-three-queries)
`Ferry` durch `Harbor lighthouse`. Die Artikel in den Zeilen 0 und 2 hast
du schon gelesen. Welche beiden Schlagzeilen stehen ganz oben, wenn du diese Zeilen ausschließt?

[Durchsuche jetzt nur die Zeilen 1, 3 und 4](story-search.md#search-only-available-titles).
Welche Schlagzeile steht in `runs/available.csv` an zweiter Stelle?

```sh
{{#include ../design/start.txt:within}}
```

## 13. Wie lange klingt die Glocke?

Eine erfundene Glocke klingt 6, 6, 2 und 10 Sekunden lang. Die Eingabe
ist immer gleich. Welche Dauer würdest du für alle vier Fälle vorhersagen?

```sh
{{#include ../design/start.txt:bells}}
```

Vergleiche die beiden Dateien `seconds.csv`. Ohne Gewichte haben wir
**6 s** gemessen. Mit `training.weight_column: share` liegen alle vier
Zeilen in einem Batch. Die ersten beiden haben Gewicht null, 10 s zählen
dreimal so viel wie 2 s. Der Zielwert ist **(2 + 3 × 10) / 4 = 8 s**.

Warum ist der **RMSE ↓** von 3 auf etwa 3,61 s gestiegen? Bei der
Validierung zählen 3 und 9 s gleich viel. [Ändere die Gewichte](row-weights.md#change-one-weight).
In `skip.yaml` bilden die ersten beiden Zeilen einen eigenen Batch.
Er sollte übersprungen werden. Für den zweiten Batch bleibt ein Update.

In [Lektion 35](weighted-evaluation.md#count-the-listeners) bleiben beide
Vorhersagen gleich. Mit einer Stimme pro Aufnahme ergibt die Vorhersage
von 8 s einen **RMSE ↓** von 3,606 s. Eine Person hörte die 3 s lange
Aufnahme, drei Personen hörten die 9 s lange Aufnahme. Gibst du jeder
Person eine Stimme, sinkt der RMSE auf 2,646 s. Probiere `--prediction short`
aus. Warum beträgt der RMSE für die Vorhersage von 6 s in beiden Fällen 3 s?

```sh
{{#include ../design/start.txt:listeners}}
```

In [Lektion 36](cross-validation.md#nine-trips-two-stops) zeigt die
Anzeige immer 4 Minuten Wartezeit an. Bei Market liegt sie achtmal um
je 1 Minute daneben, bei Hill einmal um 7 Minuten. Der **RMSE ↓** aller
Fahrten beträgt 2,517 Minuten, der Mittelwert der beiden Haltestellenwerte
4 Minuten. Gewichten wir die Haltestellen vor dem Wurzelziehen gleich,
erhalten wir 5 Minuten. `--equal-groups stop` zählt die Fahrten je
Haltestelle. Setze den Fehler bei Hill im interaktiven Beispiel
auf 1 Minute. Stimmen jetzt alle drei Ergebnisse überein?

```sh
{{#include ../design/start.txt:stops}}
```

Starte `cargo xtask sections --archive --by-section` und [vergleiche zwei Nachrichtenrubriken](sections.md#follow-one-section).
In den Trainingsdaten waren beim fünften Klick **29.826** Personen auf
`frontpage` und **401** auf `bbs`. Wenn jede Rubrik das gleiche Gesamtgewicht
bekommt, sinkt dann der **Log Loss ↓** beim sechsten Klick für beide Gruppen?

[Intervalle und Klassen](calibration.md) · [Weitere Beispiele](recipes.md) · [Konfiguration](config.md) · [Sprachen](languages.md)
