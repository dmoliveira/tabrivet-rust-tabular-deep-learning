# Premiers pas avec TabRivet

Vous allez reconnaître des fleurs et recommander des livres. Installez
Git, Rust 1.90 ou une version ultérieure et Cargo. L’entraînement sur
processeur se fait en Rust. Les données sont fournies.

## 1. Vérifier les données

```sh
{{#include ../design/start.txt:check}}
```

Vous devez trouver 90 lignes pour l’entraînement et 30 pour la validation.
Quatre mesures permettent de distinguer trois espèces. Gardez les 30
lignes de test pour l’évaluation finale.

Pour les jeux de données plus volumineux, [utilisez un disque externe](config.md#use-an-external-drive).
Donnez à `TABRIVET_DATA_ROOT` le chemin absolu d’un dossier existant.
Vérifiez-le avec `cargo xtask data-root`. Dans le fichier YAML, écrivez `"@data/bike/train.csv"`.

## 2. Interrompre et reprendre l’entraînement

```sh
{{#include ../design/start.txt:train}}
```

La première commande s’arrête après sept mises à jour. `resume` restaure
les poids et l’ordre des lignes. Ne modifiez pas les CSV pendant la pause.
Utilisez un nouveau dossier pour chaque expérience.

## 3. Évaluer et enregistrer les prédictions

```sh
{{#include ../design/start.txt:score}}
```

`best.safetensors` contient le modèle dont la perte `log_loss` est la
plus faible sur les données de validation. Elle pénalise davantage les
erreurs commises avec une grande confiance. Pour `accuracy`, la proportion
de bonnes réponses, une valeur plus élevée est préférable.
Dans `runs/flowers/predictions.csv`, retrouvez la
classe et les trois probabilités dans l’ordre des lignes d’origine.

Dans `confusion_matrix`, les lignes indiquent l’espèce réelle et les colonnes,
l’espèce prédite. Les nombres hors diagonale comptent les erreurs.

Le fichier `top2.csv` indique les deux espèces les plus probables pour
chaque fleur. Dans `top_k_accuracy`, cherchez `k = 2` pour connaître la
proportion de fleurs dont l’espèce figure parmi ces deux choix.
[Essayez avec 26 lettres](classification.md#shortlist-three-letters).

[Essayez trois prédictions pour un chiffre manuscrit](ensemble-review.md#shortlist-three-digits).
Pour l’image 414 du jeu de validation, faites passer la liste de deux à trois propositions.
Quel chiffre apparaît ? Les deux premières probabilités ont-elles changé ?

[Proposez trois rubriques d’actualité](class-session.md#follow-one-reader).
Pour le visiteur 13 du jeu de validation, comparez **Seed 42**, **Seed 7** et **Seed 123** à **Mean**.
Quelle rubrique n’apparaît que lorsque vous faites la moyenne des trois probabilités par rubrique ?
Le lecteur l’a-t-il choisie ?

[Mesurez le temps nécessaire pour proposer les trois mêmes rubriques](class-speed.md#time-the-same-list).
Avec **MSNBC · Mean**, choisissez **Dense · 512**, puis divisez **Rows/s** par **Calls/s**.
Pourquoi le résultat est-il inférieur à 512 ?

[Partagez une même liste entre plusieurs lecteurs](row-groups.md#compare-the-batches).
Avec **MSNBC** et **CSR**, comparez les valeurs de **Retained bytes** pour **Whole file** et **32**.
Pourquoi **Grouped** peut-il utiliser plus de mémoire avec de petits lots ?

### Trois prédictions en un seul entraînement

```sh
{{#include ../design/start.txt:shared}}
```

Dans `runs/petals`, comparez `probability_2` pour la première fleur de
validation. `first.csv` donne la probabilité que ce soit une virginica
selon le membre 0. `mean.csv` donne [la moyenne des trois](ensemble.md#train-three-members-together).

Ouvrez `widths.svg`. [Repérez les deux erreurs](groups.md#two-missed-flowers)
pour les pétales de 1,5 et 1,6 cm de large. Combien de fleurs compte chaque groupe ?

Lancez `cargo notebooks petals`. Dans la [leçon 38](shared-ensemble.md#try-two-flowers),
faites passer `row` de `1` à `13`. Les trois membres se sont trompés d’espèce.
La moyenne de leurs probabilités donne-t-elle la bonne espèce ?
[Comparez la taille des modèles](shared-ensemble.md#compare-file-size-and-ram) pour Digits :
398 880 → 142 680 octets. Sur les données de test, la perte logarithmique ↓ a-t-elle augmenté ou diminué ?

Sur les données automobiles, [comparez un réseau à trois réseaux qui partagent leurs poids](tuning.md#compare-one-network-with-three-shared-members).
Choisissez **42 + 7**, puis **All three**. Quel modèle obtient à chaque fois
la perte logarithmique moyenne ↓ la plus faible en validation ?
De combien la graine **123** change-t-elle le résultat ?

### Ajuster les probabilités

Pour reconnaître les lettres, [ajustez le niveau de confiance](classification.md#adjust-the-probabilities)
avec `calibration.csv`. L’ordre des classes reste le même. Comparez la
perte logarithmique (**log loss ↓**) avant et après sur `test.csv`,
réservé à l’évaluation. Plus elle est faible, mieux c’est.

```sh
{{#include ../design/start.txt:probabilities}}
```

Ouvrez `before.svg` et `after.svg` dans `runs/probabilities/`. Pour chaque
tranche, comparez la confiance moyenne (cercle) au taux de bonnes réponses
(losange). [Lire le graphique de fiabilité](classification.md#plot-reliability).

[Comparez deux chiffres manuscrits](shared-temperature.md#try-the-same-guess-twice).
Avec la graine **42**, choisissez **Fitted**. Le modèle prédit un **9**
aux lignes 6 et 10. Laquelle contient un **5** ? Pourquoi la perte
logarithmique de cette ligne augmente-t-elle quand le modèle gagne en confiance ?
Lancez `cargo notebooks prism` et ouvrez `digit.svg`. À la [ligne 679](shared-temperature.md#can-the-first-two-guesses-both-gain-probability),
les probabilités du 4 et du 5 augmentent. Pour quel chiffre la baisse est-elle la plus forte ?

[Comparez deux tailles de lot](shared-scratch.md#try-two-batch-sizes).
Dans **Spambase**, choisissez **Heap requests** et passez de **Dense · 1**
à **Dense · 32**. Pourquoi **Reuse** ne demande-t-il que 439 allocations
de mémoire pour 425 messages ?

[Chronométrez le traitement des mêmes messages](shared-speed.md#compare-one-call-with-a-batch).
Gardez **Scaled · full** et **Dense · 32**.
Comparez **Rows/s** et **Calls/s**.
Pourquoi y a-t-il en moyenne moins de 32 lignes par appel ?
Combien de messages contient le dernier appel ?

[Essayez une largeur fixe](residual-speed.md#compare-the-two-builds).
Pour **Spambase**, choisissez **Scaled · top 1** et **Rows · 32**.
Comparez **Warm call** et **p99**.
**Fixed** a-t-il remporté les six manches sur les deux critères ?

[Suivez la clé d’un acheteur](shared-categories.md#compare-the-input-buffers).
Gardez **Mean** et **Direct · 1**. Passez de **256** à **128** cases de hachage.
Pourquoi une seule allocation par appel suffit-elle désormais à **Dense scratch** ?

## 4. Recommander des livres avec YAML

```yaml
{{#include ../examples/shelf/recommend.yaml}}
```

`target` désigne la pertinence, `group` identifie la visite et
`categorical` énumère les colonnes de texte. Triez les lignes par visite
et gardez chaque visite dans un seul jeu de données.

```sh
{{#include ../design/start.txt:books}}
```

`runs/books/books.csv` contient deux titres par lecteur. `vectors.csv`
fournit un vecteur de 16 valeurs par candidat. Pour prédire une valeur
numérique, essayez `examples/mpg/regression.yaml`.

```sh
{{#include ../design/start.txt:bookmarks}}
```

Dans la [leçon 34](rank-map.md#move-the-second-bookmark), chaque liste commence
par un livre qui plaît au lecteur. Quand l’autre livre passe de la cinquième
à la deuxième place, **MAP@5 ↑** passe de **0,70 à 1,00** et MRR@5 reste à 1.
À l’étape 2, essayez `second = 3`. Que devient MAP@3 ?

Dans `cargo notebooks regression`, la **RMSE ↓** mesure l’erreur en
miles par gallon et donne plus de poids aux grands écarts. Plus elle est
faible, mieux c’est. [Voir les résultats et les graphiques](evaluation.md).

Dans [Bench Atlas](bench-atlas.md), comparez TabRivet, XGBoost et scikit-learn.
Sélectionnez **Bike Sharing**, puis **Warm p95**. Combien de temps prend une
requête de 64 lignes ? Vérifiez aussi l’erreur et le pic de mémoire.

Sur [IEEE-CIS](bench-atlas.md#how-many-frauds-can-reviewers-catch), comparez
**Frauds found** et **ROC-AUC**. L’historique est-il utile si vous ne
pouvez examiner que 1 % des transactions ?

Sur [Olist](bench-atlas.md#which-orders-will-arrive-late), quel modèle
obtient le meilleur score **Average precision** ? Détecte-t-il aussi le
plus de retards si vous ne vérifiez que 96 commandes ?
Combien de retards supplémentaires a-t-on pu constater en attendant
[quatre semaines](bench-atlas.md#what-if-we-wait-four-weeks) ?
[Quelles observations](bench-atlas.md#which-labels-changed-the-winner) ont changé le classement sur Route ?
Avec les [rampes linéaires](bench-atlas.md#do-ramps-help-on-olist), quel modèle repère 16 retards de livraison ?

Dans [Concrete](bench-atlas.md#what-if-you-train-again), choisissez **Seed 123**.
Quelle version de XGBoost a la RMSE la plus faible ? Comparez-la à **Ramps 32**.
Pour les [mélanges inédits](bench-atlas.md#do-ramps-still-help-with-extra-features),
le modèle qui minimise l’erreur de validation est-il aussi le meilleur au test ?

```sh
{{#include ../design/start.txt:analyze}}
```

Ouvrez la [carte des corrélations](analysis.md) dans `runs/cars.svg`.
Les voitures plus lourdes parcouraient en général moins de miles par
gallon (**r = −0,89**). La puissance manque pour deux voitures : les cases
correspondantes portent donc sur 278 voitures.

Dans `runs/calendar.svg`, observez les [locations de vélos](analysis.md#plot-category-shift).
La période de juillet à septembre représente 92 des 547 jours d’entraînement
et les 92 jours de validation. Les **83,18 %** mesurent le changement de
répartition des jours par mois, et non l’erreur de prédiction.

En permutant ensemble le poids et la puissance d’une même voiture, la RMSE
a augmenté de 5,30 mpg en moyenne sur les 58 voitures de validation, après
10 permutations. Une RMSE plus faible est préférable. Cela mesure la
dépendance du modèle à ces variables, pas un lien de causalité.
[Permuter ensemble les variables liées](embeddings.md#shuffle-related-inputs-together).

```sh
{{#include ../design/start.txt:shuffle}}
```

Sur la [validation Microsoft Web](msweb.md#when-a-shuffle-helps), permuter le texte a augmenté NDCG@10 ↑ de 0,00045 en moyenne ; la hausse indiquée de la perte de classement est donc négative.

Avec `cargo playbook --peer-votes`, chaque visiteur du jeu de référence
[répartit une voix entre les autres rubriques consultées](peer-votes.md).
En remplaçant la confiance moyenne par ce score, on fait passer le
NDCG@10 ↑ de 0,54914 à 0,56576 sur le jeu de validation de Microsoft Web
(graine 42).

Pour tester la règle seule, lancez `cargo xtask peer-links --archive`.
Avec [dix liens par rubrique](peer-votes.md#how-many-links-do-you-need),
le graphe occupe 15 % de l’espace initial et retrouve 2 622 visites masquées au lieu de 2 625.

Lancez `cargo xtask sparse-inputs --archive` et [comparez sur CPU les formats d’entrée](sparse-inputs.md#follow-one-visitor)
pour les mêmes visiteurs du jeu de validation de MSNBC : dense et creux
compressé par ligne (CSR). Avec des lots de 8 192 et un seul thread,
la médiane des pics de RAM ↓ pour l’ensemble du processus est passée
de 10,33 à 7,24 MiB. Les prédictions sont restées identiques.

Lancez `cargo xtask embedding-reuse --archive` et [réutilisez les plongements d’origine non normalisés](embedding-reuse.md#keep-the-original-vector)
au lieu de traverser deux fois les couches cachées. Pour les mêmes
37 053 visiteurs, avec les réglages CSR ci-dessus, la médiane du temps
total ↓ de calcul des plongements et des prédictions est passée de
21,91 à 14,40 ms. Les prédictions sont restées identiques.

Lancez `cargo notebooks shuffle`. Le fichier commence en janvier. Pourrait-on
tirer un jour de juillet parmi les 32 premiers jours choisis ?
[Mélangez 1, 4 ou 18 lots](packing.md#which-days-can-meet). Seul le bloc de 18 lots
atteint juillet. Il donne aussi la déviance moyenne la plus faible en validation ↓.

Dans [l’expérience MSNBC](suffix.md#follow-five-clicks), choisissez le visiteur 91 et une
profondeur de 5. Le parcours se termine par `misc`. Dans le seul exemple
d’entraînement où ce parcours apparaît en entier, le clic suivant mène
encore à `misc`. Passez d’une intensité de 1 à 100. La prédiction la plus
probable passe de `misc` (83,92 %) à `local` (58,74 %), le clic suivant
observé en validation. [Les fréquences des parcours plus courts](clicks.md#fit-and-reuse-history-counts)
peuvent peser plus qu’un seul exemple. C’est utile ici, mais pas toujours.

Lancez `cargo notebooks similar` et [suivez une lettre dans la leçon 19](letter-neighbors.md#follow-a-letter).
La ligne 9 du jeu de validation représente un D. La ligne d’entraînement
la plus proche donne un H avec les entrées standardisées et un D avec les
plongements appris. Essayez la ligne 12 : cette fois, ce sont les entrées
qui donnent la bonne lettre.

Lancez `cargo notebooks digits` et [suivez un chiffre dans la leçon 20](digit-votes.md#follow-a-digit). Faites voter trois exemples d’entraînement. À la ligne 205 de validation, combiner les votes remplace un 8 incorrect par le bon chiffre, 1 ; à la ligne 337, cela remplace un 2 correct par un 1 incorrect. Comparez ces lignes, puis 48 et 769 recherches : la perte logarithmique ↓ (plus basse est meilleure) change-t-elle, alors que les deux donnent 760 bonnes réponses ?

Lancez `cargo xtask compact-index --archive` et [regardez deux lettres échanger leurs places](compact-index.md#when-two-letters-swap). À la ligne 1169 du jeu de validation de Letters, l’arrondi avec `--index-precision int8` modifie le troisième vote : la réponse passe de E (juste) à S (fausse).

Lancez `cargo notebooks links` et [comparez les graphes de la leçon 15](graph-sweep.md).
Avec 128 produits et une voix par client, 50 liens par produit donnent le meilleur
rappel en validation (recall@50 ↑ : 70,84 %). Avec 5 liens, les achats remontent
en tête du classement brut (NDCG@10 ↑ : 0,3180). Dans les deux cas, plus le score est élevé, mieux c’est.

Lancez `cargo notebooks trolley`. Si vous cherchez parmi les 128 produits fournis
puis filtrez les cinq premiers résultats, le client 0 ne reçoit aucune suggestion.
Si vous limitez la recherche aux 102 produits admissibles, il en reçoit cinq.
Quel produit passe de la cinquième à la quatrième place avec Int8 ?
[Essayez la leçon 39](dense-filter.md#try-the-search-in-rust).
À l’étape 7, le format creux donne les mêmes scores.
[Prend-il toujours moins de place ?](csr-cosine.md#when-does-csr-save-space)

Lancez `cargo xtask repeats --archive` et [comptez les premiers achats prédits](repeats.md).
Sur 2 877 produits, avec un bonus de rachat de 1, les dix premières
suggestions ont permis d’en prédire 28. En réservant une place sur trois
à un produit que le client n’avait jamais acheté, on passe à 297.
Sur 128 produits, lancez `cargo notebooks repeats` et [essayez la même
règle avec RankNet](repeats.md#let-ranknet-fill-the-shelf). Le nombre de
premiers achats prédits parmi les dix suggestions passe de 366 à 463.

Lancez `cargo xtask decay --archive` et [donnez plus de poids aux achats récents](decay.md#compare-the-same-buyers).
En octobre et novembre, sur 2 877 produits, les dix suggestions ont
prédit au moins un premier achat pour 38 clients chez qui elles n’en
prédisaient aucun. Sélectionnez **Over 30 days ago** : 36 d’entre eux
n’avaient rien acheté depuis plus de 30 jours. Pourquoi le NDCG@10 ↑ a-t-il baissé ?

[Suivez le client 0](retail.md#follow-one-shopper-across-windows) avec `cargo run --example history`.
Dans les 30 jours précédant le 1er août, il a acheté 10 des 21 produits de son historique.
Combien en reste-t-il si vous ajoutez `-- --within-days 8` ?

[Demandez trois lignes d’historique](retail.md#look-up-one-shopper) au 1er octobre.
Pourquoi `1,3976,,` apparaît-il entre deux copies des achats du client 0 ?

```sh
{{#include ../design/start.txt:counts}}
```

Ajoutez `--products 128` pour [lire uniquement les achats](retail.md#work-from-events-alone).
Obtenez-vous le même CSV sans les noms des produits ?
Ajoutez ensuite `--max-events 79149`. [Quel enregistrement dépasse la limite ?](purchase-csv.md#try-eight-receipts)

Dans [l’exemple des huit tickets de caisse](purchase-csv.md#export-every-earlier-buyer),
essayez `--all-shoppers`. Pourquoi le client 8 change-t-il de ligne entre les jours 2 et 5 ?

[Créez une liste par requête](live-profiles.md#move-the-date).
Remplacez `--before 304` par `--before 365`. Pourquoi le produit 116
arrive-t-il maintenant en tête de liste pour le client 3976 ?
Essayez le jour 372. Quelle différence y a-t-il entre `no_candidates`
et `no_profile` ?

```sh
{{#include ../design/start.txt:live}}
```

[Suivez les mots du profil du client 9](inverted-cosine.md#follow-one-word).
Parmi les produits disponibles qu’il n’a jamais achetés, seuls 36 ont
un mot en commun avec son profil. Pourquoi le paillasson (ID 0) arrive-t-il
en 37ᵉ position avec un score nul ? Essayez `--explain 22`.

```sh
{{#include ../design/start.txt:postings}}
```

[Gardez uniquement les scores positifs](live-profiles.md#stop-at-the-last-positive-score).
Pourquoi le client 598 obtient-il `no_positive` plutôt que `no_profile` ?

[Réduisez la largeur du bloc](inverted-cosine.md#reuse-32-product-sums)
de 32 à 1. Pourquoi le paillasson reste-t-il au 37ᵉ rang alors que
la recherche consulte les listes 3 120 fois au lieu de 104 ?

Lancez `cargo notebooks buckets` et [suivez deux produits](hash-buckets.md#follow-two-products)
dans la leçon 31. Avec 256 groupes, les deux clés du client 203 tombent
dans le groupe 159. Sélectionnez **Hash 1,024**. Quel produit le client
a-t-il le plus de chances de racheter ? Les arbres de XGBoost donnent-ils
la même réponse ?

Essayez avec [huit produits en stock](features.md#recommend-only-available-products).
Le premier article proposé au client 0 est un sac à déjeuner. Retirez
`4` de `--within` et relancez l’exemple. Quel article rejoint les trois premiers ?

[Comparez la similarité cosinus et BM25](buyer-bm25.md#who-gets-a-match).
Gardez les 2 877 produits, **All** et **First-time**. Choisissez **Top 20**.
Chaque méthode prédit correctement l’achat d’un produit pour la première fois
chez 617 personnes. Pour combien d’entre elles les deux méthodes ont-elles raison ?

Exécutez `cargo notebooks snap`. Pour le [client 2738](buyer-bm25.md#follow-shopper-2738),
passez de **Top 4** à **Top 5**. Quelle méthode retrouve le jeu de cartes ?

Essayez [l’exemple des trois clients et de l’assiette manquante](sparse-reports.md#try-three-shoppers).
Pourquoi le rappel ↑ double-t-il, de **16,7 % à 33,3 %**, alors que
la troisième suggestion obtient un score de **−1** ?

```sh
{{#include ../design/start.txt:sparse_reports}}
```

[Comparez la durée des rapports](sparse-reports.md#how-long-does-a-report-take).
Avec 2 877 produits et **Full**, passez de **Discovery** à **Ranking**.
À quels clients correspondent les 300 039 scores que CSR peut ignorer ?

Lancez `cargo xtask hybrid-age --archive` et [modifiez uniquement la recherche textuelle](hybrid-age.md#change-one-search).
Avec 2 877 produits, sélectionnez **Text** et **Recall@50** ↑.
En donnant plus de poids aux achats récents dans la recherche textuelle uniquement, le rappel passe de 30,35 % à 31,23 %.
Le rappel augmente-t-il aussi quand vous passez à 128 produits ?

Lancez `cargo notebooks diversity` et suivez l’horloge rouge dans la
[leçon 18](diversity.md#move-the-red-clock). Avec une pénalité de 8 pour
les textes similaires, elle passe de la 2ᵉ à la 5ᵉ place pour un client.
Sur l’ensemble des rayons de validation, le chevauchement moyen des textes ↓
passe de 0,1195 à 0,1012. Les produits d’un même rayon se ressemblent moins,
mais le classement perd un peu en précision : le NDCG@10 ↑ en validation
passe de 0,5131 à 0,5071.

## 5. Vérifiez un intervalle de prédiction

Le modèle estime le nombre d’anneaux sur la coquille d’un ormeau. Utilisez
`calibration.csv` pour fixer la largeur de l’intervalle et réservez `test.csv`
à la mesure de la couverture. Écartez ces deux fichiers de l’entraînement
et du choix du modèle.

```sh
{{#include ../design/start.txt:intervals}}
```

Dans `runs/rings/regions.csv`, `lower` et `upper` indiquent les bornes.
`coverage` donne la part des valeurs réelles comprises entre les bornes.
L’objectif de 90 % porte sur l’ensemble, pas sur chaque observation.

Pour adapter la largeur de l’intervalle à chaque coquille, combinez
[deux modèles de quantiles](calibration.md#vary-the-width-by-row) avec `--upper-model`.

Lancez `cargo notebooks robust` pour le [test de robustesse de la leçon 17](robust.md).
Dans ce test artificiel, multipliez par dix le nombre d’anneaux d’un exemple d’entraînement sur vingt (122 étiquettes).
Comparez le RMSE moyen de validation sur trois graines, pour les mêmes 453 coquilles inchangées : l’entraînement avec MSE donne 4,32 anneaux, contre 2,09 avec Huber δ=0,25 ; plus le RMSE ↓ est faible, mieux c’est.
Avec les étiquettes d’origine, MSE l’emportait.

Avec les mêmes étiquettes modifiées et Huber δ=0,25, la [mise à l’échelle robuste](scaling.md) a réduit le RMSE moyen de validation de 2,086 à 2,017 anneaux. Vérifiez avec `cargo xtask robust --scaling --archive`.

Au lieu de fixer δ, ajoutez `huber_cutoff: 1.0` sous `training` pour [fixer le seuil de Huber à un anneau](scaling.md#hold-the-cutoff-at-one-ring). Avec les mêmes comptages modifiés, le RMSE moyen de validation (plus il est bas, mieux c’est) est passé de 2,058 anneaux avec la mise à l’échelle standard à 2,017 avec la mise à l’échelle robuste. Cette dernière l’emporte pour chacune des trois graines.

Lancez `cargo notebooks classification` pour voir les erreurs par espèce.
Les [carnets Rust](notebooks.md) permettent aussi de [comparer les réglages](tuning.md)
avec les mêmes graines aléatoires, sans utiliser les données de test.

## 6. Comparer signaux et classements

```sh
{{#include ../design/start.txt:signals}}
```

Dans la [leçon 23 en Rust](energy.md#follow-a-reading), comparez deux
relevés de validation : `t=1011` (870 Wh) et `t=1017` (110 Wh).
D’où part la seconde prévision ? De `t-6`, l’instant du premier relevé.
Plus la RMSE ↓ est faible, mieux c’est.

Dans la [leçon 24](motion.md#follow-a-window), passez de `row = 173` à
`row = 0` en validation. Dans les deux fenêtres, la même personne est
debout. À la ligne 173, le modèle la croit assise. Un taux de bonnes
réponses ↑ élevé est préférable.

Qui figure dans les deux jeux de données ? Consultez l’aperçu de `group-folds`.
Dans le pli 0, on réserve 1 078 fenêtres de trois personnes à la validation.
Les 4 884 fenêtres d’entraînement proviennent toutes des 14 autres personnes.
[Comparez le découpage par personne à la répartition aléatoire des lignes](folds.md).

Dans [`audit-labels`](time-folds.md#which-labels-are-missing), remplacez
`--test-start 20` par `--test-start 21`. Quelle livraison fait passer
le taux de retard observé en validation de 0 % à 50 % ?

Dans `time-folds`, on fait la prévision de 16 h 30 à 15 h 30.
[Réduisez les deux intervalles à quatre lignes](time-folds.md#move-the-clock).
Le dernier relevé qui sert à choisir le modèle arrive à 15 h 40,
soit dix minutes trop tard.

Rétablissez les deux intervalles de cinq lignes et lancez `backtest`.
Dans [le bilan des cinq semaines](time-folds.md#fit-and-score-all-five-weeks),
comparez `pooled` et `equal_fold`. Pourquoi la RMSE ↓ passe-t-elle de
90,03 à 89,60 Wh alors que la MAE ↓ reste à 48,58 Wh ?

Lancez [`score-folds`](time-folds.md#rescore-the-saved-forecasts) sur
le CSV d’origine. Pourquoi commencer à la ligne 7 630 ? Les 7 629 relevés
précédents constituent l’historique. Vérifiez que `rows` ne compte que les 5 040 prévisions.

[Repérez l’enregistrement 2 017 du fichier exporté](score-folds.md#match-a-prediction-to-a-reading).
Passez de **Expanding** à **Rolling**. Pourquoi la prévision change-t-elle
alors que le relevé reste à 640 Wh ?

Retrouvez [Online Retail dans l’atlas des performances](atlas-ranking.md#online-retail).
Les 428 928 candidats du test forment 3 351 listes. Seules les 1 521 listes
avec un achat comptent pour le NDCG@10 ↑. Plus il est élevé, mieux c’est.

## 7. Combien de messages pouvez-vous vérifier ?

```sh
{{#include ../design/start.txt:review}}
```

Pour les deux leçons, utilisez uniquement les données de validation
avec la graine 42. Dans la [leçon 25](spam.md#choose-a-review-budget),
vérifiez 10 % des 875 messages de Spambase. Sur les 87 retenus, 86 sont
des spams (précision ↑), soit seulement 25,83 % des 333 spams (rappel ↑).
Avec `review_percent = 20`, vous en repérez 173 sur 333.

Dans la [leçon 26](bank.md#follow-the-calls), le modèle obtient 88,93 %
de bonnes réponses ↑ sur Bank sans jamais prédire `yes`. Pourtant, on
compte 912 souscriptions parmi les 8 238 appels suivants. Remplacez
`parts = 3` par `parts = 2` et comparez le nombre de souscriptions
prédit au nombre observé.

[Comparez une liste à cinq listes](groups.md#one-queue-or-five).
À 10 %, les listes par jour repèrent 109 souscriptions contre 107 pour
la liste unique. Quelle méthode en repère le plus à 50 % ?

Dans le [comparatif des temps de lecture du CSV](analysis.md#compare-the-same-csv-twice),
choisissez **Bank · Grouped**. La version **Reuse** est-elle plus rapide
au premier essai et au quatrième ? Lancez `cargo xtask csv-speed --archive`
pour voir les six paires de mesures.

Faites maintenant la moyenne des probabilités de trois modèles entraînés séparément sur Spambase.

```sh
{{#include ../design/start.txt:inbox}}
```

Ouvrez `runs/inbox/budgets.svg`. En vérifiant 10 % des messages
d’[une seule liste](ensemble-review.md#where-did-20-places-go), vous trouvez
86 courriels indésirables sur 87. Pourquoi ne vérifie-t-on que 67 messages
au total en appliquant les 10 % à chacun des 81 groupes ?

## 8. Quels restaurants RankNet compare-t-il ?

```sh
{{#include ../design/start.txt:preferences}}
```

Avec la graine 42, la première mise à jour utilise les notes du client
`U1010`. Les huit restaurants forment 28 paires. RankNet écarte les
11 paires à égalité et utilise les 17 comparaisons restantes pour une
seule mise à jour.

La première paire, `[71, 74]`, désigne deux lignes de données numérotées
à partir de zéro. La ligne 71 (note de 1) l’emporte sur la ligne 74
(note de 0). Dans la [leçon 05](rank-pairs.md#follow-one-update),
essayez `update = 72` pour voir un bloc de huit clients seulement.

Exécutez `cargo xtask rank-weighting --archive` et [essayez les deux méthodes sur les mêmes paires](rank-weighting.md#try-the-same-pairs).
Donner plus de poids aux échanges de places en tête de liste n’améliore
pas toujours le classement. Sur Online Retail, la validation a favorisé
Swap, mais le NDCG@10 ↑ moyen sur le jeu de test pour trois graines
aléatoires a légèrement baissé, de 0,45724 (Uniform) à 0,45666 (Swap).
Plus le score est élevé, mieux c’est.

### Quand arrêter l’entraînement ?

```sh
{{#include ../design/start.txt:stopping}}
```

Dans `runs/diner-stopping/report.json`, repérez la graine 123 pour les
deux réglages. `best_epoch` indique l’époque retenue. `completed_epochs`
compte aussi les époques d’attente. Avec `min_delta: 0.01`, l’entraînement
s’est arrêté après 6 époques au lieu de 16. En validation, le **NDCG@10 ↑**
est passé de 0,8821 à 0,8573. Plus le score est élevé, mieux c’est.
[Et pour les nouveaux clients ?](stopping.md#did-shorter-training-help)

La deuxième commande [relit le journal fourni](stopping.md#replay-a-saved-run)
sans relancer l’entraînement. Avec `patience: 0`, il manque l’époque 17.
Le journal s’arrête à la 16ᵉ, d’où le résultat `insufficient_history`.

### Combien de modèles faudra-t-il entraîner ?

```sh
{{#include ../design/start.txt:search}}
```

L’aperçu ne lance aucun entraînement. La graine de recherche `2026` tire
les configurations **1, 3, 6 et 8** parmi les douze possibles. Avec les
mêmes trois graines par configuration, `fits` indique **12** entraînements
au lieu de 36. [Que manque-t-on en n’essayant que quatre configurations ?](tuning.md#what-did-four-trials-miss)

Essayez de [terminer la recherche en deux fois](tuning.md#finish-a-search-in-stages) :

```sh
{{#include ../design/start.txt:recovery}}
```

La première commande s’arrête après six entraînements. Vérifiez les champs
`next_trial: 6` et `next_seed: 42`. La seconde vérifie ces six modèles,
entraîne les six autres et retient la configuration **6**.
Repérez `recovery: "reused"` pour les configurations 1 et 3.

[Comparez la durée et la mémoire utilisée](tuning.md#how-much-work-does-recovery-save).
Reprendre plutôt que tout recommencer a fait gagner **2,93 s** en médiane.
Pourquoi les six modèles enregistrés ne totalisaient-ils que 30 des 88 époques ?

[Passez à six configurations](tuning.md#grow-a-completed-search).
Les 12 modèles sont copiés dans le nouveau dossier. Seules les configurations
4 et 10 restent à entraîner. Laquelle bat la gagnante précédente ?

```sh
{{#include ../design/start.txt:extend}}
```

[Comparez les deux gagnantes](tuning.md#is-it-faster-to-extend-the-search).
Il a fallu **1,72 s** pour élargir la recherche, contre **4,19 s** pour
tout réentraîner. La configuration 10 gagne en moyenne. Laquelle classe
le mieux les restaurants avec la graine 42 ?

Notez chaque restaurant avec les trois modèles de la configuration 10,
puis [classez les restaurants selon leur note moyenne](ensemble.md#rank-the-mean-score).

```sh
{{#include ../design/start.txt:rankmean}}
```

En validation, le NDCG@10 ↑ du classement commun atteint **0,8687**,
contre **0,8658** en moyenne pour les trois modèles. Plus il est élevé,
mieux c’est. Quel restaurant arrive en tête pour `U1004` dans `runs/diner-six/top3.csv` ?

[Réutilisez une seule session Rust](ensemble.md#serve-one-diner-at-a-time)
pour les 28 clients. Comparez les 84 recommandations au fichier CSV.
Quels sont les deux restaurants à égalité pour `U1004` ?

```sh
{{#include ../design/start.txt:rankserve}}
```

[Comparez les trois mêmes modèles avec `k=10`](ensemble-session.md#compare-one-request).
Choisissez **Restaurants · Rows**. Une fois les modèles chargés, le temps
par requête est passé de 6,63 à 5,76 µs. Sélectionnez **Peak RAM**.
Quelle méthode a utilisé le moins de mémoire à chacun des six tours ?
Pour les deux mesures, une valeur plus faible est préférable.

### Recommander trois restaurants par personne

Entraînez le modèle, puis [classez les restaurants séparément pour chaque personne](ranking.md#serve-one-list-at-a-time).

```sh
cargo tabrivet train examples/restaurants/ranking.yaml --run runs/dining
cargo run --no-default-features --example rank_session -- runs/dining/best.safetensors
```

Examinez le premier résultat pour `U1004`. Le restaurant `135106` arrive
en tête alors qu’il était huitième dans la liste initiale (`index = 7`).
À score égal, la ligne qui apparaît en premier dans cette liste l’emporte.

[Ajoutez l’identifiant du restaurant](rank-inputs.md#try-two-restaurant-models)
avec `venue.yaml`. Comparez la première et la dernière ligne : le nombre
de canaux passe de 38 à 169, mais chaque session réserve toujours
224 octets sur un Mac 64 bits.

## 9. Quel produit entre dans les dix premiers ?

```sh
{{#include ../design/start.txt:shoppers}}
```

[Leçon 27](shoppers.md#follow-the-purchase) : Online Retail (validation,
graine 42). Comparez les rangs avec les votes de 200 clients similaires
au plus : client 1754, produit 115 (verre à thé), 17 → 9 ;
client 1512, produit 53 (sac à déjeuner), 10 → 12.

Seuls les dix premiers comptent. Plus NDCG@10 ↑ est élevé, mieux c’est.
Dans la visionneuse, alternez entre `Gain` et `Loss` ou modifiez `shopper`,
`product` et `k` à l’étape 2. Seul l’affichage des votes change.

## 10. À quelle fréquence le bruit est-il le plus fort ?

Exécutez `cargo notebooks airfoil`. Pour le [balayage de fréquences n° 15](airfoil.md#follow-a-sweep)
du jeu de validation, quelle courbe culmine à 4 000 Hz comme les mesures :
`Raw` ou `Logged` ? À l’étape 5 de la [leçon 28](notebooks.md), passez à
`sweep = 12` et réexécutez uniquement cette cellule. À 200 Hz, quelle
prédiction est la plus proche de la mesure ?

Lancez `cargo notebooks ramps` et [suivez la mesure de 500 Hz dans Airfoil](piecewise.md)
à la leçon 32. Dans `examples/airfoil/ramp5.yaml`, `piecewise_bins` définit
cinq rampes pour la fréquence. À l’étape 4, passez à `i = 3` (400 Hz).
Quelle rampe change de valeur ?

À l’étape 5, testez les limites : les cinq rampes restent à 0
sous le minimum observé à l’entraînement et à 1 au-dessus du maximum.
Si la fréquence manque (`None` dans `examples/piecewise.rs`), elles valent
aussi 0, mais l’indicateur d’absence
passe de 0 à 1. Comparez les RMSE ↓ de validation en dB : plus l’erreur
est faible, mieux c’est.

Lancez `cargo notebooks ensemble` et [comparez trois prédictions](ensemble.md)
à l’étape 3 de la leçon 33. Faites passer `row` de `1` à `17`, puis exécutez
à nouveau cette cellule. Quelle valeur est la plus proche des 110,515 dB
mesurés par le micro à la ligne 17 : la prédiction avec la graine 42 ou la
moyenne des trois prédictions ? Plus l’erreur absolue est faible, mieux c’est.

## 11. Un robot rejoint le groupe. Quelle rubrique choisir ?

Exécutez `cargo notebooks headlines`. Les 16 titres de la [leçon 29](notebooks.md)
ont été inventés pour l’exercice. [Réécrivez le titre](headlines.md#rewrite-the-headline) :
retirez `on stage` de `Robot joins band on stage`. Quel mot disparaît
de la liste des mots connus ? Quel thème passe devant `entertainment` ?

Vérifiez votre réponse : `stage` disparaît et `technology` passe en tête.

## 12. Deux avis sur la soupe. Le modèle fait-il la différence ?

Exécutez `cargo notebooks reviews`. Dans la [leçon 30](notebooks.md),
[testez deux avis fictifs sur un restaurant](reviews.md#try-a-review) :
`Delightful soup` et `Disappointing soup`. Avec les mots seuls, les deux
avis ont la même probabilité d’être positifs (**50,37 %**), car le modèle
n’y reconnaît aucun mot. Quel avis obtient la probabilité la plus élevée
quand on ajoute des groupes de trois caractères ? Pourquoi ?

Vérifiez votre réponse : `Delightful soup` arrive en tête avec **94,01 %**
contre **3,14 %**. On retrouve `del`, `eli` et `lig` dans `Delightful`
et dans `delights`, un mot vu à l’entraînement.

```sh
{{#include ../design/start.txt:bundle}}
```

[Examinez le modèle enregistré](bundles.md). Il utilise **84 mots** et
**349 groupes de trois caractères**. Dans `labels`, `positive` vient en
deuxième position. Ouvrez `runs/soup.csv` et vérifiez les deux premières
valeurs de `p_positive`.

[Testez trois messages](messages.md#try-three-messages) dans la même session Rust.
Le premier message revient à la fin. Les valeurs de `p_positive` du premier
et du troisième message sont-elles identiques ?

```sh
{{#include ../design/start.txt:messages}}
```

Oui, toutes deux valent **94,01 %**, contre **3,14 %** pour le deuxième message.

[Obtenez les probabilités et les vecteurs en un seul passage](text-pair.md#read-the-two-scores).
Comparez `embedding_0` et `embedding_1` dans `runs/soup-vectors.csv`.
Quel score est le plus élevé pour le deuxième avis ?

```sh
{{#include ../design/start.txt:withvector}}
```

`embedding_0` l’emporte : **1,71** pour la classe négative contre
**−1,71** pour la classe positive. [Comparez un appel à deux appels](text-pair.md#compare-one-message).
Pour les titres de juin, avec ReLU 32, un seul appel a réduit le
temps par message de **37,25 %** après le préchauffage.

```sh
{{#include ../design/start.txt:groups}}
```

Ouvrez `runs/focus.svg` et [comparez les six avis par thème](groups.md#six-reviews).
Le modèle a bien classé les quatre avis de `dish`, mais un seul des deux
avis de `mixed`. Quel groupe a la **perte logarithmique ↓** la plus élevée ?

**Quel titre apparaît en premier ?**

[Lancez une recherche sur six titres fictifs avec BM25](story-search.md#try-three-queries).
Ouvrez `runs/harbor.csv`. Pour `Ferry`, pourquoi le 2 apparaît-il
avant le 4 dans la colonne `index` ? Pourquoi n’y a-t-il aucune ligne pour `Orchard` ?

```sh
{{#include ../design/start.txt:story}}
```

Les deux titres sur le ferry obtiennent **1,112357** point. À score égal,
la ligne qui apparaît en premier dans le catalogue l’emporte. Aucun titre
ne contient `Orchard`, donc `empty_lists` vaut **1**.

[Comparez deux listes de vraies dépêches](story-search.md#follow-one-query).
Pour la requête 0 de juin, les deux méthodes trouvent deux titres sur le même
événement parmi les cinq premiers. Laquelle en trouve deux de plus si vous en affichez dix ?

[Suivez le titre 14936 dans trois moteurs BM25](story-engines.md#follow-one-title).
Pourquoi passe-t-il de la dixième à la neuvième place ? Seule la
bibliothèque `bm25` lui donne un score supérieur à celui du titre 3859.
Les deux autres moteurs départagent les ex æquo en plaçant le plus
petit identifiant en premier.

[Essayez une limite de 3 Mio pour le catalogue Unique](story-build.md#choose-a-limit).
L’index BM25 tient dans cet espace. Pourquoi faut-il 395 272 octets de plus avec TF-IDF pour les mêmes titres ?

[Enregistrez l’index et relancez la recherche](story-search.md#save-the-index-for-later).
`text query` lit l’index au lieu du catalogue. Comparez `runs/reopened.csv`
à `runs/harbor.csv`. Vous devriez retrouver les quatre mêmes résultats,
avec les mêmes scores et le même ordre en cas d’égalité.

```sh
{{#include ../design/start.txt:savedstory}}
{{#include ../design/start.txt:harbor}}
```

À l’étape 5 de la [leçon 37](story-search.md#try-three-queries), remplacez
`Ferry` par `Harbor lighthouse`. Écartez les lignes 0 et 2, car vous avez
déjà lu les dépêches correspondantes. À votre avis, quels titres occuperont les deux premières places ?

Maintenant, [limitez la recherche aux lignes 1, 3 et 4](story-search.md#search-only-available-titles).
Dans `runs/available.csv`, quel titre arrive en deuxième position ?

```sh
{{#include ../design/start.txt:within}}
```

## 13. Combien de temps la cloche sonne-t-elle ?

Une cloche imaginaire sonne pendant 6, 6, 2 et 10 secondes. L’entrée
est toujours la même. Quelle durée prédiriez-vous pour les quatre essais ?

```sh
{{#include ../design/start.txt:bells}}
```

Comparez les deux fichiers `seconds.csv`. Sans pondération, nous avons
obtenu **6 s**. Avec `training.weight_column: share`, les quatre lignes
forment un seul lot. Les deux premières ont un poids nul et le poids de
la sonnerie de 10 s vaut trois fois celui de la sonnerie de 2 s.
La durée optimale est **(2 + 3 × 10) / 4 = 8 s**.

Pourquoi la **RMSE ↓** est-elle passée de 3 à environ 3,61 s ? La validation
donne le même poids à 3 et 9 s. [Modifiez les poids](row-weights.md#change-one-weight).
Dans `skip.yaml`, les deux premières lignes forment un lot à part.
Vous devriez voir un lot ignoré et une seule mise à jour.

Dans la [leçon 35](weighted-evaluation.md#count-the-listeners), les deux
prédictions restent fixes. Si vous donnez une voix à chaque enregistrement,
la **RMSE ↓** vaut 3,606 s pour la prédiction de 8 s. Une personne a
écouté l’enregistrement de 3 s et trois ont écouté celui de 9 s. Avec
une voix par personne, la RMSE tombe à 2,646 s. Essayez `--prediction short`.
Pourquoi la prédiction de 6 s donne-t-elle une RMSE de 3 s dans les deux cas ?

```sh
{{#include ../design/start.txt:listeners}}
```

Dans la [leçon 36](cross-validation.md#nine-trips-two-stops), le panneau
annonce toujours 4 minutes d’attente pour le bus. À Market, il se trompe
de 1 minute à chacune des huit attentes, et à Hill, de 7 minutes pour
la seule attente. Le **RMSE ↓** global est de 2,517 minutes. La moyenne
des RMSE des deux arrêts est de 4 minutes. En donnant le même poids aux
deux arrêts avant de prendre la racine carrée, on obtient 5 minutes.
L’option `--equal-groups stop` compte les trajets à chaque arrêt.
Dans l’exercice interactif, ramenez l’erreur à Hill à 1 minute.
Les trois résultats sont-ils identiques ?

```sh
{{#include ../design/start.txt:stops}}
```

Lancez `cargo xtask sections --archive --by-section` et [comparez deux rubriques](sections.md#follow-one-section).
Dans les données d’entraînement, au cinquième clic, **29 826** visiteurs
étaient sur `frontpage` et **401** sur `bbs`. Si chaque rubrique reçoit
le même poids total, la **perte logarithmique ↓** au sixième clic
diminue-t-elle pour les deux groupes ?

[Intervalles et classes](calibration.md) · [Autres exemples](recipes.md) · [Configuration](config.md) · [Langues](languages.md)
