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
plus faible sur les données de validation. `accuracy` indique la proportion
de bonnes réponses. Dans `runs/flowers/predictions.csv`, retrouvez la
classe et les trois probabilités dans l’ordre des lignes d’origine.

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

[Autres exemples](recipes.md) · [Configuration](config.md) · [Langues](languages.md)
