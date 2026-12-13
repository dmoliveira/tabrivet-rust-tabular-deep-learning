# Primeiros passos com o TabRivet

Você vai identificar flores e recomendar livros. Instale o Git, o Rust
1.90 ou mais recente e o Cargo. O treino na CPU usa Rust. Os dados já
estão no projeto.

## 1. Confira os dados

```sh
{{#include ../design/start.txt:check}}
```

Confira as 90 linhas de treino e as 30 de validação. Quatro medidas ajudam
a distinguir três espécies. Reserve as outras 30 linhas para o teste final.

## 2. Pause e retome o treino

```sh
{{#include ../design/start.txt:train}}
```

O primeiro comando para depois de sete atualizações. `resume` recupera os
pesos e a ordem das linhas. Use uma pasta nova para cada experimento e
mantenha os arquivos CSV intactos durante a pausa.

## 3. Avalie e salve as previsões

```sh
{{#include ../design/start.txt:score}}
```

O arquivo `best.safetensors` guarda o modelo com a menor `log_loss` na
validação. `accuracy` indica a proporção de acertos. Abra
`runs/flowers/predictions.csv`: cada linha mantém a ordem original e
mostra a classe e as três probabilidades.

## 4. Recomende livros com YAML

```yaml
{{#include ../examples/shelf/recommend.yaml}}
```

`target` indica a relevância, `group` identifica a visita e `categorical`
lista as colunas de texto. Ordene os dados por visita. Mantenha cada visita
inteira em um único conjunto.

```sh
{{#include ../design/start.txt:books}}
```

Veja dois títulos por leitor em `runs/books/books.csv`. O arquivo
`vectors.csv` traz 16 valores por candidato. Para prever um número,
experimente `examples/mpg/regression.yaml`.

[Outros exemplos](recipes.md) · [Configuração](config.md) · [Idiomas](languages.md)
