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

Para conjuntos maiores, [use um disco externo](config.md#use-an-external-drive).
Defina `TABRIVET_DATA_ROOT` com o caminho absoluto de uma pasta existente.
Confira com `cargo xtask data-root`. No YAML, use `"@data/bike/train.csv"`.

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
validação. Essa perda penaliza mais os erros cometidos com alta confiança.
Já a `accuracy` indica a proporção de acertos: quanto maior, melhor. Abra
`runs/flowers/predictions.csv`: cada linha mantém a ordem original e
mostra a classe e as três probabilidades.

Em `confusion_matrix`, as linhas indicam a espécie real e as colunas,
a previsão. Os valores fora da diagonal são erros.

O arquivo `top2.csv` mostra as duas espécies mais prováveis para cada flor.
Em `top_k_accuracy`, procure `k = 2` para ver com que frequência a espécie
correta estava entre as duas. [Experimente com 26 letras](classification.md#shortlist-three-letters).

[Experimente três previsões para um dígito escrito à mão](ensemble-review.md#shortlist-three-digits).
Para a imagem 414 do conjunto de validação, amplie a lista de duas para três opções.
Qual dígito aparece? As duas primeiras probabilidades mudaram?

[Sugira três seções de notícias](class-session.md#follow-one-reader).
Para o visitante 13 do conjunto de validação, compare **Seed 42**, **Seed 7** e **Seed 123** com **Mean**.
Qual seção só aparece quando você calcula a média das três probabilidades de cada seção?
O leitor escolheu essa seção?

[Meça quanto tempo leva para sugerir as mesmas três seções](class-speed.md#time-the-same-list).
Com **MSNBC · Mean**, escolha **Dense · 512** e divida **Rows/s** por **Calls/s**.
Por que o resultado fica abaixo de 512?

[Compartilhe uma mesma lista entre vários leitores](row-groups.md#compare-the-batches).
Com **MSNBC** e **CSR**, compare os valores de **Retained bytes** para **Whole file** e **32**.
Por que **Grouped** pode usar mais memória com lotes pequenos?

### Três previsões com um único treinamento

```sh
{{#include ../design/start.txt:shared}}
```

Em `runs/petals`, compare `probability_2` para a primeira flor da validação.
`first.csv` mostra a probabilidade de ser virginica segundo o membro 0.
`mean.csv` mostra [a média dos três](ensemble.md#train-three-members-together).

Abra `widths.svg`. [Encontre os dois erros](groups.md#two-missed-flowers)
nas flores com pétalas de 1,5 e 1,6 cm de largura. Quantas flores há em cada grupo?

Execute `cargo notebooks petals`. Na [lição 38](shared-ensemble.md#try-two-flowers),
mude `row` de `1` para `13`. Os três membros erraram a espécie da flor.
Será que a média das probabilidades indica a espécie certa?
[Compare os tamanhos dos modelos](shared-ensemble.md#compare-file-size-and-ram) no Digits:
398.880 → 142.680 bytes. A perda logarítmica ↓ nos dados de teste subiu ou caiu?

Nos dados dos carros, [compare uma rede com três que compartilham pesos](tuning.md#compare-one-network-with-three-shared-members).
Selecione **42 + 7** e depois **All three**. Qual modelo tem a menor
perda logarítmica média ↓ na validação em cada caso? Quanto o resultado
muda ao incluir a semente **123**?

### Ajuste as probabilidades

No reconhecimento de letras, [ajuste a confiança](classification.md#adjust-the-probabilities)
com `calibration.csv`. A ordem das classes é mantida. Compare a perda
logarítmica (**log loss ↓**) antes e depois em `test.csv`, reservado
para avaliação. Quanto menor, melhor.

```sh
{{#include ../design/start.txt:probabilities}}
```

Abra `runs/probabilities/before.svg` e `after.svg` e compare, em cada faixa, a confiança média (círculo) com a acurácia (losango). [Saiba mais sobre o gráfico de confiabilidade](classification.md#plot-reliability).

[Compare dois dígitos escritos à mão](shared-temperature.md#try-the-same-guess-twice).
Com a semente **42**, escolha **Fitted**. O modelo prevê **9** nas
linhas 6 e 10. Qual delas mostra um **5**? Por que a perda logarítmica
dessa linha aumenta quando o modelo fica mais confiante?
Execute `cargo notebooks prism` e abra `digit.svg`. Na [linha 679](shared-temperature.md#can-the-first-two-guesses-both-gain-probability),
as probabilidades do 4 e do 5 aumentam. Qual dígito perde mais probabilidade?

[Compare dois tamanhos de lote](shared-scratch.md#try-two-batch-sizes).
Em **Spambase**, selecione **Heap requests** e passe de **Dense · 1**
para **Dense · 32**. Por que **Reuse** precisa de apenas 439 pedidos
de memória para 425 mensagens?

[Meça o tempo de processamento das mesmas mensagens](shared-speed.md#compare-one-call-with-a-batch).
Mantenha **Scaled · full** e **Dense · 32**.
Compare **Rows/s** e **Calls/s**.
Por que há, em média, menos de 32 linhas por chamada?
Quantas mensagens há na última chamada?

[Teste uma largura fixa](residual-speed.md#compare-the-two-builds).
Para **Spambase**, escolha **Scaled · top 1** e **Rows · 32**.
Compare **Warm call** e **p99**.
**Fixed** venceu as seis rodadas nas duas métricas?

[Acompanhe a chave de um comprador](shared-categories.md#compare-the-input-buffers).
Mantenha **Mean** e **Direct · 1**. Reduza o número de grupos de **256** para **128**.
Por que **Dense scratch** agora precisa de uma só alocação de memória por chamada?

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

```sh
{{#include ../design/start.txt:bookmarks}}
```

Na [lição 34](rank-map.md#move-the-second-bookmark), as duas listas começam
com um livro de que o leitor gosta. Quando o outro passa do quinto para o
segundo lugar, **MAP@5 ↑** sobe de **0,70 para 1,00** e MRR@5 continua em 1.
No passo 2, defina `second = 3`. O que acontece com MAP@3?

Em `cargo notebooks regression`, o **RMSE ↓** mede o erro em milhas por
galão e dá mais peso aos erros grandes. Quanto menor, melhor.
[Veja os resultados e gráficos](evaluation.md).

No [Bench Atlas](bench-atlas.md), compare TabRivet, XGBoost e scikit-learn.
Escolha **Bike Sharing** e depois **Warm p95**. Quanto tempo leva uma
consulta de 64 linhas? Confira também o erro e o pico de memória.

No [IEEE-CIS](bench-atlas.md#how-many-frauds-can-reviewers-catch), compare
**Frauds found** e **ROC-AUC**. O histórico ajuda se você só puder analisar
1% das transações?

No [Olist](bench-atlas.md#which-orders-will-arrive-late), qual modelo
tem a maior **Average precision**? Ele também identifica mais atrasos
quando você só pode analisar 96 pedidos?
Quantas entregas atrasadas a mais foram registradas após esperar
[quatro semanas](bench-atlas.md#what-if-we-wait-four-weeks)?
[Quais rótulos](bench-atlas.md#which-labels-changed-the-winner) mudaram o vencedor em Route?
Com [rampas lineares](bench-atlas.md#do-ramps-help-on-olist), qual modelo identifica 16 entregas atrasadas?

Em [Concrete](bench-atlas.md#what-if-you-train-again), escolha **Seed 123**.
Qual versão do XGBoost tem o menor RMSE? Compare com **Ramps 32**.
Para [misturas novas](bench-atlas.md#do-ramps-still-help-with-extra-features),
o modelo com o menor erro na validação também vence no teste?

```sh
{{#include ../design/start.txt:analyze}}
```

Abra o [mapa de correlações](analysis.md) em `runs/cars.svg`. Os carros
mais pesados tendiam a percorrer menos milhas por galão (**r = −0,89**).
As células de potência incluem só 278 carros porque faltam duas medições.

Em `runs/calendar.svg`, veja os [dados de aluguel de bicicletas](analysis.md#plot-category-shift).
O período de julho a setembro inclui 92 dos 547 dias de treino e todos os 92 dias
de validação. Os **83,18%** medem a mudança na distribuição dos dias
por mês, não o erro de previsão.

Ao embaralhar juntos o peso e a potência do mesmo carro, o RMSE aumentou
em média 5,30 mpg nos 58 carros de validação, em 10 embaralhamentos.
Um RMSE menor é melhor. Isso mede quanto o modelo depende dessas variáveis,
não uma relação de causa e efeito.
[Embaralhe juntos os atributos relacionados](embeddings.md#shuffle-related-inputs-together).

```sh
{{#include ../design/start.txt:shuffle}}
```

Na [validação do Microsoft Web](msweb.md#when-a-shuffle-helps), embaralhar o texto aumentou o NDCG@10 ↑ em média 0,00045; por isso, o aumento informado da perda de ranqueamento é negativo.

Como próximo experimento, `cargo playbook --peer-votes` permite que cada visitante de referência distribua um voto entre as outras áreas que viu. Substituindo a confiança média por esse método, o NDCG@10 ↑ passou de 0,54914 para 0,56576 na [validação do Microsoft Web](msweb.md#when-a-shuffle-helps) (seed 42). [Receita de votos entre pares](peer-votes.md).

Teste só a regra com `cargo xtask peer-links --archive`. Com [dez links por área](peer-votes.md#how-many-links-do-you-need), o grafo ocupa 15% do espaço original e recupera 2.622 visitas ocultas em vez de 2.625.

Execute `cargo xtask sparse-inputs --archive` e [compare na CPU os formatos de entrada](sparse-inputs.md#follow-one-visitor)
para os mesmos visitantes do conjunto de validação da MSNBC: denso e
esparso comprimido por linha (CSR). Com lotes de 8.192 e uma única thread,
a mediana dos picos de uso de RAM ↓ do processo inteiro caiu de 10,33
para 7,24 MiB. As previsões foram idênticas.

Execute `cargo xtask embedding-reuse --archive` e [reutilize os embeddings originais sem normalização](embedding-reuse.md#keep-the-original-vector)
em vez de passar os dados duas vezes pelas camadas ocultas. Para os mesmos
37.053 visitantes, com a configuração CSR anterior, a mediana do tempo
total ↓ para gerar os embeddings e as previsões caiu de 21,91 para
14,40 ms. As previsões foram idênticas.

Execute `cargo notebooks shuffle`. O arquivo começa em janeiro. Pode aparecer
um dia de julho entre os primeiros 32 dias sorteados? [Misture 1, 4 ou 18 lotes](packing.md#which-days-can-meet).
Só com 18 o bloco chega a julho. Essa opção também teve o menor desvio médio de Poisson na validação ↓.

No [experimento da MSNBC](suffix.md#follow-five-clicks), escolha o visitante 91 e defina a
profundidade como 5. A sequência termina em `misc`. No único exemplo de
treino com a mesma sequência completa, o clique seguinte também foi em
`misc`. Aumente a intensidade de 1 para 100. A previsão mais provável
passa de `misc` (83,92%) para `local` (58,74%), o próximo clique observado
na validação. [As contagens de sequências mais curtas](clicks.md#fit-and-reuse-history-counts)
podem pesar mais que um único exemplo. Isso ajuda aqui, mas nem sempre.

Execute `cargo notebooks similar` e [acompanhe uma letra na lição 19](letter-neighbors.md#follow-a-letter).
A linha 9 dos dados de validação representa a letra D. A linha de treino
mais próxima corresponde a H com as entradas padronizadas e a D com os
embeddings aprendidos. Experimente a linha 12: dessa vez, são as entradas
que levam à letra certa.

Execute `cargo notebooks digits` e [acompanhe um dígito na lição 20](digit-votes.md#follow-a-digit). Peça a três exemplos de treino que votem. Na linha 205 de validação, combinar os votos troca um 8 errado pelo 1 correto; na linha 337, troca um 2 correto por um 1 errado. Compare as linhas e depois 48 e 769 buscas: a perda logarítmica ↓ (quanto menor, melhor) muda, embora ambas acertem 760?

Execute `cargo xtask compact-index --archive` e [veja duas letras trocarem de posição](compact-index.md#when-two-letters-swap). Na linha 1169 da validação de Letters, o arredondamento com `--index-precision int8` muda o terceiro voto: a resposta passa de E (certa) para S (errada).

Execute `cargo notebooks links` e [compare os grafos da lição 15](graph-sweep.md).
Com 128 produtos e um voto por cliente, 50 links por produto deram o melhor
recall@50 ↑ na validação (70,84%). Com 5 links, as compras apareceram mais cedo
na lista original (NDCG@10 ↑ de 0,3180). Nas duas métricas, quanto maior, melhor.

Execute `cargo notebooks trolley`. Se você buscar entre os 128 produtos incluídos
e depois filtrar os cinco primeiros, o cliente 0 fica sem sugestões. Se buscar
apenas entre os 102 produtos elegíveis, ele recebe cinco. Qual produto passa
do quinto para o quarto lugar com Int8? [Experimente a lição 39](dense-filter.md#try-the-search-in-rust).
No passo 7, as linhas esparsas dão as mesmas pontuações.
[Elas sempre ocupam menos espaço?](csr-cosine.md#when-does-csr-save-space)

Execute `cargo xtask repeats --archive` e [compare os acertos em primeiras compras](repeats.md).
Com 2.877 produtos e bônus de recompra de 1, foram 28 acertos nas dez
primeiras sugestões. Ao reservar uma em cada três posições para um
produto que o cliente ainda não tinha comprado, o total subiu para 297.
Com 128 produtos, execute `cargo notebooks repeats` e [teste a mesma regra
com RankNet](repeats.md#let-ranknet-fill-the-shelf). Os acertos em primeiras
compras nas dez sugestões passaram de 366 para 463.

[Acompanhe o cliente 0](retail.md#follow-one-shopper-across-windows) com `cargo run --example history`.
Nos 30 dias anteriores a 1º de agosto, ele comprou 10 dos 21 produtos do histórico.
Quantos entram na conta se você acrescentar `-- --within-days 8`?

[Consulte três linhas do histórico](retail.md#look-up-one-shopper) em 1º de outubro.
Por que aparece `1,3976,,` entre duas cópias das compras do cliente 0?

```sh
{{#include ../design/start.txt:counts}}
```

Acrescente `--products 128` para [ler apenas as compras](retail.md#work-from-events-alone).
O CSV é o mesmo sem os nomes dos produtos?
Agora acrescente `--max-events 79149`. [Qual registro ultrapassa o limite?](purchase-csv.md#try-eight-receipts)

No [exemplo dos oito recibos](purchase-csv.md#export-every-earlier-buyer),
teste `--all-shoppers`. Por que o cliente 8 muda de linha entre os dias 2 e 5?

[Gere uma lista por pedido de recomendação](live-profiles.md#move-the-date).
Troque `--before 304` por `--before 365`. Por que o produto 116
agora aparece em primeiro lugar para o cliente 3976? Experimente o dia
372. Qual é a diferença entre `no_candidates` e `no_profile`?

```sh
{{#include ../design/start.txt:live}}
```

[Siga as palavras do perfil do cliente 9](inverted-cosine.md#follow-one-word).
Só 36 produtos disponíveis que ele ainda não comprou têm alguma palavra
em comum com o perfil. Por que o capacho (ID 0) ficou em 37º lugar com
pontuação zero? Experimente `--explain 22`.

```sh
{{#include ../design/start.txt:postings}}
```

[Mantenha só as pontuações positivas](live-profiles.md#stop-at-the-last-positive-score).
Por que o cliente 598 recebe `no_positive` em vez de `no_profile`?

[Mude a largura do bloco](inverted-cosine.md#reuse-32-product-sums)
de 32 para 1. Por que o capacho continua na 37ª posição se a busca
faz 3.120 consultas às listas em vez de 104?

Execute `cargo notebooks buckets` e [acompanhe dois produtos](hash-buckets.md#follow-two-products)
na lição 31. Com 256 grupos, as duas chaves do cliente 203 caem no grupo
159. Selecione **Hash 1,024**. Qual produto o cliente tem mais chance
de comprar de novo? As árvores do XGBoost concordam?

Execute `cargo xtask decay --archive` e [dê mais peso às compras recentes](decay.md#compare-the-same-buyers).
Em outubro e novembro, com 2.877 produtos, 38 clientes passaram de zero
acertos em primeiras compras para pelo menos um nas dez sugestões.
Selecione **Over 30 days ago**: 36 deles estavam há mais de 30 dias
sem comprar. Por que o NDCG@10 ↑ caiu?

Experimente com [oito produtos em estoque](features.md#recommend-only-available-products).
A primeira sugestão para o cliente 0 é uma lancheira. Remova `4` de
`--within` e rode o exemplo de novo. Que produto entra nos três primeiros?

[Compare a similaridade de cosseno com o BM25](buyer-bm25.md#who-gets-a-match).
Mantenha os 2.877 produtos, **All** e **First-time**. Selecione **Top 20**.
Para 617 pessoas, o cosseno acertou pelo menos um produto comprado pela
primeira vez. O BM25 também acertou para 617. Quantas estão nos dois grupos?

Execute `cargo notebooks snap`. Para o [cliente 2738](buyer-bm25.md#follow-shopper-2738),
passe de **Top 4** para **Top 5**. Qual método encontra o jogo de cartas?

Experimente o [exemplo dos três clientes e do prato que ficou fora da lista](sparse-reports.md#try-three-shoppers).
Por que o recall ↑ dobra de **16,7% para 33,3%** se a terceira sugestão
tem pontuação **−1**?

```sh
{{#include ../design/start.txt:sparse_reports}}
```

[Compare o tempo por relatório](sparse-reports.md#how-long-does-a-report-take).
Com 2.877 produtos e **Full**, passe de **Discovery** para **Ranking**.
De quais clientes são as 300.039 pontuações que o CSR pode pular?

Execute `cargo xtask hybrid-age --archive` e [altere apenas a busca por texto](hybrid-age.md#change-one-search).
Com 2.877 produtos, selecione **Text** e **Recall@50** ↑.
Ao dar mais peso às compras recentes apenas na busca por texto, o recall subiu de 30,35% para 31,23%.
Ele também sobe quando você muda para 128 produtos?

Execute `cargo notebooks diversity` e acompanhe o relógio vermelho na
[lição 18](diversity.md#move-the-red-clock). Com uma penalidade de 8 por
semelhança entre textos, o relógio passa da 2ª para a 5ª posição para um cliente.
Considerando todas as prateleiras de validação, a sobreposição média dos
textos ↓ cai de 0,1195 para 0,1012. Os produtos na mesma prateleira ficam
menos parecidos, mas a ordenação perde um pouco de precisão: o NDCG@10 ↑
de validação cai de 0,5131 para 0,5071.

## 5. Confira um intervalo de predição

O modelo estima o número de anéis da concha de um abalone. Use
`calibration.csv` para definir a largura do intervalo e reserve `test.csv`
para medir a cobertura. Mantenha esses dois arquivos fora do treino e da
escolha do modelo.

```sh
{{#include ../design/start.txt:intervals}}
```

Em `runs/rings/regions.csv`, `lower` e `upper` são os limites. `coverage`
mostra a proporção de valores reais dentro do intervalo. A meta de 90%
vale para o conjunto, sem garantir o resultado de cada caso.

Para variar a largura do intervalo de uma concha para outra, combine
[dois modelos de quantis](calibration.md#vary-the-width-by-row) com `--upper-model`.

Execute `cargo notebooks robust` para o [teste de robustez da lição 17](robust.md).
Nesse teste artificial, multiplique por dez a contagem de anéis de cada vigésimo exemplo de treino (122 rótulos).
Compare o RMSE médio de validação em três sementes, nas mesmas 453 conchas sem alterações: treino com MSE obteve 4,32 anéis e com Huber δ=0,25, 2,09 anéis; quanto menor o RMSE ↓, melhor.
Nos rótulos originais, o MSE venceu.

Com os mesmos rótulos alterados e Huber δ=0,25, o [escalonamento robusto](scaling.md) reduziu o RMSE médio de validação de 2,086 para 2,017 anéis. Verifique com `cargo xtask robust --scaling --archive`.

Agora, em vez de fixar δ, adicione `huber_cutoff: 1.0` em `training` para [fixar o limiar de Huber em um anel](scaling.md#hold-the-cutoff-at-one-ring). Com as mesmas contagens alteradas, o RMSE médio de validação (quanto menor, melhor) caiu de 2,058 anéis com o escalonamento padrão para 2,017 com o robusto. O escalonamento robusto venceu nas três sementes.

Execute `cargo notebooks classification` para ver os erros por espécie.
Nos [notebooks em Rust](notebooks.md), você também pode [comparar configurações](tuning.md)
com as mesmas sementes, sem usar os dados de teste.

## 6. Compare sinais e rankings

```sh
{{#include ../design/start.txt:signals}}
```

Na [lição 23 de Rust](energy.md#follow-a-reading), compare duas leituras
de validação: `t=1011` (870 Wh) e `t=1017` (110 Wh). De que ponto parte
a previsão da segunda? De `t-6`, o instante da primeira leitura.
Quanto menor o RMSE ↓, melhor.

Na [lição 24](motion.md#follow-a-window), troque `row = 173` por `row = 0`
na validação. Nas duas janelas, a mesma pessoa está em pé. Na linha 173,
o modelo diz que ela está sentada. Quanto maior a acurácia ↑, melhor.

Quem aparece nos dois conjuntos? Veja a prévia de `group-folds`.
Na partição 0, ficam reservadas para validação 1.078 janelas de três pessoas.
As 4.884 janelas de treinamento vêm todas das outras 14 pessoas.
[Compare a divisão por pessoa com a divisão aleatória por linha](folds.md).

Em [`audit-labels`](time-folds.md#which-labels-are-missing), troque
`--test-start 20` por `--test-start 21`. Qual entrega faz a taxa de
atrasos observada na validação subir de 0% para 50%?

Em `time-folds`, a previsão para as 16:30 é feita às 15:30.
[Reduza os dois intervalos para quatro linhas](time-folds.md#move-the-clock).
A última leitura usada para escolher o modelo chega às 15:40,
dez minutos tarde demais.

Volte a usar cinco linhas em cada intervalo e execute `backtest`.
No [relatório das cinco semanas](time-folds.md#fit-and-score-all-five-weeks),
compare `pooled` com `equal_fold`. Por que o RMSE ↓ passa de 90,03
para 89,60 Wh e o MAE ↓ continua em 48,58 Wh?

Execute [`score-folds`](time-folds.md#rescore-the-saved-forecasts) com o
CSV original. Por que a avaliação começa na linha 7.630? As 7.629 leituras
anteriores são o histórico. Confira se `rows` conta só as 5.040 previsões.

[Localize o registro 2.017 do arquivo exportado](score-folds.md#match-a-prediction-to-a-reading).
Troque **Expanding** por **Rolling**. Por que a previsão muda se a
leitura continua em 640 Wh?

Procure [Online Retail no atlas de benchmarks](atlas-ranking.md#online-retail).
Os 428.928 candidatos de teste formam 3.351 listas. Só as 1.521 com
compras entram no cálculo do NDCG@10 ↑. Quanto maior a pontuação, melhor.

## 7. Quantas mensagens você consegue revisar?

```sh
{{#include ../design/start.txt:review}}
```

Nas duas lições, use apenas os dados de validação com a semente 42.
Na [lição 25](spam.md#choose-a-review-budget), revise 10% das 875 mensagens
do Spambase. Das 87 selecionadas, 86 são spam (precisão ↑), mas isso
representa só 25,83% das 333 mensagens de spam (revocação ↑).
Com `review_percent = 20`, você encontra 173 das 333.

Na [lição 26](bank.md#follow-the-calls), o modelo atinge 88,93% de
acurácia ↑ nos dados do Bank sem prever `yes` nenhuma vez. Mesmo assim,
houve 912 adesões nas 8.238 ligações posteriores. Troque `parts = 3`
por `parts = 2` e compare o número de adesões previstas com o de adesões
registradas.

[Compare uma lista com cinco](groups.md#one-queue-or-five).
Ao revisar 10% dos contatos, as listas por dia encontram 109 adesões
e a lista única, 107. Qual opção encontra mais ao revisar 50%?

Na [comparação do tempo de leitura do CSV](analysis.md#compare-the-same-csv-twice),
escolha **Bank · Grouped**. A versão **Reuse** termina antes nas rodadas
1 e 4? Rode `cargo xtask csv-speed --archive` para ver os seis pares.

Agora calcule a média das probabilidades de três modelos treinados separadamente com o Spambase.

```sh
{{#include ../design/start.txt:inbox}}
```

Abra `runs/inbox/budgets.svg`. Ao revisar 10% de [uma lista única](ensemble-review.md#where-did-20-places-go),
você encontra 86 mensagens de spam entre 87. Por que, ao aplicar os 10%
a cada um dos 81 grupos, você revisa só 67 mensagens ao todo?

## 8. Quais restaurantes o RankNet compara?

```sh
{{#include ../design/start.txt:preferences}}
```

Com a semente 42, a primeira atualização usa as notas do cliente `U1010`.
Os oito restaurantes formam 28 pares. O RankNet ignora os 11 empates
e usa as 17 comparações em uma única atualização.

O primeiro par, `[71, 74]`, indica linhas de dados numeradas a partir
de zero. A linha 71 (nota 1) vence a linha 74 (nota 0). Na
[lição 05](rank-pairs.md#follow-one-update), experimente `update = 72`
para ver um bloco de apenas oito clientes.

Execute `cargo xtask rank-weighting --archive` e [teste os dois métodos com os mesmos pares](rank-weighting.md#try-the-same-pairs).
Dar mais peso às trocas de posição no topo da lista nem sempre melhora
a ordenação. No Online Retail, a validação favoreceu o Swap, mas a média
do NDCG@10 ↑ no teste com três sementes caiu um pouco, de 0,45724 (Uniform)
para 0,45666 (Swap). Quanto maior a pontuação, melhor.

### Quando encerrar o treinamento?

```sh
{{#include ../design/start.txt:stopping}}
```

Em `runs/diner-stopping/report.json`, procure a semente 123 nas duas
configurações. `best_epoch` indica a época escolhida e `completed_epochs`
inclui as épocas de espera. Com `min_delta: 0.01`, o treinamento terminou
após 6 épocas em vez de 16. Na validação, o **NDCG@10 ↑** caiu de
0,8821 para 0,8573. Quanto maior, melhor.
[E para os novos clientes?](stopping.md#did-shorter-training-help)

O segundo comando [lê o histórico do exemplo](stopping.md#replay-a-saved-run)
sem treinar de novo. Com `patience: 0`, falta a época 17.
Como o histórico termina na época 16, aparece `insufficient_history`.

### Quantos modelos serão treinados?

```sh
{{#include ../design/start.txt:search}}
```

A prévia não treina nenhum modelo. A semente de busca `2026` escolhe as
configurações **1, 3, 6 e 8** entre as doze possíveis. Com as mesmas três
sementes por configuração, `fits` indica **12** treinos em vez de 36.
[O que ficou de fora ao testar só quatro?](tuning.md#what-did-four-trials-miss)

Experimente [concluir a busca em duas etapas](tuning.md#finish-a-search-in-stages):

```sh
{{#include ../design/start.txt:recovery}}
```

O primeiro comando pausa após seis treinos. Confira `next_trial: 6` e
`next_seed: 42`. O segundo verifica os seis modelos, treina os outros
seis e escolhe a configuração **6**. Procure `recovery: "reused"` nas
configurações 1 e 3.

[Compare o tempo e a memória](tuning.md#how-much-work-does-recovery-save).
Ao retomar a busca em vez de recomeçar, a economia mediana foi de **2,93 s**.
Por que os seis modelos salvos somavam apenas 30 das 88 épocas?

Agora [amplie a busca para seis configurações](tuning.md#grow-a-completed-search).
A nova pasta recebe cópias dos 12 modelos. Só as configurações 4 e 10
precisam de treino. Qual delas supera a vencedora anterior?

```sh
{{#include ../design/start.txt:extend}}
```

[Compare as duas vencedoras](tuning.md#is-it-faster-to-extend-the-search).
Ampliar a busca levou **1,72 s**, contra **4,19 s** para treinar tudo de
novo. A configuração 10 vence na média. Qual ordena melhor os restaurantes
com a semente 42?

Use os três modelos da configuração 10 para pontuar cada restaurante.
Depois, [ordene os restaurantes pela pontuação média](ensemble.md#rank-the-mean-score).

```sh
{{#include ../design/start.txt:rankmean}}
```

Na validação, o NDCG@10 ↑ da lista combinada é **0,8687**, contra uma
média de **0,8658** para os três modelos. Quanto maior, melhor.
Em `runs/diner-six/top3.csv`, qual restaurante aparece em primeiro lugar
para o cliente `U1004`?

[Reutilize uma sessão em Rust](ensemble.md#serve-one-diner-at-a-time) para
os 28 clientes. Compare as 84 recomendações com o CSV. Quais são os dois
restaurantes que empataram para `U1004`?

```sh
{{#include ../design/start.txt:rankserve}}
```

[Compare os mesmos três modelos com `k=10`](ensemble-session.md#compare-one-request).
Selecione **Restaurants · Rows**. Com os modelos já carregados, o tempo
por consulta caiu de 6,63 para 5,76 µs. Mude para **Peak RAM**. Qual
método usou menos memória nas seis rodadas? Nas duas medidas, quanto
menor, melhor.

### Recomende três restaurantes por cliente

Treine o modelo e [ordene a lista de cada cliente separadamente](ranking.md#serve-one-list-at-a-time).

```sh
cargo tabrivet train examples/restaurants/ranking.yaml --run runs/dining
cargo run --no-default-features --example rank_session -- runs/dining/best.safetensors
```

Confira o primeiro resultado de `U1004`. O restaurante `135106` ficou
em primeiro lugar, embora fosse o oitavo na lista de entrada (`index = 7`).
Em caso de empate, ganha a linha que aparece antes na entrada.

Agora [inclua o identificador do restaurante](rank-inputs.md#try-two-restaurant-models)
com `venue.yaml`. Compare a primeira e a última linha: o número de
canais passa de 38 para 169, mas as duas sessões reservam 224 bytes
cada em um Mac de 64 bits.

## 9. Qual produto entra entre os dez primeiros?

```sh
{{#include ../design/start.txt:shoppers}}
```

[Lição 27](shoppers.md#follow-the-purchase): Online Retail (validação,
semente 42). Compare as posições ao incluir votos de até 200 clientes
semelhantes: cliente 1754, produto 115 (copo de chá), 17 → 9; cliente 1512,
produto 53 (lancheira), 10 → 12.

Só contam as dez primeiras posições. Quanto maior o NDCG@10 ↑, melhor.
Alterne entre `Gain` e `Loss` no visualizador ou edite `shopper`,
`product` e `k` no passo 2. Só muda a exibição dos votos.

## 10. Em qual frequência o som é mais forte?

Execute `cargo notebooks airfoil`. Na [varredura de frequência 15](airfoil.md#follow-a-sweep)
dos dados de validação, qual curva atinge o pico em 4.000 Hz, como nas
medições: `Raw` ou `Logged`? No passo 5 da [lição 28](notebooks.md),
defina `sweep = 12` e execute novamente só essa célula.
Qual previsão fica mais perto do valor medido a 200 Hz?

Execute `cargo notebooks ramps` e [acompanhe a leitura de 500 Hz do Airfoil](piecewise.md)
na lição 32. Em `examples/airfoil/ramp5.yaml`, `piecewise_bins` define cinco
rampas para a frequência. No passo 4, mude para `i = 3` (400 Hz).
Qual rampa muda de valor?

Teste os limites no passo 5: abaixo do mínimo de treino, as cinco rampas
ficam em 0; acima do máximo, em 1. Se faltar a frequência (`None` em `examples/piecewise.rs`),
as cinco ficam em 0, mas o indicador de ausência passa de 0 para 1.
Compare o RMSE ↓ de validação em dB: quanto menor, melhor.

Execute `cargo notebooks ensemble` e [compare três previsões](ensemble.md)
no passo 3 da lição 33. Mude `row` de `1` para `17` e execute essa célula
novamente. Qual valor fica mais perto da leitura do microfone na linha 17
(110,515 dB): a previsão com a semente 42 ou a média das três previsões?
Quanto menor o erro absoluto, melhor.

## 11. Um robô entra na banda. Em que seção sai a notícia?

Execute `cargo notebooks headlines`. As 16 manchetes da [lição 29](notebooks.md)
são inventadas. [Reescreva a manchete](headlines.md#rewrite-the-headline):
retire `on stage` de `Robot joins band on stage`. Que palavra some da
lista de palavras conhecidas? Que tema ultrapassa `entertainment`?

Confira seu palpite: `stage` some e `technology` assume a liderança.

## 12. Duas opiniões sobre a sopa. O modelo percebe a diferença?

Execute `cargo notebooks reviews`. Na [lição 30](notebooks.md),
[teste duas avaliações fictícias de um restaurante](reviews.md#try-a-review):
`Delightful soup` e `Disappointing soup`. Só com as palavras, as duas têm
a mesma probabilidade de ser positivas (**50,37%**), pois o modelo não
reconhece nenhuma palavra em nenhuma delas. Qual fica com a probabilidade
maior quando você acrescenta grupos de três caracteres? Por quê?

Confira seu palpite: `Delightful soup` ganha por **94,01%** a **3,14%**.
As sequências `del`, `eli` e `lig` de `Delightful` também aparecem em
`delights`, palavra que o modelo viu no treino.

```sh
{{#include ../design/start.txt:bundle}}
```

[Confira o modelo salvo](bundles.md). Ele usa **84 palavras** e **349 grupos
de três caracteres**. Em `labels`, `positive` vem em segundo lugar. Abra
`runs/soup.csv` e confira os dois primeiros valores de `p_positive`.

[Teste três mensagens](messages.md#try-three-messages) na mesma sessão do Rust.
A primeira mensagem se repete no fim. O valor de `p_positive` é o mesmo
para a primeira e a terceira mensagem?

```sh
{{#include ../design/start.txt:messages}}
```

Sim, o valor é **94,01%** para as duas e **3,14%** para a segunda.

[Obtenha as probabilidades e os vetores de uma só vez](text-pair.md#read-the-two-scores).
Compare `embedding_0` e `embedding_1` em `runs/soup-vectors.csv`.
Qual pontuação é maior na segunda avaliação?

```sh
{{#include ../design/start.txt:withvector}}
```

`embedding_0` é maior: **1,71** para a classe negativa e **−1,71**
para a positiva. [Compare uma chamada com duas](text-pair.md#compare-one-message).
Nas manchetes de junho, com ReLU 32, uma única chamada reduziu o tempo
por mensagem em **37,25%** após o aquecimento.

```sh
{{#include ../design/start.txt:groups}}
```

Abra `runs/focus.svg` e [compare as seis avaliações por tema](groups.md#six-reviews).
O modelo acertou as quatro de `dish`, mas só uma das duas de `mixed`.
Qual grupo tem a maior **perda logarítmica ↓**?

**Qual manchete aparece primeiro?**

[Faça uma busca em seis manchetes fictícias com BM25](story-search.md#try-three-queries).
Abra `runs/harbor.csv`. Ao buscar `Ferry`, por que o número 2 aparece antes
do 4 na coluna `index`? Por que não há nenhuma linha para `Orchard`?

```sh
{{#include ../design/start.txt:story}}
```

As duas manchetes sobre a balsa recebem **1,112357** pontos. Em caso de
empate, ganha a linha que aparece primeiro no catálogo. Nenhuma manchete
contém `Orchard`, então o valor de `empty_lists` é **1**.

[Compare duas listas de notícias reais](story-search.md#follow-one-query).
Na consulta 0 de junho, os dois métodos encontram duas manchetes sobre
o mesmo fato entre as cinco primeiras. Qual encontra mais duas ao exibir dez?

[Acompanhe a manchete 14936 em três mecanismos de busca com BM25](story-engines.md#follow-one-title).
Por que ela sobe do décimo para o nono lugar? Só a biblioteca `bm25`
dá a ela uma pontuação maior que a da manchete 3859. Nos outros dois
mecanismos há empate, e o menor identificador vem primeiro.

[Teste o limite de 3 MiB no catálogo Unique](story-build.md#choose-a-limit).
O índice BM25 cabe. Por que o TF-IDF precisa de mais 395.272 bytes para as mesmas manchetes?

[Salve o índice e repita a busca](story-search.md#save-the-index-for-later).
`text query` lê o índice em vez do catálogo. Compare `runs/reopened.csv`
com `runs/harbor.csv`. Os quatro resultados devem ser iguais, inclusive
as pontuações e a ordem em caso de empate.

```sh
{{#include ../design/start.txt:savedstory}}
{{#include ../design/start.txt:harbor}}
```

No passo 5 da [lição 37](story-search.md#try-three-queries), troque
`Ferry` por `Harbor lighthouse`. Você já leu as notícias das linhas 0 e 2.
Se deixar essas linhas de fora, quais duas manchetes você acha que vão aparecer primeiro?

Agora [pesquise só nas linhas 1, 3 e 4](story-search.md#search-only-available-titles).
Em `runs/available.csv`, qual manchete fica em segundo lugar?

```sh
{{#include ../design/start.txt:within}}
```

## 13. Quanto tempo dura o som do sino?

Um sino imaginário toca por 6, 6, 2 e 10 segundos. A entrada é sempre
a mesma. Que duração você usaria como previsão para os quatro casos?

```sh
{{#include ../design/start.txt:bells}}
```

Compare os dois arquivos `seconds.csv`. Sem pesos, obtivemos **6 s**.
Com `training.weight_column: share`, as quatro linhas formam um único
lote. As duas primeiras têm peso zero e o peso do toque de 10 s é o
triplo do peso do toque de 2 s. A duração ideal é **(2 + 3 × 10) / 4 = 8 s**.

Por que o **RMSE ↓** subiu de 3 para cerca de 3,61 s? Na validação,
3 e 9 s têm o mesmo peso. [Altere os pesos](row-weights.md#change-one-weight).
Em `skip.yaml`, as duas primeiras linhas formam um lote separado.
Você deve ver um lote ignorado e uma atualização.

Na [lição 35](weighted-evaluation.md#count-the-listeners), as duas
previsões continuam fixas. Se você der um voto a cada gravação, o
**RMSE ↓** da previsão de 8 s será de 3,606 s. Uma pessoa ouviu a
gravação de 3 s e três ouviram a de 9 s. Com um voto por ouvinte,
o RMSE cai para 2,646 s. Experimente `--prediction short`. Por que
a previsão de 6 s dá um RMSE de 3 s nos dois casos?

```sh
{{#include ../design/start.txt:listeners}}
```

Na [lição 36](cross-validation.md#nine-trips-two-stops), o painel
sempre indica 4 minutos de espera pelo ônibus. Em Market, o erro foi
de 1 minuto nas oito vezes e, em Hill, de 7 minutos na única vez.
O **RMSE ↓** geral é de 2,517 minutos e a média dos RMSE dos dois
pontos é de 4 minutos. Se dermos o mesmo peso aos pontos antes de
calcular a raiz quadrada, obtemos 5 minutos. `--equal-groups stop`
conta as viagens de cada ponto. No exercício interativo,
mude o erro em Hill para 1 minuto. Os três resultados ficam iguais?

```sh
{{#include ../design/start.txt:stops}}
```

Execute `cargo xtask sections --archive --by-section` e [compare duas seções de notícias](sections.md#follow-one-section).
Nos dados de treino, **29.826** visitantes estavam em `frontpage` no
quinto clique e **401** em `bbs`. Dar o mesmo peso total a cada seção
reduz a **perda logarítmica ↓** do sexto clique nos dois grupos?

[Intervalos e classes](calibration.md) · [Outros exemplos](recipes.md) · [Configuração](config.md) · [Idiomas](languages.md)
