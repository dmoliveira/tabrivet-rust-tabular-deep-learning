# Primeros pasos con TabRivet

Vas a identificar flores y a recomendar libros. Necesitas Git, Rust 1.90
o posterior y Cargo. El entrenamiento en CPU se ejecuta en Rust. Los datos
vienen con el proyecto.

## 1. Comprueba los datos

```sh
{{#include ../design/start.txt:check}}
```

Comprueba que hay 90 filas de entrenamiento y 30 de validación. El modelo
usa cuatro medidas para distinguir tres especies. Las 30 filas de prueba
se reservan para la evaluación final.

Para conjuntos más grandes, [usa un disco externo](config.md#use-an-external-drive).
Asigna a `TABRIVET_DATA_ROOT` la ruta absoluta de una carpeta existente.
Compruébala con `cargo xtask data-root`. En el archivo YAML usa `"@data/bike/train.csv"`.

## 2. Entrena, pausa y reanuda

```sh
{{#include ../design/start.txt:train}}
```

El primer comando se detiene tras siete actualizaciones. `resume` recupera
los pesos y el orden de las filas. Para otro experimento elige una carpeta
nueva. No edites los CSV entre la pausa y la reanudación.

## 3. Evalúa y guarda las predicciones

```sh
{{#include ../design/start.txt:score}}
```

`best.safetensors` contiene el modelo con menor `log_loss` en validación.
Esta pérdida penaliza más los errores cometidos con mucha confianza.
En cambio, cuanto mayor sea `accuracy`, mayor será la proporción de aciertos.
Abre `runs/flowers/predictions.csv`:
cada fila conserva su posición e incluye la clase y tres probabilidades.

En `confusion_matrix`, las filas indican la especie real y las columnas,
la predicción. Los valores fuera de la diagonal son errores.

En `top2.csv` verás las dos especies más probables de cada flor. En
`top_k_accuracy`, busca `k = 2` para saber con qué frecuencia una de las
dos era la correcta. [Prueba con 26 letras](classification.md#shortlist-three-letters).

[Prueba tres predicciones para un dígito escrito a mano](ensemble-review.md#shortlist-three-digits).
Para la imagen 414 del conjunto de validación, amplía la lista de dos a tres opciones.
¿Qué dígito aparece? ¿Han cambiado las dos primeras probabilidades?

[Sugiere tres secciones de noticias](class-session.md#follow-one-reader).
Para el visitante 13 del conjunto de validación, compara **Seed 42**, **Seed 7** y **Seed 123** con **Mean**.
¿Qué sección aparece solo al calcular la media de las tres probabilidades de cada sección?
¿La eligió el lector?

[Mide cuánto se tarda en sugerir las mismas tres secciones](class-speed.md#time-the-same-list).
Con **MSNBC · Mean**, elige **Dense · 512** y divide **Rows/s** entre **Calls/s**.
¿Por qué el resultado no llega a 512?

[Comparte una misma lista entre varios lectores](row-groups.md#compare-the-batches).
Con **MSNBC** y **CSR**, compara los valores de **Retained bytes** para **Whole file** y **32**.
¿Por qué puede usar más memoria **Grouped** con lotes pequeños?

### Tres predicciones en un solo entrenamiento

```sh
{{#include ../design/start.txt:shared}}
```

En `runs/petals`, compara `probability_2` para la primera flor de validación.
`first.csv` muestra la probabilidad de que sea virginica según el miembro 0.
`mean.csv` muestra [la media de los tres](ensemble.md#train-three-members-together).

Abre `widths.svg`. [Busca los dos errores](groups.md#two-missed-flowers)
en las flores con pétalos de 1,5 y 1,6 cm de ancho. ¿Cuántas flores hay en cada grupo?

Ejecuta `cargo notebooks petals`. En la [lección 38](shared-ensemble.md#try-two-flowers),
cambia `row` de `1` a `13`. Los tres miembros se equivocaron de especie.
¿Acertarás si calculas la media de sus probabilidades?
[Compara el tamaño de los modelos](shared-ensemble.md#compare-file-size-and-ram) en Digits:
398 880 → 142 680 bytes. ¿Subió o bajó la pérdida logarítmica ↓ en los datos de prueba?

Con los datos de coches, [compara una red con tres que comparten pesos](tuning.md#compare-one-network-with-three-shared-members).
Elige **42 + 7** y después **All three**. ¿Qué modelo tiene la menor
pérdida logarítmica media ↓ en validación en cada caso? ¿Cuánto cambia
el resultado al añadir la semilla **123**?

### Ajusta las probabilidades

Para reconocer letras, [ajusta la confianza](classification.md#adjust-the-probabilities)
con `calibration.csv`. El orden de las clases se conserva. Compara la
pérdida logarítmica (**log loss ↓**) antes y después en `test.csv`,
reservado para la evaluación. Cuanto menor sea, mejor.

```sh
{{#include ../design/start.txt:probabilities}}
```

Abre `before.svg` y `after.svg` en `runs/probabilities/`. En cada
intervalo, compara la confianza media (círculo) con la proporción de
aciertos (rombo). [Cómo leer el gráfico de fiabilidad](classification.md#plot-reliability).

[Compara dos dígitos escritos a mano](shared-temperature.md#try-the-same-guess-twice).
Con la semilla **42**, elige **Fitted**. El modelo predice un **9** en las
filas 6 y 10. ¿En cuál hay un **5**? ¿Por qué aumenta la pérdida
logarítmica de esa fila cuando el modelo gana confianza?
Ejecuta `cargo notebooks prism` y abre `digit.svg`. En la [fila 679](shared-temperature.md#can-the-first-two-guesses-both-gain-probability)
aumentan las probabilidades del 4 y del 5. ¿Qué dígito pierde más probabilidad?

[Compara dos tamaños de lote](shared-scratch.md#try-two-batch-sizes).
En **Spambase**, elige **Heap requests** y cambia de **Dense · 1** a
**Dense · 32**. ¿Por qué **Reuse** solo necesita 439 solicitudes de
memoria para 425 mensajes?

[Mide cuánto se tarda en procesar los mismos mensajes](shared-speed.md#compare-one-call-with-a-batch).
Mantén **Scaled · full** y **Dense · 32**.
Compara **Rows/s** y **Calls/s**.
¿Por qué hay menos de 32 filas por llamada en promedio?
¿Cuántos mensajes hay en la última llamada?

[Prueba un ancho fijo](residual-speed.md#compare-the-two-builds).
Para **Spambase**, elige **Scaled · top 1** y **Rows · 32**.
Compara **Warm call** y **p99**.
¿Ganó **Fixed** las seis rondas en ambas métricas?

[Sigue la clave de un comprador](shared-categories.md#compare-the-input-buffers).
Mantén **Mean** y **Direct · 1**. Reduce el número de grupos de **256** a **128**.
¿Por qué **Dense scratch** ahora solo necesita una reserva de memoria por llamada?

## 4. Recomienda libros con YAML

```yaml
{{#include ../examples/shelf/recommend.yaml}}
```

`target` es la relevancia. `group` identifica la visita y `categorical`
enumera las entradas de texto. Ordena los datos por visita y mantén cada
visita en un solo conjunto.

```sh
{{#include ../design/start.txt:books}}
```

`runs/books/books.csv` contiene dos títulos por lector. `vectors.csv`
guarda un vector de 16 valores por candidato. Para predecir un número,
prueba `examples/mpg/regression.yaml`.

```sh
{{#include ../design/start.txt:bookmarks}}
```

En la [lección 34](rank-map.md#move-the-second-bookmark), ambas listas empiezan
con un libro que le gusta al lector. Al pasar el otro del quinto puesto al
segundo, **MAP@5 ↑** sube de **0,70 a 1,00** y MRR@5 sigue en 1.
En el paso 2, pon `second = 3`. ¿Qué pasa con MAP@3?

En `cargo notebooks regression`, **RMSE ↓** mide el error en millas por
galón y da más peso a los errores grandes. Cuanto menor, mejor.
[Ver resultados y gráficos](evaluation.md).

En [Bench Atlas](bench-atlas.md), compara TabRivet, XGBoost y scikit-learn.
Elige **Bike Sharing** y luego **Warm p95**. ¿Cuánto tarda una solicitud
de 64 filas? Comprueba también el error y el pico de memoria.

En [IEEE-CIS](bench-atlas.md#how-many-frauds-can-reviewers-catch), compara
**Frauds found** y **ROC-AUC**. ¿Ayuda el historial si solo puedes revisar
el 1 % de las transacciones?

En [Olist](bench-atlas.md#which-orders-will-arrive-late), ¿qué modelo
obtiene la mayor **Average precision**? ¿También detecta más retrasos
si solo puedes revisar 96 pedidos?
¿Cuántas entregas tardías más se registraron al esperar
[cuatro semanas](bench-atlas.md#what-if-we-wait-four-weeks)?
¿[Qué etiquetas](bench-atlas.md#which-labels-changed-the-winner) cambiaron el ganador en Route?
Con [rampas lineales](bench-atlas.md#do-ramps-help-on-olist), ¿qué modelo detecta 16 entregas tardías?

En [Concrete](bench-atlas.md#what-if-you-train-again), elige **Seed 123**.
¿Qué versión de XGBoost tiene un RMSE menor? Compárala con **Ramps 32**.
En [mezclas nuevas](bench-atlas.md#do-ramps-still-help-with-extra-features),
¿el modelo con menor error de validación también gana en la prueba?

```sh
{{#include ../design/start.txt:analyze}}
```

Abre el [mapa de correlaciones](analysis.md) en `runs/cars.svg`. Los coches
más pesados solían recorrer menos millas por galón (**r = −0,89**). Las
celdas de potencia solo incluyen 278 coches porque faltan dos mediciones.

En `runs/calendar.svg`, mira los [datos de alquiler de bicicletas](analysis.md#plot-category-shift).
Entre julio y septiembre se concentran 92 de
los 547 días de entrenamiento y los 92 de validación. El **83,18 %** mide
el cambio en la distribución de los días, no el error de predicción.

Al cambiar juntos el peso y la potencia del mismo coche, el RMSE aumentó
5,30 mpg de media en los 58 coches de validación, tras 10 permutaciones.
Un RMSE más bajo es mejor. Esto mide cuánto depende el modelo de esas
variables, no una relación causal. [Permuta juntas las entradas relacionadas](embeddings.md#shuffle-related-inputs-together).

```sh
{{#include ../design/start.txt:shuffle}}
```

En la [validación de Microsoft Web](msweb.md#when-a-shuffle-helps), al permutar las puntuaciones de texto, NDCG@10 ↑ subió 0,00045 de media. La pérdida de ordenación bajó, así que `loss_increase` es negativo.

Como siguiente experimento, `cargo playbook --peer-votes` permite que cada visitante de referencia reparta un voto entre las otras áreas que vio. Al sustituir la confianza media por este método, NDCG@10 ↑ pasó de 0,54914 a 0,56576 en la [validación de Microsoft Web](msweb.md#when-a-shuffle-helps) (seed 42). [Receta de votos entre pares](peer-votes.md).

Prueba solo la regla con `cargo xtask peer-links --archive`. Con [diez enlaces por área](peer-votes.md#how-many-links-do-you-need), el grafo ocupa el 15 % del espacio original y recupera 2622 visitas ocultas en lugar de 2625.

Ejecuta `cargo xtask sparse-inputs --archive` y [compara en CPU los formatos de entrada](sparse-inputs.md#follow-one-visitor)
para los mismos visitantes del conjunto de validación de MSNBC: denso y
disperso comprimido por filas (CSR). Con lotes de 8192 y un solo hilo,
la mediana del consumo máximo de RAM ↓ de todo el proceso bajó de 10,33
a 7,24 MiB. Las predicciones no cambiaron.

Ejecuta `cargo xtask embedding-reuse --archive` y [reutiliza los embeddings originales sin normalizar](embedding-reuse.md#keep-the-original-vector)
en vez de pasar dos veces por las capas ocultas. Para los mismos 37 053
visitantes y con la configuración CSR anterior, la mediana del tiempo total ↓
para generar los embeddings y las predicciones bajó de 21,91 a 14,40 ms.
Las predicciones no cambiaron.

Ejecuta `cargo notebooks shuffle`. El archivo empieza en enero. ¿Puede aparecer
julio entre los primeros 32 días elegidos? [Mezcla 1, 4 o 18 lotes](packing.md#which-days-can-meet).
Solo con 18 se llega a julio. Esa opción también da la menor desviancia media en validación ↓.

En el [experimento de MSNBC](suffix.md#follow-five-clicks), elige al visitante 91 y fija la
profundidad en 5. La ruta termina en `misc`. En el único ejemplo de
entrenamiento con la ruta completa, el siguiente clic también fue en `misc`.
Sube la intensidad de 1 a 100. La predicción más probable pasa de `misc`
(83,92 %) a `local` (58,74 %), el siguiente clic real en la validación.
[Las frecuencias de las rutas más cortas](clicks.md#fit-and-reuse-history-counts)
pueden pesar más que un solo ejemplo. Aquí ayuda, pero no siempre.

Ejecuta `cargo notebooks similar` y [sigue la pista de una letra en la lección 19](letter-neighbors.md#follow-a-letter).
La fila 9 de validación corresponde a una D. La fila de entrenamiento más
cercana es una H con las entradas estandarizadas y una D con los embeddings
aprendidos. Prueba con la fila 12: esta vez aciertan las entradas.

Ejecuta `cargo notebooks digits` y [sigue una cifra en la lección 20](digit-votes.md#follow-a-digit). Deja votar a tres ejemplos de entrenamiento. En la fila 205 de validación, combinar los votos cambia un 8 incorrecto por el 1 correcto; en la fila 337, cambia un 2 correcto por un 1 incorrecto. Compara las filas y luego 48 frente a 769 búsquedas: ¿cambia la pérdida logarítmica ↓ (menor es mejor), aunque ambas aciertan 760?

Ejecuta `cargo xtask compact-index --archive` y [observa cómo dos letras intercambian posiciones](compact-index.md#when-two-letters-swap). En la fila 1169 de validación de Letters, el redondeo con `--index-precision int8` cambia el tercer voto: la respuesta pasa de E (correcta) a S (incorrecta).

Ejecuta `cargo notebooks links` y [compara los grafos de la lección 15](graph-sweep.md).
Con 128 productos y un voto por cliente, 50 enlaces por producto dieron el mejor
recall@50 ↑ en validación (70,84 %). Con 5 enlaces, las compras aparecieron antes
en la lista sin reordenar (NDCG@10 ↑ de 0,3180). En ambos casos, más es mejor.

Ejecuta `cargo notebooks trolley`. Si buscas entre los 128 productos incluidos
y luego filtras los cinco primeros, el cliente 0 se queda sin recomendaciones.
Si buscas solo entre los 102 productos aptos, obtiene cinco. ¿Qué producto pasa
del quinto al cuarto puesto con Int8? [Prueba la lección 39](dense-filter.md#try-the-search-in-rust).
En el paso 7, las filas dispersas dan las mismas puntuaciones.
[¿Siempre ocupan menos espacio?](csr-cosine.md#when-does-csr-save-space)

Ejecuta `cargo xtask repeats --archive` y [cuenta los aciertos en primeras compras](repeats.md).
Con 2.877 productos y un bono de recompra de 1, hubo 28 aciertos entre las
diez primeras sugerencias. Al reservar uno de cada tres puestos para un
producto que el cliente aún no había comprado, hubo 297.
Con 128 productos, ejecuta `cargo notebooks repeats` y [prueba la misma
regla con RankNet](repeats.md#let-ranknet-fill-the-shelf). Los aciertos
en primeras compras entre las diez sugerencias subieron de 366 a 463.

[Sigue al cliente 0](retail.md#follow-one-shopper-across-windows) con `cargo run --example history`.
El 1 de agosto había comprado 10 de los 21 productos en los 30 días anteriores.
¿Cuántos quedan si añades `-- --within-days 8`?

[Pide tres filas del historial](retail.md#look-up-one-shopper) para el 1 de octubre.
¿Por qué aparece `1,3976,,` entre dos copias de las compras del cliente 0?

```sh
{{#include ../design/start.txt:counts}}
```

Añade `--products 128` para [leer solo las compras](retail.md#work-from-events-alone).
¿Obtienes el mismo CSV sin los nombres de los productos?
Ahora añade `--max-events 79149`. [¿Qué registro supera el límite?](purchase-csv.md#try-eight-receipts)

En el [ejemplo de los ocho recibos](purchase-csv.md#export-every-earlier-buyer),
prueba `--all-shoppers`. ¿Por qué cambia de fila el cliente 8 del día 2 al 5?

[Genera una lista por solicitud](live-profiles.md#move-the-date).
Cambia `--before 304` por `--before 365`. ¿Por qué ahora el producto
116 encabeza la lista del cliente 3976? Prueba con el día 372.
¿Qué diferencia hay entre `no_candidates` y `no_profile`?

```sh
{{#include ../design/start.txt:live}}
```

[Sigue las palabras del perfil del cliente 9](inverted-cosine.md#follow-one-word).
Solo 36 productos disponibles que aún no ha comprado comparten alguna
palabra con su perfil. ¿Por qué el felpudo (ID 0) ocupa el puesto 37
con una puntuación de cero? Prueba con `--explain 22`.

```sh
{{#include ../design/start.txt:postings}}
```

[Conserva solo las puntuaciones positivas](live-profiles.md#stop-at-the-last-positive-score).
¿Por qué el cliente 598 recibe `no_positive` en vez de `no_profile`?

[Cambia el ancho del bloque](inverted-cosine.md#reuse-32-product-sums)
de 32 a 1. ¿Por qué el felpudo sigue en el puesto 37 si la búsqueda
consulta las listas 3120 veces en lugar de 104?

Ejecuta `cargo notebooks buckets` y [sigue dos productos](hash-buckets.md#follow-two-products)
en la lección 31. Con 256 grupos, las dos claves del cliente 203 caen en
el grupo 159. Elige **Hash 1,024**. ¿Qué producto tiene mayor probabilidad
de volver a comprarse? ¿Coinciden los árboles de XGBoost?

Ejecuta `cargo xtask decay --archive` y [da más peso a las compras recientes](decay.md#compare-the-same-buyers).
En octubre y noviembre, con 2.877 productos, 38 compradores pasaron de cero
aciertos en primeras compras a uno o más entre las diez sugerencias.
Elige **Over 30 days ago**: 36 llevaban más de 30 días sin comprar.
¿Por qué bajó el NDCG@10 ↑?

Prueba con [ocho productos disponibles](features.md#recommend-only-available-products).
La primera sugerencia para el cliente 0 es una bolsa para el almuerzo.
Quita `4` de `--within` y repite el ejemplo. ¿Qué producto entra entre los tres primeros?

[Compara la similitud del coseno con BM25](buyer-bm25.md#who-gets-a-match).
Mantén los 2.877 productos, **All** y **First-time**. Elige **Top 20**.
Cada método acierta con 617 personas que compran un producto por primera vez.
¿Para cuántas personas aciertan ambos?

Ejecuta `cargo notebooks snap`. Para el [cliente 2738](buyer-bm25.md#follow-shopper-2738),
cambia de **Top 4** a **Top 5**. ¿Qué método acierta con las cartas?

Prueba el [ejemplo de tres clientes y un plato que falta](sparse-reports.md#try-three-shoppers).
¿Por qué se duplica el recall ↑ del **16,7 % al 33,3 %** si la tercera
sugerencia tiene una puntuación de **−1**?

```sh
{{#include ../design/start.txt:sparse_reports}}
```

[Compara el tiempo por informe](sparse-reports.md#how-long-does-a-report-take).
Con 2.877 productos y **Full**, cambia de **Discovery** a **Ranking**.
¿A qué clientes corresponden las 300.039 puntuaciones que CSR puede omitir?

Ejecuta `cargo xtask hybrid-age --archive` y [cambia solo la búsqueda por texto](hybrid-age.md#change-one-search).
Con 2.877 productos, elige **Text** y **Recall@50** ↑.
Al dar más peso a las compras recientes solo en la búsqueda por texto, el recall subió del 30,35 % al 31,23 %.
¿También sube cuando pasas a 128 productos?

Ejecuta `cargo notebooks diversity` y sigue el reloj rojo en la
[lección 18](diversity.md#move-the-red-clock). Con una penalización de 8
por similitud de textos, el reloj pasa del puesto 2 al 5 para un cliente.
En todos los estantes de validación, el solapamiento medio de los textos ↓
baja de 0,1195 a 0,1012. Los productos de un mismo estante se parecen menos,
pero se pierde algo de precisión: el NDCG@10 ↑ de validación baja de
0,5131 a 0,5071.

## 5. Comprueba un intervalo de predicción

El modelo estima el número de anillos de una concha de abulón. Usa
`calibration.csv` para fijar el ancho del intervalo y reserva `test.csv`
para medir la cobertura. Ambos archivos deben quedar fuera del entrenamiento
y de la selección del modelo.

```sh
{{#include ../design/start.txt:intervals}}
```

En `runs/rings/regions.csv`, `lower` y `upper` son los límites. `coverage`
indica la proporción de valores reales dentro del intervalo. El objetivo
del 90 % se refiere al conjunto, no a cada caso.

¿Necesitas un intervalo más estrecho para unas conchas y más amplio para otras?
Combina [dos modelos de cuantiles](calibration.md#vary-the-width-by-row) con `--upper-model`.

Ejecuta `cargo notebooks robust` para la [prueba de robustez de la lección 17](robust.md).
En esta prueba artificial, multiplica por diez el número de anillos de cada vigésimo ejemplo de entrenamiento (122 etiquetas).
Compara el RMSE medio de validación con tres semillas sobre las mismas 453 conchas sin alterar: el entrenamiento con MSE obtuvo 4,32 anillos y con Huber δ=0,25, 2,09; cuanto menor sea el RMSE ↓, mejor.
Con las etiquetas originales ganó MSE.

Con las mismas etiquetas alteradas y Huber δ=0,25, el [escalado robusto](scaling.md) redujo el RMSE medio de validación de 2,086 a 2,017 anillos. Verifícalo con `cargo xtask robust --scaling --archive`.

Ahora, en vez de fijar δ, añade `huber_cutoff: 1.0` en `training` para [fijar el umbral de Huber en un anillo](scaling.md#hold-the-cutoff-at-one-ring). Con los mismos recuentos alterados, el RMSE medio de validación (cuanto menor, mejor) bajó de 2,058 anillos con el escalado estándar a 2,017 con el robusto. El escalado robusto ganó con las tres semillas.

Ejecuta `cargo notebooks classification` para ver los errores por especie.
En los [cuadernos de Rust](notebooks.md) también puedes [comparar ajustes](tuning.md)
con las mismas semillas y sin usar los datos de prueba.

## 6. Compara señales y resultados de clasificación

```sh
{{#include ../design/start.txt:signals}}
```

En la [lección 23 de Rust](energy.md#follow-a-reading), compara dos lecturas
de validación: `t=1011` (870 Wh) y `t=1017` (110 Wh). ¿Cuándo se predice
la segunda? En `t-6`, el instante de la primera. Cuanto menor sea el RMSE ↓, mejor.

En la [lección 24](motion.md#follow-a-window), cambia de `row = 173` a
`row = 0` en validación. En ambas ventanas la misma persona está de pie.
En la fila 173, el modelo dice que está sentada. Cuanto mayor sea el
porcentaje de aciertos ↑, mejor.

¿Quién aparece en ambos conjuntos? Consulta la vista previa de `group-folds`.
En el pliegue 0 se reservan 1078 ventanas de tres personas para la
validación. Las 4884 ventanas de entrenamiento son de las otras 14 personas.
[Compara la división por persona con el reparto aleatorio de filas](folds.md).

En [`audit-labels`](time-folds.md#which-labels-are-missing), cambia
`--test-start 20` por `--test-start 21`. ¿Qué entrega hace que el porcentaje
de retrasos observados en la validación pase del 0 % al 50 %?

En `time-folds`, la previsión de las 16:30 se hace a las 15:30.
[Reduce ambos intervalos a cuatro filas](time-folds.md#move-the-clock).
La última lectura que se usa para elegir el modelo llega a las 15:40,
diez minutos tarde.

Vuelve a dejar cinco filas en cada intervalo y ejecuta `backtest`.
En [el informe de las cinco semanas](time-folds.md#fit-and-score-all-five-weeks),
compara `pooled` con `equal_fold`. ¿Por qué el RMSE ↓ pasa de 90,03
a 89,60 Wh y el MAE ↓ se mantiene en 48,58 Wh?

Ejecuta [`score-folds`](time-folds.md#rescore-the-saved-forecasts) con
el CSV original. ¿Por qué empieza en la fila 7630? Las 7629 lecturas
anteriores son el historial. Comprueba que `rows` solo cuenta los 5040 pronósticos.

[Busca el registro 2017 del archivo exportado](score-folds.md#match-a-prediction-to-a-reading).
Cambia de **Expanding** a **Rolling**. ¿Por qué cambia el pronóstico
si la lectura sigue siendo de 640 Wh?

Busca [Online Retail en el atlas de resultados](atlas-ranking.md#online-retail).
Los 428 928 candidatos de prueba forman 3351 listas. Solo las 1521 con
compras cuentan para el NDCG@10 ↑. Cuanto más alto, mejor.

## 7. ¿Cuántos mensajes puedes revisar?

```sh
{{#include ../design/start.txt:review}}
```

En ambas lecciones usa solo los datos de validación con la semilla 42.
En la [lección 25](spam.md#choose-a-review-budget), revisa el 10 % de los
875 mensajes de Spambase. De los 87 seleccionados, 86 son spam (precisión ↑),
pero solo representan el 25,83 % de los 333 mensajes de spam (sensibilidad ↑).
Con `review_percent = 20` detectas 173 de los 333.

En la [lección 26](bank.md#follow-the-calls), el modelo de Bank acierta
el 88,93 % de las veces (exactitud ↑) sin predecir `yes` ni una sola vez.
Sin embargo, hubo 912 suscripciones en las 8238 llamadas posteriores.
Cambia `parts = 3` por `parts = 2` y compara el número de suscripciones
previstas con el real.

[Compara una lista con cinco](groups.md#one-queue-or-five).
Al revisar el 10 %, las listas por día detectan 109 suscripciones y la
lista única, 107. ¿Qué opción detecta más al revisar el 50 %?

En la [comparación de tiempos de lectura del CSV](analysis.md#compare-the-same-csv-twice),
elige **Bank · Grouped**. ¿Termina antes **Reuse** tanto en la ronda 1
como en la 4? Ejecuta `cargo xtask csv-speed --archive` para ver los seis pares.

Ahora combina las probabilidades de tres modelos entrenados por separado con Spambase.

```sh
{{#include ../design/start.txt:inbox}}
```

Abre `runs/inbox/budgets.svg`. Al revisar el 10 % de [una sola lista](ensemble-review.md#where-did-20-places-go),
encuentras 86 mensajes de spam entre 87. ¿Por qué al aplicar el 10 % a cada uno
de los 81 grupos solo se revisan 67 mensajes en total?

## 8. ¿Qué restaurantes compara RankNet?

```sh
{{#include ../design/start.txt:preferences}}
```

Con la semilla 42, la primera actualización usa las valoraciones del
comensal `U1010`. Sus ocho restaurantes forman 28 pares. RankNet descarta
los 11 empates y usa las 17 comparaciones en una sola actualización.

El primer par, `[71, 74]`, indica filas de datos numeradas desde cero.
La fila 71 (1 punto) gana a la 74 (0 puntos). En la
[lección 05](rank-pairs.md#follow-one-update), prueba con `update = 72`
para ver un bloque de solo ocho comensales.

Ejecuta `cargo xtask rank-weighting --archive` y [prueba ambos métodos con los mismos pares](rank-weighting.md#try-the-same-pairs).
Dar más peso a los intercambios de los primeros puestos no siempre mejora
el orden de la lista. En Online Retail, la validación favoreció a Swap,
pero en la prueba el NDCG@10 ↑ medio para tres semillas bajó ligeramente
de 0,45724 (Uniform) a 0,45666 (Swap). Cuanto más alto, mejor.

### ¿Cuándo conviene parar el entrenamiento?

```sh
{{#include ../design/start.txt:stopping}}
```

En `runs/diner-stopping/report.json`, busca la semilla 123 en ambas
pruebas. `best_epoch` indica la época elegida y `completed_epochs`
incluye las épocas de espera. Con `min_delta: 0.01`, el entrenamiento
terminó tras 6 épocas en vez de 16. En validación, **NDCG@10 ↑** bajó
de 0,8821 a 0,8573. Cuanto más alto, mejor.
[¿Qué pasó con los nuevos comensales?](stopping.md#did-shorter-training-help)

El segundo comando [lee el registro incluido](stopping.md#replay-a-saved-run)
sin volver a entrenar. Con `patience: 0` hace falta la época 17.
El registro termina en la 16, por eso aparece `insufficient_history`.

### ¿Cuántos modelos se van a entrenar?

```sh
{{#include ../design/start.txt:search}}
```

La vista previa no entrena ningún modelo. La semilla de búsqueda `2026`
elige las configuraciones **1, 3, 6 y 8** de las doce posibles. Con las
mismas tres semillas por configuración, `fits` indica **12** entrenamientos
en vez de 36. [¿Qué se pierde al probar solo cuatro?](tuning.md#what-did-four-trials-miss)

Prueba a [completar la búsqueda en dos sesiones](tuning.md#finish-a-search-in-stages):

```sh
{{#include ../design/start.txt:recovery}}
```

El primer comando se detiene tras seis entrenamientos. Comprueba que
aparecen `next_trial: 6` y `next_seed: 42`. El segundo verifica los seis
modelos, entrena los otros seis y elige la configuración **6**.
Busca `recovery: "reused"` en las configuraciones 1 y 3.

[Compara el tiempo y la memoria](tuning.md#how-much-work-does-recovery-save).
Al reanudar, el ahorro mediano frente a empezar de nuevo fue de **2,93 s**.
¿Por qué los seis modelos ya guardados solo sumaban 30 de las 88 épocas?

Ahora [amplía la búsqueda a seis configuraciones](tuning.md#grow-a-completed-search).
Se copian los 12 modelos a la nueva carpeta. Solo hace falta entrenar
las configuraciones 4 y 10. ¿Cuál supera a la ganadora anterior?

```sh
{{#include ../design/start.txt:extend}}
```

[Compara las dos ganadoras](tuning.md#is-it-faster-to-extend-the-search).
Ampliar la búsqueda llevó **1,72 s** frente a **4,19 s** al repetir todo
el entrenamiento. La configuración 10 gana en promedio. ¿Cuál ordena mejor
los restaurantes con la semilla 42?

Usa los tres modelos de la configuración 10 para puntuar cada restaurante
y luego [ordena los restaurantes por su puntuación media](ensemble.md#rank-the-mean-score).

```sh
{{#include ../design/start.txt:rankmean}}
```

En validación, el NDCG@10 ↑ de la lista combinada es **0,8687**, frente a
**0,8658** de media para los tres modelos. Cuanto más alto, mejor.
¿Qué restaurante aparece primero para el comensal `U1004` en `runs/diner-six/top3.csv`?

[Reutiliza una sesión de Rust](ensemble.md#serve-one-diner-at-a-time) para
los 28 comensales. Compara las 84 recomendaciones con el CSV.
¿Qué dos restaurantes empatan para `U1004`?

```sh
{{#include ../design/start.txt:rankserve}}
```

[Compara los mismos tres modelos con `k=10`](ensemble-session.md#compare-one-request).
Elige **Restaurants · Rows**. Con los modelos ya cargados, el tiempo
por consulta bajó de 6,63 a 5,76 µs. Cambia a **Peak RAM**. ¿Qué método
usó menos memoria en las seis rondas? En ambas métricas, menos es mejor.

### Recomienda tres restaurantes por comensal

Entrena el modelo y [ordena la lista de cada comensal por separado](ranking.md#serve-one-list-at-a-time).

```sh
cargo tabrivet train examples/restaurants/ranking.yaml --run runs/dining
cargo run --no-default-features --example rank_session -- runs/dining/best.safetensors
```

Fíjate en el primer resultado para `U1004`. El restaurante `135106` queda
primero aunque era el octavo en la lista de entrada (`index = 7`).
En caso de empate, gana la fila que aparece antes en la entrada.

Ahora [añade el identificador del restaurante](rank-inputs.md#try-two-restaurant-models)
con `venue.yaml`. Compara la primera y la última línea: los canales
pasan de 38 a 169, pero en un Mac de 64 bits ambas sesiones reservan
224 bytes.

## 9. ¿Qué producto entra entre los diez primeros?

```sh
{{#include ../design/start.txt:shoppers}}
```

[Lección 27](shoppers.md#follow-the-purchase): Online Retail (validación,
semilla 42). Compara los puestos al sumar votos de hasta 200 clientes
similares: cliente 1754, producto 115 (vaso de té), 17 → 9; cliente 1512,
producto 53 (bolsa para el almuerzo), 10 → 12.

Solo cuentan los puestos 1–10. Cuanto mayor sea NDCG@10 ↑, mejor.
Alterna entre `Gain` y `Loss` en el visor o cambia `shopper`, `product`
y `k` en el paso 2. Solo cambia la vista de los votos.

## 10. ¿A qué frecuencia suena más fuerte el perfil alar?

Ejecuta `cargo notebooks airfoil`. En el [barrido 15](airfoil.md#follow-a-sweep)
de validación, ¿qué curva alcanza su máximo a 4000 Hz, igual que la
medición: `Raw` o `Logged`? En el paso 5 de la [lección 28](notebooks.md),
cambia a `sweep = 12` y vuelve a ejecutar solo esa celda.
¿Qué predicción se acerca más al valor medido a 200 Hz?

Ejecuta `cargo notebooks ramps` y [sigue la lectura de 500 Hz de Airfoil](piecewise.md)
en la lección 32. Con `piecewise_bins` en `examples/airfoil/ramp5.yaml`,
la frecuencia se representa con cinco rampas. En el paso 4, cambia a `i = 3`
(400 Hz). ¿Qué rampa cambia?

Comprueba los extremos en el paso 5: por debajo del mínimo
de entrenamiento salen cinco ceros y por encima del máximo, cinco unos.
Si falta la frecuencia (`None` en `examples/piecewise.rs`), también salen
cinco ceros, pero el indicador de ausencia pasa
de 0 a 1. Compara el RMSE ↓ de validación en dB: cuanto menor, mejor.

Ejecuta `cargo notebooks ensemble` y [compara tres predicciones](ensemble.md)
en el paso 3 de la lección 33. Cambia `row` de `1` a `17` y vuelve a ejecutar
esa celda. ¿Qué valor se acerca más a la lectura del micrófono en la fila 17
(110,515 dB): la predicción con la semilla 42 o la media de las tres
predicciones? Cuanto menor sea el error absoluto, mejor.

## 11. Un robot se une a la banda. ¿En qué sección va la noticia?

Ejecuta `cargo notebooks headlines`. Los 16 titulares de la [lección 29](notebooks.md)
son inventados. [Reescribe el titular](headlines.md#rewrite-the-headline):
quita `on stage` de `Robot joins band on stage`. ¿Qué palabra desaparece
de la lista de palabras conocidas? ¿Qué tema adelanta a `entertainment`?

Comprueba tu respuesta: desaparece `stage` y `technology` pasa al primer puesto.

## 12. Dos opiniones sobre la sopa. ¿Las distingue el modelo?

Ejecuta `cargo notebooks reviews`. En la [lección 30](notebooks.md),
[prueba dos reseñas de restaurante inventadas](reviews.md#try-a-review):
`Delightful soup` y `Disappointing soup`. Si solo se fija en las palabras,
el modelo asigna a ambas la misma probabilidad de ser positivas (**50,37 %**)
porque no reconoce ninguna palabra en ellas. ¿Cuál obtiene una probabilidad
mayor al añadir grupos de tres caracteres? ¿Por qué?

Comprueba tu respuesta: gana `Delightful soup` con un **94,01 %** frente
al **3,14 %**. `Delightful` comparte `del`, `eli` y `lig` con `delights`,
una palabra que el modelo vio durante el entrenamiento.

```sh
{{#include ../design/start.txt:bundle}}
```

[Examina el modelo guardado](bundles.md). Usa **84 palabras** y **349 grupos
de tres caracteres**. En `labels`, `positive` ocupa el segundo lugar. Abre
`runs/soup.csv` y comprueba los dos primeros valores de `p_positive`.

[Prueba tres mensajes](messages.md#try-three-messages) en una misma sesión de Rust.
El primer mensaje se repite al final. ¿Coinciden el primer y el tercer
valor de `p_positive`?

```sh
{{#include ../design/start.txt:messages}}
```

Sí, ambos son del **94,01 %**. El del segundo mensaje es del **3,14 %**.

[Obtén las probabilidades y los vectores en una sola pasada](text-pair.md#read-the-two-scores).
Compara `embedding_0` y `embedding_1` en `runs/soup-vectors.csv`.
¿Qué puntuación es mayor en la segunda reseña?

```sh
{{#include ../design/start.txt:withvector}}
```

Gana `embedding_0`: **1,71** para la clase negativa frente a **−1,71**
para la positiva. [Compara una llamada con dos](text-pair.md#compare-one-message).
Con ReLU 32 y los titulares de junio, una sola llamada redujo el tiempo
por mensaje en un **37,25 %** tras el calentamiento.

```sh
{{#include ../design/start.txt:groups}}
```

Abre `runs/focus.svg` y [compara las seis reseñas por tema](groups.md#six-reviews).
El modelo acertó las cuatro de `dish`, pero solo una de las dos de `mixed`.
¿En qué grupo es mayor la **pérdida logarítmica ↓**?

**¿Qué titular aparece primero?**

[Busca en seis titulares inventados con BM25](story-search.md#try-three-queries).
Abre `runs/harbor.csv`. Al buscar `Ferry`, ¿por qué aparece el 2 antes
que el 4 en la columna `index`? ¿Por qué no hay ninguna fila para `Orchard`?

```sh
{{#include ../design/start.txt:story}}
```

Los dos titulares sobre el ferry obtienen **1,112357** puntos. En caso de
empate, gana la fila que aparece antes en el catálogo. Ningún titular
contiene `Orchard`, así que `empty_lists` vale **1**.

[Compara dos listas de noticias reales](story-search.md#follow-one-query).
En la consulta 0 de junio, ambos métodos encuentran dos titulares sobre el
mismo suceso entre los cinco primeros. ¿Cuál encuentra dos más al mostrar diez?

[Sigue el titular 14936 en tres motores BM25](story-engines.md#follow-one-title).
¿Por qué sube del décimo puesto al noveno? Solo la biblioteca `bm25` le
da más puntos que al 3859. Los otros dos motores deshacen el empate
colocando primero el identificador menor.

[Prueba un límite de 3 MiB en el catálogo Unique](story-build.md#choose-a-limit).
El índice BM25 cabe. ¿Por qué necesita TF-IDF 395 272 bytes más para los mismos titulares?

[Guarda el índice y vuelve a buscar](story-search.md#save-the-index-for-later).
`text query` lee el índice en lugar del catálogo. Compara `runs/reopened.csv`
con `runs/harbor.csv`. Los cuatro resultados deben coincidir, incluidas
las puntuaciones y el orden en caso de empate.

```sh
{{#include ../design/start.txt:savedstory}}
{{#include ../design/start.txt:harbor}}
```

En el paso 5 de la [lección 37](story-search.md#try-three-queries), cambia
`Ferry` por `Harbor lighthouse`. Ya has leído las noticias de las filas 0 y 2.
Si excluyes esas filas, ¿qué dos titulares crees que aparecerán primero?

Ahora [busca solo en las filas 1, 3 y 4](story-search.md#search-only-available-titles).
En `runs/available.csv`, ¿qué titular ocupa el segundo puesto?

```sh
{{#include ../design/start.txt:within}}
```

## 13. ¿Cuánto dura el sonido de la campana?

Una campana imaginaria suena durante 6, 6, 2 y 10 segundos. La entrada
es siempre la misma. ¿Qué duración predecirías para los cuatro casos?

```sh
{{#include ../design/start.txt:bells}}
```

Compara los dos archivos `seconds.csv`. Sin pesos obtuvimos **6 s**.
Con `training.weight_column: share`, las cuatro filas forman un solo
lote. Las dos primeras tienen peso cero y los 10 s cuentan el triple
que los 2 s. El valor óptimo es **(2 + 3 × 10) / 4 = 8 s**.

¿Por qué subió el **RMSE ↓** de 3 a unos 3,61 s? En la validación,
3 y 9 s cuentan por igual. [Cambia los pesos](row-weights.md#change-one-weight).
En `skip.yaml`, las dos primeras filas forman un lote aparte. Deberías
ver un lote omitido y una actualización.

En la [lección 35](weighted-evaluation.md#count-the-listeners), las dos
predicciones se mantienen fijas. Si das un voto a cada grabación, el
**RMSE ↓** de la predicción de 8 s es de 3,606 s. Una persona escuchó
la grabación de 3 s y tres escucharon la de 9 s. Si das un voto a cada
oyente, el RMSE baja a 2,646 s. Prueba `--prediction short`. ¿Por qué
la predicción de 6 s da un RMSE de 3 s en ambos casos?

```sh
{{#include ../design/start.txt:listeners}}
```

En la [lección 36](cross-validation.md#nine-trips-two-stops), el cartel
siempre anuncia 4 minutos de espera para el autobús. En Market se equivoca
por 1 minuto las ocho veces y en Hill por 7 la única vez. El **RMSE ↓**
global es de 2,517 minutos. El promedio de los dos RMSE por parada es
de 4 minutos. Si damos a cada parada el mismo peso antes de calcular
la raíz cuadrada, obtenemos 5 minutos. `--equal-groups stop` cuenta
los viajes de cada parada. En el ejercicio interactivo,
cambia el error de Hill a 1 minuto. ¿Coinciden los tres resultados?

```sh
{{#include ../design/start.txt:stops}}
```

Ejecuta `cargo xtask sections --archive --by-section` y [compara dos secciones de noticias](sections.md#follow-one-section).
En los datos de entrenamiento, **29.826** visitantes estaban en `frontpage`
en el quinto clic y **401** en `bbs`. Si ambas secciones reciben el mismo
peso total, ¿baja la **pérdida logarítmica ↓** del sexto clic en ambos grupos?

[Intervalos y clases](calibration.md) · [Más ejemplos](recipes.md) · [Configuración](config.md) · [Idiomas](languages.md)
