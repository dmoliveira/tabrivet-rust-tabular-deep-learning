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
`accuracy` es la proporción de aciertos. Abre `runs/flowers/predictions.csv`:
cada fila conserva su posición e incluye la clase y tres probabilidades.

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

[Más ejemplos](recipes.md) · [Configuración](config.md) · [Idiomas](languages.md)
