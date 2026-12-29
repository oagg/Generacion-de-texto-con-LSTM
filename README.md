# Generación de texto con LSTM

Un modelo de lenguaje **a nivel de carácter**, implementado en PyTorch y entrenado con *Don Quijote de la Mancha*. Recibe una frase inicial y genera una continuación eligiendo un carácter cada vez.

El proyecto permite explorar cómo una red recurrente aprende patrones del texto y cómo cambia la salida al ajustar el muestreo. Incluye el notebook, los pesos originales, scripts de inferencia, comparación y evaluación, más pruebas automáticas. **Puedes usarlo sin reentrenar.**

> **Qué esperar:** vocabulario, nombres y giros que recuerdan al Quijote, con posibles repeticiones, palabras inventadas y errores gramaticales. Es un proyecto académico de modelado de caracteres; no mantiene una conversación ni garantiza coherencia narrativa.

## Probarlo en pocos pasos

```bash
git clone https://github.com/oagg/Generacion-de-texto-con-LSTM.git
cd Generacion-de-texto-con-LSTM
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-inference.txt
python generate.py --prompt "En un lugar de la Mancha" --length 200 --temperature 0.6 --top-p 0.9 --seed 42
```

En Windows, activa el entorno con `.venv\Scripts\Activate.ps1` desde PowerShell. Ejecuta los comandos desde la raíz del proyecto para encontrar el checkpoint.

**Punto de partida conservador:** temperatura `0.6` y `top-p 0.9`. Esta combinación produjo palabras más reconocibles en las muestras exploradas, pero no se ha demostrado que sea la mejor configuración. Para explorar más variedad, compara con temperatura `0.8` manteniendo el resto igual.

Ejemplo compartido por el autor al ejecutar el comando anterior en su Mac:

> En un lugar de la Mancha, por tan contento, no se estaba en el poco y temor de sus escuderos, y a que de la mesma parte se este los cuales tiene de la pastar que le cuya conocer de la espada en la sabe que me había de ser al

El fragmento ilustra tanto los patrones aprendidos como los errores sintácticos. La misma semilla no garantiza una salida idéntica entre dispositivos o versiones de PyTorch.

## Arquitectura: cómo se predice un carácter

![Arquitectura de la LSTM: índices, embedding, dos capas recurrentes, proyección y muestreo](docs/images/architecture.png)

1. **Texto e índices.** Cada uno de los 91 caracteres del vocabulario tiene un índice entero. El modelo utiliza caracteres, no palabras ni tokens de subpalabras.
2. **Embedding.** Cada índice se convierte en un vector aprendido de 128 dimensiones. La representación se ajusta durante el entrenamiento.
3. **LSTM de dos capas.** Cada capa tiene 256 unidades ocultas. El estado oculto `h` y la memoria `c` transportan información entre pasos; sus puertas regulan qué información conservar, actualizar y exponer. Esto ayuda a modelar dependencias, sin asegurar que la red mantenga el significado de una frase.
4. **Último paso y proyección.** Se toma la salida del último carácter procesado y una capa `Linear(256, 91)` produce una puntuación o *logit* por carácter posible.
5. **Muestreo.** Los logits se transforman en probabilidades, se aplican los filtros opcionales y se elige un carácter. Ese carácter se añade al texto y se introduce en el siguiente paso.

El dropout tiene probabilidad `0.3`: se aplica sobre embeddings, entre las capas recurrentes y sobre la salida seleccionada durante el entrenamiento. Con `model.eval()` se desactiva.

### Entrenamiento e inferencia

En el entrenamiento original, cada ejemplo contiene **100 caracteres de contexto** y tiene como objetivo predecir el carácter siguiente. El estado recurrente se reinicia en cada batch y la pérdida se calcula sobre esa predicción final.

En inferencia, **el prompt se procesa una sola vez**. Después se alimenta únicamente el nuevo carácter, conservando `(h, c)`. Se corrigió el reprocesamiento de ventanas solapadas que antes se combinaba con conservar el estado. Esta corrección reutiliza los pesos originales y no cambia la arquitectura.

El estado puede continuar más allá de 100 pasos durante la generación; eso no significa que el modelo haya sido entrenado para conservar información fiable a cualquier distancia. `--length` indica cuántos caracteres nuevos se añaden, no el tamaño de un contexto deslizante.

| Configuración original | Valor |
|---|---|
| Corpus incluido | 2.097.953 caracteres |
| Vocabulario | 91 caracteres únicos |
| Contexto de entrenamiento | 100 caracteres |
| Embedding | 128 dimensiones |
| LSTM | 2 capas, 256 unidades por capa |
| Parámetros entrenables | 956.635 |
| Dropout | 0,3 |
| Batch | 128 |
| Épocas | 30 |
| Optimizador | Adam, tasa inicial de 0,001 |
| Pérdida | CrossEntropyLoss |
| Scheduler | ReduceLROnPlateau: patience=3, factor=0,5 |
| Recorte de norma del gradiente | 5,0 |

## Temperatura: concentración y variedad

La temperatura `T` modifica las probabilidades calculadas a partir de los logits:

```text
P(carácter i) = exp(logit_i / T) / suma_j exp(logit_j / T)
```

![Comparación de temperaturas sobre el mismo conjunto de logits ficticios](docs/images/temperature.png)

**La figura es didáctica:** utiliza logits ficticios, no mediciones del checkpoint. Muestra qué cambia cuando las puntuaciones del modelo son las mismas y solo se modifica `T`.

| Temperatura | Efecto sobre la distribución | Qué puede ocurrir en el texto |
|---|---|---|
| `0.5–0.6` | Concentra más probabilidad en los caracteres mejor puntuados. | Menos variedad; puede aumentar la repetición. |
| `0.8` | Concentra la distribución, aunque menos que `0.6`. | Alternativa para explorar mayor variedad. |
| `1.0` | No cambia la distribución de softmax antes de los filtros. | Muestreo según las probabilidades originales. |
| `1.3` | Aplana la distribución y da más peso a opciones menos probables. | Más variación, con riesgo de palabras extrañas. |

`T` debe ser finita y mayor que cero. Una temperatura baja sigue siendo un muestreo aleatorio; no equivale automáticamente a elegir siempre el carácter más probable. La temperatura no añade conocimiento ni corrige una frase ya generada.

## Top-p y top-k: qué opciones pueden elegirse

### Top-p o muestreo de núcleo

`--top-p 0.9` ordena los candidatos por probabilidad y conserva el conjunto más pequeño que alcanza al menos el 90 % de la masa de probabilidad. Se incluye el carácter que cruza el umbral y luego se renormalizan las probabilidades.

Por ejemplo, con probabilidades ordenadas `0.60, 0.25, 0.10, 0.05` y `top-p=0.8`, se conservan los dos primeros candidatos: juntos suman `0.85`. **No se elige necesariamente el primero**; se muestrea entre ambos.

El número de candidatos se adapta a cada paso. `--top-p 1` desactiva este filtro. El intervalo válido es `(0, 1]`. Un umbral menor puede descartar opciones raras, pero también reducir demasiado la variedad y favorecer repeticiones.

### Top-k

`--top-k 20` conserva las opciones con las 20 puntuaciones más altas; los empates en el umbral pueden conservar candidatos adicionales. `--top-k 0` desactiva este filtro.

Si se combinan, el orden del script es:

```text
Logits → Temperatura → Top-k → Top-p → Renormalización → Muestreo
```

Top-p se calcula sobre las probabilidades renormalizadas después de aplicar top-k. Para empezar, puedes dejar top-k desactivado y ajustar temperatura y top-p por separado.

## Uso del script

```bash
# Salida conservadora con el checkpoint original
python generate.py --prompt "En un lugar de la Mancha" --length 200 --temperature 0.6 --top-p 0.9 --seed 42

# Comparar con más variedad, manteniendo prompt, longitud y semilla
python generate.py --prompt "En un lugar de la Mancha" --length 200 --temperature 0.8 --top-p 0.9 --seed 42

# Usar la distribución sin filtros top-k ni top-p
python generate.py --prompt "Sancho Panza dijo" --length 200 --temperature 1.0 --top-p 1 --top-k 0 --seed 42
```

| Argumento | Valor predeterminado | Función |
|---|---|---|
| `--checkpoint` | `modelo_texto.pt` | Archivo de pesos y vocabulario. |
| `--prompt` | `En un lugar de la Mancha` | Texto inicial. Debe ser no vacío y usar caracteres del vocabulario. |
| `--length` | `400` | Número de caracteres nuevos; puede ser cero. |
| `--temperature` | `0.8` | Temperatura positiva y finita. |
| `--top-p` | `1.0` | Umbral de núcleo; `1` desactiva el filtro. |
| `--top-k` | `0` | Filtro por mejores puntuaciones; `0` lo desactiva. |
| `--seed` | `42` | Semilla para repetir el muestreo en un mismo entorno. |
| `--device` | `auto` | `auto`, `cpu`, `cuda` o `mps`. |

Los valores predeterminados del script se mantienen para conservar compatibilidad; la configuración conservadora del inicio se solicita explícitamente. Los caracteres desconocidos en el prompt producen un error que indica cuáles faltan.

La selección automática busca **CUDA → MPS → CPU**. En una H200 con PyTorch compatible con CUDA, añade `--device cuda`; este modelo también se puede ejecutar en CPU. El script carga los pesos en evaluación, no entrena y no sobrescribe el checkpoint.

Para comparar configuraciones, usa varios prompts y semillas, además de mantener el mismo dispositivo. Una muestra aislada no basta para concluir que una configuración es superior.

## Notebook e instalación

El notebook permite estudiar el recorrido completo. Para abrirlo, instala también las dependencias opcionales:

```bash
python -m pip install -r requirements.txt
python -m jupyterlab
```

Abre `main.ipynb` y selecciona el kernel del entorno donde instalaste las dependencias. También puedes usar VS Code con Python y Jupyter.

Los metadatos del notebook original indican Python **3.13.5**; las versiones de aquel entrenamiento no quedaron registradas. El entorno de mantenimiento usa **Python 3.10.11, PyTorch 2.9.0 y NumPy 2.2.6**. No se presenta como una reconstrucción exacta del entorno original.

### Entorno bloqueado y dependencias separadas

- `requirements-inference.txt`: ejecución, comparación, evaluación y pruebas; fija PyTorch y NumPy, sin Jupyter ni librerías de gráficos.
- `requirements.txt`: añade el entorno opcional para notebook y figuras.
- `pyproject.toml` y `uv.lock`: registran las dependencias directas y transitivas, incluidas las opcionales. Esta es la opción para reproducir versiones exactas.

Con [uv](https://docs.astral.sh/uv/getting-started/installation/) instalado (el lock se generó con `uv 0.11.26`):

```bash
uv sync --locked --python 3.10
uv run --locked python -m unittest discover -s tests -v

# Solo si necesitas Jupyter y gráficos:
uv sync --locked --extra notebook --python 3.10
uv run --locked --extra notebook jupyter lab
```

`--locked` comprueba que la configuración corresponde al archivo de versiones; no actualiza dependencias en silencio. El entorno bloqueado usa builds CPU en Linux/Windows y la distribución de PyTorch para macOS, que permite MPS. Para una instalación CUDA en una H200, utiliza un entorno separado y una distribución de PyTorch compatible con el servidor; no sustituyas el entorno bloqueado CPU esperando obtener CUDA. La instalación con `pip` fija las dependencias principales, pero no garantiza el mismo cierre transitivo que `uv.lock`.


### Generar desde el notebook sin entrenar

En una sesión nueva, ejecuta **solo la celda de importaciones y la celda de «Inicio rápido: usar los pesos existentes»**. Esta carga el checkpoint, fija la semilla después de cargar los pesos y genera con temperatura `0.6` y top-p `0.9`.

La arquitectura se importa de `model.py`, y la carga de pesos y el muestreo se importan de `generate.py`. Ya no hay una clase LSTM ni un bucle de generación duplicados en el notebook. Las funciones `generate_text` y `load_and_generate` se conservan como envoltorios finos para facilitar la lectura, y admiten `top_p` y `top_k`. Notebook y terminal validan de la misma forma los caracteres del prompt.

Para generar desde otra celda, después del inicio rápido:

```python
torch.manual_seed(42)
print(generate(model, vocab, "Sancho Panza dijo", length=200,
               temperature=0.6, top_p=0.9))
```

La semilla de `generate.py` también se aplica después de cargar el modelo. Esto alinea su comportamiento con el notebook y las comparaciones; una muestra de una versión anterior, que sembraba antes de construir el modelo, puede ser distinta.

### Entrenamiento original

Solo si quieres entrenar de nuevo, ejecuta el notebook completo en orden. **No es necesario para usar las mejoras de inferencia.**

El notebook materializa 2.097.853 ventanas de entrenamiento. Solo `X`, con índices `int64`, ocupa aproximadamente **1,56 GiB**, sin contar las listas intermedias, el modelo y sus gradientes. Para una prueba pequeña, limita `text` antes de construir el vocabulario y las secuencias, y reduce `epochs` antes del bucle.

La celda de guardado sobrescribe `modelo_texto.pt`, y la visualización guarda de nuevo `embedding_real.png`. Cambia las rutas de salida si quieres conservar los artefactos originales. Si cambias el vocabulario o la arquitectura, necesitas pesos compatibles con esa nueva configuración.

## Comparación reproducible del muestreo

```bash
python compare_sampling.py --device cpu --output reports/mi-comparacion.json
```

La configuración predeterminada combina tres prompts, semillas `7`, `42` y `123`, temperaturas `0.6`, `0.8` y `1.0`, top-p `0.9` y 200 caracteres nuevos: **27 muestras** del mismo checkpoint. Guarda el texto completo en JSON y Markdown, con los parámetros, entorno y hashes del checkpoint y del archivo de dependencias.

Puedes inspeccionar la [comparación guardada](reports/sampling.md) y sus [datos](reports/sampling.json). El cociente de trigramas de caracteres distintos y la mayor racha del mismo carácter describen variedad/repetición **solo en la continuación**, sin puntuar el prompt. No son medidas de gramática o significado y no se utiliza una clasificación automática de la mejor temperatura.

Para comparar otros filtros, usa otra salida y cambia `--top-p` o `--top-k`. Los scripts rechazan sobrescribir un informe existente: escoge otro nombre. La semilla permite repetir muestras dentro del mismo entorno, sin prometer equivalencia bit a bit entre plataformas.

## Evaluación externa del checkpoint, sin reentrenar

Se añadió un protocolo de **predicción del siguiente carácter con contexto fijo**: para cada posición, se utilizan los 100 caracteres anteriores, se reinicia el estado y se calcula la probabilidad del objetivo real. Es el objetivo del entrenamiento original. No se aplican temperatura, top-p ni top-k, y se cubren todas las posiciones posteriores al contexto inicial, incluida la última y el batch incompleto.

La primera evaluación usa la apertura de *Los pazos de Ulloa*, de Emilia Pardo Bazán, publicada en 1886, obtenida de [Project Gutenberg](https://www.gutenberg.org/ebooks/18005), que identifica su edición como dominio público en Estados Unidos. Es un texto distinto del corpus de entrenamiento documentado; evalúa transferencia a otro autor y estilo, no una partición reservada del Quijote.

La selección se fijó antes de medir: 6.000 caracteres desde el inicio de la narración. Se normalizaron saltos de línea y se retiraron **cuatro guiones bajos de marcado de cursiva**; quedan 5.996 caracteres y **5.896 predicciones** con contexto 100. No se eliminaron caracteres desconocidos durante la evaluación.

- Pérdida externa media: **1,8229 nats por carácter**.
- Perplejidad de carácter: **6,1901**.
- Informe y trazabilidad: [resultados](reports/external-evaluation.json), [procedencia](reports/ulloa-provenance.json) y [protocolo](docs/external-evaluation.md).

Para reproducirlo con nombres de informe nuevos:

```bash
python prepare_external_text.py
python evaluate.py --text data/external/ulloa.txt --source "Los pazos de Ulloa (1886), Emilia Pardo Bazan; Project Gutenberg 18005; fragmento preparado" --confirm-unseen --device cpu --output reports/mi-evaluacion.json
```

La preparación verifica el hash de la edición descargada y registra cada transformación. Si la fuente cambia, se detiene para revisar la procedencia. Los archivos descargados quedan en `data/external/`, excluida de Git; el informe de procedencia sí se conserva.

Para tu propio texto, proporciona un UTF-8 con caracteres del vocabulario, una fuente documentada y `--confirm-unseen` como declaración de quien ejecuta la evaluación. Se comprueba que no sea un fragmento exacto contenido en `donquijote.txt`, pero ese control **no demuestra ausencia de todo solapamiento**. No se normaliza, sustituye ni descarta texto automáticamente. Separar ahora una parte del Quijote ya utilizado no la convertiría en validación.

Esta medición es una prueba externa acotada. La perplejidad es por carácter, no por palabra; solo es comparable con la misma preparación, vocabulario y protocolo. No equivale a calidad narrativa, no demuestra cuánto sobreajustó la ejecución original y no convierte la curva histórica de entrenamiento en una evaluación de validación.

## Resultados y límites de interpretación

![Pérdida de entrenamiento original durante 30 épocas](docs/images/training_loss.png)

La curva se obtiene de las **salidas originales guardadas en el notebook**, sin reentrenar. La pérdida media de entrenamiento baja de **1,6809** a **1,4182**. Las líneas discontinuas indican las épocas donde la salida registra un cambio en la tasa de aprendizaje.

La ejecución original no reservó una partición de validación ni de prueba. Por eso esta curva no demuestra generalización, no permite medir sobreajuste y no se presenta como una evaluación de calidad lingüística. Tampoco se ha medido una mejora cuantitativa de calidad por usar top-p.

### Embeddings aprendidos

![Proyección t-SNE de los embeddings originales de caracteres](embedding_real.png)

Esta proyección reduce los embeddings de 128 dimensiones a dos con t-SNE y colorea los caracteres por categoría. Ayuda a explorar la representación; por sí sola no demuestra relaciones lingüísticas ni capacidad de generalización.

### Limitaciones conocidas

- El modelo predice caracteres y puede formar palabras inexistentes o frases sin sentido, incluso con temperaturas bajas.
- El corpus completo se utilizó en el entrenamiento. La evaluación añadida se realiza sobre un fragmento de otro autor; no sustituye una validación reservada desde el inicio.
- El entrenamiento original no fija todas las semillas ni guarda versiones exactas del entorno.
- El checkpoint incluye pesos y vocabulario, pero no los estados del optimizador y scheduler para reanudar exactamente el entrenamiento.
- La fuente y edición del corpus no están documentadas.
- Ajustar temperatura y filtros modifica la selección de predicciones; no cambia lo aprendido por la red.

## Archivos del proyecto

| Archivo | Contenido |
|---|---|
| [`main.ipynb`](main.ipynb) | Explicación, entrenamiento original, generación y visualización. |
| [`model.py`](model.py) | Arquitectura original usada por el script. |
| [`generate.py`](generate.py) | Inferencia incremental con temperatura, top-k, top-p y semilla. |
| [`modelo_texto.pt`](modelo_texto.pt) | Pesos entrenados y vocabulario originales. |
| [`donquijote.txt`](donquijote.txt) | Corpus de caracteres. |
| [`embedding_real.png`](embedding_real.png) | Proyección t-SNE original. |
| [Informe PDF](Informe%20RNN%20para%20predecir%20texto.pdf) | Informe del proyecto original; las mejoras de inferencia se documentan aquí. |
| [`tests/`](tests/) | Pruebas de inferencia, evaluación y equivalencia con el notebook. |
| [`compare_sampling.py`](compare_sampling.py) | Comparación reproducible de prompts, semillas y temperaturas. |
| [`evaluate.py`](evaluate.py) | Pérdida y perplejidad sobre texto externo, sin entrenar. |
| [`prepare_external_text.py`](prepare_external_text.py) | Preparación trazable del fragmento de dominio público. |
| [`experiment_utils.py`](experiment_utils.py) | Metadatos, hashes y guardado de informes. |
| [`reports/sampling.md`](reports/sampling.md) | Muestras comparadas con el checkpoint real. |
| [`reports/external-evaluation.json`](reports/external-evaluation.json) | Primera evaluación externa. |
| [`pyproject.toml`](pyproject.toml) y [`uv.lock`](uv.lock) | Entorno y versiones transitivas bloqueadas. |
| [`requirements-inference.txt`](requirements-inference.txt) | Dependencias principales para ejecución sin Jupyter. |
| [GitHub Actions](.github/workflows/tests.yml) | Pruebas y carga del checkpoint en Python 3.10 y 3.13. |
| [`docs/generate_figures.py`](docs/generate_figures.py) | Generador reproducible de los tres gráficos del README. |
| [`requirements.txt`](requirements.txt) | Dependencias del código, figuras y entorno de notebooks. |
| [`.gitignore`](.gitignore) | Exclusiones de entornos, cachés y archivos locales. |

## Comprobar el proyecto

```bash
python -m unittest discover -s tests -v
python docs/generate_figures.py
```

Las pruebas cubren carga y muestreo, equivalencia del notebook con los módulos compartidos, pérdida/perplejidad conocidas de un modelo uniforme, batches incompletos, cobertura de la última posición, detección de caracteres desconocidos, rechazo de fragmentos del entrenamiento y trazabilidad de la preparación. No entrenan el modelo ni consideran una prueba unitaria como evidencia de calidad del texto.

GitHub Actions ejecuta la suite y una generación corta con los pesos originales en CPU, con dependencias bloqueadas y una matriz Python 3.10/3.13, al recibir pushes y pull requests. El flujo usa permisos de lectura del repositorio. El generador de figuras usa los registros del notebook y logits ficticios identificados para explicar temperatura.

Para un futuro entrenamiento, las prioridades serían separar entrenamiento y validación antes de crear ventanas, construir secuencias bajo demanda y seleccionar el mejor checkpoint con pérdida de validación. Estas modificaciones no se aplican a los pesos incluidos.
