# Protocolo de evaluación externa

## Corpus y selección previa

Fuente: [Los pazos de Ulloa, Project Gutenberg 18005](https://www.gutenberg.org/ebooks/18005), Emilia Pardo Bazán, obra original de 1886. La ficha de la fuente indica dominio público en Estados Unidos; el fichero descargado contiene los créditos y términos de Project Gutenberg.

El script `prepare_external_text.py` fija el hash de la edición descargada, busca el marcador inicial de la narración y toma los primeros 6.000 caracteres tras normalizar CRLF/CR a LF. Se eliminan cuatro guiones bajos que representan cursiva. Ninguna letra ni signo del contenido se sustituye; el resultado tiene 5.996 caracteres. La elección del fragmento se hizo antes de calcular resultados, sin escoger el fragmento con menor pérdida.

El manifiesto `reports/ulloa-provenance.json` registra la URL, autor, título, selección, transformaciones y hashes. La descarga original y el fragmento preparado no se distribuyen en Git. El script vuelve a descargarlos cuando se solicita; si la edición cambia de hash, exige revisar la fuente.

## Relación con los datos de entrenamiento

El notebook documenta entrenamiento con `donquijote.txt`, de Cervantes. La evaluación utiliza una obra de otra autora y época, no una parte del mismo fichero. El script rechaza un texto externo que esté íntegramente contenido en el corpus de entrenamiento. Este control detecta copias completas o fragmentos exactos, pero no puede certificar ausencia de todo texto común ni de datos históricos no documentados. `--confirm-unseen` es una declaración de quien ejecuta, no una garantía del algoritmo.

## Puntuación

- Contexto fijo de 100 caracteres, el registrado en el checkpoint original.
- Estado recurrente reiniciado para cada ejemplo, igual que en el objetivo del notebook.
- Predicción del carácter real siguiente (*teacher forcing*), sin generar texto libre.
- 5.896 objetivos: se excluyen únicamente los 100 caracteres iniciales usados como contexto.
- Pérdida sumada sobre objetivos y dividida por el número exacto de objetivos; se incluye el último batch incompleto.
- NLL media en logaritmo natural, bits por carácter y perplejidad `exp(NLL)`.
- No se utiliza temperatura, top-k ni top-p.
- Se rechazan caracteres fuera del vocabulario, sin limpieza silenciosa.

El informe de resultados registra también el hash del checkpoint, el texto evaluado, el corpus de entrenamiento, el archivo de dependencias, el dispositivo y las versiones de Python/PyTorch. Los pesos permanecen intactos.

## Interpretación

Es una prueba externa pequeña de transferencia a otro estilo. No es un benchmark amplio de español ni una evaluación humana de gramática o significado. La perplejidad por carácter no se compara directamente con perplejidad por palabra o con resultados que utilicen otros contextos, normalizaciones o vocabularios.

La ejecución original no tuvo validación reservada. Esta evaluación posterior no recupera esa partición ni mide por sí sola el grado de sobreajuste. La comparación con la pérdida histórica de entrenamiento tampoco controla todos los factores: cambian corpus, protocolo de registro y modo de dropout.
