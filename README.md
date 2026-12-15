# Clasificación de PRs CI/CD con ANN y QNN

Implementación experimental de la Entrega 1 de Camilo Ñanco. Incluye dos notebooks con Qiskit, código reutilizable, datos originales trazables y resultados separados por corrida.

## Notebooks

| Archivo | Qué permite comprobar |
|---|---|
| [01_resultados_parciales.ipynb](notebooks/01_resultados_parciales.ipynb) | Los 269 PRs, las cinco familias, split 215/54, TF–IDF/SVD, ANN de 25 parámetros, QNN de 2 qubits y 23 parámetros declarados, gradientes, métricas y 54 inferencias con shots. |
| [02_capacidad_qubits_dispositivo.ipynb](notebooks/02_capacidad_qubits_dispositivo.ipynb) | Cuántos qubits completa el equipo bajo una carga de simulación concreta, con mediciones de tiempo y RAM, repeticiones y límites de recursos. |

## Instalación y ejecución

Desde esta carpeta, con Python 3.10–3.12:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.4,<3'
python -m pip install -r requirements.txt
python -m ipykernel install --prefix .venv --name qml-pr --display-name 'Python (QML PR)'
python -m jupyterlab
```

Selecciona **Python (QML PR)** como kernel, abre `notebooks/` y ejecuta las celdas en orden. En VS Code también puedes seleccionar el intérprete `.venv/bin/python` y ejecutar los notebooks directamente. El entorno de verificación creado durante la preparación está en `../.venv`; para reutilizarlo desde esta carpeta usa `source ../.venv/bin/activate` y `python -m jupyterlab`.

Qiskit 2.5.2, Aer 0.17.2 y Qiskit Machine Learning 0.9.1 están fijados en `requirements.txt`. Las versiones completas utilizadas en la verificación se conservan en `requirements-verificado.txt` y en los metadatos de cada corrida. PyTorch se ejecuta en CPU.

## Datos reales y modo de demostración

Se copiaron sin modificar los 269 PRs de `msr-cicd-study/data/ci_cd_pr_filtered.csv` y el codebook de 19 categorías. Sus rutas de procedencia, commit y SHA-256 están en [data/raw/provenance.json](data/raw/provenance.json). Las frecuencias finales del codebook suman F1=97, F2=76, F3=62, F4=16 y F5=18, coincidiendo con el informe.

**No se encontró la etiqueta final de consenso de cada PR.** Las categorizaciones individuales previas al consenso no se usan como verdad final. Las frecuencias agregadas tampoco permiten reconstruir las etiquetas por ID.

El notebook 01 usa `MODE="auto"`: carga el consenso si existe `data/raw/etiquetas_finales.csv`; en su ausencia genera 269 ejemplos de texto completamente sintéticos, con IDs `DEMO_*`, y señala este origen en tablas, gráficos y archivos. Las métricas de esta demostración validan el funcionamiento del pipeline; no miden la clasificación de los PRs reales.

Para ejecutar el experimento real:

1. Completa [etiquetas_finales_plantilla.csv](data/raw/etiquetas_finales_plantilla.csv) con las etiquetas de consenso.
2. Guarda una copia como `data/raw/etiquetas_finales.csv`.
3. Usa `MODE="real"` en el notebook 01 y ejecútalo desde el inicio. También puedes indicar otra ruta en `LABELS_PATH`.

El archivo debe tener este formato, con una fila por PR original y sin campos vacíos:

```csv
pr_id,label
<id_real_del_pr>,C04
<otro_id_real_del_pr>,F2
```

`label` acepta C01–C19 o F1–F5. Se validan IDs, cobertura completa, etiquetas y distribución. La plantilla tiene las etiquetas vacías deliberadamente: no es un dataset etiquetado.

## Protocolo del primer notebook

El split estratificado usa semilla 42 y 54 casos de test. TF–IDF, SVD y escalado angular se ajustan únicamente con entrenamiento. Ambos modelos reciben las mismas cuatro componentes y usan Adam, pérdida ponderada por clase, las mismas épocas, lotes y semilla. Las seis épocas predeterminadas permiten una prueba inicial; aumenta el presupuesto y utiliza validación de entrenamiento antes de concluir sobre rendimiento. La CV opcional usa los mismos cinco pliegues sobre los 215 casos de entrenamiento, sin incorporar los 54 de test, y reajusta todo el preprocesamiento en cada pliegue.

El circuito reproduce el Listing 2 del PDF. Se encontró una limitación: las dos RZ finales (`theta[5]`, `theta[7]`) no influyen en los observables ZI e IZ. Se muestran sus gradientes cero; la QNN tiene 23 parámetros declarados, dos de ellos cuánticos inactivos. Cambiar el circuito requiere tratarlo como una variante experimental y actualizar el informe.

El entrenamiento usa `StatevectorEstimator` V2 con precisión 0, ideal y exacto. Luego congela los pesos y repite las 54 inferencias con Aer y shots, sin ruido físico. El benchmark de QPUs remotas o SpinQ queda para otra etapa con acceso a los dispositivos y validación de sus compuertas/lecturas.

La selección cerrada de predictores excluye reviews, justificaciones y eventos posteriores. El CSV exportado contiene body y patches agregados: una evaluación temporal estricta requiere comprobar también su disponibilidad en el instante de predicción. Estas pruebas no reconstruyen snapshots históricos del PR.

## Medición de capacidad

El notebook 02 comienza con `PROFILE="capacidad"`: recorre 2–32 qubits, dos repeticiones por tamaño, tres capas de RY/RZ aleatorias y CX, 256 shots y hasta cuatro hilos. Cada proceso tiene 60 segundos. `PROFILE="rapido"` recorre 2, 4, …, 16 qubits una vez con 30 segundos por proceso.

El presupuesto es el menor entre 4 GiB y 25% de la RAM disponible efectiva. Antes de ejecutar se exige que `2 × memoria del vector + 256 MiB` quepa en el presupuesto; el proceso se vigila por RSS y se cierra ante el límite de RAM o tiempo. No se exportan vectores exponencialmente grandes al notebook. `max_memory_mb` limita el estado en Aer; el muestreo de RSS no constituye una cuota estricta del sistema operativo.

Se fuerza `statevector`, CPU y precisión doble, se desactiva la retirada de qubits innecesarios y la fusión de compuertas, y se comprueba el número de qubits realmente usado. El CSV conserva simulación, transpilation, tiempo total y pico RSS por repetición. El resultado dice **“al menos N qubits bajo esta configuración”**, junto con la causa de detención. Un tamaño omitido por estimación no se ejecutó; llegar al máximo configurado tampoco prueba el límite físico del equipo. La tabla de matriz de densidad es solo una estimación teórica.

Modifica `configs/benchmark.json` o los ajustes del notebook para ampliar RAM, timeout o profundidad. El número de qubits anunciado por Aer no se usa como capacidad medida. La capacidad de simular un circuito aislado tampoco determina la viabilidad de entrenar una QNN de ese tamaño.

## Carpetas y artefactos

```text
qml-pr-classification/
├── notebooks/         # Las dos entradas principales
├── src/qml_pr/        # Datos, ANN/QNN, entrenamiento y benchmark
├── configs/           # Semillas, épocas, shots y presupuestos
├── data/
│   ├── raw/           # PRs, codebook, plantilla y procedencia
│   └── processed/     # Split y cuatro componentes por corrida
├── models/            # Preprocesamiento y pesos por corrida
├── results/           # Métricas, predicciones, RAM, tiempos y figuras
├── docs/              # Copias del PDF y fuente LaTeX original
├── tests/             # Comprobaciones del protocolo y controles de ejecución
├── requirements.txt
└── requirements-verificado.txt
```

Los originales del PDF y ZIP permanecen en la carpeta padre. Cada ejecución crea un `run_id` con fecha UTC y sufijo único. El notebook 01 guarda el split, matrices compartidas, preprocesamiento, pesos ANN/QNN, pérdidas, predicciones, probabilidades, métricas por clase, circuito QASM y metadatos. El notebook 02 escribe resultados después de cada intento y guarda estimaciones, configuración, resumen y gráficos. Las salidas generadas se excluyen del control de versiones por defecto; conserva o versiona deliberadamente las corridas elegidas para tu informe.

## Verificación

```bash
python -m pytest -q
```

Las pruebas comprueban que el test no ajuste el vocabulario, que los campos de revisión queden excluidos, que las etiquetas se unan por ID, que los gradientes coincidan con diferencias finitas y que el muestreo respete el orden ZI/IZ. También verifican omisión por memoria, timeout, detención tras error y que una repetición incompleta no se cuente como capacidad completada. Las ejecuciones de ambos notebooks quedan documentadas en [docs/VERIFICACION.md](docs/VERIFICACION.md).

## Referencias técnicas

- [EstimatorQNN y gradientes](https://qiskit-community.github.io/qiskit-machine-learning/stubs/qiskit_machine_learning.neural_networks.EstimatorQNN.html).
- [TorchConnector y modelos híbridos](https://qiskit-community.github.io/qiskit-machine-learning/tutorials/05_torch_connector.html).
- [StatevectorEstimator V2](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.primitives.StatevectorEstimator).
- [AerSimulator: método, memoria y truncamiento](https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.AerSimulator.html).

## Ampliación experimental y Avance 02

La auditoría recuperó 194 decisiones documentadas mediante `discusion_pr.csv` y el codebook de la investigación original. El notebook 03 cruza IDs y URLs, valida los códigos elegidos y genera el piloto. La sección histórica anterior describe el modo del notebook 01, que exige cobertura completa y sigue usando su demostración sintética cuando el consenso completo falta.

Usa [el resumen de experimentos](docs/avance02/experiment-summary.md), [la discusión](docs/avance02/experimental-discussion.md) y [el índice de evidencias](docs/avance02/evidence-index.csv) para identificar los artefactos del informe. La [matriz de trazabilidad](docs/avance02/professor-feedback-matrix.md) vincula las observaciones con sus notebooks y figuras.

Para ejecutar los notebooks nuevos en orden, activa el entorno de Python y ejecuta desde la raíz. El perfil por omisión es `smoke`. Se requiere el notebook 06 antes de 08, 09 y 12, y 10 antes de 11. Cada ejecución crea una carpeta nueva.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export QML_PROFILE=smoke
python -m jupyter nbconvert --to notebook --execute \
  --ExecutePreprocessor.timeout=420 --output-dir=/tmp \
  notebooks/0[3-9]_*.ipynb notebooks/1[0-2]_*.ipynb
```

Repite con `QML_PROFILE=standard` para las comparaciones principales. El perfil `extended` aumenta el presupuesto de comparación y el número de repeticiones. Ajusta los límites de entrenamiento en [configs/extension.json](configs/extension.json). El mecanismo comprueba el tiempo por época y RSS por lote. El RSS incluye bibliotecas cargadas y es una medida del proceso completo.

La comparación nueva usa diferenciación reversa a través del estado exacto implementado en PyTorch y contrastado con Qiskit. La medición con shots y ruido se ejecuta en Aer. El notebook 12 guarda una muestra exportable y [el protocolo de portabilidad](docs/avance02/hardware-protocol.md) documenta los pasos de calibración y los bloqueos por plataforma.

El [CSV de 194 casos etiquetados](data/processed/pr_dataset_labeled.csv) apunta al artefacto de la corrida estándar de recuperación. El extracto de decisiones por ID se versiona por separado de los textos para mantener verificable la procedencia. Los notebooks originales y sus resultados de octubre siguen en sus rutas históricas.
