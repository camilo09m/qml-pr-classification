# Auditoría experimental inicial

14 de diciembre de 2026. Rama `main`, HEAD inicial `ed69f62`, sin cambios de usuario en el árbol de trabajo. El README activo solo contenía el nombre del proyecto. Los notebooks, módulos, configuraciones, pruebas y documentación original no estaban en el árbol activo. Se recuperó su ubicación inspeccionando el reflog: el objeto `8d156b571fa027f463a0e6be417df5ac63c8d9d2` contiene la implementación original. Restaurar sus archivos por ruta preservará los commits y los resultados de main.

## Evidencia inicial

| Evidencia | Verificación |
|---|---|
| Notebook 01, 19 celdas | Outputs inspeccionados directamente en el objeto Git. Identifica la corrida `resultados_parciales_20261004T191011Z_c1ae5bce`, seis épocas, split 215/54, cinco clases sintéticas y varianza SVD-4 0,0687849403. |
| ANN | Macro-F1 0,178533; accuracy 0,203704; entrenamiento 0,007288 s. |
| QNN | Macro-F1 0,286905; accuracy 0,462963; entrenamiento 62,269565 s. Dos qubits, cuatro entradas, 15 compuertas, ocho parámetros cuánticos (23 totales), dos observables. Gradiente observado cero en theta[5] y theta[7]. |
| Inferencia Aer | 54 circuitos a 2.048 shots, 110.592 shots, cero cambios de predicción y MAE observable 0,015205. |
| Otra corrida histórica | `190335Z_82b81540`, mismas métricas, tiempos ANN 0,005399 s y QNN 59,288373 s. Ambas cuentan con pesos, preprocesador, split, predicciones e historiales. |
| Notebook 02, 13 celdas | Dos simulaciones statevector CPU de 26 qubits, 19,066 y 18,268 s. Con 4 GiB de presupuesto se omitieron 27 qubits por estimación. El benchmark mide simulación de una carga concreta. |
| Entorno disponible | `../.venv/bin/python` 3.10.12, Torch 2.14.1+cpu, Qiskit 2.5.2, Aer 0.17.2, QML 0.9.1, sklearn 1.7.2, NumPy 2.2.6 y pandas 2.3.3. |

### Datos, riesgos y reutilización

El clon local del estudio original (`8c3ad50`) contiene 269 textos, 19 códigos, dos planillas de codificación inicial y 194 filas de discusión. El README reporta 40 acuerdos iniciales en su resumen de resolución. Las frecuencias agregadas y la ausencia de un desacuerdo registrado son insuficientes para identificar etiquetas finales. Se requiere cruzar IDs y examinar el alcance de ambos registros.

Los módulos históricos reutilizables son `data` (lectura, validación, TF-IDF y SVD), `models` (ANN y circuito original), `training` (métricas, muestreo y CV), `common` (metadatos) y `benchmark` (límites de procesos). Tras recuperarlos se pueden probar el pipeline sintético y un benchmark corto. Los artefactos existentes permiten estudiar inferencia congelada. La CV original quedó sin ejecutar y no hay evidencia de hardware físico. Las métricas de una semilla y textos generados con vocabulario dependiente de la clase solo miden factibilidad. La comparación posterior requiere validación independiente, control del desbalance y preprocesamiento ajustado en entrenamiento. Los textos exportados pueden incorporar ediciones posteriores, por lo que el análisis será retrospectivo.

### Plan y estado de partida

| Experimento | Estado inicial |
|---|---|
| Recuperación de etiquetas y representación real | Textos disponibles. Consenso individual pendiente de verificación. |
| XOR, ablación y entrenamiento ANN–QNN | Nuevos. Verificar redundancia estructural y usar mismos casos, representación y presupuesto. |
| Escalabilidad | Nuevo para entrenamiento. Reutilizar la evidencia de capacidad de 26 qubits. |
| Shots y ruido | Shots histórico ejecutado en un punto. Nuevas curvas con checkpoints congelados. |
| Recursos y plataformas | Costos sin medir y hardware sin verificar. Preparar exportación local y registrar bloqueos. |
| Avance 02 | Pendiente de resultados trazables. |

### Higiene Git

Se registraron diez archivos `.pyc` rastreados: siete en `src/qml_pr/__pycache__` (init, benchmark, benchmark_worker, common, data, models y training) y tres en `tests/__pycache__` (conftest, test_benchmark y test_protocol). No se observaron otros temporales rastreados. La limpieza se realizará en un commit independiente. Los notebooks originales y resultados de octubre se conservan.

## Continuación y ubicación de la evidencia

El primer commit documentó el estado verificado. El commit `6e1b538` retiró los diez archivos de bytecode del índice con `git rm --cached`. El commit `47f9fb5` recuperó ambos notebooks históricos byte por byte, los módulos y los insumos originales. La verificación final de esa recuperación pasó las 13 pruebas históricas. Los artefactos previamente versionados de octubre se conservaron intactos.

La recuperación amplió la evidencia a 194 adjudicaciones explícitas de la matriz pública. Sus limitaciones y la implementación están documentadas en [data/raw/README.md](../data/raw/README.md). El [resumen del Avance 02](avance02/experiment-summary.md) y [su índice](avance02/evidence-index.csv) registran el estado posterior de cada fase y los resultados que la sustentan.
