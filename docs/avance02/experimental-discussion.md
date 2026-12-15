# Discusión experimental

## Corpus y representación

Se recuperaron 194 decisiones de 269 PR. Las familias del piloto contienen F1=45, F2=74, F3=54, F4=12, F5=9. F1 queda subrepresentada frente al corpus agregado y los resultados describen un subconjunto seleccionado por discusión. Se verificaron 119 repositorios en el piloto. La comparación es retrospectiva con el título y la descripción exportados. La versión disponible antes del cierre queda fuera del alcance temporal del piloto.

En 269 PR, cuatro componentes conservan 6.68% de varianza y un Spearman de 0.532 entre similitudes coseno. Con 64 componentes suben a 45.59% y 0.852. En tres folds agrupados del desarrollo real, logística ponderada obtuvo Macro-F1 0.138 con cuatro dimensiones, 0.217 con 64 y 0.179 con TF-IDF completo. El resultado favorece 64 frente a cuatro en este protocolo. Cuatro sigue siendo un presupuesto de codificación de dos rotaciones en cada qubit, con un compromiso medible en geometría y en validación. La varianza explicada y la señal discriminativa se miden por separado. [representation.csv](../../results/reduction_standard_20261215T031018Z_53844237/representation.csv), [pilot_cv_logistic.csv](../../results/reduction_standard_20261215T031018Z_53844237/pilot_cv_logistic.csv).

## Desempeño predictivo

Resultados estándar con ponderación a 60 épocas para las redes, media y desviación estándar sobre cinco semillas. La logística de referencia usa su ajuste determinista sin pesos. La mayoritaria se estima con el conjunto de ajuste.

| Modelo | Macro-F1 sintético | Accuracy sintética | Macro-F1 piloto real | Accuracy piloto real |
|---|---:|---:|---:|---:|
| ANN-2 | 0.5486 ± 0.1161 | 0.7296 ± 0.0770 | 0.1324 ± 0.0501 | 0.1688 ± 0.0474 |
| ANN-32d | 0.8669 ± 0.0349 | 0.9222 ± 0.0155 | 0.1630 ± 0.0445 | 0.3063 ± 0.0809 |
| ANN-8 | 0.7072 ± 0.0585 | 0.8593 ± 0.0101 | 0.1672 ± 0.0482 | 0.2938 ± 0.0685 |
| Logística | 0.6220 | 0.8519 | 0.2638 | 0.4375 |
| Mayoritaria | 0.1081 | 0.3704 | 0.1156 | 0.4062 |
| QNN-A | 0.3578 ± 0.0917 | 0.4704 ± 0.1131 | 0.0790 ± 0.0296 | 0.1313 ± 0.0677 |
| QNN-B | 0.3573 ± 0.0897 | 0.4815 ± 0.0989 | 0.0829 ± 0.0497 | 0.1187 ± 0.0513 |
| QNN-C | 0.3885 ± 0.0475 | 0.4926 ± 0.0985 | 0.1381 ± 0.0500 | 0.2125 ± 0.0677 |
| QNN-D | 0.4193 ± 0.0226 | 0.5148 ± 0.0401 | 0.1263 ± 0.0741 | 0.1750 ± 0.0753 |

El mayor Macro-F1 medio en sintético fue de **ANN-32d**. En el piloto real fue de **Logística**. Las comparaciones sobre un único test fijo permiten evaluar variación de inicialización y orden de lotes. La incertidumbre por muestreo de nuevos repositorios requiere repetir particiones o recoger más etiquetas. La selección de QNN-D usó una partición agrupada de validación. Como comprobación complementaria, tres folds agrupados del desarrollo real, con 30 épocas y semilla 42, dieron Macro-F1 de 0,148 ± 0,059 para ANN-8, 0,151 ± 0,100 para QNN-B y 0,131 ± 0,008 para QNN-D. Estas cifras confirman que el ranking depende del protocolo. [Métricas por fold](../../results/pilot_cv_standard_20261215T032847Z_fe790e7e/metrics.csv). [metrics.csv](../../results/comparison_standard_20261215T031343Z_903b3ce8/metrics.csv), [metrics.csv](../../results/real_pilot_standard_20261215T031454Z_e1dd0ef5/metrics.csv).

## Circuito, mediciones y ruido

Propagar las observaciones hacia atrás por CX transforma ZI en ZZ, IZ en IZ y ZZ en ZI. Los tres operadores son diagonales y conmutan con las dos RZ finales. Las pruebas sobre A y B dieron un error absoluto máximo de 3.58e-07 para tolerancia 2.0e-06. El circuito pasa de 15 a 13 compuertas y de ocho a seis parámetros cuánticos declarados. En C los seis restantes siguieron activos en el muestreo de gradientes. QNN-D se eligió por validación sintética en la ablación. Las medias test de A, B, C y D fueron A=0.322, B=0.315, C=0.345, D=0.392. Eliminar CX cambia la arquitectura y sus predicciones. La comparación de tres semillas deja indeterminado un efecto general del entrelazamiento. Las variantes entrenadas independientemente pueden diferir en pesos activos, por lo que ruido y redundancia se interpretan por separado. [equivalence.json](../../results/ablation_standard_20261215T031032Z_b9b6848f/equivalence.json), [metrics.csv](../../results/ablation_standard_20261215T031032Z_b9b6848f/metrics.csv).

Con D congelada, 512 shots fue el mínimo aceptado con concordancia media 96.85%, diferencia absoluta media de Macro-F1 0.0112 y MAE de observables 0.0290. Esto equivale a 27.648 shots para los 54 casos frente a 110.592 con 2.048. El perfil usa la simulación ideal congelada como referencia. [metrics.csv](../../results/shots_standard_20261215T031055Z_6e94161e/metrics.csv).

| Variante | Concordancia sin ruido | Concordancia a 5% CX y lectura | MAE a 5% |
|---|---:|---:|---:|
| A | 95.56% | 88.15% | 0.0973 |
| B | 98.15% | 90.74% | 0.0984 |
| C | 97.04% | 94.81% | 0.0603 |
| D | 97.41% | 85.93% | 0.1174 |

C carece de CX y, por diseño, el canal despolarizante configurado para CX no se aplica a esa variante. La comparación de A y B no aísla ruido en RZ porque el modelo solo añade error de compuerta a CX. Los canales representan un modelo artificial; la calibración del equipo físico queda pendiente. [metrics.csv](../../results/noise_standard_20261215T031119Z_6dd81918/metrics.csv).

## Recursos y viabilidad

Con cuatro entradas y seis épocas, el tiempo de entrenamiento en simulación exacta fue 0.125 s a dos qubits y 0.249 s a ocho. El RSS fue 503.3 y 509.5 MiB, respectivamente. El proceso incluye bibliotecas y otros buffers. El diseño cambia de B a una cadena escalable después de dos qubits. Esta prueba corta usa una semilla y estima costo de entrenamiento para esas configuraciones. La observación de 26 qubits corresponde a simulación CPU de circuitos y no a entrenamiento. [metrics.csv](../../results/scale_standard_20261215T031047Z_8d08b073/metrics.csv).

El método de gradiente de la ampliación es autodiferenciación reversa de PyTorch sobre el statevector exacto. El contador registra estados por muestra durante forward de ajuste y validación. El backward usa esas operaciones diferenciables. El entrenamiento genera cero jobs de backend y cero shots. Las mediciones de Aer sí registran circuitos asignados, jobs, shots y tiempos separados. La duración y la facturación de QPU permanecen sin medir. [resources.csv](../../results/costs_standard_20261215T031600Z_72c58cea/resources.csv), [platforms.csv](../../results/hardware_standard_20261215T031605Z_4769250d/platforms.csv).

La QNN es viable como experimento local de simulación y como candidato a una prueba de una muestra. La referencia logística obtuvo el mayor Macro-F1 del piloto y la ventaja cuántica queda sin evidencia. Para el primer ensayo físico se preparó B, que conserva las dos mediciones marginales y elimina las RZ redundantes. D requiere además acceso a correlación conjunta. La [matriz de plataformas](hardware-protocol.md) registra los bloqueos.

### Contabilidad histórica y escenario monetario

La corrida histórica usó `EstimatorQNN` 0.9.1 con el gradiente predeterminado `ParamShiftEstimatorGradient`, cuatro entradas diferenciadas y ocho pesos. Cada rotación contiene un parámetro distinto. El código de la versión instalada construye dos desplazamientos por rotación, muestra y observable, con dos observables solicitados por separado. Para el batch histórico de 215 casos esto da 10.320 solicitudes escalares desplazadas por actualización y 430 valores exactos de forward. Son solicitudes lógicas calculadas a partir del código. La corrida histórica no registró el número de simulaciones internas de la primitiva ni de reutilizaciones de estado. [EstimatorQNN 0.9.1](https://github.com/qiskit-community/qiskit-machine-learning/blob/0.9.1/qiskit_machine_learning/neural_networks/estimator_qnn.py).

En la comparación sintética estándar y ponderada, a 60 épocas, ANN-8 promedió 0,622 s de entrenamiento y QNN-D 1,043 s. En QNN-D los forwards de entrenamiento insumieron 0,175 s y los backwards 0,208 s. El tiempo total por época también incluye validación y métricas. Los tiempos históricos usaron seis épocas, otro preprocesamiento, otro batch y otro método de gradiente. Las diferencias entre tiempos históricos y nuevos combinan estos cambios. Los tamaños de disco corresponden a checkpoints con estado de optimizador.

El escenario teórico de Braket aplica 0,30 USD por tarea y 0,000425 USD por shot del ejemplo oficial de Rigetti Cepheus, suponiendo una tarea por muestra y 54 muestras. Resultan **27,95 USD a 512 shots** y **63,20 USD a 2.048 shots**. No hubo ejecución facturada. El costo de CPU/GPU en nube depende de la instancia y el tiempo facturable. El costo energético local requiere potencia y tarifa verificadas. [Tarifas de Amazon Braket](https://aws.amazon.com/braket/pricing/), [escenario guardado](../../results/costs_standard_20261215T031600Z_72c58cea/qpu_inference_scenario.csv).

### Presupuesto extendido

Con siete semillas, ponderación y 120 épocas, ANN-32d obtuvo Macro-F1 medio de 0,891 ± 0,036 en sintético y 0,166 ± 0,044 en el piloto real. QNN-D obtuvo 0,430 ± 0,028 y 0,139 ± 0,058, respectivamente. La logística conservó 0,264 en el piloto. Las corridas extendidas reutilizan el test fijo de cada corpus para comparar presupuestos definidos de antemano. [Sintético extendido](../../results/comparison_extended_20261215T031627Z_f13c2a22/metrics.csv), [piloto extendido](../../results/real_pilot_extended_20261215T031936Z_60f15c83/metrics.csv).
