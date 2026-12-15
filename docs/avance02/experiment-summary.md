# Resumen experimental del Avance 02

La hipótesis de trabajo fue que una QNN de dos qubits podría entrenarse con cuatro entradas y competir con referencias clásicas bajo un protocolo compartido. El resumen registra las corridas estándar. El conjunto real es un piloto de decisiones documentadas y el benchmark de qubits usa una carga histórica distinta.

- **dataset** · Recuperar códigos finales según las resoluciones. Se validaron 194 IDs, URLs y códigos. Se excluyeron los otros 75 del entrenamiento. [03_dataset_real_y_etiquetas](../../notebooks/03_dataset_real_y_etiquetas.ipynb), [quality.json](../../results/dataset_standard_20261215T031015Z_e382f6d0/quality.json).
- **reduction** · Medir diferencias en geometría y utilidad predictiva. Se analizan título y descripción, y el agregado de patches por separado. La logística ponderada utiliza CV agrupada en desarrollo. [04_reduccion_dimensional](../../notebooks/04_reduccion_dimensional.ipynb), [representation.csv](../../results/reduction_standard_20261215T031018Z_53844237/representation.csv).
- **xor** · Verificar forward, gradiente y actualización. Las dos redes aprenden las cuatro combinaciones de entrenamiento. [05_ann_qnn_hello_world](../../notebooks/05_ann_qnn_hello_world.ipynb), [metrics.json](../../results/xor_standard_20261215T031025Z_acf3aff7/metrics.json).
- **ablation** · Identificar rotaciones redundantes y comparar el aporte de CX y ZZ. Se usan tres semillas y treinta épocas. [06_optimizacion_circuito](../../notebooks/06_optimizacion_circuito.ipynb), [equivalence.json](../../results/ablation_standard_20261215T031032Z_b9b6848f/equivalence.json).
- **scale** · Medir el costo de entrenar una QNN al aumentar qubits y características. Prueba corta de seis épocas con una semilla. [07_escalabilidad_qnn](../../notebooks/07_escalabilidad_qnn.ipynb), [metrics.csv](../../results/scale_standard_20261215T031047Z_8d08b073/metrics.csv).
- **shots** · Medir cuántas lecturas mantienen estables las predicciones de D congelada. Se usan ocho niveles y diez semillas de lectura. [08_analisis_shots](../../notebooks/08_analisis_shots.ipynb), [metrics.csv](../../results/shots_standard_20261215T031055Z_6e94161e/metrics.csv).
- **noise** · Medir sensibilidad a errores independientes en CX y lectura, y a su combinación. Se usan seis niveles y cinco repeticiones con 2.048 shots. [09_simulacion_ruido](../../notebooks/09_simulacion_ruido.ipynb), [metrics.csv](../../results/noise_standard_20261215T031119Z_6dd81918/metrics.csv).
- **comparison** · Comparar siete redes y dos referencias con los mismos IDs, preprocesamiento compartido a cuatro dimensiones y cinco semillas. La ANN de 32 dimensiones mide el efecto de ampliar la representación. [10_comparacion_ann_qnn](../../notebooks/10_comparacion_ann_qnn.ipynb), [metrics.csv](../../results/comparison_standard_20261215T031343Z_903b3ce8/metrics.csv).
- **real_pilot** · Repetir el diseño en los PR con resolución pública y agrupar por repositorio. El test y el desarrollo quedan disjuntos por grupo. [10_comparacion_ann_qnn](../../notebooks/10_comparacion_ann_qnn.ipynb), [metrics.csv](../../results/real_pilot_standard_20261215T031454Z_e1dd0ef5/metrics.csv).
- **costs** · Caracterizar recursos locales y un escenario de facturación por tarea y shots. Las tarifas y el consumo de energía local quedan como entradas configurables. [11_costos_y_recursos](../../notebooks/11_costos_y_recursos.ipynb), [resources.csv](../../results/costs_standard_20261215T031600Z_72c58cea/resources.csv).
- **hardware** · Exportar y verificar una muestra en Aer. La verificación física y las integraciones remotas quedan pendientes. [12_ejecucion_hardware](../../notebooks/12_ejecucion_hardware.ipynb), [platforms.csv](../../results/hardware_standard_20261215T031605Z_4769250d/platforms.csv).

Las pruebas de simulación local quedaron completas. La recuperación de etiquetas permanece parcial para el corpus de 269 casos. La ejecución remota y física permanece bloqueada por acceso y calibración. El índice registra HEAD observado durante cada corrida. Las primeras corridas se iniciaron antes de terminar de registrar todos los módulos, por lo que el HEAD por sí solo no identifica el código en el árbol de trabajo.

## Límites de verificación

| Alcance | Estado | Motivo |
|---|---|---|
| Pipeline local y notebooks 03–12 | COMPLETADO | Smoke y standard con resultados por corrida. |
| Consenso de los 269 PR y piloto de acuerdos iniciales | PARCIAL | La matriz pública permite verificar 194 resoluciones. Faltan 75 filas finales y los IDs de los 40 acuerdos. |
| Predicción anterior al cierre | NO EJECUTADO | El caso de uso medido es retrospectivo. |
| SpinQit, SpinQ, QRydDemo, IQM e IBM Quantum | BLOQUEADO para verificación | Faltan acceso a plataforma o SDK validado, modelo y calibración del equipo, o credenciales autorizadas. |
| Estimación de energía local e instancia de nube | PARCIAL | Recursos locales medidos y escenarios configurables. Faltan potencia, proveedor e instancia elegida para estimar facturación. |
| Comparación a 26 qubits en entrenamiento | NO EJECUTADO | Se conserva el benchmark anterior de capacidad sin repetirlo. El entrenamiento medido llega a ocho qubits. |

Los checkpoints congelados para reproducir las inferencias se versionan. Los otros checkpoints permanecen en sus corridas locales. Los resultados de smoke también permanecen locales, incluida la primera prueba que reveló que 32 componentes excedían el rango de la muestra sintética pequeña.

## Hallazgos para incorporar al informe

- En XOR, ANN y QNN llegaron a 4/4 aciertos. La pérdida final fue 0,00254 y 0,02400, respectivamente. El cambio máximo de un peso cuántico fue 1,2745 radianes. [Resultados y pérdidas](../../results/xor_standard_20261215T031025Z_acf3aff7/metrics.json).
- En el piloto real, la logística alcanzó Macro-F1 de 0,264 y accuracy de 43,75 %. Con cuatro componentes, ANN-8 promedió 0,167 de Macro-F1. QNN-D, elegida por validación, promedió 0,126. [Comparación por semilla](../../results/real_pilot_standard_20261215T031454Z_e1dd0ef5/metrics.csv).
- El circuito base requiere dos qubits y cuatro ángulos. Retirar las RZ redundantes elimina dos compuertas con error ideal de 3,58 × 10⁻⁷ en la prueba. [Equivalencia](../../results/ablation_standard_20261215T031032Z_b9b6848f/equivalence.json).
- Con 512 shots se redujeron 75 % las lecturas respecto del presupuesto histórico y la concordancia media fue 96,85 %. Con ruido combinado artificial de 5 %, QNN-D bajó a 85,93 % de concordancia. [Shots](../../results/shots_standard_20261215T031055Z_6e94161e/metrics.csv), [ruido](../../results/noise_standard_20261215T031119Z_6dd81918/metrics.csv).
- El entrenamiento exacto corto de 2 a 8 qubits tardó entre 0,125 y 0,249 s con cuatro entradas. La serie usa layouts distintos entre dos y más qubits. [Escalabilidad](../../results/scale_standard_20261215T031047Z_8d08b073/metrics.csv).

El perfil extended se ejecutó para las comparaciones ANN–QNN sintética y real con siete semillas y hasta 120 épocas. La validación cruzada adicional sobre tres folds agrupados de desarrollo real terminó en smoke y standard. La tabla de [presupuesto extendido](experimental-discussion.md#presupuesto-extendido) y el índice identifican los archivos correspondientes.

La verificación final obtuvo **25 pruebas aprobadas** y `pip check` sin dependencias rotas. Los doce notebooks cumplen el formato y sus celdas tienen salidas sin errores. Se verificaron los enlaces del índice, los archivos PDF usados por LaTeX y la separación de IDs y repositorios, incluido el test fijo excluido de los folds. Los fragmentos LaTeX quedan verificados por rutas. El entorno carece de un compilador TeX.
