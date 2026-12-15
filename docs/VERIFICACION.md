# Verificación de los notebooks

Verificados el 4 de octubre de 2026, con ejecución completa y sin celdas de error. Los timestamps de las corridas se guardan en UTC.

- 13 pruebas automatizadas pasaron (`python -m pytest -q`).
- Ambos archivos cumplen el formato de notebook y todas las celdas de código se analizaron sintácticamente.
- `pip check` no detectó dependencias incompatibles.
- Qiskit 2.5.2, Aer 0.17.2, Qiskit Machine Learning 0.9.1, PyTorch 2.14.1+cpu para CPU.

## Notebook 01

Corrida: [resultados_parciales_20261004T190335Z_82b81540](../results/resultados_parciales_20261004T190335Z_82b81540/metadata.json).

Se verificaron los 269 PRs originales, las 19 categorías y las frecuencias finales por familia del codebook. El entrenamiento usó **datos sintéticos** porque no se dispone del consenso por PR. El split fue 215/54, con cuatro entradas compartidas y seis épocas por modelo. Se ejecutaron ANN, QNN, gradientes y 54 inferencias con 2048 shots por caso. Los parámetros cuánticos `theta[5]` y `theta[7]` tienen gradiente cero con las lecturas ZI/IZ del diseño original.

Las métricas son de demostración; no son resultados predictivos sobre los PRs reales. La validación cruzada opcional no se ejecutó y los backends físicos/remotos no se probaron.

## Notebook 02

Corrida: [capacidad_qubits_20261004T190439Z_e4da3d9c](../results/capacidad_qubits_20261004T190439Z_e4da3d9c/summary.json).

El dispositivo visible al kernel tiene 16 CPU lógicas y 38.52 GiB de RAM total. Se midió `statevector` CPU en precisión doble, tres capas de RY/RZ y CX, 256 shots, cuatro hilos y dos repeticiones por tamaño. El presupuesto del proceso fue 4096 MiB, con límite de 60 segundos por intento.

**Se completaron al menos 26 qubits.** Las dos simulaciones del mayor tamaño duraron 19.07 y 18.27 segundos; el mayor pico RSS observado fue 1118.32 MiB (1.09 GiB). El tamaño siguiente, 27 qubits, se omitió porque `2 × memoria del estado + 256 MiB` supera el presupuesto de 4 GiB. No se ejecutó y no representa un fallo medido del equipo.

La capacidad observada aplica a este método, circuito y presupuesto. No determina qubits físicos, el máximo absoluto del equipo ni la viabilidad de entrenar una QNN de ese tamaño. Las mediciones detalladas están en [measurements.csv](../results/capacidad_qubits_20261004T190439Z_e4da3d9c/measurements.csv).
