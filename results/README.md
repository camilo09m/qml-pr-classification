# Resultados por corrida

`resultados_parciales_<UTC>_<id>/` guarda métricas, predicciones, historial de pérdidas, circuito y figuras. `metadata.json` indica si se usaron datos reales o sintéticos, configuración, hashes, versiones y ubicaciones de modelos y representaciones.

`capacidad_qubits_<UTC>_<id>/` guarda `measurements.csv` por intento, `aggregate.csv` para tamaños completos, `summary.json`, metadatos y gráficos. `status` diferencia ejecución completada, timeout, límite de RAM, error y omisión por estimación de memoria. El resumen exige todas las repeticiones configuradas.

Los resultados demo y de validación son evidencia de funcionamiento y factibilidad local, no resultados predictivos del estudio real. Cada corrida es independiente; guarda la carpeta elegida junto con su modelo y datos procesados.
