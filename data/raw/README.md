# Datos originales

`ci_cd_pr_filtered.csv` contiene 269 PRs cerrados sin merge y con un archivo CI/CD modificado. `codebook.csv` contiene 19 categorías y sus frecuencias finales agregadas. Ambos archivos son copias exactas del proyecto MSR local, con procedencia y hashes en `provenance.json`.

`etiquetas_finales_plantilla.csv` contiene los IDs originales y una columna `label` vacía. Completa únicamente las etiquetas de consenso y guarda el resultado como `etiquetas_finales.csv`; se aceptan C01–C19 o F1–F5. No deduzcas etiquetas por fila a partir de los conteos agregados.

Las familias son F1 CI/CD y validación automática; F2 riesgo, gobernanza y operación; F3 revisión, integración y evolución; F4 adecuación técnica y alcance; F5 cierre sin causa verificable o experimental. El mapeo completo de categorías está en `src/qml_pr/data.py`.
