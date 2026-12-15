# Datos originales

`ci_cd_pr_filtered.csv` contiene 269 PRs cerrados sin merge y con un archivo CI/CD modificado. `codebook.csv` contiene 19 categorías y sus frecuencias finales agregadas. Ambos archivos son copias exactas del proyecto MSR local, con procedencia y hashes en `provenance.json`.

`etiquetas_finales_plantilla.csv` contiene los IDs originales y una columna `label` vacía. Completa únicamente las etiquetas de consenso y guarda el resultado como `etiquetas_finales.csv`; se aceptan C01–C19 o F1–F5. No deduzcas etiquetas por fila a partir de los conteos agregados.

Las familias son F1 CI/CD y validación automática; F2 riesgo, gobernanza y operación; F3 revisión, integración y evolución; F4 adecuación técnica y alcance; F5 cierre sin causa verificable o experimental. El mapeo completo de categorías está en `src/qml_pr/data.py`.

## Piloto con decisiones documentadas

`pr_consensus_documented.csv` conserva exclusivamente ID, código normalizado y columna elegida de los dos codificadores. El notebook 03 recompone las 194 filas a partir del registro de discusión si el clon original está disponible en `QML_STUDY_ROOT`. Si no, usa este extracto auditable y verifica IDs, código y frecuencias. Las 174 decisiones con Camilo y 20 con Gonzalo se leen de la columna de resolución. El informe original resume 229 discusiones resueltas y 40 acuerdos. La matriz disponible publica 194 adjudicaciones y no identifica los 40 acuerdos. Por ello no se asignan clases a los otros 75 PR.

Los títulos y descripciones del piloto se unen con el corpus local por ID. Los campos de resolución se excluyen del conjunto de predictores. [Matriz de discusión en el commit de origen](https://github.com/camilo09m/msr-cicd-study/blob/8c3ad5052edb47cfa04878b48f0c2e18bf18e1a9/data/discusion_pr.csv), [codebook de origen](https://github.com/camilo09m/msr-cicd-study/blob/8c3ad5052edb47cfa04878b48f0c2e18bf18e1a9/data/codebook.csv).
