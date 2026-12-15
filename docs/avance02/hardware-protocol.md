# Prueba local y portabilidad

El notebook 12 genera OpenQASM 2 y 3 con ángulos asignados para una muestra. Conserva el orden lógico en un único registro de dos bits y ejecuta inferencia en Aer. Comparar por separado preparación del circuito, compilación nativa, adquisición y conversión al vector de observables.

| Plataforma | Procedimiento de una muestra | Bloqueo de verificación |
|---|---|---|
| Aer | Ejecutar notebook 12. Verificar el archivo `local_probe.json`. | Ejecución física fuera de alcance. |
| SpinQit / SpinQ | Confirmar modelo, versión del SDK y acceso NMR local. Cargar QASM 2 si la versión del compilador lo admite, o construir RY/RZ/CX mediante SDK. Probar estados 00, X en q0, X en q1 y 11 antes de pasar las probabilidades calibradas a `spinq_probabilities`. | Unidad SpinQ y permisos de acceso sin verificar. |
| QRydDemo | Crear el programa equivalente en qoqo, mapear RY/RZ y CX a operaciones admitidas en la topología elegida y mapear el registro de salida a orden Qiskit. | Endpoint y acceso al emulador REST. |
| IQM | Obtener el backend del `IQMProvider` con endpoint autorizado, pasar el circuito de una muestra a `bound_probe` e inspeccionar layout y operaciones antes de cualquier envío. | Endpoint e identidad de dispositivo. |
| IBM Quantum | Obtener el backend autorizado, transpilar a ISA con `bound_probe` y mantener el nombre del registro mostrado por el circuito ISA. SamplerV2 devuelve el registro como BitArray. Convertir mediante `get_counts` con el orden verificado. | Backend y plan de acceso. |

Para SpinQit, la documentación de resultados distingue probabilidades del muestreo simulado y ubica q0 en el primer carácter. La conversión implementada invierte ese orden para ZI/IZ/ZZ. Si la unidad universitaria entrega solo magnetizaciones marginales calibradas, ZI e IZ se pueden recuperar si se conoce la asignación de cada canal. ZZ requiere probabilidades conjuntas o un protocolo adicional validado para la correlación. La prueba de estados conocidos permite comprobar signo y orden. [Resultados de SpinQit](https://doc.spinq.com/doc/spinqit/programming/result/result.html), [backend NMR en SpinQit](https://github.com/SpinQTech/SpinQit/blob/main/doc/GettingStarted.md).

QRydDemo anuncia acceso REST a un emulador. IQM e IBM requieren el target ISA y mapeo de registro del dispositivo elegido. [QRydDemo WebAPI](https://hqsquantumsimulations.github.io/qoqo_qryd/webapi.html), [Qiskit on IQM](https://docs.iqm.tech/iqm-client/user_guide_qiskit.html), [IBM SamplerV2](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/get-started-with-sampler).
