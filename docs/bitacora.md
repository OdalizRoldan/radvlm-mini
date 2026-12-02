# Bitácora

Una entrada por día. Anotar lo que salió mal y cómo se resolvió: es lo más valioso para una entrevista.

## Plantilla

```
## Día N, AAAA-MM-DD
**Qué hice:**
**Números:** (tiempo, costo, GPUs, throughput tokens/s, memoria por GPU, métricas)
**Qué falló y cómo lo resolví:**
**Qué aprendí:**
**Mañana:**
```

---

## Día 0, 2026-11-30
**Qué hice:** Estructura del proyecto, plan de la semana, scripts iniciales de datos, DICOM, evaluación, SFT y GRPO.
**Decisiones:** ver `decisiones.md`.
**Mañana:** correr `prepare_data.py` y la demo de DICOM, crear repo y proyecto en W&B.

## Día 1, 2026-11-30
**Qué hice:** entorno local (`.venv`, Python 3.13, datasets 5.2, pydicom 3.0), demo de DICOM, descarga y unificación de los tres datasets, repo en GitHub.

**Números:**
| Fuente | train | val | test |
|---|---|---|---|
| VQA-RAD | 1609 | 184 | 451 |
| SLAKE (en) | 4919 | 1053 | 1061 |
| Open-i (informes) | 2934 | 366 | 366 |

- VQA: 3972 preguntas cerradas y 5305 abiertas. Modalidades: X-Ray 5788, CT 3321, MRI 1590, sin etiqueta 2244 (VQA-RAD no trae modalidad).
- Open-i: 3666 de 3851 estudios tienen imagen frontal y texto de informe.

**Qué falló y cómo lo resolví:**
- Las imágenes de Open-i ocupaban **7,3 GB** en resolución original. Las redimensioné a 1024 px de lado máximo (`MAX_SIDE` en `prepare_data.py`): bajaron a **1,8 GB**, y así la subida al servidor con GPU es mucho más liviana.
- **Anonimización en Open-i:** 1342 de 2934 informes de train tienen el token `XXXX` donde se borraron datos ("The heart and pulmonary XXXX are normal"). Si no se trata, el modelo aprende a escribir XXXX. Pendiente para el Día 2: decidir si reemplazarlo o filtrar esas oraciones.
- **Fuga de datos en VQA-RAD:** 52 de 451 pares (pregunta, respuesta) del test también están en train. Es un problema conocido del dataset. Mantengo el split oficial para comparar con papers, pero reporto aparte la accuracy sin esos 52.
- Windows no soporta symlinks en la caché de Hugging Face sin modo desarrollador: solo es una advertencia, ocupa más disco.

**Qué aprendí:**
- Un DICOM no es una imagen: hay que pasar a unidades Hounsfield y elegir ventana. La misma rebanada de CT con ventana de pulmón muestra vasos que con ventana de tejido blando no se ven.

**Mañana:** evaluar el modelo base en una GPU (Día 2).

## Día 2, 2026-11-30 (parte 1: local)
**Qué hice:**
- Limpieza de `XXXX` en Open-i: elimino las oraciones con el token (11% de las oraciones) y recupero el único caso inequívoco, `x-XXXX` como `x-ray`. El texto original queda en `answer_raw`. Se descartó 1 informe de test que quedó vacío (365 en test).
- Prueba de punta a punta del pipeline de evaluación en la GPU local (GTX 1650, 4 GB, fp16) con `SmolVLM-256M-Instruct`, 40 preguntas de test y 8 informes.

**Números (prueba de humo, no son la línea base):**
| | sin límite de imagen | con límite de imagen |
|---|---|---|
| Tiempo, 40 preguntas | 545 s | 34 s |
| Ejemplos por segundo | 0,07 | 1,19 |

- SmolVLM-256M: 40% en preguntas cerradas (25), por debajo del azar. Informes: ROUGE-L 0,08 y F1 de hallazgos 0. Ejemplo de informe generado: "The X-ray shows a relatively healthy chest with no signs of any abnormalities." Genérico, sin estructura FINDINGS/IMPRESSION.
- Taxonomía: 26 errores de 40; 13 son sí/no invertido, casi siempre respondiendo "no" cuando era "sí".

**Qué falló y cómo lo resolví:**
- **Evaluación 16 veces más lenta de lo esperado.** SmolVLM divide cada imagen de 1024 px en hasta 17 recortes; con batch 8 la VRAM se llenó (3,9/4 GB) y Windows desbordó a memoria compartida. Solución: `image_budget()` en `evaluate.py` (una sola vista en SmolVLM, `max_pixels` en Qwen, por defecto unos 512 tokens visuales por imagen). Lección: **el costo de un VLM lo dominan los tokens visuales**, no los parámetros.
- La GTX 1650 no tiene bf16 eficiente: agregué `--dtype float16`.

**Qué aprendí:**
- Un modelo chico sin entrenar tiene un sesgo fuerte hacia "no" y hacia informes "normales". En radiología ese sesgo es peligroso: produce falsos negativos.

**Siguiente:** línea base real con Qwen2.5-VL-3B en GPU rentada.

## Día 2, 2026-11-30 (parte 2: línea base en GPU)
**Qué hice:** renté 1 L40S (46 GB) en Higgsfield, cloné el repo en `/workspace` (disco persistente), instalé dependencias, preparé los datos desde cero con `prepare_data.py` y evalué `Qwen2.5-VL-3B-Instruct` sin entrenar en todo el test de VQA y de informes. Taxonomía de fallas sobre las predicciones.

**Números:**
| | valor |
|---|---|
| Tiempo de máquina | 31 min, **37 créditos** (71 créditos/h) |
| VQA, 1512 preguntas | 146 s, 10,3 ejemplos/s, batch 32, ~15 GB de VRAM |
| Informes, 366 | 106 s, 3,5 informes/s |
| VQA cerradas | **72,9%** |
| VQA abiertas | 24,1% exacta, 36,8% de recall de tokens |
| VQA sin las 52 filtradas | 44,3% global (vs 45,6% con ellas) |
| Informes | ROUGE-L 0,119, F1 de hallazgos 0,04, **0,84 hallazgos falsos por informe** |

Por fuente: VQA-RAD 48,8%, SLAKE 44,3%. Por modalidad: rayos X 46,8%, CT 43,9%, MRI 41,2%.

**Qué muestran los errores:**
- **Sesgo hacia "sí"** en cerradas: 100 veces dijo "sí" cuando era "no", y 55 al revés. Es el sesgo contrario al de SmolVLM (que decía "no"). Un modelo general tiende a confirmar lo que se le pregunta: "¿hay derrame?" → "sí".
- **Abiertas: el formato castiga.** El modelo responde con frases (4,2 palabras de promedio contra 1,8 de la referencia): "Left side" en vez de "left", "The kidneys are not visible in this image" en vez de "not seen here". La exactitud del 24% subestima lo que sabe; el SFT debería corregir el formato casi gratis, y hay que separar esa mejora de la mejora real.
- **Informes: plantilla inventada.** Escribe 146 palabras contra 33 de la referencia, en markdown con "Patient Name: [Patient Name]", y muchos se cortan a los 256 tokens. Taxonomía: 207 informes con hallazgos inventados (HAL), 111 con omisiones (OMI), 73 con error de lateralidad (LAT). El ROUGE-L bajo es en parte por longitud, pero 0,84 hallazgos falsos por informe es un problema clínico real.

**Qué falló y cómo lo resolví:**
- **flash-attn no compiló** (torch 2.13 + CUDA 13 en la imagen, sin wheel precompilado). Evalué con `--attn sdpa`. Para el Día 3 hay que resolverlo, porque la oferta pide FlashAttention: probar un wheel precompilado que coincida con torch/CUDA o fijar una versión de torch con wheel disponible.
- **La preparación de Open-i en el servidor fue lenta** (unas 200 imágenes por minuto escribiendo en el disco de red). Para no pagar GPU ociosa, preparé solo VQA en `/tmp` en paralelo y corrí esa evaluación mientras Open-i seguía. Lección: en máquinas que se cobran por segundo, paralelizar la preparación de datos con la evaluación.
- **Bucle infinito propio:** el script que esperaba con `pgrep -f prepare_data.py` se encontraba a sí mismo (su propio comando contenía ese texto). Lo cancelé y lancé la evaluación a mano. Lección: esperar por PID (`wait $pid`), no por nombre.
- **Splits de informes distintos a los locales:** en el servidor quedaron 2933/366/366 y localmente 2934/366/365, porque localmente limpié XXXX sobre los jsonl ya divididos y en el servidor la limpieza ocurre antes de dividir. **Los splits canónicos son los que genera `prepare_data.py` desde cero** (los del servidor); hay que regenerar los datos locales antes de comparar.
- Aviso de transformers: pasar `max_pixels` al procesador está deprecado (se elimina en v5.23). Hoy funciona; migrar a `size={"longest_edge": ...}` más adelante.

**Dónde quedaron los archivos:** las predicciones completas y los CSV de revisión están en `/workspace/radvlm-mini/results/base/` del disco persistente de Higgsfield (no en git por tamaño). En el repo están las métricas y las tablas de fallas. Los datos preparados también quedan en `/workspace`, así el Día 3 no repite la descarga.

**Siguiente:** Día 3, SFT completo con FSDP. Antes: resolver flash-attn y decidir el proveedor multi GPU.

## Día 3, 2026-12-01: SFT completo con FSDP
**Qué hice:** fine tuning completo (sin LoRA, 3,75 B parámetros entrenables, incluido el encoder de visión) de Qwen2.5-VL-3B en 2× H100 con FSDP full shard, activation checkpointing, bf16 mixto y FlashAttention 2. Datos: VQA-RAD + SLAKE + Open-i train (9461 ejemplos), 2 épocas, lr 1e-5 coseno, batch efectivo 32. Evalué el checkpoint en el mismo test que la línea base.

**Números:**
| | valor |
|---|---|
| Máquina | 2× H100 80 GB, 50 min, **200 créditos** (240/h) |
| Entrenamiento | 592 pasos, 30 min, 2,9 s/paso, 10,6 ejemplos/s, 44 GB por GPU |
| Pérdida | train 1,88 → 0,48; validación 0,72 → 0,39 (bajó en cada evaluación, sin sobreajuste visible) |
| Checkpoint | 16 GB (FSDP guarda en fp32) |

| VQA test | base | ciega (solo pregunta) | SFT |
|---|---|---|---|
| Global | 45,6% | 47,0% | **63,9%** |
| Cerradas | 72,9% | 61,2% | 72,1% |
| Abiertas (exacta) | 24,1% | 35,9% | **57,4%** |
| SLAKE | 44,3% | 54,1% | **70,0%** |
| VQA-RAD | 48,8% | 30,4% | 49,4% |

La línea "ciega" responde con la respuesta más común en train para la misma pregunta, sin mirar la imagen: 1077 de las 1512 preguntas de test aparecen textuales en train. Es el piso que el modelo tiene que superar para afirmar que usa la imagen.

**Qué muestran los resultados (lo honesto):**
- **La ganancia en VQA es real pero desigual.** El SFT supera al modelo ciego por 17 puntos, así que usa la imagen. Pero casi toda la mejora viene de SLAKE (preguntas con plantilla, muchas repetidas de train) y de las abiertas (aprendió el formato de respuesta corta: 1,8 palabras de promedio, igual que la referencia). **En VQA-RAD casi no mejoró** (48,8% → 49,4%) y **en cerradas no mejoró** (72,9% → 72,1%).
- **El sesgo de sí/no se dio vuelta:** la base decía "sí" de más; el SFT dice "no" de más (95 veces "no" cuando era "sí", 63 al revés). Los errores YN siguen en 158. Esto es justo lo que el GRPO del Día 4 debe atacar, con recompensa por acierto en cerradas.
- **Informes: colapso de modo.** Los 366 informes generados son idénticos: "FINDINGS: The heart is normal in size. The mediastinum is unremarkable. The lungs are clear. IMPRESSION: No acute disease." El ROUGE-L subió de 0,119 a 0,325 y los hallazgos inventados bajaron a 0, pero **el modelo ignora la imagen**: aprendió el informe más probable del dataset (la mayoría de Open-i son normales). F1 de hallazgos 0; 118 informes con omisiones.
- **Lección para la entrevista:** ROUGE premia el colapso. Un informe constante saca 0,325 y parece una mejora de casi 3 veces. Por eso hay que mirar métricas clínicas (hallazgos, omisiones) y la cantidad de predicciones distintas, no solo métricas de texto.

**Por qué colapsó (hipótesis a probar):** el informe es la parte minoritaria (31% de los ejemplos) y muy desbalanceada hacia normal; con decodificación greedy, el texto más probable siempre es el normal. Opciones: sobremuestrear informes anormales, entrenar más épocas solo en informes, un lr más alto para el encoder de visión o decodificar con muestreo. Lo pruebo después de GRPO si queda presupuesto.

**Qué falló y cómo lo resolví:**
- **FlashAttention 2 sin compilar:** el paquete `kernels` descarga un kernel precompilado del Hub (`kernels-community/flash-attn2`). transformers 5.24 exige `kernels` 0.18.x; con la versión más nueva falla con un error poco claro. Lo fijé en `requirements.txt`.
- **transformers 5 eliminó `warmup_ratio`:** ahora es `warmup_steps=0.03` (un decimal menor a 1 es una proporción). TRL 1.x también eliminó `max_prompt_length` de GRPO. Lo detecté validando las configuraciones en la máquina antes de entrenar.
- **Triton necesita compilador de C y los headers de Python** para la pérdida de entrenamiento, y la imagen no los trae. Los agregué a `setup_gpu_pod.sh`.
- **Guardar checkpoints intermedios en el disco de red** escribía el modelo dos veces más el estado del optimizador (decenas de GB). Ahora se guarda solo el modelo final (`--save-strategy no`, `save_only_model`).
- Volví a matar mi propia terminal con `pkill -f`, porque el patrón aparecía en mi comando. Ahora filtro procesos por nombre de ejecutable con `ps` y `awk`.

**Dónde quedó todo:** el checkpoint (`checkpoints/sft`), las predicciones y el log completo están en `/workspace/radvlm-mini` del disco persistente de Higgsfield. En el repo: métricas, curvas (`results/sft/curves.json`) y tablas de fallas.

**Siguiente:** Día 4, GRPO desde el checkpoint SFT, con recompensa por acierto en preguntas cerradas.

## Día 4, 2026-12-02 (parte 1: prueba local de GRPO)
**Qué hice:** antes de pagar GPU, corrí GRPO de punta a punta en la GTX 1650 con `SmolVLM-256M` (fp32, 4 pasos, 32 preguntas cerradas), con la misma versión de TRL que el servidor (1.19.0).

**Números:** 46 s, 11 s/paso. Recompensa media 0,94 (acierto 0,75, formato 0,19). **`frac_reward_zero_std` = 0,75**.

**Qué aprendí:** en el 75% de los grupos las 4 respuestas muestreadas tuvieron la misma recompensa, y esos grupos no aportan gradiente (la ventaja de GRPO es la recompensa menos el promedio del grupo). Con el SFT acertando el 72% de las cerradas, va a pasar lo mismo: muchas preguntas siempre bien o siempre mal. Cambios: 8 respuestas por pregunta en vez de 4, y preguntas mezcladas antes de recortar (antes un recorte tomaba solo VQA-RAD). En la corrida real hay que vigilar esa métrica; si sigue alta, filtrar las preguntas que el SFT siempre acierta.

**Qué falló y cómo lo resolví:** `grpo.py` tenía bf16 fijo; agregué `--dtype float32` para la prueba local, `--max-steps` y guardado solo del modelo final.

## Día 4, 2026-12-02 (parte 2: GRPO en 2× H100)
**Qué hice:** GRPO desde el checkpoint SFT, solo con las preguntas cerradas de train (1 época, 348 pasos), 8 respuestas muestreadas por pregunta, recompensas de acierto, formato y contradicción, sin KL (beta 0). FSDP full shard en 2× H100, igual que el SFT. Evalué en una L40S con el mismo test de VQA.

**Números:**
| | valor |
|---|---|
| Máquina | 2× H100, 29 min de entrenamiento; la caja se apagó sola por inactividad: **224 créditos**. Evaluación en L40S: 7,6 créditos |
| Velocidad | 4,7 s/paso |
| `frac_reward_zero_std` | 0,38 al inicio → 0,92 al final |
| Entropía | 0,23 → 0,05 |
| Acierto en train (muestreado) | ruidoso entre 0,68 y 0,88, termina en 0,77 |

| VQA test | base | SFT | SFT + GRPO |
|---|---|---|---|
| Global | 45,6% | 63,9% | **64,4%** |
| Cerradas | 72,9% | 72,1% | 72,0% |
| Abiertas (exacta) | 24,1% | 57,4% | 58,3% |
| SLAKE | 44,3% | 70,0% | 70,4% |
| VQA-RAD | 48,8% | 49,4% | 50,1% |
| Errores sí/no ("no" cuando era "sí" / al revés) | | 95 / 63 | 83 / 82 |

**Qué muestran los resultados (lo honesto):**
- **GRPO no mejoró la exactitud en cerradas**, que era el objetivo (72,1% → 72,0%). La mejora global de medio punto está dentro del ruido.
- **Sí corrigió el sesgo:** el SFT decía "no" de más; tras GRPO los errores sí/no quedaron balanceados (83 contra 82). Cambió el tipo de error, no la cantidad.
- **La señal de aprendizaje se agotó:** la entropía cayó a la cuarta parte y al final el 92% de los grupos tenía las 8 respuestas iguales, así que casi no había gradiente. El modelo se volvió seguro de sus respuestas, correctas o no; las preguntas que falla las falla siempre igual, y GRPO no puede corregir lo que nunca muestrea bien.
- **Lección para la entrevista:** GRPO solo mejora lo que el modelo ya acierta a veces. Con un modelo SFT muy seguro, hay que medir antes cuántas preguntas tienen respuestas mixtas y filtrar las que siempre acierta o siempre falla, subir la temperatura o agregar KL para frenar el colapso de entropía.

**Qué falló y cómo lo resolví:**
- **La caja no se apagaba mientras mi laptop estaba suspendida:** se apagó sola 14 min después de terminar, por inactividad; el modelo ya estaba guardado en el disco persistente.
- **`apt-get update` falló en la máquina nueva** por un espejo de Ubuntu a medio sincronizar, y `set -e` cortó el setup. La evaluación no necesita compilador, así que instalé solo los paquetes de Python. `setup_gpu_pod.sh` ahora sigue con el índice en caché si el update falla.

**Dónde quedó todo:** `checkpoints/grpo` (16 GB), predicciones y log en `/workspace/radvlm-mini` del disco de Higgsfield. En el repo: `results/grpo/metrics_vqa_test.json`, `results/grpo/curves.json` y la tabla de fallas con las tres columnas.

**Siguiente:** Día 5, revisión manual de modos de falla sobre las predicciones de base, SFT y GRPO.

## Día 5, 2026-12-02: modos de falla
**Qué hice:** corrí la taxonomía automática sobre base, SFT y GRPO, crucé las predicciones con train y revisé a mano 66 errores del GRPO en VQA (sorteados por categoría con semilla fija) y 6 informes anormales. Todo quedó en `docs/modos-de-falla.md`. Costo: 2,7 créditos de L40S para leer las predicciones del disco de Higgsfield.

**Lo más importante:**
- La ganancia del SFT viene casi toda de preguntas que ya estaban en train (46% → 70%); en preguntas nuevas solo 44% → 49%. En 14 de los 66 errores revisados, la respuesta es la más común de train para esa pregunta.
- Lateralidad: 29% de acierto en respuestas con izquierda o derecha, con neumonías, neumotórax y catéteres del lado contrario. SLAKE parece mezclar el lado de la imagen y el del paciente.
- El SFT rompió 105 preguntas que el base acertaba (modalidad, órgano principal, presencia de órganos).
- GRPO dio la misma respuesta que el SFT en el 91% de las preguntas.

**Qué falló y cómo lo resolví:** quise copiar las predicciones a la laptop en base64 por la terminal remota, pero eran 34 KB de texto que había que transcribir sin errores. Cambié de idea: hice las consultas en la máquina y leí solo los resultados.

**Pendiente:** revisión con un médico (sobre todo lateralidad y la convención de lados de SLAKE).

**Siguiente:** Día 6, publicar pesos y curvas.

## Día 6, 2026-12-02: publicar
**Qué hice:** gráficos de las curvas de SFT y GRPO (SVG sin dependencias, con modo oscuro, `scripts/plot_curves.py`), sección de lecciones y curvas en el README, exactitud sin imágenes filtradas para los tres modelos, y un borrador de model card (`docs/model-card.md`).

**Decisión pendiente: no subí los pesos.** Open-i es CC BY-ND 4.0 ("sin derivados") y no está claro si un modelo afinado con esos datos cuenta como obra derivada. Opciones: publicar sin pesos, entrenar una versión solo con VQA (sin Open-i) y publicar esa, o publicar igual con la advertencia. Tampoco hay W&B: las corridas usaron TensorBoard, y las curvas quedaron en el repo.

**Costo total del proyecto en GPU:** unos 471 créditos (L40S 37, SFT 200, GRPO 224, evaluaciones y lectura 10).

**Siguiente:** decidir lo de los pesos y publicar el post; Día 7, CV.
