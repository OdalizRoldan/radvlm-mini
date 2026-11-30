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
