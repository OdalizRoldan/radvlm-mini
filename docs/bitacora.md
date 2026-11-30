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
