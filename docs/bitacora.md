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
