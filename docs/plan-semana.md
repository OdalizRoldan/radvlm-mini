# Plan de la semana: RadVLM mini

Objetivo: un proyecto público que muestre el trabajo de un equipo de foundation models para radiología, de punta a punta.

Lo que el proyecto debe demostrar:
SFT completo, post training (GRPO o DPO), FSDP o DeepSpeed, FlashAttention, mixed precision, activation checkpointing, data loading eficiente, evaluación eficiente, modos de falla clínicos, DICOM/PACS.

> Regla: el SFT es full fine tuning, no LoRA.

## Día 1: Base y datos
- [ ] Crear repo en GitHub y subir esta carpeta
- [ ] Crear proyecto público en Weights & Biases
- [ ] `python src/data/prepare_data.py` (VQA-RAD, SLAKE en inglés, Open-i)
- [ ] `python src/data/dicom_utils.py --demo` y guardar la imagen de ejemplo
- [ ] Notebook o nota de exploración: modalidades, órganos, tipos de pregunta
- [ ] Anotar en `bitacora.md`

## Día 2: Línea base y evaluación
- [ ] Evaluar el modelo base (`--tag base`) en test
- [ ] Revisar 20 predicciones a mano
- [ ] Ajustar la taxonomía de errores en `src/eval/failure_taxonomy.py`
- [ ] Anotar tiempos y costo de la evaluación

## Día 3: SFT completo y distribuido
- [ ] Rentar 2 a 4 GPUs (ver `scripts/setup_gpu_pod.sh`), poner límite de gasto
- [ ] Corrida de humo con 50 ejemplos
- [ ] Corrida completa con FSDP + bf16 + activation checkpointing + FlashAttention 2
- [ ] Anotar throughput, memoria por GPU y cada error que aparezca
- [ ] Evaluar el checkpoint SFT (`--tag sft`)

## Día 4: Post training con GRPO
- [ ] GRPO sobre preguntas cerradas con recompensas verificables
- [ ] Evaluar (`--tag grpo`) y llenar la tabla base vs SFT vs GRPO

## Día 5: Modos de falla clínicos
- [x] `python src/eval/failure_taxonomy.py` sobre las tres corridas
- [x] Revisar 50 a 100 errores a mano y clasificarlos
- [ ] Si es posible, revisar 10 a 20 casos con un médico o radiólogo
- [x] Escribir `modos-de-falla.md`

## Día 6: Publicar
- [x] README con resultados y lecciones
- [x] ~~Subir pesos a Hugging Face~~ Decidido: no se publican por la licencia de Open-i (ver decisiones.md); model card en borrador
- [ ] Post técnico corto (blog o LinkedIn)

## Día 7: Cierre
- [x] Actualizar CV y portafolio con los links
- [ ] Revisión final del repo
