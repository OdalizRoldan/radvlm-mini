# Decisiones

Registro corto de cada decisión técnica y por qué. Formato: fecha, decisión, alternativas, motivo.

## 2026-11-30: Datasets abiertos en vez de MIMIC-CXR
- **Decisión:** VQA-RAD, SLAKE (solo inglés) y Open-i.
- **Alternativa:** MIMIC-CXR.
- **Motivo:** MIMIC-CXR requiere acreditación en PhysioNet y curso CITI; no entra en una semana.

## 2026-11-30: Qwen2.5-VL-3B-Instruct como modelo base
- **Decisión:** Qwen2.5-VL-3B, con SmolVLM como respaldo.
- **Motivo:** soporte oficial en TRL para SFT y GRPO con imágenes, tamaño que permite full fine tuning en 2 a 4 GPUs de 80 GB.

## 2026-11-30: Full fine tuning, no LoRA
- **Motivo:** demostrar entrenamiento completo del modelo, no solo adaptadores livianos.

## 2026-11-30: FSDP vía accelerate
- **Decisión:** FSDP (full shard) con auto wrap por capa del transformer.
- **Alternativa:** DeepSpeed ZeRO 3.
- **Motivo:** integración nativa con PyTorch y accelerate; si da problemas con el encoder de visión, probar ZeRO 3 y anotarlo.

## 2026-11-30: Imágenes a 1024 px como máximo
- **Motivo:** Open-i en resolución original ocupa 7,3 GB; el modelo reduce la imagen igual. Menos disco, subida más rápida y data loading más liviano.

## 2026-11-30: Mantener el split oficial de VQA-RAD pese a la fuga
- **Motivo:** comparabilidad con la literatura. Se reporta también la métrica excluyendo los 52 pares repetidos.

## 2026-11-30: GRPO solo sobre preguntas cerradas
- **Motivo:** las respuestas cerradas (sí/no, modalidad, órgano) permiten recompensas verificables sin un modelo juez.
