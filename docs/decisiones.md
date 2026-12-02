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

## 2026-12-02: Publicar sin pesos
- **Decisión:** se publican código, métricas, curvas (W&B y README) y el análisis de fallas; los pesos no se suben a Hugging Face.
- **Alternativas:** publicar los pesos con advertencia; reentrenar solo con VQA (sin Open-i) y publicar ese modelo, unos 150 a 200 créditos.
- **Motivo:** Open-i es CC BY-ND 4.0 y no está claro si un modelo afinado con esos datos es material derivado. Además el modelo no aporta como herramienta (colapso de informes, 29% en lateralidad); el valor del proyecto está en el proceso y el análisis, que ya son públicos. La model card queda como borrador en `docs/model-card.md`.
