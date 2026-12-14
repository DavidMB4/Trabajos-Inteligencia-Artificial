# Reporte de Evaluación — Text-to-Image + LoRA

- **Dominio:**
- **Modelo base:** `stable-diffusion-v1-5/stable-diffusion-v1-5`
- **Entorno:**
- **Imágenes en dataset:**
- **Hiperparámetros:** `resolution=512`, `rank=4`, `max_train_steps=500`, `learning_rate=1e-4`, `seed=42`

## 1. Evidencia de GPU

## 2. Prompts utilizados

- **Prompt 1:**
- **Prompt 2:**
- **Seed:** `42` | **Steps:** `30`

## 3. Tabla comparativa A vs B

| Criterio | Imagen A (Base) | Imagen B (+LoRA) |
| :--- | :--- | :--- |
| ¿Se parece al dominio del dataset? | | |
| ¿Respeta el prompt? | | |
| ¿Hay diversidad entre seeds distintas? | | |
| ¿Se ve sobreajuste (fotocopia)? | | |

### Observaciones de generalización

## 4. Preguntas de análisis

1. Si tu LoRA de LLM cambia el tono de un tutor, ¿qué sería el análogo visual en este tutorial?

2. ¿Por qué una caption distinta por imagen acerca este ejercicio al JSONL de fine-tuning de texto?

3. En la comparación A/B, ¿qué concluirías si B es casi idéntica a una foto del dataset pero ignora el prompt?
