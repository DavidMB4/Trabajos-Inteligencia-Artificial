# Proyecto 4 — Fine-tuning de Imágenes (Text-to-Image + LoRA)

## Archivos

- `preparar_dataset.py`: genera `dataset/metadata.jsonl`, valida el dataset y crea `dataset.zip`.
- `ft_imagen_lora.ipynb`: cuaderno para entrenamiento y comparación A/B en Google Colab.
- `generar.py`: inferencia y comparación A/B en local.
- `reporte_evaluacion.md`: formato para documentar resultados.

## Uso

```powershell
python proyecto4/preparar_dataset.py --crear-plantilla
python proyecto4/preparar_dataset.py --validar --zip
```

```powershell
python proyecto4/generar.py --prompt "..." --prompt2 "..."
```
