## Experimento [005] — Caso 2, seed 077: 2026-09-30 — Transformer temporal directo
**Caso:** Caso_2 | **Target:** CaudalEntrante1H(m3s) (balance HISVAR derivado)
**Estado de acreditación:** referencia HISVAR de balance con control de calidad; 17.988 h elegibles y 876 excluidas en el Test completo; no aforo directo.
**Hipótesis:** la atención temporal puede mejorar los 24 horizontes, en particular el tramo tardío, respecto de la TCN C2-002. La LSTM C2-001 continúa como referencia parsimoniosa.
**Configuración:**
- INPUT_LENGTH: 72 h | OUTPUT_LENGTH: 24 h | Batch size: 256 | Seed: 77
- Arquitectura: Transformer temporal directo (d_model=64, 4 cabezas, 2 capas, FFN=128, dropout=0.2); 71,192 parámetros.
- Pérdida Train: MSE de cbrt(Q) escalado; AdamW (lr=0.001, weight_decay=0.0001, grad_clip=1.0).
- Épocas ejecutadas: 47/100 (paciencia 20); mejor época: 27 por 1−KGE físico global de Validation, 24 horizontes.
**Resultados hidrológicos en escala física (m³/s):**
| Conjunto | N pares | RMSE (m³/s) | MAE (m³/s) | NSE | KGE | R² | PBIAS (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 1838616 | 12.082 | 5.934 | 0.9777 | 0.9559 | 0.9777 | -1.37 |
| Validation | 419928 | 15.090 | 6.761 | 0.9295 | 0.9644 | 0.9295 | -0.33 |
| Test oficial t+1 | 17970 | 20.417 | 9.174 | 0.9301 | 0.9093 | 0.9301 | 2.15 |
*El Test oficial usa la máscara HISVAR por timestamp objetivo; N de t+1 puede ser menor que 17.988 por el horizonte de 24 h. Train/Validation incluyen las horas reparadas.*
**Evaluación multi-step (Validation):**
| Lead | RMSE (m³/s) | NSE | KGE |
| --- | ---: | ---: | ---: |
| t+1 h | 13.209 | 0.9460 | 0.9597 |
| t+6 h | 13.660 | 0.9422 | 0.9518 |
| t+12 h | 14.668 | 0.9334 | 0.9500 |
| t+24 h | 18.432 | 0.8949 | 0.9420 |
**Crecida máxima de Test (t+1; diagnóstico local ±24 h):**
- Q observado: 541.34 m³/s (2023-01-09 00:00:00); Q predicho local: 475.37 m³/s (2023-01-08 22:00:00).
- Predicción en instante del pico real: 453.95 m³/s; PPE=-12.19%; ΔTp=-2 h.
- El máximo local no equivale a emparejamiento ni cobertura de eventos.
**Crecidas Validation:** 1041 ventanas solapadas; no representan eventos independientes.
**Telemetría de hardware:**
- Modelo: `Caso_2_Exp005_Transformer_seed077.pt` (71,192 parámetros).
- Duración: 125.41 s (2.09 min).
- Potencia pico GPU: 178.5 W | Energía: 5.3900 Wh | VRAM media: 6.46%.
**Observaciones y análisis:** entrenamiento y crecidas deben interpretarse con el resumen de cinco semillas; no elegir por una sola corrida.
**Alcance:** reanálisis retrospectivo ERA5 y EDA común; no se acredita disponibilidad operativa en tiempo real.
**Artefactos propios:** checkpoint `/home/pelejebre/laboratorio-ia/workspace/_PhD/04. Modelado/models/checkpoints/Caso_2_Exp005_Transformer_seed077.pt`; TensorBoard `/home/pelejebre/laboratorio-ia/workspace/_PhD/04. Modelado/experiments/tensorboard/Caso_2_Exp005_Transformer_seed077`; figuras/CSV `/home/pelejebre/laboratorio-ia/workspace/_PhD/04. Modelado/experiments/Caso_2_Exp005_Transformer/seed_077`.
**Visualización común:** Torchview `/home/pelejebre/laboratorio-ia/workspace/_PhD/04. Modelado/experiments/visualizacion/Caso_2_Exp005_Transformer.pdf` y `/home/pelejebre/laboratorio-ia/workspace/_PhD/04. Modelado/experiments/visualizacion/Caso_2_Exp005_Transformer.png`; ONNX `/home/pelejebre/laboratorio-ia/workspace/_PhD/04. Modelado/experiments/visualizacion/Caso_2_Exp005_Transformer_seed042.onnx` contiene únicamente los pesos de seed 042, no los de esta seed si es distinta.
**Decisión siguiente:** aplicar regla pareada preinscrita a cinco semillas en Validation; Test es evaluación interna y no decide arquitectura ni hiperparámetros.
