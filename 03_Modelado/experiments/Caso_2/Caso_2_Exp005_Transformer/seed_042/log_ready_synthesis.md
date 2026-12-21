## Experimento [005] — Caso 2, seed 042: 2026-09-30 — Transformer temporal directo
**Caso:** Caso_2 | **Target:** CaudalEntrante1H(m3s) (balance HISVAR derivado)
**Estado de acreditación:** referencia HISVAR de balance con control de calidad; 17.988 h elegibles y 876 excluidas en el Test completo; no aforo directo.
**Hipótesis:** la atención temporal puede mejorar los 24 horizontes, en particular el tramo tardío, respecto de la TCN C2-002. La LSTM C2-001 continúa como referencia parsimoniosa.
**Configuración:**
- INPUT_LENGTH: 72 h | OUTPUT_LENGTH: 24 h | Batch size: 256 | Seed: 42
- Arquitectura: Transformer temporal directo (d_model=64, 4 cabezas, 2 capas, FFN=128, dropout=0.2); 71,192 parámetros.
- Pérdida Train: MSE de cbrt(Q) escalado; AdamW (lr=0.001, weight_decay=0.0001, grad_clip=1.0).
- Épocas ejecutadas: 30/100 (paciencia 20); mejor época: 10 por 1−KGE físico global de Validation, 24 horizontes.
**Resultados hidrológicos en escala física (m³/s):**
| Conjunto | N pares | RMSE (m³/s) | MAE (m³/s) | NSE | KGE | R² | PBIAS (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 1838616 | 12.906 | 6.203 | 0.9745 | 0.9701 | 0.9745 | -2.56 |
| Validation | 419928 | 14.596 | 6.675 | 0.9341 | 0.9662 | 0.9341 | -0.32 |
| Test oficial t+1 | 17970 | 19.532 | 9.251 | 0.9360 | 0.9549 | 0.9360 | 2.22 |
*El Test oficial usa la máscara HISVAR por timestamp objetivo; N de t+1 puede ser menor que 17.988 por el horizonte de 24 h. Train/Validation incluyen las horas reparadas.*
**Evaluación multi-step (Validation):**
| Lead | RMSE (m³/s) | NSE | KGE |
| --- | ---: | ---: | ---: |
| t+1 h | 13.326 | 0.9450 | 0.9595 |
| t+6 h | 13.026 | 0.9475 | 0.9615 |
| t+12 h | 13.484 | 0.9437 | 0.9579 |
| t+24 h | 18.343 | 0.8959 | 0.9406 |
**Crecida máxima de Test (t+1; diagnóstico local ±24 h):**
- Q observado: 541.34 m³/s (2023-01-09 00:00:00); Q predicho local: 431.01 m³/s (2023-01-08 19:00:00).
- Predicción en instante del pico real: 367.11 m³/s; PPE=-20.38%; ΔTp=-5 h.
- El máximo local no equivale a emparejamiento ni cobertura de eventos.
**Crecidas Validation:** 1041 ventanas solapadas; no representan eventos independientes.
**Telemetría de hardware:**
- Modelo: `Caso_2_Exp005_Transformer_seed042.pt` (71,192 parámetros).
- Duración: 79.55 s (1.33 min).
- Potencia pico GPU: 175.5 W | Energía: 3.4204 Wh | VRAM media: 6.06%.
**Observaciones y análisis:** entrenamiento y crecidas deben interpretarse con el resumen de cinco semillas; no elegir por una sola corrida.
**Alcance:** reanálisis retrospectivo ERA5 y EDA común; no se acredita disponibilidad operativa en tiempo real.
**Artefactos propios:** checkpoint `/home/pelejebre/laboratorio-ia/workspace/_PhD/04. Modelado/models/checkpoints/Caso_2_Exp005_Transformer_seed042.pt`; TensorBoard `/home/pelejebre/laboratorio-ia/workspace/_PhD/04. Modelado/experiments/tensorboard/Caso_2_Exp005_Transformer_seed042`; figuras/CSV `/home/pelejebre/laboratorio-ia/workspace/_PhD/04. Modelado/experiments/Caso_2_Exp005_Transformer/seed_042`.
**Visualización común:** Torchview `/home/pelejebre/laboratorio-ia/workspace/_PhD/04. Modelado/experiments/visualizacion/Caso_2_Exp005_Transformer.pdf` y `/home/pelejebre/laboratorio-ia/workspace/_PhD/04. Modelado/experiments/visualizacion/Caso_2_Exp005_Transformer.png`; ONNX `/home/pelejebre/laboratorio-ia/workspace/_PhD/04. Modelado/experiments/visualizacion/Caso_2_Exp005_Transformer_seed042.onnx` contiene únicamente los pesos de seed 042, no los de esta seed si es distinta.
**Decisión siguiente:** aplicar regla pareada preinscrita a cinco semillas en Validation; Test es evaluación interna y no decide arquitectura ni hiperparámetros.
