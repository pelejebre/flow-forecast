## Experimento [005] — Caso 2, seed 021: 2026-09-30 — Transformer temporal directo
**Caso:** Caso_2 | **Target:** CaudalEntrante1H(m3s) (balance HISVAR derivado)
**Estado de acreditación:** referencia HISVAR de balance con control de calidad; 17.988 h elegibles y 876 excluidas en el Test completo; no aforo directo.
**Hipótesis:** la atención temporal puede mejorar los 24 horizontes, en particular el tramo tardío, respecto de la TCN C2-002. La LSTM C2-001 continúa como referencia parsimoniosa.
**Configuración:**
- INPUT_LENGTH: 72 h | OUTPUT_LENGTH: 24 h | Batch size: 256 | Seed: 21
- Arquitectura: Transformer temporal directo (d_model=64, 4 cabezas, 2 capas, FFN=128, dropout=0.2); 71,192 parámetros.
- Pérdida Train: MSE de cbrt(Q) escalado; AdamW (lr=0.001, weight_decay=0.0001, grad_clip=1.0).
- Épocas ejecutadas: 45/100 (paciencia 20); mejor época: 25 por 1−KGE físico global de Validation, 24 horizontes.
**Resultados hidrológicos en escala física (m³/s):**
| Conjunto | N pares | RMSE (m³/s) | MAE (m³/s) | NSE | KGE | R² | PBIAS (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 1838616 | 11.626 | 5.821 | 0.9793 | 0.9586 | 0.9793 | -3.96 |
| Validation | 419928 | 14.151 | 6.667 | 0.9380 | 0.9676 | 0.9380 | -0.87 |
| Test oficial t+1 | 17970 | 18.247 | 8.524 | 0.9441 | 0.9490 | 0.9441 | -1.95 |
*El Test oficial usa la máscara HISVAR por timestamp objetivo; N de t+1 puede ser menor que 17.988 por el horizonte de 24 h. Train/Validation incluyen las horas reparadas.*
**Evaluación multi-step (Validation):**
| Lead | RMSE (m³/s) | NSE | KGE |
| --- | ---: | ---: | ---: |
| t+1 h | 12.002 | 0.9554 | 0.9536 |
| t+6 h | 12.499 | 0.9517 | 0.9716 |
| t+12 h | 13.603 | 0.9427 | 0.9658 |
| t+24 h | 17.596 | 0.9042 | 0.9358 |
**Crecida máxima de Test (t+1; diagnóstico local ±24 h):**
- Q observado: 541.34 m³/s (2023-01-09 00:00:00); Q predicho local: 473.67 m³/s (2023-01-08 22:00:00).
- Predicción en instante del pico real: 455.59 m³/s; PPE=-12.50%; ΔTp=-2 h.
- El máximo local no equivale a emparejamiento ni cobertura de eventos.
**Crecidas Validation:** 1041 ventanas solapadas; no representan eventos independientes.
**Telemetría de hardware:**
- Modelo: `Caso_2_Exp005_Transformer_seed021.pt` (71,192 parámetros).
- Duración: 117.93 s (1.97 min).
- Potencia pico GPU: 176.9 W | Energía: 5.0672 Wh | VRAM media: 6.04%.
**Observaciones y análisis:** entrenamiento y crecidas deben interpretarse con el resumen de cinco semillas; no elegir por una sola corrida.
**Alcance:** reanálisis retrospectivo ERA5 y EDA común; no se acredita disponibilidad operativa en tiempo real.
**Artefactos propios:** checkpoint `/home/pelejebre/laboratorio-ia/workspace/_PhD/04. Modelado/models/checkpoints/Caso_2_Exp005_Transformer_seed021.pt`; TensorBoard `/home/pelejebre/laboratorio-ia/workspace/_PhD/04. Modelado/experiments/tensorboard/Caso_2_Exp005_Transformer_seed021`; figuras/CSV `/home/pelejebre/laboratorio-ia/workspace/_PhD/04. Modelado/experiments/Caso_2_Exp005_Transformer/seed_021`.
**Visualización común:** Torchview `/home/pelejebre/laboratorio-ia/workspace/_PhD/04. Modelado/experiments/visualizacion/Caso_2_Exp005_Transformer.pdf` y `/home/pelejebre/laboratorio-ia/workspace/_PhD/04. Modelado/experiments/visualizacion/Caso_2_Exp005_Transformer.png`; ONNX `/home/pelejebre/laboratorio-ia/workspace/_PhD/04. Modelado/experiments/visualizacion/Caso_2_Exp005_Transformer_seed042.onnx` contiene únicamente los pesos de seed 042, no los de esta seed si es distinta.
**Decisión siguiente:** aplicar regla pareada preinscrita a cinco semillas en Validation; Test es evaluación interna y no decide arquitectura ni hiperparámetros.
