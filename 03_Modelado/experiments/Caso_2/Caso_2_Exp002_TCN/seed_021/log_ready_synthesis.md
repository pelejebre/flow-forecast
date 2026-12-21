## Experimento [002] — Caso 2, seed 021: 2026-09-29 — TCN causal pura
**Caso:** Caso_2 | **Target:** CaudalEntrante1H(m3s) (balance HISVAR derivado)
**Estado de acreditación:** referencia HISVAR de balance con control de calidad; 17.988 h elegibles y 876 excluidas en el Test completo; no aforo directo.
**Hipótesis:** una TCN causal pura puede mejorar la trayectoria de 24 h frente a la LSTM sencilla, sin cambiar datos, pérdida ni monitor.
**Configuración:**
- INPUT_LENGTH: 72 h | OUTPUT_LENGTH: 24 h | Batch size: 256 | Seed: 21
- Arquitectura: TCN causal (5 bloques, 48 canales, kernel 3, dropout 0.2); 72,360 parámetros.
- Pérdida Train: MSE de cbrt(Q) escalado; AdamW (lr=0.001, weight_decay=0.0001, grad_clip=1.0).
- Épocas ejecutadas: 40/100 (paciencia 20); mejor época: 20 por 1−KGE físico global de Validation, 24 horizontes.
**Resultados hidrológicos en escala física (m³/s):**
| Conjunto | N pares | RMSE (m³/s) | MAE (m³/s) | NSE | KGE | R² | PBIAS (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 1838616 | 11.761 | 5.753 | 0.9788 | 0.9732 | 0.9788 | -1.24 |
| Validation | 419928 | 15.073 | 7.201 | 0.9297 | 0.9639 | 0.9297 | 0.15 |
| Test oficial t+1 | 17970 | 16.282 | 8.132 | 0.9555 | 0.9663 | 0.9555 | -2.53 |
*El Test oficial usa la máscara HISVAR por timestamp objetivo; N de t+1 puede ser menor que 17.988 por el horizonte de 24 h. Train/Validation incluyen las horas reparadas.*
**Evaluación multi-step (Validation):**
| Lead | RMSE (m³/s) | NSE | KGE |
| --- | ---: | ---: | ---: |
| t+1 h | 11.573 | 0.9586 | 0.9791 |
| t+6 h | 13.473 | 0.9438 | 0.9673 |
| t+12 h | 15.069 | 0.9297 | 0.9570 |
| t+24 h | 19.038 | 0.8878 | 0.9278 |
**Crecida máxima de Test (t+1; diagnóstico local ±24 h):**
- Q observado: 541.34 m³/s (2023-01-09 00:00:00); Q predicho local: 500.53 m³/s (2023-01-09 21:00:00).
- Predicción en instante del pico real: 382.91 m³/s; PPE=-7.54%; ΔTp=+21 h.
- El máximo local no equivale a emparejamiento ni cobertura de eventos.
**Crecidas Validation:** 1041 ventanas solapadas; no representan eventos independientes.
**Telemetría de hardware:**
- Modelo: `Caso_2_Exp002_TCN_seed021.pt` (72,360 parámetros).
- Duración: 7715.22 s (128.59 min).
- Potencia pico GPU: 94.2 W | Energía: 198.7071 Wh | VRAM media: 6.51%.
**Observaciones y análisis:** entrenamiento y crecidas deben interpretarse con el resumen de cinco semillas; no elegir por una sola corrida.
**Alcance:** reanálisis retrospectivo ERA5 y EDA común; no se acredita disponibilidad operativa en tiempo real.
**Artefactos propios:** checkpoint `/home/pelejebre/laboratorio-ia/workspace/_PhD/04. Modelado/models/checkpoints/Caso_2_Exp002_TCN_seed021.pt`; TensorBoard `/home/pelejebre/laboratorio-ia/workspace/_PhD/04. Modelado/experiments/tensorboard/Caso_2/Caso_2_Exp002_TCN_seed021`; figuras/CSV `/home/pelejebre/laboratorio-ia/workspace/_PhD/04. Modelado/experiments/Caso_2_Exp002_TCN/seed_021`.
**Visualización común:** Torchview `/home/pelejebre/laboratorio-ia/workspace/_PhD/04. Modelado/experiments/visualizacion/Caso_2_Exp002_TCN.pdf` y `/home/pelejebre/laboratorio-ia/workspace/_PhD/04. Modelado/experiments/visualizacion/Caso_2_Exp002_TCN.png`; ONNX `/home/pelejebre/laboratorio-ia/workspace/_PhD/04. Modelado/experiments/visualizacion/Caso_2_Exp002_TCN_seed042.onnx` contiene únicamente los pesos de seed 042, no los de esta seed si es distinta.
**Decisión siguiente:** aplicar regla pareada preinscrita a cinco semillas en Validation; Test es evaluación interna y no decide arquitectura ni hiperparámetros.
