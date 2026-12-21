## Experimento [002] — Caso 2, seed 007: 2026-09-29 — TCN causal pura
**Caso:** Caso_2 | **Target:** CaudalEntrante1H(m3s) (balance HISVAR derivado)
**Estado de acreditación:** referencia HISVAR de balance con control de calidad; 17.988 h elegibles y 876 excluidas en el Test completo; no aforo directo.
**Hipótesis:** una TCN causal pura puede mejorar la trayectoria de 24 h frente a la LSTM sencilla, sin cambiar datos, pérdida ni monitor.
**Configuración:**
- INPUT_LENGTH: 72 h | OUTPUT_LENGTH: 24 h | Batch size: 256 | Seed: 7
- Arquitectura: TCN causal (5 bloques, 48 canales, kernel 3, dropout 0.2); 72,360 parámetros.
- Pérdida Train: MSE de cbrt(Q) escalado; AdamW (lr=0.001, weight_decay=0.0001, grad_clip=1.0).
- Épocas ejecutadas: 26/100 (paciencia 20); mejor época: 6 por 1−KGE físico global de Validation, 24 horizontes.
**Resultados hidrológicos en escala física (m³/s):**
| Conjunto | N pares | RMSE (m³/s) | MAE (m³/s) | NSE | KGE | R² | PBIAS (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 1838616 | 15.818 | 7.045 | 0.9617 | 0.9501 | 0.9617 | -0.69 |
| Validation | 419928 | 15.281 | 7.273 | 0.9277 | 0.9625 | 0.9277 | -0.97 |
| Test oficial t+1 | 17970 | 20.706 | 10.194 | 0.9281 | 0.8719 | 0.9281 | 4.80 |
*El Test oficial usa la máscara HISVAR por timestamp objetivo; N de t+1 puede ser menor que 17.988 por el horizonte de 24 h. Train/Validation incluyen las horas reparadas.*
**Evaluación multi-step (Validation):**
| Lead | RMSE (m³/s) | NSE | KGE |
| --- | ---: | ---: | ---: |
| t+1 h | 16.590 | 0.9148 | 0.8440 |
| t+6 h | 14.354 | 0.9362 | 0.9273 |
| t+12 h | 14.972 | 0.9306 | 0.9525 |
| t+24 h | 17.555 | 0.9046 | 0.9366 |
**Crecida máxima de Test (t+1; diagnóstico local ±24 h):**
- Q observado: 541.34 m³/s (2023-01-09 00:00:00); Q predicho local: 496.92 m³/s (2023-01-09 21:00:00).
- Predicción en instante del pico real: 482.95 m³/s; PPE=-8.21%; ΔTp=+21 h.
- El máximo local no equivale a emparejamiento ni cobertura de eventos.
**Crecidas Validation:** 1041 ventanas solapadas; no representan eventos independientes.
**Telemetría de hardware:**
- Modelo: `Caso_2_Exp002_TCN_seed007.pt` (72,360 parámetros).
- Duración: 5028.06 s (83.80 min).
- Potencia pico GPU: 107.4 W | Energía: 130.7597 Wh | VRAM media: 6.67%.
**Observaciones y análisis:** entrenamiento y crecidas deben interpretarse con el resumen de cinco semillas; no elegir por una sola corrida.
**Alcance:** reanálisis retrospectivo ERA5 y EDA común; no se acredita disponibilidad operativa en tiempo real.
**Artefactos propios:** checkpoint `/home/pelejebre/laboratorio-ia/workspace/_PhD/04. Modelado/models/checkpoints/Caso_2_Exp002_TCN_seed007.pt`; TensorBoard `/home/pelejebre/laboratorio-ia/workspace/_PhD/04. Modelado/experiments/tensorboard/Caso_2/Caso_2_Exp002_TCN_seed007`; figuras/CSV `/home/pelejebre/laboratorio-ia/workspace/_PhD/04. Modelado/experiments/Caso_2_Exp002_TCN/seed_007`.
**Visualización común:** Torchview `/home/pelejebre/laboratorio-ia/workspace/_PhD/04. Modelado/experiments/visualizacion/Caso_2_Exp002_TCN.pdf` y `/home/pelejebre/laboratorio-ia/workspace/_PhD/04. Modelado/experiments/visualizacion/Caso_2_Exp002_TCN.png`; ONNX `/home/pelejebre/laboratorio-ia/workspace/_PhD/04. Modelado/experiments/visualizacion/Caso_2_Exp002_TCN_seed042.onnx` contiene únicamente los pesos de seed 042, no los de esta seed si es distinta.
**Decisión siguiente:** aplicar regla pareada preinscrita a cinco semillas en Validation; Test es evaluación interna y no decide arquitectura ni hiperparámetros.
