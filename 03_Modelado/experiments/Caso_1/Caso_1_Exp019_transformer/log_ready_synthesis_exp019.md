## Exp019 — Síntesis para Cuaderno de Bitácora

**Dictamen Oficial:** ESCENARIO A: TRANSFORMER SUPERA A TCN (NUEVO CANDIDATO DE REFERENCIA)
- **Arquitectura:** TemporalTransformerEncoder (Proyección 33->64 [2.176], Positional Encoding sinusoidal fijo [0], 2 capas Transformer Pre-LN d_model=64, nhead=4, d_ff=128, GELU, dropout=0.2, norm_first=True [66.944], LayerNorm(64) final de codificador [128], Readout z[:,-1,:] -> Linear 64->24 [1.560]. Total exacto: 70,808 parámetros entrenables).
- **Validation Global (n=5):** Transformer obtuvo KGE = 0.9228 ± 0.0085 frente a 0.8876 ± 0.0064 de TCN Exp017.
- **Comparativa Pareada:** 5/5 semillas favorables en KGE (delta medio +0.0353), 4/5 semillas favorables en RMSE (reducción media 5.44%), salvaguardas cumplidas en 5/5 ámbitos: True.
- **Candidato oficial del proyecto:** Transformer Exp019 Seed 021 (`best_model_exp019_transformer_seed021.pt`), seleccionada exclusivamente por máximo KGE físico global de Validation (0.9364).
- **Artefactos generados:** Checkpoints en `models/checkpoints/`, ONNX y esquemas Torchview en `experiments/visualizacion/` y `experiments/Caso_1_Exp019_transformer/`.
