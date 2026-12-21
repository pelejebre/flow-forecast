# C2-002 — Caso_2_Exp002_TCN: cinco semillas

Train=MSE transformado; selección=1−KGE físico global Validation 24 h. No equivale al monitor MSE del C1-001; Test no elige.

## Por semilla


```text
 seed  best_epoch  duration_s  parameters  energy_wh  power_max_w  vram_mean_pct  val_n  val_rmse  val_mae  val_nse  val_kge   val_r2  val_pbias
    7           6 5028.059307       72360 130.759716       107.44       6.673906 419928 15.281142 7.272603 0.927734 0.962545 0.927734  -0.969240
   21          20 7715.219844       72360 198.707068        94.20       6.511514 419928 15.072592 7.201339 0.929693 0.963859 0.929693   0.150791
   42           7 5185.324028       72360 133.494105        94.47       6.502414 419928 14.783374 7.011541 0.932365 0.962748 0.932365   0.176358
   77           7 5175.645927       72360 132.472674        93.66       6.506980 419928 14.682968 6.957593 0.933281 0.966357 0.933281   0.452439
  123          12 6249.170266       72360 162.777041        99.30       6.701540 419928 14.239959 6.866397 0.937246 0.967979 0.937246   0.584092
```

## Resumen descriptivo (no significación estadística)


```text
         val_rmse   val_mae   val_nse   val_kge    val_r2  val_pbias  best_epoch   duration_s   energy_wh  power_max_w  vram_mean_pct
mean    14.812007  7.061894  0.932064  0.964698  0.932064   0.078888    10.40000  5870.683874  151.642121    97.814000       6.579271
median  14.783374  7.011541  0.932365  0.963859  0.932365   0.176358     7.00000  5185.324028  133.494105    94.470000       6.511514
std      0.397713  0.169909  0.003633  0.002380  0.003633   0.614006     5.85662  1141.093436   29.461792     5.838817       0.099536
min     14.239959  6.866397  0.927734  0.962545  0.927734  -0.969240     6.00000  5028.059307  130.759716    93.660000       6.502414
max     15.281142  7.272603  0.937246  0.967979  0.937246   0.584092    20.00000  7715.219844  198.707068   107.440000       6.701540
```

La comparación pareada de Validation decide; los diagnósticos de crecidas son ventanas solapadas, no eventos independientes. Campaña retrospectiva autorizada; acreditación operativa y confirmación temporal independiente pendientes.
