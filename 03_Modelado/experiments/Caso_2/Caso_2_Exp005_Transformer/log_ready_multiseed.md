# C2-005 — Caso_2_Exp005_Transformer: cinco semillas

Train=MSE transformado; selección=1−KGE físico global Validation 24 h. No equivale al monitor MSE del C1-001; Test no elige.

## Por semilla


```text
 seed  best_epoch  duration_s  parameters  energy_wh  power_max_w  vram_mean_pct  val_n  val_rmse  val_mae  val_nse  val_kge   val_r2  val_pbias
    7          15   95.178762       71192   3.957937       185.39       6.675217 419928 15.576157 6.887426 0.924917 0.962445 0.924917   0.074622
   21          25  117.927469       71192   5.067237       176.86       6.040000 419928 14.151259 6.667275 0.938026 0.967643 0.938026  -0.869832
   42          10   79.551134       71192   3.420438       175.53       6.057403 419928 14.595640 6.674501 0.934072 0.966216 0.934072  -0.318656
   77          27  125.409955       71192   5.389968       178.54       6.455537 419928 15.089657 6.760786 0.929534 0.964382 0.929534  -0.330696
  123           7   71.273029       71192   3.085274       180.45       6.891014 419928 14.965886 6.928029 0.930685 0.961428 0.930685   1.317720
```

## Resumen descriptivo (no significación estadística)


```text
         val_rmse   val_mae   val_nse   val_kge    val_r2  val_pbias  best_epoch  duration_s  energy_wh  power_max_w  vram_mean_pct
mean    14.875720  6.783604  0.931447  0.964423  0.931447  -0.025368   16.800000   97.868070   4.184171   179.354000       6.423834
median  14.965886  6.760786  0.930685  0.964382  0.930685  -0.318656   15.000000   95.178762   3.957937   178.540000       6.455537
std      0.535677  0.119994  0.004926  0.002573  0.004926   0.822534    8.899438   23.510496   1.009430     3.845131       0.375519
min     14.151259  6.667275  0.924917  0.961428  0.924917  -0.869832    7.000000   71.273029   3.085274   175.530000       6.040000
max     15.576157  6.928029  0.938026  0.967643  0.938026   1.317720   27.000000  125.409955   5.389968   185.390000       6.891014
```

La comparación pareada de Validation decide; los diagnósticos de crecidas son ventanas solapadas, no eventos independientes. Campaña retrospectiva autorizada; acreditación operativa y confirmación temporal independiente pendientes.
