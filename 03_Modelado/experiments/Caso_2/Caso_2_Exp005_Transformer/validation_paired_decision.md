# C2-005 frente a C2-002 — decisión interna en Validation

Deltas: KGE = Transformer−TCN; RMSE positivo = reducción porcentual del Transformer respecto de la TCN de la misma semilla. Bloques calculados sobre pares concatenados. Test no intervino.

## Diferencias por semilla

```text
 seed        group  delta_kge_transformer_minus_tcn  rmse_improvement_pct
    7       global                        -0.000101             -1.930584
   21       global                         0.003784              6.112635
   42       global                         0.003468              1.269898
   77       global                        -0.001975             -2.769805
  123       global                        -0.006551             -5.097819
    7 early_t1_t12                         0.021422              0.569163
   21 early_t1_t12                        -0.006902              4.950717
   42 early_t1_t12                         0.002495              4.055505
   77 early_t1_t12                         0.005032             -2.314025
  123 early_t1_t12                        -0.008647             -5.113100
    7 late_t13_t24                         0.024683             -4.002749
   21 late_t13_t24                         0.001236              6.885330
   42 late_t13_t24                         0.007773             -0.788095
   77 late_t13_t24                         0.002539             -3.103011
  123 late_t13_t24                        -0.010650             -5.087100
    7           t1                         0.124606             20.073557
   21           t1                        -0.025481             -3.705380
   42           t1                        -0.011855             -0.281537
   77           t1                         0.006212             -0.915085
  123           t1                         0.008033             -6.503805
    7          t24                        -0.000154             -9.079472
   21          t24                         0.007995              7.575575
   42          t24                         0.013424             -4.038450
   77          t24                        -0.007200             -2.400295
  123          t24                         0.008543             -3.397681
```

## Agregado y salvaguardas

```text
              mean_delta_kge  mean_rmse_improvement_pct  kge_favorable_seeds  rmse_favorable_seeds
group                                                                                             
global             -0.000275                  -0.483135                    2                     2
early_t1_t12        0.002680                   0.429652                    3                     3
late_t13_t24        0.005116                  -1.219125                    4                     1
t1                  0.020303                   1.733550                    3                     1
t24                 0.004522                  -2.268065                    3                     1
```

**Decisión:** Empate práctico frente a TCN: conservar TCN; cotejar también la LSTM parsimoniosa C2-001.

La LSTM C2-001 sigue como control secundario de parsimonia y coste. No se elige la mejor seed. Las crecidas por ventanas solapadas y el máximo local no acreditan eventos independientes. La elección interna no valida operación causal ni sustituye un periodo externo no consultado.
