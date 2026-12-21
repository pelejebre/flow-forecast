# C2-002 frente a C2-001 — decisión interna en Validation

Deltas: KGE = TCN−LSTM; RMSE positivo = reducción porcentual TCN respecto de la LSTM de la misma seed. Bloques calculados sobre pares concatenados. Test no intervino.

## Diferencias por semilla

```text
 seed        group  delta_kge_tcn_minus_lstm  rmse_improvement_pct
    7       global                  0.004371              5.692970
   21       global                  0.000521              0.502718
   42       global                  0.006185              7.715237
   77       global                  0.006524              8.592034
  123       global                  0.012520             15.551917
    7 early_t1_t12                 -0.019750             -0.103901
   21 early_t1_t12                  0.006454              7.136257
   42 early_t1_t12                  0.014136              8.999329
   77 early_t1_t12                 -0.002660              5.833897
  123 early_t1_t12                  0.012177             16.153142
    7 late_t13_t24                 -0.019191              9.890846
   21 late_t13_t24                 -0.005441             -4.727842
   42 late_t13_t24                 -0.005104              6.705957
   77 late_t13_t24                  0.008932             10.468688
  123 late_t13_t24                  0.013674             15.122454
    7           t1                 -0.100822            -13.490361
   21           t1                  0.016923             19.251681
   42           t1                  0.052400             17.863258
   77           t1                 -0.014409              4.697070
  123           t1                  0.002375             20.132749
    7          t24                 -0.000424             11.319572
   21          t24                 -0.021388             -7.015614
   42          t24                 -0.009057             11.180731
   77          t24                  0.032289             12.531947
  123          t24                 -0.015186             11.982931
```

## Agregado y salvaguardas

```text
              mean_delta_kge  mean_rmse_improvement_pct  kge_favorable_seeds  rmse_favorable_seeds
group                                                                                             
global              0.006024                   7.610975                    5                     5
early_t1_t12        0.002071                   7.603745                    3                     4
late_t13_t24       -0.001426                   7.492021                    2                     4
t1                 -0.008706                   9.690879                    3                     4
t24                -0.002753                   7.999913                    1                     4
```

**Decisión:** TCN continúa como candidata interna: ventaja material y consistente sin salvaguardas rotas.

No se elige la mejor seed. Las crecidas por ventanas solapadas y el máximo local no acreditan eventos independientes. La elección interna no valida operación causal ni sustituye un periodo externo no consultado.
