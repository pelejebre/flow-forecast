#--------------------------INDICE--------------------------
"""
01. `calcular_telemetria_hardware(gpu_powers, gpu_vrams, training_duration, as_dict=False)`
    *   Calcula la potencia pico (W), energía en Wh y porcentaje medio de VRAM utilizada.
02. `cargar_datos_eda(csv_path)`
    *   Carga y parsea el CSV depurado del EDA de forma robusta.
03. `create_dataset_supervised(array, input_length, output_length, output_column_index=0, target_array=None)`
    *   Crea ventanas supervisadas (X, y) para forecasting multistep de forma eficiente.
04. `EarlyStopping(patience=20, delta=1e-4, path='best_model.pt')`
    *   Callback para parada temprana y guardado automático del mejor modelo.
05. `eval_set(y_true, y_pred, name="Set")`
    *   Evalúa un conjunto con métricas RMSE, MAE, R², NSE, KGE y PBIAS.
06. `eval_metricas_multistep(y_true, y_pred, horizons=[1, 6, 12, 24])`
    *   Evalúa la degradación de métricas hidrológicas por horizonte temporal (Lead Time).
07. `eval_pico_crecida(y_true, y_pred, dates=None, step_idx=0, window_hours=24)`
    *   Evalúa eventos extremos y picos de avenida en Test (PPE y desfase temporal Delta Tp).
08. `get_gpu_power()`
    *   Obtiene el consumo de potencia instantáneo de la GPU RTX 4090 vía nvidia-smi.
09. `get_gpu_vram_usage()`
    *   Obtiene el uso de VRAM actual y total de la GPU vía nvidia-smi.
10. `graficar_correlacion_filtrada(df, caso, results_dir, core_features=None)`
    *   Matriz de correlación filtrada para variables físicas.
11. `graficar_curva_aprendizaje(history, caso, input_length, output_length, hidden_dim, num_layers, results_dir, loss_label="RMSE normalizado")`
    *   Evolución temporal de la pérdida (Loss y R²) durante el entrenamiento.
12. `graficar_diagnostico_target(df, target_col, caso, results_dir)`
    *   Genera y guarda el hidrograma y distribución del caudal.
13. `graficar_distribucion_error(y_ts_orig, pred_ts_orig, caso, results_dir)`
    *   Análisis de residuos (histograma y serie temporal del error).
14. `graficar_ejemplo_multistep(y_ts_orig, pred_ts_orig, output_length, caso, results_dir, idx=None)`
    *   Compara una secuencia real frente a su predicción multi-step.
15. `graficar_predicciones_por_conjunto(y_tr_orig, pred_tr_orig, y_vl_orig, pred_vl_orig, y_ts_orig, pred_ts_orig, caso, target_col, results_dir, exp_label)`
    *   Dibuja y guarda las predicciones por conjunto (Train, Val, Test) en el step t+1.
16. `graficar_test_serie_temporal(y_ts_orig, pred_ts_orig, caso, target_col, results_dir, dates=None, exp_label='', metrics=None, step_idx=0)`
    *   Dibuja y guarda la serie temporal detallada de Test con hidrograma real vs predicho y panel de residuos.
17. `graficar_scatter_real_vs_pred(y_tr_orig, pred_tr_orig, y_vl_orig, pred_vl_orig, y_ts_orig, pred_ts_orig, caso, results_dir)`
    *   Diagrama de dispersión 1:1 real vs predicción.
18. `invertir_predicciones_fisicas(y_pred_scaled, scaler)`
    *   Invierte la estandarización y la raíz cúbica garantizando no negatividad física (q = max(0, z)^3).
19. `kge(y_true, y_pred)`
    *   Calcula Kling-Gupta Efficiency (KGE).
20. `nse(y_true, y_pred)`
    *   Calcula Nash-Sutcliffe Efficiency (NSE).
21. `pbias(y_true, y_pred)`
    *   Calcula Percent Bias (PBIAS, %).
22. `predict_in_batches(model, tensor_x, batch_size=1024, device='cuda')`
    *   Inferencia batch en PyTorch para evitar saturar memoria GPU.
23. `verificar_gpu()`
    *   Verifica disponibilidad de CUDA, RTX 4090 y ejecuta test matricial.
24. `generar_secuencias_con_frontera(X_tr, y_tr, X_vl, y_vl, X_ts, y_ts, lookback, horizon, target_idx=0)`
    *   Genera tensores 3D supervisados con contexto de frontera continua para Val y Test.
25. `GPUMonitorThread(interval_sec=1.0)`
    *   Monitor asíncrono continuo de potencia (W) y VRAM en segundo plano que persiste a CSV y genera métricas resumen.
"""


import os
import sys
import time
import threading
import subprocess
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import torch
import joblib
import matplotlib.pyplot as plt
import seaborn as sns


def calcular_telemetria_hardware(gpu_powers, gpu_vrams, training_duration, as_dict=False):
    """
    Calcula los indicadores de telemetría física del entrenamiento: potencia pico (W),
    potencia media (W), la energía consumida en vatios-hora (Wh), el porcentaje medio
    y máximo de VRAM utilizada, y su conversión a GB.
    
    Args:
        gpu_powers (list): Lista de potencias muestreadas (W) durante el entrenamiento.
        gpu_vrams (list): Lista de porcentajes de VRAM muestreados (%) durante el entrenamiento.
        training_duration (float): Duración del entrenamiento en segundos.
        as_dict (bool): Si True, devuelve un diccionario estructurado con todas las métricas.
        
    Returns:
        tuple o dict: Si as_dict es False, (potencia_pico_w, energia_consumida_wh, vram_media_pct).
                      Si as_dict es True, diccionario con desglose completo.
    """
    potencia_pico_w = max(gpu_powers) if gpu_powers else 0.0
    potencia_media_w = sum(gpu_powers) / len(gpu_powers) if gpu_powers else 0.0
    # Energía (Wh) = (Potencia media (W) * Tiempo (segundos)) / 3600
    energia_consumida_wh = (potencia_media_w * training_duration) / 3600.0
    
    vram_media_pct = sum(gpu_vrams) / len(gpu_vrams) if gpu_vrams else 0.0
    vram_max_pct = max(gpu_vrams) if gpu_vrams else 0.0
    
    total_gb = 24.0  # Capacidad estándar de la GPU NVIDIA GeForce RTX 4090 (24 GB VRAM)
    vram_media_gb = (vram_media_pct / 100.0) * total_gb
    vram_max_gb = (vram_max_pct / 100.0) * total_gb

    if as_dict:
        return {
            'duracion_s': round(training_duration, 2),
            'potencia_media_w': round(potencia_media_w, 2),
            'potencia_max_w': round(potencia_pico_w, 2),
            'energia_wh': round(energia_consumida_wh, 4),
            'vram_media_pct': round(vram_media_pct, 2),
            'vram_max_pct': round(vram_max_pct, 2),
            'vram_media_gb': round(vram_media_gb, 2),
            'vram_max_gb': round(vram_max_gb, 2)
        }
    return potencia_pico_w, energia_consumida_wh, vram_media_pct


def cargar_datos_eda(csv_path):
    """
    Carga el CSV depurado del EDA de forma robusta, valida y parsea la columna Datetime.
    
    Args:
        csv_path (str/Path): Ruta al archivo CSV.
        
    Returns:
        pd.DataFrame: DataFrame con índice Datetime ordenado.
    """
    csv_file = Path(csv_path)

    if not csv_file.is_file():
        raise FileNotFoundError(f"No existe el CSV en la ruta esperada: {csv_file}")

    try:
        df_raw = pd.read_csv(csv_file)
    except Exception as e:
        raise RuntimeError(f"Error al leer el CSV '{csv_file}': {e}")

    if 'Datetime' not in df_raw.columns:
        raise ValueError(
            "El CSV no contiene la columna obligatoria 'Datetime'. "
            f"Columnas encontradas: {list(df_raw.columns)}"
        )

    # Parseo explícito para controlar errores de fecha
    df_raw['Datetime'] = pd.to_datetime(df_raw['Datetime'], errors='coerce')
    n_fechas_invalidas = int(df_raw['Datetime'].isna().sum())
    if n_fechas_invalidas > 0:
        raise ValueError(
            f"Se encontraron {n_fechas_invalidas} valores inválidos en la columna 'Datetime'."
        )

    df_raw = df_raw.set_index('Datetime').sort_index()

    print(f'Archivo EDA Caso 1 cargado correctamente: {df_raw.shape[0]:,} filas × {df_raw.shape[1]} columnas')
    print(f'Ruta CSV: {csv_file}')
    return df_raw


def create_dataset_supervised(array, input_length, output_length, output_column_index=0, target_array=None):
    """
    Crea un conjunto de datos supervisado a partir de una serie temporal utilizando
    vistas de strides eficientes en memoria. Evita bucles lentos en Python.
    
    Args:
        array: arreglo numpy de tamaño N x features
        input_length: longitud de la ventana de entrada (lookback)
        output_length: longitud de la ventana de salida (horizonte)
        output_column_index: índice de la columna a predecir si target_array es None
        target_array: arreglo opcional con la serie del target (N x 1 o N,)
        
    Returns:
        X: (N_seq, input_length, features)
        y: (N_seq, output_length, 1)
    """
    shape = array.shape
    if len(shape) == 1:
        fils, cols = array.shape[0], 1
        array = array.reshape(fils, cols)
    else:
        fils, cols = array.shape 
    
    num_sequences = fils - input_length - output_length + 1
    if num_sequences <= 0:
        return np.empty((0, input_length, cols)), np.empty((0, output_length, 1))
    
    # Crear vista de strides para X
    x_shape = (num_sequences, input_length, cols)
    x_strides = (array.strides[0], array.strides[0], array.strides[1])
    X = np.lib.stride_tricks.as_strided(array, shape=x_shape, strides=x_strides)
    
    # Crear vista de strides para y
    if target_array is not None:
        t_arr = target_array.reshape(-1, 1) if len(target_array.shape) == 1 else target_array
        y_source = t_arr[input_length:]
    else:
        y_source = array[input_length:, [output_column_index]]
        
    y_shape = (num_sequences, output_length, 1)
    y_strides = (y_source.strides[0], y_source.strides[0], y_source.strides[1])
    y = np.lib.stride_tricks.as_strided(y_source, shape=y_shape, strides=y_strides)
    
    return X.copy(), y.copy()


def generar_secuencias_con_frontera(X_tr, y_tr, X_vl, y_vl, X_ts, y_ts, lookback, horizon, target_idx=0):
    """
    Genera tensores supervisados 3D garantizando contexto de frontera continuo.
    
    Para evitar la pérdida de los primeros L pasos temporales en Validación y Prueba,
    la primera secuencia de Val toma las últimas L horas de Train como entrada histórica,
    y la primera de Test toma las últimas L horas de Val.
    
    Args:
        X_tr, X_vl, X_ts: Arrays 2D con las variables predictoras escaladas.
        y_tr, y_vl, y_ts: Arrays con la variable objetivo escalada.
        lookback (int): Longitud histórica antecedente (L).
        horizon (int): Horizonte de predicción multi-step (H).
        target_idx (int): Índice de la columna target si no se pasa target_array.
        
    Returns:
        tuple: (x_tr, y_tr_seq, x_vl, y_vl_seq, x_ts, y_ts_seq)
    """
    # 1. Entrenamiento estándar autónomo
    x_tr, y_tr_seq = create_dataset_supervised(
        X_tr, lookback, horizon, output_column_index=target_idx, target_array=y_tr
    )
    
    # 2. Validación con prefijo de L horas de Train
    X_vl_full = np.vstack([X_tr[-lookback:], X_vl])
    y_vl_full = np.vstack([y_tr[-lookback:], y_vl])
    x_vl, y_vl_seq = create_dataset_supervised(
        X_vl_full, lookback, horizon, output_column_index=target_idx, target_array=y_vl_full
    )
    
    # 3. Test con prefijo de L horas de Val
    X_ts_full = np.vstack([X_vl[-lookback:], X_ts])
    y_ts_full = np.vstack([y_vl[-lookback:], y_ts])
    x_ts, y_ts_seq = create_dataset_supervised(
        X_ts_full, lookback, horizon, output_column_index=target_idx, target_array=y_ts_full
    )
    
    # Verificación de longitudes esperadas (N_filas - H + 1)
    assert len(x_vl) == len(X_vl) - horizon + 1, f"Error en secuencia Val: {len(x_vl)} vs {len(X_vl) - horizon + 1}"
    assert len(x_ts) == len(X_ts) - horizon + 1, f"Error en secuencia Test: {len(x_ts)} vs {len(X_ts) - horizon + 1}"
    
    return x_tr, y_tr_seq, x_vl, y_vl_seq, x_ts, y_ts_seq


def invertir_predicciones_fisicas(y_pred_scaled, scaler):
    """
    Invierte la estandarización y la raíz cúbica garantizando no negatividad física:
    q_hat = max(0, inverse_transform(z_hat))^3
    
    Args:
        y_pred_scaled (np.ndarray): Tensor o matriz con predicciones escaladas en escala z.
        scaler: Objeto escalador ajustado en Train (MinMaxScaler o StandardScaler).
        
    Returns:
        np.ndarray: Caudales predichos en escala física real (m³/s).
    """
    original_shape = y_pred_scaled.shape
    y_flat = y_pred_scaled.reshape(-1, 1)
    z_hat = scaler.inverse_transform(y_flat)
    z_hat_pos = np.maximum(0.0, z_hat)
    q_hat = np.power(z_hat_pos, 3)
    return q_hat.reshape(original_shape)


class EarlyStopping:
    def __init__(self, patience=20, delta=1e-4, path='best_model.pt'):
        self.patience = patience
        self.delta    = delta
        self.path     = path
        self.counter  = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_loss, model):
        if self.best_score is None or val_loss < self.best_score - self.delta:
            self.best_score = val_loss
            dir_name = os.path.dirname(self.path)
            if dir_name:
                os.makedirs(dir_name, exist_ok=True)
            torch.save(model.state_dict(), self.path)
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True


def eval_set(y_true, y_pred, name="Set"):
    yt = np.asarray(y_true).flatten()
    yp = np.asarray(y_pred).flatten()
    
    rmse = np.sqrt(mean_squared_error(yt, yp))
    mae = mean_absolute_error(yt, yp)
    r2 = r2_score(yt, yp)
    n = nse(yt, yp)
    k = kge(yt, yp)
    pb = pbias(yt, yp)
    
    print(f"{name:>8}  RMSE={rmse:.3f}  MAE={mae:.3f}  R²={r2:.4f}  NSE={n:.4f}  KGE={k:.4f}  PBIAS={pb:.2f}%")
    
    return {
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2,
        'NSE': n,
        'KGE': k,
        'PBIAS': pb
    }


def eval_metricas_multistep(y_true, y_pred, horizons=[1, 6, 12, 24]):
    """
    Calcula y muestra la degradación de métricas hidrológicas (RMSE, MAE, R², NSE, KGE, PBIAS)
    a lo largo de diferentes horizontes de anticipación temporal (lead times).
    
    Soporta tensores 3D (N_muestras, H, 1) o matrices 2D (N_muestras, H).
    
    Args:
        y_true (np.ndarray): Serie real en escala física original (m³/s).
        y_pred (np.ndarray): Predicción en escala física original (m³/s).
        horizons (list of int): Horizontes a evaluar (1-indexed, ej. [1, 6, 12, 24]).
        
    Returns:
        dict: Diccionario mapeando horizonte -> {métrica: valor}.
    """
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    
    if yt.ndim == 3:
        yt = yt[:, :, 0]
    if yp.ndim == 3:
        yp = yp[:, :, 0]
        
    max_h = yt.shape[1] if yt.ndim > 1 else 1
    results = {}
    
    print("\n" + "=" * 80)
    print(f"{'EVALUACIÓN MULTI-STEP POR HORIZONTE DE ANTICIPACIÓN (LEAD TIME)':^80}")
    print("=" * 80)
    print(f"{'Lead Time':>12} | {'RMSE (m³/s)':>12} | {'MAE (m³/s)':>12} | {'R²':>8} | {'NSE':>8} | {'KGE':>8} | {'PBIAS (%)':>10}")
    print("-" * 80)
    
    for h in horizons:
        if h > max_h:
            continue
        step_idx = h - 1  # 1-indexed a 0-indexed
        
        if yt.ndim > 1:
            yt_h = yt[:, step_idx]
            yp_h = yp[:, step_idx]
        else:
            yt_h = yt.flatten()
            yp_h = yp.flatten()
            
        rmse_h = np.sqrt(mean_squared_error(yt_h, yp_h))
        mae_h = mean_absolute_error(yt_h, yp_h)
        r2_h = r2_score(yt_h, yp_h)
        nse_h = nse(yt_h, yp_h)
        kge_h = kge(yt_h, yp_h)
        pbias_h = pbias(yt_h, yp_h)
        
        results[h] = {
            'RMSE': float(rmse_h),
            'MAE': float(mae_h),
            'R2': float(r2_h),
            'NSE': float(nse_h),
            'KGE': float(kge_h),
            'PBIAS': float(pbias_h)
        }
        
        print(f"{f't+{h} h':>12} | {rmse_h:>12.3f} | {mae_h:>12.3f} | {r2_h:>8.4f} | {nse_h:>8.4f} | {kge_h:>8.4f} | {pbias_h:>+9.2f}%")
        
    print("=" * 80 + "\n")
    return results


def eval_pico_crecida(y_true, y_pred, dates=None, step_idx=0, window_hours=24):
    """
    Evalúa la capacidad del modelo para capturar eventos extremos y picos de avenida
    en el conjunto de Test, calculando el Error Porcentual de Caudal Pico (PPE) y
    el Desfase Temporal del Pico (Delta T_p).
    
    Siguiendo las directrices de modelado hidrológico (Kao et al., 2020; Cui et al., 2025):
    - Identifica el pico de crecida máximo observado: Q_obs_peak = max(y_true).
    - Localiza el pico predicho por el modelo dentro de la ventana del evento: Q_sim_peak.
    - PPE (%) = 100 * (Q_sim_peak - Q_obs_peak) / Q_obs_peak
    - Delta T_p (horas) = t_sim_peak - t_obs_peak (positivo = retraso del modelo, negativo = adelanto).
    
    Args:
        y_true (np.ndarray): Serie real en escala física original (m³/s).
        y_pred (np.ndarray): Predicción en escala física original (m³/s).
        dates (pd.DatetimeIndex/Series/array, opcional): Vector de fechas horarias.
        step_idx (int, opcional): Horizonte a evaluar (0 para t+1, default).
        window_hours (int): Margen temporal alrededor del pico observado (default 24h).
        
    Returns:
        dict: Métricas del evento extremo (Q_obs_peak, Q_sim_peak, PPE, Delta_Tp, fechas/índices).
    """
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    
    if yt.ndim == 3:
        yt_step = yt[:, step_idx, 0]
        yp_step = yp[:, step_idx, 0]
    elif yt.ndim == 2:
        yt_step = yt[:, step_idx]
        yp_step = yp[:, step_idx]
    else:
        yt_step = yt.flatten()
        yp_step = yp.flatten()
        
    n_samples = len(yt_step)
    
    # Manejo opcional de fechas
    d_conv = None
    if dates is not None:
        try:
            d_conv = pd.to_datetime(dates)
            if len(d_conv) > n_samples:
                d_conv = d_conv[-n_samples:]
        except Exception:
            d_conv = None
            
    # 1. Pico máximo observado
    idx_obs_peak = int(np.argmax(yt_step))
    q_obs_peak = float(yt_step[idx_obs_peak])
    
    # 2. Ventana de búsqueda para el pico predicho correspondiente
    w_start = max(0, idx_obs_peak - window_hours)
    w_end = min(n_samples, idx_obs_peak + window_hours + 1)
    
    sub_yp = yp_step[w_start:w_end]
    idx_sim_relative = int(np.argmax(sub_yp))
    idx_sim_peak = w_start + idx_sim_relative
    q_sim_peak = float(yp_step[idx_sim_peak])
    
    # Predicción exacta en la misma hora del pico observado
    q_sim_at_obs_time = float(yp_step[idx_obs_peak])
    
    # 3. Métricas
    # PPE (%) = 100 * (Q_sim_peak - Q_obs_peak) / Q_obs_peak
    ppe_pct = float(100.0 * (q_sim_peak - q_obs_peak) / q_obs_peak) if q_obs_peak > 0 else 0.0
    
    # Desfase temporal (Delta T_p en horas)
    # Delta T_p = t_sim - t_obs: > 0 indica que el pico predicho llega con retraso; < 0 indica adelanto
    delta_tp_hours = int(idx_sim_peak - idx_obs_peak)
    
    date_obs_str = str(d_conv[idx_obs_peak]) if d_conv is not None else f"Índice {idx_obs_peak}"
    date_sim_str = str(d_conv[idx_sim_peak]) if d_conv is not None else f"Índice {idx_sim_peak}"
    
    print("\n" + "=" * 70)
    print(f"{'EVALUACIÓN DE EVENTO EXTREMO / CRECIDA MÁXIMA DE TEST':^70}")
    print("=" * 70)
    print(f"  • Horizonte evaluado:                t+{step_idx + 1} h")
    print(f"  • Caudal pico observado (Q_obs):     {q_obs_peak:.2f} m³/s  ({date_obs_str})")
    print(f"  • Caudal pico predicho (Q_sim):      {q_sim_peak:.2f} m³/s  ({date_sim_str})")
    print(f"  • Predicción en instante del pico:   {q_sim_at_obs_time:.2f} m³/s")
    print(f"  • Error Porcentual de Pico (PPE):    {ppe_pct:+.2f}%")
    timing_desc = f"{delta_tp_hours:+d} h ({'retraso' if delta_tp_hours > 0 else ('adelanto' if delta_tp_hours < 0 else 'sincronización exacta')})"
    print(f"  • Desfase temporal pico (ΔTp):       {timing_desc}")
    print("=" * 70 + "\n")
    
    return {
        'horizon_step': step_idx + 1,
        'q_obs_peak': q_obs_peak,
        'q_sim_peak': q_sim_peak,
        'q_sim_at_obs_time': q_sim_at_obs_time,
        'ppe_pct': ppe_pct,
        'delta_tp_hours': delta_tp_hours,
        'idx_obs_peak': idx_obs_peak,
        'idx_sim_peak': idx_sim_peak,
        'date_obs_peak': date_obs_str,
        'date_sim_peak': date_sim_str
    }


def get_gpu_power():
    """
    Obtiene el consumo de potencia instantáneo de la GPU RTX 4090 (en vatios) vía nvidia-smi.
    
    Returns:
        float: Potencia medida en vatios (W), o 0.0 ante cualquier fallo.
    """
    try:
        res = subprocess.check_output([
            'nvidia-smi',
            '--query-gpu=power.draw',
            '--format=csv,noheader,nounits'
        ]).decode('utf-8').strip()
        return float(res)
    except Exception:
        return 0.0


def get_gpu_vram_usage():
    """
    Obtiene el uso de VRAM actual (en MiB) y el total (en MiB) de la GPU vía nvidia-smi.
    
    Returns:
        tuple: (used_mib, total_mib) o (0.0, 1.0) ante cualquier fallo.
    """
    try:
        res = subprocess.check_output([
            'nvidia-smi',
            '--query-gpu=memory.used,memory.total',
            '--format=csv,noheader,nounits'
        ]).decode('utf-8').strip()
        parts = res.split(',')
        used = float(parts[0].strip())
        total = float(parts[1].strip())
        return used, total
    except Exception:
        return 0.0, 1.0


class GPUMonitorThread(threading.Thread):
    """
    Monitor asíncrono continuo de telemetría de hardware (Estrategia B).
    Ejecuta un hilo en segundo plano que sondea la GPU (potencia en Watts y VRAM en MiB/%)
    a intervalos fijos (por defecto 1.0s) sin bloquear ni ralentizar la GPU ni el bucle de PyTorch.
    Permite persistir los registros a CSV y extraer las estadísticas consolidadas.
    """
    def __init__(self, interval_sec=1.0):
        super().__init__(daemon=True)
        self.interval = interval_sec
        self.running = True
        self.records = []
        self.start_time = None

    def run(self):
        self.start_time = time.time()
        while self.running:
            now = time.time()
            elapsed = now - self.start_time
            p = get_gpu_power()
            used, total = get_gpu_vram_usage()
            pct = (used / total * 100.0) if total > 0 else 0.0
            
            # Memoria nativa de PyTorch si CUDA está activo
            py_alloc = (torch.cuda.memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
            py_res = (torch.cuda.memory_reserved() / (1024 ** 2)) if torch.cuda.is_available() else 0.0

            self.records.append({
                'timestamp': datetime.fromtimestamp(now).strftime('%Y-%m-%d %H:%M:%S.%f')[:-3],
                'elapsed_seconds': round(elapsed, 2),
                'power_watts': round(p, 2),
                'vram_used_mib': round(used, 2),
                'vram_total_mib': round(total, 2),
                'vram_pct': round(pct, 2),
                'pytorch_allocated_mib': round(py_alloc, 2),
                'pytorch_reserved_mib': round(py_res, 2)
            })
            time.sleep(self.interval)

    def stop(self):
        self.running = False

    def save_to_csv(self, output_csv_path):
        """
        Guarda los registros continuos de telemetría en un archivo CSV dentro
        de la carpeta del experimento.
        """
        if not self.records:
            return None
        output_path = Path(output_csv_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df_log = pd.DataFrame(self.records)
        df_log.to_csv(output_path, index=False)
        print(f"Registro de telemetría continua guardado en: {output_path}")
        return str(output_path)


def graficar_correlacion_filtrada(df, caso, results_dir, core_features=None):
    """
    Genera y guarda la matriz de correlación filtrada (solo variables físicas principales).
    
    Args:
        df (pd.DataFrame): DataFrame con los datos.
        caso (str): Nombre del caso.
        results_dir (str/Path): Directorio para guardar el gráfico.
        core_features (list, opcional): Lista de columnas core a incluir. Si es None, filtra automáticamente.
    """
    fig, ax = plt.subplots(figsize=(14, 10))
    if core_features is None:
        core_features = [
            c for c in df.columns 
            if not ('_lag_' in c or '_roll_' in c or '_diff_' in c or 'flag_' in c or 'is_' in c)
        ]
    corr = df[core_features].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                center=0, square=True, linewidths=0.5, ax=ax,
                annot_kws={'size': 8})
    ax.set_title(f'Matriz de correlación (Variables Físicas Principales) — {caso}')
    plt.tight_layout()
    os.makedirs(results_dir, exist_ok=True)
    plt.savefig(Path(results_dir) / f'{caso}_correlacion_filtrada.png', dpi=150, bbox_inches='tight')
    plt.show()


def graficar_curva_aprendizaje(history, caso, input_length, output_length, hidden_dim, num_layers, results_dir, loss_label="RMSE normalizado"):
    """
    Genera y guarda la curva de aprendizaje (pérdida y R²) durante el entrenamiento.
    
    Args:
        history (dict): Historial con listas de pérdidas y métricas.
        caso (str): Nombre del caso.
        input_length (int): Longitud de entrada.
        output_length (int): Longitud de salida.
        hidden_dim (int): Dimensión oculta de la LSTM.
        num_layers (int): Capas de la LSTM.
        results_dir (str/Path): Directorio para guardar el gráfico.
        loss_label (str): Etiqueta de la pérdida mostrada en la curva.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    axes[0].plot(history['train_loss'], label='Train')
    axes[0].plot(history['val_loss'], label='Val')
    axes[0].set_title(f'Curva de pérdida ({loss_label})')
    axes[0].set_xlabel('Época')
    axes[0].set_ylabel(loss_label)
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history['train_r2'], label='Train')
    axes[1].plot(history['val_r2'], label='Val')
    axes[1].set_title('R² durante entrenamiento')
    axes[1].set_xlabel('Época')
    axes[1].set_ylabel('R²')
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.suptitle(f'{caso} — H{input_length} O{output_length} hd{hidden_dim} nl{num_layers}')
    plt.tight_layout()
    os.makedirs(results_dir, exist_ok=True)
    plt.savefig(Path(results_dir) / f'{caso}_curva_aprendizaje.png', dpi=150, bbox_inches='tight')
    plt.show()


def graficar_diagnostico_target(df, target_col, caso, results_dir):
    """
    Genera y guarda la visualización diagnóstica de la variable objetivo (serie temporal e histograma).
    
    Args:
        df (pd.DataFrame): DataFrame con los datos.
        target_col (str): Nombre de la columna objetivo.
        caso (str): Nombre del caso (e.g. 'Caso_1').
        results_dir (str/Path): Directorio para guardar el gráfico.
    """
    fig, axes = plt.subplots(2, 1, figsize=(16, 8))
    axes[0].plot(df[target_col].values, linewidth=0.5, color='steelblue')
    axes[0].set_title(f'Serie temporal completa — {target_col}')
    axes[0].set_ylabel('Caudal (m³/s)')
    axes[0].grid(alpha=0.3)
    
    axes[1].hist(df[target_col].values, bins=100, color='steelblue', edgecolor='white', alpha=0.8)
    axes[1].set_title(f'Distribución — {target_col}')
    axes[1].set_xlabel('Caudal (m³/s)')
    axes[1].set_ylabel('Frecuencia')
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    os.makedirs(results_dir, exist_ok=True)
    plt.savefig(Path(results_dir) / f'{caso}_EDA_target.png', dpi=150, bbox_inches='tight')
    plt.show()


def graficar_distribucion_error(y_ts_orig, pred_ts_orig, caso, results_dir):
    """
    Genera y guarda el histograma del error residual y la serie temporal del error en Test.
    
    Args:
        y_ts_orig (np.ndarray): Valores reales des-normalizados.
        pred_ts_orig (np.ndarray): Predicciones des-normalizadas.
        caso (str): Nombre del caso.
        results_dir (str/Path): Directorio de guardado.
    """
    error_ts = (pred_ts_orig - y_ts_orig).flatten()

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    axes[0].hist(error_ts, bins=100, color='steelblue', edgecolor='white', alpha=0.8)
    axes[0].axvline(x=0, color='red', linestyle='--')
    axes[0].set_title('Distribución del error (Test)')
    axes[0].set_xlabel('Error (m³/s)')

    axes[1].plot(error_ts[:500], linewidth=0.5, color='steelblue')
    axes[1].axhline(y=0, color='red', linestyle='--')
    axes[1].set_title('Error temporal (primeros 500 pasos del test)')
    axes[1].set_ylabel('Error (m³/s)')

    plt.tight_layout()
    os.makedirs(results_dir, exist_ok=True)
    plt.savefig(Path(results_dir) / f'{caso}_distribucion_del_error.png', dpi=150, bbox_inches='tight')
    plt.show()


def graficar_ejemplo_multistep(y_ts_orig, pred_ts_orig, output_length, caso, results_dir, idx=None):
    """
    Dibuja un ejemplo comparativo de predicción multi-step frente al valor real en test.
    
    Args:
        y_ts_orig (np.ndarray): Valores reales des-normalizados (N_seq, output_length, 1).
        pred_ts_orig (np.ndarray): Predicciones des-normalizadas (N_seq, output_length, 1).
        output_length (int): Longitud del horizonte predictivo.
        caso (str): Nombre del caso.
        results_dir (str/Path): Directorio de guardado.
        idx (int, opcional): Índice de la secuencia. Si es None, selecciona la secuencia intermedia.
    """
    if idx is None:
        idx = len(y_ts_orig) // 2

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(range(output_length), y_ts_orig[idx, :, 0], 'bo-', label='Real', markersize=4)
    ax.plot(range(output_length), pred_ts_orig[idx, :, 0], 'rs--', label='Predicción', markersize=4)
    ax.set_title(f'Ejemplo multi-step — Secuencia #{idx} del test')
    ax.set_xlabel(f'Horizonte (horas futuras, t+1 a t+{output_length})')
    ax.set_ylabel('Caudal (m³/s)')
    ax.legend()
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    os.makedirs(results_dir, exist_ok=True)
    plt.savefig(Path(results_dir) / f'{caso}_secuencia_del_test.png', dpi=150, bbox_inches='tight')
    plt.show()


def graficar_predicciones_por_conjunto(y_tr_orig, pred_tr_orig, y_vl_orig, pred_vl_orig, y_ts_orig, pred_ts_orig, caso, target_col, results_dir, exp_label):
    """
    Dibuja y guarda las predicciones por conjunto (Train, Val, Test) en el step t+1.
    
    Args:
        y_tr_orig, pred_tr_orig: Reales y predichos en Train.
        y_vl_orig, pred_vl_orig: Reales y predichos en Val.
        y_ts_orig, pred_ts_orig: Reales y predichos en Test.
        caso (str): Nombre del caso (e.g. 'Caso_1').
        target_col (str): Nombre del target.
        results_dir (str/Path): Directorio de guardado.
        exp_label (str): Etiqueta descriptiva del experimento.
    """
    fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=False)
    for ax, name, y_true, y_pred in [
        (axes[0], 'Train', y_tr_orig, pred_tr_orig),
        (axes[1], 'Validation', y_vl_orig, pred_vl_orig),
        (axes[2], 'Test', y_ts_orig, pred_ts_orig)
    ]:
        ax.plot(y_true[:, 0, 0], label='Real', alpha=0.7, linewidth=0.8)
        ax.plot(y_pred[:, 0, 0], label='Predicción', alpha=0.7, linewidth=0.8)
        ax.set_title(f'{name} — step t+1')
        ax.set_ylabel('Caudal (m³/s)')
        ax.legend()
        ax.grid(alpha=0.3)
    plt.suptitle(f'{caso} — {target_col} ({exp_label})', fontsize=14)
    plt.tight_layout()
    os.makedirs(results_dir, exist_ok=True)
    plt.savefig(Path(results_dir) / f'{caso}_predicciones_por_conjunto.png', dpi=150, bbox_inches='tight')
    plt.show()


def graficar_test_serie_temporal(y_ts_orig, pred_ts_orig, caso, target_col, results_dir, dates=None, exp_label='', metrics=None, step_idx=0):
    """
    Dibuja y guarda la serie temporal detallada del conjunto de Test comparando
    el valor observado (real) frente al predicho (t+1 por defecto), junto con el
    panel de residuos y caja de métricas oficiales.
    
    Args:
        y_ts_orig (np.ndarray): Valores reales de Test des-normalizados (N_seq, length, 1) o 2D/1D.
        pred_ts_orig (np.ndarray): Predicciones de Test des-normalizadas (N_seq, length, 1) o 2D/1D.
        caso (str): Nombre del caso (e.g. 'Caso_1' o 'Caso_2').
        target_col (str): Nombre de la variable objetivo.
        results_dir (str/Path): Directorio de guardado del experimento.
        dates (pd.DatetimeIndex/Series/array, opcional): Fechas correspondientes a las muestras.
        exp_label (str, opcional): Etiqueta descriptiva del experimento (e.g. 'Exp 001').
        metrics (dict, opcional): Diccionario con métricas precalculadas (RMSE, NSE, KGE, R2, PBIAS).
        step_idx (int, opcional): Índice del horizonte futuro a graficar (default 0 para t+1).
    """
    yt = np.asarray(y_ts_orig)
    yp = np.asarray(pred_ts_orig)
    
    if yt.ndim == 3:
        y_true = yt[:, step_idx, 0]
        y_pred = yp[:, step_idx, 0]
    elif yt.ndim == 2:
        y_true = yt[:, step_idx]
        y_pred = yp[:, step_idx]
    else:
        y_true = yt.flatten()
        y_pred = yp.flatten()
        
    n_samples = len(y_true)
    
    # Manejo de fechas para eje X
    use_dates = False
    x_vals = np.arange(n_samples)
    if dates is not None:
        try:
            d_conv = pd.to_datetime(dates)
            if len(d_conv) == n_samples:
                x_vals = d_conv
                use_dates = True
            elif len(d_conv) > n_samples:
                # Si se pasa df_test.index completo, alinear con las últimas n_samples
                x_vals = d_conv[-n_samples:]
                use_dates = True
        except Exception:
            use_dates = False
            x_vals = np.arange(n_samples)
            
    residuals = y_pred - y_true
    
    # Métricas para el recuadro informativo
    if metrics is not None and isinstance(metrics, dict):
        m_rmse = metrics.get('RMSE', np.sqrt(np.mean(residuals**2)))
        m_nse = metrics.get('NSE', nse(y_true, y_pred))
        m_kge = metrics.get('KGE', kge(y_true, y_pred))
        m_r2 = metrics.get('R2', metrics.get('R²', r2_score(y_true, y_pred)))
        m_pbias = metrics.get('PBIAS', pbias(y_true, y_pred))
    else:
        m_rmse = np.sqrt(np.mean(residuals**2))
        m_nse = nse(y_true, y_pred)
        m_kge = kge(y_true, y_pred)
        m_r2 = r2_score(y_true, y_pred)
        m_pbias = pbias(y_true, y_pred)
        
    box_text = (
        f"Métricas Test (t+{step_idx + 1}):\n"
        f"• RMSE: {m_rmse:.3f} m³/s\n"
        f"• NSE:  {m_nse:.4f}\n"
        f"• KGE:  {m_kge:.4f}\n"
        f"• R²:   {m_r2:.4f}\n"
        f"• PBIAS:{m_pbias:+.2f}%"
    )
    
    fig, (ax_main, ax_res) = plt.subplots(
        2, 1, figsize=(16, 8), sharex=True, 
        gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.08}
    )
    
    # ── Panel 1: Serie Temporal Real vs Predicción ──
    ax_main.plot(x_vals, y_true, label='Observado (Real)', color='#1f77b4', linewidth=1.2, alpha=0.85)
    pred_label = f'Predicción ({exp_label})' if exp_label else 'Predicción'
    ax_main.plot(x_vals, y_pred, label=pred_label, color='#d62728', linewidth=1.1, linestyle='--', alpha=0.9)
    
    ax_main.set_ylabel('Caudal (m³/s)', fontsize=11)
    title_suffix = f" ({exp_label})" if exp_label else ""
    ax_main.set_title(f'{caso} — Test: Comparativa Serie Temporal Real vs Predicción [t+{step_idx + 1}] — {target_col}{title_suffix}', fontsize=13, fontweight='bold')
    ax_main.legend(loc='upper right', framealpha=0.9)
    ax_main.grid(True, linestyle=':', alpha=0.6)
    
    # Caja de texto con métricas
    ax_main.text(
        0.015, 0.95, box_text, transform=ax_main.transAxes,
        verticalalignment='top', fontsize=10, fontfamily='monospace',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, edgecolor='#cccccc')
    )
    
    # ── Panel 2: Residuos (Error instantáneo) ──
    ax_res.plot(x_vals, residuals, color='#555555', linewidth=0.8, alpha=0.75, label='Residuo (Pred - Real)')
    ax_res.axhline(0, color='black', linestyle='--', linewidth=0.9, alpha=0.8)
    
    # Sombras para sobreestimación (rojo) y subestimación (azul)
    ax_res.fill_between(x_vals, 0, residuals, where=(residuals >= 0), color='#d62728', alpha=0.25, label='Sobreestimación (+)')
    ax_res.fill_between(x_vals, 0, residuals, where=(residuals < 0), color='#1f77b4', alpha=0.25, label='Subestimación (-)')
    
    ax_res.set_ylabel('Error (m³/s)', fontsize=10)
    ax_res.set_xlabel('Fecha' if use_dates else 'Paso temporal (horas)', fontsize=11)
    ax_res.legend(loc='lower right', fontsize=9, framealpha=0.85)
    ax_res.grid(True, linestyle=':', alpha=0.6)
    
    if use_dates:
        import matplotlib.dates as mdates
        ax_res.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        fig.autofmt_xdate()
        
    plt.tight_layout()
    os.makedirs(results_dir, exist_ok=True)
    out_file = Path(results_dir) / f'{caso}_test_serie_temporal.png'
    plt.savefig(out_file, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Gráfica de serie temporal de test guardada en: {out_file}")


def graficar_scatter_real_vs_pred(y_tr_orig, pred_tr_orig, y_vl_orig, pred_vl_orig, y_ts_orig, pred_ts_orig, caso, results_dir):
    """
    Genera y guarda el diagrama de dispersión real vs predicho en Train, Val y Test.
    
    Args:
        y_tr_orig, pred_tr_orig: Reales y predichos en Train.
        y_vl_orig, pred_vl_orig: Reales y predichos en Val.
        y_ts_orig, pred_ts_orig: Reales y predichos en Test.
        caso (str): Nombre del caso.
        results_dir (str/Path): Directorio de guardado.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for ax, name, yt, yp in [
        (axes[0], 'Train', y_tr_orig, pred_tr_orig),
        (axes[1], 'Val',   y_vl_orig, pred_vl_orig),
        (axes[2], 'Test',  y_ts_orig, pred_ts_orig)
    ]:
        yt_f, yp_f = yt.flatten(), yp.flatten()
        ax.scatter(yt_f, yp_f, alpha=0.1, s=1)
        lim = max(yt_f.max(), yp_f.max())
        ax.plot([0, lim], [0, lim], 'r--', linewidth=1, label='1:1')
        ax.set_title(f'{name} — R²={r2_score(yt_f, yp_f):.3f}')
        ax.set_xlabel('Real (m³/s)')
        ax.set_ylabel('Predicción (m³/s)')
        ax.legend()
        ax.grid(alpha=0.3)

    plt.suptitle(f'{caso} — Scatter real vs predicción')
    plt.tight_layout()
    os.makedirs(results_dir, exist_ok=True)
    plt.savefig(Path(results_dir) / f'{caso}_scatter.png', dpi=150, bbox_inches='tight')
    plt.show()


def kge(y_true, y_pred):
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    
    std_true = np.std(y_true)
    std_pred = np.std(y_pred)
    if std_true == 0 or std_pred == 0:
        return -1.0
        
    r = np.corrcoef(y_true, y_pred)[0, 1]
    if np.isnan(r):
        r = 0.0
        
    alpha = std_pred / std_true
    beta = np.mean(y_pred) / np.mean(y_true)
    
    return 1.0 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)


def nse(y_true, y_pred):
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    return 1.0 - (np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2))


def pbias(y_true, y_pred):
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    sum_true = np.sum(y_true)
    if sum_true == 0:
        return 0.0
    return 100.0 * np.sum(y_pred - y_true) / sum_true


def predict_in_batches(model, tensor_x, batch_size=1024, device='cuda'):
    """
    Genera predicciones para un tensor de entrada grande procesando por lotes para evitar saturar la memoria VRAM.
    
    Args:
        model (nn.Module): Modelo de PyTorch en evaluación.
        tensor_x (torch.Tensor): Tensores de entrada.
        batch_size (int): Tamaño del lote de inferencia.
        device (str/torch.device): Dispositivo de ejecución.
        
    Returns:
        np.ndarray: Predicciones concatenadas.
    """
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(tensor_x), batch_size):
            xb = tensor_x[i:i+batch_size].to(device)
            pred = model(xb).cpu().numpy()
            preds.append(pred)
    return np.concatenate(preds, axis=0)


def verificar_gpu():
    """
    Verifica la disponibilidad de la GPU (NVIDIA RTX 4090) y realiza una operación de prueba en CUDA.
    
    Returns:
        torch.device: Dispositivo asignado (cuda o cpu).
    """
    print(f"Versión de Python: {sys.version.split()[0]}")
    print(f"Versión de PyTorch: {torch.__version__}")

    cuda_available = torch.cuda.is_available()
    print(f"¿CUDA está disponible?: {'SÍ ✅' if cuda_available else 'NO ❌'}")

    if cuda_available:
        device_count = torch.cuda.device_count()
        current_device = torch.cuda.current_device()
        device_name = torch.cuda.get_device_name(current_device)
        device_capability = torch.cuda.get_device_capability(current_device)
        
        # Obtener memoria total de la GPU en GB
        gpu_properties = torch.cuda.get_device_properties(current_device)
        total_memory_gb = gpu_properties.total_memory / (1024 ** 3)
        
        print(f"Número de GPUs disponibles: {device_count}")
        print(f"GPU activa seleccionada: Device {current_device} -> {device_name}")
        print(f"Capacidad de cómputo CUDA: {device_capability[0]}.{device_capability[1]}")
        print(f"VRAM Total de la GPU: {total_memory_gb:.2f} GB")
        
        # Comprobar si corresponde a la RTX 4090
        if "4090" in device_name:
            print("🎉 ¡Excelente! La NVIDIA GeForce RTX 4090 está detectada y lista para entrenar.")
        else:
            print("⚠️ Advertencia: GPU detectada, pero no parece ser una RTX 4090. Nombre: ", device_name)
            
        # Test de asignación rápida de tensor en CUDA
        try:
            x = torch.randn(1000, 1000, device='cuda')
            y = torch.matmul(x, x)
            print("🚀 Test de tensor CUDA: Exitoso. Producto matricial en GPU realizado correctamente.")
            device = torch.device('cuda')
        except Exception as e:
            print(f"❌ Error al realizar operación de prueba en CUDA: {e}")
            device = torch.device('cpu')
    else:
        print("❌ CUDA no está disponible. El entrenamiento se ejecutará en CPU (extremadamente lento).")
        print("👉 Por favor, comprueba tus drivers de NVIDIA, CUDA Toolkit y que tu instalación de PyTorch esté compilada con soporte CUDA.")
        device = torch.device('cpu')

    print(f"Dispositivo asignado para el modelado: {device}")
    return device
