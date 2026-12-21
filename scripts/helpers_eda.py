#--------------------------INDICE--------------------------
"""
01. `assign_hydro_season(month)`
    *   Asigna la estacion hidrologica: "Estiaje" (jun-sep) o "Lluvias" (resto de meses).
02. `save_boxplot(series, var_name, out_dir, log_fh)`
    *   Genera y guarda un gráfico de boxplot para una variable.
03. `save_correlation_matrix(df_in, variables, title, out_dir, log_fh, filename_prefix="Fase10.1")`
    *   Genera y guarda la matriz de correlación para las variables indicadas.
04. `save_df_snapshot(df, eda_type, fase_label, results_dir)`
    *   Guarda snapshot TXT con el listado ordenado de columnas del DataFrame y sus dimensiones.
05. `save_histogram(series, var_name, out_dir, log_fh)`
    *   Genera y guarda un histograma con estimación de densidad (KDE).
06. `save_month_year_heatmap(df_in, var_name, out_dir, log_fh)`
    *   Genera y guarda un mapa de calor mes vs año (media mensual) para una variable.
07. `save_timeseries(df_in, var_name, out_dir, log_fh)`
    *   Genera y guarda una serie temporal de la variable.
08. `tee(msg, fh)`
    *   Imprime un mensaje por consola y lo escribe simultaneamente en un fichero de log.
09. `lineage_partition(index)`
    *   Asigna etiquetas fijas de partición (train, validation, test) según DatetimeIndex.
10. `lineage_initialize(frame, original_index)`
    *   Inicializa el registro sparse de linaje y captura el snapshot de partida tras el reindexado.
11. `lineage_record(state, before, after, stage, operation, reason)`
    *   Registra cambios efectivos de valores por celda preservando operaciones y procedencia.
12. `lineage_tables(state, final)`
    *   Genera tablas de resumen de linaje, balance por partición y máscara de evaluación.
13. `lineage_export(state, final, results_dir, source_path, version=None)`
    *   Exporta artefactos diagnósticos de linaje y genera manifest.json con hashes SHA-256.
14. `build_principal_export(base, quality, legacy, source, model_case, model_principal_cols, quality_roots, target_col)`
    *   Construye las tablas dl_principal.csv, diagnosticos_calidad.csv y manifest.json sin escribirlas a disco.
15. `write_principal_export(base, quality, legacy, source, export_root, run_id, model_case, model_principal_cols, quality_roots, target_col)`
    *   Valida y escribe a disco la exportación versionada asegurando la integridad del manifiesto.
"""

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

"""Funciones auxiliares para notebooks y scripts de EDA."""


def assign_hydro_season(month):
    """Asigna estación hidrológica según el mes.

    Parameters
    ----------
    month : int
        Mes del año en rango 1..12.

    Returns
    -------
    str
        "Estiaje" para junio-septiembre y "Lluvias" en caso contrario.
    """
    return "Estiaje" if month in range(6, 10) else "Lluvias"


def save_boxplot(series, var_name, out_dir, log_fh):
    """Genera y guarda un gráfico de boxplot para una variable.

    Parameters
    ----------
    series : pandas.Series
        Serie numérica a graficar.
    var_name : str
        Nombre original de la variable.
    out_dir : str
        Ruta del directorio de salida.
    log_fh : io.TextIOBase
        Handler del archivo de log.
    """
    fig, ax = plt.subplots(figsize=(9, 3.2))
    sns.boxplot(x=series.dropna(), ax=ax, color='steelblue')
    ax.set_title(f'Fase 1.1 | Boxplot — {var_name}')
    ax.set_xlabel(var_name)
    ax.grid(axis='x', alpha=0.2)
    plt.tight_layout()
    safe_var = var_name.replace('/', '_').replace('\\', '_')
    img_name = f'Fase1.1_{safe_var}_Boxplot.png'
    out_path = os.path.join(out_dir, img_name)
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    tee(f'[IMG] {img_name} guardada en {out_dir}.', log_fh)


def save_correlation_matrix(df_in, variables, title, out_dir, log_fh, filename_prefix="Fase10.1"):
    """Genera y guarda un gráfico de heatmap de la matriz de correlación para un grupo de variables.

    Parameters
    ----------
    df_in : pandas.DataFrame
        DataFrame que contiene las variables.
    variables : list of str
        Lista de variables a incluir en la correlación.
    title : str
        Título de la gráfica.
    out_dir : str
        Dirección de salida de la gráfica.
    log_fh : io.TextIOBase
        Handler del archivo de log.
    filename_prefix : str, optional
        Prefijo del nombre del fichero generado, por defecto "Fase10.1".
    """
    valid_vars = [v for v in variables if v in df_in.columns]
    if len(valid_vars) < 2:
        tee(f"[SKIP] Matriz de correlación: necesitamos al menos 2 variables válidas. Encontradas: {valid_vars}", log_fh)
        return

    # Calcular matriz de correlación de Pearson
    corr = df_in[valid_vars].corr()

    # Crear máscara para ocultar el triángulo superior (redundante) conservando la diagonal
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    # Dimensionar la figura proporcionalmente a la cantidad de variables
    fig_size = max(6, int(len(valid_vars) * 0.75))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))

    # Graficar heatmap con mapa de colores divergente y anotaciones numéricas discretas (si no son demasiadas variables)
    annot_enabled = len(valid_vars) <= 15
    sns.heatmap(
        corr,
        mask=mask,
        annot=annot_enabled,
        fmt=".2f",
        cmap='coolwarm',
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": .8},
        ax=ax
    )
    ax.set_title(title, fontsize=12, pad=15)
    plt.tight_layout()

    img_name = f'{filename_prefix}_MatrizCorrelacion.png'
    out_path = os.path.join(out_dir, img_name)
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    tee(f'[IMG] {img_name} guardada en {out_dir}.', log_fh)


def save_df_snapshot(df, eda_type, fase_label, results_dir):
    """Guarda snapshot CSV del DataFrame y TXT con listado de columnas.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame a registrar.
    eda_type : str
        Tipo de EDA ("common", "caso1", "caso2").
    fase_label : str
        Etiqueta identificadora de la fase actual.
    results_dir : str
        Directorio donde guardar los resultados.
    """
    # csv_name = f'df_{eda_type}_fase_{fase_label}.csv'
    txt_name = f'df_{eda_type}_fase_{fase_label}.txt'
    # df.to_csv(os.path.join(results_dir, csv_name))
    with open(os.path.join(results_dir, txt_name), 'w', encoding='utf-8') as fh:
        fh.write(f'Columnas del DataFrame tras Fase {fase_label}\n')
        fh.write(f'Total: {len(df.columns)} columnas | {len(df)} filas\n')
        fh.write('=' * 60 + '\n')
        for i, col in enumerate(df.columns, 1):
            fh.write(f'{i:>3}. {col}\n')
    # print(f'Snapshot Fase {fase_label}: {csv_name} ({df.shape[0]} filas x {df.shape[1]} cols)')



def save_histogram(series, var_name, out_dir, log_fh):
    """Genera y guarda un histograma con KDE para una variable.

    Parameters
    ----------
    series : pandas.Series
        Serie numérica a graficar.
    var_name : str
        Nombre original de la variable.
    out_dir : str
        Ruta del directorio de salida.
    log_fh : io.TextIOBase
        Handler del archivo de log.
    """
    fig, ax = plt.subplots(figsize=(8.5, 4))
    sns.histplot(series.dropna(), bins=40, kde=True, ax=ax, color='teal')
    ax.set_title(f'Fase 1.1 | Histograma — {var_name}')
    ax.set_xlabel(var_name)
    ax.set_ylabel('Frecuencia')
    ax.grid(alpha=0.2)
    plt.tight_layout()
    safe_var = var_name.replace('/', '_').replace('\\', '_')
    img_name = f'Fase1.1_{safe_var}_Histograma.png'
    out_path = os.path.join(out_dir, img_name)
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    tee(f'[IMG] {img_name} guardada en {out_dir}.', log_fh)


def save_month_year_heatmap(df_in, var_name, out_dir, log_fh):
    """Genera y guarda un mapa de calor mes vs año (media mensual) para una variable.

    Parameters
    ----------
    df_in : pandas.DataFrame
        DataFrame con índice de fechas.
    var_name : str
        Nombre original de la variable a analizar.
    out_dir : str
        Ruta del directorio de salida.
    log_fh : io.TextIOBase
        Handler del archivo de log.
    """
    tmp = df_in[[var_name]].copy()
    tmp = tmp.dropna()
    if tmp.empty:
        tee(f'[SKIP] {var_name} | HeatmapMesVsAnio: sin datos no nulos.', log_fh)
        return
    tmp['year'] = tmp.index.year
    tmp['month'] = tmp.index.month
    pivot = tmp.pivot_table(index='month', columns='year', values=var_name, aggfunc='mean')
    if pivot.empty:
        tee(f'[SKIP] {var_name} | HeatmapMesVsAnio: pivot vacío.', log_fh)
        return
    fig, ax = plt.subplots(figsize=(12, 4.8))
    sns.heatmap(pivot, cmap='viridis', linewidths=0.2, ax=ax)
    ax.set_title(f'Fase 1.1 | Heatmap Mes vs Año (media mensual) — {var_name}')
    ax.set_xlabel('Año')
    ax.set_ylabel('Mes')
    plt.tight_layout()
    safe_var_name = var_name.replace('/', '_').replace('\\', '_')
    img_name = f'Fase1.1_{safe_var_name}_HeatmapMesVsAnio.png'
    out_path = os.path.join(out_dir, img_name)
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    tee(f'[IMG] {img_name} guardada en {out_dir}.', log_fh)


def save_timeseries(df_in, var_name, out_dir, log_fh):
    """Genera y guarda un gráfico de línea con la evolución temporal de la variable.

    Parameters
    ----------
    df_in : pandas.DataFrame
        DataFrame con índice de fechas.
    var_name : str
        Nombre original de la variable.
    out_dir : str
        Ruta del directorio de salida.
    log_fh : io.TextIOBase
        Handler del archivo de log.
    """
    fig, ax = plt.subplots(figsize=(14, 3.8))
    ax.plot(df_in.index, df_in[var_name], linewidth=0.55, color='slateblue', alpha=0.9)
    ax.set_title(f'Fase 1.1 | Serie temporal — {var_name}')
    ax.set_xlabel('Fecha')
    ax.set_ylabel(var_name)
    ax.grid(alpha=0.2)
    plt.tight_layout()
    safe_var = var_name.replace('/', '_').replace('\\', '_')
    img_name = f'Fase1.1_{safe_var}_SerieTemporal.png'
    out_path = os.path.join(out_dir, img_name)
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    tee(f'[IMG] {img_name} guardada en {out_dir}.', log_fh)


def tee(msg, fh):
    """Imprime un mensaje y lo escribe en un fichero de log.

    Parameters
    ----------
    msg : str
        Mensaje a imprimir y registrar.
    fh : io.TextIOBase
        Handler de fichero abierto en modo texto.
    """
    print(msg)
    fh.write(msg + "\n")


def lineage_partition(index):
    """Return fixed train/validation/test labels for a DatetimeIndex.

    Parameters
    ----------
    index : pandas.DatetimeIndex
        Hourly timestamps without timezone.

    Returns
    -------
    numpy.ndarray
        Array with 'train', 'validation', or 'test' string labels.
    """
    return np.where(
        index < pd.Timestamp("2020-10-01"),
        "train",
        np.where(index < pd.Timestamp("2022-10-01"), "validation", "test"),
    )


def lineage_initialize(frame, original_index):
    """Capture source values after hourly reindex without assuming original validity.

    Parameters
    ----------
    frame : pandas.DataFrame
        Reindexed source before physical corrections.
    original_index : pandas.DatetimeIndex
        Timestamps present in the loaded combined source.

    Returns
    -------
    dict
        Initial sparse lineage state ledger.
    """
    if (
        not isinstance(frame.index, pd.DatetimeIndex)
        or frame.index.tz is not None
        or frame.index.hasnans
        or not frame.index.is_unique
        or not frame.index.is_monotonic_increasing
    ):
        raise ValueError(
            "Se requiere índice temporal ordenado, único y sin zona horaria."
        )
    # En Fase 1, Fecha/Hora ya se retiraron y aún no existen flags/calendarios.
    # Todas las columnas restantes son candidatas físicas, incluidas object
    # que Fase 4.1 puede convertir; no filtrar por el dtype previo a coerción.
    physical = frame.columns.tolist()
    source = frame[physical].copy(deep=True)
    introduced = ~source.index.isin(original_index)
    state = {"source": source, "introduced": introduced, "events": [], "stages": []}
    for col in physical:
        for operation, mask in (
            ("source_missing", source[col].isna().to_numpy() & ~introduced),
            ("introduced_by_reindex", introduced),
        ):
            if mask.any():
                state["events"].append(
                    pd.DataFrame(
                        {
                            "Datetime": source.index[mask],
                            "Variable": col,
                            "stage": "1",
                            "operation": operation,
                            "reason": "upstream_provenance_unknown",
                            "before": np.nan,
                            "after": np.nan,
                            "value_changed": False,
                        }
                    )
                )
    return state


def lineage_record(state, before, after, stage, operation, reason):
    """Append actual value changes, preserving repeated operations and unchanged NaNs.

    Parameters
    ----------
    state : dict
        Ledger returned by lineage_initialize.
    before, after : pandas.Series
        Aligned values immediately before and after an operation.
    stage, operation, reason : str
        Processing location and algorithmic provenance, not confirmed sensor quality.
    """
    if before.name != after.name or not before.index.equals(after.index):
        raise ValueError("series desalineadas al registrar una operación.")
    if before.name not in state["source"].columns:
        raise ValueError("variable física no capturada en la fuente.")
    equal = before.eq(after) | (before.isna() & after.isna())
    changed = ~equal.fillna(False)
    if changed.any():
        state["events"].append(
            pd.DataFrame(
                {
                    "Datetime": before.index[changed],
                    "Variable": before.name,
                    "stage": stage,
                    "operation": operation,
                    "reason": reason,
                    "before": before.loc[changed].to_numpy(),
                    "after": after.loc[changed].to_numpy(),
                    "value_changed": True,
                }
            )
        )


def lineage_tables(state, final):
    """Build event summaries and a provisional nullable target mask.

    Parameters
    ----------
    state : dict
        Source snapshot and sparse operation ledger.
    final : pandas.DataFrame
        Current common output, retaining the captured hourly index.

    Returns
    -------
    tuple
        (events, summary, operation_summary, mask_table, plateau_verified)
    """
    source = state["source"]
    if not final.index.equals(source.index):
        raise ValueError("el índice final difiere de la captura inicial.")
    columns = [
        "Datetime",
        "Variable",
        "stage",
        "operation",
        "reason",
        "before",
        "after",
        "value_changed",
    ]
    events = (
        pd.concat(state["events"], ignore_index=True)
        if state["events"]
        else pd.DataFrame(columns=columns)
    )
    events["event_id"] = np.arange(1, len(events) + 1)
    events["partition"] = lineage_partition(pd.DatetimeIndex(events["Datetime"]))
    events["upstream_status"] = "unknown"
    changed = events.loc[events["value_changed"].eq(True)]
    parts = lineage_partition(source.index)
    summary = []
    for col in source.columns:
        changed_index = pd.DatetimeIndex(
            changed.loc[changed.Variable.eq(col), "Datetime"]
        ).unique()
        for part in ("train", "validation", "test"):
            selected = parts == part
            index = source.index[selected]
            n = len(index)
            modified = int(index.isin(changed_index).sum())
            current = (
                final[col].reindex(index)
                if col in final
                else pd.Series(np.nan, index=index)
            )
            summary.append(
                {
                    "Variable": col,
                    "partition": part,
                    "n_rows": n,
                    "retained_in_common": col in final,
                    "n_source_missing": int(
                        (
                            source[col].isna().to_numpy()
                            & ~state["introduced"]
                            & selected
                        ).sum()
                    ),
                    "n_introduced_by_reindex": int(
                        (state["introduced"] & selected).sum()
                    ),
                    "n_modified_unique": modified,
                    "pct_modified_unique": 100 * modified / n if n else np.nan,
                    "n_operation_events": int(
                        (changed.Variable.eq(col) & changed.partition.eq(part)).sum()
                    ),
                    "n_final_nonfinite": (
                        int((~np.isfinite(current.to_numpy(dtype=float))).sum())
                        if col in final
                        else pd.NA
                    ),
                    "n_upstream_unknown": n,
                }
            )
    operation_summary = (
        events.groupby(
            ["Variable", "partition", "stage", "operation", "value_changed"],
            dropna=False,
        )
        .agg(n_events=("Datetime", "size"), n_unique_cells=("Datetime", "nunique"))
        .reset_index()
    )
    masks = []
    plateau_index = pd.date_range(
        "2022-10-08 00:00:00", "2022-10-20 19:00:00", freq="h"
    )
    pozo = "CaudalPozoRey(m3s)"
    plateau_verified = (
        pozo in source
        and plateau_index.isin(source.index).all()
        and source.loc[plateau_index, pozo].eq(2.351).all()
    )
    for target in (pozo, "CaudalEntrante1H(m3s)"):
        if target not in source or target not in final:
            continue
        modified_index = pd.DatetimeIndex(
            changed.loc[changed.Variable.eq(target), "Datetime"]
        ).unique()
        modified = source.index.isin(modified_index)
        missing = source[target].isna().to_numpy() & ~state["introduced"]
        nonfinite = ~np.isfinite(final[target].to_numpy(dtype=float))
        frozen = source.index.isin(plateau_index) & bool(
            plateau_verified and target == pozo
        )
        excluded = modified | missing | state["introduced"] | nonfinite | frozen
        mask = pd.Series(pd.NA, index=source.index, dtype="boolean")
        mask.loc[excluded] = False
        reasons = pd.Series("upstream_unknown", index=source.index)
        for flag, label in (
            (missing, "source_missing"),
            (state["introduced"], "introduced_by_reindex"),
            (modified, "modified_by_common"),
            (nonfinite, "final_nonfinite"),
            (frozen, "documented_plateau_exact_308h"),
        ):
            reasons.loc[flag] += "|" + label
        masks.append(
            pd.DataFrame(
                {
                    "Datetime": source.index,
                    "Variable": target,
                    "partition": parts,
                    "source_value": source[target].to_numpy(),
                    "final_value": final[target].to_numpy(),
                    "eval_mask_observed": mask.to_numpy(),
                    "upstream_unknown": True,
                    "source_missing": missing,
                    "introduced_by_reindex": state["introduced"],
                    "modified_by_common": modified,
                    "final_nonfinite": nonfinite,
                    "documented_plateau": frozen,
                    "reason": reasons.to_numpy(),
                }
            )
        )
    mask_table = pd.concat(masks, ignore_index=True) if masks else pd.DataFrame()
    if not mask_table.empty:
        mask_table["eval_mask_observed"] = mask_table["eval_mask_observed"].astype(
            "boolean"
        )
    return (
        events,
        pd.DataFrame(summary),
        operation_summary,
        mask_table,
        bool(plateau_verified),
    )


def lineage_export(state, final, results_dir, source_path, version=None):
    """Write a versioned diagnostic bundle with manifest last; never certify readiness.

    Parameters
    ----------
    state : dict
        Completed passive ledger.
    final : pandas.DataFrame
        Common dataframe after unchanged existing processing.
    results_dir : str or pathlib.Path
        Common results directory.
    source_path : str or pathlib.Path
        Input combined CSV, whose prior processing remains unknown.
    version : str, optional
        Unique run identifier. Existing directories are rejected.

    Returns
    -------
    pathlib.Path
        Path to the exported lineage bundle directory.
    """
    required = {"3.2", "4.1", "4.5", "4.6", "5.2", "5.3"}
    if not required.issubset(state["stages"]):
        raise ValueError(
            "faltan fases instrumentadas; reiniciar y ejecutar el cuaderno completo."
        )
    source_path = Path(source_path)
    if not source_path.is_file():
        raise ValueError(
            "la fuente declarada debe existir para registrar su hash."
        )
    if not all(c in final for c in ("CaudalPozoRey(m3s)", "CaudalEntrante1H(m3s)")):
        raise ValueError("faltan objetivos para la máscara diagnóstica.")
    tables = lineage_tables(state, final)
    events, summary, operations, mask, plateau_verified = tables
    version = version or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if not version or any(
        c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
        for c in version
    ):
        raise ValueError("identificador de versión inválido.")
    destination = Path(results_dir) / "lineage" / version
    destination.mkdir(parents=True, exist_ok=False)
    filenames = {
        "events": "lineage_events.csv",
        "summary": "lineage_summary_by_partition.csv",
        "operations": "lineage_operations_by_partition.csv",
        "mask": "eval_mask_observed_provisional.csv",
        "mask_test": "eval_mask_observed_provisional_test.csv",
        "source": "source_snapshot_after_reindex.csv",
    }
    for key, table in (
        ("events", events),
        ("summary", summary),
        ("operations", operations),
        ("mask", mask),
    ):
        table.to_csv(destination / filenames[key], index=False)
    mask.loc[mask.partition.eq("test")].to_csv(
        destination / filenames["mask_test"], index=False
    )
    state["source"].to_csv(
        destination / filenames["source"], index_label="Datetime"
    )
    source_path = Path(source_path)

    def file_hash(path):
        """Return a SHA-256 digest without loading the entire file into memory."""
        digest = hashlib.sha256()
        with open(path, "rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    manifest = {
        "schema": "diagnostic_lineage_v1",
        "version": version,
        "status": "complete",
        "ready_for_training": False,
        "mask_status": "incomplete_upstream_provenance_unknown",
        "mask_semantics": {
            "true": "not assigned without original provenance",
            "false": "known modification, absence, nonfinite or verified documented plateau",
            "null": "unknown; must be excluded from official metric pairs",
        },
        "consumer_implemented": False,
        "causality_remediated": False,
        "source_path": str(source_path.resolve()),
        "source_sha256": file_hash(source_path),
        "source_is_original_observation_certified": False,
        "train_end_exclusive": "2020-10-01 00:00:00",
        "validation_end_exclusive": "2022-10-01 00:00:00",
        "n_source_rows": len(state["source"]),
        "physical_columns": list(state["source"].columns),
        "case_catalog_join_status": "pending; summary covers all physical source columns",
        "calendars": "not source measurements; deterministic features defined in case notebooks",
        "plateau_308h_verified_in_source": plateau_verified,
        "upstream_processing_status": "unknown_for_all_cells",
        "operation_counts_overlap": True,
        "unique_modified_counts_are_union": True,
        "files": {
            key: {"name": name, "sha256": file_hash(destination / name)}
            for key, name in filenames.items()
        },
    }
    with open(destination / "manifest.json", "w", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
    return destination


def build_principal_export(base, quality, legacy, source, model_case, model_principal_cols, quality_roots, target_col):
    """Construir tablas y manifiesto sin escribir archivos.

    Parameters
    ----------
    base : pandas.DataFrame
        Captura base previa a transformaciones y poda con el catálogo principal.
    quality : pandas.DataFrame
        Captura base de las raíces diagnósticas de calidad.
    legacy : pandas.DataFrame
        Dataframe enriquecido final de la variante tabular tras el pipeline de fases.
    source : str or pathlib.Path
        Ruta del archivo fuente (df_clean.csv).
    model_case : str
        Identificador del caso ('caso1' o 'caso2').
    model_principal_cols : list of str
        Lista canónica de columnas físicas del caso.
    quality_roots : list of str
        Lista canónica de las raíces de calidad.
    target_col : str
        Nombre del objetivo del caso ('CaudalPozoRey(m3s)' o 'CaudalEntrante1H(m3s)').

    Returns
    -------
    tuple
        Matriz principal (DataFrame), diagnósticos segregados (DataFrame) y manifiesto pendiente (dict).
    """
    for label, frame in [('base', base), ('quality', quality), ('legacy', legacy)]:
        idx = frame.index
        if (not isinstance(idx, pd.DatetimeIndex) or idx.hasnans
                or not idx.is_unique or not idx.is_monotonic_increasing
                or len(idx) == 0 or not frame.columns.is_unique):
            raise ValueError(f'índice/columnas inválidos en {label}.')
    if list(base.columns) != model_principal_cols or list(quality.columns) != quality_roots:
        raise ValueError('catálogo capturado distinto del contrato.')
    if not base.index.equals(quality.index) or not legacy.index.isin(base.index).all():
        raise ValueError('índices incompatibles con la captura base.')
    principal = base.copy(deep=True)
    for label, values, period in [
        ('hour', principal.index.hour, 24.0),
        ('doy', principal.index.dayofyear, 365.25),
    ]:
        principal[f'{label}_sin'] = np.sin(2 * np.pi * values / period)
        principal[f'{label}_cos'] = np.cos(2 * np.pi * values / period)
    diagnostics = quality.copy(deep=True)
    descendants = {}
    for col in legacy.columns:
        parent = next((root for root in quality_roots if col.startswith(root + '_')), None)
        if parent is not None:
            diagnostics[col] = legacy[col].reindex(base.index)
            descendants[col] = parent
    entries = []
    for col in principal.columns:
        calendar = col in ['hour_sin', 'hour_cos', 'doy_sin', 'doy_cos']
        entries.append({
            'name': col, 'artifact': 'dl_principal.csv',
            'role': 'calendar' if calendar else ('target_and_history' if col == target_col else 'observed_input'),
            'units': 'dimensionless' if calendar else col.rsplit('(', 1)[1].rstrip(')'),
            'parents': ['Datetime'] if calendar else [col],
            'transformation': ('sin/cos; hour/24 or dayofyear/365.25' if calendar else 'identity_from_processed_common'),
            'availability': 'known_calendar' if calendar else 'CAUSAL_PENDING',
            'null_count': int(principal[col].isna().sum()),
        })
    for col in diagnostics.columns:
        derived = col in descendants
        entries.append({
            'name': col, 'artifact': 'diagnosticos_calidad.csv', 'role': 'qualitydiagnostic',
            'units': 'dimensionless', 'parents': [descendants.get(col, col)],
            'transformation': col[len(descendants[col]) + 1:] if derived else 'identity_from_processed_common',
            'availability': 'retrospective_not_operational',
            'captured_after_legacy_row_trim': derived,
            'null_count_at_capture': int((legacy[col] if derived else quality[col]).isna().sum()),
            'newly_missing_due_to_reindex': int((~base.index.isin(legacy.index)).sum()) if derived else 0,
            'null_count': int(diagnostics[col].isna().sum()),
        })
    manifest = {
        'schema_version': 'dl_export_v1', 'case': model_case, 'source': str(source),
        'source_state': 'processed_common; upstream_causality_pending',
        'status': 'prepared', 'ready_for_training': False,
        'evaluation_mask_status': 'pending', 'causality_status': 'pending',
        'legacy_selector_status': 'date_cutoff_2020_implemented_upstream_causality_pending',
        'not_used_for_principal': True,
        'ordered_columns': {'dl_principal.csv': list(principal.columns),
                            'diagnosticos_calidad.csv': list(diagnostics.columns)},
        'index_name': 'Datetime', 'n_rows': len(base),
        'start_inclusive': str(base.index[0]), 'end_inclusive': str(base.index[-1]),
        'columns': entries,
        'protocol': {'train_end_inclusive': '2020-09-30 23:00:00',
                     'validation_start_inclusive': '2020-10-01 00:00:00',
                     'validation_end_inclusive': '2022-09-30 23:00:00',
                     'test_start_inclusive': '2022-10-01 00:00:00',
                     'test_end_inclusive': '2024-11-24 23:00:00',
                     'horizon_hours': 24, 'target': target_col,
                     'target_transform': 'cbrt; deferred_to_model_preparation_once'},
    }
    principal.index.name = diagnostics.index.name = 'Datetime'
    json.dumps(manifest, allow_nan=False)
    return principal, diagnostics, manifest


def write_principal_export(base, quality, legacy, source, export_root, run_id,
                           model_case, model_principal_cols, quality_roots, target_col):
    """Validar y escribir una versión nueva, con manifiesto al final.

    Parameters
    ----------
    base : pandas.DataFrame
        Captura base previa a transformaciones y poda con el catálogo principal.
    quality : pandas.DataFrame
        Captura base de las raíces diagnósticas de calidad.
    legacy : pandas.DataFrame
        Dataframe enriquecido final de la variante tabular tras el pipeline de fases.
    source : str or pathlib.Path
        Ruta del archivo fuente (df_clean.csv).
    export_root : str or pathlib.Path
        Directorio raíz donde se crean las versiones de exportación (ej. results/caso1/exports).
    run_id : str
        Identificador temporal de la ejecución en formato UTC.
    model_case : str
        Identificador del caso ('caso1' o 'caso2').
    model_principal_cols : list of str
        Lista canónica de columnas físicas del caso.
    quality_roots : list of str
        Lista canónica de las raíces de calidad.
    target_col : str
        Nombre del objetivo del caso ('CaudalPozoRey(m3s)' o 'CaudalEntrante1H(m3s)').

    Returns
    -------
    pathlib.Path
        Directorio creado; solo un manifiesto con status=complete acredita finalización.
    """
    principal, diagnostics, manifest = build_principal_export(
        base=base, quality=quality, legacy=legacy, source=source,
        model_case=model_case, model_principal_cols=model_principal_cols,
        quality_roots=quality_roots, target_col=target_col
    )
    if not run_id or Path(run_id).name != run_id or run_id in ('.', '..'):
        raise ValueError('identificador de versión inválido.')
    destination = Path(export_root) / run_id
    manifest['run_id'] = run_id
    manifest['status'] = 'complete'
    payload = json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False)
    destination.mkdir(parents=True, exist_ok=False)
    principal.to_csv(destination / 'dl_principal.csv')
    diagnostics.to_csv(destination / 'diagnosticos_calidad.csv')
    with (destination / 'manifest.json').open('x', encoding='utf-8') as handle:
        handle.write(payload)
    return destination
