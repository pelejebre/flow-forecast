#--------------------------INDICE--------------------------
"""
01. `_resolve_env_path(path_value)`
    *   Resuelve rutas relativas de entorno respecto a RUTA_BASE o ruta actual.
02. `audit_csv_nan_values(file_path: str)`
    *   Analiza un CSV para detectar valores vacíos o NaN en todas las columnas.
03. `create_hourly_timescale_csv(output_folder, name_file, start_date, end_date)`
    *   Genera un archivo CSV con una escala temporal horaria entre dos fechas dadas.
04. `csv_to_kml(csv_input_path, kml_output_path, name_col, lat_col, lon_col, delimiter, encoding)`
    *   Convierte un archivo CSV con coordenadas geográficas a un archivo KML.
05. `eda_graphics(csv_filepath, column_to_plot)`
    *   Genera varios gráficos (boxplot, histograma, heatmap) para una columna.
06. `eda_matrix_correlation(input_csv)`
    *   Calcula y muestra una matriz de correlación para las columnas numéricas.
07. `eda_statistics_data(historico_final_path)`
    *   Carga un archivo CSV histórico y muestra estadísticas descriptivas.
08. `ERA5_calculate_max_by_date_and_time(folder_csv, file_name)`
    *   Calcula máximo por Fecha/Hora para un parámetro ERA5 y genera `*_maximo.csv`.
09. `ERA5_calculate_mean_by_date_and_time(folder_csv, file_name)`
    *   Calcula media por Fecha/Hora para un parámetro ERA5 y genera `*_medio.csv`.
10. `ERA5_merge_copernicus_files(folder_csv, archivo_historico_COPERICUS)`
    *   Fusiona CSVs de parámetros ERA5 (medios/máximos) en un histórico único.
11. `ERA5_process_downloaded_data(output_folder_ANALISIS, start_date, end_date)`
    *   Procesa GRIB ERA5 descargados y actualiza CSV por parámetro en la carpeta de análisis.
12. `extraction_ERA5(client, parametro)`
    *   Descarga datos ERA5 para un parámetro y múltiples años (2012-2024).
13. `extraction_ERA5_x_year(client, parametro, anio)`
    *   Descarga datos ERA5 para un parámetro y un año específico.
14. `extraction_ERA5_x_year_and_month(client, parametro, anio, mes)`
    *   Descarga datos ERA5 para un parámetro, año y mes específicos.
15. `fill_missing_data_ffill_df(df, ...)`
    *   Rellena faltantes con forward fill (ffill) sobre un DataFrame.
16. `HISVAR_CaudalEntrante6H_calculada_df(df)`
    *   Calcula el caudal entrante promedio de las últimas 6 horas sobre un DataFrame.
17. `HISVAR_update_historical(historico_path, folder_path)`
    *   Actualiza el archivo histórico HISVAR con nuevos datos horarios de múltiples CSV.
18. `normalize_string(text)`
    *   Normaliza caracteres especiales en una cadena de texto (tildes, espacios, etc.).
19. `SAIH_adapt_date_and_time(folder_path, start_date, end_date)`
    *   Normaliza y filtra fecha/hora en archivos SAIH tratados.
20. `SAIH_calculate_15min_means(input_file, output_file, start_date, end_date)`
    *   Calcula medias horarias a partir de CSVs quinceminutales SAIH.
21. `SAIH_combine_hourly_csv_files(folder_path)`
    *   Combina horizontalmente archivos `*_tratado_horario.csv` en `_Histórico SAIH.csv`.
22. `SAIH_count_records(folder_path)`
    *   Comprueba que los archivos `*_tratado_horario.csv` tienen el mismo número de registros y lanza la combinación.
23. `SAIH_replace_negatives_with_zero_df(df, column_name)`
    *   Reemplaza los valores negativos en una columna específica por 0 (operación sobre DataFrame en memoria).
"""

#--------------------------IMPORTACIONES----------------------------------
import os
import csv
import glob
import numpy as np
import pandas as pd
import re # Para extraer metadata de forma más robusta
import pygrib
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import traceback
from IPython.display import display
from scipy import stats
from dotenv import load_dotenv
from statsmodels.tsa.seasonal import STL, seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from unidecode import unidecode # Para normalizar caracteres especiales
from xml.etree.ElementTree import Element, SubElement, ElementTree
from datetime import datetime

#--------------------------VARIABLES----------------------------------
# Cargamos las variables de entorno desde el archivo .env
load_dotenv()

# --- Leer la ruta de datos desde la variable de entorno RUTA_DATOS ---
ruta_data_global = os.getenv("RUTA_DATOS")
ruta_base_global = os.getenv("RUTA_BASE")

# --- Configuración global de CSV ---
CSV_SEPARATOR = ';'
CSV_DECIMAL = '.'
CSV_THOUSANDS = ','
CSV_ENCODING = 'utf-8'
CSV_NA_VALUES = [
    '', '#N/A', '#N/A N/A', '#NA', '-1.#IND', '-1.#QNAN',
    '-NaN', '-nan', '1.#IND', '1.#QNAN', '<NA>', 'N/A',
    'NA', 'NULL', 'NaN', 'n/a', 'nan', 'null'
]
CSV_KEEP_DEFAULT_NA = True
CSV_LOW_MEMORY = False


#--------------------------FUNCIONES----------------------------------


def _resolve_env_path(path_value):
    """Resuelve rutas relativas de entorno respecto a RUTA_BASE o ruta actual."""
    if not path_value:
        return None
    if os.path.isabs(path_value):
        return path_value
    if ruta_base_global:
        return os.path.join(ruta_base_global, path_value)
    return os.path.abspath(path_value)

def audit_csv_nan_values(file_path: str) -> None:
    """
    Analiza un CSV para detectar valores vacíos o NaN
    en todas las columnas, mostrando su tipo y frecuencia.

    Args:
        file_path (str): Ruta al archivo CSV (separador ';', decimal '.')
    """
    print(f"🔍 Analizando archivo: {file_path}\n")
    print("="*60)
    
    try:
        df_raw = pd.read_csv(file_path, delimiter=';', decimal='.', thousands=',', keep_default_na=True)
        
        numeric_cols = df_raw.columns[2:]
        results = []
        
        for col in numeric_cols:
            nan_count = df_raw[col].isna().sum()
            if df_raw[col].dtype == 'object':
                mask = df_raw[col].isin(["", " ", "N/A", "n/a", "nan", "NaN", ".", "-"])
                str_empty_count = mask.sum()
            else:
                str_empty_count = 0
                
            total_empty = nan_count + str_empty_count
            total_rows = len(df_raw)
            pct_empty = (total_empty / total_rows) * 100 if total_rows else 0
            
            results.append({
                'Columna': col,
                'Tipo_Dato': str(df_raw[col].dtype),
                'NaN (Lógico)': nan_count,
                'Cadenas Vacías/Errores': str_empty_count,
                'Total Vacíos': total_empty,
                '% Vacío': f"{pct_empty:.2f}%"
            })
            
            if total_empty > 0:
                print(f"⚠️  Columna: '{col}'")
                print(f"   - Tipo: {df_raw[col].dtype}")
                print(f"   - NaN lógicos: {nan_count}")
                print(f"   - Cadenas vacías/errores: {str_empty_count}")
                print(f"   - % Total vacío: {pct_empty:.2f}%")
                if str_empty_count > 0:
                    unique_errors = df_raw[col][df_raw[col].isin(["", " ", "N/A", "nan"])].unique()
                    print(f"   - Ejemplos de entradas extrañas: {unique_errors}")
                print("-" * 40)
        
        if results:
            df_summary = pd.DataFrame(results)
            print("\n📊 RESUMEN DE VALORES FALTANTES POR COLUMNA:")
            display(df_summary)
        else:
            print("\n✅ No se encontraron valores vacíos en las columnas de caudal.")
            
    except FileNotFoundError:
        print(f"❌ El archivo {file_path} no fue encontrado.")
    except Exception as e:
        print(f"❌ Error al analizar el archivo: {e}")


def create_hourly_timescale_csv(output_folder, 
                               name_file,
                               start_date,
                               end_date
                               ):
    
    date_range = pd.date_range(start=start_date, end=end_date, freq='D')

    # Generar todas las combinaciones de fechas y horas
    hours = list(range(24))
    data = [{"Fecha": date.strftime("%d/%m/%Y"), "Hora": hour} for date in date_range for hour in hours]

    # Crear DataFrame
    df_historico = pd.DataFrame(data)

    # Ruta de salida
    output_file_path = f"{output_folder}{name_file}.csv"

    # Guardar el archivo en formato CSV
    df_historico.to_csv(output_file_path, sep=CSV_SEPARATOR, index=False, encoding=CSV_ENCODING)

    print(f"Archivo '{name_file}' generado y guardado en: '{output_folder}'")


# Función para convertir un archivo CSV a KML
def csv_to_kml(csv_input_path, kml_output_path, name_col='Punto', lat_col='Latitud', lon_col='Longitud', delimiter=CSV_SEPARATOR, encoding=CSV_ENCODING):
    """
    Convierte un archivo CSV con coordenadas geográficas a un archivo KML.

    Args:
        csv_input_path (str): Ruta al archivo CSV de entrada.
        kml_output_path (str): Ruta donde se guardará el archivo KML de salida.
        name_col (str): Nombre de la columna para el nombre del punto en el KML. Por defecto 'Punto'.
        lat_col (str): Nombre de la columna de latitud en el CSV. Por defecto 'Latitud'.
        lon_col (str): Nombre de la columna de longitud en el CSV. Por defecto 'Longitud'.
        delimiter (str): Delimitador del archivo CSV. Por defecto ','.
        encoding (str): Codificación del archivo CSV. Por defecto la definida en configuración global.

    Returns:
        bool: True si la conversión fue exitosa, False en caso contrario.
    """
    print(f"Iniciando conversión de '{csv_input_path}' a '{kml_output_path}'...")

    if not os.path.exists(csv_input_path):
        print(f"Error: El archivo CSV de entrada no existe: {csv_input_path}")
        return False

    coordenadas = []

    try:
        with open(csv_input_path, mode='r', encoding=encoding, newline='') as file:
            reader = csv.DictReader(file, delimiter=delimiter)
            if not all(col in reader.fieldnames for col in [lat_col, lon_col, name_col]):
                print(f"Error: El CSV debe contener las columnas '{name_col}', '{lat_col}', '{lon_col}'. Columnas encontradas: {reader.fieldnames}")
                return False

            for i, row in enumerate(reader):
                try:
                    lat = float(str(row[lat_col]).replace(',', '.'))
                    lon = float(str(row[lon_col]).replace(',', '.'))
                    name = row[name_col]
                    coordenadas.append({'name': name, 'lat': lat, 'lon': lon})
                except (ValueError, KeyError) as e:
                    print(f"Advertencia: Error al procesar la fila {i+1} del CSV: {e}. Saltando fila.")
                    continue # Salta a la siguiente fila si hay error de conversión o falta una clave

    except FileNotFoundError:
        print(f"Error: No se pudo encontrar el archivo CSV: {csv_input_path}")
        return False
    except Exception as e:
        print(f"Error al leer el archivo CSV '{csv_input_path}': {e}")
        return False

    if not coordenadas:
        print("Error: No se encontraron coordenadas válidas en el archivo CSV.")
        return False

    # Crear la estructura KML
    kml_root = Element('kml', xmlns="http://www.opengis.net/kml/2.2")
    document = SubElement(kml_root, 'Document')

    for coord in coordenadas:
        placemark = SubElement(document, 'Placemark')
        name_elem = SubElement(placemark, 'name')
        name_elem.text = coord['name']
        point = SubElement(placemark, 'Point')
        coordinates_elem = SubElement(point, 'coordinates')
        # Formato KML: longitud,latitud,altitud (usamos 0 para altitud)
        coordinates_elem.text = f'{coord["lon"]},{coord["lat"]},0'

    # Escribir el archivo KML
    try:
        tree = ElementTree(kml_root)
        # Usar 'utf-8' es estándar para KML
        tree.write(kml_output_path, encoding=CSV_ENCODING, xml_declaration=True)
        print(f"Archivo KML generado exitosamente: {kml_output_path}")
        return True
    except IOError as e:
        print(f"Error al escribir el archivo KML '{kml_output_path}': {e}")
        return False
    except Exception as e:
        print(f"Error inesperado al generar el archivo KML: {e}")
        return False

'''EN PRINCIPIO NOS QUEDAMOS CON eda_statistics_data
def csv_statistics(csv_filepath):
    """
    Lee un archivo CSV, realiza conversiones de tipo de datos e imprime estadísticas descriptivas.
    
    Args:
        csv_filepath (str): La ruta al archivo CSV de entrada.
    
    Returns:
        pandas.DataFrame o None: El DataFrame procesado con los tipos de datos correctos,
                                    o None si el archivo no pudo ser procesado.
    """
    print(f"\n--- Generating Statistics for: {csv_filepath} ---")
    df_eda = None # Initialize df_eda to None
    try:
        df_eda = pd.read_csv(
            csv_filepath, # Use the function argument here
            delimiter=';',
            decimal='.',
            na_values=['', '#N/A', '#N/A N/A', '#NA', '-1.#IND', '-1.#QNAN', '-NaN', '-nan', '1.#IND', '1.#QNAN', '<NA>', 'N/A', 'NA', 'NULL', 'NaN', 'n/a', 'nan', 'null'],
            keep_default_na=True
        )
        print(f"Archivo cargado: {csv_filepath}")

    except FileNotFoundError:
        print(f"Error: No se encontró el archivo en {csv_filepath}")
        return None # Return None if file not found
    except Exception as e: # Captura otros posibles errores de lectura
        print(f"Error al leer el archivo CSV: {e}")
        return None # Return None on other read errors


    # Preparar los datos
    if df_eda is not None:
        # Convertir 'Fecha' a datetime usando el formato correcto yyyy-mm-dd
        if 'Fecha' in df_eda.columns:
            df_eda['Fecha'] = pd.to_datetime(df_eda['Fecha'], format='%Y-%m-%d', errors='coerce')

            # Verificar si hubo errores en la conversión de fecha
            if df_eda['Fecha'].isnull().any():
                print("Advertencia: Algunas fechas no pudieron ser convertidas. Revisa el archivo CSV por formatos inconsistentes.")
                # Podrías querer inspeccionar las filas problemáticas:
                # print(df_eda[df_eda['Fecha'].isnull()])
        else:
             print("Advertencia: Columna 'Fecha' no encontrada.")


        # Convertir columnas numéricas (desde la 3ª hasta la última)
        if len(df_eda.columns) > 2:
            columnas_a_convertir = df_eda.columns[2:]
            for col in columnas_a_convertir:
                # Solo intentar convertir si la columna existe y es de tipo 'object'
                if col in df_eda.columns and df_eda[col].dtype == 'object':
                     df_eda[col] = pd.to_numeric(df_eda[col], errors='coerce') # errors='coerce' convierte inválidos a NaT/NaN
        else:
            print("Advertencia: No hay suficientes columnas (se requieren > 2) para la conversión numérica automática.")


        # Mostrar información general
        fecha_inicio = pd.NaT # Default to NaT
        fecha_fin = pd.NaT    # Default to NaT
        if 'Fecha' in df_eda.columns and not df_eda['Fecha'].isnull().all():
             fecha_inicio = df_eda['Fecha'].min()
             fecha_fin = df_eda['Fecha'].max()

        total_registros = len(df_eda)

        print("\n--- Información General ---")
        # Asegurarse de que las fechas no sean NaT antes de formatear
        print(f"Fecha de inicio: {fecha_inicio.strftime('%Y-%m-%d') if pd.notna(fecha_inicio) else fecha_inicio}")
        print(f"Fecha de fin: {fecha_fin.strftime('%Y-%m-%d') if pd.notna(fecha_fin) else fecha_fin}")
        print(f"Número total de registros: {total_registros}")

        # Mostrar tipos de datos de todas las columnas (después de conversiones)
        print("\n--- Tipos de Datos (después de conversiones) ---")
        print(df_eda.dtypes)

        # Seleccionar columnas para estadísticas (excluyendo 'Fecha' y 'Hora')
        columnas_para_stats = [col for col in df_eda.columns if col not in ['Fecha', 'Hora']]

        # Calcular estadísticas descriptivas principales
        if columnas_para_stats:
            print("\n--- Estadísticas Descriptivas ---")
            # Copiar solo las columnas relevantes para estadísticas
            df_stats = df_eda[columnas_para_stats].copy()

            # Asegurarse de que las columnas sean numéricas antes de describe()
            for col in df_stats.columns:
                 if not pd.api.types.is_numeric_dtype(df_stats[col]):
                    df_stats[col] = pd.to_numeric(df_stats[col], errors='coerce')

            # Seleccionar solo las que AHORA son numéricas
            df_numeric_stats = df_stats.select_dtypes(include=np.number)

            if not df_numeric_stats.empty:
                estadisticas = df_numeric_stats.describe()

                # Seleccionar y renombrar las estadísticas solicitadas
                stats_index_map = {'mean': 'MEAN', 'min': 'MIN', '25%': '0,25', '50%': '0,5', '75%': '0,75', 'max': 'MAX', 'std': 'STD'}
                # Filter keys present in the describe output
                available_stats = [stat for stat in stats_index_map.keys() if stat in estadisticas.index]
                estadisticas_filtradas = estadisticas.loc[available_stats].rename(index=stats_index_map)


                # Calcular porcentaje y número de datos faltantes (usando df_stats que tiene todas las columnas)
                datos_faltantes_porcentaje = df_stats.isnull().mean() * 100
                datos_faltantes_numero = df_stats.isnull().sum()

                # Crear DataFrame para datos faltantes y asegurar que las columnas coincidan
                datos_faltantes_df = pd.DataFrame({
                    'Datos Faltantes (%)': datos_faltantes_porcentaje,
                    'Datos Faltantes (N)': datos_faltantes_numero
                }).T
                # Reindex para asegurar el orden y columnas, manejar columnas que no están en estadisticas_filtradas
                datos_faltantes_df = datos_faltantes_df.reindex(columns=estadisticas_filtradas.columns, fill_value=pd.NA)


                # Combinar estadísticas con datos faltantes
                estadisticas_completas = pd.concat([datos_faltantes_df, estadisticas_filtradas])

                # Mostrar estadísticas
                print(estadisticas_completas.to_string(float_format='{:.2f}'.format))
            else:
                print("No se encontraron columnas numéricas válidas después de intentar la conversión para calcular estadísticas.")
                print("Tipos de datos antes de describe():")
                print(df_stats.dtypes)
        else:
            print("No hay columnas adicionales (aparte de Fecha/Hora) para calcular estadísticas.")

        print(f"--- Fin de Estadísticas para: {csv_filepath} ---")
        return df_eda # Return the processed DataFrame
    else:
        return None
'''    


def eda_graphics(csv_filepath, column_to_plot):
    """
    Carga un archivo CSV, realiza un preprocesamiento básico y genera varios gráficos
    (diagrama de caja, histograma, gráfico de barras de la media anual, diagrama de caja mensual, mapa de calor mes-año)
    para una columna especificada.
    
    Args:
        csv_filepath (str): Ruta al archivo CSV de entrada.
        column_to_plot (str): El nombre de la columna a visualizar.
    """
    print(f"\n--- Generating plots for column '{column_to_plot}' from file: {csv_filepath} ---")
    df_eda = None # Initialize df_eda to None

    try:
        # Load the CSV file
        df_eda = pd.read_csv(
            csv_filepath,
            sep=CSV_SEPARATOR,
            decimal=CSV_DECIMAL,
            thousands=CSV_THOUSANDS,
            na_values=CSV_NA_VALUES,
            keep_default_na=CSV_KEEP_DEFAULT_NA,
            low_memory=CSV_LOW_MEMORY,
            encoding=CSV_ENCODING
        )
        print(f"Archivo cargado para gráficos: {csv_filepath}")

        # --- Data Preprocessing ---
        # Convert 'Fecha' to datetime
        if 'Fecha' in df_eda.columns:
            # Attempt common formats, prioritize YYYY-MM-DD then DD/MM/YYYY
            try:
                df_eda['Fecha'] = pd.to_datetime(df_eda['Fecha'], format='%Y-%m-%d', errors='raise')
            except (ValueError, TypeError):
                try:
                    df_eda['Fecha'] = pd.to_datetime(df_eda['Fecha'], format='%d/%m/%Y', errors='raise')
                except (ValueError, TypeError):
                     print("Advertencia: No se pudo convertir 'Fecha' a datetime con formatos '%Y-%m-%d' o '%d/%m/%Y'. Intentando inferir...")
                     df_eda['Fecha'] = pd.to_datetime(df_eda['Fecha'], errors='coerce') # Fallback to inference

            if df_eda['Fecha'].isnull().any():
                 print("Advertencia: Algunas fechas no pudieron ser convertidas o faltaban. Revisa el archivo CSV.")

        else:
            print("Error Crítico: Columna 'Fecha' no encontrada en el archivo cargado. No se pueden generar gráficos dependientes de fecha.")
            return # Exit if 'Fecha' is missing

        # Convert relevant columns (3rd onwards) to numeric
        if len(df_eda.columns) > 2:
            columnas_a_convertir = df_eda.columns[2:]
            for col in columnas_a_convertir:
                if col in df_eda.columns and df_eda[col].dtype == 'object':
                     # Replace comma decimal separator if present before converting
                     if isinstance(df_eda[col].iloc[0], str) and ',' in df_eda[col].iloc[0]:
                         df_eda[col] = df_eda[col].astype(str).str.replace(',', '.', regex=False)
                     df_eda[col] = pd.to_numeric(df_eda[col], errors='coerce')
        # --- End Data Preprocessing ---

    except FileNotFoundError:
        print(f"Error: No se encontró el archivo CSV en {csv_filepath}. No se pueden generar gráficos.")
        return # Exit if file not found
    except Exception as e:
        print(f"Error al cargar o preprocesar el archivo CSV para gráficos: {e}")
        import traceback
        traceback.print_exc()
        return # Exit on other errors

    # --- Plotting Code ---
    # Check if df_eda was loaded successfully and the date column is valid datetime
    if df_eda is not None and not df_eda.empty and 'Fecha' in df_eda.columns and pd.api.types.is_datetime64_any_dtype(df_eda['Fecha']):

        # Check if the target column exists
        if column_to_plot not in df_eda.columns:
             print(f"Error: La columna '{column_to_plot}' no existe en el DataFrame. Columnas disponibles: {df_eda.columns.tolist()}")
             return # Exit if column doesn't exist

        # Check if the target column is numeric after conversion
        if not pd.api.types.is_numeric_dtype(df_eda[column_to_plot]):
             print(f"Error: La columna '{column_to_plot}' no es numérica después de la conversión. Tipo: {df_eda[column_to_plot].dtype}. No se pueden generar gráficos numéricos.")
             # Optionally, you could still plot non-numeric data differently if needed
             return # Exit if column is not numeric

        # Proceed with plotting if column exists and is numeric
        print(f"Generando gráficos para la columna: '{column_to_plot}'...")
        plt.style.use('seaborn-v0_8-whitegrid')  # Estilo de gráficos

        # (1) Boxplot
        try:
            plt.figure(figsize=(10, 6))
            sns.boxplot(y=df_eda[column_to_plot])
            plt.title(f'Boxplot de {column_to_plot}')
            plt.ylabel(column_to_plot)
            plt.show()
        except Exception as e:
            print(f"Error al generar Boxplot: {e}")

        # Create 'Mes' and 'Año' columns for grouped plots
        df_eda['Mes'] = df_eda['Fecha'].dt.month
        df_eda['Año'] = df_eda['Fecha'].dt.year

        # (2) Boxplot agrupado por meses
        try:
            plt.figure(figsize=(12, 6))
            sns.boxplot(x='Mes', y=column_to_plot, data=df_eda)
            plt.title(f'Distribución de {column_to_plot} por Mes')
            plt.xlabel('Mes')
            plt.ylabel(column_to_plot)
            plt.show()
        except Exception as e:
            print(f"Error al generar Boxplot por Mes: {e}")

        # (3) Histograma
        try:
            plt.figure(figsize=(10, 6))
            # Drop NA values specifically for histplot to avoid warnings/errors
            sns.histplot(df_eda[column_to_plot].dropna(), kde=True, bins=30, color='blue')
            plt.title(f'Histograma de {column_to_plot}')
            plt.xlabel(column_to_plot)
            plt.ylabel('Frecuencia')
            plt.show()
        except Exception as e:
            print(f"Error al generar Histograma: {e}")

        # (4) Barplot del valor medio agrupado por año
        try:
            # Calculate mean ensuring numeric type and handle potential all-NaN groups
            media_anual = df_eda.groupby('Año')[column_to_plot].mean(numeric_only=True).reset_index()
            # Drop rows where the mean resulted in NaN (e.g., all values in that year were NaN)
            media_anual.dropna(subset=[column_to_plot], inplace=True)

            if not media_anual.empty:
                plt.figure(figsize=(12, 6))
                # Use hue='Año' and dodge=False if you want distinct colors per bar without dodging
                sns.barplot(x='Año', y=column_to_plot, data=media_anual, palette='viridis', hue='Año', dodge=False)
                plt.title(f'Valor Medio de {column_to_plot} por Año')
                plt.xlabel('Año')
                plt.ylabel(f'Media de {column_to_plot}')
                plt.xticks(rotation=45)
                plt.legend([], [], frameon=False)  # Ocultar la leyenda
                plt.show()
            else:
                print(f"No se pudieron calcular medias anuales válidas para '{column_to_plot}'.")
        except Exception as e:
            print(f"Error al generar Barplot por Año: {e}")


        # (5) Heatmap de valores medios (Mes vs Año)
        try:
            heatmap_data = df_eda.pivot_table(index='Mes', columns='Año', values=column_to_plot, aggfunc='mean')
            if not heatmap_data.empty:
                plt.figure(figsize=(15, 8))
                sns.heatmap(heatmap_data, cmap='viridis', annot=True, fmt=".1f") # annot=False if too cluttered
                plt.title(f'Heatmap de la Media de {column_to_plot} (Mes vs Año)')
                plt.xlabel('Año')
                plt.ylabel('Mes')
                plt.yticks(rotation=0)
                plt.show()
            else:
                print(f"No se pudieron generar datos para el heatmap de '{column_to_plot}'.")
        except Exception as pivot_error:
             print(f"Error al crear la tabla pivote o generar el heatmap: {pivot_error}")

    elif df_eda is None:
        # Error message already printed during loading/preprocessing
        pass
    elif 'Fecha' not in df_eda.columns:
         # Error message already printed during preprocessing
         pass
    elif not pd.api.types.is_datetime64_any_dtype(df_eda['Fecha']):
         print("Error: La columna 'Fecha' no es de tipo datetime válido después de la conversión. No se pueden generar gráficos dependientes de fecha.")
    else: # df_eda is empty
        print("El DataFrame está vacío después de la carga/preprocesamiento. No se pueden generar gráficos.")

    print(f"--- Fin de gráficos para: {column_to_plot} ---")


def eda_matrix_correlation(input_csv):
    """
    Calcula y muestra una matriz de correlación (mapa de calor) para las columnas numéricas
    de un archivo CSV dado.

    Args:
        input_csv (str): La ruta al archivo CSV de entrada.
    """
    print(f"\n--- Generando Matriz de Correlación para: {os.path.basename(input_csv)} ---")

    # Verificar si el archivo existe
    if not os.path.exists(input_csv):
        print(f"Error: El archivo '{input_csv}' no existe.")
        return

    try:
        # Leer el archivo CSV con los parámetros correctos
        df = pd.read_csv(
            input_csv,
            sep=CSV_SEPARATOR,
            decimal=CSV_DECIMAL,
            thousands=CSV_THOUSANDS,
            encoding=CSV_ENCODING,
            low_memory=CSV_LOW_MEMORY
        )
        
        # Para diagnóstico (opcional)
        #print(f"Columnas cargadas: {df.columns.tolist()}")
        #print(f"Tipos de datos iniciales: {df.dtypes}")

        if df.empty:
            print("Error: El archivo CSV está vacío.")
            return

        # Convertir explícitamente todas las columnas excepto 'Fecha' y 'Hora' a numéricas
        columnas_convertidas = 0
        for col in df.columns:
            if col not in ['Fecha', 'Hora']:
                # Intentar convertir la columna a tipo numérico
                try:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
                    columnas_convertidas += 1
                except Exception as e:
                    print(f"No se pudo convertir la columna '{col}': {e}")
       
        # Seleccionar solo columnas numéricas para la correlación
        df_numeric = df.select_dtypes(include=np.number)        

        if df_numeric.empty:
            print("Error: No se encontraron columnas numéricas en el archivo después de la conversión.")
            return

        # Eliminar columnas numéricas que no queremos en la correlación
        cols_to_drop = ['Hora'] # Añadir 'Año', 'Mes' si se crean y son numéricas
        existing_cols_to_drop = [col for col in cols_to_drop if col in df_numeric.columns]

        df_corr = df_numeric.drop(columns=existing_cols_to_drop, errors='ignore')
        
        # Calcular la matriz de correlación
        if not df_corr.empty and len(df_corr.columns) > 1:
            correlation_matrix = df_corr.corr()

            # Crear una máscara para ocultar la mitad superior
            mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))

            # Dibujar el heatmap
            plt.figure(figsize=(18, 15))
            sns.heatmap(correlation_matrix,
                        mask=mask,
                        annot=True,
                        cmap='coolwarm',
                        fmt=".2f",
                        linewidths=.5,
                        annot_kws={"size": 8})
            plt.title(f'Mapa de Calor de Correlaciones - {os.path.basename(input_csv)}', fontsize=16)
            plt.xticks(rotation=45, ha='right', fontsize=10)
            plt.yticks(fontsize=10)
            plt.tight_layout()
            plt.show()
        elif len(df_corr.columns) <= 1:
            print(f"No hay suficientes columnas numéricas ({len(df_corr.columns)}) después de la exclusión para calcular la matriz de correlación.")
        else:
            print("El DataFrame resultante después de seleccionar tipos numéricos y excluir columnas está vacío.")

    except pd.errors.EmptyDataError:
        print(f"Error: El archivo CSV '{input_csv}' está vacío.")
    except Exception as e:
        import traceback
        print(f"Error inesperado al procesar el archivo '{input_csv}': {type(e).__name__} - {e}")
        traceback.print_exc()


def eda_statistics_data(historico_final_path):
    """
    Carga un archivo CSV histórico, realiza un análisis básico y muestra estadísticas.

    Args:
        historico_final_path (str): Ruta completa al archivo CSV histórico.    
    """
    print(f"--- Iniciando análisis estadísitcas para: {historico_final_path} ---")
    try:
        df_eda = pd.read_csv(
            historico_final_path,
            sep=CSV_SEPARATOR,
            decimal=CSV_DECIMAL,
            thousands=CSV_THOUSANDS,
            na_values=CSV_NA_VALUES,
            keep_default_na=CSV_KEEP_DEFAULT_NA,
            low_memory=CSV_LOW_MEMORY,
            encoding=CSV_ENCODING
        )
        print(f"Archivo cargado: {historico_final_path}")
    except FileNotFoundError:
        print(f"Error: No se encontró el archivo en {historico_final_path}")
        df_eda = None

    # Preparar los datos
    if df_eda is not None:
        # Convertir 'Fecha' a datetime intentando varios formatos y heurísticas
        if 'Fecha' in df_eda.columns:
            # Intento 1: formato día/mes/año (común en los CSV de entrada)
            fecha_parsed = pd.to_datetime(df_eda['Fecha'], format='%d/%m/%Y', errors='coerce')

            # Si gran parte falla, probar otras heurísticas
            n_valid = fecha_parsed.notna().sum()
            if n_valid < len(df_eda) * 0.5:
                # Intento 2: inferir formatos con dayfirst=True
                fecha_parsed2 = pd.to_datetime(df_eda['Fecha'], dayfirst=True, errors='coerce')
                n_valid2 = fecha_parsed2.notna().sum()
                if n_valid2 >= n_valid:
                    fecha_parsed = fecha_parsed2
                else:
                    # Intento 3: formato ISO YYYY-MM-DD
                    fecha_parsed_iso = pd.to_datetime(df_eda['Fecha'], format='%Y-%m-%d', errors='coerce')
                    if fecha_parsed_iso.notna().sum() > n_valid:
                        fecha_parsed = fecha_parsed_iso
                    else:
                        # Intento final: dejar que pandas infiera
                        fecha_parsed = pd.to_datetime(df_eda['Fecha'], errors='coerce')

            df_eda['Fecha'] = fecha_parsed

            # Si no se pudo convertir ninguna fecha, intentar usar columna 'Datetime' como fallback
            if df_eda['Fecha'].isnull().all():
                print("Advertencia: No se pudo convertir ninguna fecha en la columna 'Fecha'. Intentando usar 'Datetime' si existe.")
                if 'Datetime' in df_eda.columns:
                    df_eda['Datetime'] = pd.to_datetime(df_eda['Datetime'], errors='coerce')
                    if df_eda['Datetime'].notna().any():
                        # Normalizar a fecha (sin hora)
                        df_eda['Fecha'] = df_eda['Datetime'].dt.normalize()
                        print("Se rellenó 'Fecha' a partir de 'Datetime'.")
            else:
                n_nulls = df_eda['Fecha'].isnull().sum()
                if n_nulls > 0:
                    print(f"Advertencia: {n_nulls} filas de 'Fecha' quedaron como NaT tras el parseo.")
        else:
            print("Advertencia: Columna 'Fecha' no encontrada en el CSV.")

        # Mostrar información general
        fecha_inicio = df_eda['Fecha'].min()
        fecha_fin = df_eda['Fecha'].max()
        total_registros = len(df_eda)

        print("\n--- Información General ---")
        print(f"Fecha de inicio: {fecha_inicio}")
        print(f"Fecha de fin: {fecha_fin}")
        print(f"Número total de registros: {total_registros}")

        # Mostrar tipos de datos de todas las columnas
        print("\n--- Tipos de Datos ---")
        print(df_eda.dtypes)

        # Seleccionar columnas para estadísticas (excluyendo 'Fecha' y 'Hora')
        columnas_para_stats = [col for col in df_eda.columns if col not in ['Fecha', 'Hora']]

        # Calcular estadísticas descriptivas principales
        if columnas_para_stats:
            print("\n--- Estadísticas Descriptivas ---")
            df_numeric_stats = df_eda[columnas_para_stats].select_dtypes(include=np.number)

            if not df_numeric_stats.empty:
                estadisticas = df_numeric_stats.describe()

                # Seleccionar y renombrar las estadísticas solicitadas
                estadisticas_filtradas = estadisticas.loc[['mean', 'min', '25%', '50%', '75%', 'max', 'std']].rename(
                    index={'mean': 'MEAN', 'min': 'MIN', '25%': '0,25', '50%': '0,5', '75%': '0,75', 'max': 'MAX', 'std': 'STD'}
                )

                # Calcular porcentaje y número de datos faltantes
                datos_faltantes_porcentaje = df_eda[columnas_para_stats].isnull().mean() * 100
                datos_faltantes_numero = df_eda[columnas_para_stats].isnull().sum()

                # Crear DataFrame para datos faltantes
                datos_faltantes_df = pd.DataFrame({
                    'Datos Faltantes (%)': datos_faltantes_porcentaje,
                    'Datos Faltantes (N)': datos_faltantes_numero
                }).T

                # Combinar estadísticas con datos faltantes
                estadisticas_completas = pd.concat([datos_faltantes_df, estadisticas_filtradas])

                # Mostrar estadísticas
                print(estadisticas_completas.to_string(float_format='{:.2f}'.format))
            else:
                print("No se encontraron columnas numéricas para calcular estadísticas.")
        else:
            print("No hay columnas adicionales para calcular estadísticas.")


def ERA5_calculate_max_by_date_and_time(folder_csv, file_name):
    """Calcula máximo por Fecha/Hora de un CSV ERA5 y guarda `*_maximo.csv`."""
    archivo_csv = os.path.join(folder_csv, f"{file_name}.csv")
    print(f"Procesando archivo: {archivo_csv}")

    if not os.path.exists(archivo_csv):
        print(f"El archivo {archivo_csv} no existe.")
        return

    try:
        df = pd.read_csv(archivo_csv)
    except Exception as e:
        print(f"Error al leer {archivo_csv}: {e}")
        return

    columnas_esperadas = ['NombreParametro', 'Fecha', 'Hora', 'Latitud', 'Longitud', 'Valor', 'UnidadesParametro']
    if not all(col in df.columns for col in columnas_esperadas):
        print(f"El archivo {archivo_csv} no tiene las columnas necesarias: {columnas_esperadas}")
        print(f"Columnas encontradas: {df.columns.tolist()}")
        return

    df['Valor'] = pd.to_numeric(df['Valor'], errors='coerce')
    df.dropna(subset=['Valor'], inplace=True)

    try:
        unidades_parametro = df['UnidadesParametro'].iloc[0]
    except IndexError:
        print(f"Error: El archivo {archivo_csv} está vacío o no tiene registros válidos después de la conversión.")
        return

    df_maximo = df.groupby(['NombreParametro', 'Fecha', 'Hora'], as_index=False)['Valor'].max()
    nueva_columna = f"{file_name}_Maximo({unidades_parametro})"
    df_maximo = df_maximo.rename(columns={'Valor': nueva_columna})
    archivo_maximo = os.path.join(folder_csv, f"{file_name}_maximo.csv")

    try:
        columns_to_save = ['Fecha', 'Hora']
        if nueva_columna in df_maximo.columns:
            columns_to_save.append(nueva_columna)
        else:
            print(f"Advertencia: La columna '{nueva_columna}' no se guardará en {archivo_maximo} porque no existe.")
        df_maximo.to_csv(archivo_maximo, index=False, columns=columns_to_save, sep=';', decimal='.', encoding='utf-8')
        print(f"Archivo con valores máximos guardado como: {archivo_maximo}")
    except Exception as e:
        print(f"Error al guardar el archivo {archivo_maximo}: {e}")


def ERA5_calculate_mean_by_date_and_time(folder_csv, file_name):
    """Calcula media por Fecha/Hora de un CSV ERA5 y guarda `*_medio.csv`."""
    archivo_csv = os.path.join(folder_csv, f"{file_name}.csv")
    print(f"Procesando archivo: {archivo_csv}")

    if not os.path.exists(archivo_csv):
        print(f"El archivo {archivo_csv} no existe.")
        return

    try:
        df = pd.read_csv(archivo_csv)
    except Exception as e:
        print(f"Error al leer {archivo_csv}: {e}")
        return

    columnas_esperadas = ['NombreParametro', 'Fecha', 'Hora', 'Latitud', 'Longitud', 'Valor', 'UnidadesParametro']
    if not all(col in df.columns for col in columnas_esperadas):
        print(f"El archivo {archivo_csv} no tiene las columnas necesarias: {columnas_esperadas}")
        print(f"Columnas encontradas: {df.columns.tolist()}")
        return

    df['Valor'] = pd.to_numeric(df['Valor'], errors='coerce')
    df.dropna(subset=['Valor'], inplace=True)

    try:
        unidades_parametro = df['UnidadesParametro'].iloc[0]
    except IndexError:
        print(f"Error: El archivo {archivo_csv} está vacío o no tiene registros válidos después de la conversión.")
        return

    df_media = df.groupby(['NombreParametro', 'Fecha', 'Hora'], as_index=False)['Valor'].mean()
    nueva_columna = f"{file_name}_Media({unidades_parametro})"
    df_media = df_media.rename(columns={'Valor': nueva_columna})
    archivo_media = os.path.join(folder_csv, f"{file_name}_medio.csv")

    try:
        columns_to_save = ['Fecha', 'Hora']
        if nueva_columna in df_media.columns:
            columns_to_save.append(nueva_columna)
        else:
            print(f"Advertencia: La columna '{nueva_columna}' no se guardará en {archivo_media} porque no existe.")
        df_media.to_csv(archivo_media, index=False, columns=columns_to_save, sep=';', decimal='.', encoding='utf-8')
        print(f"Archivo con valores medios guardado como: {archivo_media}")
    except Exception as e:
        print(f"Error al guardar el archivo {archivo_media}: {e}")


def ERA5_merge_copernicus_files(folder_csv, archivo_historico_COPERICUS):
    """Fusiona archivos de salida ERA5 (medios y máximos) en un único histórico."""
    archivos = [
        "Total precipitation_medio", "Total precipitation_maximo",
        "Surface pressure_medio", "Surface pressure_maximo",
        "2 metre temperature_medio", "2 metre temperature_maximo",
        "Instantaneous 10 metre wind gust_medio", "Instantaneous 10 metre wind gust_maximo",
    ]

    archivo_salida = os.path.join(folder_csv, archivo_historico_COPERICUS)
    rutas_archivos = [os.path.join(folder_csv, f"{archivo}.csv") for archivo in archivos]

    all_files_exist = True
    for ruta in rutas_archivos:
        if not os.path.exists(ruta):
            print(f"Archivo no encontrado: {ruta}")
            all_files_exist = False
    if not all_files_exist:
        print("Error: No se encontraron todos los archivos de entrada necesarios. Abortando la unión.")
        return

    dataframes = []
    registros_por_archivo = {}
    for ruta in rutas_archivos:
        print(f"Leyendo archivo: {ruta}")
        try:
            df = pd.read_csv(ruta, sep=';', encoding='utf-8', decimal='.', parse_dates=['Fecha'], dayfirst=False)
            registros_por_archivo[ruta] = len(df)
            dataframes.append(df)
        except Exception as e:
            print(f"Error al leer el archivo {ruta}: {e}")
            try:
                print(f"Intentando leer {ruta} sin parseo de fechas...")
                df = pd.read_csv(ruta, sep=';', encoding='utf-8', decimal='.')
                registros_por_archivo[ruta] = len(df)
                dataframes.append(df)
            except Exception as e2:
                print(f"Error definitivo al leer el archivo {ruta}: {e2}")
                return

    if not dataframes:
        print("Error: No se pudieron cargar los dataframes.")
        return

    registros_unicos = set(registros_por_archivo.values())
    if len(registros_unicos) > 1:
        print("Inconsistencias detectadas en el número de registros:")
        for archivo, registros in registros_por_archivo.items():
            print(f"{os.path.basename(archivo)}: {registros} registros")
        print("Error: Los archivos de entrada tienen diferente número de registros. Abortando la unión.")
        return

    registros_comunes = registros_unicos.pop()
    print(f"Número de registros común en todos los archivos: {registros_comunes}")

    datos_salida = dataframes[0][["Fecha", "Hora"]].copy()
    if not pd.api.types.is_datetime64_any_dtype(datos_salida['Fecha']):
        datos_salida['Fecha'] = pd.to_datetime(datos_salida['Fecha'], errors='coerce', format='%Y/%m/%d')
        if datos_salida['Fecha'].isnull().any():
            print("Advertencia: Algunas fechas no pudieron ser convertidas y son NaT.")

    for i, df in enumerate(dataframes):
        if len(df.columns) > 2:
            nombre_parametro = df.columns[2]
            datos_salida[nombre_parametro] = df.iloc[:, 2]
        else:
            print(f"Advertencia: El archivo {rutas_archivos[i]} no tiene la tercera columna esperada.")

    try:
        datos_salida['Fecha'] = datos_salida['Fecha'].dt.strftime('%d/%m/%Y')
    except AttributeError:
        print("Error: La columna 'Fecha' no parece ser de tipo datetime. No se pudo cambiar el formato.")
    except Exception as e:
        print(f"Error inesperado al formatear la fecha: {e}")

    try:
        datos_salida.to_csv(archivo_salida, sep=';', index=False, decimal='.', encoding='utf-8')
        print(f"Archivo unificado generado: {archivo_salida}")
    except Exception as e:
        print(f"Error al guardar el archivo unificado {archivo_salida}: {e}")


def ERA5_process_downloaded_data(output_folder_ANALISIS, start_date, end_date):
    """Procesa archivos GRIB ERA5 descargados y actualiza CSV por parámetro."""
    folder_downloads = _resolve_env_path(os.getenv("RUTA_DESCARGAS"))
    folder_path_copernicus = _resolve_env_path(os.getenv("RUTA_COPERNICUS"))
    archivo_puntos = None
    if folder_path_copernicus:
        archivo_puntos = os.path.join(folder_path_copernicus, "_puntos_copernico_seleccionados.csv")

    if not folder_downloads or not os.path.exists(folder_downloads):
        print("Error: RUTA_DESCARGAS no está definida o no existe.")
        return
    if not archivo_puntos or not os.path.exists(archivo_puntos):
        print("Error: no se encuentra _puntos_copernico_seleccionados.csv en RUTA_COPERNICUS.")
        return

    archivos_grib = [f for f in os.listdir(folder_downloads) if f.endswith(".grib")]
    if not archivos_grib:
        print("No se encontraron archivos .grib en la carpeta de descargas.")
        return

    columnas_esperadas = [
        'NombreParametro', 'Fecha', 'Hora', 'Latitud', 'Longitud', 'Valor', 'UnidadesParametro'
    ]

    for archivo_grib in archivos_grib:
        ruta_grib = os.path.join(folder_downloads, archivo_grib)
        nombre_csv = os.path.splitext(archivo_grib)[0] + ".csv"
        ruta_csv = os.path.join(folder_downloads, nombre_csv)

        grbs = pygrib.open(ruta_grib)
        datos = []

        for grb in grbs:
            try:
                parameter_name = grb.parameterName
                parameter_units = grb.parameterUnits

                if parameter_name == "Total precipitation" and parameter_units == "m":
                    parameter_units = "mm"
                    valores = grb.values * 1000
                elif parameter_name == "2 metre temperature" and parameter_units == "K":
                    parameter_units = "C"
                    valores = grb.values - 273.15
                elif parameter_name == "2 metre dewpoint temperature" and parameter_units == "K":
                    parameter_units = "C"
                    valores = grb.values - 273.15
                elif parameter_name == "Surface pressure" and parameter_units == "Pa":
                    parameter_units = "mbar"
                    valores = grb.values / 100
                elif parameter_name == "Instantaneous 10 metre wind gust" and parameter_units == "m s**-1":
                    parameter_units = "km/h"
                    valores = grb.values * 3.6
                else:
                    valores = grb.values

                anio = grb.year
                mes = f"{grb.month:02d}"
                dia = f"{grb.day:02d}"
                hora = grb.hour
                p1 = grb.P1

                if parameter_name == "Instantaneous 10 metre wind gust":
                    p1 -= 1

                if parameter_name != "2 metre temperature" and parameter_name != "Surface pressure":
                    if hora == 6:
                        hora = p1
                    elif hora == 18:
                        hora = p1 + 12

                fecha = f"{anio}/{mes}/{dia}"
                fecha_obj = datetime.strptime(fecha, "%Y/%m/%d")

                if start_date <= fecha_obj <= end_date:
                    latitudes, longitudes = grb.latlons()
                    for i in range(len(latitudes)):
                        for j in range(len(latitudes[i])):
                            fila = [
                                parameter_name,
                                fecha,
                                hora,
                                latitudes[i][j],
                                longitudes[i][j],
                                valores[i][j],
                                parameter_units,
                            ]
                            datos.append(fila)
            except AttributeError as e:
                print(f"Error al acceder a un atributo en el mensaje GRIB: {e}")
                continue

        if datos:
            with open(ruta_csv, mode='w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(columnas_esperadas)
                writer.writerows(datos)

            with open(ruta_csv, mode='r') as file:
                reader = csv.reader(file)
                next(reader)
                parameter_name = next(reader)[0].strip()

            puntos_seleccionados = pd.read_csv(archivo_puntos)
            df_seleccionados = puntos_seleccionados[['Latitud', 'Longitud']]
            df_nuevo = pd.read_csv(ruta_csv)
            df_combined = pd.merge(df_nuevo, df_seleccionados, on=['Latitud', 'Longitud'], how='inner')

            archivo_variable_csv = os.path.join(output_folder_ANALISIS, f"{parameter_name}.csv")
            if os.path.exists(archivo_variable_csv):
                df_existente = pd.read_csv(archivo_variable_csv)
                df_existente = df_existente[columnas_esperadas]
                df_combined = pd.concat([df_existente, df_combined], ignore_index=True)
                df_combined = df_combined.drop_duplicates()

            df_combined = df_combined.sort_values(by=['Fecha', 'Hora'])
            df_combined.to_csv(archivo_variable_csv, index=False, columns=columnas_esperadas)
            print(f"Archivo final actualizado: {archivo_variable_csv}")
        else:
            print(f"No se generó archivo CSV para {archivo_grib}, no hay datos dentro del rango de fechas.")

    print("Proceso completado para todos los archivos .grib.")


    

def extraction_ERA5(client, parametro):
    """Descarga datos ERA5 para un parámetro y múltiples años."""
    if not client:
        print("Error: El cliente CDSAPI no está inicializado. No se puede realizar la descarga.")
        return False

    dataset = "reanalysis-era5-single-levels"
    request = {
        "product_type": ["reanalysis"],
        "variable": [parametro],
        "year": [
            "2012", "2013", "2014",
            "2015", "2016", "2017",
            "2018", "2019", "2020",
            "2021", "2022", "2023",
            "2024"
        ],
        "month": [
            "01", "02", "03", "04", "05", "06",
            "07", "08", "09", "10", "11", "12"
        ],
        "day": [
            "01", "02", "03", "04", "05", "06", "07", "08", "09",
            "10", "11", "12", "13", "14", "15", "16", "17", "18",
            "19", "20", "21", "22", "23", "24", "25", "26", "27",
            "28", "29", "30", "31"
        ],
        "time": [
            "00:00", "01:00", "02:00", "03:00", "04:00", "05:00",
            "06:00", "07:00", "08:00", "09:00", "10:00", "11:00",
            "12:00", "13:00", "14:00", "15:00", "16:00", "17:00",
            "18:00", "19:00", "20:00", "21:00", "22:00", "23:00"
        ],
        "data_format": "grib",
        "download_format": "unarchived",
        "area": [40.25, -6, 39.75, -4.5]
    }
    try:
        print(f"Solicitando datos para {parametro} (todos los años) desde helper...")
        client.retrieve(dataset, request).download()
        print("Descarga completada (desde helper).")
        return True
    except Exception as e:
        print(f"Error durante la descarga ERA5 (todos los años): {e}")
        return False


def extraction_ERA5_x_year(client, parametro, anio):
    """Descarga datos ERA5 para un parámetro y un año específico."""
    if not client:
        print("Error: El cliente CDSAPI no está inicializado. No se puede realizar la descarga.")
        return False

    dataset = "reanalysis-era5-single-levels"
    request = {
        "product_type": ["reanalysis"],
        "variable": [parametro],
        "year": [str(anio)],
        "month": [
            "01", "02", "03", "04", "05", "06",
            "07", "08", "09", "10", "11", "12"
        ],
        "day": [
            "01", "02", "03", "04", "05", "06", "07", "08", "09",
            "10", "11", "12", "13", "14", "15", "16", "17", "18",
            "19", "20", "21", "22", "23", "24", "25", "26", "27",
            "28", "29", "30", "31"
        ],
        "time": [
            "00:00", "01:00", "02:00", "03:00", "04:00", "05:00",
            "06:00", "07:00", "08:00", "09:00", "10:00", "11:00",
            "12:00", "13:00", "14:00", "15:00", "16:00", "17:00",
            "18:00", "19:00", "20:00", "21:00", "22:00", "23:00"
        ],
        "data_format": "grib",
        "download_format": "unarchived",
        "area": [40.25, -6, 39.75, -4.5]
    }
    try:
        print(f"Solicitando datos para {parametro} (año {anio}) desde helper...")
        client.retrieve(dataset, request).download()
        print(f"Descarga completada para el año {anio} (desde helper).")
        return True
    except Exception as e:
        print(f"Error durante la descarga ERA5 (año {anio}): {e}")
        return False


def extraction_ERA5_x_year_and_month(client, parametro, anio, mes):
    """Descarga datos ERA5 para un parámetro, año y mes específicos."""
    if not client:
        print("Error: El cliente CDSAPI no está inicializado. No se puede realizar la descarga.")
        return False

    dataset = "reanalysis-era5-single-levels"
    request = {
        "product_type": ["reanalysis"],
        "variable": [parametro],
        "year": [str(anio)],
        "month": [str(mes).zfill(2)], # Asegurar dos dígitos para el mes
        "day": [
            "01", "02", "03", "04", "05", "06", "07", "08", "09",
            "10", "11", "12", "13", "14", "15", "16", "17", "18",
            "19", "20", "21", "22", "23", "24", "25", "26", "27",
            "28", "29", "30", "31"
        ],
        "time": [
            "00:00", "01:00", "02:00", "03:00", "04:00", "05:00",
            "06:00", "07:00", "08:00", "09:00", "10:00", "11:00",
            "12:00", "13:00", "14:00", "15:00", "16:00", "17:00",
            "18:00", "19:00", "20:00", "21:00", "22:00", "23:00"
        ],
        "data_format": "grib",
        "download_format": "unarchived",
        "area": [40.25, -6, 39.75, -4.5]
    }
    try:
        print(f"Solicitando datos para {parametro} (año {anio}, mes {mes}) desde helper...")
        client.retrieve(dataset, request).download()
        print(f"Descarga completada para {anio}-{str(mes).zfill(2)} (desde helper).")
        return True
    except Exception as e:
        print(f"Error durante la descarga ERA5 (año {anio}, mes {mes}): {e}")
        return False


def fill_missing_data_ffill_df(
    df,
    output_csv=None,
    output_log=None,
    csv_separator=';',
    csv_decimal='.',
    csv_encoding='utf-8',
    name_file_datalog=''
):
    """
    Rellena faltantes con forward fill (ffill) sobre un DataFrame y devuelve el DataFrame resultante.
    Opcionalmente guarda CSV y log de imputaciones.

    Args:
        df (pd.DataFrame): DataFrame de entrada.
        output_csv (str | None): Ruta de salida CSV. Si es None, no guarda archivo.
        output_log (str | None): Ruta del log de imputaciones. Si es None y
            output_csv existe, se deriva de output_csv. Si ambos son None,
            se guarda en el directorio actual como '_datalog_faltantes.txt'.
        csv_separator (str): Separador CSV.
        csv_decimal (str): Separador decimal para guardado.
        csv_encoding (str): Codificación de salida.

    Returns:
        pd.DataFrame: DataFrame rellenado con ffill.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("El argumento 'df' debe ser un pandas DataFrame.")

    df_in = df.copy()

    # Guardar Fecha/Hora originales como string para logging
    fecha_orig_str_col = df_in['Fecha'].astype(str) if 'Fecha' in df_in.columns else None
    hora_orig_str_col = df_in['Hora'].astype(str) if 'Hora' in df_in.columns else None

    # 1) Faltantes antes
    print("\n--- Datos Faltantes ANTES del relleno ---")
    missing_counts_before = df_in.isnull().sum()
    original_missing_mask = df_in.isnull()

    if missing_counts_before.sum() == 0:
        print("No se encontraron datos faltantes en el DataFrame de entrada.")
    else:
        for col, count in missing_counts_before[missing_counts_before > 0].items():
            print(f"Columna '{col}': {count} datos faltantes")

    # 2) Forward fill
    print("\nAplicando forward fill (ffill)...")
    df_filled = df_in.ffill()

    # 3) Faltantes después
    print("\n--- Datos Faltantes DESPUÉS de ffill ---")
    missing_counts_after = df_filled.isnull().sum()
    remaining_missing_cols = missing_counts_after[missing_counts_after > 0]

    if remaining_missing_cols.empty:
        print("Todos los datos faltantes han sido rellenados con ffill.")
    else:
        print("ADVERTENCIA: Quedan datos faltantes después de ffill.")
        for col, count in remaining_missing_cols.items():
            print(f" - Columna '{col}': {count} datos faltantes restantes.")
            if pd.isna(df_filled.iloc[0][col]):
                print(
                    f"   -> ADVERTENCIA: El valor inicial (o valores iniciales) en '{col}' "
                    f"estaba(n) faltante(s) y no pudo(ieron) ser rellenado(s) por ffill."
                )

    # 4) Forzar recuperación de tipos numéricos cuando sea posible
    for col in df_filled.columns:
        if col in ['Fecha', 'Hora']:
            continue
        if pd.api.types.is_numeric_dtype(df_in[col]):
            df_filled[col] = pd.to_numeric(df_filled[col], errors='coerce')

    # 5) Guardado de log (siempre) y CSV (opcional)
    if output_log is not None:
        log_file_path = output_log
    elif output_csv is not None:
        # Insertar name_file_datalog (si se proporcionó) entre el nombre base
        # del CSV y el sufijo `_datalog_faltantes.txt`.
        log_file_path = os.path.splitext(output_csv)[0] + str(name_file_datalog) + "_datalog_faltantes.txt"
    else:
        if name_file_datalog:
            log_file_path = os.path.join(os.getcwd(), f"{str(name_file_datalog)}_datalog_faltantes.txt")
        else:
            log_file_path = os.path.join(os.getcwd(), "_datalog_faltantes.txt")

    with open(log_file_path, 'w', encoding=csv_encoding) as log_file:
        log_file.write("Nombre Columna;Fecha;Hora;Valor rellenado\n")
        filled_count_total = 0

        columns_to_check = [col for col in df_in.columns if col not in ['Fecha', 'Hora']]
        for col in columns_to_check:
            was_filled_mask_col = original_missing_mask[col] & df_filled[col].notnull()
            if was_filled_mask_col.any():
                filled_indices = df_in.index[was_filled_mask_col]
                for idx in filled_indices:
                    valor_rellenado = df_filled.loc[idx, col]

                    fecha_str = "N/A"
                    if fecha_orig_str_col is not None:
                        original_fecha = fecha_orig_str_col.loc[idx]
                        if pd.notna(original_fecha) and str(original_fecha).strip() != "":
                            fecha_str = str(original_fecha)

                    hora_str = "N/A"
                    if hora_orig_str_col is not None:
                        original_hora = hora_orig_str_col.loc[idx]
                        if pd.notna(original_hora) and str(original_hora).strip() != "":
                            hora_str = str(original_hora)

                    log_file.write(f"{col};{fecha_str};{hora_str};{valor_rellenado}\n")
                    filled_count_total += 1

    if output_csv is not None:
        df_filled.to_csv(
            output_csv,
            index=False,
            sep=csv_separator,
            decimal=csv_decimal,
            encoding=csv_encoding
        )
        print(f"\nCSV guardado en: {output_csv}")

    print(f"Log de imputación guardado en: {log_file_path}")
    print(f"Total valores rellenados registrados: {filled_count_total}")

    return df_filled


def HISVAR_CaudalEntrante6H_calculada_df(df):
    """
    Calcula sobre un DataFrame el caudal entrante promedio de las últimas 6 horas
    basado en 'CaudalEntrante1H(m3/s)' y añade la columna
    'CaudalEntrante6H_calculada(m3/s)'.

    Si existe 'CaudalEntrante6H(m3/s)', copia sus primeros 5 valores a la columna
    calculada; si no existe, continúa el cálculo con rolling de 6H.

    Args:
        df (pd.DataFrame): DataFrame de entrada.

    Returns:
        pd.DataFrame: DataFrame modificado con la columna calculada.
    """
    col_1h = "CaudalEntrante1H(m3/s)"
    col_6h_orig = "CaudalEntrante6H(m3/s)"
    col_6h_calc = "CaudalEntrante6H_calculada(m3/s)"

    if not isinstance(df, pd.DataFrame):
        raise TypeError("El argumento 'df' debe ser un pandas DataFrame.")

    try:
        # Verificar si las columnas requeridas existen
        if col_1h not in df.columns:
            print(f"Error: La columna requerida '{col_1h}' no se encontró.")
            return df

        # Convertir las columnas relevantes a numérico, tratando errores
        df[col_1h] = pd.to_numeric(df[col_1h], errors='coerce')
        if col_6h_orig in df.columns:
            df[col_6h_orig] = pd.to_numeric(df[col_6h_orig], errors='coerce')

        # (1) Calcular promedio móvil 6H para toda la serie
        rolling_mean_6h = df[col_1h].rolling(window=6, min_periods=6).mean()
        df[col_6h_calc] = rolling_mean_6h

        # (2) Forzar por posición que las primeras 5 filas sean iguales a 1H
        # Usamos iloc para que funcione aunque el índice no empiece en 0.
        num_rows_to_copy = min(5, len(df))
        if num_rows_to_copy > 0:
            i_calc = df.columns.get_loc(col_6h_calc)
            i_1h = df.columns.get_loc(col_1h)
            df.iloc[:num_rows_to_copy, i_calc] = df.iloc[:num_rows_to_copy, i_1h].to_numpy()

            copied_nans = df.iloc[:num_rows_to_copy, i_calc].isnull().sum()
            if copied_nans > 0:
                print(f"Advertencia: {copied_nans} de los primeros {num_rows_to_copy} valores en '{col_1h}' eran NaN.")

        # (3) Revisar NaN de la parte rolling (desde la 6ª fila en adelante)
        if len(df) >= 6:
            calculated_nans = df[col_6h_calc].iloc[5:].isnull().sum()
            if calculated_nans > 0:
                 print(f"Advertencia: {calculated_nans} valores a partir del índice 5 son NaN (debido a datos faltantes en '{col_1h}').")
        elif len(df) > 0:
             print("No hay suficientes filas (>= 6) para calcular el promedio móvil de 6 horas.")

        print("Fin del procesamiento. DataFrame modificado devuelto.")
        return df

    except FileNotFoundError:
        print("Error: No se encontró un archivo de entrada (función esperada para DataFrame).")
        return df
    except Exception as e:
        print(f"Error durante el procesamiento: {e}")
        import traceback
        traceback.print_exc()
        return df


#---------------------------------------------
def HISVAR_update_historical(historico_path, folder_path):
    print(f"\n--- Iniciando actualización del archivo histórico: {historico_path} ---")
    try:
        # (1) Cargar (_Histórico HISVAR.csv)
        # Leer Hora como objeto; ahora nuestros CSV usan decimal='.' y thousands=','.
        historico_df = pd.read_csv(
            historico_path,
            delimiter=';',
            decimal='.',
            thousands=',',
            dtype={'Hora': object},
            keep_default_na=True,
            na_values=['', '#N/A', '#N/A N/A', '#NA', '-1.#IND', '-1.#QNAN', '-NaN', '-nan', '1.#IND', '1.#QNAN', '<NA>', 'N/A', 'NA', 'NULL', 'NaN', 'n/a', 'nan', 'null']
        )        

        # --- Preprocesamiento de (_Histórico HISVAR.csv) ---
        historico_df['Fecha'] = pd.to_datetime(historico_df['Fecha'], format='%d/%m/%Y', errors='coerce')
        historico_df['Hora'] = pd.to_numeric(historico_df['Hora'], errors='coerce').astype('Int64')

        initial_rows = len(historico_df)
        historico_df.dropna(subset=['Fecha', 'Hora'], inplace=True)
        if historico_df.empty:
             print("Error Crítico: (_Histórico HISVAR.csv) está vacío o no contiene fechas/horas válidas.")
             return

        historico_df.set_index(['Fecha', 'Hora'], inplace=True, verify_integrity=True)
        print("[ARCHIVO1] Índice ['Fecha', 'Hora'] establecido.")

    except FileNotFoundError:
        print(f"Error Crítico: No se encontró el archivo histórico [ARCHIVO1] en {historico_path}")
        return
    except ValueError as ve:
        print(f"Error Crítico: El índice ['Fecha', 'Hora'] en (_Histórico HISVAR.csv) no es único. Corrija el archivo base. Error: {ve}")
        return
    except Exception as e:
        print(f"Error al cargar o preprocesar el archivo histórico {historico_path}: {e}")
        return

    processed_files_count = 0
    updated_columns_list = []

    for filename in os.listdir(folder_path):
        if filename.endswith("_horario.csv") and filename != os.path.basename(historico_path):
            archivo2_path = os.path.join(folder_path, filename)
            print(f"\nProcesando archivo horario {filename}")

            try:
                horario_df = pd.read_csv(
                    archivo2_path,
                    delimiter=';',
                    decimal='.',
                    thousands=',',
                    dtype={'Hora': object},
                    keep_default_na=True,
                    na_values=['', '#N/A', '#N/A N/A', '#NA', '-1.#IND', '-1.#QNAN', '-NaN', '-nan', '1.#IND', '1.#QNAN', '<NA>', 'N/A', 'NA', 'NULL', 'NaN', 'n/a', 'nan', 'null']
                )

                if horario_df.empty:
                    print(f"Advertencia '{filename}' está vacío. Saltando.")
                    continue

                if len(horario_df.columns) < 3:
                    print(f"Advertencia '{filename}' no tiene al menos 3 columnas. Saltando.")
                    continue
                nombre_columna_datos = horario_df.columns[2]

                if nombre_columna_datos not in historico_df.columns:
                   historico_df[nombre_columna_datos] = pd.NA
                   historico_df[nombre_columna_datos] = historico_df[nombre_columna_datos].astype(object)
                   if nombre_columna_datos not in updated_columns_list:
                       updated_columns_list.append(nombre_columna_datos)

                # Preprocesamiento del archivo horario
                horario_df['Fecha'] = pd.to_datetime(horario_df['Fecha'], format='%d/%m/%Y', errors='coerce')
                horario_df['Hora'] = pd.to_numeric(horario_df['Hora'], errors='coerce').astype('Int64')

                horario_procesar = horario_df[['Fecha', 'Hora', nombre_columna_datos]].copy()
                horario_procesar.dropna(subset=['Fecha', 'Hora', nombre_columna_datos], inplace=True)

                if horario_procesar.empty:
                    print(f"Advertencia '{filename}' vacío después de limpiar. Saltando.")
                    continue

                horario_procesar.set_index(['Fecha', 'Hora'], inplace=True)

                # Intentar convertir la columna de valor a numérico y formatear con miles/decimal estándar (',' miles, '.' decimal)
                horario_procesar[nombre_columna_datos] = pd.to_numeric(horario_procesar[nombre_columna_datos], errors='coerce')
                horario_procesar[nombre_columna_datos] = horario_procesar[nombre_columna_datos].apply(lambda v: _format_number_preserve(v, max_decimals=6) if pd.notna(v) else '')

                # Actualizar historico_df (las columnas de historico son objeto/strings)
                print(f"Actualizando {len(horario_procesar)} valores en columna '{nombre_columna_datos}'...")
                historico_df.update(horario_procesar[[nombre_columna_datos]])
                print(f"Valores actualizados para '{nombre_columna_datos}' desde {filename}.")

                processed_files_count += 1
                if nombre_columna_datos not in updated_columns_list:
                     updated_columns_list.append(nombre_columna_datos)

            except FileNotFoundError:
                print(f"Error: No se encontró el archivo horario {archivo2_path}")
            except Exception as e:
                print(f"Error procesando el archivo horario {filename}: {e}")

    # Guardar (_Histórico HISVAR.csv) actualizado
    if processed_files_count > 0:
        try:
            historico_df.reset_index(inplace=True)
            historico_df = historico_df.sort_values(by=['Fecha', 'Hora'])

            historico_df['Fecha'] = historico_df['Fecha'].dt.strftime('%d/%m/%Y')
            historico_df['Hora'] = historico_df['Hora'].astype(str).replace('<NA>', '', regex=False)

            # Guardar con decimal='.' (ya hemos formateado valores como strings con miles/coma)
            historico_df.to_csv(historico_path, index=False, sep=';', decimal='.', encoding='utf-8', na_rep='')
            print(f"\nArchivo histórico (_Histórico HISVAR.csv) actualizado guardado en: {historico_path}")
            print(f"Columnas actualizadas/añadidas: {updated_columns_list}")

        except Exception as e:
            print(f"\nError al finalizar (resetear índice, formatear, ordenar o guardar) (_Histórico HISVAR.csv): {e}")
    else:
        print("\nNo se procesaron archivos horarios nuevos o no se realizaron actualizaciones válidas.")

    print(f"--- Actualización del archivo histórico finalizada. ---")

# Función para normalizar caracteres especiales
def normalize_string(text):
    if isinstance(text, str):
        # Convertir a ASCII (elimina tildes, ñ -> n, etc.)
        normalized_text = unidecode(text)
        # Reemplazar espacios y caracteres no alfanuméricos (excepto guion bajo) por guion bajo
        normalized_text = re.sub(r'\s+', '_', normalized_text) # Reemplaza espacios
        normalized_text = re.sub(r'[^\w-]', '', normalized_text) # Elimina caracteres no alfanuméricos (excepto - y _)
        return normalized_text
    return 'NA' # Devolver 'NA' si no es una cadena


def SAIH_adapt_date_and_time(folder_path, start_date, end_date):
    """Normaliza fecha/hora y filtra rango temporal en archivos SAIH horarios."""
    if not os.path.exists(folder_path):
        print(f"La ruta especificada no existe: {folder_path}")
        return

    print(f"Procesando archivos en la ruta: {folder_path}\\n")

    files = [file for file in os.listdir(folder_path) if file.endswith("1hrs_tratado.csv")]

    if not files:
        print("No se encontraron archivos que cumplan con el criterio.")
        return

    for file in files:
        print(f"Procesando el archivo: {file}")
        file_path = os.path.join(folder_path, file)

        try:
            df = pd.read_csv(
                file_path,
                sep=CSV_SEPARATOR,
                encoding="ISO-8859-1",
                engine="python",
                decimal=CSV_DECIMAL
            )

            if "Hora" in df.columns:
                df["Hora"] = df["Hora"].astype(str).apply(
                    lambda x: int(x.split(":")[0]) if ":" in x else pd.NA
                )
                df.dropna(subset=["Hora"], inplace=True)
                df["Hora"] = df["Hora"].astype(int)

            if "Fecha" in df.columns:
                df["Fecha_dt"] = pd.to_datetime(
                    df["Fecha"],
                    format='%d/%m/%Y',
                    errors="coerce"
                )
                if df["Fecha_dt"].isnull().any():
                    print(
                        f"Advertencia en {file}: Algunas fechas no se pudieron "
                        "convertir correctamente y serán eliminadas."
                    )
                    df.dropna(subset=["Fecha_dt"], inplace=True)

            if "Fecha_dt" in df.columns and "Hora" in df.columns:
                df = df.sort_values(by=["Fecha_dt", "Hora"])

            if "Fecha_dt" in df.columns:
                df = df[(df["Fecha_dt"] >= start_date) & (df["Fecha_dt"] <= end_date)]

            if "Fecha_dt" in df.columns:
                df["Fecha"] = df["Fecha_dt"].dt.strftime("%Y/%m/%d")
                df = df.drop(columns=["Fecha_dt"])

            output_file = file.replace("tratado.csv", "tratado_horario.csv")
            output_path = os.path.join(folder_path, output_file)

            cols_to_save = []
            if "Fecha" in df.columns:
                cols_to_save.append("Fecha")
            if "Hora" in df.columns:
                cols_to_save.append("Hora")
            other_cols = [col for col in df.columns if col not in ["Fecha", "Hora"]]
            df = df[cols_to_save + other_cols]

            df.to_csv(
                output_path,
                sep=CSV_SEPARATOR,
                index=False,
                encoding="ISO-8859-1",
                decimal=CSV_DECIMAL
            )
            print(f"Archivo tratado guardado como: {output_path}")

        except Exception as e:
            print(f"Error al procesar el archivo {file}: {e}")


def SAIH_calculate_15min_means(input_file, output_file, start_date, end_date):
    """Calcula medias horarias desde un CSV quinceminutal SAIH.

    El archivo de entrada debe contener, al menos, las columnas `Fecha`, `Hora`
    y una tercera columna de valores numéricos.
    """
    try:
        print(f"Procesando el archivo: {input_file}")

        df = pd.read_csv(
            input_file,
            sep=CSV_SEPARATOR,
            encoding="ISO-8859-1",
            engine="python",
            decimal=CSV_DECIMAL
        )

        if len(df.columns) < 3:
            raise ValueError(
                f"El archivo no tiene suficientes columnas para procesar. "
                f"Columnas detectadas: {list(df.columns)}"
            )

        value_col = df.columns[2]
        df[value_col] = pd.to_numeric(df[value_col], errors='coerce')

        df['Fecha'] = pd.to_datetime(df['Fecha'], format='%d/%m/%Y', errors='coerce')
        df['Hora'] = pd.to_datetime(df['Hora'], format='%H:%M:%S', errors='coerce').dt.hour

        df = df.dropna(subset=['Fecha', 'Hora'])
        df = df[(df['Fecha'] >= start_date) & (df['Fecha'] <= end_date)]

        hourly_means = df.groupby(['Fecha', 'Hora'], as_index=False)[value_col].mean()
        hourly_means['Fecha'] = hourly_means['Fecha'].dt.strftime('%d/%m/%Y')

        hourly_means.to_csv(
            output_file,
            sep=CSV_SEPARATOR,
            index=False,
            header=True,
            decimal=CSV_DECIMAL,
            encoding="ISO-8859-1"
        )

        print(f"Proceso completado. Archivo generado en: {output_file}")

        result_df = pd.read_csv(
            output_file,
            sep=CSV_SEPARATOR,
            decimal=CSV_DECIMAL,
            encoding="ISO-8859-1"
        )
        print(f"Número de registros en el archivo resultante: {len(result_df)}")

    except Exception as e:
        print(f"Error al procesar el archivo {input_file}: {e}")
        traceback.print_exc()


def SAIH_combine_hourly_csv_files(folder_path):
    """Combina horizontalmente archivos `*_tratado_horario.csv` en `_Histórico SAIH.csv`."""
    hist_file_path = os.path.join(folder_path, "_Histórico SAIH.csv")

    if not os.path.exists(hist_file_path):
        print(f"Aviso: El archivo '{hist_file_path}' no existe. Finalizando función.")
        return None

    try:
        df_historico = pd.read_csv(hist_file_path, sep=CSV_SEPARATOR, decimal=CSV_DECIMAL)
        print(f"Archivo histórico '{hist_file_path}' cargado.")
    except Exception as e:
        print(f"Error al leer el archivo histórico '{hist_file_path}': {e}")
        return None

    search_pattern = os.path.join(folder_path, "*_tratado_horario.csv")
    hourly_files = glob.glob(search_pattern)

    if not hourly_files:
        print(f"No se encontraron archivos que coincidan con '*_tratado_horario.csv' en '{folder_path}'.")
        return df_historico

    print(f"Archivos horarios encontrados: {len(hourly_files)}")
    processed_files_count = 0

    for file_path in hourly_files:
        try:
            df_hourly = pd.read_csv(file_path, sep=CSV_SEPARATOR, decimal=CSV_DECIMAL, usecols=[2])

            if not df_hourly.empty:
                col_name = df_hourly.columns[0]
                df_historico[col_name] = df_hourly.iloc[:, 0]
                print(f"Columna '{col_name}' del archivo '{os.path.basename(file_path)}' añadida.")
                processed_files_count += 1
            else:
                print(f"Aviso: El archivo '{os.path.basename(file_path)}' está vacío o no tiene la tercera columna.")

        except ValueError as ve:
            print(f"Error al procesar el archivo '{os.path.basename(file_path)}': {ve}. ¿Tiene al menos 3 columnas?")
            continue
        except Exception as e:
            print(f"Error inesperado al procesar el archivo '{os.path.basename(file_path)}': {e}")
            continue

    if processed_files_count > 0:
        try:
            df_historico.to_csv(hist_file_path, index=False, sep=CSV_SEPARATOR, decimal=CSV_DECIMAL)
            print(f"\\nDataFrame histórico actualizado y guardado en '{hist_file_path}'.")
        except Exception as e:
            print(f"Error al guardar el archivo histórico actualizado '{hist_file_path}': {e}")
            return None
    else:
        print("\\nNo se añadieron nuevas columnas. El archivo histórico no se modificó.")

    return df_historico


def SAIH_count_records(folder_path):
    """Cuenta registros de archivos `*_tratado_horario.csv` y combina si coinciden."""
    if not os.path.exists(folder_path):
        print(f"La ruta especificada no existe: {folder_path}")
        return

    print(f"Procesando archivos en la ruta: {folder_path}\\n")
    files = [file for file in os.listdir(folder_path) if file.endswith("tratado_horario.csv")]

    if not files:
        print("No se encontraron archivos que cumplan con el criterio.")
        return

    registros = []
    for file in files:
        file_path = os.path.join(folder_path, file)
        try:
            df = pd.read_csv(
                file_path,
                sep=CSV_SEPARATOR,
                encoding="ISO-8859-1",
                engine="python",
                decimal=CSV_DECIMAL
            )
            num_records = len(df)
            registros.append(num_records)
            print(f"Archivo: {file} -> Registros: {num_records}")
        except UnicodeDecodeError as e:
            print(f"Error de codificación al procesar el archivo {file}: {e}")
        except Exception as e:
            print(f"Error general al procesar el archivo {file}: {e}")

    if len(set(registros)) == 1:
        print("Todos los archivos contienen el mismo número de registros.")
        SAIH_combine_hourly_csv_files(folder_path)
    else:
        print("Los archivos NO contienen el mismo número de registros.")


def SAIH_replace_negatives_with_zero_df(df, column_name):
    """
    Reemplaza valores negativos por 0 en una columna de un DataFrame y devuelve una copia modificada.

    Args:
        df (pd.DataFrame): DataFrame de entrada.
        column_name (str): Nombre de la columna a procesar.

    Returns:
        pd.DataFrame: Copia del DataFrame con los valores negativos en la columna especificada reemplazados por 0.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("El argumento 'df' debe ser un pandas DataFrame.")

    df_out = df.copy()

    if column_name not in df_out.columns:
        print(f"Advertencia: columna '{column_name}' no encontrada en el DataFrame. No se realizó ningún cambio.")
        return df_out

    # Convertir a numérico (coerce convierte valores no convertibles a NaN)
    df_out[column_name] = pd.to_numeric(df_out[column_name], errors='coerce')

    negative_mask = df_out[column_name] < 0
    num_negatives = int(negative_mask.sum())

    if num_negatives > 0:
        df_out.loc[negative_mask, column_name] = 0
        print(f"Reemplazados {num_negatives} valores negativos en la columna '{column_name}' por 0.")
    else:
        print(f"No se encontraron valores negativos en la columna '{column_name}'.")

    return df_out
