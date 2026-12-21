# Predicción de Caudales del Río Tiétar (TSF-Tiétar)

Repositorio de **código de referencia metodológica** de la investigación sobre **predicción horaria multihorizonte de caudales en el río Tiétar** mediante modelos de aprendizaje profundo (LSTM, TCN, Transformers y arquitecturas híbridas en PyTorch).

> **Alcance del repositorio (código de referencia — datos no incluidos):**
> Este repositorio se publica con fines de **documentación metodológica y revisión por pares**. **No incluye** los archivos CSV ni las series temporales originales (HISVAR, SAIH, ERA5/Copernicus), ni la carpeta `03_Modelado/preprocessing/` ni los arrays pesados `*.npz`. Los cuadernos se distribuyen **sin salidas guardadas**; su ejecución completa requiere aportar datos compatibles en las rutas configuradas mediante `.env`.
>
> Por **limitaciones de tamaño del repositorio**, en `03_Modelado/experiments/` y `03_Modelado/models/` se incluyen únicamente los artefactos ligeros (métricas, gráficas, esquemas y *checkpoints*) correspondientes a los **modelos candidatos de referencia seleccionados en la tesis** (`Caso_1_Exp019_transformer` en el Caso 1; `Caso_2_Exp005_Transformer` y su antecedente competitivo `Caso_2_Exp002_TCN` en el Caso 2), junto con los **modelos `.onnx`** de `experiments/visualizacion/` y los registros de **`experiments/tensorboard/`** de la campaña. El resto de artefactos experimentales permanece excluido en `.gitignore`.

El proyecto aborda dos casos de estudio:
- **Caso 1:** Caudal regulado en la estación de aforo **Pozo del Rey** (`CaudalPozoRey(m3s)`).
- **Caso 2:** Caudal de entrada al embalse **Torrejón-Tiétar** (`CaudalEntrante1H(m3s)`).

---

## Estructura del repositorio

```text
├── 01_Datos/
│   ├── COPERNICUS.ipynb               # Descarga y procesado de reanálisis ERA5 (Copernicus)
│   ├── HISVAR.ipynb                   # Procesado de series históricas HISVAR (embalse)
│   └── SAIH.ipynb                     # Procesado de registros quinceminutales/horarios SAIH
├── 02_EDA/
│   ├── 02.01_Fase_comun.ipynb         # EDA común, calidad, estacionariedad y alineación
│   ├── 02.02_Caso1_PozoDelRey.ipynb   # Análisis y exportación canónica para Caso 1
│   └── 02.03_Caso2_CaudalEntrante.ipynb # Análisis y exportación canónica para Caso 2
├── 03_Modelado/
│   ├── Entrenamientos_Caso1.ipynb     # Experimentos de modelado DL para Caso 1
│   └── Entrenamientos_Caso2.ipynb     # Experimentos de modelado DL para Caso 2
├── scripts/
│   ├── helpers_data_prep.py           # Funciones de extracción, limpieza y fusión de datos
│   ├── helpers_eda.py                 # Funciones de EDA, linaje y exportación
│   ├── helpers_modelo.py              # Ventanas supervisadas, evaluación, gráficas y telemetría
│   └── arquitecturas.py               # Arquitecturas PyTorch (LSTM, Seq2Seq, TCN, Transformer, pérdidas)
├── .gitignore
├── requirements.txt
└── README.md
```

> **Nota sobre artefactos en `03_Modelado/`:** `03_Modelado/preprocessing/` y los arrays `*.npz` están excluidos en `.gitignore`. De `03_Modelado/experiments/` y `03_Modelado/models/` se incluyen únicamente los artefactos ligeros y *checkpoints* de los modelos candidatos de referencia (`Caso_1_Exp019_transformer`, `Caso_2_Exp005_Transformer` y `Caso_2_Exp002_TCN`), los esquemas `.onnx` de `visualizacion/` y los registros de `tensorboard/`.

---

## Requisitos e instalación

El proyecto está probado con **Python 3.10.x** (`3.10.16`).

```bash
pip install -r requirements.txt
```

Consideraciones adicionales para dependencias nativas:
- **PyTorch con GPU (CUDA):** instalar la variante de `torch` compatible con tu versión de CUDA.
- **Datos GRIB (Copernicus ERA5):** `pygrib` requiere librerías nativas (`eccodes`). En entornos Conda se recomienda:
  ```bash
  conda install -c conda-forge eccodes pygrib cdsapi
  ```
- **Visualización de arquitecturas (`torchview`):** requiere el ejecutable `dot` de Graphviz en el sistema (`conda install -c conda-forge graphviz python-graphviz`).

---

## Configuración de variables de entorno (`.env`)

Los cuadernos y scripts cargan su configuración mediante `python-dotenv` (`load_dotenv()`). Crea un archivo `.env` en la raíz del repositorio con las siguientes variables según tu entorno local:

| Variable | Uso en el código | Descripción |
| :--- | :--- | :--- |
| `RUTA_PROYECTO` | `01_Datos/*`, `02_EDA/*`, `03_Modelado/*` | Ruta absoluta a la raíz del repositorio (si no se define o no existe, los cuadernos la detectan automáticamente buscando `README.md`, `requirements.txt` o `.git`). |
| `RUTA_BASE` | `scripts/helpers_data_prep.py` | Directorio base usado por `_resolve_env_path()` para resolver rutas relativas de entorno. |
| `RUTA_DATOS` | `scripts/helpers_data_prep.py` | Ruta raíz de almacenamiento de datos brutos/intermedios. |
| `RUTA_COPERNICUS` | `01_Datos/COPERNICUS.ipynb`, `helpers_data_prep.py` | Carpeta con los ficheros y series procesadas de ERA5 (Copernicus). |
| `RUTA_DESCARGAS` | `01_Datos/COPERNICUS.ipynb`, `helpers_data_prep.py` | Carpeta temporal de descarga para ficheros GRIB de ERA5. |
| `RUTA_HISVAR` | `01_Datos/HISVAR.ipynb` | Carpeta con los archivos históricos HISVAR del embalse. |
| `RUTA_SAIH_TIETAR` | `01_Datos/SAIH.ipynb` | Carpeta con los registros de estaciones SAIH de la cuenca del Tiétar. |
| `RUTA_EDA` | `01_Datos/*`, `02_EDA/*` | Carpeta de trabajo y salida para los resultados del análisis exploratorio. |
| `API_TOKEN_COPERNICUS` | `01_Datos/COPERNICUS.ipynb` | Clave API personal de Copernicus Climate Data Store (CDS) para `cdsapi`. |

Ejemplo de `.env`:

```env
RUTA_PROYECTO=/ruta/al/repositorio
RUTA_BASE=/ruta/a/los/datos
RUTA_DATOS=/ruta/a/los/datos
RUTA_COPERNICUS=/ruta/a/los/datos/COPERNICUS
RUTA_DESCARGAS=/ruta/a/los/datos/DESCARGAS
RUTA_HISVAR=/ruta/a/los/datos/HISVAR
RUTA_SAIH_TIETAR=/ruta/a/los/datos/SAIH_TIETAR
RUTA_EDA=/ruta/al/repositorio/02_EDA
API_TOKEN_COPERNICUS=tu_api_token_cds
```

---

## Flujo de ejecución (referencia metodológica)

> Para ejecutar el flujo completo en local es necesario disponer previamente de las series originales o de un conjunto compatible en las variables de `.env`; las tablas y figuras resultantes de la investigación se consultan directamente en la tesis y en los artículos asociados.

1. **Preparación de fuentes (`01_Datos/`):** `COPERNICUS.ipynb`, `HISVAR.ipynb` y `SAIH.ipynb` documentan la ingesta, limpieza y homogeneización de las series horarias meteorológicas e hidrológicas.
2. **Análisis exploratorio y exportación (`02_EDA/`):** `02.01_Fase_comun.ipynb`, `02.02_Caso1_PozoDelRey.ipynb` y `02.03_Caso2_CaudalEntrante.ipynb` documentan el preprocesado común, las reglas de calidad, la selección de variables y la exportación de matrices para Deep Learning.
3. **Modelado y evaluación (`03_Modelado/`):** `Entrenamientos_Caso1.ipynb` y `Entrenamientos_Caso2.ipynb` documentan el entrenamiento de las arquitecturas de `scripts/arquitecturas.py`, el registro en TensorBoard, la exportación de grafos (`ONNX` / `torchview`) y la evaluación hidrológica (`NSE`, `KGE`, `PBIAS`, `RMSE`, `MAE`, $R^2$ y análisis de crecidas).

---

## Reproducibilidad

Los cuadernos de modelado fijan la semilla aleatoria (`seed = 42` en Python, NumPy y PyTorch) y configuran automáticamente `CUBLAS_WORKSPACE_CONFIG` en tiempo de ejecución para garantizar determinismo en CUDA.
