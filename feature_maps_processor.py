from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
import re

import numpy as np
import pandas as pd

from tifffile import TiffFile, imwrite
from skimage.measure import label

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors


# ============================================================
# REQUIRED INPUT COLUMNS
# ============================================================
REQUIRED_COLUMNS = [
    "Id",
    "X1, Bounding Box (Local, Pixel)",
    "X2, Bounding Box (Local, Pixel)",
    "Y1, Bounding Box (Local, Pixel)",
    "Y2, Bounding Box (Local, Pixel)",
    "Z1, Bounding Box (Local, Pixel)",
    "Z2, Bounding Box (Local, Pixel)",
]


# ============================================================
# DERIVED GEOMETRY COLUMNS
# ============================================================
COL_X1 = "X1, Bounding Box (Local, Pixel)"
COL_X2 = "X2, Bounding Box (Local, Pixel)"
COL_Y1 = "Y1, Bounding Box (Local, Pixel)"
COL_Y2 = "Y2, Bounding Box (Local, Pixel)"
COL_Z1 = "Z1, Bounding Box (Local, Pixel)"
COL_Z2 = "Z2, Bounding Box (Local, Pixel)"

COL_SIZE_X = "SizeX, Bounding Box (Local, Pixel)"
COL_SIZE_Y = "SizeY, Bounding Box (Local, Pixel)"
COL_SIZE_Z = "SizeZ, Bounding Box (Local, Pixel)"

COL_CENTER_X = "CenterX, Bounding Box (Local, Pixel)"
COL_CENTER_Y = "CenterY, Bounding Box (Local, Pixel)"
COL_CENTER_Z = "CenterZ, Bounding Box (Local, Pixel)"

COL_AREA_XY = "AreaXY, Bounding Box (Local, Pixel^2)"
COL_VOLUME = "Volume, Bounding Box (Local, Pixel^3)"

COL_X1_GLOBAL = "X1, Bounding Box (Global, Pixel)"
COL_X2_GLOBAL = "X2, Bounding Box (Global, Pixel)"
COL_Y1_GLOBAL = "Y1, Bounding Box (Global, Pixel)"
COL_Y2_GLOBAL = "Y2, Bounding Box (Global, Pixel)"
COL_Z1_GLOBAL = "Z1, Bounding Box (Global, Pixel)"
COL_Z2_GLOBAL = "Z2, Bounding Box (Global, Pixel)"

COL_CENTER_X_GLOBAL = "CenterX, Bounding Box (Global, Pixel)"
COL_CENTER_Y_GLOBAL = "CenterY, Bounding Box (Global, Pixel)"
COL_CENTER_Z_GLOBAL = "CenterZ, Bounding Box (Global, Pixel)"


# ============================================================
# AVAILABLE AUTOMATIC FEATURES
# ============================================================
AUTO_FEATURE_CATALOG = {
    "cell_count": {
        "source_column": "Id",
        "agg": "count_unique_id",
    },
    "mean_area_xy_px2": {
        "source_column": COL_AREA_XY,
        "agg": "mean",
    },
    "median_area_xy_px2": {
        "source_column": COL_AREA_XY,
        "agg": "median",
    },
    "mean_volume_px3": {
        "source_column": COL_VOLUME,
        "agg": "mean",
    },
    "median_volume_px3": {
        "source_column": COL_VOLUME,
        "agg": "median",
    },
    "mean_size_x_px": {
        "source_column": COL_SIZE_X,
        "agg": "mean",
    },
    "mean_size_y_px": {
        "source_column": COL_SIZE_Y,
        "agg": "mean",
    },
    "mean_size_z_px": {
        "source_column": COL_SIZE_Z,
        "agg": "mean",
    },
}


VALID_AGGREGATIONS = {
    "mean",
    "median",
    "sum",
    "min",
    "max",
    "count_rows",
    "count_unique_id",
}


# ============================================================
# GENERAL UTILITIES
# ============================================================
def _log(log_cb, msg: str):
    """Envía un mensaje al callback de log si existe."""
    if log_cb:
        log_cb(msg)


def _progress(progress_cb, pct: float, msg: str):
    """Actualiza el progreso mediante callback si existe."""
    if progress_cb:
        progress_cb(float(pct), msg)


def safe_filename(text: str, max_len: int = 120) -> str:
    """Convierte un texto arbitrario en un nombre de archivo seguro."""
    text = str(text).strip().lower()
    text = re.sub(r"[^\w\-\.]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    if not text:
        text = "feature"
    return text[:max_len]


# ============================================================
# TABLE READING
# ============================================================
def read_table(file_path: Path | str) -> pd.DataFrame:
    """Lee un archivo tabular soportado y devuelve un DataFrame."""
    file_path = Path(file_path)
    ext = file_path.suffix.lower()

    if ext == ".csv":
        try:
            return pd.read_csv(file_path)
        except UnicodeDecodeError:
            return pd.read_csv(file_path, encoding="latin-1")

    if ext in {".xlsx", ".xls"}:
        return pd.read_excel(file_path)

    raise ValueError(f"Unsupported file format: {file_path}")


def list_supported_table_files(input_folder: str | Path) -> list[Path]:
    """Devuelve la lista de archivos tabulares soportados dentro de una carpeta."""
    input_dir = Path(input_folder)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input folder does not exist: {input_dir}")

    files = sorted(
        [
            f for f in input_dir.iterdir()
            if f.is_file()
            and f.suffix.lower() in {".xlsx", ".xls", ".csv"}
            and not f.name.startswith("~$")
        ]
    )
    return files


# ============================================================
# CROP ID
# ============================================================
def extract_crop_id(filename: str) -> str:
    """Extrae el identificador correcto del objeto desde el nombre del archivo.

    """
    name = Path(filename).name.lower()

    if " - " in name:
        right_part = name.split(" - ")[-1]
        match = re.search(r"(obj[_-]?\d+)", right_part, re.IGNORECASE)
        if match:
            return match.group(1).lower()

    matches = re.findall(r"(obj[_-]?\d+)", name, re.IGNORECASE)
    if matches:
        return matches[-1].lower()

    cleaned = re.sub(r"(\.ome)?(\.tif|\.tiff|\.xlsx|\.xls|\.csv)$", "", name, flags=re.IGNORECASE)
    return cleaned


def crop_id_to_numeric_id(crop_id: str):
    """Convierte un crop_id tipo obj_0001 en su identificador numérico."""
    match = re.search(r"obj[_-]?(\d+)", str(crop_id), re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None


# ============================================================
# COLUMN VALIDATION / PREPARATION
# ============================================================
def validate_required_columns(df: pd.DataFrame, file_name: str = ""):
    """Comprueba que el DataFrame contiene todas las columnas obligatorias."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        extra = f" in {file_name}" if file_name else ""
        raise ValueError(f"Missing required columns{extra}: {missing}")


def to_numeric_series(df: pd.DataFrame, col_name: str) -> pd.Series:
    """Convierte una columna a numérico con coerción a NaN si no es válida."""
    return pd.to_numeric(df[col_name], errors="coerce")


def add_derived_geometry_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula tamaño, centro, área y volumen a partir del bounding box local."""
    df = df.copy()

    x1 = to_numeric_series(df, COL_X1)
    x2 = to_numeric_series(df, COL_X2)
    y1 = to_numeric_series(df, COL_Y1)
    y2 = to_numeric_series(df, COL_Y2)
    z1 = to_numeric_series(df, COL_Z1)
    z2 = to_numeric_series(df, COL_Z2)

    df[COL_SIZE_X] = x2 - x1 + 1
    df[COL_SIZE_Y] = y2 - y1 + 1
    df[COL_SIZE_Z] = z2 - z1 + 1

    df[COL_CENTER_X] = (x1 + x2) / 2.0
    df[COL_CENTER_Y] = (y1 + y2) / 2.0
    df[COL_CENTER_Z] = (z1 + z2) / 2.0

    df[COL_AREA_XY] = df[COL_SIZE_X] * df[COL_SIZE_Y]
    df[COL_VOLUME] = df[COL_SIZE_X] * df[COL_SIZE_Y] * df[COL_SIZE_Z]

    return df


def validate_derived_geometry(df: pd.DataFrame, file_name: str = ""):
    """Verifica que las columnas geométricas derivadas no tengan tamaños negativos o nulos inesperados."""
    problems = []

    for col in [COL_SIZE_X, COL_SIZE_Y, COL_SIZE_Z]:
        vals = pd.to_numeric(df[col], errors="coerce")
        if (vals <= 0).any():
            problems.append(col)

    if problems:
        extra = f" in {file_name}" if file_name else ""
        raise ValueError(
            f"Invalid bounding box values detected{extra}. "
            f"The following derived sizes contain values <= 0: {problems}"
        )


def get_reserved_feature_columns() -> set[str]:
    """Devuelve el conjunto de columnas reservadas que no deben ofrecerse como features dinámicas."""
    return {
        "crop_id",
        "obj_numeric_id",
        "n_rows",
        "crop_origin_x_px",
        "crop_origin_y_px",
        "crop_origin_z_px",
        COL_SIZE_X,
        COL_SIZE_Y,
        COL_SIZE_Z,
        COL_CENTER_X,
        COL_CENTER_Y,
        COL_CENTER_Z,
        COL_AREA_XY,
        COL_VOLUME,
        COL_X1_GLOBAL,
        COL_X2_GLOBAL,
        COL_Y1_GLOBAL,
        COL_Y2_GLOBAL,
        COL_Z1_GLOBAL,
        COL_Z2_GLOBAL,
        COL_CENTER_X_GLOBAL,
        COL_CENTER_Y_GLOBAL,
        COL_CENTER_Z_GLOBAL,
    }


def get_numeric_candidate_columns(df: pd.DataFrame) -> list[str]:
    """Detecta columnas numéricas candidatas para generar features dinámicas."""
    reserved = get_reserved_feature_columns()
    candidates = []

    for col in df.columns:
        if col in REQUIRED_COLUMNS:
            continue
        if col in reserved:
            continue
        if col == "Name":
            continue

        vals = pd.to_numeric(df[col], errors="coerce")
        if vals.notna().any():
            candidates.append(col)

    return sorted(candidates, key=lambda s: s.lower())


def discover_common_numeric_feature_columns(input_folder: str, log_cb=None) -> list[str]:
    """Escanea todos los archivos de entrada y devuelve las columnas numéricas comunes utilizables como features."""
    files = list_supported_table_files(input_folder)
    if not files:
        raise FileNotFoundError("No .xlsx, .xls, or .csv files were found in the input folder.")

    common_cols = None
    valid_files = 0

    for file_path in files:
        try:
            df = read_table(file_path)
            if df.empty:
                _log(log_cb, f"[INFO] Empty file skipped while scanning columns: {file_path.name}")
                continue

            validate_required_columns(df, file_path.name)
            df = add_derived_geometry_columns(df)
            validate_derived_geometry(df, file_path.name)

            cols = set(get_numeric_candidate_columns(df))

            if common_cols is None:
                common_cols = cols
            else:
                common_cols &= cols

            valid_files += 1

        except Exception as e:
            _log(log_cb, f"[WARNING] File skipped while scanning columns: {file_path.name} -> {e}")

    if valid_files == 0:
        raise ValueError("No valid input files were found while scanning columns.")

    return sorted(common_cols or [], key=lambda s: s.lower())


# ============================================================
# LOW-RES + CROP OFFSETS
# ============================================================
def get_lowres_shape(path: str):
    """Lee la imagen low-resolution y devuelve su forma como Z,Y,X."""
    with TiffFile(path) as tf:
        arr = tf.asarray()

    if arr.ndim == 3:
        z, y, x = arr.shape
        return z, y, x

    if arr.ndim == 4:
        if arr.shape[0] <= 10 and arr.shape[1] > 10:
            _, z, y, x = arr.shape
            return z, y, x
        else:
            z, _, y, x = arr.shape
            return z, y, x

    raise ValueError(f"Unsupported low-resolution format. Found shape: {arr.shape}")


def compute_crop_offsets(objects_csv_path: str, lowres_shape, downsample_factor: int, margin: int):
    """Calcula el origen global de cada crop a partir del CSV de objetos de baja resolución."""
    df = pd.read_csv(objects_csv_path)

    required_cols = {"id", "z_min", "y_min", "x_min"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in OBJECTS_CSV_PATH: {missing}")

    z_low, y_low, x_low = lowres_shape
    scale_x = float(downsample_factor)
    scale_y = float(downsample_factor)

    offsets = {}

    for _, row in df.iterrows():
        obj_id = int(row["id"])

        x_min = float(row["x_min"])
        y_min = float(row["y_min"])
        z_min = float(row["z_min"])

        x0 = int(max(0, np.floor(x_min * scale_x) - margin))
        y0 = int(max(0, np.floor(y_min * scale_y) - margin))
        z0 = int(max(0, np.floor(z_min)))

        crop_id = f"obj_{obj_id:04d}"

        offsets[crop_id.lower()] = {
            "crop_origin_x_px": x0,
            "crop_origin_y_px": y0,
            "crop_origin_z_px": z0,
            "x_min_lowres": x_min,
            "y_min_lowres": y_min,
            "z_min_lowres": z_min,
            "scale_x_used": scale_x,
            "scale_y_used": scale_y,
            "margin_used": margin,
            "lowres_z_dim": z_low,
            "lowres_y_dim": y_low,
            "lowres_x_dim": x_low,
        }

    return offsets


# ============================================================
# ADD GLOBAL COORDINATES
# ============================================================
def add_global_coordinates(df: pd.DataFrame, offsets: dict) -> pd.DataFrame:
    """Añade coordenadas globales de bounding box y centros a partir del origen de cada crop."""
    df = df.copy()

    df["crop_origin_x_px"] = df["crop_id"].map(
        lambda c: offsets.get(str(c).lower(), {}).get("crop_origin_x_px")
    )
    df["crop_origin_y_px"] = df["crop_id"].map(
        lambda c: offsets.get(str(c).lower(), {}).get("crop_origin_y_px")
    )
    df["crop_origin_z_px"] = df["crop_id"].map(
        lambda c: offsets.get(str(c).lower(), {}).get("crop_origin_z_px")
    )

    missing_offsets = df.loc[
        df[["crop_origin_x_px", "crop_origin_y_px", "crop_origin_z_px"]].isna().any(axis=1),
        "crop_id"
    ].dropna().unique()

    if len(missing_offsets) > 0:
        raise ValueError(
            "Some crop_id values were not found in the offsets table generated from objects_csv_path: "
            f"{list(missing_offsets)[:20]}"
        )

    ox = pd.to_numeric(df["crop_origin_x_px"], errors="coerce")
    oy = pd.to_numeric(df["crop_origin_y_px"], errors="coerce")
    oz = pd.to_numeric(df["crop_origin_z_px"], errors="coerce")

    df[COL_X1_GLOBAL] = pd.to_numeric(df[COL_X1], errors="coerce") + ox
    df[COL_X2_GLOBAL] = pd.to_numeric(df[COL_X2], errors="coerce") + ox
    df[COL_Y1_GLOBAL] = pd.to_numeric(df[COL_Y1], errors="coerce") + oy
    df[COL_Y2_GLOBAL] = pd.to_numeric(df[COL_Y2], errors="coerce") + oy
    df[COL_Z1_GLOBAL] = pd.to_numeric(df[COL_Z1], errors="coerce") + oz
    df[COL_Z2_GLOBAL] = pd.to_numeric(df[COL_Z2], errors="coerce") + oz

    df[COL_CENTER_X_GLOBAL] = pd.to_numeric(df[COL_CENTER_X], errors="coerce") + ox
    df[COL_CENTER_Y_GLOBAL] = pd.to_numeric(df[COL_CENTER_Y], errors="coerce") + oy
    df[COL_CENTER_Z_GLOBAL] = pd.to_numeric(df[COL_CENTER_Z], errors="coerce") + oz

    return df


# ============================================================
# COLUMN REORDERING
# ============================================================
def reorder_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Reordena columnas para que el CSV final tenga una estructura clara y consistente."""
    preferred_order = [
        "crop_id",
        "crop_origin_x_px",
        "crop_origin_y_px",
        "crop_origin_z_px",
        "Id",
        "Name",
        COL_X1,
        COL_X2,
        COL_Y1,
        COL_Y2,
        COL_Z1,
        COL_Z2,
        COL_X1_GLOBAL,
        COL_X2_GLOBAL,
        COL_Y1_GLOBAL,
        COL_Y2_GLOBAL,
        COL_Z1_GLOBAL,
        COL_Z2_GLOBAL,
        COL_SIZE_X,
        COL_SIZE_Y,
        COL_SIZE_Z,
        COL_CENTER_X,
        COL_CENTER_Y,
        COL_CENTER_Z,
        COL_CENTER_X_GLOBAL,
        COL_CENTER_Y_GLOBAL,
        COL_CENTER_Z_GLOBAL,
        COL_AREA_XY,
        COL_VOLUME,
    ]

    existing_preferred = [col for col in preferred_order if col in df.columns]
    remaining = [col for col in df.columns if col not in existing_preferred]

    return df[existing_preferred + remaining]


# ============================================================
# PROCESS A SINGLE CROP TABLE
# ============================================================
def process_file(file_path: Path, log_cb=None) -> pd.DataFrame | None:
    """Lee, valida y prepara un archivo individual de crop table."""
    try:
        df = read_table(file_path)
    except Exception as e:
        _log(log_cb, f"[ERROR] Could not read {file_path.name}: {e}")
        return None

    if df.empty:
        _log(log_cb, f"[INFO] Empty file skipped: {file_path.name}")
        return None

    validate_required_columns(df, file_path.name)
    df = add_derived_geometry_columns(df)
    validate_derived_geometry(df, file_path.name)

    crop_id = extract_crop_id(file_path.name)
    df["crop_id"] = crop_id

    _log(log_cb, f"[OK] {file_path.name} processed correctly.")
    return df


# ============================================================
# LOAD LOW-RES OME-TIFF AS CZYX
# ============================================================
def load_lowres_ome_as_czyx(path: str):
    """Carga la imagen OME-TIFF low-resolution y la devuelve con ejes C,Z,Y,X."""
    with TiffFile(path) as tf:
        arr = tf.asarray()

    arr = np.asarray(arr)

    if arr.ndim == 4:
        if arr.shape[0] <= 10 and arr.shape[1] > 1:
            data_czyx = arr
        else:
            data_czyx = np.transpose(arr, (1, 0, 2, 3))
    elif arr.ndim == 3:
        data_czyx = arr[None, ...]
    else:
        raise ValueError(f"Unsupported low-resolution shape: {arr.shape}")

    original_channel_names = [f"orig_ch_{i}" for i in range(data_czyx.shape[0])]
    return data_czyx, original_channel_names


# ============================================================
# BINARY MASK / LABEL MASK
# ============================================================
def load_binary_mask_as_zyx(path: str) -> np.ndarray:
    """Carga una máscara binaria TIFF y la devuelve con ejes Z,Y,X."""
    with TiffFile(path) as tf:
        arr = tf.asarray()

    arr = np.asarray(arr)

    if arr.ndim == 3:
        return arr

    if arr.ndim == 4:
        if arr.shape[0] == 1:
            return arr[0]
        if arr.shape[1] == 1:
            return arr[:, 0]

    raise ValueError(f"Unsupported mask shape: {arr.shape}")


def build_labeled_mask_from_binary(binary_mask_zyx: np.ndarray) -> np.ndarray:
    """Etiqueta componentes conectados de una máscara binaria para obtener labels enteros."""
    mask_bool = binary_mask_zyx > 0
    labeled = label(mask_bool, connectivity=1)
    return labeled.astype(np.int32)


# ============================================================
# FEATURE HANDLING
# ============================================================
def sanitize_feature_name(text: str) -> str:
    """Genera un nombre de feature seguro a partir de un texto arbitrario."""
    text = str(text).strip().lower()
    text = re.sub(r"[^\w]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text


def build_feature_specs(auto_features: list[str], excel_features: list[dict]) -> list[dict]:
    """Construye la lista final de especificaciones de features automáticas y dinámicas."""
    specs = []
    used_names = set()

    for feat in auto_features:
        if feat not in AUTO_FEATURE_CATALOG:
            raise ValueError(f"Unknown automatic feature: {feat}")

        spec = {"output_name": feat, "feature_type": "automatic"}
        spec.update(AUTO_FEATURE_CATALOG[feat])

        if spec["output_name"] in used_names:
            raise ValueError(f"Duplicated feature output name: {spec['output_name']}")

        specs.append(spec)
        used_names.add(spec["output_name"])

    for item in excel_features:
        source_column = item.get("source_column")
        agg = item.get("agg")

        if not source_column:
            raise ValueError("Each Excel feature must define 'source_column'.")

        if agg not in VALID_AGGREGATIONS:
            raise ValueError(f"Unsupported aggregation for Excel feature: {agg}")

        output_name = item.get("output_name")
        if not output_name:
            output_name = f"{agg}_{sanitize_feature_name(source_column)}"

        if output_name in used_names:
            raise ValueError(f"Duplicated feature output name: {output_name}")

        specs.append({
            "output_name": output_name,
            "source_column": source_column,
            "agg": agg,
            "feature_type": "excel_dynamic",
        })
        used_names.add(output_name)

    if not specs:
        raise ValueError("No features were selected.")

    return specs


def aggregate_feature(group: pd.DataFrame, source_column: str | None, agg: str):
    """Aplica una agregación sobre una columna del grupo para producir un valor por crop."""
    if agg == "count_rows":
        return float(len(group))

    if agg == "count_unique_id":
        if source_column is None or source_column not in group.columns:
            return float(group.index.nunique())
        return float(group[source_column].nunique())

    if source_column is None:
        return np.nan

    if source_column not in group.columns:
        return np.nan

    vals = pd.to_numeric(group[source_column], errors="coerce").dropna()
    if len(vals) == 0:
        return np.nan

    if agg == "mean":
        return float(vals.mean())
    if agg == "median":
        return float(vals.median())
    if agg == "sum":
        return float(vals.sum())
    if agg == "min":
        return float(vals.min())
    if agg == "max":
        return float(vals.max())

    raise ValueError(f"Unsupported aggregation: {agg}")


def build_feature_summary(df: pd.DataFrame, feature_specs: list[dict]) -> pd.DataFrame:
    """Agrupa por crop_id y calcula el resumen de features seleccionadas."""
    if "crop_id" not in df.columns:
        raise ValueError("The merged table must contain the 'crop_id' column.")

    grouped = df.groupby("crop_id", dropna=False)
    rows = []

    for crop_id, g in grouped:
        row = {
            "crop_id": crop_id,
            "obj_numeric_id": crop_id_to_numeric_id(crop_id),
            "n_rows": len(g),
        }

        for spec in feature_specs:
            row[spec["output_name"]] = aggregate_feature(
                g,
                spec.get("source_column"),
                spec["agg"]
            )

        rows.append(row)

    return pd.DataFrame(rows)


def get_feature_display_range(
    values: np.ndarray,
    use_robust_normalization: bool = True,
    robust_low_percentile: float = 1,
    robust_high_percentile: float = 99,
):
    """Calcula el rango real usado para normalizar/visualizar una feature."""
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]

    if vals.size == 0:
        return np.nan, np.nan, np.nan, np.nan

    real_min = float(np.min(vals))
    real_max = float(np.max(vals))

    if use_robust_normalization:
        display_min = float(np.percentile(vals, robust_low_percentile))
        display_max = float(np.percentile(vals, robust_high_percentile))
    else:
        display_min = real_min
        display_max = real_max

    return real_min, real_max, display_min, display_max


def build_feature_ranges_summary(
    summary_df: pd.DataFrame,
    feature_specs: list[dict],
    use_robust_normalization: bool = True,
    robust_low_percentile: float = 1,
    robust_high_percentile: float = 99,
) -> pd.DataFrame:
    """Construye un resumen global por característica con min/max real y rango de visualización."""
    rows = []

    for spec in feature_specs:
        feat_name = spec["output_name"]

        if feat_name not in summary_df.columns:
            rows.append({
                "feature_name": feat_name,
                "real_min_value": np.nan,
                "real_max_value": np.nan,
                "display_min_value": np.nan,
                "display_max_value": np.nan,
                "normalization": "robust_percentile" if use_robust_normalization else "min_max",
                "robust_low_percentile": robust_low_percentile if use_robust_normalization else np.nan,
                "robust_high_percentile": robust_high_percentile if use_robust_normalization else np.nan,
            })
            continue

        vals = pd.to_numeric(summary_df[feat_name], errors="coerce").dropna().to_numpy(dtype=float)
        real_min, real_max, display_min, display_max = get_feature_display_range(
            vals,
            use_robust_normalization=use_robust_normalization,
            robust_low_percentile=robust_low_percentile,
            robust_high_percentile=robust_high_percentile,
        )

        rows.append({
            "feature_name": feat_name,
            "real_min_value": real_min,
            "real_max_value": real_max,
            "display_min_value": display_min,
            "display_max_value": display_max,
            "normalization": "robust_percentile" if use_robust_normalization else "min_max",
            "robust_low_percentile": robust_low_percentile if use_robust_normalization else np.nan,
            "robust_high_percentile": robust_high_percentile if use_robust_normalization else np.nan,
        })

    return pd.DataFrame(rows)


# ============================================================
# FEATURE MAPS
# ============================================================
def normalize_to_uint8(
    values_3d: np.ndarray,
    valid_mask: np.ndarray,
    use_robust_normalization=True,
    robust_low_percentile=1,
    robust_high_percentile=99
) -> np.ndarray:
    """Normaliza un volumen de valores reales a uint8 usando normalización robusta o clásica."""
    out = np.zeros(values_3d.shape, dtype=np.uint8)

    vals = values_3d[valid_mask]
    vals = vals[np.isfinite(vals)]

    if vals.size == 0:
        return out

    if use_robust_normalization:
        vmin = np.percentile(vals, robust_low_percentile)
        vmax = np.percentile(vals, robust_high_percentile)
    else:
        vmin = vals.min()
        vmax = vals.max()

    if not np.isfinite(vmin) or not np.isfinite(vmax):
        return out

    if vmax <= vmin:
        out[valid_mask] = 255
        return out

    norm = (values_3d - vmin) / (vmax - vmin)
    norm = np.clip(norm, 0, 1)
    out = (norm * 255).astype(np.uint8)
    out[~valid_mask] = 0
    return out


def build_raw_feature_maps_from_labeled_mask(
    labeled_mask_zyx: np.ndarray,
    summary_df: pd.DataFrame,
    feature_specs: list[dict],
) -> tuple[np.ndarray, np.ndarray]:
    """Construye mapas reales por feature sobre la máscara.

    Devuelve:
        raw_stack: float32 con forma (F,Z,Y,X), valores reales por objeto.
        valid_stack: bool con forma (F,Z,Y,X), True donde existe valor válido.
    """
    z, y, x = labeled_mask_zyx.shape
    raw_stack = np.zeros((len(feature_specs), z, y, x), dtype=np.float32)
    valid_stack = np.zeros((len(feature_specs), z, y, x), dtype=bool)

    summary_df = summary_df.copy()
    if "obj_numeric_id" not in summary_df.columns:
        summary_df["obj_numeric_id"] = summary_df["crop_id"].map(crop_id_to_numeric_id)

    labels_present = np.unique(labeled_mask_zyx)
    labels_present = labels_present[labels_present > 0]

    for i, spec in enumerate(feature_specs):
        feat_name = spec["output_name"]

        value_by_label = {}
        for _, row in summary_df.iterrows():
            obj_id = row["obj_numeric_id"]
            if pd.isna(obj_id):
                continue
            value_by_label[int(obj_id)] = row.get(feat_name, np.nan)

        for lab in labels_present:
            lab_int = int(lab)
            if lab_int not in value_by_label:
                continue

            value = value_by_label[lab_int]
            if pd.isna(value):
                continue

            mask_lab = labeled_mask_zyx == lab
            raw_stack[i, mask_lab] = float(value)
            valid_stack[i, mask_lab] = True

    return raw_stack, valid_stack


def build_feature_maps_from_labeled_mask(
    labeled_mask_zyx: np.ndarray,
    summary_df: pd.DataFrame,
    feature_specs: list[dict],
    use_robust_normalization=True,
    robust_low_percentile=1,
    robust_high_percentile=99
) -> np.ndarray:
    """Construye un stack C,Z,Y,X uint8 donde cada canal representa una feature por objeto."""
    raw_stack, valid_stack = build_raw_feature_maps_from_labeled_mask(
        labeled_mask_zyx=labeled_mask_zyx,
        summary_df=summary_df,
        feature_specs=feature_specs,
    )

    feature_stack = np.zeros(raw_stack.shape, dtype=np.uint8)

    for i in range(raw_stack.shape[0]):
        feature_stack[i] = normalize_to_uint8(
            raw_stack[i],
            valid_stack[i],
            use_robust_normalization=use_robust_normalization,
            robust_low_percentile=robust_low_percentile,
            robust_high_percentile=robust_high_percentile,
        )

    return feature_stack


# ============================================================
# COLORED VISUAL OUTPUTS
# ============================================================
def get_representative_z_index(valid_mask_zyx: np.ndarray) -> int:
    """Elige un plano Z representativo: el que contiene más píxeles válidos."""
    if valid_mask_zyx.ndim != 3:
        raise ValueError(f"Expected a ZYX mask, got shape: {valid_mask_zyx.shape}")

    counts = valid_mask_zyx.reshape(valid_mask_zyx.shape[0], -1).sum(axis=1)
    if counts.max() <= 0:
        return valid_mask_zyx.shape[0] // 2
    return int(np.argmax(counts))


def apply_colormap_to_feature_volume(
    raw_zyx: np.ndarray,
    valid_mask_zyx: np.ndarray,
    display_min: float,
    display_max: float,
    colormap_name: str = "viridis",
    background_rgb: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Convierte un volumen real ZYX en un volumen RGB ZYXC usando un colormap fijo."""
    if raw_zyx.shape != valid_mask_zyx.shape:
        raise ValueError("raw_zyx and valid_mask_zyx must have the same shape.")

    z, y, x = raw_zyx.shape
    rgb = np.zeros((z, y, x, 3), dtype=np.uint8)
    rgb[..., 0] = background_rgb[0]
    rgb[..., 1] = background_rgb[1]
    rgb[..., 2] = background_rgb[2]

    if not np.isfinite(display_min) or not np.isfinite(display_max):
        return rgb

    cmap = plt.get_cmap(colormap_name)

    if display_max <= display_min:
        normed = np.ones(raw_zyx.shape, dtype=np.float32)
    else:
        normed = (raw_zyx.astype(np.float32) - float(display_min)) / float(display_max - display_min)
        normed = np.clip(normed, 0, 1)

    rgba = cmap(normed)[..., :3]
    rgb_colored = (rgba * 255).astype(np.uint8)
    rgb[valid_mask_zyx] = rgb_colored[valid_mask_zyx]

    return rgb


def save_colored_feature_tiff(
    output_path: str | Path,
    rgb_zyxc: np.ndarray,
):
    """Guarda un TIFF RGB visual con forma Z,Y,X,3."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    imwrite(
        output_path,
        rgb_zyxc,
        photometric="rgb",
        metadata={"axes": "ZYXS"},
    )


def save_feature_colorbar_png(
    output_path: str | Path,
    raw_zyx: np.ndarray,
    valid_mask_zyx: np.ndarray,
    feature_name: str,
    display_min: float,
    display_max: float,
    real_min: float,
    real_max: float,
    colormap_name: str = "viridis",
    z_index: int | None = None,
    dpi: int = 300,
):
    """Guarda un PNG 2D con colormap y barra de color con valores reales."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if z_index is None:
        z_index = get_representative_z_index(valid_mask_zyx)

    image_2d = raw_zyx[z_index].astype(float)
    mask_2d = valid_mask_zyx[z_index]
    image_masked = np.ma.masked_where(~mask_2d, image_2d)

    cmap = plt.get_cmap(colormap_name).copy()
    cmap.set_bad(color="black")

    fig, ax = plt.subplots(figsize=(7, 6))

    if np.isfinite(display_min) and np.isfinite(display_max) and display_max > display_min:
        # Pinta la imagen
        im = ax.imshow(image_masked, cmap=cmap, vmin=display_min, vmax=display_max)
    else:
        im = ax.imshow(image_masked, cmap=cmap)

    ax.set_title(f"{feature_name}\nZ slice = {z_index}")
    ax.set_xlabel("X (pixel)")
    ax.set_ylabel("Y (pixel)")

    # Crea la barra
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(f"{feature_name} (real values)")

    info_text = (
        f"Real min: {real_min:.4g}\n"
        f"Real max: {real_max:.4g}\n"
        f"Display min: {display_min:.4g}\n"
        f"Display max: {display_max:.4g}"
    )
    ax.text(
        0.01,
        0.01,
        info_text,
        transform=ax.transAxes,
        fontsize=8,
        verticalalignment="bottom",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.75},
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def generate_colored_feature_outputs(
    raw_feature_czyx: np.ndarray,
    valid_feature_czyx: np.ndarray,
    feature_specs: list[dict],
    output_dir: str | Path,
    colormap_name: str = "viridis",
    save_colored_feature_tiffs: bool = True,
    save_feature_colorbar_pngs: bool = True,
    use_robust_normalization: bool = True,
    robust_low_percentile: float = 1,
    robust_high_percentile: float = 99,
    log_cb=None,
) -> pd.DataFrame:
    """Genera salidas visuales coloreadas por feature.

    Salidas:
        - TIFF RGB por feature: visual_colored_tiffs/<feature>_colored.tiff
        - PNG con barra de color: visual_colorbars/<feature>_colorbar.png
        - CSV de índice con rutas y rangos.
    """
    output_dir = Path(output_dir)
    colored_tiff_dir = output_dir / "visual_colored_tiffs"
    colorbar_png_dir = output_dir / "visual_colorbars"

    rows = []

    for i, spec in enumerate(feature_specs):
        feature_name = spec["output_name"]
        feature_file_name = safe_filename(feature_name)

        raw_zyx = raw_feature_czyx[i]
        valid_zyx = valid_feature_czyx[i]
        vals = raw_zyx[valid_zyx]
        vals = vals[np.isfinite(vals)]

        real_min, real_max, display_min, display_max = get_feature_display_range(
            vals,
            use_robust_normalization=use_robust_normalization,
            robust_low_percentile=robust_low_percentile,
            robust_high_percentile=robust_high_percentile,
        )

        tiff_path = colored_tiff_dir / f"{feature_file_name}_colored.tiff"
        png_path = colorbar_png_dir / f"{feature_file_name}_colorbar.png"
        z_index = get_representative_z_index(valid_zyx)

        if save_colored_feature_tiffs:
            rgb_zyxc = apply_colormap_to_feature_volume(
                raw_zyx=raw_zyx,
                valid_mask_zyx=valid_zyx,
                display_min=display_min,
                display_max=display_max,
                colormap_name=colormap_name,
            )
            save_colored_feature_tiff(tiff_path, rgb_zyxc)
            _log(log_cb, f"Colored TIFF saved for {feature_name}:\n{tiff_path}")

        if save_feature_colorbar_pngs:
            save_feature_colorbar_png(
                output_path=png_path,
                raw_zyx=raw_zyx,
                valid_mask_zyx=valid_zyx,
                feature_name=feature_name,
                display_min=display_min,
                display_max=display_max,
                real_min=real_min,
                real_max=real_max,
                colormap_name=colormap_name,
                z_index=z_index,
            )
            _log(log_cb, f"Colorbar PNG saved for {feature_name}:\n{png_path}")

        rows.append({
            "feature_name": feature_name,
            "colormap": colormap_name,
            "representative_z_index": z_index,
            "real_min_value": real_min,
            "real_max_value": real_max,
            "display_min_value": display_min,
            "display_max_value": display_max,
        })

    index_df = pd.DataFrame(rows)
    index_path = output_dir / "visual_feature_outputs_index.csv"
    index_df.to_csv(index_path, index=False)
    _log(log_cb, f"Visual feature outputs index saved at:\n{index_path}")

    return index_df


# ============================================================
# SAVE COMBINED OME-TIFF
# ============================================================
def save_combined_ome_tiff(
    path: str,
    original_czyx: np.ndarray,
    extra_czyx: np.ndarray,
    original_names: list[str],
    extra_names: list[str]
):
    """Concatena canales originales y canales de features y guarda el resultado como OME-TIFF."""
    combined = np.concatenate([original_czyx, extra_czyx], axis=0)
    channel_names = original_names + extra_names

    Path(path).parent.mkdir(parents=True, exist_ok=True)

    imwrite(
        path,
        combined,
        photometric="minisblack",
        metadata={
            "axes": "CZYX",
            "Channel": {"Name": channel_names},
        },
    )


# ============================================================
# STEP 1: BUILD MERGED TABLE
# ============================================================
def build_merged_table(
    input_folder: str,
    lowres_image_path: str | None = None,
    objects_csv_path: str | None = None,
    downsample_factor: int = 8,
    crop_margin: int = 5,
    add_global_coordinates_flag: bool = True,
    log_cb=None,
    progress_cb=None
) -> pd.DataFrame:
    """Procesa todos los archivos de entrada y construye la tabla fusionada final."""
    files = list_supported_table_files(input_folder)

    if not files:
        raise FileNotFoundError("No .xlsx, .xls, or .csv files were found in the input folder.")

    _log(log_cb, f"Found {len(files)} files.")
    all_dfs = []

    total = len(files)
    for i, file_path in enumerate(files, start=1):
        _progress(progress_cb, 5 + 35 * (i / max(1, total)), f"Processing table {i}/{total}: {file_path.name}")
        df_processed = process_file(file_path, log_cb=log_cb)
        if df_processed is not None:
            all_dfs.append(df_processed)

    if not all_dfs:
        raise ValueError("No valid input files could be processed.")

    merged = pd.concat(all_dfs, ignore_index=True, sort=False)

    if add_global_coordinates_flag:
        if not lowres_image_path or not objects_csv_path:
            raise ValueError("Global coordinates require both low-resolution image and objects CSV paths.")

        _log(log_cb, "Computing global coordinates...")
        lowres_shape = get_lowres_shape(lowres_image_path)
        _log(log_cb, f"Detected low-resolution shape (Z,Y,X): {lowres_shape}")

        offsets = compute_crop_offsets(
            objects_csv_path,
            lowres_shape=lowres_shape,
            downsample_factor=downsample_factor,
            margin=crop_margin
        )

        merged = add_global_coordinates(merged, offsets)
        _log(log_cb, "Global coordinates added.")

    merged = reorder_columns(merged)
    return merged


# ============================================================
# STEP 2: BUILD FEATURE OME-TIFF + VISUAL OUTPUTS
# ============================================================
def build_feature_ome(
    merged: pd.DataFrame,
    lowres_image_path: str,
    binary_mask_path: str,
    output_feature_ome_tiff: str,
    output_feature_summary_csv: str,
    auto_features: list[str],
    excel_features: list[dict],
    use_robust_normalization=True,
    robust_low_percentile=1,
    robust_high_percentile=99,
    generate_colored_visual_outputs: bool = True,
    colormap_name: str = "viridis",
    save_colored_feature_tiffs: bool = True,
    save_feature_colorbar_pngs: bool = True,
    log_cb=None,
    progress_cb=None
):
    """Genera el OME-TIFF final con canales originales más canales de features y salidas visuales coloreadas."""
    _log(log_cb, "Reading low-resolution OME-TIFF...")
    lowres_czyx, original_channel_names = load_lowres_ome_as_czyx(lowres_image_path)
    _log(log_cb, f"Low-resolution shape (C,Z,Y,X): {lowres_czyx.shape}")

    _progress(progress_cb, 55, "Reading binary mask...")
    binary_mask_zyx = load_binary_mask_as_zyx(binary_mask_path)
    _log(log_cb, f"Binary mask shape (Z,Y,X): {binary_mask_zyx.shape}")

    if lowres_czyx.shape[1:] != binary_mask_zyx.shape:
        raise ValueError(
            f"Low-resolution image and binary mask do not match. "
            f"Low-resolution ZYX={lowres_czyx.shape[1:]}, mask ZYX={binary_mask_zyx.shape}"
        )

    _progress(progress_cb, 60, "Labeling binary mask...")
    labeled_mask_zyx = build_labeled_mask_from_binary(binary_mask_zyx)
    n_objects = int(labeled_mask_zyx.max())
    _log(log_cb, f"Detected objects in mask: {n_objects}")

    _progress(progress_cb, 65, "Preparing selected features...")
    feature_specs = build_feature_specs(
        auto_features=auto_features,
        excel_features=excel_features,
    )
    _log(log_cb, "Selected features: " + ", ".join([f["output_name"] for f in feature_specs]))

    _progress(progress_cb, 70, "Building crop-level feature summary...")
    summary_df = build_feature_summary(merged, feature_specs)
    Path(output_feature_summary_csv).parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(output_feature_summary_csv, index=False)
    _log(log_cb, f"Feature summary CSV saved at:\n{output_feature_summary_csv}")

    output_dir = Path(output_feature_ome_tiff).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    feature_ranges_csv = output_dir / "feature_ranges_summary.csv"
    ranges_df = build_feature_ranges_summary(
        summary_df,
        feature_specs,
        use_robust_normalization=use_robust_normalization,
        robust_low_percentile=robust_low_percentile,
        robust_high_percentile=robust_high_percentile,
    )
    ranges_df.to_csv(feature_ranges_csv, index=False)
    _log(log_cb, f"Feature ranges summary CSV saved at:\n{feature_ranges_csv}")

    _progress(progress_cb, 78, "Building raw feature maps on mask...")
    raw_feature_czyx, valid_feature_czyx = build_raw_feature_maps_from_labeled_mask(
        labeled_mask_zyx=labeled_mask_zyx,
        summary_df=summary_df,
        feature_specs=feature_specs,
    )

    _progress(progress_cb, 82, "Building grayscale feature maps...")
    feature_czyx = np.zeros(raw_feature_czyx.shape, dtype=np.uint8)
    for i in range(raw_feature_czyx.shape[0]):
        feature_czyx[i] = normalize_to_uint8(
            raw_feature_czyx[i],
            valid_feature_czyx[i],
            use_robust_normalization=use_robust_normalization,
            robust_low_percentile=robust_low_percentile,
            robust_high_percentile=robust_high_percentile,
        )
    _log(log_cb, f"Feature stack shape (C,Z,Y,X): {feature_czyx.shape}")

    _progress(progress_cb, 88, "Saving grayscale analytical OME-TIFF...")
    save_combined_ome_tiff(
        output_feature_ome_tiff,
        original_czyx=lowres_czyx,
        extra_czyx=feature_czyx,
        original_names=original_channel_names,
        extra_names=[f["output_name"] for f in feature_specs],
    )

    visual_index_df = None
    if generate_colored_visual_outputs:
        _progress(progress_cb, 93, "Generating colored TIFFs and colorbar PNGs...")
        visual_index_df = generate_colored_feature_outputs(
            raw_feature_czyx=raw_feature_czyx,
            valid_feature_czyx=valid_feature_czyx,
            feature_specs=feature_specs,
            output_dir=output_dir,
            colormap_name=colormap_name,
            save_colored_feature_tiffs=save_colored_feature_tiffs,
            save_feature_colorbar_pngs=save_feature_colorbar_pngs,
            use_robust_normalization=use_robust_normalization,
            robust_low_percentile=robust_low_percentile,
            robust_high_percentile=robust_high_percentile,
            log_cb=log_cb,
        )

    _log(log_cb, "============================================================")
    _log(log_cb, f"Feature OME-TIFF saved at:\n{output_feature_ome_tiff}")
    _log(log_cb, f"Feature ranges summary CSV saved at:\n{feature_ranges_csv}")
    _log(log_cb, f"Original channels: {lowres_czyx.shape[0]}")
    _log(log_cb, f"Added feature channels: {feature_czyx.shape[0]}")
    _log(log_cb, f"Total channels: {lowres_czyx.shape[0] + feature_czyx.shape[0]}")
    if generate_colored_visual_outputs:
        _log(log_cb, f"Colored visual outputs saved under:\n{output_dir}")
    _log(log_cb, "============================================================")

    return {
        "summary_df": summary_df,
        "ranges_df": ranges_df,
        "visual_index_df": visual_index_df,
    }


# ============================================================
# RUN METADATA
# ============================================================
def save_run_metadata(
    output_json_path: str,
    input_folder: str,
    output_table_file: str,
    lowres_image_path: str,
    objects_csv_path: str,
    binary_mask_path: str,
    output_feature_ome_tiff: str,
    output_feature_summary_csv: str,
    auto_features: list[str],
    excel_features: list[dict],
    processing_started: str | None = None,
    processing_finished: str | None = None,
    detected_dynamic_columns: list[str] | None = None,
    downsample_factor: int = 8,
    crop_margin: int = 5,
    add_global_coordinates: bool = True,
    generate_feature_ome: bool = True,
    use_robust_normalization: bool = True,
    robust_low_percentile: float = 1,
    robust_high_percentile: float = 99,
    generate_colored_visual_outputs: bool = True,
    colormap_name: str = "viridis",
    save_colored_feature_tiffs: bool = True,
    save_feature_colorbar_pngs: bool = True,
):
    """Guarda un JSON con la configuración y metadatos de la ejecución para reproducibilidad."""
    output_json_path = Path(output_json_path)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)

    output_table_file = str(Path(output_table_file).with_suffix(".csv"))

    metadata = {
        "pipeline_name": "Crop Feature Maps Builder",
        "processing_started": processing_started,
        "processing_finished": processing_finished,

        "inputs": {
            "input_folder": str(input_folder),
            "lowres_image_path": str(lowres_image_path),
            "objects_csv_path": str(objects_csv_path),
            "binary_mask_path": str(binary_mask_path),
        },

        "outputs": {
            "output_table_csv": output_table_file,
            "output_feature_ome_tiff_grayscale_analytical": str(output_feature_ome_tiff) if generate_feature_ome else None,
            "output_feature_summary_csv": str(output_feature_summary_csv) if generate_feature_ome else None,
            "output_feature_ranges_summary_csv": str(Path(output_feature_ome_tiff).parent / "feature_ranges_summary.csv") if generate_feature_ome else None,
            "output_visual_feature_outputs_index_csv": str(Path(output_feature_ome_tiff).parent / "visual_feature_outputs_index.csv") if generate_feature_ome and generate_colored_visual_outputs else None,
            "output_colored_feature_tiffs_folder": str(Path(output_feature_ome_tiff).parent / "visual_colored_tiffs") if generate_feature_ome and generate_colored_visual_outputs and save_colored_feature_tiffs else None,
            "output_feature_colorbar_pngs_folder": str(Path(output_feature_ome_tiff).parent / "visual_colorbars") if generate_feature_ome and generate_colored_visual_outputs and save_feature_colorbar_pngs else None,
            "output_run_metadata_json": str(output_json_path),
        },

        "parameters": {
            "downsample_factor": int(downsample_factor),
            "crop_margin": int(crop_margin),
            "add_global_coordinates": bool(add_global_coordinates),
            "generate_feature_ome": bool(generate_feature_ome),
            "use_robust_normalization": bool(use_robust_normalization),
            "robust_low_percentile": float(robust_low_percentile),
            "robust_high_percentile": float(robust_high_percentile),
            "generate_colored_visual_outputs": bool(generate_colored_visual_outputs),
            "colormap_name": str(colormap_name),
            "save_colored_feature_tiffs": bool(save_colored_feature_tiffs),
            "save_feature_colorbar_pngs": bool(save_feature_colorbar_pngs),
        },

        "required_input_columns": REQUIRED_COLUMNS,
        "automatic_features_selected": list(auto_features),
        "dynamic_excel_features_selected": list(excel_features),
        "detected_common_dynamic_columns": list(detected_dynamic_columns or []),
    }

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)


# ============================================================
# MAIN PIPELINE
# ============================================================
def run_pipeline(
    input_folder: str,
    output_table_file: str,
    lowres_image_path: str,
    objects_csv_path: str,
    binary_mask_path: str,
    output_feature_ome_tiff: str,
    output_feature_summary_csv: str,
    auto_features: list[str],
    excel_features: list[dict],
    output_run_metadata_json: str | None = None,
    detected_dynamic_columns: list[str] | None = None,
    downsample_factor: int = 8,
    crop_margin: int = 5,
    add_global_coordinates: bool = True,
    generate_feature_ome: bool = True,
    use_robust_normalization: bool = True,
    robust_low_percentile: float = 1,
    robust_high_percentile: float = 99,
    generate_colored_visual_outputs: bool = True,
    colormap_name: str = "viridis",
    save_colored_feature_tiffs: bool = True,
    save_feature_colorbar_pngs: bool = True,
    progress_cb=None,
    log_cb=None,
):
    """Ejecuta el pipeline completo de principio a fin y guarda metadatos de la ejecución.

        - La tabla fusionada se guarda como CSV.
        - Se mantiene el OME-TIFF analítico en escala de grises.
        - Se añaden TIFFs RGB visuales por feature.
        - Se añaden PNGs con barra de color y valores reales por feature.
    """
    processing_started = datetime.now().isoformat()

    _progress(progress_cb, 0, "Starting...")
    _log(log_cb, "=" * 60)
    _log(log_cb, "RUN STARTED")

    merged = build_merged_table(
        input_folder=input_folder,
        lowres_image_path=lowres_image_path,
        objects_csv_path=objects_csv_path,
        downsample_factor=downsample_factor,
        crop_margin=crop_margin,
        add_global_coordinates_flag=add_global_coordinates,
        log_cb=log_cb,
        progress_cb=progress_cb
    )

    _progress(progress_cb, 45, "Saving merged CSV table...")

    output_table_path = Path(output_table_file).with_suffix(".csv")
    output_table_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_table_path, index=False)

    _log(log_cb, f"Merged CSV table saved at:\n{output_table_path}")
    _log(log_cb, f"Total rows: {len(merged)}")
    _log(log_cb, f"Total columns: {len(merged.columns)}")

    feature_outputs = None
    if generate_feature_ome:
        feature_outputs = build_feature_ome(
            merged=merged,
            lowres_image_path=lowres_image_path,
            binary_mask_path=binary_mask_path,
            output_feature_ome_tiff=output_feature_ome_tiff,
            output_feature_summary_csv=output_feature_summary_csv,
            auto_features=auto_features,
            excel_features=excel_features,
            use_robust_normalization=use_robust_normalization,
            robust_low_percentile=robust_low_percentile,
            robust_high_percentile=robust_high_percentile,
            generate_colored_visual_outputs=generate_colored_visual_outputs,
            colormap_name=colormap_name,
            save_colored_feature_tiffs=save_colored_feature_tiffs,
            save_feature_colorbar_pngs=save_feature_colorbar_pngs,
            log_cb=log_cb,
            progress_cb=progress_cb
        )

    processing_finished = datetime.now().isoformat()

    if output_run_metadata_json:
        save_run_metadata(
            output_json_path=output_run_metadata_json,
            input_folder=input_folder,
            output_table_file=str(output_table_path),
            lowres_image_path=lowres_image_path,
            objects_csv_path=objects_csv_path,
            binary_mask_path=binary_mask_path,
            output_feature_ome_tiff=output_feature_ome_tiff,
            output_feature_summary_csv=output_feature_summary_csv,
            auto_features=auto_features,
            excel_features=excel_features,
            processing_started=processing_started,
            processing_finished=processing_finished,
            detected_dynamic_columns=detected_dynamic_columns,
            downsample_factor=downsample_factor,
            crop_margin=crop_margin,
            add_global_coordinates=add_global_coordinates,
            generate_feature_ome=generate_feature_ome,
            use_robust_normalization=use_robust_normalization,
            robust_low_percentile=robust_low_percentile,
            robust_high_percentile=robust_high_percentile,
            generate_colored_visual_outputs=generate_colored_visual_outputs,
            colormap_name=colormap_name,
            save_colored_feature_tiffs=save_colored_feature_tiffs,
            save_feature_colorbar_pngs=save_feature_colorbar_pngs,
        )
        _log(log_cb, f"Run metadata JSON saved at:\n{output_run_metadata_json}")

    _progress(progress_cb, 100, "Completed.")
    _log(log_cb, "RUN FINISHED")

    return {
        "ok": True,
        "merged_csv": str(output_table_path),
        "feature_outputs": feature_outputs,
    }
