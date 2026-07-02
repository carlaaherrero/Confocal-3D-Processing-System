import os
import numpy as np
import pandas as pd
import json
import datetime
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

from tifffile import TiffWriter, TiffFile, imwrite

from skimage.transform import resize
from skimage.morphology import remove_small_objects, binary_opening, ball
from skimage.measure import label, regionprops


# =============================================================================
# UTILIDADES
# =============================================================================

def ensure_outdir(path):
    """
    Asegura que exista el directorio de salida asociado a 'path'.
    Si no existe, lo crea.
    """
    d = os.path.dirname(os.path.abspath(path))
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)


def normalize_channels_arg(channels_str):
    """
    Se cargan todos los canales existentes en los TIFF.
    """
    s = (channels_str or "").strip().lower()
    if s == "" or s == "all":
        return "all"
    parts = [p.strip() for p in s.split(",") if p.strip() != ""]
    return [int(p) for p in parts]


def save_run_metadata_json(meta: dict, out_path: str, log=None):
    """
    Guarda metadatos de ejecución (parámetros + info) en JSON para reproducibilidad.
    """
    ensure_outdir(out_path)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    if log:
        log(f"Saved run metadata JSON: {out_path}")


def read_ometiff_level(path, level_index=0):
    """
    Lee un nivel de un OME-TIFF.

    - Si es piramidal: usa series.levels[level_index]
    - Si NO es piramidal (solo 1 nivel): solo permite level_index=0 y lee series.asarray()
    """
    with TiffFile(path) as tf:
        series = tf.series[0]

        # Piramidal real
        if hasattr(series, "levels") and series.levels and len(series.levels) > 1:
            if level_index < 0 or level_index >= len(series.levels):
                raise ValueError(
                    f"level_index={level_index} out of range; this file has {len(series.levels)} levels."
                )
            return series.levels[level_index].asarray()

        # No piramidal (1 nivel)
        if level_index != 0:
            raise ValueError("This TIFF is not pyramidal; only level_index=0 is valid.")
        return series.asarray()


def auto_threshold_percentile(arr, channel_index=1, percentile=99.3, log=None):
    """
    Calcula un umbral automático por percentil para un canal concreto.

    - Si el volumen tiene canales (Z,C,Y,X), se selecciona el canal indicado.
    - Se recomienda usar percentiles altos para detectar solo señal brillante (outliers).
    - Por defecto intenta usar solo píxeles > 0 (si hay suficientes), para no sesgar por fondo negro.

    Devuelve
    --------
    thresh : float
        Umbral en rango [0,255].
    """
    if arr.ndim == 3:
        arr_ch = arr
    else:
        z, c, y, x = arr.shape
        if channel_index < 0 or channel_index >= c:
            raise ValueError(f"channel_index={channel_index} out of range (C={c})")
        arr_ch = arr[:, channel_index, :, :]

    ch = arr_ch.astype(np.float32)
    flat = ch.ravel()
    nonzero = flat[flat > 0]

    if nonzero.size < 100:
        values = flat
        if log:
            log("Warning: few non-zero pixels; using full channel for percentile.")
    else:
        values = nonzero

    thresh = float(np.percentile(values, percentile))
    thresh = max(0.0, min(255.0, thresh))

    if log:
        log(f"Auto threshold (percentile {percentile:.2f}) - channel {channel_index}: {thresh:.2f}")
    return thresh


def segment_bright_structures(arr, channel_index=1, threshold=None, percentile=99.3, log=None):
    """
    Segmenta estructuras brillantes (por umbral) en un canal del volumen low-res.

    Entrada:
      - arr: (Z,Y,X) o (Z,C,Y,X)
    Salida:
      - mask: (Z,Y,X) en uint8 con valores 0/255

    Si 'threshold' es None, se calcula automáticamente con percentil.
    """
    if arr.ndim == 3:
        arr_ch = arr
    else:
        z, c, y, x = arr.shape
        if channel_index < 0 or channel_index >= c:
            raise ValueError(f"channel_index={channel_index} out of range (C={c})")
        arr_ch = arr[:, channel_index, :, :]

    if threshold is None:
        threshold = auto_threshold_percentile(arr, channel_index=channel_index, percentile=percentile, log=log)

    mask = (arr_ch >= threshold).astype(np.uint8) * 255
    return mask


def clean_mask(mask, min_size=50, opening_radius=1, log=None):
    """
    Limpia una máscara binaria 3D (Z,Y,X):
    - apertura 3D (ball) para eliminar ruido y suavizar
    - eliminación de objetos pequeños (por volumen en voxels)

    Devuelve:
      máscara limpia en uint8 0/255.
    """
    mask_bool = mask.astype(bool)

    if opening_radius is not None and opening_radius > 0:
        if log:
            log(f"3D opening: radius={opening_radius}")
        selem = ball(opening_radius)
        mask_bool = binary_opening(mask_bool, selem)

    if log:
        log(f"Removing small objects < {min_size} voxels")
    mask_bool = remove_small_objects(mask_bool, min_size=min_size)

    return mask_bool.astype(np.uint8) * 255


def save_mask_tiff(mask, out_path, log=None):
    """
    Guarda una máscara 3D (Z,Y,X) como TIFF multipágina.
    """
    ensure_outdir(out_path)
    imwrite(out_path, mask, photometric="minisblack", metadata={"axes": "ZYX"})
    if log:
        log(f"Saved mask TIFF: {out_path}")


def analyze_mask_regions(mask, csv_path, log=None):
    """
    Analiza una máscara 3D (Z,Y,X), etiqueta objetos conectados y exporta a CSV.

    Para cada objeto se calcula:
      - centroid (z,y,x)
      - bounding box (z_min/z_max, y_min/y_max, x_min/x_max)
      - n_voxels (volumen en voxels)

    El CSV resultante sirve como resumen de detección para revisión / cuantificación.
    """
    ensure_outdir(csv_path)

    mask_bool = mask.astype(bool)
    labeled = label(mask_bool, connectivity=1)
    props = regionprops(labeled)

    rows = []
    for r in props:
        coords = r.coords
        z_coords = coords[:, 0]
        y_coords = coords[:, 1]
        x_coords = coords[:, 2]

        z_min, z_max = int(z_coords.min()), int(z_coords.max())
        y_min, y_max = int(y_coords.min()), int(y_coords.max())
        x_min, x_max = int(x_coords.min()), int(x_coords.max())

        z_c, y_c, x_c = r.centroid

        rows.append({
            "id": int(r.label),
            "z_centroid": float(z_c),
            "y_centroid": float(y_c),
            "x_centroid": float(x_c),
            "z_min": z_min,
            "z_max": z_max,
            "y_min": y_min,
            "y_max": y_max,
            "x_min": x_min,
            "x_max": x_max,
            "n_voxels": int(r.area),
        })

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)

    if log:
        log(f"Saved objects table: {csv_path}")
        log(f"Detected objects: {len(rows)}")

    return len(rows)


# =============================================================================
# EXTERNAL MASK LOADING
# =============================================================================

def load_external_mask(mask_path, log=None):
    """
    Carga una máscara externa desde TIFF multipágina.

    Se espera:
      - shape: (Z,Y,X)
      - dtype: uint8 o int
      - binaria (0/255) o labelmap (0,1,2,...)

    Devuelve:
      mask : np.ndarray (Z,Y,X)
    """
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"External mask not found: {mask_path}")

    with TiffFile(mask_path) as tf:
        arr = tf.asarray()

    if arr.ndim != 3:
        raise ValueError(
            f"External mask must be 3D (Z,Y,X). Got shape {arr.shape}"
        )

    if log:
        log(f"Loaded external mask: {mask_path}")
        log(f"External mask dims (Z,Y,X): {arr.shape}, dtype={arr.dtype}")

    return arr


# =============================================================================
# TIFF slices
# =============================================================================

def _extract_z_index(filename: str):
    """
    Intenta extraer el índice Z de un nombre tipo:
      ..._z000.tif, ..._z001_overlay.tif, ...-z012-..., etc.
    Devuelve int o None si no se puede.
    """
    base = os.path.basename(filename)
    m = re.search(r"(?:^|[_\-.])z(\d+)", base, flags=re.IGNORECASE)
    if not m:
        return None
    return int(m.group(1))


def _to_uint8_safe(a: np.ndarray):
    """
    Convierte a uint8 de forma robusta.
    - Si ya es uint8, devuelve igual
    - Si es uint16 / float, reescala a 0..255 según máximo (simple y estable)
    """
    if a.dtype == np.uint8:
        return a

    a = a.astype(np.float32)
    mx = float(np.max(a)) if a.size else 0.0
    if mx <= 0:
        return np.zeros_like(a, dtype=np.uint8)

    a = (a / mx) * 255.0
    return np.clip(a, 0, 255).astype(np.uint8)


def _to_cyx_uint8(frame):
    """
    Convierte una imagen TIFF a ndarray uint8 en formato (C,Y,X).
    Casos típicos:
      - (Y,X)      -> (1,Y,X)
      - (Y,X,C)    -> (C,Y,X)
      - (C,Y,X)    -> (C,Y,X)
    No recorta canales: conserva C completo.
    """
    a = np.asarray(frame)
    a = _to_uint8_safe(a)

    if a.ndim == 2:
        return a[None, ...]

    if a.ndim == 3:
        # Caso (Y,X,C)
        if a.shape[0] > 16 and a.shape[1] > 16:
            return np.transpose(a, (2, 0, 1))  # (C,Y,X)

        # Caso (C,Y,X)
        if a.shape[1] > 16 and a.shape[2] > 16:
            return a  # (C,Y,X)

    raise ValueError(f"Unsupported TIFF slice shape for channels: {a.shape}")


def list_tiff_slices(folder_path: str, log=None):
    """Lista TIFFs ordenados (uno por Z)."""
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    files = []
    for fn in os.listdir(folder_path):
        low = fn.lower()
        if low.endswith(".tif") or low.endswith(".tiff"):
            files.append(os.path.join(folder_path, fn))

    if not files:
        raise ValueError(f"No TIFF files found in folder: {folder_path}")

    def sort_key(p):
        zi = _extract_z_index(p)
        return (999999 if zi is None else zi, os.path.basename(p).lower())

    files.sort(key=sort_key)

    if log:
        log(f"Found {len(files)} TIFF slices in folder.")
    return files


def get_first_slice_shape_dtype(tiff_path: str):
    with TiffFile(tiff_path) as tf:
        a = tf.asarray()
    cyx = _to_cyx_uint8(a)
    C, Y, X = cyx.shape
    return (C, Y, X), cyx.dtype


def _recommended_num_workers(n_items: int = None):
    """
    Devuelve un número conservador de hilos para operaciones de lectura/procesamiento por cortes.

    Se limita a 4 para evitar saturar el disco o aumentar demasiado el consumo de memoria.
    """
    cpu = os.cpu_count() or 1
    workers = min(4, cpu)
    if n_items is not None:
        workers = min(workers, max(1, int(n_items)))
    return max(1, workers)


def build_lowres_volume_from_tiff_folder(files, down_factor: int, log=None, progress=None, max_workers=None):
    """
    Construye el volumen low-res leyendo y reduciendo los TIFFs por cortes.

    La lectura y el resize se paralelizan de forma controlada porque cada corte Z se puede
    procesar de manera independiente. El número de hilos se limita para no saturar el disco.
    """
    if down_factor < 1:
        down_factor = 1

    (C, Y, X), _dtype = get_first_slice_shape_dtype(files[0])
    Yl = max(1, Y // down_factor)
    Xl = max(1, X // down_factor)

    Z = len(files)
    lowvol = np.empty((Z, C, Yl, Xl), dtype=np.uint8)

    workers = _recommended_num_workers(Z) if max_workers is None else max(1, int(max_workers))

    if log:
        log(f"Building LOW-RES volume from TIFF folder:")
        log(f"  Full-res (C,Y,X)=({C},{Y},{X}) -> Low-res (C,Yl,Xl)=({C},{Yl},{Xl})  down_factor={down_factor}")
        log(f"  Parallel slice processing enabled with {workers} worker(s).")

    def _process_slice(i_fp):
        """Procesa un corte individual y devuelve su índice Z junto con la imagen reducida."""
        i, fp = i_fp
        with TiffFile(fp) as tf:
            img = tf.asarray()

        cyx = _to_cyx_uint8(img)
        if cyx.shape[0] != C:
            tmp = np.zeros((C, cyx.shape[1], cyx.shape[2]), dtype=np.uint8)
            c_use = min(C, cyx.shape[0])
            tmp[:c_use] = cyx[:c_use]
            cyx = tmp

        out = np.empty((C, Yl, Xl), dtype=np.uint8)
        for c in range(C):
            out[c] = resize(
                cyx[c],
                (Yl, Xl),
                order=1,
                preserve_range=True,
                anti_aliasing=True
            ).astype(np.uint8)

        return i, out

    if workers <= 1 or Z <= 1:
        for i, fp in enumerate(files):
            idx, out = _process_slice((i, fp))
            lowvol[idx] = out
            if progress and (i % max(1, Z // 20) == 0):
                progress(0, f"Building low-res volume: slice {i+1}/{Z}...")
    else:
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_process_slice, item) for item in enumerate(files)]
            for fut in as_completed(futures):
                idx, out = fut.result()
                lowvol[idx] = out
                done += 1
                if progress and (done % max(1, Z // 20) == 0 or done == Z):
                    progress(0, f"Building low-res volume: slice {done}/{Z}...")

    return lowvol  # (Z,C,Yl,Xl)

def write_lowres_ome_tiff(out_path: str, lowvol: np.ndarray, tile=256, compression="jpeg", log=None):
    """
    Escribe un OME-TIFF (NO piramidal) con el volumen low-res.

    Soporta:
      - lowvol (Z, Y, X)             -> escribe axes="ZYX"
      - lowvol (Z, 1, Y, X)          -> escribe axes="ZYX" (lo aplana a (Z,Y,X))
      - lowvol (Z, C, Y, X) con C>1  -> escribe como (C, Z, Y, X) axes="CZYX"

    Motivo:
      Fiji/ImageJ reconoce muchísimo mejor multicanal cuando el orden es CZYX.
    """
    ensure_outdir(out_path)

    if lowvol.ndim == 3:
        # (Z,Y,X) mono
        data_to_write = lowvol
        axes = "ZYX"

    elif lowvol.ndim == 4:
        # (Z,C,Y,X)
        Z, C, Y, X = lowvol.shape

        if C <= 1:
            # (Z,1,Y,X) -> mejor escribir como (Z,Y,X) para Fiji
            data_to_write = lowvol[:, 0, :, :]
            axes = "ZYX"
        else:
            # MULTICANAL: (Z,C,Y,X) -> (C,Z,Y,X)
            data_to_write = np.transpose(lowvol, (1, 0, 2, 3))
            axes = "CZYX"
    else:
        raise ValueError(f"lowvol must be 3D (Z,Y,X) or 4D (Z,C,Y,X). Got shape {lowvol.shape}")

    if log:
        log(f"Writing LOW-RES OME-TIFF (single level): {out_path}")
        log(f"  tile={tile}, compression={compression}, axes={axes}, write_shape={tuple(data_to_write.shape)}")

    with TiffWriter(out_path, bigtiff=True) as tif:
        tif.write(
            data_to_write,
            photometric="minisblack",
            tile=(tile, tile),
            compression=compression,
            metadata={"axes": axes},
        )


def compute_mse_psnr_streaming_tiff_folder(tiff_files, lowvol, channel_index=0, log=None, max_workers=None):
    """
    Calcula MSE/PSNR comparando SOLO un canal:
      - cada slice full-res original (leída de TIFF) en el canal 'channel_index'
      - vs la slice low-res de ese mismo canal reescalada a full-res

    La comparación se paraleliza por cortes Z, acumulando después las sumas parciales.
    """
    if lowvol.ndim == 3:
        # (Z,Yl,Xl) -> tratamos como C=1
        Z, Yl, Xl = lowvol.shape
        C = 1
    elif lowvol.ndim == 4:
        Z, C, Yl, Xl = lowvol.shape
    else:
        raise ValueError(f"lowvol must be 3D or 4D. Got shape {lowvol.shape}")

    # Canal a evaluar
    ch = int(channel_index)
    if ch < 0:
        ch = 0
    if ch >= C:
        if log:
            log(f"Warning: channel_index={channel_index} out of range for lowvol C={C}. Using channel 0.")
        ch = 0

    # Dims full-res reales del TIFF (del primer fichero)
    with TiffFile(tiff_files[0]) as tf:
        a0 = tf.asarray()
    cyx0 = _to_cyx_uint8(a0)  # (C_full,Y_full,X_full)
    C_full, Y_full, X_full = cyx0.shape

    ch_full = ch
    if ch_full >= C_full:
        if log:
            log(f"Warning: channel_index={channel_index} out of range for TIFF C_full={C_full}. Using channel 0.")
        ch_full = 0

    Z_use = min(Z, len(tiff_files))
    workers = _recommended_num_workers(Z_use) if max_workers is None else max(1, int(max_workers))

    if log:
        log(f"Quality check parallel processing enabled with {workers} worker(s).")

    def _quality_slice(z):
        """Calcula la suma de errores cuadráticos y número de píxeles de un corte."""
        with TiffFile(tiff_files[z]) as tf:
            a = tf.asarray()
        full_cyx = _to_cyx_uint8(a).astype(np.float32)  # (C_full,Y_full,X_full)
        full = full_cyx[ch_full]  # (Y_full,X_full)

        # Low-res slice del canal
        if lowvol.ndim == 3:
            low_slice = lowvol[z].astype(np.float32)          # (Yl,Xl)
        else:
            low_slice = lowvol[z, ch].astype(np.float32)      # (Yl,Xl)

        # Upsample low-res -> full-res
        up = resize(
            low_slice,
            (Y_full, X_full),
            order=1,
            preserve_range=True,
            anti_aliasing=True
        ).astype(np.float32)

        diff = full - up
        return float(np.sum(diff ** 2)), int(diff.size)

    mse_acc = 0.0
    n_acc = 0

    if workers <= 1 or Z_use <= 1:
        for z in range(Z_use):
            se, n = _quality_slice(z)
            mse_acc += se
            n_acc += n
            if log and (z % max(1, Z_use // 20) == 0):
                log(f"Quality streaming: slice {z+1}/{Z_use}...")
    else:
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_quality_slice, z) for z in range(Z_use)]
            for fut in as_completed(futures):
                se, n = fut.result()
                mse_acc += se
                n_acc += n
                done += 1
                if log and (done % max(1, Z_use // 20) == 0 or done == Z_use):
                    log(f"Quality streaming: slice {done}/{Z_use}...")

    mse = float(mse_acc / max(1, n_acc))
    psnr = float(np.inf if mse == 0 else (20 * np.log10(255.0) - 10 * np.log10(mse)))

    if log:
        log("=== QUALITY (TIFF streaming, selected channel) ===")
        log(f"Channel: {ch_full}")
        log(f"MSE:  {mse:.4f}")
        log(f"PSNR: {psnr:.2f} dB")

    return mse, psnr

def read_tiff_roi_cyx_uint8(tiff_path: str, y0: int, y1: int, x0: int, x1: int):
    """
    Lee una slice TIFF y devuelve ROI en formato (C, Yc, Xc) uint8.
    Sirve para TIFF multicanal (RGB) o (C,Y,X).
    """
    with TiffFile(tiff_path) as tf:
        a = tf.asarray()
    cyx = _to_cyx_uint8(a)  # (C,Y,X) en uint8
    return cyx[:, y0:y1, x0:x1]


def save_object_crops_3d_from_tiff_folder(
    mask,
    tiff_files,
    out_dir,
    full_shape_cyx,
    margin_xy=5,
    log=None
):
    """
    Genera crops full-res leyendo ROIs directamente de TIFFs (sin cargar volumen completo).

    mask: (Z, Yl, Xl) low-res 0/255
    tiff_files: lista de slices TIFF ordenadas por Z
    full_shape_cyx: (C_full, Y_full, X_full) del TIFF original
    """
    os.makedirs(out_dir, exist_ok=True)

    mask_bool = mask.astype(bool)
    labeled = label(mask_bool, connectivity=1)
    props = regionprops(labeled)

    Zm, Yl, Xl = mask.shape
    C_full, Y_full, X_full = full_shape_cyx

    scale_y = Y_full / float(Yl)
    scale_x = X_full / float(Xl)

    if log:
        log(f"Saving 3D crops from TIFF folder to: {out_dir}")
        log(f"Scale: y={scale_y:.3f}, x={scale_x:.3f}. margin={margin_xy}px")

    for idx, r in enumerate(props, start=1):
        coords = r.coords
        z_coords = coords[:, 0]
        y_coords = coords[:, 1]
        x_coords = coords[:, 2]

        z_min, z_max = int(z_coords.min()), int(z_coords.max())
        y_min, y_max = int(y_coords.min()), int(y_coords.max())
        x_min, x_max = int(x_coords.min()), int(x_coords.max())

        # Map bbox low-res -> full-res (XY)
        y0 = int(max(0, np.floor(y_min * scale_y) - margin_xy))
        y1 = int(min(Y_full, np.ceil((y_max + 1) * scale_y) + margin_xy))
        x0 = int(max(0, np.floor(x_min * scale_x) - margin_xy))
        x1 = int(min(X_full, np.ceil((x_max + 1) * scale_x) + margin_xy))

        z0 = max(0, z_min)
        z1 = min(len(tiff_files), z_max + 1)
        Zc = z1 - z0
        if Zc <= 0 or y1 <= y0 or x1 <= x0:
            continue

        Yc, Xc = (y1 - y0), (x1 - x0)

        # Guardamos directamente en (C, Z, Y, X) para Fiji
        crop_czyx = np.empty((C_full, Zc, Yc, Xc), dtype=np.uint8)

        for zi, z in enumerate(range(z0, z1)):
            roi_cyx = read_tiff_roi_cyx_uint8(tiff_files[z], y0, y1, x0, x1)  # (C, Yc, Xc)

            # Ajuste defensivo: si faltan canales, rellena con ceros; si sobran, recorta
            if roi_cyx.shape[0] != C_full:
                tmp = np.zeros((C_full, roi_cyx.shape[1], roi_cyx.shape[2]), dtype=np.uint8)
                c_use = min(C_full, roi_cyx.shape[0])
                tmp[:c_use] = roi_cyx[:c_use]
                roi_cyx = tmp

            crop_czyx[:, zi, :, :] = roi_cyx  # (C, Y, X) -> fijamos Z=zi

        out_name = os.path.join(out_dir, f"obj_{int(r.label):04d}.ome.tiff")
        imwrite(
            out_name,
            crop_czyx,
            photometric="minisblack",
            metadata={"axes": "CZYX"}
        )

        if log and (idx % max(1, len(props) // 10) == 0):
            log(f"Saved {idx}/{len(props)} crops...")

    if log:
        log("Crops saved (TIFF folder mode).")



# =============================================================================
# MULTIPLE EXPERIMENTS MODE
# =============================================================================

def folder_contains_tiff_slices(folder_path: str) -> bool:
    """
    Comprueba si una carpeta contiene directamente archivos TIFF.
    Se utiliza para distinguir un experimento individual de una carpeta con varios experimentos.
    """
    if not os.path.isdir(folder_path):
        return False
    for fn in os.listdir(folder_path):
        low = fn.lower()
        if low.endswith(".tif") or low.endswith(".tiff"):
            return True
    return False


def list_experiment_folders(root_folder: str, log=None):
    """
    Devuelve las subcarpetas de primer nivel que contienen TIFFs.

    Estructura esperada en modo de múltiples experimentos:
        root_folder/
            experiment_01/   -> TIFFs de un experimento
            experiment_02/   -> TIFFs de otro experimento
            experiment_03/   -> TIFFs de otro experimento

    No busca recursivamente más allá de un nivel para evitar mezclar carpetas auxiliares.
    """
    if not os.path.isdir(root_folder):
        raise FileNotFoundError(f"Root folder not found: {root_folder}")

    experiments = []
    for name in sorted(os.listdir(root_folder)):
        path = os.path.join(root_folder, name)
        if os.path.isdir(path) and folder_contains_tiff_slices(path):
            experiments.append(path)

    if not experiments:
        raise ValueError(f"No experiment folders with TIFF files were found in: {root_folder}")

    if log:
        log(f"Found {len(experiments)} experiment folder(s).")

    return experiments


def _safe_experiment_name(path: str) -> str:
    """Genera un nombre seguro para archivos/carpetas de salida."""
    name = os.path.basename(os.path.normpath(path))
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")
    return name or "experiment"


def run_multiple_experiments_pipeline(
    input_root_path: str,
    output_root_dir: str,
    first_quality_cb=None,
    first_confirm_cb=None,
    progress_cb=None,
    log_cb=None,
    **pipeline_kwargs
):
    """
    Ejecuta el pipeline sobre múltiples subcarpetas, considerando cada subcarpeta como un experimento.

    Diseño adoptado:
    - El primer experimento se procesa de forma interactiva, usando MSE/PSNR y preview de máscara.
    - El resto de experimentos se procesan automáticamente con los mismos parámetros.
    - Si el primer experimento se cancela o falla, se cancela el procesamiento del conjunto.
    - Si un experimento posterior falla, se registra el error en el JSON final y se continúa con el siguiente.
    - Se genera un JSON final de metadatos.
    """
    def log(msg: str):
        if log_cb:
            log_cb(msg)

    def progress(pct: float, msg: str):
        if progress_cb:
            progress_cb(float(pct), msg)

    os.makedirs(output_root_dir, exist_ok=True)

    experiments = list_experiment_folders(input_root_path, log=log)
    total = len(experiments)
    results = []

    run_started = datetime.datetime.now().isoformat(timespec="seconds")

    for idx, experiment_path in enumerate(experiments, start=1):
        experiment_name = _safe_experiment_name(experiment_path)
        experiment_out_dir = os.path.join(output_root_dir, experiment_name)
        os.makedirs(experiment_out_dir, exist_ok=True)

        output_ome_path = os.path.join(experiment_out_dir, f"{experiment_name}_out.ome.tiff")

        start_pct = 100.0 * (idx - 1) / max(1, total)
        end_pct = 100.0 * idx / max(1, total)

        progress(start_pct, f"Processing experiment {idx}/{total}: {experiment_name}")
        log(f"=== Processing experiment {idx}/{total}: {experiment_name} ===")

        # Solo el primer experimento muestra ventanas de confirmación.
        quality_cb = first_quality_cb if idx == 1 else None
        confirm_cb = first_confirm_cb if idx == 1 else None

        def experiment_progress(local_pct, msg, start=start_pct, end=end_pct, name=experiment_name):
            global_pct = start + (end - start) * (float(local_pct) / 100.0)
            progress(global_pct, f"[{name}] {msg}")

        status = "OK"
        error_message = ""
        ok = False

        try:
            ok = run_pipeline(
                input_path=experiment_path,
                output_ome_path=output_ome_path,
                quality_cb=quality_cb,
                confirm_cb=confirm_cb,
                progress_cb=experiment_progress,
                log_cb=log_cb,
                **pipeline_kwargs
            )

            if not ok:
                status = "CANCELLED"
                error_message = "Cancelled by user."

        except Exception as e:
            status = "ERROR"
            error_message = str(e)
            log(f"Error in experiment {experiment_name}: {error_message}")

        results.append({
            "experiment": experiment_name,
            "input_path": os.path.abspath(experiment_path),
            "output_ome_path": os.path.abspath(output_ome_path),
            "status": status,
            "error": error_message,
        })

        # Si el primer experimento no se acepta, no seguimos con el resto.
        if idx == 1 and status != "OK":
            break

    # Metadatos globales de la ejecución sobre varios experimentos.
    # No se genera CSV resumen adicional: toda la trazabilidad queda en este JSON.
    n_ok = sum(1 for r in results if r.get("status") == "OK")
    n_error = sum(1 for r in results if r.get("status") == "ERROR")
    n_cancelled = sum(1 for r in results if r.get("status") == "CANCELLED")

    run_meta = {
        "run_started": run_started,
        "run_finished": datetime.datetime.now().isoformat(timespec="seconds"),
        "input_root_path": os.path.abspath(input_root_path),
        "output_root_dir": os.path.abspath(output_root_dir),
        "n_experiments_found": int(total),
        "n_experiments_processed": int(len(results)),
        "n_experiments_completed": int(n_ok),
        "n_experiments_with_errors": int(n_error),
        "n_experiments_cancelled": int(n_cancelled),
        "first_experiment_interactive": True,
        "results": results,
    }
    save_run_metadata_json(run_meta, os.path.join(output_root_dir, "experiments_run_metadata.json"), log=log)

    progress(100, "Multiple experiments processing finished.")
    log("Saved experiments metadata JSON.")

    # Devuelve True si al menos un experimento terminó correctamente y no se canceló el primero.
    return any(r.get("status") == "OK" for r in results)



# =============================================================================
# PIPELINE COMPLETO (LLAMABLE DESDE GUI)
# =============================================================================
def run_pipeline(
    input_path: str,
    output_ome_path: str,
    series_index: int = 0,
    channels="all",
    levels: int = 4,
    tile_size: int = 256,
    compression: str = "jpeg",

    segmentation_channel: int = 0,
    segmentation_percentile: float = 99.5,

    min_object_size: int = 50,
    opening_radius: int = 1,

    crop_margin_xy: int = 5,

    external_mask_path: str = None,
    do_mask: bool = True,
    do_csv: bool = True,
    do_crops: bool = True,

    # quality_cb(metrics: dict) -> bool
    quality_cb=None,

    # confirm_cb(mask_3d, lowres_arr, info) -> bool
    confirm_cb=None,

    progress_cb=None,  # progress_cb(pct: float, msg: str)
    log_cb=None,       # log_cb(msg: str)
):
    """
    Pipeline principal SOLO para carpeta TIFF.

    Convenciones:
    - Mascara siempre se normaliza a binaria 0/255 (uint8).
    - En TIFF folder NO cargamos el volumen full-res completo:
        * Low-res se construye leyendo slice a slice.
        * Crops se generan leyendo ROIs slice a slice del TIFF original.
    """

    # -------------------------------------------------------------------------
    # Helpers locales
    # -------------------------------------------------------------------------
    def log(msg: str):
        if log_cb:
            log_cb(msg)

    def progress(pct: float, msg: str):
        if progress_cb:
            progress_cb(float(pct), msg)

    def _finalize_and_return(ok: bool, run_meta: dict, msg_done: str):
        """Guarda metadatos y finaliza."""
        run_meta["run_finished"] = datetime.datetime.now().isoformat(timespec="seconds")
        meta_path = output_ome_path.replace(".ome.tiff", "_run_metadata.json")
        save_run_metadata_json(run_meta, meta_path, log=log)
        if ok:
            progress(100, msg_done)
            log(msg_done)
        else:
            progress(0, "Cancelled by user.")
            log("Cancelled by user.")
        return ok

    def _load_and_normalize_external_mask(path_mask: str):
        """Carga máscara externa y la normaliza a binaria 0/255."""
        m = load_external_mask(path_mask, log=log)
        m = (m > 0).astype(np.uint8) * 255
        return m

    # -------------------------------------------------------------------------
    # Validaciones iniciales
    # -------------------------------------------------------------------------
    if not input_path or not os.path.exists(input_path):
        raise FileNotFoundError(f"Input folder does not exist: {input_path}")

    if not os.path.isdir(input_path):
        raise ValueError("Input must be a folder containing TIFF slices. LIF input has been removed.")

    ensure_outdir(output_ome_path)

    run_started = datetime.datetime.now().isoformat(timespec="seconds")

    # Metadatos base
    run_meta = {
        "run_started": run_started,
        "input_path": os.path.abspath(input_path),
        "output_ome_path": os.path.abspath(output_ome_path),

        "series_index": None,
        "channels_arg": "all",
        "levels": int(levels),
        "tile_size": int(tile_size),
        "compression": str(compression),

        "segmentation_channel": int(segmentation_channel),
        "segmentation_percentile": float(segmentation_percentile),

        "min_object_size": int(min_object_size),
        "opening_radius": int(opening_radius),

        "crop_margin_xy": int(crop_margin_xy),

        "do_mask": bool(do_mask),
        "do_csv": bool(do_csv),
        "do_crops": bool(do_crops),

        "input_mode": "tiff_folder",
        "dims_original_ZCYX": None,
        "dims_lowest_level": None,
        "quality_check": None,

        "segmentation": {
            "source": "external" if external_mask_path else "internal",
            "mask_type": "binary",
            "cleaning_applied": False if external_mask_path else True,
        }
    }

    # -------------------------------------------------------------------------
    # 1) Indexar carpeta TIFF
    # -------------------------------------------------------------------------
    progress(2, "TIFF folder: indexing slices...")
    tiff_files = list_tiff_slices(input_path, log=log)

    (C_full, Y_full, X_full), _dtype = get_first_slice_shape_dtype(tiff_files[0])
    Z_full = len(tiff_files)
    full_shape_cyx = (C_full, Y_full, X_full)

    run_meta["dims_original_ZCYX"] = [int(Z_full), int(C_full), int(Y_full), int(X_full)]

    # El “lowest level” que usamos es equivalente al de una pirámide:
    # level_index = levels-1  => factor 2^(levels-1)
    level_index = int(levels - 1)
    down_factor = int(2 ** level_index)

    progress(12, "Input context ready.")

    # -------------------------------------------------------------------------
    # 2) Si hay máscara externa: usarla directamente
    # -------------------------------------------------------------------------
    if external_mask_path:
        progress(20, "External mask mode: loading mask...")
        cleaned_mask = _load_and_normalize_external_mask(external_mask_path)

        Z_full = len(tiff_files)
        Ze = cleaned_mask.shape[0]
        if Ze != Z_full:
            log(f"Warning: Z mismatch external mask (Z={Ze}) vs TIFF folder (Z={Z_full}). Using min(Z).")
            Z_use = min(Z_full, Ze)
            cleaned_mask = cleaned_mask[:Z_use]
            # También recortamos la lista de tiffs para que todo quede alineado
            tiff_files = tiff_files[:Z_use]
            run_meta["dims_original_ZCYX"][0] = int(Z_use)
        else:
            Z_use = Z_full

        # Guardamos info de “si parece full-res” o no (por comparación con TIFF)
        _, Y_full, X_full = full_shape_cyx
        Ye, Xe = cleaned_mask.shape[1], cleaned_mask.shape[2]
        run_meta["segmentation"]["external_mask_level_detected"] = "full" if (Ye == Y_full and Xe == X_full) else "non_full"

        # NOTA: en modo externo NO hacemos quality check ni confirm_cb.

        # Guardar máscara usada (opcional)
        if do_mask:
            mask_path = output_ome_path.replace(".ome.tiff", "_external_mask_used.tiff")
            save_mask_tiff(cleaned_mask, mask_path, log=log)

        # CSV (opcional)
        if do_csv:
            progress(55, "Analyzing objects and exporting CSV (external mask)...")
            csv_path = output_ome_path.replace(".ome.tiff", "_external_objects.csv")
            analyze_mask_regions(cleaned_mask, csv_path, log=log)

        # Crops (opcional) - eficiente, lee ROIs directamente de los TIFFs full-res
        if do_crops:
            progress(75, "Generating 3D crops (external mask)...")
            crops_dir = output_ome_path.replace(".ome.tiff", "_external_object_crops_3D_allC")

            save_object_crops_3d_from_tiff_folder(
                cleaned_mask,
                tiff_files,
                crops_dir,
                full_shape_cyx=full_shape_cyx,
                margin_xy=crop_margin_xy,
                log=log
            )

        return _finalize_and_return(True, run_meta, "DONE (external mask).")

    # -------------------------------------------------------------------------
    # 3) MODO INTERNO: generar low-res, quality, segmentar, limpiar, confirmar
    # -------------------------------------------------------------------------
    progress(18, f"Building lowest-level volume (lvl={level_index}, 1/{down_factor} XY)...")
    lowvol = build_lowres_volume_from_tiff_folder(
        tiff_files,
        down_factor=down_factor,
        log=log,
        progress=lambda _pct, msg: log(msg)
    )
    run_meta["dims_lowest_level"] = [int(x) for x in lowvol.shape]  # (Z,C,Yl,Xl)

    # Guardamos un OME-TIFF LOW-RES (un solo nivel) para FIJI y para “estado comprimido real”
    progress(28, "Writing LOW-RES OME-TIFF (single level)...")
    write_lowres_ome_tiff(output_ome_path, lowvol, tile=tile_size, compression=compression, log=log)
    progress(34, "LOW-RES OME-TIFF created.")

    # Leer desde el OME ya comprimido (así quality check evalúa lo que realmente se guardó)
    progress(36, "Reading LOW-RES OME-TIFF (compressed)...")
    lowvol_cmp = read_ometiff_level(output_ome_path, level_index=0)

    # Normalizar SIEMPRE a formato interno (Z,C,Y,X)
    if lowvol_cmp.ndim == 3:
        lowvol_cmp = lowvol_cmp[:, None, :, :]  # (Z,Y,X) -> (Z,1,Y,X)
    elif lowvol_cmp.ndim == 4:
        # Si viene como CZYX lo pasamos a ZCYX
        Z_expected = len(tiff_files)
        if lowvol_cmp.shape[0] <= 16 and lowvol_cmp.shape[1] == Z_expected:
            lowvol_cmp = np.transpose(lowvol_cmp, (1, 0, 2, 3))
    else:
        raise ValueError(f"Unexpected lowvol_cmp shape: {lowvol_cmp.shape}")

    # Quality check
    if quality_cb is not None:
        progress(45, "Quality check (MSE/PSNR)...")
        mse, psnr = compute_mse_psnr_streaming_tiff_folder(
            tiff_files,
            lowvol_cmp,
            channel_index=segmentation_channel,
            log=log
        )

        run_meta["quality_check"] = {
            "mse": float(mse),
            "psnr": float(psnr),
            "mode": "tiff_streaming",
            "compression": str(compression),
            "levels": int(levels),
            "level_index": int(level_index),
            "down_factor": int(down_factor),
        }

        metrics = {
            "mse": mse,
            "psnr": psnr,
            "segmentation_channel": int(segmentation_channel),
            "compression": str(compression),
            "levels": int(levels),
            "level_index": int(level_index),
            "down_factor": int(down_factor),
        }

        if not bool(quality_cb(metrics)):
            return _finalize_and_return(False, run_meta, "Cancelled after quality check.")

    # Segmentación (low-res)
    progress(60, "Segmenting bright structures (low-res)...")
    raw_mask = segment_bright_structures(
        lowvol_cmp,
        channel_index=segmentation_channel,
        threshold=None,
        percentile=segmentation_percentile,
        log=log
    )

    progress(67, "Cleaning mask...")
    cleaned_mask = clean_mask(
        raw_mask,
        min_size=min_object_size,
        opening_radius=opening_radius,
        log=log
    )

    # Preview/confirmación
    if confirm_cb is not None:
        progress(72, "Waiting for mask confirmation...")
        info = {
            "segmentation_channel": int(segmentation_channel),
            "segmentation_percentile": float(segmentation_percentile),
            "min_object_size": int(min_object_size),
            "opening_radius": int(opening_radius),
            "level_index": int(level_index),
        }
        if not bool(confirm_cb(cleaned_mask, lowvol_cmp, info)):
            return _finalize_and_return(False, run_meta, "Cancelled after mask preview.")

    # Outputs
    if do_mask:
        mask_path = output_ome_path.replace(".ome.tiff", f"_mask_c{segmentation_channel}_lvl{level_index}_clean.tiff")
        save_mask_tiff(cleaned_mask, mask_path, log=log)

    if do_csv:
        progress(84, "Analyzing objects and exporting CSV...")
        csv_path = output_ome_path.replace(".ome.tiff", f"_objects_c{segmentation_channel}_lvl{level_index}.csv")
        analyze_mask_regions(cleaned_mask, csv_path, log=log)

    if do_crops:
        progress(92, "Generating 3D crops (full-res from TIFF folder)...")
        crops_dir = output_ome_path.replace(".ome.tiff", "_object_crops_3D_allC")
        save_object_crops_3d_from_tiff_folder(
            cleaned_mask,
            tiff_files,
            crops_dir,
            full_shape_cyx=full_shape_cyx,
            margin_xy=crop_margin_xy,
            log=log
        )

    return _finalize_and_return(True, run_meta, "DONE (TIFF folder internal).")