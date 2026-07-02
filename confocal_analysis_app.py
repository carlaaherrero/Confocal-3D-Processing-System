import os
import sys
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image, ImageTk

import confocal_analysis_processor as proc


APP_TITLE = "Confocal 3D Analyzer"
APP_SUBTITLE = "Low-resolution segmentation and full-resolution 3D crops from TIFF slices"


# ============================================================================
# PALETA DE COLORES
# ============================================================================

BG_COLOR = "#F6F1E8"
CARD_BG = "#FFFDF8"
CARD_BG_ALT = "#FAF7EF"
TEXT_COLOR = "#17231A"
MUTED_TEXT = "#667064"
BORDER = "#DDD4C6"

# Colores por sección
PATHS_COLOR = "#2F6F4E"          # Verde: rutas de entrada/salida
OUTPUTS_COLOR = "#B7791F"        # Ámbar: resultados generados
CONVERSION_COLOR = "#2D6F83"     # Azul petróleo: conversión técnica
SEGMENTATION_COLOR = "#7A4E8A"   # Morado: análisis / segmentación
MASK_COLOR = "#8A5A44"           # Terracota: máscara externa

# Color principal del botón Run
GREEN = PATHS_COLOR
GREEN_DARK = "#24583E"


def asset_path(name: str) -> str:
    """Busca un asset dentro de /assets o junto al archivo .py."""
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    p1 = os.path.join(base, "assets", name)
    return p1 if os.path.exists(p1) else os.path.join(os.path.dirname(os.path.abspath(__file__)), name)


class App(tk.Tk):
    def __init__(self):
        super().__init__()

        self.title(APP_TITLE)
        self.geometry("1180x725")
        self.minsize(1060, 725)
        self.configure(bg=BG_COLOR)

        self.worker = None
        self.running = False
        self.icons = {}

        self._load_icons()

        # Icono de la ventana principal
        if self.icons.get("lung"):
            try:
                self.iconphoto(False, self.icons["lung"])
            except Exception:
                pass

        self._build_vars()
        self._configure_style()
        self._build_ui()

    # ---------------------------------------------------------------------
    # ASSETS Y ESTILOS
    # ---------------------------------------------------------------------
    def _load_icon(self, filename, size=(24, 24)):
        """Carga un icono PNG desde la carpeta assets."""
        path = asset_path(filename)
        if not os.path.exists(path):
            return None

        img = Image.open(path).convert("RGBA")
        img.thumbnail(size, Image.LANCZOS)
        return ImageTk.PhotoImage(img)

    def _load_icons(self):
        """Carga iconos para botones, cabecera y títulos de secciones."""
        self.icons["lung"] = self._load_icon("lung.png", (58, 58))

        # Iconos de botones
        self.icons["folder"] = self._load_icon("folder.png", (22, 22))
        self.icons["save"] = self._load_icon("save.png", (22, 22))
        self.icons["run"] = self._load_icon("run.png", (22, 22))
        self.icons["clean"] = self._load_icon("clean.png", (22, 22))
        self.icons["tiff"] = self._load_icon("tiff.png", (22, 22))

        # Iconos de títulos
        self.icons["paths_title"] = self._load_icon("paths.png", (22, 22))
        self.icons["outputs_title"] = self._load_icon("outputs.png", (22, 22))
        self.icons["conversion_title"] = self._load_icon("conversion.png", (22, 22))
        self.icons["segmentation_title"] = self._load_icon("segmentation.png", (22, 22))
        self.icons["mask_title"] = self._load_icon("external_mask.png", (22, 22))

    def _configure_style(self):
        """Define el estilo visual general de la aplicación."""
        style = ttk.Style(self)

        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure("TFrame", background=BG_COLOR)
        style.configure("Card.TFrame", background=CARD_BG)
        style.configure("AltCard.TFrame", background=CARD_BG_ALT)

        style.configure("TLabel", background=CARD_BG, foreground=TEXT_COLOR, font=("Segoe UI", 10))
        style.configure("Muted.TLabel", background=CARD_BG, foreground=MUTED_TEXT, font=("Segoe UI", 9))
        style.configure("Header.TLabel", background=BG_COLOR, foreground=TEXT_COLOR, font=("Segoe UI", 24, "bold"))
        style.configure("Subtitle.TLabel", background=BG_COLOR, foreground=MUTED_TEXT, font=("Segoe UI", 10))

        # Estilos de títulos por sección
        style.configure("PathsTitle.TLabel", background=CARD_BG, foreground=PATHS_COLOR, font=("Segoe UI", 12, "bold"))
        style.configure("OutputsTitle.TLabel", background=CARD_BG, foreground=OUTPUTS_COLOR, font=("Segoe UI", 12, "bold"))
        style.configure("ConversionTitle.TLabel", background=CARD_BG, foreground=CONVERSION_COLOR, font=("Segoe UI", 12, "bold"))
        style.configure("SegmentationTitle.TLabel", background=CARD_BG, foreground=SEGMENTATION_COLOR, font=("Segoe UI", 12, "bold"))
        style.configure("MaskTitle.TLabel", background=CARD_BG, foreground=MASK_COLOR, font=("Segoe UI", 12, "bold"))
        style.configure("CardTitle.TLabel", background=CARD_BG, foreground=PATHS_COLOR, font=("Segoe UI", 12, "bold"))

        # Campos y controles
        style.configure("TEntry", padding=7, relief="flat", fieldbackground="#FFFFFF")
        style.configure("TSpinbox", padding=5, relief="flat", fieldbackground="#FFFFFF")
        style.configure("TCombobox", padding=5, relief="flat", fieldbackground="#FFFFFF")
        style.configure("TCheckbutton", background=CARD_BG, foreground=TEXT_COLOR, font=("Segoe UI", 10))
        style.map("TCheckbutton", background=[("active", CARD_BG)])

        # Botones
        style.configure("Soft.TButton", padding=(12, 7), font=("Segoe UI", 9),
                        background=CARD_BG, foreground=TEXT_COLOR)
        style.map("Soft.TButton", background=[("active", "#F1EADF"), ("disabled", "#EEE7DD")])

        style.configure("Run.TButton", padding=(18, 9), font=("Segoe UI", 11, "bold"),
                        background=GREEN, foreground="white")
        style.map("Run.TButton", background=[("active", GREEN_DARK), ("disabled", "#98A595")],
                  foreground=[("disabled", "#FFFFFF")])

        # Barra de progreso
        style.configure("Horizontal.TProgressbar", troughcolor="#E7DFD3", background=GREEN,
                        bordercolor="#E7DFD3", lightcolor=GREEN, darkcolor=GREEN)

    def _card(self, parent, row, column, title, icon=None, title_style="CardTitle.TLabel",
              columnspan=1, rowspan=1, sticky="nsew", padx=8, pady=8):
        """Crea una tarjeta con título, icono opcional y cuerpo interior."""
        outer = tk.Frame(parent, bg=CARD_BG, highlightthickness=1, highlightbackground=BORDER, bd=0)
        outer.grid(row=row, column=column, columnspan=columnspan, rowspan=rowspan,
                   sticky=sticky, padx=padx, pady=pady)

        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(1, weight=1)

        # Cabecera de la tarjeta
        header = ttk.Frame(outer, style="Card.TFrame")
        header.grid(row=0, column=0, sticky="ew", padx=18, pady=(14, 6))
        header.columnconfigure(1, weight=1)

        if icon:
            ttk.Label(header, image=icon, style="TLabel").grid(row=0, column=0, sticky="w", padx=(0, 8))

        ttk.Label(header, text=title, style=title_style).grid(row=0, column=1, sticky="w")

        # Cuerpo donde se colocan los widgets
        body = ttk.Frame(outer, style="Card.TFrame")
        body.grid(row=1, column=0, sticky="nsew", padx=18, pady=(2, 16))

        return body

    def _icon_button(self, parent, text, command, icon_name=None, style="Soft.TButton"):
        """Crea un botón con icono opcional."""
        icon = self.icons.get(icon_name) if icon_name else None
        return ttk.Button(parent, text=text, command=command, image=icon, compound="left", style=style)

    # ---------------------------------------------------------------------
    # VARIABLES
    # ---------------------------------------------------------------------
    def _build_vars(self):
        """Crea las variables asociadas a los controles de la interfaz."""
        self.var_input = tk.StringVar()
        self.var_output = tk.StringVar()

        # Modo de procesamiento: un experimento individual o varios experimentos en subcarpetas.
        self.var_multiple_experiments = tk.BooleanVar(value=False)
        self.var_input_label = tk.StringVar(value="Input experiment folder")
        self.var_output_label = tk.StringVar(value="Output file (.ome.tiff)")

        self.var_use_external_mask = tk.BooleanVar(value=False)
        self.var_external_mask_path = tk.StringVar(value="")

        self.var_levels = tk.IntVar(value=4)
        self.var_tile = tk.IntVar(value=256)
        self.var_compression = tk.StringVar(value="jpeg")

        self.var_seg_channel = tk.IntVar(value=0)
        self.var_seg_percentile = tk.DoubleVar(value=99.5)
        self.var_min_size = tk.IntVar(value=50)
        self.var_opening = tk.IntVar(value=1)
        self.var_margin_xy = tk.IntVar(value=5)

        self.var_do_mask = tk.BooleanVar(value=True)
        self.var_do_csv = tk.BooleanVar(value=True)
        self.var_do_crops = tk.BooleanVar(value=True)

        self.var_status = tk.StringVar(value="Ready.")
        self.var_progress = tk.DoubleVar(value=0.0)

    # ---------------------------------------------------------------------
    # INTERFAZ PRINCIPAL
    # ---------------------------------------------------------------------
    def _build_ui(self):
        """Construye toda la interfaz principal."""
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        # Header superior
        header = ttk.Frame(self, style="TFrame", padding=(24, 18, 24, 10))
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(1, weight=1)

        if self.icons.get("lung"):
            ttk.Label(header, image=self.icons["lung"], background=BG_COLOR).grid(
                row=0, column=0, rowspan=2, sticky="w", padx=(0, 16))

        ttk.Label(header, text=APP_TITLE, style="Header.TLabel").grid(row=0, column=1, sticky="w")
        ttk.Label(header, text=APP_SUBTITLE, style="Subtitle.TLabel").grid(row=1, column=1, sticky="w", pady=(3, 0))

        # Grid principal
        main = ttk.Frame(self, style="TFrame", padding=(18, 4, 18, 8))
        main.grid(row=1, column=0, sticky="nsew")
        main.columnconfigure((0, 1, 2), weight=1)
        main.rowconfigure(2, weight=1)

        # -----------------------------------------------------------------
        # PATHS
        # -----------------------------------------------------------------
        paths = self._card(main, 0, 0, "PATHS", icon=self.icons.get("paths_title"),
                           title_style="PathsTitle.TLabel", columnspan=2)
        paths.columnconfigure(1, weight=1)

        self.chk_multiple_experiments = ttk.Checkbutton(
            paths,
            text="Multiple experiments",
            variable=self.var_multiple_experiments,
            command=self._on_toggle_multiple_experiments
        )
        self.chk_multiple_experiments.grid(row=0, column=0, columnspan=3, sticky="w", pady=(4, 10))

        ttk.Label(paths, textvariable=self.var_input_label).grid(row=1, column=0, sticky="w", pady=(4, 10))
        ttk.Entry(paths, textvariable=self.var_input).grid(row=1, column=1, sticky="ew", padx=(14, 10), pady=(4, 10))

        self.btn_browse_folder = self._icon_button(paths, "Browse folder", self.browse_input_folder, "folder")
        self.btn_browse_folder.grid(row=1, column=2, sticky="ew", pady=(4, 10))

        ttk.Label(paths, textvariable=self.var_output_label).grid(row=2, column=0, sticky="w", pady=(2, 4))
        ttk.Entry(paths, textvariable=self.var_output).grid(row=2, column=1, sticky="ew", padx=(14, 10), pady=(2, 4))

        self.btn_save_as = self._icon_button(paths, "Save as...", self.browse_output, "save")
        self.btn_save_as.grid(row=2, column=2, sticky="ew", pady=(2, 4))

        # -----------------------------------------------------------------
        # OUTPUTS
        # -----------------------------------------------------------------
        outputs = self._card(main, 0, 2, "OUTPUTS TO GENERATE", icon=self.icons.get("outputs_title"),
                             title_style="OutputsTitle.TLabel")

        self.chk_do_mask = ttk.Checkbutton(outputs, text="Save mask TIFF", variable=self.var_do_mask)
        self.chk_do_csv = ttk.Checkbutton(outputs, text="Export objects table (CSV)", variable=self.var_do_csv)
        self.chk_do_crops = ttk.Checkbutton(outputs, text="Save 3D crops (all channels)", variable=self.var_do_crops)

        self.chk_do_mask.grid(row=0, column=0, sticky="w", pady=5)
        self.chk_do_csv.grid(row=1, column=0, sticky="w", pady=5)
        self.chk_do_crops.grid(row=2, column=0, sticky="w", pady=5)

        # -----------------------------------------------------------------
        # CONVERSION
        # -----------------------------------------------------------------
        conv = self._card(main, 1, 0, "CONVERSION (low-res OME-TIFF)", icon=self.icons.get("conversion_title"),
                          title_style="ConversionTitle.TLabel")
        conv.columnconfigure(1, weight=1)

        self.sp_levels = self._row_spin(conv, 0, "Pyramid levels (≥ 1)", self.var_levels, from_=1, to=8)
        self.sp_tile = self._row_spin(conv, 1, "Tile size", self.var_tile, from_=64, to=1024, increment=64)

        ttk.Label(conv, text="Compression").grid(row=2, column=0, sticky="w", pady=(8, 0))
        self.cb_compression = ttk.Combobox(conv, textvariable=self.var_compression,
                                           values=["jpeg", "zlib"], state="readonly")
        self.cb_compression.grid(row=2, column=1, sticky="ew", pady=(8, 0))

        # -----------------------------------------------------------------
        # SEGMENTATION
        # -----------------------------------------------------------------
        seg = self._card(main, 1, 1, "SEGMENTATION (lowest level)", icon=self.icons.get("segmentation_title"),
                         title_style="SegmentationTitle.TLabel")
        seg.columnconfigure(1, weight=1)

        self.sp_seg_channel = self._row_spin(seg, 0, "Segmentation channel", self.var_seg_channel, from_=0, to=64)
        self.sp_seg_percentile = self._row_spin(seg, 1, "Percentile", self.var_seg_percentile,
                                                from_=90.0, to=100.0, increment=0.1)

        ttk.Separator(seg).grid(row=2, column=0, columnspan=2, sticky="ew", pady=10)

        self.sp_min_size = self._row_spin(seg, 3, "Min object size (voxels)", self.var_min_size, from_=1, to=200000)
        self.sp_opening = self._row_spin(seg, 4, "3D opening radius", self.var_opening, from_=0, to=10)

        ttk.Separator(seg).grid(row=5, column=0, columnspan=2, sticky="ew", pady=10)

        self.sp_margin_xy = self._row_spin(seg, 6, "Crop margin XY (full-res px)", self.var_margin_xy, from_=0, to=500)

        # -----------------------------------------------------------------
        # EXTERNAL MASK
        # -----------------------------------------------------------------
        ext = self._card(main, 1, 2, "EXTERNAL MASK (optional)", icon=self.icons.get("mask_title"),
                         title_style="MaskTitle.TLabel")
        ext.columnconfigure(0, weight=1)
        ext.columnconfigure(1, weight=0)

        ttk.Checkbutton(ext, text="Use external mask (TIFF 3D)", variable=self.var_use_external_mask,
                        command=self._on_toggle_external_mask).grid(row=0, column=0, columnspan=2,
                                                                    sticky="w", pady=(4, 12))

        self.ent_external_mask = ttk.Entry(ext, textvariable=self.var_external_mask_path, state="disabled")
        self.ent_external_mask.grid(row=1, column=0, sticky="ew", padx=(0, 10))

        self.btn_external_mask = self._icon_button(ext, "Browse...", self.browse_external_mask, "tiff")
        self.btn_external_mask.grid(row=1, column=1, sticky="ew")
        self.btn_external_mask.state(["disabled"])

        # -----------------------------------------------------------------
        # FOOTER
        # -----------------------------------------------------------------
        footer = ttk.Frame(self, style="TFrame", padding=(24, 8, 24, 18))
        footer.grid(row=2, column=0, sticky="ew")
        footer.columnconfigure(1, weight=1)

        self.btn_run = self._icon_button(footer, "Run", self.on_run, "run", style="Run.TButton")
        self.btn_run.grid(row=0, column=0, sticky="w", padx=(0, 16))

        self.progressbar = ttk.Progressbar(footer, variable=self.var_progress, maximum=100,
                                           style="Horizontal.TProgressbar")
        self.progressbar.grid(row=0, column=1, sticky="ew", padx=(0, 16))

        # Texto de estado visible: Ready, Starting, Completed, Error, etc.
        status = ttk.Label(footer, textvariable=self.var_status, background=BG_COLOR,
                           foreground=MUTED_TEXT, font=("Segoe UI", 9))
        status.grid(row=0, column=2, sticky="e")

        ttk.Label(footer, text=f"  {APP_TITLE} ", background=BG_COLOR,
                  foreground=MUTED_TEXT, font=("Segoe UI", 8)).grid(row=1, column=2, sticky="e", pady=(6, 0))

    def _row_spin(self, parent, r, label, var, from_=0, to=100, increment=1):
        """Crea una fila con etiqueta y Spinbox."""
        pady = (8, 0) if r else 0

        ttk.Label(parent, text=label).grid(row=r, column=0, sticky="w", pady=pady)

        sp = ttk.Spinbox(parent, textvariable=var, from_=from_, to=to, increment=increment)
        sp.grid(row=r, column=1, sticky="ew", pady=pady)

        return sp

    # ---------------------------------------------------------------------
    # SELECTORES DE ARCHIVOS
    # ---------------------------------------------------------------------
    def browse_input_folder(self):
        """Selecciona la carpeta de entrada: un experimento o una carpeta con varios experimentos."""
        title = "Select folder containing experiment folders" if self.var_multiple_experiments.get() else "Select input experiment folder"
        folder = filedialog.askdirectory(title=title)

        if folder:
            self.var_input.set(folder)

            # Si no hay salida definida, crea una ruta por defecto según el modo activo.
            if not self.var_output.get().strip():
                base = os.path.basename(os.path.normpath(folder))
                if self.var_multiple_experiments.get():
                    self.var_output.set(os.path.join(folder, "Experiments_Results"))
                else:
                    self.var_output.set(os.path.join(folder, base + "_out.ome.tiff"))

    def browse_output(self):
        """Selecciona la salida: archivo OME-TIFF en modo individual o carpeta para varios experimentos."""
        if self.var_multiple_experiments.get():
            folder = filedialog.askdirectory(title="Select output folder for multiple experiments")
            if folder:
                self.var_output.set(folder)
            return

        path = filedialog.asksaveasfilename(
            title="Save OME-TIFF",
            defaultextension=".ome.tiff",
            filetypes=[("OME-TIFF", "*.ome.tiff"), ("TIFF", "*.tif;*.tiff"), ("All files", "*.*")]
        )

        if path:
            low = path.lower()
            if not (low.endswith(".ome.tiff") or low.endswith(".tif") or low.endswith(".tiff")):
                path += ".ome.tiff"
            self.var_output.set(path)

    def browse_external_mask(self):
        """Selecciona una máscara externa 3D en TIFF."""
        path = filedialog.askopenfilename(
            title="Select external mask (3D TIFF)",
            filetypes=[("TIFF", "*.tif;*.tiff"), ("All files", "*.*")]
        )

        if path:
            self.var_external_mask_path.set(path)

    def _on_toggle_multiple_experiments(self):
        """Actualiza etiquetas y salida por defecto al activar/desactivar el modo de múltiples experimentos."""
        multiple = bool(self.var_multiple_experiments.get())

        if multiple:
            self.var_input_label.set("Input folder containing experiment folders")
            self.var_output_label.set("Output folder for experiment results")

            # En modo de múltiples experimentos no usamos una única máscara externa para todos.
            if self.var_use_external_mask.get():
                self.var_use_external_mask.set(False)
                self._on_toggle_external_mask()

            # Si la salida actual parece un archivo, la convertimos a carpeta.
            out = self.var_output.get().strip()
            if out.lower().endswith((".ome.tiff", ".tif", ".tiff")):
                parent = os.path.dirname(out) or os.getcwd()
                self.var_output.set(os.path.join(parent, "Experiments_Results"))
        else:
            self.var_input_label.set("Input experiment folder")
            self.var_output_label.set("Output file (.ome.tiff)")

            # Si la salida actual parece una carpeta de resultados, proponemos un archivo por defecto.
            inp = self.var_input.get().strip()
            out = self.var_output.get().strip()
            if inp and (not out or not out.lower().endswith((".ome.tiff", ".tif", ".tiff"))):
                base = os.path.basename(os.path.normpath(inp))
                self.var_output.set(os.path.join(inp, base + "_out.ome.tiff"))

    def _on_toggle_external_mask(self):
        """Activa o desactiva el modo de máscara externa."""
        use = bool(self.var_use_external_mask.get())

        self.ent_external_mask.configure(state="normal" if use else "disabled")
        self.btn_external_mask.state(["!disabled"] if use else ["disabled"])

        if not use:
            self.var_external_mask_path.set("")

        self._set_external_mode_ui(use)

    def _set_external_mode_ui(self, enabled: bool):
        """Desactiva parámetros de segmentación/conversión cuando se usa máscara externa."""
        state = "disabled" if enabled else "normal"

        for w in [self.sp_levels, self.sp_tile, self.sp_seg_channel, self.sp_seg_percentile,
                  self.sp_min_size, self.sp_opening]:
            w.configure(state=state)

        self.cb_compression.configure(state="disabled" if enabled else "readonly")

        if enabled:
            self.var_do_mask.set(False)
            self.chk_do_mask.state(["disabled"])
        else:
            self.chk_do_mask.state(["!disabled"])

    # ---------------------------------------------------------------------
    # PROGRESO Y LOGS
    # ---------------------------------------------------------------------
    def set_progress(self, pct: float, msg: str):
        """Actualiza la barra de progreso y el texto de estado."""
        self.var_progress.set(float(pct))
        self.var_status.set(msg)
        self.update_idletasks()

    def log(self, msg: str):
        """Función de log silenciosa. Se mantiene para no romper el pipeline."""
        pass

    # ---------------------------------------------------------------------
    # VENTANA DE CALIDAD
    # ---------------------------------------------------------------------
    def ask_quality_confirmation(self, metrics: dict) -> bool:
        """Muestra una ventana para confirmar la calidad de la compresión."""
        mse = float(metrics.get("mse", 0.0))
        psnr = float(metrics.get("psnr", 0.0))
        ch = int(metrics.get("segmentation_channel", 0))
        comp = str(metrics.get("compression", "jpeg")).lower()
        down_factor = int(metrics.get("down_factor", 1))
        level_index = int(metrics.get("level_index", 0))

        if np.isinf(psnr) or psnr >= 40.0:
            quality = "EXCELLENT"
            advice = "JPEG is acceptable for segmentation at this scale."
        elif psnr >= 35.0:
            quality = "VERY GOOD"
            advice = "JPEG is usually acceptable."
        elif psnr >= 30.0:
            quality = "MODERATE"
            advice = "Consider switching to zlib (lossless), especially for fine structures."
        else:
            quality = "LOW"
            advice = "Lossy compression is not recommended. Use zlib (lossless)."

        if comp == "zlib":
            advice = "zlib is lossless. Quality is preserved, but file size may be larger."

        win = tk.Toplevel(self)
        win.title("Quality check")
        win.geometry("560x320")
        win.transient(self)
        win.grab_set()
        win.configure(bg=BG_COLOR)
        win.columnconfigure(0, weight=1)

        box = tk.Frame(win, bg=CARD_BG, highlightthickness=1, highlightbackground=BORDER)
        box.grid(row=0, column=0, sticky="nsew", padx=20, pady=20)
        box.columnconfigure(0, weight=1)

        ttk.Label(box, text="Quality check", style="PathsTitle.TLabel").grid(
            row=0, column=0, sticky="w", padx=18, pady=(18, 8))

        text = (
            f"Channel: {ch}\n"
            f"Lowest level index: {level_index}  (downsample ~ 1/{down_factor} in XY)\n"
            f"Compression: {comp.upper()}\n\n"
            f"MSE:   {mse:.4f}\n"
            f"PSNR:  {psnr:.2f} dB\n\n"
            f"Interpretation: {quality}\n"
            f"Recommendation: {advice}"
        )

        ttk.Label(box, text=text, justify="left").grid(row=1, column=0, sticky="ew", padx=18, pady=(0, 12))

        result = {"ok": False}
        buttons = ttk.Frame(box, style="Card.TFrame")
        buttons.grid(row=2, column=0, sticky="e", padx=18, pady=(4, 18))

        ttk.Button(buttons, text="Cancel", style="Soft.TButton",
                   command=lambda: (result.update(ok=False), win.destroy())).grid(row=0, column=0, padx=(0, 8))

        ttk.Button(buttons, text="Continue", style="Run.TButton",
                   command=lambda: (result.update(ok=True), win.destroy())).grid(row=0, column=1)

        self.wait_window(win)
        return result["ok"]

    # ---------------------------------------------------------------------
    # VISTA PREVIA DE MÁSCARA
    # ---------------------------------------------------------------------
    def ask_mask_confirmation_slices(self, mask_3d, lowres_arr, info):
        """Muestra una vista previa de la máscara por cortes Z."""
        Z = int(mask_3d.shape[0])
        seg_c = int(info.get("segmentation_channel", 0))

        if lowres_arr.ndim == 4:
            if seg_c < 0 or seg_c >= lowres_arr.shape[1]:
                seg_c = 0
            src_3d = lowres_arr[:, seg_c, :, :]
        else:
            src_3d = lowres_arr

        win = tk.Toplevel(self)
        win.title("Segmentation preview")
        win.geometry("1080x700")
        win.transient(self)
        win.grab_set()
        win.configure(bg=BG_COLOR)
        win.columnconfigure(0, weight=1)
        win.rowconfigure(1, weight=1)

        header = tk.Frame(win, bg=CARD_BG, highlightthickness=1, highlightbackground=BORDER)
        header.grid(row=0, column=0, sticky="ew", padx=18, pady=(18, 10))
        header.columnconfigure(0, weight=1)

        ttk.Label(header, text="Segmentation preview", style="SegmentationTitle.TLabel").grid(
            row=0, column=0, sticky="w", padx=16, pady=(12, 2))

        info_txt = (
            f"Channel: {info.get('segmentation_channel')}   |   "
            f"Percentile: {info.get('segmentation_percentile')}   |   "
            f"Min size: {info.get('min_object_size')}   |   "
            f"Opening: {info.get('opening_radius')}"
        )
        ttk.Label(header, text=info_txt, style="Muted.TLabel").grid(
            row=1, column=0, sticky="w", padx=16, pady=(0, 12))

        body = tk.Frame(win, bg=BG_COLOR)
        body.grid(row=1, column=0, sticky="nsew", padx=18, pady=8)
        body.columnconfigure((0, 1), weight=1)
        body.rowconfigure(1, weight=1)

        tk.Label(body, text="Overlay", bg=BG_COLOR, fg=TEXT_COLOR,
                 font=("Segoe UI", 11, "bold")).grid(row=0, column=0, pady=(0, 8))
        tk.Label(body, text="Mask", bg=BG_COLOR, fg=TEXT_COLOR,
                 font=("Segoe UI", 11, "bold")).grid(row=0, column=1, pady=(0, 8))

        img_src_label = tk.Label(body, bg=CARD_BG, highlightthickness=1, highlightbackground=BORDER)
        img_src_label.grid(row=1, column=0, sticky="nsew", padx=(0, 8))

        img_mask_label = tk.Label(body, bg=CARD_BG, highlightthickness=1, highlightbackground=BORDER)
        img_mask_label.grid(row=1, column=1, sticky="nsew", padx=(8, 0))

        z_var = tk.IntVar(value=0)
        refs = {"src": None, "mask": None}

        def _scale_pil(im, max_w=500, max_h=430):
            w, h = im.size
            scale = min(max_w / w, max_h / h, 1.0)
            return im.resize((int(w * scale), int(h * scale)), Image.LANCZOS) if scale < 1.0 else im

        def _to_tk_gray(arr2d):
            return ImageTk.PhotoImage(_scale_pil(Image.fromarray(arr2d.astype(np.uint8), mode="L")))

        def _to_tk_overlay(gray2d, mask2d, alpha=110):
            base = Image.fromarray(gray2d.astype(np.uint8), mode="L").convert("RGBA")
            m = mask2d.astype(np.uint8) > 0

            overlay = np.zeros((base.size[1], base.size[0], 4), dtype=np.uint8)
            overlay[..., 0] = 255
            overlay[..., 3] = m.astype(np.uint8) * alpha

            out = Image.alpha_composite(base, Image.fromarray(overlay, mode="RGBA")).convert("RGB")
            return ImageTk.PhotoImage(_scale_pil(out))

        def render():
            z = int(z_var.get())
            refs["src"] = _to_tk_overlay(src_3d[z], mask_3d[z])
            refs["mask"] = _to_tk_gray(mask_3d[z])

            img_src_label.configure(image=refs["src"])
            img_mask_label.configure(image=refs["mask"])
            win.title(f"Segmentation preview - Z={z}/{Z - 1}")

        footer = tk.Frame(win, bg=BG_COLOR)
        footer.grid(row=2, column=0, sticky="ew", padx=18, pady=(6, 18))
        footer.columnconfigure(0, weight=1)

        ttk.Scale(footer, from_=0, to=max(0, Z - 1), orient="horizontal",
                  command=lambda v: (z_var.set(int(float(v))), render())
                  ).grid(row=0, column=0, sticky="ew", padx=(0, 14))

        result = {"ok": False}

        ttk.Button(footer, text="Cancel", style="Soft.TButton",
                   command=lambda: (result.update(ok=False), win.destroy())
                   ).grid(row=0, column=1, padx=(0, 8))

        ttk.Button(footer, text="Continue", style="Run.TButton",
                   command=lambda: (result.update(ok=True), win.destroy())
                   ).grid(row=0, column=2)

        render()
        self.wait_window(win)
        return result["ok"]

    # ---------------------------------------------------------------------
    # EJECUCIÓN DEL PIPELINE
    # ---------------------------------------------------------------------
    def on_run(self):
        """Valida parámetros y lanza el pipeline en un hilo aparte."""
        if self.running:
            messagebox.showinfo("Already running", "A process is already running.")
            return

        in_path = self.var_input.get().strip()
        out_path = self.var_output.get().strip()
        multiple = bool(self.var_multiple_experiments.get())

        if not in_path:
            messagebox.showerror("Missing input", "Please select an input folder.")
            return

        if not os.path.isdir(in_path):
            messagebox.showerror("Invalid input", f"Input folder not found:\n{in_path}")
            return

        if not out_path:
            messagebox.showerror("Missing output", "Please choose an output path.")
            return

        if multiple and self.var_use_external_mask.get():
            messagebox.showerror(
                "Unsupported configuration",
                "External mask mode is only available for single experiment processing."
            )
            return

        if self.var_use_external_mask.get():
            mpath = self.var_external_mask_path.get().strip()

            if not mpath:
                messagebox.showerror("Missing external mask", "You enabled external mask, but no mask file was selected.")
                return

            if not os.path.exists(mpath):
                messagebox.showerror("Invalid external mask", f"External mask not found:\n{mpath}")
                return

        self.running = True
        self.set_progress(0, "Starting...")
        self.btn_run.state(["disabled"])

        self.worker = threading.Thread(target=self._run_worker, daemon=True)
        self.worker.start()

    def _run_worker(self):
        """Ejecuta el procesamiento pesado fuera del hilo principal de Tkinter."""
        quality_event = threading.Event()
        quality_result = {"ok": False}

        def quality_cb_from_worker(metrics):
            def _ask():
                try:
                    quality_result["ok"] = self.ask_quality_confirmation(metrics)
                finally:
                    quality_event.set()

            self.after(0, _ask)
            quality_event.wait()
            quality_event.clear()
            return quality_result["ok"]

        confirm_event = threading.Event()
        confirm_result = {"ok": False}

        def confirm_cb_from_worker(mask_3d, lowres_arr, info):
            def _ask():
                try:
                    confirm_result["ok"] = self.ask_mask_confirmation_slices(mask_3d, lowres_arr, info)
                finally:
                    confirm_event.set()

            self.after(0, _ask)
            confirm_event.wait()
            confirm_event.clear()
            return confirm_result["ok"]

        try:
            common_kwargs = dict(
                levels=int(self.var_levels.get()),
                tile_size=int(self.var_tile.get()),
                compression=self.var_compression.get().strip(),
                segmentation_channel=int(self.var_seg_channel.get()),
                segmentation_percentile=float(self.var_seg_percentile.get()),
                min_object_size=int(self.var_min_size.get()),
                opening_radius=int(self.var_opening.get()),
                crop_margin_xy=int(self.var_margin_xy.get()),
                do_mask=bool(self.var_do_mask.get()),
                do_csv=bool(self.var_do_csv.get()),
                do_crops=bool(self.var_do_crops.get()),
            )

            if self.var_multiple_experiments.get():
                ok = proc.run_multiple_experiments_pipeline(
                    input_root_path=self.var_input.get().strip(),
                    output_root_dir=self.var_output.get().strip(),
                    first_quality_cb=quality_cb_from_worker,
                    first_confirm_cb=confirm_cb_from_worker,
                    progress_cb=lambda pct, msg: self.after(0, self.set_progress, pct, msg),
                    log_cb=lambda msg: self.after(0, self.log, msg),
                    external_mask_path=None,
                    **common_kwargs
                )
            else:
                ok = proc.run_pipeline(
                    input_path=self.var_input.get().strip(),
                    output_ome_path=self.var_output.get().strip(),
                    external_mask_path=self.var_external_mask_path.get().strip()
                    if self.var_use_external_mask.get() else None,
                    quality_cb=quality_cb_from_worker,
                    confirm_cb=confirm_cb_from_worker,
                    progress_cb=lambda pct, msg: self.after(0, self.set_progress, pct, msg),
                    log_cb=lambda msg: self.after(0, self.log, msg),
                    **common_kwargs
                )

            self.after(0, self._on_done_ok if ok else self._on_done_cancelled)

        except Exception as e:
            self.after(0, self._on_done_error, e)

    def _on_done_ok(self):
        """Finalización correcta."""
        self.running = False
        self.btn_run.state(["!disabled"])
        self.set_progress(100, "Completed.")
        if self.var_multiple_experiments.get():
            messagebox.showinfo("Done", "All experiments processed successfully.")
        else:
            messagebox.showinfo("Done", "Experiment processed successfully.")

    def _on_done_cancelled(self):
        """Finalización cancelada por el usuario."""
        self.running = False
        self.btn_run.state(["!disabled"])
        self.set_progress(0, "Cancelled.")
        messagebox.showinfo("Cancelled", "Processing cancelled. Adjust parameters and run again.")

    def _on_done_error(self, e: Exception):
        """Finalización con error."""
        self.running = False
        self.btn_run.state(["!disabled"])
        self.set_progress(0, "Error.")
        messagebox.showerror("Error", f"An error occurred:\n\n{e}")


if __name__ == "__main__":
    app = App()
    app.mainloop()