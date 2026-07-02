import os
import sys
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from PIL import Image, ImageTk

import feature_maps_processor as proc


APP_TITLE = "Crop Feature Maps Builder"
APP_SUBTITLE = "Merge crop tables, compute geometry, and generate feature maps as OME-TIFF."

AUTO_FEATURES = [
    "cell_count",
    "mean_area_xy_px2",
    "median_area_xy_px2",
    "mean_volume_px3",
    "median_volume_px3",
    "mean_size_x_px",
    "mean_size_y_px",
    "mean_size_z_px",
]

AGG_OPTIONS = ["mean", "median", "sum", "min", "max"]


# ============================================================================
# PALETA DE COLORES
# ============================================================================

BG_COLOR = "#F6F1E8"
CARD_BG = "#FFFDF8"
TEXT_COLOR = "#17231A"
MUTED_TEXT = "#667064"
BORDER = "#DDD4C6"

PATHS_COLOR = "#2F6F4E"
PARAMS_COLOR = "#2D6F83"
AUTO_COLOR = "#B7791F"
DYNAMIC_COLOR = "#7A4E8A"

RUN_COLOR = PATHS_COLOR
RUN_COLOR_DARK = "#24583E"


# ============================================================================
# TAMAÑOS DEL PANEL DINÁMICO
# ============================================================================

DYNAMIC_HEIGHT_EMPTY = 42          # Altura cuando no hay columnas escaneadas
DYNAMIC_ROW_HEIGHT = 31            # Altura aproximada por fila de feature
DYNAMIC_HEADER_HEIGHT = 28         # Altura de la fila de cabecera
DYNAMIC_MAX_HEIGHT = 150           # Máximo para no tapar el footer


def asset_path(name: str) -> str:
    """Busca un asset dentro de /assets o junto al archivo .py."""
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    p1 = os.path.join(base, "assets", name)
    return p1 if os.path.exists(p1) else os.path.join(os.path.dirname(os.path.abspath(__file__)), name)


class App(tk.Tk):
    """Ventana principal de la aplicación."""

    def __init__(self):
        super().__init__()

        self.title(APP_TITLE)
        self.geometry("1180x725")
        self.minsize(1060, 750)
        self.configure(bg=BG_COLOR)

        self.worker = None
        self.running = False
        self.icons = {}

        self.dynamic_feature_widgets = {}
        self.dynamic_rows_built = False
        self.detected_dynamic_columns = []

        self._load_icons()

        # Icono de la ventana principal
        if self.icons.get("app"):
            try:
                self.iconphoto(False, self.icons["app"])
            except Exception:
                pass

        self._build_vars()
        self._configure_style()
        self._build_ui()

    # ---------------------------------------------------------------------
    # ASSETS Y ESTILOS
    # ---------------------------------------------------------------------
    def _load_icon(self, filename, size=(22, 22)):
        """Carga un icono PNG desde la carpeta assets."""
        path = asset_path(filename)
        if not os.path.exists(path):
            return None

        img = Image.open(path).convert("RGBA")
        img.thumbnail(size, Image.LANCZOS)
        return ImageTk.PhotoImage(img)

    def _load_icons(self):
        """Carga iconos para cabecera, botones y títulos."""
        self.icons["app"] = self._load_icon("lung.png", (46, 46))

        self.icons["folder"] = self._load_icon("folder.png", (20, 20))
        self.icons["file"] = self._load_icon("tiff.png", (20, 20))
        self.icons["csv"] = self._load_icon("csv.png", (20, 20))
        self.icons["run"] = self._load_icon("run.png", (20, 20))
        self.icons["scan"] = self._load_icon("scan.png", (20, 20))
        self.icons["ome"] = self._load_icon("ome.png", (25, 25))

        self.icons["paths_title"] = self._load_icon("paths.png", (20, 20))
        self.icons["params_title"] = self._load_icon("parameters.png", (20, 20))
        self.icons["auto_title"] = self._load_icon("outputs.png", (20, 20))
        self.icons["dynamic_title"] = self._load_icon("segmentation.png", (20, 20))

    def _configure_style(self):
        """Define el estilo visual general de la GUI."""
        style = ttk.Style(self)

        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure("TFrame", background=BG_COLOR)
        style.configure("Card.TFrame", background=CARD_BG)

        style.configure("TLabel", background=CARD_BG, foreground=TEXT_COLOR, font=("Segoe UI", 9))
        style.configure("Muted.TLabel", background=CARD_BG, foreground=MUTED_TEXT, font=("Segoe UI", 8))
        style.configure("Header.TLabel", background=BG_COLOR, foreground=TEXT_COLOR, font=("Segoe UI", 21, "bold"))
        style.configure("Subtitle.TLabel", background=BG_COLOR, foreground=MUTED_TEXT, font=("Segoe UI", 9))

        style.configure("PathsTitle.TLabel", background=CARD_BG, foreground=PATHS_COLOR, font=("Segoe UI", 11, "bold"))
        style.configure("ParamsTitle.TLabel", background=CARD_BG, foreground=PARAMS_COLOR, font=("Segoe UI", 11, "bold"))
        style.configure("AutoTitle.TLabel", background=CARD_BG, foreground=AUTO_COLOR, font=("Segoe UI", 11, "bold"))
        style.configure("DynamicTitle.TLabel", background=CARD_BG, foreground=DYNAMIC_COLOR, font=("Segoe UI", 11, "bold"))

        style.configure("TEntry", padding=5, relief="flat", fieldbackground="#FFFFFF", font=("Segoe UI", 9))
        style.configure("TSpinbox", padding=3, relief="flat", fieldbackground="#FFFFFF", font=("Segoe UI", 9))
        style.configure("TCombobox", padding=3, relief="flat", fieldbackground="#FFFFFF", font=("Segoe UI", 9))

        style.configure("TCheckbutton", background=CARD_BG, foreground=TEXT_COLOR, font=("Segoe UI", 9))
        style.map("TCheckbutton", background=[("active", CARD_BG)])

        style.configure("Soft.TButton", padding=(9, 5), font=("Segoe UI", 8),
                        background=CARD_BG, foreground=TEXT_COLOR)
        style.map("Soft.TButton", background=[("active", "#F1EADF"), ("disabled", "#EEE7DD")])

        style.configure("Tiny.TButton", padding=(7, 3), font=("Segoe UI", 8),
                        background=CARD_BG, foreground=TEXT_COLOR)
        style.map("Tiny.TButton", background=[("active", "#F1EADF"), ("disabled", "#EEE7DD")])

        style.configure("Run.TButton", padding=(18, 8), font=("Segoe UI", 10, "bold"),
                        background=RUN_COLOR, foreground="white")
        style.map("Run.TButton", background=[("active", RUN_COLOR_DARK), ("disabled", "#98A595")],
                  foreground=[("disabled", "#FFFFFF")])

        style.configure("Horizontal.TProgressbar", troughcolor="#E7DFD3", background=RUN_COLOR,
                        bordercolor="#E7DFD3", lightcolor=RUN_COLOR, darkcolor=RUN_COLOR)

    def _card(self, parent, row, column, title, icon=None, title_style="PathsTitle.TLabel",
              columnspan=1, sticky="nsew", padx=6, pady=5):
        """Crea una tarjeta compacta con cabecera y cuerpo."""
        outer = tk.Frame(parent, bg=CARD_BG, highlightthickness=1, highlightbackground=BORDER, bd=0)
        outer.grid(row=row, column=column, columnspan=columnspan, sticky=sticky, padx=padx, pady=pady)

        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(1, weight=1)

        header = ttk.Frame(outer, style="Card.TFrame")
        header.grid(row=0, column=0, sticky="ew", padx=14, pady=(9, 3))
        header.columnconfigure(1, weight=1)

        if icon:
            ttk.Label(header, image=icon, style="TLabel").grid(row=0, column=0, sticky="w", padx=(0, 7))

        ttk.Label(header, text=title, style=title_style).grid(row=0, column=1, sticky="w")

        body = ttk.Frame(outer, style="Card.TFrame")
        body.grid(row=1, column=0, sticky="nsew", padx=14, pady=(2, 11))

        return body

    def _icon_button(self, parent, text, command, icon_name=None, style="Soft.TButton", width=None):
        """Crea un botón con icono opcional."""
        icon = self.icons.get(icon_name) if icon_name else None
        return ttk.Button(parent, text=text, command=command, image=icon,
                          compound="left", style=style, width=width)

    # ---------------------------------------------------------------------
    # VARIABLES
    # ---------------------------------------------------------------------
    def _build_vars(self):
        """Crea las variables asociadas a los controles."""
        self.var_input_folder = tk.StringVar()
        self.var_output_folder = tk.StringVar()

        self.var_lowres_image = tk.StringVar()
        self.var_objects_csv = tk.StringVar()
        self.var_binary_mask = tk.StringVar()

        self.var_downsample = tk.IntVar(value=8)
        self.var_margin = tk.IntVar(value=5)

        self.var_p_low = tk.DoubleVar(value=1.0)
        self.var_p_high = tk.DoubleVar(value=99.0)

        self.var_status = tk.StringVar(value="Ready.")
        self.var_progress = tk.DoubleVar(value=0.0)

        self.auto_feature_vars = {feat: tk.BooleanVar(value=False) for feat in AUTO_FEATURES}

    # ---------------------------------------------------------------------
    # INTERFAZ
    # ---------------------------------------------------------------------
    def _build_ui(self):
        """Construye toda la interfaz principal."""
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        header = ttk.Frame(self, style="TFrame", padding=(20, 10, 20, 4))
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(1, weight=1)

        if self.icons.get("app"):
            ttk.Label(header, image=self.icons["app"], background=BG_COLOR).grid(
                row=0, column=0, rowspan=2, sticky="w", padx=(0, 14))

        ttk.Label(header, text=APP_TITLE, style="Header.TLabel").grid(row=0, column=1, sticky="w")
        ttk.Label(header, text=APP_SUBTITLE, style="Subtitle.TLabel").grid(row=1, column=1, sticky="w", pady=(1, 0))

        body = ttk.Frame(self, style="TFrame", padding=(16, 2, 16, 4))
        body.grid(row=1, column=0, sticky="nsew")
        body.columnconfigure((0, 1), weight=1)

        body.rowconfigure(0, weight=0)
        body.rowconfigure(1, weight=0)
        body.rowconfigure(2, weight=0)

        self._build_paths_panel(body)
        self._build_parameters_panel(body)
        self._build_auto_features_panel(body)
        self._build_dynamic_features_panel(body)
        self._build_footer()

    def _build_paths_panel(self, parent):
        """Panel de rutas en dos columnas."""
        paths = self._card(parent, 0, 0, "PATHS", icon=self.icons.get("paths_title"),
                           title_style="PathsTitle.TLabel", columnspan=2, pady=(4, 5))
        paths.columnconfigure((0, 1), weight=1)

        left = ttk.Frame(paths, style="Card.TFrame")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        left.columnconfigure(1, weight=1)

        right = ttk.Frame(paths, style="Card.TFrame")
        right.grid(row=0, column=1, sticky="nsew", padx=(12, 0))
        right.columnconfigure(1, weight=1)

        self._path_row(left, 0, "Input folder", self.var_input_folder,
                       lambda: self.browse_folder(self.var_input_folder, "Select folder containing crop tables"),
                       folder=True)

        self._path_row(left, 1, "Output folder", self.var_output_folder,
                       lambda: self.browse_folder(self.var_output_folder, "Select output folder"),
                       folder=True)

        self._path_row(right, 0, "Low-res image OME-TIFF", self.var_lowres_image,
                       lambda: self.browse_file(self.var_lowres_image,
                                                [("OME-TIFF", "*.ome.tiff *.tif *.tiff"), ("All files", "*.*")]),
                       icon_override="ome")

        self._path_row(right, 1, "Objects CSV", self.var_objects_csv,
                       lambda: self.browse_file(self.var_objects_csv,
                                                [("CSV", "*.csv"), ("All files", "*.*")]), icon_override="csv")

        self._path_row(right, 2, "Binary mask TIFF", self.var_binary_mask,
                       lambda: self.browse_file(self.var_binary_mask,
                                                [("TIFF", "*.tif *.tiff"), ("All files", "*.*")]))

    def _path_row(self, parent, row, label, variable, command, folder=False, icon_override=None):
        """Crea una fila de ruta compacta."""
        pady = (5, 0) if row else 0

        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=pady)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", padx=(0, 6), pady=pady)

        if icon_override:
            icon = icon_override
        else:
            icon = "folder" if folder else "file"

        self._icon_button(parent, "", command, icon, style="Tiny.TButton", width=4).grid(
            row=row, column=2, sticky="ew", pady=pady)

    def _build_parameters_panel(self, parent):
        """Panel de parámetros."""
        params = self._card(parent, 1, 0, "PARAMETERS", icon=self.icons.get("params_title"),
                            title_style="ParamsTitle.TLabel", pady=(5, 5))
        params.columnconfigure(1, weight=1)

        self._row_spin(params, 0, "Downsample factor", self.var_downsample, 1, 128, 1)
        self._row_spin(params, 1, "Crop margin (px)", self.var_margin, 0, 500, 1)

        ttk.Separator(params).grid(row=2, column=0, columnspan=2, sticky="ew", pady=6)

        self._row_spin(params, 3, "Robust low percentile", self.var_p_low, 0.0, 50.0, 0.1)
        self._row_spin(params, 4, "Robust high percentile", self.var_p_high, 50.0, 100.0, 0.1)

    def _build_auto_features_panel(self, parent):
        """Panel de features automáticas."""
        auto = self._card(parent, 1, 1, "AUTOMATIC GEOMETRY FEATURES",
                          icon=self.icons.get("auto_title"), title_style="AutoTitle.TLabel", pady=(5, 5))
        auto.columnconfigure((0, 1), weight=1)

        ttk.Label(auto, text="Computed from local bounding-box columns.", style="Muted.TLabel").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))

        for i, feat in enumerate(AUTO_FEATURES):
            r = i // 2 + 1
            c = i % 2
            ttk.Checkbutton(auto, text=feat, variable=self.auto_feature_vars[feat]).grid(
                row=r, column=c, sticky="w", padx=(0, 12), pady=2)

    def _build_dynamic_features_panel(self, parent):
        """Panel dinámico con altura ajustable según las columnas detectadas."""
        dynamic = self._card(parent, 2, 0, "DYNAMIC EXCEL FEATURES",
                             icon=self.icons.get("dynamic_title"),
                             title_style="DynamicTitle.TLabel",
                             columnspan=2,
                             pady=(5, 2))
        dynamic.columnconfigure(0, weight=1)
        dynamic.rowconfigure(3, weight=0)

        top = ttk.Frame(dynamic, style="Card.TFrame")
        top.grid(row=0, column=0, sticky="ew", pady=(0, 5))
        top.columnconfigure(0, weight=1)

        ttk.Label(top, text="Scan the input folder to detect common numeric columns.",
                  style="Muted.TLabel").grid(row=0, column=0, sticky="w")

        self._icon_button(top, "Scan", self.scan_columns, "scan", style="Soft.TButton").grid(
            row=0, column=1, padx=(8, 6))
        ttk.Button(top, text="All", command=self.select_all_dynamic_features,
                   style="Soft.TButton").grid(row=0, column=2, padx=(0, 6))
        ttk.Button(top, text="Clear", command=self.clear_all_dynamic_features,
                   style="Soft.TButton").grid(row=0, column=3)

        self.lbl_dynamic_info = ttk.Label(dynamic, text="No columns scanned yet.", style="Muted.TLabel")
        self.lbl_dynamic_info.grid(row=1, column=0, sticky="w", pady=(0, 5))

        container = ttk.Frame(dynamic, style="Card.TFrame")
        container.grid(row=3, column=0, sticky="ew")
        container.columnconfigure(0, weight=1)

        self.dynamic_canvas = tk.Canvas(container, bg=CARD_BG, highlightthickness=0,
                                        height=DYNAMIC_HEIGHT_EMPTY)
        self.dynamic_canvas.grid(row=0, column=0, sticky="ew")

        self.dynamic_scrollbar = ttk.Scrollbar(container, orient="vertical", command=self.dynamic_canvas.yview)
        self.dynamic_scrollbar.grid(row=0, column=1, sticky="ns")
        self.dynamic_scrollbar.grid_remove()
        self.dynamic_canvas.configure(yscrollcommand=self.dynamic_scrollbar.set)

        self.dynamic_inner = ttk.Frame(self.dynamic_canvas, style="Card.TFrame")
        self.dynamic_window = self.dynamic_canvas.create_window((0, 0), window=self.dynamic_inner, anchor="nw")

        self.dynamic_inner.bind("<Configure>", self._on_dynamic_frame_configure)
        self.dynamic_canvas.bind("<Configure>", self._on_dynamic_canvas_configure)

        self.dynamic_canvas.bind("<Enter>", lambda e: self.dynamic_canvas.bind_all("<MouseWheel>", self._on_dynamic_mousewheel))
        self.dynamic_canvas.bind("<Leave>", lambda e: self.dynamic_canvas.unbind_all("<MouseWheel>"))

    def _build_footer(self):
        """Franja inferior con Run, progreso y estado."""
        footer = ttk.Frame(self, style="TFrame", padding=(20, 6, 20, 12))
        footer.grid(row=2, column=0, sticky="ew")
        footer.columnconfigure(1, weight=1)

        self.btn_run = self._icon_button(footer, "Run", self.on_run, "run", style="Run.TButton")
        self.btn_run.grid(row=0, column=0, sticky="w", padx=(0, 14))

        self.progressbar = ttk.Progressbar(footer, variable=self.var_progress, maximum=100,
                                           style="Horizontal.TProgressbar")
        self.progressbar.grid(row=0, column=1, sticky="ew", padx=(0, 14))

        ttk.Label(footer, textvariable=self.var_status, background=BG_COLOR,
                  foreground=MUTED_TEXT, font=("Segoe UI", 8)).grid(row=0, column=2, sticky="e")

        ttk.Label(footer, text=f"  {APP_TITLE} ", background=BG_COLOR,
                  foreground=MUTED_TEXT, font=("Segoe UI", 7)).grid(row=1, column=2, sticky="e", pady=(4, 0))

    def _row_spin(self, parent, r, label, var, from_, to, increment):
        """Crea una fila compacta con etiqueta y Spinbox."""
        pady = (5, 0) if r else 0

        ttk.Label(parent, text=label).grid(row=r, column=0, sticky="w", pady=pady)

        sp = ttk.Spinbox(parent, textvariable=var, from_=from_, to=to, increment=increment)
        sp.grid(row=r, column=1, sticky="ew", pady=pady)

        return sp

    # ---------------------------------------------------------------------
    # EVENTOS Y UTILIDADES
    # ---------------------------------------------------------------------
    def _on_dynamic_frame_configure(self, event):
        """Actualiza el área scrollable de features dinámicas."""
        self.dynamic_canvas.configure(scrollregion=self.dynamic_canvas.bbox("all"))

    def _on_dynamic_canvas_configure(self, event):
        """Ajusta el ancho interno del panel dinámico."""
        self.dynamic_canvas.itemconfigure(self.dynamic_window, width=event.width)

    def _on_dynamic_mousewheel(self, event):
        """Permite hacer scroll con la rueda dentro del panel dinámico."""
        self.dynamic_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _set_dynamic_canvas_height(self, n_columns: int):
        """Ajusta la altura del panel dinámico y muestra el scroll solo cuando es necesario."""
        if n_columns <= 0:
            height = DYNAMIC_HEIGHT_EMPTY
            needs_scroll = False
        else:
            wanted = DYNAMIC_HEADER_HEIGHT + n_columns * DYNAMIC_ROW_HEIGHT
            height = min(wanted, DYNAMIC_MAX_HEIGHT)
            needs_scroll = wanted > DYNAMIC_MAX_HEIGHT

        self.dynamic_canvas.configure(height=height)

        # La barra de scroll solo aparece cuando hay más filas de las visibles.
        if needs_scroll:
            self.dynamic_scrollbar.grid()
        else:
            self.dynamic_scrollbar.grid_remove()

        self.update_idletasks()
        self.dynamic_canvas.configure(scrollregion=self.dynamic_canvas.bbox("all"))
        self.dynamic_canvas.yview_moveto(0)

    def browse_folder(self, var, title):
        """Selecciona una carpeta."""
        folder = filedialog.askdirectory(title=title)
        if folder:
            var.set(folder)

    def browse_file(self, var, filetypes):
        """Selecciona un archivo."""
        path = filedialog.askopenfilename(title="Select file", filetypes=filetypes)
        if path:
            var.set(path)

    def log(self, msg: str):
        """Log silencioso: se mantiene para que el pipeline pueda llamar a log_cb."""
        pass

    def set_progress(self, pct: float, msg: str):
        """Actualiza barra de progreso y estado."""
        self.var_progress.set(float(pct))
        self.var_status.set(msg)
        self.update_idletasks()

    # ---------------------------------------------------------------------
    # FEATURES DINÁMICAS
    # ---------------------------------------------------------------------
    def clear_dynamic_feature_rows(self):
        """Elimina las filas dinámicas actuales."""
        for child in self.dynamic_inner.winfo_children():
            child.destroy()

        self.dynamic_feature_widgets = {}
        self.dynamic_rows_built = False
        self.dynamic_canvas.yview_moveto(0)

    def populate_dynamic_feature_rows(self, columns: list[str]):
        """Crea filas para seleccionar columnas dinámicas."""
        self.clear_dynamic_feature_rows()

        if not columns:
            self._set_dynamic_canvas_height(0)
            self.lbl_dynamic_info.config(text="No common numeric columns were found.")
            return

        self.lbl_dynamic_info.config(
            text=f"Detected {len(columns)} common numeric column(s). Select the ones you want to use."
        )

        header = ttk.Frame(self.dynamic_inner, style="Card.TFrame")
        header.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        header.columnconfigure(1, weight=1)
        header.columnconfigure(3, weight=1)

        ttk.Label(header, text="Use", width=6).grid(row=0, column=0, sticky="w")
        ttk.Label(header, text="Column").grid(row=0, column=1, sticky="w", padx=(6, 6))
        ttk.Label(header, text="Aggregation", width=12).grid(row=0, column=2, sticky="w", padx=(6, 6))
        ttk.Label(header, text="Output name").grid(row=0, column=3, sticky="w", padx=(6, 6))

        for i, col_name in enumerate(columns, start=1):
            enabled_var = tk.BooleanVar(value=False)
            agg_var = tk.StringVar(value="mean")
            output_name_var = tk.StringVar(value=self._build_output_name_preview(col_name, "mean"))

            row = ttk.Frame(self.dynamic_inner, style="Card.TFrame")
            row.grid(row=i, column=0, sticky="ew", pady=1)
            row.columnconfigure(1, weight=1)
            row.columnconfigure(3, weight=1)

            ttk.Checkbutton(row, variable=enabled_var).grid(row=0, column=0, sticky="w")
            ttk.Label(row, text=col_name).grid(row=0, column=1, sticky="w", padx=(6, 6))

            cmb = ttk.Combobox(row, textvariable=agg_var, values=AGG_OPTIONS, state="readonly", width=10)
            cmb.grid(row=0, column=2, sticky="w", padx=(6, 6))

            ttk.Entry(row, textvariable=output_name_var).grid(row=0, column=3, sticky="ew", padx=(6, 6))

            def _make_trace(source_column, agg_var_ref, output_name_var_ref):
                def _callback(*_):
                    current_name = output_name_var_ref.get().strip()
                    should_replace = not current_name or any(current_name.startswith(f"{a}_") for a in AGG_OPTIONS)

                    if should_replace:
                        output_name_var_ref.set(self._build_output_name_preview(source_column, agg_var_ref.get()))

                return _callback

            agg_var.trace_add("write", _make_trace(col_name, agg_var, output_name_var))

            self.dynamic_feature_widgets[col_name] = {
                "enabled_var": enabled_var,
                "agg_var": agg_var,
                "output_name_var": output_name_var,
            }

        self.dynamic_rows_built = True
        self.update_idletasks()
        self.dynamic_canvas.configure(scrollregion=self.dynamic_canvas.bbox("all"))
        self._set_dynamic_canvas_height(len(columns))
        self.dynamic_canvas.yview_moveto(0)

    def _build_output_name_preview(self, source_column: str, agg: str) -> str:
        """Construye el nombre por defecto de una feature dinámica."""
        return f"{agg}_{proc.sanitize_feature_name(source_column)}"

    def scan_columns(self):
        """Escanea la carpeta de entrada y detecta columnas numéricas comunes."""
        input_folder = self.var_input_folder.get().strip()

        if not input_folder or not os.path.isdir(input_folder):
            messagebox.showerror("Invalid input", "Please select a valid input folder first.")
            return

        try:
            self.set_progress(5, "Scanning columns...")

            columns = proc.discover_common_numeric_feature_columns(input_folder=input_folder, log_cb=self.log)

            self.detected_dynamic_columns = list(columns)
            self.populate_dynamic_feature_rows(columns)

            self.set_progress(0, "Scan completed." if columns else "No columns found.")

        except Exception as e:
            self.set_progress(0, "Scan error.")
            messagebox.showerror("Scan error", f"Could not scan input columns:\n\n{e}")

    def select_all_dynamic_features(self):
        """Marca todas las features dinámicas."""
        for widgets in self.dynamic_feature_widgets.values():
            widgets["enabled_var"].set(True)

    def clear_all_dynamic_features(self):
        """Desmarca todas las features dinámicas."""
        for widgets in self.dynamic_feature_widgets.values():
            widgets["enabled_var"].set(False)

    def get_selected_auto_features(self) -> list[str]:
        """Recoge las features automáticas seleccionadas."""
        return [feat for feat, var in self.auto_feature_vars.items() if var.get()]

    def get_selected_excel_features(self) -> list[dict]:
        """Recoge las features dinámicas seleccionadas."""
        selected = []

        for source_column, widgets in self.dynamic_feature_widgets.items():
            if not widgets["enabled_var"].get():
                continue

            agg = widgets["agg_var"].get().strip()
            output_name = widgets["output_name_var"].get().strip() or self._build_output_name_preview(source_column, agg)

            selected.append({
                "source_column": source_column,
                "agg": agg,
                "output_name": output_name,
            })

        return selected

    # ---------------------------------------------------------------------
    # VALIDACIÓN Y EJECUCIÓN
    # ---------------------------------------------------------------------
    def validate_user_inputs(self):
        """Valida rutas, percentiles y selección de features."""
        input_folder = self.var_input_folder.get().strip()
        output_folder = self.var_output_folder.get().strip()
        lowres_image = self.var_lowres_image.get().strip()
        objects_csv = self.var_objects_csv.get().strip()
        binary_mask = self.var_binary_mask.get().strip()

        if not input_folder or not os.path.isdir(input_folder):
            raise ValueError("Please select a valid input folder containing crop tables.")

        if not output_folder:
            raise ValueError("Please select an output folder.")

        if not lowres_image or not os.path.exists(lowres_image):
            raise ValueError("Please select a valid low-resolution image.")

        if not objects_csv or not os.path.exists(objects_csv):
            raise ValueError("Please select a valid objects CSV file.")

        if not binary_mask or not os.path.exists(binary_mask):
            raise ValueError("Please select a valid binary mask TIFF file.")

        p_low = float(self.var_p_low.get())
        p_high = float(self.var_p_high.get())

        if not (0 <= p_low < p_high <= 100):
            raise ValueError("Robust percentiles must satisfy: 0 <= low < high <= 100.")

        auto_features = self.get_selected_auto_features()
        excel_features = self.get_selected_excel_features()

        if not auto_features and not excel_features:
            raise ValueError("Please select at least one feature.")

        output_names = [f["output_name"] for f in excel_features]
        if len(output_names) != len(set(output_names)):
            raise ValueError("Dynamic feature output names must be unique.")

        all_output_names = list(auto_features) + output_names
        if len(all_output_names) != len(set(all_output_names)):
            raise ValueError("Feature names must be unique across automatic and dynamic features.")

        return {
            "input_folder": input_folder,
            "output_folder": output_folder,
            "lowres_image": lowres_image,
            "objects_csv": objects_csv,
            "binary_mask": binary_mask,
            "auto_features": auto_features,
            "excel_features": excel_features,
        }

    def on_run(self):
        """Valida y lanza el pipeline en un hilo secundario."""
        if self.running:
            messagebox.showinfo("Already running", "A process is already running.")
            return

        try:
            config = self.validate_user_inputs()
        except Exception as e:
            messagebox.showerror("Invalid input", str(e))
            return

        if not self.dynamic_rows_built:
            answer = messagebox.askyesno(
                "Columns not scanned",
                "Dynamic columns have not been scanned yet.\n\nDo you want to continue anyway?"
            )
            if not answer:
                return

        self.running = True
        self.btn_run.state(["disabled"])
        self.set_progress(0, "Starting...")

        self.worker = threading.Thread(target=self._run_worker, daemon=True)
        self.worker.start()

    def _run_worker(self):
        """Ejecuta el pipeline sin bloquear la interfaz."""
        try:
            config = self.validate_user_inputs()

            output_folder = config["output_folder"]
            os.makedirs(output_folder, exist_ok=True)

            output_table_file = os.path.join(output_folder, "merged_table.csv")
            output_feature_ome_tiff = os.path.join(output_folder, "lowres_plus_features.ome.tiff")
            output_feature_summary_csv = os.path.join(output_folder, "feature_summary_by_crop.csv")
            output_run_metadata_json = os.path.join(output_folder, "run_metadata.json")

            ok = proc.run_pipeline(
                input_folder=config["input_folder"],
                output_table_file=output_table_file,
                lowres_image_path=config["lowres_image"],
                objects_csv_path=config["objects_csv"],
                binary_mask_path=config["binary_mask"],
                output_feature_ome_tiff=output_feature_ome_tiff,
                output_feature_summary_csv=output_feature_summary_csv,
                auto_features=config["auto_features"],
                excel_features=config["excel_features"],
                output_run_metadata_json=output_run_metadata_json,
                detected_dynamic_columns=self.detected_dynamic_columns,
                downsample_factor=int(self.var_downsample.get()),
                crop_margin=int(self.var_margin.get()),
                add_global_coordinates=True,
                generate_feature_ome=True,
                use_robust_normalization=True,
                robust_low_percentile=float(self.var_p_low.get()),
                robust_high_percentile=float(self.var_p_high.get()),
                progress_cb=lambda pct, msg: self.after(0, self.set_progress, pct, msg),
                log_cb=lambda msg: self.after(0, self.log, msg),
            )

            if ok:
                self.after(0, self._on_done_ok, output_folder)

        except Exception as e:
            self.after(0, self._on_done_error, e)

    def _on_done_ok(self, output_folder: str):
        """Finalización correcta."""
        self.running = False
        self.btn_run.state(["!disabled"])
        self.set_progress(100, "Completed.")

        messagebox.showinfo(
            "Done",
            f"Processing completed successfully.\n\nFiles were saved in:\n{output_folder}"
        )

    def _on_done_error(self, e: Exception):
        """Finalización con error."""
        self.running = False
        self.btn_run.state(["!disabled"])
        self.set_progress(0, "Error.")

        messagebox.showerror("Error", f"An error occurred:\n\n{e}")


if __name__ == "__main__":
    app = App()
    app.mainloop()