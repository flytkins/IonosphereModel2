"""Окно модели ионосферы IRI."""

import io
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageTk

import PyIRI
from PyIRI import main_library as _iri_ml

from gui_utils import (
    ARTICLE_CONTOUR_FONTSIZE,
    ARTICLE_LABEL_FONTSIZE,
    ARTICLE_LEGEND_FONTSIZE,
    ARTICLE_TITLE_FONTSIZE,
    apply_article_axis_style,
    apply_article_colorbar_style,
)


class IRIWindow(tk.Toplevel):
    """Окно модели ионосферы IRI."""

    def __init__(self, parent):
        super().__init__(parent)
        self.title("Ионосфера IRI")
        self.geometry("1200x780")

        # Сохранённые данные для последующего использования (ray tracing и т.п.)
        self.Ne_2D = None        # shape (n_alt, n_lon)
        self.alt_km = None       # shape (n_alt,)
        self.lon_deg = None      # shape (n_lon,)  — смещение в градусах от центра
        self.km_per_deg = None   # коэффициент перевода градусов → км

        self._create_widgets()

    def _create_widgets(self):
        main = ttk.Frame(self, padding="5")
        main.pack(fill=tk.BOTH, expand=True)

        # === Левая панель ===
        control = ttk.Frame(main, width=270)
        control.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        control.pack_propagate(False)

        # --- Время ---
        time_frame = ttk.LabelFrame(control, text="Дата и время (UTC)", padding="10")
        time_frame.pack(fill=tk.X, pady=5)

        self.time_entries = {}
        for i, (key, label, default, width) in enumerate([
            ('year',   'Год:',    2016, 6),
            ('month',  'Месяц:',  6,    4),
            ('day',    'День:',   21,   4),
            ('hour',   'Час:',    12,   4),
            ('minute', 'Минута:', 0,    4),
        ]):
            ttk.Label(time_frame, text=label).grid(row=i, column=0, sticky=tk.W, pady=2)
            var = tk.StringVar(value=str(default))
            ttk.Entry(time_frame, textvariable=var, width=width).grid(row=i, column=1, sticky=tk.W, pady=2)
            self.time_entries[key] = var

        # --- Место ---
        loc_frame = ttk.LabelFrame(control, text="Местоположение (центр)", padding="10")
        loc_frame.pack(fill=tk.X, pady=5)

        self.loc_entries = {}
        for i, (key, label, default) in enumerate([
            ('lat', 'Широта (°N):', 55.7),
            ('lon', 'Долгота (°E):', 37.6),
        ]):
            ttk.Label(loc_frame, text=label).grid(row=i, column=0, sticky=tk.W, pady=2)
            var = tk.StringVar(value=str(default))
            ttk.Entry(loc_frame, textvariable=var, width=10).grid(row=i, column=1, sticky=tk.W, pady=2)
            self.loc_entries[key] = var

        # --- Сетка ---
        grid_frame = ttk.LabelFrame(control, text="Сетка", padding="10")
        grid_frame.pack(fill=tk.X, pady=5)

        self.grid_entries = {}
        for i, (key, label, default) in enumerate([
            ('lon_range', 'Диапазон (±°):', 10.0),
            ('lon_step',  'Шаг по долготе (°):', 1.0),
            ('alt_min',   'Высота от (км):', 80),
            ('alt_max',   'Высота до (км):', 700),
            ('alt_step',  'Шаг по высоте (км):', 10),
        ]):
            ttk.Label(grid_frame, text=label).grid(row=i, column=0, sticky=tk.W, pady=2)
            var = tk.StringVar(value=str(default))
            ttk.Entry(grid_frame, textvariable=var, width=8).grid(row=i, column=1, sticky=tk.W, pady=2)
            self.grid_entries[key] = var

        # --- Индекс солнечной активности ---
        sol_frame = ttk.LabelFrame(control, text="Солнечная активность", padding="10")
        sol_frame.pack(fill=tk.X, pady=5)

        ttk.Label(sol_frame, text="F10.7:").grid(row=0, column=0, sticky=tk.W)
        self.f107_var = tk.StringVar(value="150")
        ttk.Entry(sol_frame, textvariable=self.f107_var, width=8).grid(row=0, column=1, sticky=tk.W)

        # --- Кнопка ---
        ttk.Button(control, text="Рассчитать", command=self._run).pack(fill=tk.X, pady=10)

        # --- Результаты F2 в центральной точке ---
        result_frame = ttk.LabelFrame(control, text="Результаты F2 (центр)", padding="10")
        result_frame.pack(fill=tk.X, pady=5)

        self.result_vars = {}
        for i, (key, label) in enumerate([
            ('NmF2', 'NmF2 (м⁻³):'),
            ('hmF2', 'hmF2 (км):'),
            ('foF2', 'foF2 (МГц):'),
            ('H',    'H оценка (км):'),
            ('scale', '1° = (км):'),
        ]):
            ttk.Label(result_frame, text=label).grid(row=i, column=0, sticky=tk.W, pady=2)
            var = tk.StringVar(value="—")
            ttk.Label(result_frame, textvariable=var, width=14, anchor=tk.W).grid(row=i, column=1, sticky=tk.W, pady=2)
            self.result_vars[key] = var

        ttk.Separator(result_frame).grid(row=5, column=0, columnspan=2, sticky=tk.EW, pady=6)

        self.layerparams_var = tk.StringVar(value="")
        ttk.Label(result_frame, text="LayerParams:").grid(row=6, column=0, sticky=tk.W)
        ttk.Label(result_frame, textvariable=self.layerparams_var, wraplength=210,
                  foreground="#005500").grid(row=7, column=0, columnspan=2, sticky=tk.W)

        # === Правая панель — график ===
        plot_frame = ttk.LabelFrame(main, text="2D модель Ne", padding="5")
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.img_label = ttk.Label(plot_frame)
        self.img_label.pack(fill=tk.BOTH, expand=True)

        # Строка статуса
        self.status_var = tk.StringVar(value="Введите параметры и нажмите «Рассчитать»")
        ttk.Label(self, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W).pack(
            side=tk.BOTTOM, fill=tk.X
        )

    def _run(self):
        try:
            year   = int(self.time_entries['year'].get())
            month  = int(self.time_entries['month'].get())
            day    = int(self.time_entries['day'].get())
            hour   = int(self.time_entries['hour'].get())
            minute = int(self.time_entries['minute'].get())
            lat       = float(self.loc_entries['lat'].get())
            lon_ctr   = float(self.loc_entries['lon'].get())
            lon_range = float(self.grid_entries['lon_range'].get())
            lon_step  = float(self.grid_entries['lon_step'].get())
            alt_min   = float(self.grid_entries['alt_min'].get())
            alt_max   = float(self.grid_entries['alt_max'].get())
            alt_step  = float(self.grid_entries['alt_step'].get())
            f107      = float(self.f107_var.get())
        except ValueError as e:
            messagebox.showerror("Ошибка ввода", str(e), parent=self)
            return

        self.status_var.set("Расчёт IRI...")
        self.update_idletasks()

        aalt = np.arange(alt_min, alt_max, alt_step)
        aUT  = np.array([hour + minute / 60.0])

        # Сетка долгот: смещения от центра
        d_lons = np.arange(-lon_range, lon_range + lon_step * 0.5, lon_step)
        alon = lon_ctr + d_lons
        alat = np.full_like(alon, lat)

        try:
            *_, edp = _iri_ml.IRI_density_1day(
                year, month, day,
                aUT, alon, alat,
                aalt, f107,
                PyIRI.coeff_dir,
            )
        except Exception as e:
            messagebox.showerror("Ошибка IRI", str(e), parent=self)
            self.status_var.set("Ошибка")
            return

        # edp: (n_times=1, n_alt, n_lon)
        Ne_2D = edp[0, :, :]          # (n_alt, n_lon)
        Ne_2D = np.where(Ne_2D > 0, Ne_2D, np.nan)

        # Коэффициент перевода: 1° долготы → км (по широте)
        km_per_deg = 111.32 * np.cos(np.radians(lat))

        self.Ne_2D     = Ne_2D
        self.alt_km    = aalt
        self.lon_deg   = d_lons
        self.km_per_deg = km_per_deg

        # Параметры F2 в центральной точке
        ctr_idx = len(d_lons) // 2
        Ne_ctr = Ne_2D[:, ctr_idx]
        valid = ~np.isnan(Ne_ctr)
        if valid.any():
            idx  = np.nanargmax(Ne_ctr)
            NmF2 = Ne_ctr[idx]
            hmF2 = float(aalt[idx])
            foF2 = 9e-6 * np.sqrt(NmF2)
            thr  = NmF2 / np.e
            above = aalt[Ne_ctr >= thr]
            H_est = float((above[-1] - above[0]) / 2) if len(above) >= 2 else 100.0

            self.result_vars['NmF2'].set(f"{NmF2:.2e}")
            self.result_vars['hmF2'].set(f"{hmF2:.1f}")
            self.result_vars['foF2'].set(f"{foF2:.2f}")
            self.result_vars['H'].set(f"{H_est:.1f}")
            self.result_vars['scale'].set(f"{km_per_deg:.1f}")
            self.layerparams_var.set(f"hm={hmF2:.1f}, H={H_est:.1f},\nNm={NmF2:.2e}")

            self.status_var.set(
                f"Готово: NmF2={NmF2:.2e} м⁻³, hmF2={hmF2:.1f} км, "
                f"foF2={foF2:.2f} МГц  |  1°={km_per_deg:.1f} км"
            )
        else:
            self.status_var.set("Готово (нет валидных данных в центральной точке)")

        self._draw_plot(Ne_2D, aalt, d_lons, lat, lon_ctr, year, month, day, hour, minute)

    def _draw_plot(self, Ne_2D, aalt, d_lons, lat, lon_ctr, year, month, day, hour, minute):  # noqa: ARG002
        fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)

        vmin = np.nanmin(Ne_2D)
        vmax = np.nanmax(Ne_2D)
        levels = np.linspace(vmin, vmax, 15)

        cf = ax.contourf(d_lons, aalt, Ne_2D, levels=levels, cmap='plasma', alpha=0.85, extend='both')
        CS = ax.contour(d_lons, aalt, Ne_2D, levels=levels, colors='black', linewidths=0.4, alpha=0.5)
        ax.clabel(CS, inline=True, fontsize=ARTICLE_CONTOUR_FONTSIZE, fmt='%.1e')

        ax.axvline(0, color='white', linestyle='--', linewidth=1, alpha=0.6, label=f'Центр ({lon_ctr:.1f}°E)')

        ax.set_xlabel("Долгота относительно центра, °", fontsize=ARTICLE_LABEL_FONTSIZE)
        ax.set_ylabel("Высота, км", fontsize=ARTICLE_LABEL_FONTSIZE)
        ax.set_title(
            f"IRI Ne  |  {day:02d}.{month:02d}.{year}  {hour:02d}:00 UTC  "
            f"|  {lat:.1f}°N, {lon_ctr:.1f}°E ± {d_lons[-1]:.0f}°",
            fontsize=ARTICLE_TITLE_FONTSIZE
        )
        ax.set_xlim(d_lons[0], d_lons[-1])
        ax.set_ylim(aalt[0], aalt[-1])
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=ARTICLE_LEGEND_FONTSIZE)
        apply_article_axis_style(ax)

        cbar = plt.colorbar(cf, ax=ax, label='Ne [м⁻³]', shrink=0.9)
        apply_article_colorbar_style(cbar)

        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=100)
        buf.seek(0)
        plt.close(fig)

        img = Image.open(buf)
        self.tk_img = ImageTk.PhotoImage(img)
        self.img_label.configure(image=self.tk_img)
