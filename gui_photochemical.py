"""Отдельное окно для фотохимической модели из учебного ноутбука."""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from photochemical_model import (
    MOLECULES, SOLAR_RADIATION_DATA, PhotochemicalModel, PhotochemicalParameters,
)


class PhotochemicalWindow(tk.Toplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.title("Фотохимическая модель ионосферы")
        self.geometry("1200x820")
        self.minsize(1000, 780)
        self.heights = None
        self.profiles = None
        self._create_widgets()
        self._run()

    def _create_widgets(self):
        main = ttk.Frame(self, padding=10)
        main.pack(fill=tk.BOTH, expand=True)
        controls = ttk.Frame(main)
        controls.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 12))
        settings = ttk.LabelFrame(controls, text="Параметры расчёта", padding=10)
        settings.pack(fill=tk.X)
        defaults = PhotochemicalParameters()
        self.defaults = {
            'angle': 45, 'height_min': 0, 'height_max': 399, 'height_step': 1,
            **vars(defaults),
        }
        self.entries = {}
        labels = [
            ('angle', 'Зенитный угол (°):'),
            ('height_min', 'Высота от (км):'),
            ('height_max', 'Высота до (км):'),
            ('height_step', 'Шаг высоты (км):'),
            ('h_m', 'h_m (км):'), ('T', 'Температура (К):'),
            ('alpha', 'α (см³/с):'), ('n_0_N2', 'n₀ N₂ (см⁻³):'),
            ('n_0_O2', 'n₀ O₂ (см⁻³):'), ('n_0_O', 'n₀ O (см⁻³):'),
            ('g', 'g (исходные единицы):'),
        ]
        for row, (name, label) in enumerate(labels):
            ttk.Label(settings, text=label).grid(row=row, column=0, sticky=tk.W, pady=3)
            variable = tk.StringVar(self, value=str(self.defaults[name]))
            self.entries[name] = variable
            ttk.Entry(settings, textvariable=variable, width=13).grid(row=row, column=1, padx=(8, 0), pady=3)

        spectrum = ttk.LabelFrame(controls, text="Солнечное излучение", padding=10)
        spectrum.pack(fill=tk.X, pady=8)
        ttk.Label(spectrum, text="Диапазон λ (как в таблице):").pack(anchor=tk.W)
        self.band_box = ttk.Combobox(
            spectrum, state='readonly', width=28,
            values=[f"{row['id']}: {row['wavelength_range']}" for row in SOLAR_RADIATION_DATA['rows']],
        )
        self.band_box.pack(fill=tk.X, pady=4)
        self.band_box.current(5)
        self.band_box.bind('<<ComboboxSelected>>', self._update_band_info)
        self.band_info = tk.StringVar(self)
        ttk.Label(spectrum, textvariable=self.band_info, justify=tk.LEFT).pack(anchor=tk.W)
        self._update_band_info()

        series = ttk.LabelFrame(controls, text="Показать на графике", padding=8)
        series.pack(fill=tk.X)
        self.visible = {}
        for i, (key, label) in enumerate([('O', 'O'), ('O2', 'O₂'), ('N2', 'N₂'), ('maximum', 'Максимум')]):
            var = tk.BooleanVar(self, value=True)
            self.visible[key] = var
            ttk.Checkbutton(series, text=label, variable=var, command=self._draw).grid(row=0, column=i, padx=3)

        ttk.Button(controls, text="Рассчитать", command=self._run).pack(fill=tk.X, pady=(10, 4))
        ttk.Button(controls, text="Сбросить параметры", command=self._reset).pack(fill=tk.X, pady=4)
        self.export_button = ttk.Button(controls, text="Сохранить данные CSV…", command=self._export, state=tk.DISABLED)
        self.export_button.pack(fill=tk.X, pady=4)
        ttk.Label(controls, text="Один диапазон излучения.\nИтог — максимум O, O₂ и N₂.", wraplength=300).pack(anchor=tk.W, pady=8)

        plot = ttk.Frame(main)
        plot.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.figure = Figure(figsize=(8, 7), constrained_layout=True)
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot)
        toolbar = NavigationToolbar2Tk(self.canvas, plot, pack_toolbar=False)
        toolbar.pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.status = tk.StringVar(self, value="Готово")
        ttk.Label(self, textvariable=self.status, anchor=tk.W, relief=tk.SUNKEN).pack(side=tk.BOTTOM, fill=tk.X)

    def _update_band_info(self, _event=None):
        row = SOLAR_RADIATION_DATA['rows'][self.band_box.current()]
        flux = row['solar_flux']
        self.band_info.set(
            f"Поток: min {flux['min']}, max {flux['max']}\n"
            "В расчёте — среднее min и max."
        )

    def _read_settings(self):
        values = {key: float(var.get().replace(',', '.')) for key, var in self.entries.items()}
        if not all(np.isfinite(value) for value in values.values()):
            raise ValueError("Параметры должны быть конечными числами.")
        if not 0 <= values['angle'] < 90:
            raise ValueError("Зенитный угол должен быть от 0 до 90° (не включая 90°).")
        lo, hi, step = (values[key] for key in ('height_min', 'height_max', 'height_step'))
        if lo < 0 or hi <= lo or step <= 0:
            raise ValueError("Укажите 0 ≤ высота от < высота до и положительный шаг.")
        count = (hi - lo) / step
        if not np.isfinite(count) or count > 99999:
            raise ValueError("Сетка должна содержать не более 100 000 точек. Увеличьте шаг.")
        params = {name: values[name] for name in vars(PhotochemicalParameters())}
        if any(value <= 0 for value in params.values()):
            raise ValueError("Параметры модели должны быть положительными.")
        heights = lo + np.arange(int(np.floor(count)) + 1) * step
        return values['angle'], heights, PhotochemicalParameters(**params)

    def _run(self):
        try:
            angle, heights, parameters = self._read_settings()
            band = self.band_box.current()
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                profiles = PhotochemicalModel(parameters).profiles(heights, angle, band)
            if not all(np.all(np.isfinite(profile)) for profile in profiles.values()):
                raise ValueError("Расчёт дал нечисловые или бесконечные значения.")
        except ZeroDivisionError:
            messagebox.showerror(
                "Ошибка расчёта", "В выбранном диапазоне сечение поглощения равно нулю. "
                "Исходная формула делит на ноль. Выберите другой диапазон.", parent=self,
            )
            return
        except (ValueError, FloatingPointError, OverflowError) as error:
            messagebox.showerror("Ошибка расчёта", str(error), parent=self)
            return
        self.heights, self.profiles = heights, profiles
        wavelength = SOLAR_RADIATION_DATA['rows'][band]['wavelength_range']
        self.plot_title = f"Фотохимическая модель | λ = {wavelength} | χ = {angle:g}°"
        self._draw()
        self.export_button.configure(state=tk.NORMAL)
        self.status.set(f"Рассчитано: {len(heights)} точек, {heights[0]:g}–{heights[-1]:g} км | λ = {wavelength}")

    def _draw(self):
        if self.profiles is None:
            return
        self.ax.clear()
        labels = {'O': 'O', 'O2': 'O₂', 'N2': 'N₂', 'maximum': 'Максимум O, O₂, N₂'}
        for key, color in zip((*MOLECULES, 'maximum'), ('tab:blue', 'tab:orange', 'tab:green', 'black')):
            if self.visible[key].get():
                self.ax.plot(self.profiles[key], self.heights, label=labels[key], color=color,
                             linestyle='--' if key == 'maximum' else '-')
        self.ax.set_xlabel("n (значения модели)")
        self.ax.set_ylabel("Высота, км")
        self.ax.set_title(self.plot_title, fontsize=11)
        self.ax.grid(True, alpha=0.3)
        if self.ax.lines:
            self.ax.legend()
        self.canvas.draw_idle()

    def _reset(self):
        for key, value in self.defaults.items():
            self.entries[key].set(str(value))
        self.band_box.current(5)
        self._update_band_info()
        for var in self.visible.values():
            var.set(True)
        self._run()

    def _export(self):
        if self.profiles is None:
            return
        path = filedialog.asksaveasfilename(
            parent=self, title="Сохранить рассчитанные профили", defaultextension='.csv',
            filetypes=[('CSV', '*.csv')], initialfile='photochemical_profiles.csv',
        )
        if not path:
            return
        try:
            data = np.column_stack([self.heights, *(self.profiles[key] for key in (*MOLECULES, 'maximum'))])
            np.savetxt(path, data, delimiter=',', header='height_km,O,O2,N2,maximum', comments='')
        except OSError as error:
            messagebox.showerror("Ошибка сохранения", str(error), parent=self)
