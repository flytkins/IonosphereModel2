"""Диалоговые окна GUI ионосферы: смешивание, неоднородности, сетка."""

import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
import numpy as np

from config import GridConfig
from ionosphere_layer import IonosphereLayer, LayerParams
from ionosphere_composer import IonosphereComposer, HorizontalBlendRule
from gui_utils import (
    ARTICLE_LABEL_FONTSIZE,
    ARTICLE_LEGEND_FONTSIZE,
    ARTICLE_TITLE_FONTSIZE,
    apply_article_axis_style,
    apply_article_colorbar_style,
    compute_levels,
    fixed_contour_levels,
)


# ============================================================
# Диалог смешивания моделей
# ============================================================

class BlendDialog(tk.Toplevel):
    """Диалоговое окно для настройки смешивания двух моделей."""

    def __init__(self, parent, current_settings: dict = None,
                 profile_model="parabolic", solar_zenith_deg=0.0):
        super().__init__(parent)
        self.title("Смешивание моделей ионосферы")
        self.geometry("500x650")
        self.resizable(False, False)

        self.result = None
        self.settings = current_settings or {}
        self.profile_model = profile_model
        self.solar_zenith_deg = solar_zenith_deg

        self._create_widgets()
        self._load_settings()

        self.transient(parent)
        self.grab_set()

    def _create_widgets(self):
        main = ttk.Frame(self, padding="10")
        main.pack(fill=tk.BOTH, expand=True)

        # === Включение смешивания ===
        self.enabled_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            main, text="Включить смешивание",
            variable=self.enabled_var,
            command=self._on_toggle
        ).pack(anchor=tk.W, pady=5)

        # === Режим смешивания ===
        mode_frame = ttk.LabelFrame(main, text="Режим", padding="5")
        mode_frame.pack(fill=tk.X, pady=5)

        self.mode_var = tk.StringVar(value="left_right")

        ttk.Radiobutton(
            mode_frame, text="Левая / Правая часть",
            variable=self.mode_var, value="left_right",
            command=self._on_mode_change
        ).pack(anchor=tk.W)

        ttk.Radiobutton(
            mode_frame, text="Центр / Края",
            variable=self.mode_var, value="center_edges",
            command=self._on_mode_change
        ).pack(anchor=tk.W)

        # === Модель A ===
        self.model_a_frame = ttk.LabelFrame(main, text="Модель A", padding="5")
        self.model_a_frame.pack(fill=tk.X, pady=5)

        self.a_entries = {}
        for i, (param, label, default) in enumerate([
            ('hm', 'Высота макс. (км):', 300),
            ('H', 'Шкала атмосферы (км):' if self.profile_model == 'chapman' else 'Полутолщина (км):', 100),
            ('Nm', 'Макс. плотность (м⁻³):', 1e12),
        ]):
            ttk.Label(self.model_a_frame, text=label).grid(row=i, column=0, sticky=tk.W, padx=2, pady=2)
            var = tk.StringVar(value=str(default))
            ttk.Entry(self.model_a_frame, textvariable=var, width=15).grid(row=i, column=1, padx=2, pady=2)
            self.a_entries[param] = var

        # === Модель B ===
        self.model_b_frame = ttk.LabelFrame(main, text="Модель B", padding="5")
        self.model_b_frame.pack(fill=tk.X, pady=5)

        self.b_entries = {}
        for i, (param, label, default) in enumerate([
            ('hm', 'Высота макс. (км):', 350),
            ('H', 'Шкала атмосферы (км):' if self.profile_model == 'chapman' else 'Полутолщина (км):', 100),
            ('Nm', 'Макс. плотность (м⁻³):', 4e11),
        ]):
            ttk.Label(self.model_b_frame, text=label).grid(row=i, column=0, sticky=tk.W, padx=2, pady=2)
            var = tk.StringVar(value=str(default))
            ttk.Entry(self.model_b_frame, textvariable=var, width=15).grid(row=i, column=1, padx=2, pady=2)
            self.b_entries[param] = var

        # === Параметры перехода ===
        trans_frame = ttk.LabelFrame(main, text="Зона перехода", padding="5")
        trans_frame.pack(fill=tk.X, pady=5)

        self.mode_desc_var = tk.StringVar()
        self.mode_desc_label = ttk.Label(trans_frame, textvariable=self.mode_desc_var,
                                          font=('Arial', 9, 'italic'), foreground='gray')
        self.mode_desc_label.grid(row=0, column=0, columnspan=2, sticky=tk.W, pady=(0, 5))

        self.left_label = ttk.Label(trans_frame, text="Левая граница (км):")
        self.left_label.grid(row=1, column=0, sticky=tk.W, padx=2, pady=2)
        self.left_var = tk.StringVar(value="-100")
        self.left_entry = ttk.Entry(trans_frame, textvariable=self.left_var, width=15)
        self.left_entry.grid(row=1, column=1, padx=2, pady=2)

        self.right_label = ttk.Label(trans_frame, text="Правая граница (км):")
        self.right_label.grid(row=2, column=0, sticky=tk.W, padx=2, pady=2)
        self.right_var = tk.StringVar(value="100")
        self.right_entry = ttk.Entry(trans_frame, textvariable=self.right_var, width=15)
        self.right_entry.grid(row=2, column=1, padx=2, pady=2)

        ttk.Label(trans_frame, text="Ширина перехода (км):").grid(row=3, column=0, sticky=tk.W, padx=2, pady=2)
        self.width_var = tk.StringVar(value="100")
        self.width_entry = ttk.Entry(trans_frame, textvariable=self.width_var, width=15)
        self.width_entry.grid(row=3, column=1, padx=2, pady=2)

        ttk.Label(trans_frame, text="Метод интерполяции:").grid(row=4, column=0, sticky=tk.W, padx=2, pady=2)
        self.method_var = tk.StringVar(value="smoothstep")
        ttk.Combobox(
            trans_frame, textvariable=self.method_var,
            values=["linear", "smoothstep", "sigmoid", "cosine"],
            state="readonly", width=12
        ).grid(row=4, column=1, padx=2, pady=2)

        # === Кнопки ===
        btn_frame = ttk.Frame(main)
        btn_frame.pack(fill=tk.X, pady=15)

        ttk.Button(btn_frame, text="OK", command=self._on_ok, width=10).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Отмена", command=self._on_cancel, width=10).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Превью", command=self._on_preview, width=10).pack(side=tk.RIGHT, padx=5)

        self._on_mode_change()
        self._set_fields_state('disabled')

    def _on_toggle(self):
        state = 'normal' if self.enabled_var.get() else 'disabled'
        self._set_fields_state(state)

    def _set_fields_state(self, state):
        for frame in [self.model_a_frame, self.model_b_frame]:
            for child in frame.winfo_children():
                if isinstance(child, ttk.Entry):
                    child.config(state=state)
        self.left_entry.config(state=state)
        self.right_entry.config(state=state)
        self.width_entry.config(state=state)

    def _on_mode_change(self):
        mode = self.mode_var.get()
        if mode == "left_right":
            self.mode_desc_var.set("Модель A — слева от границы, Модель B — справа")
            self.left_label.config(text="Граница (км):")
            self.right_label.config(text="(не используется):")
            self.right_entry.config(state='disabled')
        else:
            self.mode_desc_var.set("Модель A — в центре, Модель B — по краям")
            self.left_label.config(text="Левая граница A (км):")
            self.right_label.config(text="Правая граница A (км):")
            if self.enabled_var.get():
                self.right_entry.config(state='normal')

    def _load_settings(self):
        if not self.settings:
            return

        self.enabled_var.set(self.settings.get('enabled', False))
        self.mode_var.set(self.settings.get('mode', 'left_right'))

        if 'model_a' in self.settings:
            for k, v in self.settings['model_a'].items():
                if k in self.a_entries:
                    self.a_entries[k].set(str(v))

        if 'model_b' in self.settings:
            for k, v in self.settings['model_b'].items():
                if k in self.b_entries:
                    self.b_entries[k].set(str(v))

        self.left_var.set(str(self.settings.get('left', -100)))
        self.right_var.set(str(self.settings.get('right', 100)))
        self.width_var.set(str(self.settings.get('width', 50)))
        self.method_var.set(self.settings.get('method', 'smoothstep'))

        self._on_toggle()
        self._on_mode_change()

    def _get_settings(self) -> dict:
        return {
            'enabled': self.enabled_var.get(),
            'mode': self.mode_var.get(),
            'model_a': {
                'hm': float(self.a_entries['hm'].get()),
                'H': float(self.a_entries['H'].get()),
                'Nm': float(self.a_entries['Nm'].get()),
            },
            'model_b': {
                'hm': float(self.b_entries['hm'].get()),
                'H': float(self.b_entries['H'].get()),
                'Nm': float(self.b_entries['Nm'].get()),
            },
            'left': float(self.left_var.get()),
            'right': float(self.right_var.get()),
            'width': float(self.width_var.get()),
            'method': self.method_var.get(),
        }

    def _on_ok(self):
        try:
            self.result = self._get_settings()
            self.destroy()
        except ValueError as e:
            messagebox.showerror("Ошибка", f"Проверьте параметры:\n{e}")

    def _on_cancel(self):
        self.result = None
        self.destroy()

    def _on_preview(self):
        """Показать превью смешивания."""
        try:
            settings = self._get_settings()
        except ValueError as e:
            messagebox.showerror("Ошибка", str(e))
            return

        if not settings['enabled']:
            messagebox.showinfo("Превью", "Включите смешивание для просмотра")
            return

        grid = GridConfig()

        params_a = LayerParams(
            hm=settings['model_a']['hm'],
            H=settings['model_a']['H'],
            Nm=settings['model_a']['Nm'],
            shift_strength=0,
            name="A",
            profile_model=self.profile_model,
            solar_zenith_deg=self.solar_zenith_deg,
        )
        params_b = LayerParams(
            hm=settings['model_b']['hm'],
            H=settings['model_b']['H'],
            Nm=settings['model_b']['Nm'],
            shift_strength=0,
            name="B",
            profile_model=self.profile_model,
            solar_zenith_deg=self.solar_zenith_deg,
        )

        layer_a = IonosphereLayer(params_a, grid)
        layer_b = IonosphereLayer(params_b, grid)

        rule = HorizontalBlendRule(
            mode=settings['mode'],
            transition_start=settings['left'],
            transition_end=settings['right'],
            transition_width=settings['width'],
            method=settings['method']
        )

        composer = IonosphereComposer(grid)
        composer.set_layers(layer_a, layer_b)
        composer.set_blend_rule(rule)

        Ne = composer.compose()
        z, x = composer.get_coordinate_arrays()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        weights = rule.blend_weight(x)
        ax1.plot(x, weights, 'b-', linewidth=2)
        ax1.fill_between(x, 0, weights, alpha=0.3, label='Вес модели B')
        ax1.fill_between(x, weights, 1, alpha=0.3, color='orange', label='Вес модели A')
        ax1.axvline(settings['left'], color='gray', linestyle='--', alpha=0.7)
        ax1.axvline(settings['right'], color='gray', linestyle='--', alpha=0.7)
        ax1.set_xlabel('x, км', fontsize=ARTICLE_LABEL_FONTSIZE)
        ax1.set_ylabel('Вес', fontsize=ARTICLE_LABEL_FONTSIZE)
        ax1.set_title(f"Профиль смешивания ({settings['mode']})", fontsize=ARTICLE_TITLE_FONTSIZE)
        ax1.legend(fontsize=ARTICLE_LEGEND_FONTSIZE)
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(-0.05, 1.05)

        levels = fixed_contour_levels(step=1e11)
        cf = ax2.contourf(x, z, Ne, levels=levels, cmap='plasma', alpha=0.8, extend='both')
        ax2.contour(x, z, Ne, levels=levels, colors='black', linewidths=0.3)
        ax2.axvline(settings['left'], color='white', linestyle='--', alpha=0.7)
        ax2.axvline(settings['right'], color='white', linestyle='--', alpha=0.7)
        ax2.set_xlabel('x, км', fontsize=ARTICLE_LABEL_FONTSIZE)
        ax2.set_ylabel('z, км', fontsize=ARTICLE_LABEL_FONTSIZE)
        ax2.set_title('Результат смешивания', fontsize=ARTICLE_TITLE_FONTSIZE)
        ax2.set_ylim(0, 500)
        apply_article_axis_style(ax1, ax2)
        cbar = plt.colorbar(cf, ax=ax2, label='Ne [м⁻³]')
        apply_article_colorbar_style(cbar)

        plt.tight_layout()
        plt.show()


# ============================================================
# Диалог неоднородностей
# ============================================================

class InhomogeneityDialog(tk.Toplevel):
    """Диалоговое окно для настройки неоднородностей."""

    def __init__(self, parent, current_settings: dict = None):
        super().__init__(parent)
        self.title("Неоднородности ионосферы")
        self.geometry("400x400")
        self.resizable(False, False)

        self.result = None
        self.settings = current_settings or {}

        self._create_widgets()
        self._load_settings()

        self.transient(parent)
        self.grab_set()

    def _create_widgets(self):
        main = ttk.Frame(self, padding="10")
        main.pack(fill=tk.BOTH, expand=True)

        self.enabled_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            main, text="Включить неоднородность",
            variable=self.enabled_var,
            command=self._on_toggle
        ).pack(anchor=tk.W, pady=5)

        params_frame = ttk.LabelFrame(main, text="Параметры функции сдвига", padding="5")
        params_frame.pack(fill=tk.X, pady=10)

        self.entries = {}
        params = [
            ('strength', 'Коэф. усиления:', 1.0),
            ('center', 'Центр (км):', 0),
            ('width', 'Ширина (км):', 100),
            ('max_shift', 'Макс. сдвиг:', 0.5),
            ('min_shift', 'Мин. сдвиг:', 0.05),
            ('side_balance', 'Баланс сторон:', 1.0),
        ]

        for i, (param, label, default) in enumerate(params):
            ttk.Label(params_frame, text=label).grid(row=i, column=0, sticky=tk.W, padx=2, pady=2)
            var = tk.StringVar(value=str(default))
            entry = ttk.Entry(params_frame, textvariable=var, width=12)
            entry.grid(row=i, column=1, padx=2, pady=2)
            self.entries[param] = (var, entry)

        ttk.Label(params_frame, text="Метод:").grid(row=len(params), column=0, sticky=tk.W, padx=2, pady=2)
        self.method_var = tk.StringVar(value="tanh")
        ttk.Combobox(
            params_frame, textvariable=self.method_var,
            values=["tanh", "gaussian_coef", "sigmoid"],
            state="readonly", width=12
        ).grid(row=len(params), column=1, padx=2, pady=2)

        btn_frame = ttk.Frame(main)
        btn_frame.pack(fill=tk.X, pady=15)

        ttk.Button(btn_frame, text="OK", command=self._on_ok, width=10).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Отмена", command=self._on_cancel, width=10).pack(side=tk.LEFT, padx=5)

        self._set_fields_state('disabled')

    def _on_toggle(self):
        state = 'normal' if self.enabled_var.get() else 'disabled'
        self._set_fields_state(state)

    def _set_fields_state(self, state):
        for var, entry in self.entries.values():
            entry.config(state=state)

    def _load_settings(self):
        if not self.settings:
            return
        self.enabled_var.set(self.settings.get('enabled', False))
        for param, (var, _) in self.entries.items():
            if param in self.settings:
                var.set(str(self.settings[param]))
        self.method_var.set(self.settings.get('method', 'tanh'))
        self._on_toggle()

    def _get_settings(self) -> dict:
        return {
            'enabled': self.enabled_var.get(),
            'strength': float(self.entries['strength'][0].get()),
            'center': float(self.entries['center'][0].get()),
            'width': float(self.entries['width'][0].get()),
            'max_shift': float(self.entries['max_shift'][0].get()),
            'min_shift': float(self.entries['min_shift'][0].get()),
            'side_balance': float(self.entries['side_balance'][0].get()),
            'method': self.method_var.get(),
        }

    def _on_ok(self):
        try:
            self.result = self._get_settings()
            self.destroy()
        except ValueError as e:
            messagebox.showerror("Ошибка", str(e))

    def _on_cancel(self):
        self.result = None
        self.destroy()


# ============================================================
# Диалог настройки сетки
# ============================================================

class GridDialog(tk.Toplevel):
    """Диалоговое окно для настройки размеров расчётной сетки."""

    def __init__(self, parent, current_grid: GridConfig):
        super().__init__(parent)
        self.title("Настройки расчётной сетки")
        self.geometry("400x350")
        self.resizable(False, False)

        self.result = None
        self.current_grid = current_grid

        self._create_widgets()

        self.transient(parent)
        self.grab_set()

    def _create_widgets(self):
        main = ttk.Frame(self, padding="15")
        main.pack(fill=tk.BOTH, expand=True)

        ttk.Label(
            main,
            text="Изменение размеров сетки требует\nперерасчёта всей модели.",
            font=('Arial', 9, 'italic'),
            foreground='gray'
        ).pack(pady=(0, 10))

        x_frame = ttk.LabelFrame(main, text="Горизонталь (x)", padding="10")
        x_frame.pack(fill=tk.X, pady=5)

        ttk.Label(x_frame, text="От (км):").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.x_min_var = tk.StringVar(value=str(self.current_grid.x_min))
        ttk.Entry(x_frame, textvariable=self.x_min_var, width=10).grid(row=0, column=1, pady=2)

        ttk.Label(x_frame, text="До (км):").grid(row=0, column=2, sticky=tk.W, pady=2, padx=(15, 0))
        self.x_max_var = tk.StringVar(value=str(self.current_grid.x_max))
        ttk.Entry(x_frame, textvariable=self.x_max_var, width=10).grid(row=0, column=3, pady=2)

        ttk.Label(x_frame, text="Шаг (км):").grid(row=1, column=0, sticky=tk.W, pady=2)
        self.dx_var = tk.StringVar(value=str(self.current_grid.dx))
        ttk.Entry(x_frame, textvariable=self.dx_var, width=10).grid(row=1, column=1, pady=2)

        z_frame = ttk.LabelFrame(main, text="Вертикаль (z)", padding="10")
        z_frame.pack(fill=tk.X, pady=5)

        ttk.Label(z_frame, text="От (км):").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.z_min_var = tk.StringVar(value=str(self.current_grid.z_min))
        ttk.Entry(z_frame, textvariable=self.z_min_var, width=10).grid(row=0, column=1, pady=2)

        ttk.Label(z_frame, text="До (км):").grid(row=0, column=2, sticky=tk.W, pady=2, padx=(15, 0))
        self.z_max_var = tk.StringVar(value=str(self.current_grid.z_max))
        ttk.Entry(z_frame, textvariable=self.z_max_var, width=10).grid(row=0, column=3, pady=2)

        ttk.Label(z_frame, text="Шаг (км):").grid(row=1, column=0, sticky=tk.W, pady=2)
        self.dz_var = tk.StringVar(value=str(self.current_grid.dz))
        ttk.Entry(z_frame, textvariable=self.dz_var, width=10).grid(row=1, column=1, pady=2)

        self.size_label = ttk.Label(main, text="", font=('Arial', 10))
        self.size_label.pack(pady=10)
        self._update_size_preview()

        for var in [self.x_min_var, self.x_max_var, self.dx_var,
                    self.z_min_var, self.z_max_var, self.dz_var]:
            var.trace_add('write', lambda *args: self._update_size_preview())

        btn_frame = ttk.Frame(main)
        btn_frame.pack(fill=tk.X, pady=10)

        ttk.Button(btn_frame, text="OK", command=self._on_ok, width=10).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Отмена", command=self._on_cancel, width=10).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="По умолчанию", command=self._reset_defaults, width=12).pack(side=tk.RIGHT, padx=5)

    def _update_size_preview(self):
        try:
            nx = int((float(self.x_max_var.get()) - float(self.x_min_var.get())) / float(self.dx_var.get())) + 1
            nz = int((float(self.z_max_var.get()) - float(self.z_min_var.get())) / float(self.dz_var.get())) + 1
            self.size_label.config(text=f"Размер матрицы: {nx} × {nz} = {nx * nz:,} точек")
        except (ValueError, ZeroDivisionError):
            self.size_label.config(text="Размер матрицы: —")

    def _reset_defaults(self):
        self.x_min_var.set("-500")
        self.x_max_var.set("500")
        self.dx_var.set("10")
        self.z_min_var.set("0")
        self.z_max_var.set("700")
        self.dz_var.set("10")

    def _on_ok(self):
        try:
            new_grid = GridConfig(
                x_min=float(self.x_min_var.get()),
                x_max=float(self.x_max_var.get()),
                dx=float(self.dx_var.get()),
                z_min=float(self.z_min_var.get()),
                z_max=float(self.z_max_var.get()),
                dz=float(self.dz_var.get()),
            )
            if new_grid.x_min >= new_grid.x_max:
                raise ValueError("x_min должен быть меньше x_max")
            if new_grid.z_min >= new_grid.z_max:
                raise ValueError("z_min должен быть меньше z_max")
            if new_grid.dx <= 0 or new_grid.dz <= 0:
                raise ValueError("Шаг должен быть положительным")
            self.result = new_grid
            self.destroy()
        except ValueError as e:
            messagebox.showerror("Ошибка", str(e))

    def _on_cancel(self):
        self.result = None
        self.destroy()
