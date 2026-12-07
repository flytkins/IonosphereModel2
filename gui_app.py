"""Главное окно приложения моделирования ионосферы."""

import io
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageTk

from config import SimulationConfig
from ionosphere_layer import IonosphereLayer, LayerParams
from ionosphere_composer import IonosphereComposer, HorizontalBlendRule
from ray_tracing_model import RayTracingModel

from gui_utils import (
    ARTICLE_ANNOTATION_FONTSIZE,
    ARTICLE_CONTOUR_FONTSIZE,
    ARTICLE_LABEL_FONTSIZE,
    ARTICLE_TITLE_FONTSIZE,
    LEGACY_TRACING,
    TRACING_METHODS,
    apply_article_axis_style,
    apply_article_colorbar_style,
    compute_levels,
    fixed_contour_levels,
    select_ray_tracer,
)
from gui_dialogs import BlendDialog, InhomogeneityDialog, GridDialog
from gui_windows import IonogramAnimationWindow, BlendAnimationWindow
from gui_iri import IRIWindow
from gui_photochemical import PhotochemicalWindow


class IonosphereApp:
    """Главное окно приложения."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Моделирование ионосферы F2")
        self.root.geometry("1400x850")

        self.config = SimulationConfig()
        self.grid = self.config.grid

        self.blend_settings = {}
        self.inhom_settings = {}

        self.ray_model = RayTracingModel(None)

        self._create_widgets()
        self.update_plot()

    def _create_widgets(self):
        main = ttk.Frame(self.root, padding="5")
        main.pack(fill=tk.BOTH, expand=True)

        # === Левая панель ===
        sidebar = ttk.Frame(main, width=310)
        sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        sidebar.pack_propagate(False)
        controls_canvas = tk.Canvas(sidebar, highlightthickness=0)
        scrollbar = ttk.Scrollbar(sidebar, orient=tk.VERTICAL, command=controls_canvas.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        controls_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        controls_canvas.configure(yscrollcommand=scrollbar.set)
        control = ttk.Frame(controls_canvas)
        control_window = controls_canvas.create_window((0, 0), window=control, anchor=tk.NW)
        control.bind("<Configure>", lambda event: controls_canvas.configure(
            scrollregion=controls_canvas.bbox("all")))
        controls_canvas.bind("<Configure>", lambda event: controls_canvas.itemconfigure(
            control_window, width=event.width))

        model_frame = ttk.LabelFrame(control, text="Модель профиля", padding="10")
        model_frame.pack(fill=tk.X, pady=5)
        self.model_var = tk.StringVar(value="Параболическая")
        model_selector = ttk.Combobox(
            model_frame, textvariable=self.model_var,
            values=["По Чепмену", "Параболическая"], state="readonly"
        )
        model_selector.pack(fill=tk.X)
        model_selector.bind("<<ComboboxSelected>>", self._on_model_change)

        # Базовая модель
        base_frame = ttk.LabelFrame(control, text="Базовая модель F2", padding="10")
        base_frame.pack(fill=tk.X, pady=5)

        self.base_entries = {}
        self.base_labels = {}
        for i, (param, label, default) in enumerate([
            ('hm', 'Высота макс. (км):', 300),
            ('H', 'Полутолщина (км):', 100),
            ('Nm', 'Макс. плотность (м⁻³):', 1e12),
        ]):
            widget = ttk.Label(base_frame, text=label)
            widget.grid(row=i, column=0, sticky=tk.W, pady=2)
            self.base_labels[param] = widget
            var = tk.StringVar(value=str(default))
            ttk.Entry(base_frame, textvariable=var, width=12).grid(row=i, column=1, pady=2)
            self.base_entries[param] = var

        self.base_entries['solar_zenith_deg'] = tk.StringVar(value="0")
        self.zenith_label = ttk.Label(base_frame, text="Зенитный угол\nсолнца (°):")
        self.zenith_entry = ttk.Entry(
            base_frame, textvariable=self.base_entries['solar_zenith_deg'], width=12
        )
        self.zenith_label.grid(row=3, column=0, sticky=tk.W, pady=2)
        self.zenith_entry.grid(row=3, column=1, pady=2)
        self.zenith_label.grid_remove()
        self.zenith_entry.grid_remove()

        # Ray Tracing
        rt_frame = ttk.LabelFrame(control, text="Ray Tracing", padding="10")
        rt_frame.pack(fill=tk.X, pady=5)

        self.rt_entries = {}
        for i, (param, label, default) in enumerate([
            ('freq', 'Частота (МГц):', 5),
            ('angle_min', 'Угол мин (°):', 70),
            ('angle_max', 'Угол макс (°):', 110),
            ('count', 'Кол-во лучей:', 5),
        ]):
            ttk.Label(rt_frame, text=label).grid(row=i, column=0, sticky=tk.W, pady=2)
            var = tk.StringVar(value=str(default))
            ttk.Entry(rt_frame, textvariable=var, width=10).grid(row=i, column=1, pady=2)
            self.rt_entries[param] = var

        ttk.Label(rt_frame, text="Алгоритм").grid(row=4, column=0, sticky=tk.W, pady=2)
        self.tracing_method_var = tk.StringVar(value=LEGACY_TRACING)
        tracing_selector = ttk.Combobox(
            rt_frame, textvariable=self.tracing_method_var, values=TRACING_METHODS,
            state="readonly", width=24,
        )
        tracing_selector.grid(row=5, column=0, columnspan=2, sticky=tk.EW)
        tracing_selector.bind("<<ComboboxSelected>>", self._on_tracing_method_change)

        # Дополнительно
        settings_frame = ttk.LabelFrame(control, text="Дополнительно", padding="10")
        settings_frame.pack(fill=tk.X, pady=5)

        self.blend_status = tk.StringVar(value="⚪ Выключено")
        self.inhom_status = tk.StringVar(value="⚪ Выключено")

        blend_btn_frame = ttk.Frame(settings_frame)
        blend_btn_frame.pack(fill=tk.X, pady=2)
        ttk.Button(blend_btn_frame, text="Смешивание...", command=self._open_blend_dialog, width=15).pack(side=tk.LEFT)
        ttk.Label(blend_btn_frame, textvariable=self.blend_status).pack(side=tk.LEFT, padx=10)

        inhom_btn_frame = ttk.Frame(settings_frame)
        inhom_btn_frame.pack(fill=tk.X, pady=2)
        ttk.Button(inhom_btn_frame, text="Неоднородности...", command=self._open_inhom_dialog, width=15).pack(side=tk.LEFT)
        ttk.Label(inhom_btn_frame, textvariable=self.inhom_status).pack(side=tk.LEFT, padx=10)

        grid_btn_frame = ttk.Frame(settings_frame)
        grid_btn_frame.pack(fill=tk.X, pady=2)
        ttk.Button(grid_btn_frame, text="Размеры сетки...", command=self._open_grid_dialog, width=15).pack(side=tk.LEFT)
        self.grid_status = tk.StringVar(value=f"{self.grid.nx}×{self.grid.nz}")
        ttk.Label(grid_btn_frame, textvariable=self.grid_status).pack(side=tk.LEFT, padx=10)

        # Основные кнопки
        btn_frame = ttk.Frame(control)
        btn_frame.pack(fill=tk.X, pady=15)

        ttk.Button(btn_frame, text="Применить", command=self.update_plot, width=12).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="Сбросить", command=self._reset, width=12).pack(side=tk.LEFT, padx=2)

        ttk.Button(control, text="Построить ионограмму", command=self._show_ionogram).pack(fill=tk.X, pady=5)
        ttk.Button(control, text="Открыть ионосферу IRI", command=self._open_iri).pack(fill=tk.X, pady=5)
        ttk.Button(control, text="Фотохимическая модель", command=self._open_photochemical).pack(fill=tk.X, pady=5)

        # === Анимация смешивания ===
        blend_anim_frame = ttk.LabelFrame(control, text="Анимация смешивания (Центр/Края)", padding="5")
        blend_anim_frame.pack(fill=tk.X, pady=5)

        param_grid = ttk.Frame(blend_anim_frame)
        param_grid.pack(fill=tk.X)

        ttk.Label(param_grid, text="", width=9).grid(row=0, column=0)
        ttk.Label(param_grid, text="Начало").grid(row=0, column=1)
        ttk.Label(param_grid, text="Конец").grid(row=0, column=2)

        ttk.Label(param_grid, text="Лев. гр.:").grid(row=1, column=0, sticky=tk.W, pady=2)
        self.anim_left_start_var = tk.StringVar(value="-100")
        ttk.Entry(param_grid, textvariable=self.anim_left_start_var, width=8).grid(row=1, column=1, pady=2, padx=2)
        self.anim_left_end_var = tk.StringVar(value="-300")
        ttk.Entry(param_grid, textvariable=self.anim_left_end_var, width=8).grid(row=1, column=2, pady=2, padx=2)

        ttk.Label(param_grid, text="Прав. гр.:").grid(row=2, column=0, sticky=tk.W, pady=2)
        self.anim_right_start_var = tk.StringVar(value="100")
        ttk.Entry(param_grid, textvariable=self.anim_right_start_var, width=8).grid(row=2, column=1, pady=2, padx=2)
        self.anim_right_end_var = tk.StringVar(value="300")
        ttk.Entry(param_grid, textvariable=self.anim_right_end_var, width=8).grid(row=2, column=2, pady=2, padx=2)

        ttk.Button(
            blend_anim_frame, text="Запустить анимацию",
            command=self._start_blend_animation
        ).pack(fill=tk.X, pady=(5, 0))

        # === Правая панель ===
        plot_frame = ttk.LabelFrame(main, text="Визуализация", padding="5")
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.img_label = ttk.Label(plot_frame)
        self.img_label.pack(fill=tk.BOTH, expand=True)

        self.status_var = tk.StringVar(value="Готов")
        ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W).pack(
            side=tk.BOTTOM, fill=tk.X
        )

    def _on_model_change(self, event=None):
        chapman = self.model_var.get() == "По Чепмену"
        self.base_labels['H'].config(text=("Шкала однородной\nатмосферы (км):" if chapman else "Полутолщина (км):"))
        self.base_labels['Nm'].config(text=("Макс. концентрация\n(м⁻³):" if chapman else "Макс. плотность (м⁻³):"))
        for widget in (self.zenith_label, self.zenith_entry):
            if chapman:
                widget.grid()
            else:
                widget.grid_remove()
        self.update_plot()

    def _profile_settings(self):
        chapman = self.model_var.get() == "По Чепмену"
        return {
            'profile_model': 'chapman' if chapman else 'parabolic',
            'solar_zenith_deg': float(self.base_entries['solar_zenith_deg'].get()) if chapman else 0.0,
        }

    def _open_blend_dialog(self):
        try:
            profile_settings = self._profile_settings()
        except ValueError as e:
            messagebox.showerror("Ошибка", str(e))
            return
        dialog = BlendDialog(self.root, self.blend_settings, **profile_settings)
        self.root.wait_window(dialog)

        if dialog.result is not None:
            self.blend_settings = dialog.result
            status = "🟢 Включено" if self.blend_settings.get('enabled') else "⚪ Выключено"
            self.blend_status.set(status)
            self.update_plot()

    def _open_inhom_dialog(self):
        dialog = InhomogeneityDialog(self.root, self.inhom_settings)
        self.root.wait_window(dialog)

        if dialog.result is not None:
            self.inhom_settings = dialog.result
            status = "🟢 Включено" if self.inhom_settings.get('enabled') else "⚪ Выключено"
            self.inhom_status.set(status)
            self.update_plot()

    def _open_grid_dialog(self):
        dialog = GridDialog(self.root, self.grid)
        self.root.wait_window(dialog)

        if dialog.result is not None:
            self.grid = dialog.result
            self.grid_status.set(f"{self.grid.nx}×{self.grid.nz}")
            self.status_var.set(f"Сетка изменена: {self.grid.nx}×{self.grid.nz}")
            self.update_plot()

    def _build_model(self, blend_override=None):
        """Построить модель ионосферы с учётом всех настроек.

        blend_override: если задан, использовать вместо self.blend_settings.
        """
        blend_cfg = blend_override if blend_override is not None else self.blend_settings

        base_params = LayerParams(
            hm=float(self.base_entries['hm'].get()),
            H=float(self.base_entries['H'].get()),
            Nm=float(self.base_entries['Nm'].get()),
            shift_strength=0,
            name="Base",
            **self._profile_settings(),
        )

        if self.inhom_settings.get('enabled'):
            base_params.shift_strength = self.inhom_settings['strength']
            base_params.shift_center = self.inhom_settings['center']
            base_params.shift_width = self.inhom_settings['width']
            base_params.shift_max = self.inhom_settings['max_shift']
            base_params.shift_min = self.inhom_settings['min_shift']
            base_params.side_balance = self.inhom_settings['side_balance']
            base_params.balance_method = self.inhom_settings['method']

        composer = IonosphereComposer(self.grid)

        if blend_cfg.get('enabled'):
            params_a = LayerParams(
                hm=blend_cfg['model_a']['hm'],
                H=blend_cfg['model_a']['H'],
                Nm=blend_cfg['model_a']['Nm'],
                shift_strength=base_params.shift_strength if self.inhom_settings.get('enabled') else 0,
                shift_center=base_params.shift_center,
                shift_width=base_params.shift_width,
                shift_max=base_params.shift_max,
                shift_min=base_params.shift_min,
                side_balance=base_params.side_balance,
                balance_method=base_params.balance_method,
                name="A",
                profile_model=base_params.profile_model,
                solar_zenith_deg=base_params.solar_zenith_deg,
            )
            params_b = LayerParams(
                hm=blend_cfg['model_b']['hm'],
                H=blend_cfg['model_b']['H'],
                Nm=blend_cfg['model_b']['Nm'],
                shift_strength=base_params.shift_strength if self.inhom_settings.get('enabled') else 0,
                shift_center=base_params.shift_center,
                shift_width=base_params.shift_width,
                shift_max=base_params.shift_max,
                shift_min=base_params.shift_min,
                side_balance=base_params.side_balance,
                balance_method=base_params.balance_method,
                name="B",
                profile_model=base_params.profile_model,
                solar_zenith_deg=base_params.solar_zenith_deg,
            )

            layer_a = IonosphereLayer(params_a, self.grid)
            layer_b = IonosphereLayer(params_b, self.grid)

            rule = HorizontalBlendRule(
                mode=blend_cfg['mode'],
                transition_start=blend_cfg['left'],
                transition_end=blend_cfg['right'],
                transition_width=blend_cfg['width'],
                method=blend_cfg['method']
            )

            composer.set_layers(layer_a, layer_b)
            composer.set_blend_rule(rule)
        else:
            layer = IonosphereLayer(base_params, self.grid)
            composer.set_single_layer(layer)

        return composer.compose(), composer

    def _on_tracing_method_change(self, _event=None):
        self.update_plot()

    def update_plot(self):
        """Обновить визуализацию."""
        try:
            Ne_2D, composer = self._build_model()
        except ValueError as e:
            messagebox.showerror("Ошибка", str(e))
            return

        z, x = composer.get_coordinate_arrays()

        fig, ax = plt.subplots(figsize=(10, 7), constrained_layout=True)

        levels = fixed_contour_levels(step=2e11)
        

        cf = ax.contourf(x, z, Ne_2D, levels=levels, cmap='plasma', alpha=0.8, extend='both')
        CS = ax.contour(x, z, Ne_2D, levels=levels, colors='black', linewidths=0.5)
        ax.clabel(CS, inline=True, fontsize=ARTICLE_CONTOUR_FONTSIZE, fmt='%.0e')

        max_idx = np.nanargmax(Ne_2D)
        max_z_idx, max_x_idx = np.unravel_index(max_idx, Ne_2D.shape)
        max_z = z[max_z_idx]
        max_ne = Ne_2D[max_z_idx, max_x_idx]
        ax.axhline(max_z, color='black', linestyle='--', linewidth=2.0, alpha=0.95, zorder=5)
        ax.annotate(
            f"Nm = {max_ne:.2e} м-3\nВысота = {max_z:.0f} км",
            xy=(x.min(), max_z),
            xytext=(8, 8),
            textcoords='offset points',
            fontsize=ARTICLE_ANNOTATION_FONTSIZE,
            color='white',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='black', alpha=0.6, edgecolor='none'),
            zorder=6
        )

        try:
            freq = float(self.rt_entries['freq'].get()) * 1e6
            angle_min = float(self.rt_entries['angle_min'].get())
            angle_max = float(self.rt_entries['angle_max'].get())
            count = int(self.rt_entries['count'].get())

            angles = np.linspace(angle_min, angle_max, count)
            colors = plt.cm.cool(np.linspace(0, 1, len(angles)))
            trace_ray = select_ray_tracer(self.tracing_method_var.get(), self.ray_model, x, z)

            for angle, color in zip(angles, colors):
                xs, zs, _, _, _ = trace_ray(Ne_2D, freq, angle)
                ax.plot(xs, zs, color=color, linewidth=1.5, label=f"{angle:.0f}°")
        except Exception as e:
            print(f"Ray tracing error: {e}")

        if self.blend_settings.get('enabled'):
            left = self.blend_settings['left']
            right = self.blend_settings['right']
            ax.axvline(left, color='white', linestyle='--', alpha=0.7, linewidth=1)
            ax.axvline(right, color='white', linestyle='--', alpha=0.7, linewidth=1)

        ax.set_xlim(x.min(), x.max())
        ax.set_ylim(self.grid.z_min, self.grid.z_max)
        ax.set_xlabel("Расстояние, км", fontsize=ARTICLE_LABEL_FONTSIZE)
        ax.set_ylabel("Высота, км", fontsize=ARTICLE_LABEL_FONTSIZE)
        ax.set_title(self._make_title(), fontsize=ARTICLE_TITLE_FONTSIZE)
        ax.grid(True, alpha=0.3)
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

        self.status_var.set("Обновлено")

    def _make_title(self) -> str:
        parts = ["Ионосфера F2", self.model_var.get()]

        if self.blend_settings.get('enabled'):
            mode = self.blend_settings.get('mode', 'left_right')
            mode_str = "Лево/Право" if mode == "left_right" else "Центр/Края"
            parts.append(f"смешивание: {mode_str}")

        if self.inhom_settings.get('enabled'):
            parts.append("+ неоднородность")

        return " | ".join(parts)

    def _reset(self):
        self.model_var.set("Параболическая")
        self.base_entries['hm'].set("300")
        self.base_entries['H'].set("100")
        self.base_entries['Nm'].set("1e12")
        self.base_entries['solar_zenith_deg'].set("0")

        self.blend_settings = {}
        self.inhom_settings = {}
        self.blend_status.set("⚪ Выключено")
        self.inhom_status.set("⚪ Выключено")

        self._on_model_change()

    def _start_blend_animation(self):
        """Запустить анимацию движения параметров смешивания."""
        try:
            left_start = float(self.anim_left_start_var.get())
            left_end = float(self.anim_left_end_var.get())
            right_start = float(self.anim_right_start_var.get())
            right_end = float(self.anim_right_end_var.get())
        except ValueError:
            messagebox.showerror("Ошибка", "Проверьте параметры анимации смешивания")
            return

        freq_start = 1e6
        freq_end = 15e6
        freq_step = self.config.ray_tracing.ionogram_frequency_step_mhz * 1e6
        frequencies = np.arange(freq_start, freq_end, freq_step)

        angle_min = float(self.rt_entries['angle_min'].get())
        angle_max = float(self.rt_entries['angle_max'].get())
        count = int(self.rt_entries['count'].get())
        angles = np.linspace(angle_min, angle_max, count)

        BlendAnimationWindow(
            self.root, self,
            left_start, left_end,
            right_start, right_end,
            frequencies, angles,
            self.ray_model,
            tracing_method=self.tracing_method_var.get(),
        )

    def _open_iri(self):
        IRIWindow(self.root)

    def _open_photochemical(self):
        PhotochemicalWindow(self.root)

    def _show_ionogram(self):
        """Построить ионограмму с анимацией."""
        try:
            Ne_2D, composer = self._build_model()
        except ValueError as e:
            messagebox.showerror("Ошибка", str(e))
            return

        z, x = composer.get_coordinate_arrays()

        freq_start = 1e6
        freq_end = 15e6
        freq_step = self.config.ray_tracing.ionogram_frequency_step_mhz * 1e6
        frequencies = np.arange(freq_start, freq_end, freq_step)

        angle_min = float(self.rt_entries['angle_min'].get())
        angle_max = float(self.rt_entries['angle_max'].get())
        count = int(self.rt_entries['count'].get())
        angles = np.linspace(angle_min, angle_max, count)

        IonogramAnimationWindow(
            self.root,
            Ne_2D, z, x,
            frequencies, angles,
            self.ray_model,
            self.blend_settings,
            tracing_method=self.tracing_method_var.get(),
        )
