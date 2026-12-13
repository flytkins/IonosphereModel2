"""Окна анимации: ионограмма и анимация смешивания."""

import io
import os
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, StrMethodFormatter
import numpy as np
from PIL import Image, ImageTk

from gui_utils import (
    ARTICLE_ANNOTATION_FONTSIZE,
    ARTICLE_CONTOUR_FONTSIZE,
    ARTICLE_LABEL_FONTSIZE,
    ARTICLE_TITLE_FONTSIZE,
    LEGACY_TRACING,
    TRACING_METHODS,
    apply_article_axis_style,
    compute_levels,
    fixed_contour_levels,
    select_ray_tracer,
)


# ============================================================
# Окно анимации ионограммы
# ============================================================

class IonogramHeightMixin:
    """Общие настройки расчёта для обоих окон ионограмм."""

    def _create_height_selector(self, parent):
        frame = ttk.Frame(parent, padding=(5, 0, 5, 3))
        frame.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(frame, text="Расчёт высоты:").pack(side=tk.LEFT, padx=5)
        selector = ttk.Combobox(
            frame, textvariable=self.height_method_var,
            values=("По времени (ct/2)", "По длине пути (L/2)", "Сравнение"),
            state="readonly", width=24,
        )
        selector.pack(side=tk.LEFT)
        selector.bind("<<ComboboxSelected>>", self._on_height_method_change)
        ttk.Label(frame, text="Синий — ct/2; оранжевый — L/2").pack(
            side=tk.LEFT, padx=10
        )
        ttk.Label(frame, text="Алгоритм трассировки:").pack(side=tk.LEFT, padx=(10, 5))
        tracing_selector = ttk.Combobox(
            frame, textvariable=self.tracing_method_var, values=TRACING_METHODS,
            state="readonly", width=26,
        )
        tracing_selector.pack(side=tk.LEFT)
        tracing_selector.bind("<<ComboboxSelected>>", self._on_height_method_change)

    def _on_height_method_change(self, _event=None):
        self._reset()

    def _create_ionogram_axis_start_entries(self, parent):
        self.ionogram_min_frequency_mhz = 0.0
        self.ionogram_min_height_km = 0.0
        self.ionogram_min_frequency_var = tk.StringVar(value="0")
        self.ionogram_min_height_var = tk.StringVar(value="0")
        for unit, variable in (("МГц", self.ionogram_min_frequency_var),
                               ("км", self.ionogram_min_height_var)):
            ttk.Label(parent, text=f"Начало оси, {unit}:").pack(side=tk.LEFT, padx=(10, 5))
            entry = ttk.Entry(parent, textvariable=variable, width=8)
            entry.pack(side=tk.LEFT)
            entry.bind("<Return>", self._on_plot_params_change)

    def _apply_ionogram_axis_starts(self, max_frequency_mhz, plot_height):
        minimums = []
        for variable, previous, maximum, unit in (
            (self.ionogram_min_frequency_var, self.ionogram_min_frequency_mhz, max_frequency_mhz, "МГц"),
            (self.ionogram_min_height_var, self.ionogram_min_height_km, plot_height, "км"),
        ):
            try:
                minimum = float(variable.get().replace(',', '.'))
            except ValueError:
                minimum = float('nan')
            if not 0 <= minimum < maximum:
                messagebox.showerror(
                    "Ошибка", f"Начало оси должно быть от 0 до {maximum:g} {unit} (не включая верхнюю границу)."
                )
                variable.set(f"{previous:g}")
                return False
            minimums.append(minimum)
        self.ionogram_min_frequency_mhz, self.ionogram_min_height_km = minimums
        return True

    def _set_ionogram_axes(self, ax, max_frequency_mhz, plot_height):
        ax.set_xlim(self.ionogram_min_frequency_mhz, max_frequency_mhz)
        ax.set_ylim(self.ionogram_min_height_km, plot_height)
        ax.xaxis.set_major_locator(MultipleLocator(1))
        ax.xaxis.set_major_formatter(StrMethodFormatter('{x:.0f}'))
        ax.xaxis.set_minor_locator(MultipleLocator(0.5))
        ax.yaxis.set_major_locator(MultipleLocator(200))
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:.0f}'))
        ax.yaxis.set_minor_locator(MultipleLocator(50))
        ax.tick_params(which='minor', length=0)
        ax.grid(True, which='both', alpha=0.3)

    def _get_ray_tracer(self):
        return select_ray_tracer(self.tracing_method_var.get(), self.ray_model, self.x, self.z)

    def _cancel_animation_timer(self):
        if self._animation_timer is not None:
            self.after_cancel(self._animation_timer)
            self._animation_timer = None

    def _record_ionogram_point(self, freq_mhz, distance, travel_time):
        # Оба значения относятся к одному вернувшемуся лучу.
        self.ionogram_data.append((
            freq_mhz, 299792.458 * travel_time / 2.0, distance / 2.0,
        ))

    def _plot_ionogram(self, ax):
        mode = self.height_method_var.get()
        if not self.ionogram_data:
            return
        points = np.asarray(self.ionogram_data)
        if mode in ("По времени (ct/2)", "Сравнение"):
            ax.scatter(points[:, 0], points[:, 1], color='blue')
        if mode in ("По длине пути (L/2)", "Сравнение"):
            ax.scatter(points[:, 0], points[:, 2], color='darkorange')

    def _height_axis_label(self):
        mode = self.height_method_var.get()
        if mode == "По времени (ct/2)":
            return 'Виртуальная высота, км'
        if mode == "По длине пути (L/2)":
            return 'Половина длины пути L/2, км'
        return 'ct/2 и L/2, км'


class IonogramAnimationWindow(IonogramHeightMixin, tk.Toplevel):
    """Окно с анимацией построения ионограммы."""

    def __init__(self, parent, Ne_2D, z, x, frequencies, angles, ray_model, blend_settings,
                 height_method="По времени (ct/2)", *, tracing_method=LEGACY_TRACING):
        super().__init__(parent)
        self.title("Построение ионограммы")
        self.geometry("1400x750")

        self.Ne_2D = Ne_2D
        self.z = z
        self.x = x
        self.frequency_start_mhz = frequencies[0] / 1e6 if len(frequencies) else 1.0
        if len(frequencies) > 1:
            self.frequency_step_mhz = (frequencies[1] - frequencies[0]) / 1e6
        else:
            self.frequency_step_mhz = 0.1
        self.max_frequency_mhz = (
            frequencies[-1] / 1e6 + self.frequency_step_mhz
            if len(frequencies) else 15.0
        )
        self.frequencies = self._build_frequencies(self.max_frequency_mhz)
        self.angles = angles
        self.ray_model = ray_model
        self.blend_settings = blend_settings
        self.station_sector = (70, 10) # width\2, height

        self.ionogram_data = []
        self.current_freq_idx = 0

        self.is_running = False
        self._animation_timer = None
        self.animation_speed = 100  # мс между кадрами

        # Сохранение кадров
        self.save_var = tk.BooleanVar(value=False)
        self.save_dir_var = tk.StringVar(value="")
        self.plot_height = float(f"{self.z.max():.0f}")
        self.plot_height_var = tk.StringVar(value=f"{self.plot_height:g}")
        self.max_frequency_var = tk.StringVar(value=f"{self.max_frequency_mhz:g}")
        self.height_method_var = tk.StringVar(value=height_method)
        self.tracing_method_var = tk.StringVar(value=tracing_method)

        self._create_widgets()
        self._update_display()

    def _create_widgets(self):
        # --- Строка 1: управление анимацией ---
        control_frame = ttk.Frame(self, padding="5")
        control_frame.pack(side=tk.TOP, fill=tk.X)

        self.play_btn = ttk.Button(control_frame, text="▶ Старт", command=self._toggle_animation, width=10)
        self.play_btn.pack(side=tk.LEFT, padx=5)

        ttk.Button(control_frame, text="⏭ Шаг", command=self._step_once, width=10).pack(side=tk.LEFT, padx=5)
        ttk.Button(control_frame, text="⏮ Сброс", command=self._reset, width=10).pack(side=tk.LEFT, padx=5)

        ttk.Separator(control_frame, orient='vertical').pack(side=tk.LEFT, fill=tk.Y, padx=10)

        ttk.Label(control_frame, text="Скорость:").pack(side=tk.LEFT, padx=5)
        self.speed_var = tk.StringVar(value="100")
        speed_combo = ttk.Combobox(
            control_frame, textvariable=self.speed_var,
            values=["50", "100", "200", "500"],
            state="readonly", width=6
        )
        speed_combo.pack(side=tk.LEFT)
        speed_combo.bind("<<ComboboxSelected>>", self._on_speed_change)

        ttk.Separator(control_frame, orient='vertical').pack(side=tk.LEFT, fill=tk.Y, padx=10)

        self.status_label = ttk.Label(control_frame, text="Готов")
        self.status_label.pack(side=tk.LEFT, padx=10)

        self.progress_var = tk.DoubleVar(value=0)
        ttk.Progressbar(control_frame, variable=self.progress_var, length=200).pack(side=tk.RIGHT, padx=10)

        # --- Строка 2: сохранение кадров ---
        save_frame = ttk.Frame(self, padding=(5, 0, 5, 3))
        save_frame.pack(side=tk.TOP, fill=tk.X)

        ttk.Checkbutton(save_frame, text="Сохранять кадры", variable=self.save_var).pack(side=tk.LEFT, padx=5)

        ttk.Label(save_frame, text="Папка:").pack(side=tk.LEFT, padx=(10, 2))
        ttk.Entry(save_frame, textvariable=self.save_dir_var, width=40).pack(side=tk.LEFT)
        ttk.Button(save_frame, text="Обзор...", command=self._browse_save_dir, width=8).pack(side=tk.LEFT, padx=4)

        self.save_status_label = ttk.Label(save_frame, text="", foreground="gray")
        self.save_status_label.pack(side=tk.LEFT, padx=10)

        axes_frame = ttk.Frame(self, padding=(5, 0, 5, 3))
        axes_frame.pack(side=tk.TOP, fill=tk.X)
        self._create_ionogram_axis_start_entries(axes_frame)

        ttk.Label(axes_frame, text="Макс. высота, км:").pack(side=tk.LEFT, padx=(10, 5))
        height_entry = ttk.Entry(axes_frame, textvariable=self.plot_height_var, width=8)
        height_entry.pack(side=tk.LEFT)
        height_entry.bind("<Return>", self._on_plot_params_change)

        ttk.Label(axes_frame, text="Макс. частота, МГц:").pack(side=tk.LEFT, padx=(10, 5))
        frequency_entry = ttk.Entry(axes_frame, textvariable=self.max_frequency_var, width=8)
        frequency_entry.pack(side=tk.LEFT)
        frequency_entry.bind("<Return>", self._on_plot_params_change)

        ttk.Button(axes_frame, text="Обновить", command=self._on_plot_params_change, width=9).pack(side=tk.LEFT, padx=5)
        self._create_height_selector(self)

        # --- Область графика ---
        canvas_frame = ttk.Frame(self)
        canvas_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.img_label = ttk.Label(canvas_frame)
        self.img_label.pack(fill=tk.BOTH, expand=True)

    def _browse_save_dir(self):
        path = filedialog.askdirectory(title="Выберите папку для сохранения кадров")
        if path:
            self.save_dir_var.set(path)

    def _make_frame_save_path(self, freq_mhz: float) -> str | None:
        """Вернуть путь для сохранения текущего кадра или None если сохранение выключено."""
        if not self.save_var.get():
            return None
        save_dir = self.save_dir_var.get().strip()
        if not save_dir:
            return None
        os.makedirs(save_dir, exist_ok=True)
        filename = f"frame_{self.current_freq_idx:04d}_f{freq_mhz:.2f}MHz.png"
        return os.path.join(save_dir, filename)

    def _make_final_save_path(self) -> str | None:
        """Вернуть путь для сохранения финального кадра без лучей или None."""
        if not self.save_var.get():
            return None
        save_dir = self.save_dir_var.get().strip()
        if not save_dir:
            return None
        os.makedirs(save_dir, exist_ok=True)
        return os.path.join(save_dir, "frame_final_result.png")

    def _build_frequencies(self, max_frequency_mhz: float):
        return np.arange(
            self.frequency_start_mhz,
            max_frequency_mhz + self.frequency_step_mhz * 0.5,
            self.frequency_step_mhz
        ) * 1e6

    def _get_plot_height(self) -> float:
        """Общий верхний предел по высоте для модели и ионограммы."""
        try:
            height = float(self.plot_height_var.get().replace(',', '.'))
        except ValueError as exc:
            raise ValueError("Высота графиков должна быть числом") from exc

        if not np.isfinite(height) or height <= 0:
            raise ValueError("Высота графиков должна быть конечным числом больше 0")

        return height

    def _get_max_frequency(self) -> float:
        """Максимальная частота зондирования для расчёта и оси ионограммы."""
        try:
            max_frequency = float(self.max_frequency_var.get())
        except ValueError as exc:
            raise ValueError("Максимальная частота должна быть числом") from exc

        if not np.isfinite(max_frequency) or max_frequency < self.frequency_start_mhz:
            raise ValueError(
                f"Максимальная частота должна быть не меньше {self.frequency_start_mhz:g} МГц"
            )

        return max_frequency

    def _apply_plot_params(self) -> bool:
        try:
            plot_height = self._get_plot_height()
        except ValueError as e:
            messagebox.showerror("Ошибка", str(e))
            self.plot_height_var.set(f"{self.plot_height:g}")
            return False

        try:
            max_frequency = self._get_max_frequency()
        except ValueError as e:
            messagebox.showerror("Ошибка", str(e))
            self.max_frequency_var.set(f"{self.max_frequency_mhz:g}")
            return False

        if not self._apply_ionogram_axis_starts(max_frequency, plot_height):
            return False

        self.plot_height = plot_height
        self.max_frequency_mhz = max_frequency
        self.frequencies = self._build_frequencies(max_frequency)
        self.ionogram_data = [
            point for point in self.ionogram_data
            if point[0] <= max_frequency
        ]
        if len(self.frequencies):
            self.progress_var.set(min(self.current_freq_idx / len(self.frequencies), 1.0) * 100)
        return True

    def _toggle_animation(self):
        if self.is_running:
            self.is_running = False
            self._cancel_animation_timer()
            self.play_btn.config(text="▶ Старт")
        else:
            if not self._apply_plot_params():
                return
            self.is_running = True
            self.play_btn.config(text="⏸ Пауза")
            self._animate()

    def _animate(self):
        self._animation_timer = None
        if not self.is_running:
            return

        if self.current_freq_idx >= len(self.frequencies):
            self.is_running = False
            self.play_btn.config(text="▶ Старт")
            self.status_label.config(text=f"Готово! Точек: {len(self.ionogram_data)}")
            self._update_display(save_to=self._make_final_save_path())
            return

        self._step()
        self._animation_timer = self.after(self.animation_speed, self._animate)

    def _step_once(self):
        if not self._apply_plot_params():
            return
        self._step()

    def _step(self):
        if self.current_freq_idx >= len(self.frequencies):
            return

        freq = self.frequencies[self.current_freq_idx]
        freq_mhz = freq / 1e6

        current_rays = []
        prev_angle = None
        prev_data = None
        prev_side = None

        trace_ray = self._get_ray_tracer()
        for angle in self.angles:
            data = trace_ray(self.Ne_2D, freq, angle)
            xs, zs, total_dist, travel_time, is_stuck = data
            side = self._ray_side(xs, zs, is_stuck)

            if is_stuck:
                color = 'gray'
                returned = False
            elif side == 'returned':
                color = 'lime'
                returned = True
                self._record_ionogram_point(freq_mhz, total_dist, travel_time)
            else:
                color = 'red'
                returned = False

            # Два соседних луча по разные стороны станции — бисекция
            if prev_side in ('left', 'right') and side in ('left', 'right') and prev_side != side:
                interp = self._bisect_rays(prev_angle, prev_data, angle, data, freq, freq_mhz, depth=0)
                current_rays.extend(interp)

            current_rays.append((xs, zs, color, returned))
            prev_angle = angle
            prev_data = data
            prev_side = side

        self.current_freq_idx += 1

        self.progress_var.set((self.current_freq_idx / len(self.frequencies)) * 100)
        self.status_label.config(text=f"f = {freq_mhz:.1f} МГц | Точек: {len(self.ionogram_data)}")

        save_to = self._make_frame_save_path(freq_mhz)
        self._update_display(current_rays, freq_mhz, save_to=save_to)

        if save_to:
            self.save_status_label.config(text=f"Сохранено: {os.path.basename(save_to)}")

    def _ray_side(self, xs, zs, is_stuck):
        """Определяет, с какой стороны от станции упал луч."""
        sw, sh = self.station_sector
        if is_stuck:
            return 'stuck'
        if zs[-1] < sh and abs(xs[-1]) < sw:
            return 'returned'
        if zs[-1] < sh and xs[-1] < -sw:
            return 'left'
        if zs[-1] < sh and xs[-1] > sw:
            return 'right'
        return 'other'

    def _bisect_rays(self, angle_a, data_a, angle_b, data_b, freq, freq_mhz, depth):
        """
        Рекурсивно бисектирует интервал углов [angle_a, angle_b], где лучи
        прошли по разные стороны станции. Добавляет точки в ионограмму.
        Возвращает список лучей для отображения.
        """
        zs_a = data_a[1]
        zs_b = data_b[1]

        if depth >= 0:
            # avg_height = (max(zs_a) + max(zs_b)) / 2
            # self.ionogram_data.append((freq_mhz, avg_height))
            return []

        interval = angle_b - angle_a
        mid_angles = [angle_a + interval * k / 4 for k in (1, 2, 3)]
        trace_ray = self._get_ray_tracer()
        mid_data = [trace_ray(self.Ne_2D, freq, a) for a in mid_angles]

        display_rays = []
        for xs, zs, dist, travel_time, stuck in mid_data:
            side = self._ray_side(xs, zs, stuck)
            if side == 'returned':
                self._record_ionogram_point(freq_mhz, dist, travel_time)
                display_rays.append((xs, zs, 'lime', True))
            else:
                display_rays.append((xs, zs, 'orange', False))

        # Проверяем все 4 подынтервала на наличие скобки
        all_pts = [(angle_a, data_a)] + list(zip(mid_angles, mid_data)) + [(angle_b, data_b)]
        for i in range(len(all_pts) - 1):
            a_i, d_i = all_pts[i]
            a_j, d_j = all_pts[i + 1]
            s_i = self._ray_side(d_i[0], d_i[1], d_i[4])
            s_j = self._ray_side(d_j[0], d_j[1], d_j[4])
            if s_i in ('left', 'right') and s_j in ('left', 'right') and s_i != s_j:
                display_rays.extend(self._bisect_rays(a_i, d_i, a_j, d_j, freq, freq_mhz, depth + 1))

        return display_rays

    def _update_display(self, current_rays=None, current_freq=None, save_to=None):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        levels = fixed_contour_levels(step=20e10)
        ax1.contourf(self.x, self.z, self.Ne_2D, levels=levels, cmap='plasma', alpha=0.7, extend='both')
        CS = ax1.contour(self.x, self.z, self.Ne_2D, levels=levels, colors='black', linewidths=0.3, alpha=0.5)
        ax1.clabel(CS, inline=True, fontsize=ARTICLE_CONTOUR_FONTSIZE, fmt='%.0e')

        max_idx = np.nanargmax(self.Ne_2D)
        max_z_idx, max_x_idx = np.unravel_index(max_idx, self.Ne_2D.shape)
        max_z = self.z[max_z_idx]
        max_ne = self.Ne_2D[max_z_idx, max_x_idx]
        ax1.axhline(max_z, color='black', linestyle='--', linewidth=2.0, alpha=0.95, zorder=5)
        ax1.annotate(
            f"Nm = {max_ne:.2e} м-3\nВысота = {max_z:.0f} км",
            xy=(self.x.min(), max_z),
            xytext=(8, 8),
            textcoords='offset points',
            fontsize=ARTICLE_ANNOTATION_FONTSIZE,
            color='white',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='black', alpha=0.6, edgecolor='none'),
            zorder=6
        )

        if self.blend_settings.get('enabled'):
            ax1.axvline(self.blend_settings['left'], color='white', linestyle='--', alpha=0.5, linewidth=1)
            ax1.axvline(self.blend_settings['right'], color='white', linestyle='--', alpha=0.5, linewidth=1)

        if current_rays:
            for xs, zs, color, returned in current_rays:
                ax1.plot(xs, zs, color=color, linewidth=2 if returned else 1,
                         alpha=1.0 if returned else 0.5)

        sw, sh = self.station_sector
        ax1.add_patch(plt.Rectangle((-sw, 0), sw * 2, sh,
                                    color='cyan', alpha=0.2, linewidth=1, edgecolor='cyan'))

        ax1.set_xlim(self.x.min(), self.x.max())
        ax1.set_ylim(0, self.plot_height)
        ax1.set_xlabel("Расстояние, км", fontsize=ARTICLE_LABEL_FONTSIZE)
        ax1.set_ylabel("Высота, км", fontsize=ARTICLE_LABEL_FONTSIZE)

        title = "Модель ионосферы"
        if current_freq:
            title += f" | f = {current_freq:.1f} МГц"
        ax1.set_title(title, fontsize=ARTICLE_TITLE_FONTSIZE)
        ax1.grid(True, alpha=0.3)

        # ax1.legend(handles=[
        #     Line2D([0], [0], color='lime', linewidth=2, label='Отражённый'),
        #     Line2D([0], [0], color='orange', linewidth=1, label='Интерполированный возврат'),
        #     Line2D([0], [0], color='red', linewidth=1, label='Прошёл насквозь'),
        #     Line2D([0], [0], color='gray', linewidth=1, label='Застрял'),
        #     plt.Rectangle((0, 0), 1, 1, color='cyan', alpha=0.4, label='Зона станции'),
        # ], loc='upper right', fontsize=8)

        self._plot_ionogram(ax2)

        if current_freq:
            ax2.axvline(current_freq, color='red', linestyle='-', alpha=0.7, linewidth=2,
                        label=f'{current_freq:.1f} МГц')

        ax2.set_xlabel('Частота, МГц', fontsize=ARTICLE_LABEL_FONTSIZE)
        ax2.set_ylabel(self._height_axis_label(), fontsize=ARTICLE_LABEL_FONTSIZE)
        ax2.set_title('Ионограмма', fontsize=ARTICLE_TITLE_FONTSIZE)
        self._set_ionogram_axes(ax2, self.max_frequency_mhz, self.plot_height)
        apply_article_axis_style(ax1, ax2)

        plt.tight_layout()

        if save_to:
            fig.savefig(save_to, dpi=150, bbox_inches='tight')

        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=100)
        buf.seek(0)
        plt.close(fig)

        img = Image.open(buf)
        self.tk_img = ImageTk.PhotoImage(img)
        self.img_label.configure(image=self.tk_img)

    def _reset(self):
        self.is_running = False
        self._cancel_animation_timer()
        self.play_btn.config(text="▶ Старт")
        self.current_freq_idx = 0
        self.ionogram_data = []
        self.progress_var.set(0)
        self.status_label.config(text="Готов")
        self.save_status_label.config(text="")
        self._update_display()

    def _on_speed_change(self, _event=None):
        self.animation_speed = int(self.speed_var.get())

    def _on_height_change(self, _event=None):
        self._on_plot_params_change(_event)

    def _on_plot_params_change(self, _event=None):
        if not self._apply_plot_params():
            return
        self._update_display()


# ============================================================
# Окно анимации смешивания
# ============================================================

class BlendAnimationWindow(IonogramHeightMixin, tk.Toplevel):
    """Окно анимации движения параметров смешивания.

    Состоит из NUM_STEPS внешних шагов (смещение границ).
    Каждый внешний шаг — полная анимация ионограммы (как IonogramAnimationWindow).
    По завершении каждого шага сохраняется финальная картинка (модель + полная ионограмма).
    """

    NUM_STEPS = 10
    IONOGRAM_MAX_FREQUENCY_MHZ = 15.0
    IONOGRAM_MAX_HEIGHT_KM = 800.0

    def __init__(self, parent, app, left_start, left_end, right_start, right_end,
                 frequencies, angles, ray_model, height_method="По времени (ct/2)",
                 *, tracing_method=LEGACY_TRACING):
        super().__init__(parent)
        self.title("Анимация смешивания")
        self.geometry("1400x800")

        self.app = app
        self.left_start = left_start
        self.left_end = left_end
        self.right_start = right_start
        self.right_end = right_end
        self.frequencies = frequencies
        self.angles = angles
        self.ray_model = ray_model
        self.height_method_var = tk.StringVar(value=height_method)
        self.tracing_method_var = tk.StringVar(value=tracing_method)

        # Внешнее состояние (шаг смешивания)
        self.outer_step = 0
        self.is_running = False
        self._animation_timer = None
        self.animation_speed = 50  # мс между кадрами ионограммы

        # Внутреннее состояние (анимация ионограммы)
        self.current_freq_idx = 0
        self.ionogram_data = []
        self.Ne_2D = None
        self.z = None
        self.x = None

        self.station_sector = (30, 10)  # width/2, height

        # Сохранение
        self.save_var = tk.BooleanVar(value=False)
        self.save_dir_var = tk.StringVar(value="")

        self._create_widgets()
        self._load_step_model()

    def _create_widgets(self):
        # --- Строка 1: управление ---
        control_frame = ttk.Frame(self, padding="5")
        control_frame.pack(side=tk.TOP, fill=tk.X)

        self.play_btn = ttk.Button(control_frame, text="▶ Старт", command=self._toggle_animation, width=10)
        self.play_btn.pack(side=tk.LEFT, padx=5)

        ttk.Button(control_frame, text="⏮ Сброс", command=self._reset, width=10).pack(side=tk.LEFT, padx=5)

        ttk.Separator(control_frame, orient='vertical').pack(side=tk.LEFT, fill=tk.Y, padx=10)

        ttk.Label(control_frame, text="Скорость:").pack(side=tk.LEFT, padx=5)
        self.speed_var = tk.StringVar(value="50")
        speed_combo = ttk.Combobox(
            control_frame, textvariable=self.speed_var,
            values=["20", "50", "100", "200"],
            state="readonly", width=6
        )
        speed_combo.pack(side=tk.LEFT)
        speed_combo.bind("<<ComboboxSelected>>", self._on_speed_change)

        ttk.Separator(control_frame, orient='vertical').pack(side=tk.LEFT, fill=tk.Y, padx=10)

        self.outer_status_label = ttk.Label(control_frame, text=f"Шаг 1/{self.NUM_STEPS}")
        self.outer_status_label.pack(side=tk.LEFT, padx=5)

        self.inner_status_label = ttk.Label(control_frame, text="")
        self.inner_status_label.pack(side=tk.LEFT, padx=10)

        prog_frame = ttk.Frame(control_frame)
        prog_frame.pack(side=tk.RIGHT, padx=10)

        ttk.Label(prog_frame, text="Шаги:").pack(side=tk.LEFT)
        self.outer_progress_var = tk.DoubleVar(value=0)
        ttk.Progressbar(prog_frame, variable=self.outer_progress_var, length=100).pack(side=tk.LEFT, padx=2)

        ttk.Label(prog_frame, text="Ионограмма:").pack(side=tk.LEFT, padx=(10, 0))
        self.inner_progress_var = tk.DoubleVar(value=0)
        ttk.Progressbar(prog_frame, variable=self.inner_progress_var, length=100).pack(side=tk.LEFT, padx=2)

        # --- Строка 2: сохранение ---
        save_frame = ttk.Frame(self, padding=(5, 0, 5, 3))
        save_frame.pack(side=tk.TOP, fill=tk.X)

        ttk.Checkbutton(save_frame, text="Сохранять шаги", variable=self.save_var).pack(side=tk.LEFT, padx=5)

        ttk.Label(save_frame, text="Папка:").pack(side=tk.LEFT, padx=(10, 2))
        ttk.Entry(save_frame, textvariable=self.save_dir_var, width=40).pack(side=tk.LEFT)
        ttk.Button(save_frame, text="Обзор...", command=self._browse_save_dir, width=8).pack(side=tk.LEFT, padx=4)

        self.save_status_label = ttk.Label(save_frame, text="", foreground="gray")
        self.save_status_label.pack(side=tk.LEFT, padx=10)

        axes_frame = ttk.Frame(self, padding=(5, 0, 5, 3))
        axes_frame.pack(side=tk.TOP, fill=tk.X)
        self._create_ionogram_axis_start_entries(axes_frame)
        ttk.Button(axes_frame, text="Обновить", command=self._on_plot_params_change, width=9).pack(side=tk.LEFT, padx=5)
        self._create_height_selector(self)

        # --- Область графика ---
        self.img_label = ttk.Label(self)
        self.img_label.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

    def _browse_save_dir(self):
        path = filedialog.askdirectory(title="Выберите папку для сохранения шагов анимации")
        if path:
            self.save_dir_var.set(path)

    def _make_frame_save_path(self, freq_mhz: float) -> str | None:
        """Вернуть путь для сохранения текущего кадра (шаг + частота) или None."""
        if not self.save_var.get():
            return None
        save_dir = self.save_dir_var.get().strip()
        if not save_dir:
            return None
        os.makedirs(save_dir, exist_ok=True)
        left, right = self._current_left_right()
        filename = (
            f"step_{self.outer_step + 1:02d}"
            f"_left{left:+.0f}_right{right:+.0f}"
            f"_frame_{self.current_freq_idx:04d}"
            f"_f{freq_mhz:.2f}MHz.png"
        )
        return os.path.join(save_dir, filename)

    def _make_final_save_path(self) -> str | None:
        """Вернуть путь для сохранения финального кадра без лучей или None."""
        if not self.save_var.get():
            return None
        save_dir = self.save_dir_var.get().strip()
        if not save_dir:
            return None
        os.makedirs(save_dir, exist_ok=True)
        return os.path.join(save_dir, "frame_final_result.png")

    def _current_left_right(self):
        """Вычислить границы для текущего внешнего шага."""
        step = self.outer_step
        left = self.left_start + step * (self.left_end - self.left_start) / self.NUM_STEPS
        right = self.right_start + step * (self.right_end - self.right_start) / self.NUM_STEPS
        return left, right

    def _load_step_model(self):
        """Построить модель ионосферы для текущего внешнего шага и сбросить внутреннюю анимацию."""
        left, right = self._current_left_right()

        base = self.app.blend_settings
        blend_override = {
            'enabled': True,
            'mode': 'center_edges',
            'left': left,
            'right': right,
            'width': base.get('width', 100),
            'method': base.get('method', 'smoothstep'),
            'model_a': base.get('model_a', {'hm': 300, 'H': 100, 'Nm': 1e12}),
            'model_b': base.get('model_b', {'hm': 350, 'H': 100, 'Nm': 4e11}),
        }

        try:
            Ne_2D, composer = self.app._build_model(blend_override=blend_override)
        except Exception as e:
            messagebox.showerror("Ошибка построения модели", str(e))
            return

        self.Ne_2D = Ne_2D
        self.z, self.x = composer.get_coordinate_arrays()

        self.current_freq_idx = 0
        self.ionogram_data = []
        self.inner_progress_var.set(0)
        self.inner_status_label.config(text="")

        self.outer_progress_var.set((self.outer_step / self.NUM_STEPS) * 100)
        self.outer_status_label.config(
            text=f"Шаг {self.outer_step + 1}/{self.NUM_STEPS} | Лев: {left:.0f} км, Прав: {right:.0f} км"
        )

        self._update_display()

    def _toggle_animation(self):
        if self.is_running:
            self.is_running = False
            self._cancel_animation_timer()
            self.play_btn.config(text="▶ Старт")
        else:
            self.is_running = True
            self.play_btn.config(text="⏸ Пауза")
            self._animate()

    def _animate(self):
        self._animation_timer = None
        if not self.is_running:
            return

        if self.current_freq_idx >= len(self.frequencies):
            self.outer_step += 1
            if self.outer_step >= self.NUM_STEPS:
                self.is_running = False
                self.play_btn.config(text="▶ Старт")
                self.outer_progress_var.set(100)
                self.outer_status_label.config(text=f"Готово! {self.NUM_STEPS} шагов завершено")
                self._update_display(save_to=self._make_final_save_path())
                return
            self._load_step_model()

        self._inner_step()
        self._animation_timer = self.after(self.animation_speed, self._animate)

    def _inner_step(self):
        """Один кадр внутренней анимации: трассировка лучей для одной частоты."""
        if self.Ne_2D is None or self.current_freq_idx >= len(self.frequencies):
            return

        freq = self.frequencies[self.current_freq_idx]
        freq_mhz = freq / 1e6

        current_rays = []
        prev_angle = None
        prev_data = None
        prev_side = None

        trace_ray = self._get_ray_tracer()
        for angle in self.angles:
            data = trace_ray(self.Ne_2D, freq, angle)
            xs, zs, total_dist, travel_time, is_stuck = data
            side = self._ray_side(xs, zs, is_stuck)

            if is_stuck:
                color = 'gray'
                returned = False
            elif side == 'returned':
                color = 'lime'
                returned = True
                self._record_ionogram_point(freq_mhz, total_dist, travel_time)
            else:
                color = 'red'
                returned = False

            if prev_side in ('left', 'right') and side in ('left', 'right') and prev_side != side:
                interp = self._bisect_rays(prev_angle, prev_data, angle, data, freq, freq_mhz, depth=0)
                current_rays.extend(interp)

            current_rays.append((xs, zs, color, returned))
            prev_angle = angle
            prev_data = data
            prev_side = side

        self.current_freq_idx += 1

        self.inner_progress_var.set((self.current_freq_idx / len(self.frequencies)) * 100)
        self.inner_status_label.config(text=f"f = {freq_mhz:.1f} МГц | Точек: {len(self.ionogram_data)}")

        save_to = self._make_frame_save_path(freq_mhz)
        self._update_display(current_rays, freq_mhz, save_to=save_to)

        if save_to:
            self.save_status_label.config(text=f"Сохранено: {os.path.basename(save_to)}")

    def _ray_side(self, xs, zs, is_stuck):
        sw, sh = self.station_sector
        if is_stuck:
            return 'stuck'
        if zs[-1] < sh and abs(xs[-1]) < sw:
            return 'returned'
        if zs[-1] < sh and xs[-1] < -sw:
            return 'left'
        if zs[-1] < sh and xs[-1] > sw:
            return 'right'
        return 'other'

    def _bisect_rays(self, angle_a, data_a, angle_b, data_b, freq, freq_mhz, depth):
        if depth >= 0:
            return []

        interval = angle_b - angle_a
        mid_angles = [angle_a + interval * k / 4 for k in (1, 2, 3)]
        trace_ray = self._get_ray_tracer()
        mid_data = [trace_ray(self.Ne_2D, freq, a) for a in mid_angles]

        display_rays = []
        for xs, zs, dist, travel_time, stuck in mid_data:
            side = self._ray_side(xs, zs, stuck)
            if side == 'returned':
                self._record_ionogram_point(freq_mhz, dist, travel_time)
                display_rays.append((xs, zs, 'lime', True))
            else:
                display_rays.append((xs, zs, 'orange', False))

        all_pts = [(angle_a, data_a)] + list(zip(mid_angles, mid_data)) + [(angle_b, data_b)]
        for i in range(len(all_pts) - 1):
            a_i, d_i = all_pts[i]
            a_j, d_j = all_pts[i + 1]
            s_i = self._ray_side(d_i[0], d_i[1], d_i[4])
            s_j = self._ray_side(d_j[0], d_j[1], d_j[4])
            if s_i in ('left', 'right') and s_j in ('left', 'right') and s_i != s_j:
                display_rays.extend(self._bisect_rays(a_i, d_i, a_j, d_j, freq, freq_mhz, depth + 1))

        return display_rays

    def _update_display(self, current_rays=None, current_freq=None, save_to=None):
        if self.Ne_2D is None:
            return

        left, right = self._current_left_right()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        levels = fixed_contour_levels(step=2e11)
        ax1.contourf(self.x, self.z, self.Ne_2D, levels=levels, cmap='plasma', alpha=0.7, extend='both')
        CS = ax1.contour(self.x, self.z, self.Ne_2D, levels=levels, colors='black', linewidths=0.3, alpha=0.5)
        ax1.clabel(CS, inline=True, fontsize=ARTICLE_CONTOUR_FONTSIZE, fmt='%.0e')

        max_idx = np.nanargmax(self.Ne_2D)
        max_z_idx, max_x_idx = np.unravel_index(max_idx, self.Ne_2D.shape)
        max_z = self.z[max_z_idx]
        max_ne = self.Ne_2D[max_z_idx, max_x_idx]
        ax1.axhline(max_z, color='black', linestyle='--', linewidth=2.0, alpha=0.95, zorder=5)
        ax1.annotate(
            f"Nm = {max_ne:.2e} м-3\nВысота = {max_z:.0f} км",
            xy=(self.x.min(), max_z),
            xytext=(8, 8),
            textcoords='offset points',
            fontsize=ARTICLE_ANNOTATION_FONTSIZE,
            color='white',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='black', alpha=0.6, edgecolor='none'),
            zorder=6
        )

        ax1.axvline(left, color='white', linestyle='--', alpha=0.8, linewidth=1.5)
        ax1.axvline(right, color='white', linestyle='--', alpha=0.8, linewidth=1.5)

        if current_rays:
            for xs, zs, color, returned in current_rays:
                ax1.plot(xs, zs, color=color, linewidth=2 if returned else 1,
                         alpha=1.0 if returned else 0.5)

        ax1.set_xlim(self.x.min(), self.x.max())
        ax1.set_ylim(self.z.min(), self.z.max())
        ax1.set_xlabel("Расстояние, км", fontsize=ARTICLE_LABEL_FONTSIZE)
        ax1.set_ylabel("Высота, км", fontsize=ARTICLE_LABEL_FONTSIZE)

        step_str = f"Шаг {self.outer_step + 1}/{self.NUM_STEPS} | Лев={left:.0f}, Прав={right:.0f} км"
        title = f"Модель ионосферы | {step_str}"
        if current_freq:
            title += f" | f = {current_freq:.1f} МГц"
        ax1.set_title(title, fontsize=ARTICLE_TITLE_FONTSIZE)
        ax1.grid(True, alpha=0.3)

        # ax1.legend(handles=[
        #     Line2D([0], [0], color='lime', linewidth=2, label='Отражённый'),
        #     Line2D([0], [0], color='red', linewidth=1, label='Прошёл насквозь'),
        #     Line2D([0], [0], color='gray', linewidth=1, label='Застрял'),
        # ], loc='upper right', fontsize=8)

        self._plot_ionogram(ax2)

        if current_freq:
            ax2.axvline(current_freq, color='red', linestyle='-', alpha=0.7, linewidth=2)

        ax2.set_xlabel('Частота, МГц', fontsize=ARTICLE_LABEL_FONTSIZE)
        ax2.set_ylabel(self._height_axis_label(), fontsize=ARTICLE_LABEL_FONTSIZE)
        ax2.set_title('Ионограмма', fontsize=ARTICLE_TITLE_FONTSIZE)
        self._set_ionogram_axes(ax2, self.IONOGRAM_MAX_FREQUENCY_MHZ, self.IONOGRAM_MAX_HEIGHT_KM)
        apply_article_axis_style(ax1, ax2)

        plt.tight_layout()

        if save_to:
            fig.savefig(save_to, dpi=150, bbox_inches='tight')

        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=100)
        buf.seek(0)
        plt.close(fig)

        img = Image.open(buf)
        self.tk_img = ImageTk.PhotoImage(img)
        self.img_label.configure(image=self.tk_img)

    def _reset(self):
        self.is_running = False
        self._cancel_animation_timer()
        self.play_btn.config(text="▶ Старт")
        self.outer_step = 0
        self.outer_progress_var.set(0)
        self.save_status_label.config(text="")
        self._load_step_model()

    def _on_plot_params_change(self, _event=None):
        if self._apply_ionogram_axis_starts(self.IONOGRAM_MAX_FREQUENCY_MHZ, self.IONOGRAM_MAX_HEIGHT_KM):
            self._update_display()

    def _on_speed_change(self, _event=None):
        self.animation_speed = int(self.speed_var.get())
