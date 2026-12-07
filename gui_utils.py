"""Вспомогательные функции для GUI ионосферы."""

from functools import partial

import numpy as np

from hamiltonian_ray_tracing import trace_ray as trace_ray_hamiltonian


LEGACY_TRACING = "Прежний"
HAMILTONIAN_TRACING = "Гамильтонов (по времени)"
TRACING_METHODS = (LEGACY_TRACING, HAMILTONIAN_TRACING)


def select_ray_tracer(method, ray_model, x, z):
    if method == HAMILTONIAN_TRACING:
        return partial(trace_ray_hamiltonian, x_grid=x, z_grid=z)
    return ray_model.trace_ray


ARTICLE_TITLE_FONTSIZE = 16
ARTICLE_LABEL_FONTSIZE = 16
ARTICLE_TICK_FONTSIZE = 16
ARTICLE_CONTOUR_FONTSIZE = 16
ARTICLE_ANNOTATION_FONTSIZE = 16
ARTICLE_LEGEND_FONTSIZE = 16


def apply_article_axis_style(*axes):
    """Use readable plot typography for exported figures and article screenshots."""
    for ax in axes:
        ax.tick_params(axis='both', labelsize=ARTICLE_TICK_FONTSIZE)


def apply_article_colorbar_style(colorbar):
    """Use readable typography for colorbar labels and ticks."""
    colorbar.ax.tick_params(labelsize=ARTICLE_TICK_FONTSIZE)
    colorbar.ax.yaxis.label.set_size(ARTICLE_LABEL_FONTSIZE)


def fixed_contour_levels(step: float = 1e11, min_level: float = 1e10, max_level: float = 1e12) -> list:
    """Build mostly round manual contour levels while keeping the low 1e10 level."""
    levels = [min_level]
    levels.extend(np.arange(step, max_level, step))
    return [float(level) for level in levels]


def compute_levels(Ne_2D: np.ndarray, n_levels: int = 8) -> list:
    """Автоматически вычислить уровни контуров на основе данных."""
    ne_min = Ne_2D[Ne_2D > 0].min() if (Ne_2D > 0).any() else 1e10
    ne_max = Ne_2D.max()

    if ne_max <= ne_min:
        return [ne_min]

    # Логарифмическая шкала
    log_min = np.log10(max(ne_min, 1e9))
    log_max = np.log10(ne_max)

    levels = np.logspace(log_min, log_max, n_levels)

    # Округляем до "красивых" значений
    nice_levels = []
    for lev in levels:
        exp = np.floor(np.log10(lev))
        mantissa = lev / (10 ** exp)
        if mantissa < 1.5:
            mantissa = 1
        elif mantissa < 3.5:
            mantissa = 2
        elif mantissa < 7.5:
            mantissa = 5
        else:
            mantissa = 10
        nice_levels.append(mantissa * (10 ** exp))

    return sorted(list(set(nice_levels)))
