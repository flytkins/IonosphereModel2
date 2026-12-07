"""Трассировка лучей по групповой задержке в немагнитной плазме."""

from bisect import bisect_right
from math import cos, hypot, radians, sin, sqrt

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator


LIGHT_SPEED_KM_S = 299792.458
MAX_GROUP_PATH_KM = 10_000.0
GRID_EDGE_TOLERANCE_KM = 1e-8


def trace_ray(Ne_2D, frequency, launch_angle_deg, launch_coord=(0, 0), step=10.0,
              *, x_grid, z_grid):
    """Возвращает x, z, длину пути, время в секундах и признак невозврата.

    Независимая переменная u = c*t измеряется в км, step ограничивает шаг по u.
    Компоненты p = n*ŝ интегрируются и при n = 0, без нормализации направления.
    """
    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError("Частота должна быть положительной и конечной")
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Шаг должен быть положительным и конечным")
    x_grid = np.asarray(x_grid, dtype=float)
    z_grid = np.asarray(z_grid, dtype=float)
    x_spacing = np.diff(x_grid)
    z_spacing = np.diff(z_grid)
    if (Ne_2D.shape != (len(z_grid), len(x_grid))
            or not len(x_spacing) or not len(z_spacing)
            or not np.all(np.isfinite(x_spacing) & (x_spacing > 0))
            or not np.all(np.isfinite(z_spacing) & (z_spacing > 0))):
        raise ValueError("Координаты расчётной сетки должны возрастать и соответствовать матрице плотности")

    x0, z0 = launch_coord
    xmin, xmax = x_grid[0], x_grid[-1]
    zmin, zmax = z_grid[0], z_grid[-1]
    angle = radians(launch_angle_deg)
    if not (xmin <= x0 <= xmax and 0 <= z0 <= zmax) or (z0 == 0 and sin(angle) <= 0):
        return np.array([x0]), np.array([z0]), 0.0, 0.0, True

    plasma_factor = 81.0 / frequency**2
    # Непрерывная производная по x нужна лучам, идущим вдоль границы ячеек.
    # PCHIP сохраняет значения и локальные экстремумы плотности в узлах.
    horizontal_coefficients = PchipInterpolator(x_grid, Ne_2D, axis=1).c

    def density_and_gradient(x, z):
        # У нижней границы используем постоянное по z продолжение первого ряда.
        i = min(max(bisect_right(z_grid, z) - 1, 0), len(z_spacing) - 1)
        j = min(max(bisect_right(x_grid, x) - 1, 0), len(x_spacing) - 1)
        dz = z_spacing[i]
        offset = x - x_grid[j]
        fz = (max(z, zmin) - z_grid[i]) / dz
        a, b, c, d = horizontal_coefficients[:, j, i:i + 2]
        lower, upper = ((a * offset + b) * offset + c) * offset + d
        slope_lower, slope_upper = (3 * a * offset + 2 * b) * offset + c
        density = lower + fz * (upper - lower)
        dndx = slope_lower + fz * (slope_upper - slope_lower)
        dndz = (upper - lower) / dz if z >= zmin else 0.0
        return density, dndx, dndz

    initial_density, _, _ = density_and_gradient(x0, z0)
    initial_n_squared = 1 - plasma_factor * initial_density
    if initial_n_squared <= 0:
        return np.array([x0]), np.array([z0]), 0.0, 0.0, True
    initial_n = sqrt(initial_n_squared)

    def derivatives(_u, state):
        x, z, px, pz, _length = state
        _, dndx, dndz = density_and_gradient(x, z)
        return px, pz, -0.5 * plasma_factor * dndx, -0.5 * plasma_factor * dndz, hypot(px, pz)

    def ground(_u, state):
        return state[1]

    def grid_edge(_u, state):
        x, z = state[:2]
        # Луч может идти вдоль самой границы сетки.
        return min(x - xmin, xmax - x, zmax - z) + GRID_EDGE_TOLERANCE_KM

    for event in (ground, grid_edge):
        event.terminal = True
        event.direction = -1

    initial_px = 0.0 if launch_angle_deg == 90 else initial_n * cos(angle)
    solution = solve_ivp(
        derivatives, (0.0, MAX_GROUP_PATH_KM),
        (x0, z0, initial_px, initial_n * sin(angle), 0.0),
        events=(ground, grid_edge),
        max_step=min(step, x_spacing.min(), z_spacing.min()),
        rtol=1e-8, atol=1e-9,
    )
    xs, zs, _, _, length = solution.y
    returned = solution.t_events[0].size > 0
    return xs, zs, float(length[-1]), float(solution.t[-1] / LIGHT_SPEED_KM_S), not returned
