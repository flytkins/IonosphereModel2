import math
import numpy as np


class RayTracingModel:
    """
    2D Ray Tracing в ионосфере
    (геометрическая оптика, O-mode, без магнитного поля)
    
    Улучшенная версия с плавным поворотом луча вместо резкого отражения.
    Используется уравнение эйконала для градиентной среды.
    """

    def __init__(self, ionosphere_model):
        self.iono = ionosphere_model

        # физические константы
        self.eps0 = 8.854e-12
        self.me = 9.109e-31
        self.e = 1.602e-19

    # ============================
    # Плазменная частота
    # ============================

    def plasma_frequency(self, Ne):
        """
        f_p = 9 * sqrt(Ne)
        Ne в м^-3
        f_p в Hz
        """
        return 9.0 * np.sqrt(np.maximum(Ne, 0))

    # ============================
    # Показатель преломления
    # ============================

    def refractive_index(self, Ne, f):
        """
        n^2 = 1 - (f_p^2 / f^2)
        """
        fp = self.plasma_frequency(Ne)
        n2 = 1.0 - (fp ** 2) / (f ** 2)

        n2[n2 < 0] = 0  # отражение
        return np.sqrt(n2)

    def calculate_group_delay(self, Ne_2D, frequency, xs, zs,
                              x_grid=None, z_grid=None):
        """Время прохождения всей траектории в секундах: t = integral(ds / (c*n)).

        Для используемой модели плазмы без магнитного поля v_g = c*n.
        Координаты и длины заданы в км, c = 299792.458 км/с.
        На сегменте n² считаем линейным: integral(ds/n) = 2*ds/(n0+n1).
        Около отсечки используем n² >= 1e-6, как в trace_ray: это
        численная регуляризация, включая небольшие заходы за отсечку.
        """
        if not np.isfinite(frequency) or frequency <= 0:
            raise ValueError("Частота должна быть положительной и конечной")
        xs = np.asarray(xs, dtype=float)
        zs = np.asarray(zs, dtype=float)
        if xs.ndim != 1 or zs.shape != xs.shape:
            raise ValueError("Координаты луча должны быть одномерными массивами одинаковой длины")
        if len(xs) < 2:
            return 0.0
        nz, nx = Ne_2D.shape
        if x_grid is None:
            x_grid = -500.0 + np.arange(nx) * 10.0
        if z_grid is None:
            z_grid = np.arange(nz) * 10.0
        densities = np.array([
            self.interpolate_Ne(x, z, x_grid, z_grid, Ne_2D)
            for x, z in zip(xs, zs)
        ])
        n = np.sqrt(np.maximum(1.0 - 81.0 * np.maximum(densities, 0.0)
                               / frequency ** 2, 1e-6))
        lengths = np.hypot(np.diff(xs), np.diff(zs))
        return float(np.sum(2.0 * lengths / (n[:-1] + n[1:])) / 299792.458)

    def calculate_ionogram_height(self, Ne_2D, frequency, xs, zs, total_distance,
                                  method="ct/2", x_grid=None, z_grid=None):
        """Высота ионограммы в км; по умолчанию учитывается групповая задержка."""
        if method == "L/2":
            return total_distance / 2.0
        if method == "ct/2":
            delay = self.calculate_group_delay(Ne_2D, frequency, xs, zs,
                                               x_grid, z_grid)
            return 299792.458 * delay / 2.0
        raise ValueError(f"Неизвестный способ расчёта высоты: {method}")

    # ============================
    # Интерполяция Ne (билинейная)
    # ============================

    def interpolate_Ne(self, x, z, lat_grid, h_grid, Ne_2D):
        """
        Билинейная интерполяция электронной плотности
        """
        if x < lat_grid[0] or x > lat_grid[-1]:
            return 0
        if z < h_grid[0] or z > h_grid[-1]:
            return 0

        i = np.searchsorted(lat_grid, x) - 1
        j = np.searchsorted(h_grid, z) - 1

        i = np.clip(i, 0, len(lat_grid) - 2)
        j = np.clip(j, 0, len(h_grid) - 2)

        x1, x2 = lat_grid[i], lat_grid[i + 1]
        z1, z2 = h_grid[j], h_grid[j + 1]

        Q11 = Ne_2D[j, i]
        Q21 = Ne_2D[j, i + 1]
        Q12 = Ne_2D[j + 1, i]
        Q22 = Ne_2D[j + 1, i + 1]

        return (
            Q11 * (x2 - x) * (z2 - z) +
            Q21 * (x - x1) * (z2 - z) +
            Q12 * (x2 - x) * (z - z1) +
            Q22 * (x - x1) * (z - z1)
        ) / ((x2 - x1) * (z2 - z1))

    # ============================
    # Вычисление градиента Ne
    # ============================

    def compute_gradient_Ne(self, i, j, Ne_2D, dx_grid, dz_grid):
        """
        Центральные разности для градиента электронной плотности.
        На границах — односторонние разности.
        """
        nz, nx = Ne_2D.shape

        # Градиент по z (высоте)
        if i == 0:
            dN_dz = (Ne_2D[i + 1, j] - Ne_2D[i, j]) / dz_grid
        elif i >= nz - 1:
            dN_dz = (Ne_2D[nz - 1, j] - Ne_2D[nz - 2, j]) / dz_grid
        else:
            dN_dz = (Ne_2D[i + 1, j] - Ne_2D[i - 1, j]) / (2 * dz_grid)

        # Градиент по x (широте)
        if j == 0:
            dN_dx = (Ne_2D[i, j + 1] - Ne_2D[i, j]) / dx_grid
        elif j >= nx - 1:
            dN_dx = (Ne_2D[i, nx - 1] - Ne_2D[i, nx - 2]) / dx_grid
        else:
            dN_dx = (Ne_2D[i, j + 1] - Ne_2D[i, j - 1]) / (2 * dx_grid)

        return dN_dx, dN_dz

    # ============================
    # Основной метод трассировки (УЛУЧШЕННЫЙ)
    # ============================

    def trace_ray(self, Ne_2D, frequency, launch_angle_deg, launch_coord=(0, 0), step=1.0):
        """
        Трассировка луча с ПЛАВНЫМ поворотом в градиентной среде.

        Физика:
        - Уравнение эйконала: d(n*s)/ds = grad(n)
        - При n → 0 (X → 1) луч плавно разворачивается
        - Нет резкого "отражения" — только непрерывный изгиб

        Параметры:
        -----------
        Ne_2D : ndarray
            2D матрица электронной плотности [nz, nx]
        frequency : float
            Частота в Hz
        launch_angle_deg : float
            Угол запуска от горизонтали в градусах
        launch_coord : tuple
            Начальные координаты (x, z) в км
        step : float
            Базовый шаг интегрирования в км

        Возвращает:
        -----------
        xs, zs : ndarray
            Координаты траектории
        total_distance : float
            Полная длина пути
        travel_time : float
            Время прохождения пути, накопленное в цикле, с
        is_stuck : bool
            True если луч застрял (не вернулся на землю)
        """
        print(f"Трассировка луча: f={frequency/1e6:.2f} МГц, угол={launch_angle_deg}°")

        dx_grid = 10.0  # шаг сетки по x (км)
        dz_grid = 10.0  # шаг сетки по z (км)

        angle_rad = math.radians(launch_angle_deg)

        nz, nx = Ne_2D.shape
        x_min = -500.0
        x_max = x_min + (nx - 1) * dx_grid
        z_min = 0.0
        z_max = (nz - 1) * dz_grid

        # Начальные условия
        x, z = launch_coord
        sx = math.cos(angle_rad)
        sz = math.sin(angle_rad)

        xs = [x]
        zs = [z]
        total_distance = 0.0
        travel_time = 0.0
        max_iterations = 50000
        min_step = 0.05
        max_height_reached = z
        was_descending = False
        c = 299792.458  # Скорость света в вакууме, км/с

        for iteration in range(max_iterations):
            if not (x_min <= x <= x_max and z_min <= z <= z_max):
                break

            ix = (x - x_min) / dx_grid
            iz = z / dz_grid
            i = int(iz)
            j = int(ix)
            if i < 0 or i >= nz - 1 or j < 0 or j >= nx - 1:
                break

            # Билинейная интерполяция Ne
            dz_frac = iz - i
            dx_frac = ix - j
            N00 = Ne_2D[i, j]
            N01 = Ne_2D[i, j + 1]
            N10 = Ne_2D[i + 1, j]
            N11 = Ne_2D[i + 1, j + 1]
            N0 = N00 * (1 - dx_frac) + N01 * dx_frac
            N1 = N10 * (1 - dx_frac) + N11 * dx_frac
            N = N0 * (1 - dz_frac) + N1 * dz_frac
            X = 81.0 * N / (frequency ** 2)

            # Адаптивный шаг по расстоянию
            if X > 0.95:
                current_step = min_step
            elif X > 0.8:
                current_step = step * 0.2
            elif X > 0.5:
                current_step = step * 0.5
            else:
                current_step = step

            n2 = 1.0 - X
            if n2 <= 1e-6:
                # Критическая точка: поворот в сторону меньшей плотности
                n = math.sqrt(1e-6)
                dN_dx, dN_dz = self.compute_gradient_Ne(i, j, Ne_2D, dx_grid, dz_grid)
                coeff = -81.0 / (2.0 * n * frequency ** 2)
                grad_n_x = coeff * dN_dx
                grad_n_z = coeff * dN_dz
                grad_mag = math.hypot(grad_n_x, grad_n_z)
                if grad_mag > 1e-10:
                    escape_x = grad_n_x / grad_mag
                    escape_z = grad_n_z / grad_mag
                    blend = 0.5
                    sx = (1 - blend) * sx + blend * escape_x
                    sz = (1 - blend) * sz + blend * escape_z
                    print("=====================================Совершаем побег===========================")
                    norm = math.hypot(sx, sz)
                    sx /= norm
                    sz /= norm
                x += sx * current_step
                z += sz * current_step
                total_distance += current_step
                group_velocity = c * n
                dt = current_step / group_velocity
                travel_time += dt
                xs.append(x)
                zs.append(z)
                continue

            n = math.sqrt(n2)
            dN_dx, dN_dz = self.compute_gradient_Ne(i, j, Ne_2D, dx_grid, dz_grid)
            coeff = -81.0 / (2.0 * n * frequency ** 2)
            grad_n_x = coeff * dN_dx
            grad_n_z = coeff * dN_dz

            # Обновление направления и нормализация
            sx_new = sx + (grad_n_x / n) * current_step
            sz_new = sz + (grad_n_z / n) * current_step
            norm = math.hypot(sx_new, sz_new)
            if norm > 1e-10:
                sx = sx_new / norm
                sz = sz_new / norm

            x += sx * current_step
            z += sz * current_step
            total_distance += current_step
            group_velocity = c * n
            dt = current_step / group_velocity
            travel_time += dt
            xs.append(x)
            zs.append(z)

            if z > max_height_reached:
                max_height_reached = z
            elif z < max_height_reached - 10:
                was_descending = True
            if z <= 0:
                break
            if abs(x) > 1000 or z > 800:
                break

        is_stuck = (z > 50) and (iteration >= max_iterations - 1 or abs(x) > 900)
        print(f"  → {len(xs)} точек, макс. высота: {max_height_reached:.1f} км, "
              f"финал: ({x:.1f}, {z:.1f}) км")
        return np.array(xs), np.array(zs), total_distance, travel_time, is_stuck

    # ============================
    # Старый метод (для совместимости)
    # ============================

    def trace_ray_old(self, f, launch_angle_deg, step=1.0, max_steps=10000):
        """
        Старая версия трассировки (оставлена для сравнения)
        """
        h_grid, lat_grid, Ne_2D = self.iono.calculate_2D()

        x = 0.0
        h = 0.0

        theta = np.radians(launch_angle_deg)

        dx = np.cos(theta)
        dh = np.sin(theta)

        xs = [x]
        hs = [h]

        for _ in range(max_steps):
            Ne = self.interpolate_Ne(x, h, lat_grid, h_grid, Ne_2D)
            n = self.refractive_index(np.array([Ne]), f)[0]

            if n <= 0:
                break

            x += step * dx
            h += step * dh

            Ne_up = self.interpolate_Ne(x, h + 1, lat_grid, h_grid, Ne_2D)
            n_up = self.refractive_index(np.array([Ne_up]), f)[0]

            dn_dh = (n_up - n)
            dh += -dn_dh * step * 0.01

            xs.append(x)
            hs.append(h)

            if h <= 0:
                break

        return np.array(xs), np.array(hs)
