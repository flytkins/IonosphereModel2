"""Профиль Чепмена по заданной дневной и ночной формулам."""

import numpy as np


def get_Ne_X(h, h_max, Ne_max, H, X):
    """Концентрация: высоты и H в км, Ne_max в м⁻³, X в радианах.

    H — шкала высоты однородной атмосферы. Ночная ветвь воспроизводит
    исходную формулу, включая возможные отрицательные значения.
    """
    if not np.all(np.isfinite([h_max, Ne_max, H, X])):
        raise ValueError("Параметры Чепмена должны быть конечными числами")
    if H <= 0 or Ne_max <= 0:
        raise ValueError("Шкала атмосферы и максимум концентрации должны быть положительными")
    if not 0 <= X <= np.pi:
        raise ValueError("Зенитный угол солнца должен быть от 0 до 180°")
    h = np.asarray(h, dtype=float)
    Z = (h - h_max) / H
    # При больших отрицательных Z внутренний exp может переполниться;
    # результирующая дневная концентрация при этом стремится к нулю.
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        if X < np.pi / 2:
            result = Ne_max * np.exp(0.5 * (1 - Z - np.exp(-Z) / np.cos(X)))
        else:
            # Предел дневного профиля при X -> pi/2 равен нулю.
            Ne_day_sym = (np.zeros_like(h) if X == np.pi / 2 else
                          get_Ne_X(h, h_max, Ne_max, H, np.pi - X))
            X_p = (6371 + h) / H
            night_term = np.sqrt(np.sin(X)) * np.exp(X_p * (1 - np.sin(X)))
            result = night_term - Ne_day_sym
    if not np.all(np.isfinite(result)):
        raise ValueError("Переполнение формулы Чепмена: измените шкалу атмосферы или угол")
    return result
