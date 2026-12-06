"""
Модель одного слоя ионосферы.

IonosphereLayer — изолированный слой со своими параметрами.
Может генерировать 1D профиль N(h) или 2D матрицу N(x, h).
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Callable, Optional, Literal
from config import GridConfig, LayerDefaults
from chapman_model import get_Ne_X


@dataclass
class LayerParams:
    """
    Параметры одного слоя ионосферы.
    
    Все параметры можно менять независимо для каждого слоя.
    """
    
    # === Профиль по высоте ===
    hm: float = 300.0      # высота максимума, км
    H: float = 100.0       # полутолщина, км  
    Nm: float = 1e12       # максимальная плотность, м⁻³
    
    # === Горизонтальная неоднородность ===
    shift_center: float = 0.0      # центр, км
    shift_width: float = 100.0     # ширина, км
    shift_strength: float = 1.0    # усиление
    shift_max: float = 0.5         # макс. сдвиг
    shift_min: float = 0.05        # мин. сдвиг
    side_balance: float = 1.0      # асимметрия
    
    # === Метод расчёта ===
    balance_method: Literal["tanh", "gaussian_coef", "sigmoid"] = "tanh"
    
    # === Имя слоя (для GUI) ===
    name: str = "F2"
    profile_model: Literal["parabolic", "chapman"] = "parabolic"
    solar_zenith_deg: float = 0.0
    
    @classmethod
    def from_defaults(cls, defaults: LayerDefaults, name: str = "F2") -> "LayerParams":
        """Создать из объекта LayerDefaults."""
        return cls(
            hm=defaults.hm,
            H=defaults.H,
            Nm=defaults.Nm,
            shift_center=defaults.shift_center,
            shift_width=defaults.shift_width,
            shift_strength=defaults.shift_strength,
            shift_max=defaults.shift_max,
            shift_min=defaults.shift_min,
            side_balance=defaults.side_balance,
            balance_method=defaults.balance_method,
            name=name
        )
    
    def copy(self, **overrides) -> "LayerParams":
        """Создать копию с изменёнными параметрами."""
        import dataclasses
        return dataclasses.replace(self, **overrides)


class IonosphereLayer:
    """
    Один слой ионосферы.
    
    Генерирует распределение электронной плотности N(x, z)
    на основе параметров слоя и конфигурации сетки.
    
    Пример использования:
    ---------------------
    grid = GridConfig()
    params = LayerParams(hm=300, Nm=1e12)
    layer = IonosphereLayer(params, grid)
    
    Ne_2D = layer.calculate()
    """
    
    def __init__(self, params: LayerParams, grid: GridConfig):
        self.params = params
        self.grid = grid
        
        # Кэш для оптимизации
        self._cached_Ne: Optional[np.ndarray] = None
        self._cache_valid = False
    
    # ==========================================
    # Вертикальный профиль N(h)
    # ==========================================
    
    def vertical_profile(self, h: np.ndarray) -> np.ndarray:
        """
        Параболический профиль или профиль Чепмена с солнечным углом.
        
        Параметры:
        ----------
        h : ndarray
            Массив высот, км
            
        Возвращает:
        -----------
        N : ndarray
            Электронная плотность, м⁻³
        """
        Nm = self.params.Nm
        hm = self.params.hm
        H = self.params.H
        if self.params.profile_model == "chapman":
            return get_Ne_X(h, hm, Nm, H, np.deg2rad(self.params.solar_zenith_deg))
        if self.params.profile_model != "parabolic":
            raise ValueError(f"Неизвестная модель: {self.params.profile_model}")
        
        z = (h - hm) / H
        N = Nm * (2 * z - z ** 2)
        N[N < 0] = 0
        
        return N
    
    # ==========================================
    # Функции горизонтального сдвига
    # ==========================================
    
    def _shift_tanh(self, x: float) -> float:
        """Сдвиг с асимметрией через tanh."""
        p = self.params
        dx = x - p.shift_center
        
        base = p.shift_max * np.exp(-(dx / p.shift_width) ** 2) + p.shift_min
        asym = 1 + p.side_balance * np.tanh(dx / p.shift_width)
        
        return base * asym
    
    def _shift_gaussian_coef(self, x: float) -> float:
        """Сдвиг с коэффициентом для правой стороны."""
        p = self.params
        dx = x - p.shift_center
        
        if x < p.shift_center:
            return p.shift_max * np.exp(-(dx / p.shift_width) ** 2) + p.shift_min
        else:
            base = p.shift_max * p.side_balance * np.exp(-(dx / p.shift_width) ** 2)
            offset = p.shift_min + (p.shift_max - p.shift_max * p.side_balance)
            return base + offset
    
    def _shift_sigmoid(self, x: float) -> float:
        """Сдвиг с сигмоидальной асимметрией."""
        p = self.params
        dx = x - p.shift_center
        
        # Сигмоида для плавного перехода высоты
        t = dx / (p.shift_width * 0.5)
        weight = 1 / (1 + np.exp(-t))
        
        left_height = p.shift_max
        right_height = p.shift_max * p.side_balance
        effective_max = left_height * (1 - weight) + right_height * weight
        
        return effective_max * np.exp(-(dx / p.shift_width) ** 2) + p.shift_min
    
    def shift_function(self, x: float) -> float:
        """
        Вычислить сдвиг плотности в точке x.
        
        Метод определяется параметром balance_method.
        """
        method = self.params.balance_method
        
        if method == "tanh":
            return self._shift_tanh(x)
        elif method == "gaussian_coef":
            return self._shift_gaussian_coef(x)
        elif method == "sigmoid":
            return self._shift_sigmoid(x)
        else:
            raise ValueError(f"Неизвестный метод: {method}")
    
    # ==========================================
    # Генерация 2D матрицы
    # ==========================================
    
    def calculate(self, force_recalc: bool = False) -> np.ndarray:
        """
        Вычислить 2D распределение N(x, z).
        
        Параметры:
        ----------
        force_recalc : bool
            Принудительный пересчёт (игнорировать кэш)
            
        Возвращает:
        -----------
        Ne_2D : ndarray
            Матрица плотности размером (nz, nx)
        """
        if self._cache_valid and not force_recalc:
            return self._cached_Ne
        
        # Создаём массивы координат
        z = np.arange(self.grid.z_min, self.grid.z_max + self.grid.dz, self.grid.dz)
        x = np.arange(self.grid.x_min, self.grid.x_max + self.grid.dx, self.grid.dx)
        
        # Вертикальный профиль
        Ne_h = self.vertical_profile(z)
        
        # 2D матрица с горизонтальной неоднородностью
        Ne_2D = np.zeros((len(z), len(x)))
        
        strength = self.params.shift_strength
        
        for i, xi in enumerate(x):
            shift = -strength * self.shift_function(xi)
            Ne_2D[:, i] = Ne_h * (1 + shift)
        
        # Для параболы сохраняем прежнее ограничение; ночная формула Чепмена
        # возвращается буквально, включая возможные отрицательные значения.
        if self.params.profile_model == "parabolic":
            Ne_2D[Ne_2D < 0] = 0
        
        # Кэшируем
        self._cached_Ne = Ne_2D
        self._cache_valid = True
        
        return Ne_2D
    
    def invalidate_cache(self):
        """Сбросить кэш (вызывать при изменении параметров)."""
        self._cache_valid = False
    
    def update_params(self, **kwargs):
        """
        Обновить параметры слоя.
        
        Пример:
        -------
        layer.update_params(Nm=2e12, hm=350)
        """
        for key, value in kwargs.items():
            if hasattr(self.params, key):
                setattr(self.params, key, value)
            else:
                raise KeyError(f"Неизвестный параметр: {key}")
        
        self.invalidate_cache()
    
    # ==========================================
    # Вспомогательные методы
    # ==========================================
    
    def get_coordinate_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Получить массивы координат (z, x)."""
        z = np.arange(self.grid.z_min, self.grid.z_max + self.grid.dz, self.grid.dz)
        x = np.arange(self.grid.x_min, self.grid.x_max + self.grid.dx, self.grid.dx)
        return z, x
    
    def critical_frequency(self) -> float:
        """
        Критическая частота слоя (foF2), МГц.
        
        f_c = 9 * sqrt(Nm) [Гц] → f_c / 1e6 [МГц]
        """
        return 9.0 * np.sqrt(self.params.Nm) / 1e6
    
    def __repr__(self) -> str:
        p = self.params
        return (f"IonosphereLayer('{p.name}': hm={p.hm} км, "
                f"Nm={p.Nm:.2e} м⁻³, foF2={self.critical_frequency():.2f} МГц)")


if __name__ == "__main__":
    # Тест
    from config import GridConfig
    
    grid = GridConfig()
    params = LayerParams(hm=300, H=100, Nm=1e12, name="Test F2")
    
    layer = IonosphereLayer(params, grid)
    print(layer)
    
    Ne = layer.calculate()
    print(f"Матрица: {Ne.shape}, макс: {Ne.max():.2e}")
