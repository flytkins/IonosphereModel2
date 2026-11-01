"""
Конфигурация симуляции ионосферы.

Этот модуль содержит все глобальные параметры:
- Размеры расчётной области
- Разрешение сетки
- Физические константы
- Параметры по умолчанию для слоёв
"""

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class GridConfig:
    """Параметры расчётной сетки."""
    
    # Границы по горизонтали (широта/расстояние), км
    x_min: float = -500.0
    x_max: float = 500.0
    
    # Границы по вертикали (высота), км
    z_min: float = 0.0
    z_max: float = 1000.0
    
    # Шаг сетки, км
    dx: float = 10.0
    dz: float = 10.0
    
    @property
    def nx(self) -> int:
        """Количество точек по x."""
        return int((self.x_max - self.x_min) / self.dx) + 1
    
    @property
    def nz(self) -> int:
        """Количество точек по z."""
        return int((self.z_max - self.z_min) / self.dz) + 1
    
    @property
    def shape(self) -> tuple[int, int]:
        """Размерность матрицы (nz, nx)."""
        return (self.nz, self.nx)


@dataclass
class LayerDefaults:
    """Параметры слоя F2 по умолчанию."""
    
    # Параметры профиля Чепмена
    hm: float = 300.0      # высота максимума, км
    H: float = 200.0       # полутолщина (scale height), км
    Nm: float = 1e12       # максимальная плотность, м⁻³
    
    # Параметры функции горизонтального сдвига
    shift_center: float = 0.0      # центр неоднородности, км
    shift_width: float = 100.0     # ширина неоднородности, км
    shift_strength: float = 1.0    # коэффициент усиления
    shift_max: float = 0.5         # максимальный сдвиг
    shift_min: float = 0.05        # минимальный сдвиг
    side_balance: float = 1.0      # баланс сторон
    
    # Метод расчёта сдвига
    balance_method: Literal["tanh", "gaussian_coef", "sigmoid"] = "tanh"


@dataclass
class BlendConfig:
    """Параметры смешивания слоёв."""
    
    # Тип смешивания
    blend_axis: Literal["horizontal", "vertical"] = "horizontal"
    
    # Границы зоны перехода (для horizontal — по x, для vertical — по z)
    transition_start: float = -50.0   # начало плавного перехода, км
    transition_end: float = 50.0      # конец плавного перехода, км
    
    # Метод интерполяции в зоне перехода
    blend_method: Literal["linear", "smoothstep", "sigmoid"] = "smoothstep"
    
    @property
    def transition_center(self) -> float:
        """Центр зоны перехода."""
        return (self.transition_start + self.transition_end) / 2
    
    @property
    def transition_width(self) -> float:
        """Ширина зоны перехода."""
        return self.transition_end - self.transition_start


@dataclass 
class RayTracingConfig:
    """Параметры трассировки лучей."""
    
    # Частота по умолчанию, МГц
    default_frequency_mhz: float = 5.0
    ionogram_frequency_step_mhz: float = 0.1
    
    # Углы запуска по умолчанию
    angle_min: float = 70.0
    angle_max: float = 110.0
    angle_count: int = 5
    
    # Параметры интегрирования
    base_step: float = 1.0       # базовый шаг, км
    min_step: float = 0.05       # минимальный шаг около критической точки
    max_iterations: int = 50000


@dataclass
class SimulationConfig:
    """
    Главный конфигурационный объект.
    
    Объединяет все настройки симуляции в одном месте.
    
    Пример использования:
    ---------------------
    config = SimulationConfig()
    config.grid.dx = 5.0  # более мелкая сетка
    config.layer_defaults.Nm = 2e12  # большая плотность
    """
    
    grid: GridConfig = field(default_factory=GridConfig)
    layer_defaults: LayerDefaults = field(default_factory=LayerDefaults)
    blend: BlendConfig = field(default_factory=BlendConfig)
    ray_tracing: RayTracingConfig = field(default_factory=RayTracingConfig)
    
    def __post_init__(self):
        """Валидация после инициализации."""
        self._validate()
    
    def _validate(self):
        """Проверка корректности параметров."""
        if self.grid.x_min >= self.grid.x_max:
            raise ValueError("x_min должен быть меньше x_max")
        if self.grid.z_min >= self.grid.z_max:
            raise ValueError("z_min должен быть меньше z_max")
        if self.grid.dx <= 0 or self.grid.dz <= 0:
            raise ValueError("Шаг сетки должен быть положительным")
        if self.layer_defaults.Nm <= 0:
            raise ValueError("Плотность Nm должна быть положительной")
        if self.ray_tracing.ionogram_frequency_step_mhz <= 0:
            raise ValueError("Шаг зондирования должен быть положительным")
    
    def summary(self) -> str:
        """Текстовое описание конфигурации."""
        return f"""
=== Конфигурация симуляции ===
Сетка: {self.grid.nx} × {self.grid.nz} точек
       x: [{self.grid.x_min}, {self.grid.x_max}] км (шаг {self.grid.dx} км)
       z: [{self.grid.z_min}, {self.grid.z_max}] км (шаг {self.grid.dz} км)
       
Слой F2: hm={self.layer_defaults.hm} км, H={self.layer_defaults.H} км
         Nm={self.layer_defaults.Nm:.2e} м⁻³

Смешивание: {self.blend.blend_axis}, метод={self.blend.blend_method}
            переход: [{self.blend.transition_start}, {self.blend.transition_end}] км

Ray tracing: f={self.ray_tracing.default_frequency_mhz} МГц
             ionogram df={self.ray_tracing.ionogram_frequency_step_mhz} МГц
             углы: {self.ray_tracing.angle_min}°–{self.ray_tracing.angle_max}°
"""


# Глобальный экземпляр по умолчанию
DEFAULT_CONFIG = SimulationConfig()


if __name__ == "__main__":
    # Тест конфигурации
    config = SimulationConfig()
    print(config.summary())
    
    # Пример модификации
    config.grid.dx = 5.0
    config.layer_defaults.Nm = 2e12
    print(f"\nПосле изменений: сетка {config.grid.shape}")
