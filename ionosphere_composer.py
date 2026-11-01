"""
Компоновщик ионосферы — смешивание нескольких слоёв.

IonosphereComposer принимает слои и правила смешивания,
выдаёт итоговую матрицу Ne_2D для трассировки лучей.
"""

import numpy as np
from dataclasses import dataclass
from typing import Literal, Optional, List
from config import GridConfig, BlendConfig
from ionosphere_layer import IonosphereLayer, LayerParams


@dataclass
class HorizontalBlendRule:
    """
    Правило горизонтального смешивания двух слоёв.
    
    Режимы:
    - "left_right": Слой A слева, слой B справа
    - "center_edges": Слой A в центре, слой B по краям
    
    Параметры границ:
    - transition_start, transition_end: границы модели A
    - transition_width: ширина зоны плавного перехода (отсчитывается от границ наружу)
    
    Пример для center_edges (границы -50..50, ширина 100):
        x < -150:        полностью B (края)
        -150 < x < -50:  плавный переход B → A
        -50 < x < 50:    полностью A (центр)
        50 < x < 150:    плавный переход A → B
        x > 150:         полностью B (края)
    """
    
    # Режим смешивания
    mode: Literal["left_right", "center_edges"] = "left_right"
    
    # Границы модели A
    transition_start: float = -50.0   # км, левая граница модели A
    transition_end: float = 50.0      # км, правая граница модели A
    
    # Ширина зоны плавного перехода (отсчитывается от границ наружу)
    transition_width: float = 100.0   # км
    
    # Метод интерполяции
    method: Literal["linear", "smoothstep", "sigmoid", "cosine"] = "smoothstep"
    
    def _interpolate(self, t: np.ndarray) -> np.ndarray:
        """Применить метод интерполяции к нормализованному параметру t ∈ [0, 1]."""
        t = np.clip(t, 0, 1)
        
        if self.method == "linear":
            return t
        elif self.method == "smoothstep":
            return t * t * (3 - 2 * t)
        elif self.method == "sigmoid":
            s = 10 * (t - 0.5)
            return 1 / (1 + np.exp(-s))
        elif self.method == "cosine":
            return (1 - np.cos(t * np.pi)) / 2
        else:
            raise ValueError(f"Неизвестный метод: {self.method}")
    
    def blend_weight(self, x: np.ndarray) -> np.ndarray:
        """
        Вычислить вес слоя B в точках x.
        
        Возвращает:
        -----------
        weight : ndarray
            0 = полностью слой A
            1 = полностью слой B
            между 0 и 1 в зоне перехода
        """
        width = self.transition_width
        left_bound = self.transition_start   # левая граница модели A
        right_bound = self.transition_end    # правая граница модели A
        
        if self.mode == "left_right":
            # Режим Левая/Правая: A слева от границы, B справа
            # Граница = transition_start (transition_end игнорируется)
            # Переход: от (left_bound - width) до left_bound
            #   x < left_bound - width:  полностью A
            #   left_bound - width < x < left_bound: плавный переход A → B
            #   x > left_bound:  полностью B
            
            weights = np.zeros_like(x, dtype=float)
            
            for i, xi in enumerate(x):
                if xi <= left_bound - width:
                    weights[i] = 0.0  # полностью A
                elif xi >= left_bound:
                    weights[i] = 1.0  # полностью B
                else:
                    # Зона перехода: A → B
                    t = (xi - (left_bound - width)) / max(width, 1e-6)
                    weights[i] = self._interpolate(np.array([t]))[0]
            
            return weights
        
        elif self.mode == "center_edges":
            # Режим Центр/Края: A в центре, B по краям
            # Левый переход: от (left_bound - width) до left_bound (B → A)
            # Правый переход: от right_bound до (right_bound + width) (A → B)
            
            weights = np.zeros_like(x, dtype=float)
            
            for i, xi in enumerate(x):
                if xi <= left_bound - width:
                    # Далеко слева — полностью B (края)
                    weights[i] = 1.0
                elif xi <= left_bound:
                    # Зона левого перехода: B → A
                    t = (xi - (left_bound - width)) / max(width, 1e-6)
                    weights[i] = 1.0 - self._interpolate(np.array([t]))[0]
                elif xi <= right_bound:
                    # Центр — полностью A
                    weights[i] = 0.0
                elif xi <= right_bound + width:
                    # Зона правого перехода: A → B
                    t = (xi - right_bound) / max(width, 1e-6)
                    weights[i] = self._interpolate(np.array([t]))[0]
                else:
                    # Далеко справа — полностью B (края)
                    weights[i] = 1.0
            
            return weights
        
        else:
            raise ValueError(f"Неизвестный режим: {self.mode}")
    
    @property
    def center(self) -> float:
        """Центр зоны перехода."""
        return (self.transition_start + self.transition_end) / 2
    
    @property  
    def width(self) -> float:
        """Ширина зоны перехода."""
        return self.transition_end - self.transition_start


class IonosphereComposer:
    """
    Компоновщик ионосферы из нескольких слоёв.
    
    Поддерживает:
    - Два слоя с горизонтальным смешиванием (левый/правый)
    - Различные методы интерполяции в зоне перехода
    
    Пример использования:
    ---------------------
    grid = GridConfig()
    
    # Создаём два слоя с разными параметрами
    layer_left = IonosphereLayer(LayerParams(Nm=1e12, name="День"), grid)
    layer_right = IonosphereLayer(LayerParams(Nm=5e11, name="Ночь"), grid)
    
    # Настраиваем смешивание
    blend_rule = HorizontalBlendRule(
        transition_start=-100,
        transition_end=100,
        method="smoothstep"
    )
    
    # Компонуем
    composer = IonosphereComposer(grid)
    composer.set_layers(layer_left, layer_right)
    composer.set_blend_rule(blend_rule)
    
    Ne_2D = composer.compose()
    """
    
    def __init__(self, grid: GridConfig):
        self.grid = grid
        
        self.layer_left: Optional[IonosphereLayer] = None
        self.layer_right: Optional[IonosphereLayer] = None
        self.blend_rule: Optional[HorizontalBlendRule] = None
        
        # Режим: один слой или смешивание
        self._blend_enabled = False
    
    def set_single_layer(self, layer: IonosphereLayer):
        """Установить единственный слой (без смешивания)."""
        self.layer_left = layer
        self.layer_right = None
        self._blend_enabled = False
    
    def set_layers(self, left: IonosphereLayer, right: IonosphereLayer):
        """Установить два слоя для смешивания."""
        self.layer_left = left
        self.layer_right = right
        self._blend_enabled = True
    
    def set_blend_rule(self, rule: HorizontalBlendRule):
        """Установить правило смешивания."""
        self.blend_rule = rule
    
    def enable_blend(self, enabled: bool = True):
        """Включить/выключить смешивание."""
        if enabled and self.layer_right is None:
            raise ValueError("Для смешивания нужен второй слой")
        self._blend_enabled = enabled
    
    def compose(self) -> np.ndarray:
        """
        Скомпоновать итоговую матрицу Ne_2D.
        
        Возвращает:
        -----------
        Ne_2D : ndarray
            Итоговое распределение плотности (nz, nx)
        """
        if self.layer_left is None:
            raise ValueError("Не задан ни один слой")
        
        # Получаем матрицу левого слоя
        Ne_left = self.layer_left.calculate()
        
        if not self._blend_enabled or self.layer_right is None:
            # Режим одного слоя
            return Ne_left
        
        # Получаем матрицу правого слоя
        Ne_right = self.layer_right.calculate()
        
        # Проверяем совместимость размеров
        if Ne_left.shape != Ne_right.shape:
            raise ValueError(f"Размеры слоёв не совпадают: {Ne_left.shape} vs {Ne_right.shape}")
        
        # Если нет правила смешивания — используем по умолчанию
        if self.blend_rule is None:
            self.blend_rule = HorizontalBlendRule()
        
        # Создаём массив координат x
        x = np.arange(self.grid.x_min, self.grid.x_max + self.grid.dx, self.grid.dx)
        
        # Вычисляем веса для каждого столбца
        weights = self.blend_rule.blend_weight(x)  # shape: (nx,)
        
        # Расширяем веса для broadcasting: (1, nx)
        weights_2d = weights[np.newaxis, :]
        
        # Смешиваем: Ne = (1-w)*Ne_left + w*Ne_right
        Ne_2D = (1 - weights_2d) * Ne_left + weights_2d * Ne_right
        
        return Ne_2D
    
    def get_coordinate_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Получить массивы координат (z, x)."""
        z = np.arange(self.grid.z_min, self.grid.z_max + self.grid.dz, self.grid.dz)
        x = np.arange(self.grid.x_min, self.grid.x_max + self.grid.dx, self.grid.dx)
        return z, x
    
    def get_blend_profile(self) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """
        Получить профиль смешивания (для визуализации).
        
        Возвращает:
        -----------
        x, weights : ndarray, ndarray
            Координаты и веса слоя B
        """
        if not self._blend_enabled or self.blend_rule is None:
            return None
        
        x = np.arange(self.grid.x_min, self.grid.x_max + self.grid.dx, self.grid.dx)
        weights = self.blend_rule.blend_weight(x)
        
        return x, weights
    
    def summary(self) -> str:
        """Текстовое описание текущей конфигурации."""
        lines = ["=== Конфигурация Composer ==="]
        
        if self.layer_left:
            lines.append(f"Слой A (левый): {self.layer_left}")
        else:
            lines.append("Слой A: не задан")
        
        if self._blend_enabled and self.layer_right:
            lines.append(f"Слой B (правый): {self.layer_right}")
            if self.blend_rule:
                lines.append(f"Смешивание: {self.blend_rule.method}")
                lines.append(f"  Переход: [{self.blend_rule.transition_start}, "
                           f"{self.blend_rule.transition_end}] км")
        else:
            lines.append("Смешивание: отключено")
        
        return "\n".join(lines)


def demo_blend_methods():
    """Демонстрация различных методов смешивания."""
    import matplotlib.pyplot as plt
    
    x = np.linspace(-200, 200, 401)
    
    methods = ["linear", "smoothstep", "sigmoid", "cosine"]
    
    plt.figure(figsize=(10, 6))
    
    for method in methods:
        rule = HorizontalBlendRule(
            transition_start=-100,
            transition_end=100,
            method=method
        )
        weights = rule.blend_weight(x)
        plt.plot(x, weights, label=method, linewidth=2)
    
    plt.axvline(-100, color='gray', linestyle='--', alpha=0.5)
    plt.axvline(100, color='gray', linestyle='--', alpha=0.5)
    plt.xlabel('x, км')
    plt.ylabel('Вес слоя B')
    plt.title('Методы интерполяции при смешивании')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('blend_methods.png', dpi=150)
    print("Сохранено: blend_methods.png")


if __name__ == "__main__":
    from config import GridConfig
    
    # Тест смешивания
    grid = GridConfig()
    
    # Слой "день" — высокая плотность
    params_day = LayerParams(hm=300, Nm=1e12, name="День")
    layer_day = IonosphereLayer(params_day, grid)
    
    # Слой "ночь" — низкая плотность, другая высота максимума
    params_night = LayerParams(hm=350, Nm=3e11, name="Ночь")
    layer_night = IonosphereLayer(params_night, grid)
    
    # Компоновщик
    composer = IonosphereComposer(grid)
    composer.set_layers(layer_day, layer_night)
    composer.set_blend_rule(HorizontalBlendRule(
        transition_start=-100,
        transition_end=100,
        method="smoothstep"
    ))
    
    print(composer.summary())
    
    Ne = composer.compose()
    print(f"\nИтоговая матрица: {Ne.shape}")
    print(f"Макс. плотность: {Ne.max():.2e}")
    
    # Демо методов
    demo_blend_methods()
