import numpy as np
from chapman_model import get_Ne_X


class IonosphereModel:
    def __init__(self):
        self.default_params = {
            'profile_model': 'parabolic',
            'solar_zenith_deg': 0.0,
            'center': 0,
            'side_balance': 1,
            'balance_method': 'tanh',
            'width': 100,
            'max_shift': 0.5,
            'min_shift': 0.05,
            'strength': 1.0,
            'hm': 200,
            'H': 100,
            'Nm': 1e12
        }

        self.params = self.default_params.copy()

    # ================= ФИЗИКА =================

    def get_N(self, h):
        Nm = self.params['Nm']
        hm = self.params['hm']
        H = self.params['H']
        if self.params['profile_model'] == 'chapman':
            return get_Ne_X(h, hm, Nm, H, np.deg2rad(self.params['solar_zenith_deg']))
        if self.params['profile_model'] != 'parabolic':
            raise ValueError(f"Неизвестная модель: {self.params['profile_model']}")

        N = Nm * ((2 * (h - hm) / (H)) - ((h - hm) / (H)) ** 2)
        N[N < 0] = 0
        return N

    def shift_func_exp(self, x):
        center = self.params['center']
        width = self.params['width']
        max_shift = self.params['max_shift']
        min_shift = self.params['min_shift']

        dx = x - center
        if x < center:
            return max_shift * np.exp(-(dx / width) ** 2) + min_shift
        else:
            return max_shift * np.exp(-(dx / width) ** 2) + min_shift

    def shift_func_exp_coef(self, x):
        center = self.params['center']
        width = self.params['width']
        max_shift = self.params['max_shift']
        min_shift = self.params['min_shift']
        side_balance = self.params['side_balance']

        dx = x - center
        if x < center:
            return max_shift * np.exp(-(dx / width) ** 2) + min_shift
        else:
            return max_shift * side_balance * np.exp(-(dx / width) ** 2) + min_shift + (max_shift - max_shift * side_balance)

    def shift_func_exp2(self, x):
        center = self.params['center']
        width = self.params['width']
        max_shift = self.params['max_shift']
        min_shift = self.params['min_shift']
        side_balance = self.params['side_balance']

        dx = x - center
        base = max_shift * np.exp(-(dx / width) ** 2) + min_shift

        asym = 1 + side_balance * np.tanh(dx / width)

        return base * asym

    def shift_func_warped(self, x):
        """
        Асимметрия через нелинейное искажение оси X
        """
        center = self.params['center']
        width = self.params['width']
        max_shift = self.params['max_shift']
        min_shift = self.params['min_shift']
        asymmetry = self.params.get('side_balance', 1.0)  # >1 - правая шире, <1 - левая шире

        dx = x - center

        # Искажаем ось: разные масштабы для положительных и отрицательных dx
        # Используем плавную функцию для непрерывности производной
        warped_dx = dx * (1 + (asymmetry - 1) * (np.tanh(dx / width) + 1) / 2)

        return max_shift * np.exp(-(warped_dx / width) ** 2) + min_shift

    def shift_func_asymmetric_height(self, x):
        """
        Разная высота для левой и правой стороны
        """
        center = self.params['center']
        width = self.params['width']
        max_shift = self.params['max_shift']
        min_shift = self.params['min_shift']
        height_ratio = self.params.get('height_ratio', 1.0)  # >1 - правая выше, <1 - левая выше

        dx = x - center

        # Плавно меняем высоту в зависимости от знака dx
        # Используем сигмоиду для плавного перехода
        t = dx / (width * 0.5)  # масштаб перехода
        weight = 1 / (1 + np.exp(-t))  # от 0 до 1

        # height = левая_высота * (1-weight) + правая_высота * weight
        # но чтобы max_shift оставался максимальным, нужна нормировка
        left_height = max_shift
        right_height = max_shift * height_ratio

        effective_max = left_height * (1 - weight) + right_height * weight

        return effective_max * np.exp(-(dx / width) ** 2) + min_shift

    def shift_func_exp3(self, x):
        center = self.params['center']
        width = self.params['width']
        max_shift = self.params['max_shift']
        min_shift = self.params['min_shift']
        side_balance = self.params['side_balance']

        dx = x - center
        base = max_shift * np.exp(-(dx / width) ** 2) + min_shift

        asym = 1 + side_balance * np.tanh(dx / width)

        return base * asym

    def calculate_2D(self):
        h = np.arange(0, 700, 10)
        lat = np.arange(-500, 500, 10)

        strength = self.params['strength']
        side_balance = self.params['side_balance']
        center = self.params['center']
        balance_method = self.params['balance_method']

        Ne_h = self.get_N(h)
        Ne_2D = np.zeros((len(h), len(lat)))
        print(side_balance)
        if balance_method == "tanh":
            for i, x in enumerate(lat):
                shift = -strength * self.shift_func_exp3(x)
                Ne_2D[:, i] = Ne_h * (1 + shift)

        if balance_method == "gaussian coef":
            for i, x in enumerate(lat):
                shift = -strength * self.shift_func_exp_coef(x)
                Ne_2D[:, i] = Ne_h * (1 + shift)

        return h, lat, Ne_2D

    # ================= СЕРВИС =================

    def update_params(self, new_params: dict):
        self.params.update(new_params)

    def reset(self):
        self.params = self.default_params.copy()
