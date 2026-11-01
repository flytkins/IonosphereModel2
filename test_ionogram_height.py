"""Проверки высоты ионограммы на аналитически известных профилях."""

import unittest

import numpy as np

from ray_tracing_model import RayTracingModel


class IonogramHeightTests(unittest.TestCase):
    def setUp(self):
        self.model = RayTracingModel(None)
        self.frequency = 5e6
        self.x = np.array([-10.0, 10.0])
        self.z = np.array([0.0, 100.0])
        self.xs = np.array([0.0, 0.0, 0.0])
        self.zs = np.array([0.0, 100.0, 0.0])

    def height(self, density, method="ct/2"):
        return self.model.calculate_ionogram_height(
            density, self.frequency, self.xs, self.zs, 200.0,
            method=method, x_grid=self.x, z_grid=self.z,
        )

    def test_vacuum_delay_and_both_heights(self):
        density = np.zeros((2, 2))
        delay = self.model.calculate_group_delay(
            density, self.frequency, self.xs, self.zs, self.x, self.z,
        )
        self.assertAlmostEqual(delay, 200.0 / 299792.458)
        self.assertAlmostEqual(self.height(density), 100.0)
        self.assertAlmostEqual(self.height(density, "L/2"), 100.0)

    def test_uniform_plasma_uses_group_velocity(self):
        # X = 3/4, n = 1/2, время вдвое больше вакуумного.
        density = np.full((2, 2), 0.75 * self.frequency ** 2 / 81.0)
        self.assertAlmostEqual(self.height(density), 200.0)
        self.assertAlmostEqual(self.height(density, "L/2"), 100.0)

    def test_linear_n_squared_integral(self):
        # n² меняется от 1 до 1/4: integral_0^100 ds/n = 400/3 км.
        density = np.array([[0.0, 0.0], [1.0, 1.0]])
        density *= 0.75 * self.frequency ** 2 / 81.0
        self.assertAlmostEqual(self.height(density), 400.0 / 3.0)

    def test_cutoff_is_finite_and_regularized(self):
        density = np.array([[0.0, 0.0], [1.0, 1.0]])
        density *= self.frequency ** 2 / 81.0
        self.assertAlmostEqual(self.height(density), 200.0 / 1.001)

    def test_empty_path_has_zero_delay(self):
        self.assertEqual(self.model.calculate_group_delay(
            np.zeros((2, 2)), self.frequency, [], [], self.x, self.z,
        ), 0.0)

    def test_unknown_method_and_invalid_frequency(self):
        with self.assertRaises(ValueError):
            self.height(np.zeros((2, 2)), "unknown")
        for frequency in (0.0, -1.0, float("nan")):
            with self.assertRaises(ValueError):
                self.model.calculate_group_delay(
                    np.zeros((2, 2)), frequency, self.xs, self.zs,
                    self.x, self.z,
                )


if __name__ == "__main__":
    unittest.main()
