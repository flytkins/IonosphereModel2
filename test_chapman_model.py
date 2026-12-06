"""Проверки формулы Чепмена и её подключения к двум путям расчёта."""

import contextlib
import io
import unittest

import numpy as np

from chapman_model import get_Ne_X
from config import GridConfig
from ionosphere_layer import IonosphereLayer, LayerParams
from ionosphere_model import IonosphereModel
from ionosphere_composer import IonosphereComposer, HorizontalBlendRule


class ChapmanTests(unittest.TestCase):
    def setUp(self):
        self.h = np.arange(0., 700., 10.)

    def test_day_matches_supplied_formula(self):
        for angle in (0, 45, 89.9):
            X = np.deg2rad(angle)
            Z = (self.h - 300) / 100
            expected = 1e12 * np.exp(.5 * (1 - Z - np.exp(-Z) / np.cos(X)))
            np.testing.assert_allclose(get_Ne_X(self.h, 300, 1e12, 100, X), expected)

    def test_peak_at_overhead_sun(self):
        self.assertEqual(get_Ne_X(300, 300, 1e12, 100, 0), 1e12)
        values = get_Ne_X(self.h, 300, 1e12, 100, 0)
        self.assertEqual(self.h[np.argmax(values)], 300)

    def test_night_matches_supplied_formula_including_negative_values(self):
        X = np.deg2rad(120)
        Z = (self.h - 300) / 100
        day = 1e12 * np.exp(.5 * (1 - Z - np.exp(-Z) / np.cos(np.pi - X)))
        expected = np.sqrt(np.sin(X)) * np.exp((6371 + self.h) / 100 * (1 - np.sin(X))) - day
        actual = get_Ne_X(self.h, 300, 1e12, 100, X)
        np.testing.assert_allclose(actual, expected)
        self.assertTrue(np.any(actual < 0))

    def test_horizon_uses_finite_limit_without_recursion(self):
        np.testing.assert_array_equal(get_Ne_X(self.h, 300, 1e12, 100, np.pi / 2), np.ones_like(self.h))
        self.assertTrue(np.all(np.isfinite(get_Ne_X(self.h, 300, 1e12, 100, np.pi))))

    def test_invalid_parameters_and_overflow_are_reported(self):
        for H, Nm, X in ((0, 1e12, 0), (-1, 1e12, 0), (100, 0, 0),
                         (100, 1e12, -.1), (100, 1e12, 4), (100, 1e12, np.nan),
                         (1, 1e12, np.pi)):
            with self.subTest(H=H, Nm=Nm, X=X), self.assertRaises(ValueError):
                get_Ne_X(self.h, 300, Nm, H, X)

    def test_parabola_is_unchanged_in_both_paths(self):
        Z = (self.h - 300) / 100
        expected = np.maximum(1e12 * (2 * Z - Z ** 2), 0)
        layer = IonosphereLayer(LayerParams(), GridConfig())
        model = IonosphereModel()
        model.update_params({'hm': 300})
        np.testing.assert_array_equal(layer.vertical_profile(self.h), expected)
        np.testing.assert_array_equal(model.get_N(self.h), expected)

    def test_two_dimensional_models_use_chapman_with_inhomogeneity(self):
        for angle in (0, 45, 90, 120):
            with self.subTest(angle=angle):
                params = LayerParams(profile_model='chapman', solar_zenith_deg=angle)
                grid = GridConfig(x_max=490, z_max=690)
                layer = IonosphereLayer(params, grid)
                model = IonosphereModel()
                model.update_params({'profile_model': 'chapman', 'solar_zenith_deg': angle, 'hm': 300})
                with contextlib.redirect_stdout(io.StringIO()):
                    h, x, legacy = model.calculate_2D()
                profile = get_Ne_X(h, 300, 1e12, 100, np.deg2rad(angle))
                factors = np.array([1 - layer.shift_function(xi) for xi in x])
                expected = profile[:, None] * factors[None, :]
                np.testing.assert_allclose(legacy, expected)
                np.testing.assert_allclose(layer.calculate(), expected)
                layer.update_params(profile_model='parabolic')
                self.assertTrue(np.all(layer.calculate() >= 0))

    def test_blending_retains_selected_profiles(self):
        grid = GridConfig(x_min=-100, x_max=100, z_max=690)
        a = IonosphereLayer(LayerParams(profile_model='chapman', shift_strength=0), grid)
        b = IonosphereLayer(a.params.copy(Nm=4e11, hm=350), grid)
        composer = IonosphereComposer(grid)
        composer.set_layers(a, b)
        composer.set_blend_rule(HorizontalBlendRule(transition_start=0, transition_width=100))
        density = composer.compose()
        np.testing.assert_allclose(density[:, 0], a.vertical_profile(self.h))
        np.testing.assert_allclose(density[:, -1], b.vertical_profile(self.h))


if __name__ == '__main__':
    unittest.main()
