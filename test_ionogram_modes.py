"""Проверки связи накопленного времени с тремя режимами ионограммы."""

import contextlib
import io
import unittest
from unittest.mock import Mock, patch

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from gui_utils import LEGACY_TRACING, HAMILTONIAN_TRACING
from gui_windows import IonogramHeightMixin
from hamiltonian_ray_tracing import trace_ray as trace_ray_hamiltonian
from ray_tracing_model import RayTracingModel


class IonogramModeTests(unittest.TestCase):
    def setUp(self):
        self.view = IonogramHeightMixin()
        self.view.ionogram_data = []
        self.view.height_method_var = Mock()
        self.view.tracing_method_var = Mock()
        self.view.tracing_method_var.get.return_value = LEGACY_TRACING

    def test_point_uses_accumulated_time_and_distance(self):
        self.view._record_ionogram_point(5.0, 200.0, 0.002)
        np.testing.assert_allclose(self.view.ionogram_data, [(5.0, 299.792458, 100.0)])

    def test_all_three_modes_plot_expected_series(self):
        self.view._record_ionogram_point(5.0, 200.0, 0.002)
        for mode, expected in (
            ('По времени (ct/2)', [299.792458]),
            ('По длине пути (L/2)', [100.0]),
            ('Сравнение', [299.792458, 100.0]),
        ):
            with self.subTest(mode=mode):
                self.view.height_method_var.get.return_value = mode
                fig, ax = plt.subplots()
                try:
                    self.view._plot_ionogram(ax)
                    self.assertEqual(len(ax.collections), len(expected))
                    series_list = list(ax.collections)
                    default_points = ax.scatter([], [])
                    for series, height in zip(series_list, expected):
                        np.testing.assert_allclose(series.get_offsets(), [[5.0, height]])
                        np.testing.assert_allclose(series.get_sizes(), default_points.get_sizes())
                        np.testing.assert_allclose(
                            series.get_paths()[0].vertices,
                            default_points.get_paths()[0].vertices,
                        )
                    self.assertIsNone(ax.get_legend())
                    if len(expected) == 2:
                        self.assertFalse(np.array_equal(
                            series_list[0].get_facecolors(),
                            series_list[1].get_facecolors(),
                        ))
                finally:
                    plt.close(fig)

    def test_trace_accumulates_time_in_both_step_branches(self):
        model = RayTracingModel(None)
        frequency = 5e6
        # Второй случай попадает в критическую ветку с continue.
        for n in (1.0, 0.5, 0.0005):
            density = np.full((3, 101), (1-n*n)*frequency**2/81.0)
            with contextlib.redirect_stdout(io.StringIO()):
                xs, zs, length, elapsed, stuck = model.trace_ray(
                    density, frequency, 0, launch_coord=(0, 10),
                )
            effective_n = max(n, 0.001)
            self.assertGreater(length, 0)
            self.assertAlmostEqual(elapsed, length/(299792.458*effective_n), places=8)

    def test_tracing_selector_keeps_the_previous_algorithm_available(self):
        self.view.ray_model = RayTracingModel(None)
        self.view.x = np.arange(-60.0, 71.0, 10.0)
        self.view.z = np.arange(0.0, 701.0, 10.0)
        self.assertEqual(self.view._get_ray_tracer(), self.view.ray_model.trace_ray)

        self.view.tracing_method_var.get.return_value = HAMILTONIAN_TRACING
        profile = 1e12 * np.maximum(0, 1 - ((self.view.z - 400) / 100)**2)
        density = np.broadcast_to(profile[:, None], (len(self.view.z), len(self.view.x)))
        for angle in (90, 87):
            with self.subTest(angle=angle):
                xs, zs, distance, elapsed, stuck = self.view._get_ray_tracer()(
                    density, 1e6, angle,
                )
                self.assertFalse(stuck)
                self.assertAlmostEqual(zs[-1], 0.0)
                self.assertLess(abs(xs[-1]), 60.0)
                self.assertAlmostEqual(distance / 2, 301.0, delta=1.0)
                self.assertAlmostEqual(299792.458 * elapsed / 2, 301.4, delta=0.5)

    def test_vertical_ray_completes_at_center_of_density_trough(self):
        x = np.arange(-500.0, 501.0, 10.0)
        z = np.arange(0.0, 1001.0, 10.0)
        profile = 1e12 * np.maximum(0, 1 - ((z - 400) / 100)**2)
        density = profile[:, None] * (1 - 0.665 * np.exp(-(x / 90)**2))

        def bounded_solver(derivatives, *args, **kwargs):
            evaluations = 0

            def checked_derivatives(u, state):
                nonlocal evaluations
                evaluations += 1
                self.assertLess(evaluations, 5000, "Решатель застрял на оси провала плотности")
                return derivatives(u, state)

            return solve_ivp(checked_derivatives, *args, **kwargs)

        with patch("hamiltonian_ray_tracing.solve_ivp", side_effect=bounded_solver):
            xs, zs, _, _, stuck = trace_ray_hamiltonian(density, 5.2e6, 90, x_grid=x, z_grid=z)
        self.assertFalse(stuck)
        self.assertAlmostEqual(zs[-1], 0.0)
        np.testing.assert_allclose(xs, 0.0, atol=1e-8)


if __name__ == '__main__':
    unittest.main()
