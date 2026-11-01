"""Проверки связи накопленного времени с тремя режимами ионограммы."""

import contextlib
import io
import unittest
from unittest.mock import Mock

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from gui_windows import IonogramHeightMixin
from ray_tracing_model import RayTracingModel


class IonogramModeTests(unittest.TestCase):
    def setUp(self):
        self.view = IonogramHeightMixin()
        self.view.ionogram_data = []
        self.view.height_method_var = Mock()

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
                    for series, height in zip(ax.collections, expected):
                        np.testing.assert_allclose(series.get_offsets(), [[5.0, height]])
                    self.assertEqual(len(ax.get_legend().get_texts()), len(expected))
                    if len(expected) == 2:
                        self.assertFalse(np.array_equal(
                            ax.collections[0].get_edgecolors(),
                            ax.collections[1].get_edgecolors(),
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


if __name__ == '__main__':
    unittest.main()
