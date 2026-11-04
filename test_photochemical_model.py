"""Регрессия переноса: профили должны совпадать с исходным ноутбуком."""

import json
from pathlib import Path
import unittest

import numpy as np

from photochemical_model import PhotochemicalModel, PhotochemicalParameters, SOLAR_RADIATION_DATA


class PhotochemicalModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        notebook = Path(__file__).parent / 'notebooks' / 'Фотохимическая_модель_ионосферы.ipynb'
        cls.cells = json.loads(notebook.read_text(encoding='utf-8'))['cells']

    def notebook_model(self):
        namespace = {'np': np}
        # Только проверенные ячейки с исходной таблицей, константами и формулами.
        # Ячейки построения графиков и поздние переопределения H/Z/T не запускаются.
        for index in (2, 3, 4, 5):
            exec(''.join(self.cells[index]['source']), namespace)
        return namespace

    def test_solar_table_matches_notebook(self):
        self.assertEqual(SOLAR_RADIATION_DATA, self.notebook_model()['solar_radiation_data'])

    def test_default_profiles_match_notebook_including_branch_boundary(self):
        original = self.notebook_model()
        heights = np.arange(400)
        profiles = PhotochemicalModel().profiles(heights)
        for mol in ('O', 'O2', 'N2'):
            expected = [original['n'](h, np.pi / 4, mol, 5) for h in heights]
            np.testing.assert_allclose(profiles[mol], expected, rtol=1e-13, atol=0)
        np.testing.assert_array_equal(profiles['maximum'], np.maximum.reduce(
            [profiles[mol] for mol in ('O', 'O2', 'N2')]
        ))

    def test_changed_parameters_and_other_bands_match_notebook(self):
        original = self.notebook_model()
        params = PhotochemicalParameters(T=800, h_m=140, alpha=2e-7, n_0_O=8e11, g=1.1)
        original.update(vars(params))
        heights = [0, 100, 169.5, 170, 170.5, 250, 399]
        for band in range(1, 15):
            with self.subTest(band=band):
                profiles = PhotochemicalModel(params).profiles(heights, 60, band)
                for mol in ('O', 'O2', 'N2'):
                    expected = [original['n'](h, np.deg2rad(60), mol, band) for h in heights]
                    np.testing.assert_allclose(profiles[mol], expected, rtol=1e-13, atol=0)

    def test_original_zero_division_is_preserved(self):
        with self.assertRaises(ZeroDivisionError):
            PhotochemicalModel().profiles([120], band_index=0)


if __name__ == '__main__':
    unittest.main()
