"""Формулы исходного ноутбука без исправления физики и единиц.

Источник: notebooks/Фотохимическая_модель_ионосферы.ipynb, ячейки 2–5.
Поздние табличные массивы H, Z, T не подменяют функции и параметры расчёта.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


SOLAR_RADIATION_DATA = json.loads(
    Path(__file__).with_name("solar_radiation_data.json").read_text(encoding="utf-8")
)
MOLECULES = ("O", "O2", "N2")


@dataclass
class PhotochemicalParameters:
    h_m: float = 120
    T: float = 500 - 1500**0
    alpha: float = 1e-7
    n_0_N2: float = 1e13
    n_0_O2: float = 1e12
    n_0_O: float = 5e11
    g: float = 980e-3


class PhotochemicalModel:
    """Один диапазон излучения; объединение профилей — максимум, как в ноутбуке."""

    def __init__(self, parameters=None):
        self.parameters = parameters or PhotochemicalParameters()

    def sigma_j(self, molecule, j):
        return SOLAR_RADIATION_DATA['rows'][j]['sigma_j'][molecule] * 1e19

    def sigma_ij(self, molecule, j):
        return SOLAR_RADIATION_DATA['rows'][j]['sigma_ij'][molecule] * 1e19

    def J_lambda(self, j):
        flux = SOLAR_RADIATION_DATA['rows'][j]['solar_flux']
        return (flux['min'] + flux['max']) / 2 * 1e-7

    def H(self, mol):
        k = 1.38064e-23
        masses = {'N2': 4e-23, 'O2': 5.353e-23, 'O': 2.677e-23}
        return (k * self.parameters.T) / (4 * masses[mol] * self.parameters.g)

    def Z(self, h, mol):
        return (h - self.parameters.h_m) / self.H(mol)

    def beta(self, mol):
        p = self.parameters
        if mol == 'N2':
            return 2 * 1e-12 * p.n_0_N2 * 1e-8
        if mol == 'O2':
            return 2 * 1e-11 * p.n_0_O2 * 1e-8
        if mol == 'O':
            return 2.5 * 1e-10 * p.n_0_O * 1e-8

    def q_lambda_0(self, molecule, j):
        return (self.sigma_ij(molecule, j) / self.sigma_j(molecule, j)) * (self.J_lambda(j) / self.H(molecule))

    def n(self, h, X, mol, j):
        # Обе ветви, множители и порог оставлены ровно как в ноутбуке.
        if h > 170:
            return np.sqrt(self.q_lambda_0(mol, j) / self.parameters.alpha) * np.exp(1 - self.Z(h, mol) - (1 / np.cos(X)) * np.exp(-self.Z(h, mol)))
        elif h >= 0:
            return (self.q_lambda_0(mol, j) / self.beta(mol)) * np.exp(1/2 * (1 - self.Z(h, mol) - (1 / np.cos(X)) * np.exp(-self.Z(h, mol))))

    def profiles(self, heights, angle_degrees=45, band_index=5):
        angle = np.deg2rad(angle_degrees)
        profiles = {
            mol: np.array([self.n(h, angle, mol, band_index) for h in heights])
            for mol in MOLECULES
        }
        profiles['maximum'] = np.max([profiles[mol] for mol in MOLECULES], axis=0)
        return profiles
