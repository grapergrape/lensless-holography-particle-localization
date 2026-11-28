# -*- coding: utf-8 -*-
################################ Begin license #################################
# Copyright (C) Laboratory of Imaging technologies,
#               Faculty of Electrical Engineering,
#               University of Ljubljana.
#
# This file is part of PyXHolo.
#
# PyXHolo is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# PyXHolo is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with PyXHolo. If not, see <https://www.gnu.org/licenses/>.
################################# End license ##################################

from __future__ import annotations
from typing import Tuple

import numpy as np


class PlaneWaveZ:
    def __init__(self, kz: float | np.ndarray,
                 polarization: Tuple[float | complex, float | complex]
                 = (1.0, 0.0)):
        '''
        Class for handling plane wave traveling in the z direction.

        Parameters
        ----------
        kz: float | np.ndarray
            Wavenumber multiplied by the z coordinate.
        polarization: Tuple[float | complex, float | complex]
            Polarization in x-y plane as a tuple (Ex, Ey) aty z=0.
            Note that the Ex and Ey components are normalized to unity
            length vector.
            Default polarization is linear in the direction of x-axis.
        '''

        if np.isscalar(kz):
            kz = np.array((kz,))
        self._kz = kz[:, np.newaxis]

        polarization = np.array(polarization)
        self._polarization = polarization/np.linalg.norm(polarization)

        self._k = np.array((0.0, 0.0, 1.0))
        self._E0 = np.array((*self._polarization, 0.0))
        self._H0  = np.cross(self._k, self._E0)

    @property
    def E(self) -> np.ndarray:
        '''
        Electric field of shape (m, 3), where m is the size of the kz
        input parameter.
        '''
        #E = self._E[:,np.newaxis]
        return self._E0*np.exp(1j*self._kz)

    @property
    def E0(self) -> np.ndarray:
        '''
        Amplitude of E as a numpy vector of shape (3,).
        '''
        return self._E0

    @property
    def H(self) -> np.ndarray:
        '''
        Magnetic field of shape (m, 3), where m is the size of the kz
        input parameter.
        '''
        return self._H0*np.exp(1j*self._kz)

    @property
    def H0(self) -> np.ndarray:
        '''
        Amplitude of H as a numpy vector of shape =(3,).
        '''
        return self._H0
