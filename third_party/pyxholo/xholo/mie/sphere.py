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
import sys

import numpy as np
from scipy import special

from xholo.common.wave import PlaneWaveZ

def n_stop(x):
    """
    Calculates the needed number of terms, which we have to
    sum. x = 2 * np.pi * a / lambda
    """
    # return 1
    return x + 4*x**(1/3) + 2

def psi_psi_prime_xi_xi_prime(rho: float, n: int) \
    -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:

    """
    Calculates the combination of Riccati-Bessel functions 
    of the fist and second kind (denoted psi and xi) and 
    their respective derivative (denoted psi_prime, xi_prime) from
    1 to a specified order n.
    
    Parameters:
    -----------
    rho: float
        Argument to which to evaluate the functions.
    n: int
        Maximum order to compute.

    Returns:
    --------
    psi: np.ndarray of shape (n,)
        Ricatti-Bessel functions of the first kind from 1 to n 
        evaluated at rho.
    psi_prime: np.ndarray of shape (n,)
        Derivative of the Ricatti-Bessel functions of the first 
        kind from 1 to n evaluated at rho.
    xi: np.ndarray of shape (n,)
        Complex combination of the Ricatti-Bessel functions of the 
        first and second kind from 1 to n evaluated at rho.
    xi_prime: np.ndarray of shape (n,)
        Derivative of the complex combination of the Ricatti-Bessel 
        functions of the first and second kind from 1 to n 
        evaluated at rho.
    """

    psi, psi_prime = special.riccati_jn(n, rho)
    ri, ri_prime = special.riccati_yn(n, rho)

    xi = psi + 1j * ri
    xi_prime = psi_prime + 1j * ri_prime

    return psi[1:], psi_prime[1:], xi[1:], xi_prime[1:]


def xi_xi_prime(rho, n):
    # alternative but faster
    n = np.arange(1, n+1)[np.newaxis,:]
    rho = rho[:,np.newaxis]
    
    xi = special.spherical_jn(n, rho) \
        + 1j* special.spherical_yn(n, rho)
    xi_prime = xi + rho*(special.spherical_jn(n, rho, True)
                         + 1j* special.spherical_yn(n, rho, True))

    return rho*xi, xi_prime


def an_bn(m: float | complex, x: float, n: int) \
        -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculates the a_n and b_n coefficients (check Bohren and Huffman 
    Eqs. 4.56 and 4.57) up to order n.
    
    Parameters:
    -----------
    m: float | complex
        Relative refractive index of the sphere (ns) and medium (nm), 
        m = ns / nm.
    x: float
        Size parameter given as 2 * pi * nm * a / wavelength, where a
        is the sphere radius and wavelength is the wavelength of incident
        light in vacuum.
    n: int
        Highest order up to which an and bn are calculated.

    Returns:
    --------
    an: np.ndarray of shape (n,)
        Array of an coefficients up to order n.
    bn: np.ndarray of shape (n,)
        Array of bn coefficients up to order n.
    """

    psi_x, psi_x_prime, xi, xi_prime = \
        psi_psi_prime_xi_xi_prime(x, n)

    psi_mx, psi_mx_prime = special.riccati_jn(n, m*x)
    psi_mx = psi_mx[1:]
    psi_mx_prime = psi_mx_prime[1:]

    an = (m * psi_mx * psi_x_prime - psi_x * psi_mx_prime)/ \
         (m * psi_mx * xi_prime - xi * psi_mx_prime)

    bn = (psi_mx * psi_x_prime - m * psi_x * psi_mx_prime)/ \
         (psi_mx * xi_prime - m * xi * psi_mx_prime)

    return an, bn


def pi_tau(costheta: float | np.ndarray, n_c: int) -> Tuple[np.ndarray, np.ndarray]:

    """
    Calculates the pi_n and tau_n coefficients (check Bohren and Huffman 
    Eqs. 4.46) for costheta angles and up to order n_c.
    
    Parameters:
    -----------
    costheta: float | np.ndarray
        Cosines of polar angle at which pi and tau are calculated.
    n_c: int
        Highest order up to which pi and tau are calculated.

    Returns:
    --------
    pi: np.ndarray of shape (n_c) or np.ndarray of shape (costheta.size, n_c)
        Array of pi coefficients up to order n_c.
    tau: np.ndarray of shape (n_c,) or np.ndarray of shape (costheta.size, n_c)
        Array of tau coefficients up to order n_c.
    """

    if isinstance(costheta, float):
        costheta = np.array(costheta)

    n = costheta.size
    pi = np.zeros([n, n_c])
    tau = np.zeros([n, n_c])

    pi[:, 0] = np.ones([n])
    tau[:, 0] = costheta

    if n_c > 1:
        pi[:, 1] = 3.0 * costheta
        tau[:, 1] = 3.0 * np.cos(2.0 * np.arccos(costheta))

    for n1 in range(3, n_c + 1):
        p1 = (2 * n1 - 1.0) / (n1 - 1.0) * pi[:, n1 - 2] * costheta
        p2 = n1 / (n1 - 1.0) * pi[:, n1 - 3]
        pi[:, n1 - 1] = p1 - p2

        t1 = n1 * costheta * pi[:, n1 - 1]
        t2 = (n1 + 1.0) * pi[:, n1 - 2]
        tau[:, n1 - 1] = t1 - t2

    if n_c > 1:
        return pi.squeeze(), tau.squeeze()
    else:
        return pi, tau

def sinogram(scatterer, r_det, phi_det, theta_det, pol, n_l, n_z_prime, pxsize_det, x_sph, y_sph, z_sph,
    show_progress=True):

    # phi_det and theta_det should be an array, others should be floats or scatterer
    # n_x corresponds to n_l and n_y to n_z_prime in the text

    l, z_prime = np.meshgrid(pxsize_det * np.arange(-(n_l-1)/2, (n_l-1)/2 + 1/2),
        pxsize_det * np.arange(-(n_z_prime-1)/2, (n_z_prime-1)/2 + 1/2))
    s = r_det * np.ones_like(l)

    x_det = np.vstack((l.flatten(), s.flatten(), z_prime.flatten()))
    x_sph = np.array((x_sph, y_sph, z_sph))
    pol = np.array(pol)
    pol = pol/np.linalg.norm(pol)

    sinoIm_field = np.zeros((phi_det.size, n_l, n_z_prime), dtype=complex)

    for i, (phi_i, theta_i) in enumerate(zip(phi_det, theta_det)):
        R = np.array(
            ((np.cos(phi_i),                 np.sin(phi_i),                 0),
            (-np.sin(phi_i)*np.sin(theta_i), np.cos(phi_i)*np.sin(theta_i), np.cos(theta_i)),
            ( 0,                             np.cos(theta_i),              -np.sin(theta_i)))
        )

        x_det_prime = x_det - (R @ x_sph)[:, np.newaxis]

        es = scatterer.scattered_field(x_det_prime[0,:], 
            x_det_prime[2,:], x_det_prime[1,:], pol)[0]

        es = pol[0] * es[:,0] + pol[1] * es[:,1]

        pw = PlaneWaveZ(scatterer.k * x_det_prime[1,:], pol)
        epl = (pw.E[:,0] + pw.E[:,1])
        
        e = 1 +  es/epl
        e.shape = l.shape

        sinoIm_field[i, :, :] = e

        if show_progress:
            sys.stdout.write('\r')
            sys.stdout.write('Computing sinogram: {:4.2f}%'.format(100*(i+1)/phi_det.size))
            sys.stdout.flush()
            
    return sinoIm_field


class Sphere:
    def __init__(self, n_sph: float | complex, n_med: float | complex,
                 wavelength: float, diameter: float):
        '''
        Scattering by a spherical particle. Note that the spherical particle /
        scatterer is located at (x, y, z) = (0, 0, 0).

        Parameters
        n_sph: float | complex
            Refractive index of the sphere.
        n_med: float | complex
            Refractive index of the surrounding medium.
        wavelength: float
            Wavelength of light (m).
        diameter: float
            Sphere diameter (m)
        '''
        self._m = n_sph/n_med
        self._x = 2*np.pi*(diameter*0.5)/(wavelength/n_med)
        self._n_stop = int(np.round(n_stop(self._x)))

        self._an, self._bn = an_bn(self._m, self._x, self._n_stop)

        self.n_sph = n_sph
        self.n_med = n_med
        self.wavelength = wavelength
        self.diameter = diameter
        self.k = 2.0*np.pi*n_med/wavelength

    def incident_wave(self, z: float | np.ndarray,
                      polarization: Tuple[float | complex,
                                          float | complex] = (1.0, 0)) \
                                            -> PlaneWaveZ:
        '''
        Create an incident plane wave instance that travels in the direction
        of the positive z-axis with polarization of E in the x-y plane as
        a tuple of complex numbers (Ex, Ey).

        Parameters
        ----------
        z: float
            Z coordinate(s) at which to evaluate the field.
        polarization: Tuple[float | complex, float | complex]:
            Polarization of E in x-y plane as (Ex, Ey).

        Returns
        -------
        pw: PlaneWaveZ
            Plane wave instance for the surrounding medium and wavelength
            of light passed to the constructor.

        Note
        ----
        Use the same polarization argument as passed to the
        :py:meth:`~Sphere:near_field` or :py:meth:`~Sphere:far_field` methods.
        '''
        return PlaneWaveZ(2.0*np.pi*self.n_med/self.wavelength*z, polarization)

    def far_field(self, x: float | np.ndarray, y: float | np.ndarray,
                  z: float | np.ndarray,
                  polarization: Tuple[float | complex,
                                      float | complex] = (1.0, 0.0)) \
                    -> Tuple[np.ndarray, np.ndarray]:
        '''
        Scattered far field for an incident z-directed plane wave. Vector E
        polarization in the x-y plane is [Ex, Ey], where Ex and Ey can
        be a complex number (amplitude and phase f as a*exp(1j*f)).
        The scatterer / particle is located at (0, 0, 0).

        Parameters
        ----------
        x: float or np.ndarray
            X coordinates at which to compute the scattered field.
            Note that vectors x, y and z must be of same size.
        y: float or np.ndarray
            Y coordinates at which to compute the scattered field.
            Note that vectors x, y and z must be of same size.
        z: float or np.ndarray
            Z coordinates at which to compute the scattered field.
            Note that vectors x, y and z must be of same size.
        polarization: Tuple[float | complex, float | complex]
            Polarization of the incident wave in the x-y plane at z = 0 
            as a tuple (Ex, Ex).

        Returns
        -------
        E: np.ndarray
            Electric field as a numpy array of shape (n, 3) organized as
            (..., (Ex, Ey, Ez)) , where n is the size of the input arrays
            x, y, and z.
        H: np. ndarray
            Magnetic field as a numpy array of shape (n, 3) organized as
            (..., (Hx, Hy, Hz)) , where n is the size of the input arrays
            x, y, and z.
        '''
        x_flat, y_flat, z_flat = x.flatten(), y.flatten(), z.flatten()
        r = np.sqrt(x_flat**2 + y_flat**2 + z_flat**2)

        polarization = np.asarray(polarization, dtype=complex)
        polarization *= 1.0/np.linalg.norm(polarization)

        if polarization[0] == 0:
            field_shape = x_flat.shape + (3,)
            E = np.zeros(field_shape , dtype=complex)
            H = np.zeros(field_shape, dtype=complex)
        else:
            E, H = self._far_field(
                x_flat, y_flat, z_flat, r, polarization[0])

        if polarization[1] == 0:
            E_py = H_py = 0.0
        else:
            # rotate coordinates in the x-y plane by -90 deg: [[0, 1], [-1, 0]]
            E_py, H_py = self._far_field(
                y_flat, -x_flat, z_flat, r, polarization[1])
            # rotate fields E, H in the x-y plane by 90 deg: [[0, -1], [1, 0]]
            E_py[..., [0, 1]] = E_py[..., [1, 0]]
            E_py[..., 0] = -E_py[..., 0]
            H_py[..., [0, 1]] = H_py[..., [1, 0]]
            H_py[..., 0] = -H_py[..., 0]

        E += E_py
        H += H_py


        E.shape = [*x.shape, 3]
        H.shape = [*x.shape, 3]

        return E, H

    def _far_field(self, x: float | np.ndarray, y: float | np.ndarray,
                   z: float | np.ndarray, r: float | np.ndarray | None = None,
                   px: float | complex = 1.0) \
                    -> Tuple[np.ndarray, np.ndarray]:
        '''
        Scattered far field for an incident z-directed plane wave. Vector E
        polarization in the x-y plane is [Ex, Ey] = [pol, 0], where pol can
        be a complex number (amplitude a and phase f as a*exp(1j*f)).
        The scatterer / particle is located at (0, 0, 0).

        Parameters
        ----------
        x: float | np.ndarray
            X coordinates at which to compute the scattered field.
            Note that vectors x, y and z must be of same size.
        y: float | np.ndarray
            Y coordinates at which to compute the scattered field.
            Note that vectors x, y and z must be of same size.
        z: float | np.ndarray
            Z coordinates at which to compute the scattered field.
            Note that vectors x, y and z must be of same size.
        r: float | np.ndarray | None
            Precomputed :math:`\\sqrt{x^2 + y^2 + z^2}`.
        px: float | complex
            Amplitude and phase of Ex in the x-y plane at z = 0.

        Returns
        -------
        E: np.ndarray
            Electric field as a numpy array of shape (n, 3) organized as
            (..., (Ex, Ey, Ez)) , where n is the size of the input arrays
            x, y, and z.
        H: np. ndarray
            Magnetic field as a numpy array of shape (n, 3) organized as
            (..., (Hx, Hy, Hz)) , where n is the size of the input arrays
            x, y, and z.
        '''
        px = np.array(px)

        if r is None:
            r = np.sqrt(x**2 + y**2 + z**2)

        phi = np.arctan2(y, x)
        theta = np.arccos(z/r)
        rho = self.k * r

        an, bn = an_bn(self._m, self._x, self._n_stop)
        pin, taun = pi_tau(np.cos(theta), self._n_stop)

        n = np.arange(1, self._n_stop+1)[np.newaxis,:]

        rho = rho[:,np.newaxis]
        phi = phi[:,np.newaxis]
        theta = theta[:,np.newaxis]

        E_s_r = (px*np.cos(phi)) * np.sin(theta) / rho**2 * np.exp(1j*rho) * (2*n+1) * an * pin
        E_s_theta = (px*np.cos(phi))/(-1j*rho) * np.exp(1j*rho) * (2*n+1)/(n*(n+1)) * (an * taun + bn * pin)
        E_s_phi = (px*np.sin(phi))/(1j*rho) * np.exp(1j*rho) * (2*n+1)/(n*(n+1)) * (an * pin + bn * taun)

        H_s_r = (px*np.sin(phi)) * np.sin(theta) / rho**2 * np.exp(1j*rho) * (2*n+1) * bn * pin
        H_s_theta = (px*np.sin(phi))/(-1j*rho) * np.exp(1j*rho) * (2*n+1)/(n*(n+1)) * (bn * taun + an * pin)
        H_s_phi = (px*np.cos(phi))/(-1j*rho) * np.exp(1j*rho) * (2*n+1)/(n*(n+1)) * (bn * pin + an * taun)

        E = np.vstack(
            (E_s_r.sum(axis=-1), E_s_theta.sum(axis=-1), E_s_phi.sum(axis=-1))
        )

        H = np.vstack(
            (H_s_r.sum(axis=-1), H_s_theta.sum(axis=-1), H_s_phi.sum(axis=-1))
        )

        phi = phi.squeeze()
        theta = theta.squeeze()

        R = np.array(
            ((np.cos(phi)*np.sin(theta), np.cos(phi)*np.cos(theta), -np.sin(phi)),
            (np.sin(phi)*np.sin(theta), np.sin(phi)*np.cos(theta), np.cos(phi)),
            (np.cos(theta), -np.sin(theta), np.zeros(phi.size) if phi.size > 1 else 0.0))
        )
        R = np.moveaxis(R, -1, 0)

        E = R @ np.moveaxis(E, -1, 0)[:,:,np.newaxis]
        H = R @ np.moveaxis(H, -1, 0)[:,:,np.newaxis]

        return np.squeeze(E), np.squeeze(H)


    def _far_field_opt(self, x: float | np.ndarray, y: float | np.ndarray,
                       z: float | np.ndarray, r: float | np.ndarray | None = None,
                       px: float | complex = 1.0) \
                        -> Tuple[np.ndarray, np.ndarray]:
        '''
        Scattered far field for an incident z-directed plane wave. Vector E
        polarization in the x-y plane is [Ex, Ey] = [pol, 0], where pol can
        be a complex number (amplitude a and phase f as a*exp(1j*f)).
        The scatterer / particle is located at (0, 0, 0).

        Parameters
        ----------
        x: float | np.ndarray
            X coordinates at which to compute the scattered field.
            Note that vectors x, y and z must be of same size.
        y: float | np.ndarray
            Y coordinates at which to compute the scattered field.
            Note that vectors x, y and z must be of same size.
        z: float | np.ndarray
            Z coordinates at which to compute the scattered field.
            Note that vectors x, y and z must be of same size.
        r: float | np.ndarray | None
            Precomputed :math:`\\sqrt{x^2 + y^2 + z^2}`.
        px: float | complex
            Amplitude and phase of Ex in the x-y plane at z = 0.

        Returns
        -------
        E: np.ndarray
            Electric field as a numpy array of shape (n, 3) organized as
            (..., (Ex, Ey, Ez)) , where n is the size of the input arrays
            x, y, and z.
        H: np. ndarray
            Magnetic field as a numpy array of shape (n, 3) organized as
            (..., (Hx, Hy, Hz)) , where n is the size of the input arrays
            x, y, and z.
        '''
        px = np.array(px)

        if r is None:
            r = np.sqrt(x**2 + y**2 + z**2)

        phi = np.arctan2(y, x)
        theta = np.arccos(z/r)
        rho = self.k * r

        # an, bn = an_bn(self._m, self._x, self._n_stop)
        an, bn = self._an, self._bn

        pin, taun = pi_tau(np.cos(theta), self._n_stop)
        an_pin, bn_pin = an*pin, bn*pin
        an_taun, bn_taun = an*taun, bn*taun
        n = np.arange(1, self._n_stop+1)[np.newaxis,:]

        rho = rho[:,np.newaxis]
        rho_2 = rho**2
        phi = phi[:,np.newaxis]
        theta = theta[:,np.newaxis]

        cos_phi, sin_phi = np.cos(phi), np.sin(phi)
        cos_theta, sin_theta = np.cos(theta), np.sin(theta)

        px_cos_phi, px_sin_phi = px*cos_phi, px*sin_phi
        px_cos_phi_sin_theta = px_cos_phi*sin_theta

        exp_1j_rho = np.exp(1j*rho)
        exp_1j_rho_2n_1 = exp_1j_rho*(2*n + 1)
        exp_1j_rho_2n_1_d_nn_n = exp_1j_rho_2n_1/(n*(n+1))

        E_s_r = px_cos_phi_sin_theta / rho_2 * exp_1j_rho_2n_1 * an_pin
        E_s_theta = (px_cos_phi)/(-1j*rho) * exp_1j_rho_2n_1_d_nn_n * (an_taun + bn_pin)
        E_s_phi = (px_sin_phi)/(1j*rho) * exp_1j_rho_2n_1_d_nn_n * (an_pin + bn_taun)

        H_s_r = px_sin_phi * sin_theta / rho_2 * exp_1j_rho_2n_1 * bn_pin
        H_s_theta = (px_sin_phi)/(-1j*rho) * exp_1j_rho_2n_1_d_nn_n * (bn_taun + an_pin)
        H_s_phi = (px_cos_phi)/(-1j*rho) * exp_1j_rho_2n_1_d_nn_n * (bn_pin + an_taun)

        E = np.vstack(
            (E_s_r.sum(axis=-1), E_s_theta.sum(axis=-1), E_s_phi.sum(axis=-1))
        )

        H = np.vstack(
            (H_s_r.sum(axis=-1), H_s_theta.sum(axis=-1), H_s_phi.sum(axis=-1))
        )

        phi = phi.squeeze()
        theta = theta.squeeze()

        cos_phi, sin_phi = cos_phi.flatten(), sin_phi.flatten()
        cos_theta, sin_theta = cos_theta.flatten(), sin_theta.flatten()
        R = np.array(
            ((cos_phi*sin_theta, cos_phi*cos_theta, -sin_phi),
            (sin_phi*sin_theta, sin_phi*cos_theta, cos_phi),
            (cos_theta, -sin_theta, np.zeros(phi.size) if phi.size > 1 else 0.0))
        )
        R = np.moveaxis(R, -1, 0)

        E = R @ np.moveaxis(E, -1, 0)[:,:,np.newaxis]
        H = R @ np.moveaxis(H, -1, 0)[:,:,np.newaxis]

        return np.squeeze(E), np.squeeze(H)

    def near_field(self, x: float | np.ndarray, y: float | np.ndarray,
                   z: float | np.ndarray,
                   polarization: Tuple[float | complex,
                                       float | complex] = (1.0, 0.0)) \
                                        -> Tuple[np.ndarray, np.ndarray]:
        '''
        Scattered near field for an incident z-directed plane wave. Vector E
        polarization in the x-y plane is [Ex, Ey], where Ex and Ey can
        be a complex number (amplitude and phase f as a*exp(1j*f)).
        The scatterer / particle is located at (0, 0, 0).

        Parameters
        ----------
        x: float or np.ndarray
            X coordinates at which to compute the scattered field.
            Note that vectors x, y and z must be of same size.
        y: float or np.ndarray
            Y coordinates at which to compute the scattered field.
            Note that vectors x, y and z must be of same size.
        z: float or np.ndarray
            Z coordinates at which to compute the scattered field.
            Note that vectors x, y and z must be of same size.
        polarization: Tuple[float | complex, float | complex]
            Polarization of the incident wave in the x-y plane at z = 0 
            as a tuple (Ex, Ex).

        Returns
        -------
        E: np.ndarray
            Electric field as a numpy array of shape (n, 3) organized as
            (..., (Ex, Ey, Ez)) , where n is the size of the input arrays
            x, y, and z.
        H: np. ndarray
            Magnetic field as a numpy array of shape (n, 3) organized as
            (..., (Hx, Hy, Hz)) , where n is the size of the input arrays
            x, y, and z.
        '''
        x_flat, y_flat, z_flat = x.flatten(), y.flatten(), z.flatten()
        r = np.sqrt(x_flat**2 + y_flat**2 + z_flat**2)

        polarization = np.asarray(polarization, dtype=complex)
        polarization *= 1.0/np.linalg.norm(polarization)

        if polarization[0] == 0:
            field_shape = x_flat.shape + (3,)
            E = np.zeros(field_shape , dtype=complex)
            H = np.zeros(field_shape, dtype=complex)
        else:
            E, H = self._near_field(x_flat, y_flat, z_flat, r, polarization[0])
        # rotate coordinate system in the x-y plane by -90 deg: [[0, 1], [-1, 0]]

        if polarization[1] == 0:
            E_py = H_py = 0.0
        else:
            E_py, H_py = self._near_field(y_flat, -x_flat, z_flat, r, polarization[1])
            # rotate fields E, H in the x-y plane by 90 deg: [[0, -1], [1, 0]]
            E_py[..., [0, 1]] = E_py[..., [1, 0]]
            E_py[..., 0] = -E_py[..., 0]
            H_py[..., [0, 1]] = H_py[..., [1, 0]]
            H_py[..., 0] = -H_py[..., 0]

        E += E_py
        H += H_py


        E.shape = [*x.shape, 3]
        H.shape = [*x.shape, 3]

        return E, H

    def _near_field(self, x: float | np.ndarray, y: float | np.ndarray,
                    z: float | np.ndarray, r: float | np.ndarray | None = None,
                    px: float | complex = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        '''
        Scattered near field for an incident z-directed plane wave. Vector E
        polarization in the x-y plane is [Ex, Ey] = [pol, 0], where pol can
        be a complex number (amplitude a and phase f as a*exp(1j*f)).
        The scatterer / particle is located at (0, 0, 0).

        Parameters
        ----------
        x: np.ndarray
            X coordinates of the points at which to compute the scattered field.
        y: np.ndarray
            Y coordinates of the points at which to compute the scattered field.
        z: np.ndarray
            z coordinates of the points at which to compute the scattered field.
        r: float | np.ndarray | None
            Precomputed :math:`\\sqrt{x^2 + y^2 + z^2}`.
        px: float | complex
            Amplitude and phase of Ex in the x-y plane at z = 0.

        Returns
        -------
        E: np.ndarray
            Electric field as a numpy array of shape (n, 3) organized as
            (..., (Ex, Ey, Ez)) , where n is the size of the input arrays
            x, y, and z.
        H: np. ndarray
            Magnetic field as a numpy array of shape (n, 3) organized as
            (..., (Hx, Hy, Hz)) , where n is the size of the input arrays
            x, y, and z.
        '''
        if r is None:
            r = np.sqrt(x**2 + y**2 + z**2)

        phi = np.arctan2(y, x)
        theta = np.arccos(z/r)
        rho = self.k*r

        # an, bn = an_bn(self._m, self._x, self._n_stop)
        an, bn = self._an, self._bn

        pin, taun = pi_tau(np.cos(theta), self._n_stop)

        n = np.arange(1, self._n_stop + 1)[np.newaxis, :]

        xin = np.zeros((rho.size, self._n_stop), dtype=complex)
        xin_prime = np.zeros((rho.size, self._n_stop), dtype=complex)

        mask_rho = rho > 5.0*(self._n_stop**2)
        mask_rho.fill(False)

        if mask_rho.sum() > 0:
            print('Xi and derivative of Xi are approximated.')

        rho_idx = np.arange(rho.size)[mask_rho]
        rho_idx2 = np.arange(rho.size)[np.logical_not(mask_rho)]

        xin[rho_idx, :] = -1j * ((-1j)**n)*np.exp(1j*rho[mask_rho][:, np.newaxis])
        xin_prime[rho_idx, :] = ((-1j)**n)*np.exp(1j*rho[mask_rho][:, np.newaxis])

        xin[rho_idx2, :], xin_prime[rho_idx2, :] = \
            xi_xi_prime(rho[np.logical_not(mask_rho)], self._n_stop)

        # for i, rhoi in enumerate(rho):
        #     if rhoi > 5 * self._n_stop**2:
        #         xin[i,:] = (-1j)**n * np.exp(1j*rhoi)
        #         xin_prime[i,:] = (-1j)**n * np.exp(1j*rhoi)
        #     else:
        #         xin[i,:], xin_prime[i,:] = psi_psi_prime_xi_xi_prime(rhoi, self._n_stop)[2:]

        E_n = (1j**n)*((2*n + 1)/(n*(n + 1)))

        rho = rho[:, np.newaxis]
        phi = phi[:, np.newaxis]
        theta = theta[:, np.newaxis]

        E_s_r = (px*np.cos(phi))*np.sin(theta)/(rho**2)* \
            E_n*n*(n + 1)*1j*an*xin*pin
        E_s_theta = (px*np.cos(phi))/rho * \
            E_n*(1j*an*xin_prime*taun - bn*xin*pin)
        E_s_phi = (px*np.sin(phi))/rho * \
            E_n*(bn*xin*taun - 1j*an*xin_prime*pin)

        H_s_r = (px*np.sin(phi))*np.sin(theta)/(rho**2)* \
            E_n*n*(n + 1)*1j*bn*xin*pin
        H_s_theta = (px*np.sin(phi))/rho * \
            E_n*(1j*bn*xin_prime*taun - an*xin*pin)
        H_s_phi = (px*np.cos(phi))/rho * \
            E_n*(1j*bn*xin_prime*pin - an*xin*taun)

        E = np.vstack(
            (E_s_r.sum(axis=-1), E_s_theta.sum(axis=-1), E_s_phi.sum(axis=-1))
        )

        H = np.vstack(
            (H_s_r.sum(axis=-1), H_s_theta.sum(axis=-1), H_s_phi.sum(axis=-1))
        )

        phi = phi.squeeze()
        theta = theta.squeeze()

        R = np.array(
            ((np.cos(phi)*np.sin(theta), np.cos(phi)*np.cos(theta), -np.sin(phi)),
            (np.sin(phi)*np.sin(theta), np.sin(phi)*np.cos(theta), np.cos(phi)),
            (np.cos(theta), -np.sin(theta), np.zeros(phi.size) if phi.size > 1 else 0.0))
        )
        R = np.moveaxis(R, -1, 0)

        E = R @ np.moveaxis(E, -1, 0)[:, :, np.newaxis]
        H = R @ np.moveaxis(H, -1, 0)[:, :, np.newaxis]

        return np.squeeze(E), np.squeeze(H)


if __name__ == '__main__':
    wavelength = 550e-9
    polarization = (1.0, 0.0)
    z_detector = 1.0e-3
    d_sph = 1e-6
    n_sph = 1.6
    n_med = 1.33
    dx = dy = 0.25e-6
    w = h = 1000
    x = np.arange(-dx*(w - 1)*0.5, dx*w*0.5, dx)
    y = np.arange(-dy*(h - 1)*0.5, dy*h*0.5, dy)
    z = np.array([z_detector])
    Z, Y, X = np.meshgrid(z, y, x, indexing='ij')

    s = Sphere(n_sph, n_med, wavelength, d_sph)
    Es, Hs = s.far_field(X, Y, Z, polarization)
    incident_pw = s.incident_wave(z_detector, polarization)

    Et = Es + incident_pw.E[0]
    Ht = Hs + incident_pw.H[0]

    Ps = np.squeeze(np.cross(Es, Hs.conj())).real
    Pt = np.squeeze(np.cross(Et, Ht.conj())).real

    import matplotlib.pyplot as pp
    extent = [x.min(), x.max(), y.max(), y.min()]
    for field, E, H, P in (('Scattered', Es, Hs, Ps), ('Total', Et, Ht, Pt)):
        E, H = np.squeeze(E), np.squeeze(H)
        fig, ax = pp.subplots(3, 3)
        fig.canvas.manager.set_window_title('{} field'.format(field))
        for ind, caption in enumerate(('Ex', 'Ey', 'Ez')):
            ax[0, ind].imshow(np.abs(E[..., ind]), extent=extent)
            ax[0, ind].set_title('{} {}'.format(field, caption))
        for ind, caption in enumerate(('Hx', 'Hy', 'Hz')):
            ax[1, ind].imshow(np.abs(H[..., ind]), extent=extent)
            ax[1, ind].set_title('{} {}'.format(field, caption))
        for ind, caption in enumerate(('Px', 'Py', 'Pz')):
            ax[2, ind].imshow(np.abs(P[..., ind]), extent=extent)
            ax[2, ind].set_title('{} {}'.format(field, caption))

    pp.show()
