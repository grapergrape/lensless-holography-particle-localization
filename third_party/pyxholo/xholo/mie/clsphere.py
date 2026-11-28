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
from typing import Tuple, Literal
import time

import numpy as np
import pyopencl as cl
from jinja2 import Environment, BaseLoader

from xholo.clutil import ClWorker, ClTypesSingle, ClTypesDouble
from xholo.mie.sphere import an_bn, n_stop

CL_MIE_COMMON = \
'''
#ifndef DEBUG
    #define DEBUG   0
#endif

#ifndef SPHERICAL_BESSEL_MAXITER
    #define SPHERICAL_BESSEL_MAXITER    10000
#endif

static inline {{ T.complex_t.name }} cplx_div(
    {{ T.complex_t.name }} const nom,
    {{ T.complex_t.name }} const denom)
{
    {{ T.float_t.name }} k = denom.x*denom.x + denom.y*denom.y;
    return ({{ T.complex_t.name }})(nom.x*denom.x + nom.y*denom.y,
                                    -nom.x*denom.y + nom.y*denom.x)/k;
};

static inline {{ T.complex_t.name }} cplx_inv({{ T.complex_t.name }} const x) {
    return (({{ T.complex_t.name }})(x.x, -x.y))/(x.x*x.x + x.y*x.y);
}

static inline {{ T.complex_t.name }} cplx_mul(
    {{ T.complex_t.name }} const a,
    {{ T.complex_t.name }} const b)
{
    return ({{ T.complex_t.name }})(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x);
};

static inline {{ T.complex_t.name }} cplx_mul_3(
    {{ T.complex_t.name }} const a,
    {{ T.complex_t.name }} const b,
    {{ T.complex_t.name }} const c)
{
    {{ T.complex_t.name }} const ab = cplx_mul(a, b);
    return cplx_mul(ab, c);
};

static inline {{ T.float_t.name }} apodization_cosine(
    {{ T.float_t.name }} const r_kernel,
    {{ T.float_t.name }} const r_pos)
{
    return (r_pos >= r_kernel) ? FP_0 : cos(FP(0.5)*PI*r_pos/r_kernel);
}

static inline {{ T.float_t.name }} apodization_hann(
    {{ T.float_t.name }} const r_kernel,
    {{ T.float_t.name }} const r_pos)
{
    {{ T.float_t.name }} f = (r_pos < r_kernel) ?
        cos(FP(0.5)*PI*r_pos/r_kernel): FP_0;
    return f*f;
}

static inline {{ T.float_t.name }} apodization_welch(
    {{ T.float_t.name }} const r_kernel,
    {{ T.float_t.name }} const r_pos)
{
    {{ T.float_t.name }} k = (r_pos - r_kernel)/r_kernel;
    return (r_pos >= r_kernel) ? FP_0 : FP_1 - k*k;
}

static inline {{ T.float_t.name }} apodization_nuttall(
    {{ T.float_t.name }} const r_kernel,
    {{ T.float_t.name }} const r_pos)
{
    {{ T.float_t.name }} k = PI*(r_pos/r_kernel + FP_1);
    return (r_pos >= r_kernel) ? FP_0 : FP(0.3635819) - FP(0.4891775)*cos(k) +
                                        FP(0.1365995)*cos(2*k) - FP(0.0106411)*cos(3*k);
}

static inline {{ T.float_t.name }} apodization_blackman_nuttall(
    {{ T.float_t.name }} const r_kernel,
    {{ T.float_t.name }} const r_pos)
{
    {{ T.float_t.name }} k = PI*(r_pos/r_kernel + FP_1);
    return (r_pos >= r_kernel) ? FP_0 : FP(0.355768) - FP(0.487396)*cos(k) +
                                        FP(0.144232)*cos(2*k) - FP(0.012604)*cos(3*k);
}

static inline {{ T.float_t.name }} apodization_blackman_harris(
    {{ T.float_t.name }} const r_kernel,
    {{ T.float_t.name }} const r_pos)
{
    {{ T.float_t.name }} k = PI*(r_pos/r_kernel + FP_1);
    return (r_pos >= r_kernel) ? FP_0 : FP(0.35875) - FP(0.48829)*cos(k) + 
                                        FP(0.14128)*cos(2*k) - FP(0.01168)*cos(3*k);
}
'''

CL_MIE_NEAR_FIELD_TEMPLATE = \
'''
void spherical_jn_recursion_reversed({{ T.int_t.name }} n, {{ T.float_t.name }} x, {{ T.float_t.name }} *out) {
    {{ T.float_t.name }} j_0;
    {{ T.float_t.name }} j_1 = FP_1;
    {{ T.float_t.name }} j_2 = FP_0;

    {{ T.int_t.name }} n_start = n + ({{ T.int_t.name }})(sqrt(FP(10.0)*n));

    for(size_t i = n_start; i > 0; --i) {
        j_0 = (2*i + 1)/x * j_1 - j_2;
        if (i - 1 <= n)
            out[i - 1] = j_0;
        j_2 = j_1;
        j_1 = j_0;
    }

    {{ T.float_t.name }} j_0_true = sin(x)/x;
    {{ T.float_t.name }} k = j_0_true/out[0];

    for(size_t i=0; i < n; ++i)
        out[i] *= k;
}

void spherical_jn_recursion_forward({{ T.int_t.name }} n, {{ T.float_t.name }} x, {{ T.float_t.name }} *out) {
    out[0] = sin(x)/x;
    out[1] = FP_1/x*(out[0] - cos(x));

    for(size_t i = 2; i < n; ++i)
        out[i + 1] = out[i]*(2*i + 1)/x - out[i - 1];
}

void spherical_yn_recursion_forward({{ T.int_t.name }} n, {{ T.float_t.name }} x, {{ T.float_t.name }} *out) {
    out[0] = -cos(x)/x;
    out[1] = FP_1/x*(out[0] - sin(x));

    for(size_t i = 2; i < n; ++i)
        out[i + 1] = out[i]*(2*i + 1)/x - out[i - 1];
}

{{ T.float_t.name }} spherical_jn_frac(int n, {{ T.float_t.name }} x, {{ T.float_t.name }} tol) {
    /* Returns the ratio of two spherical bessel functions j or y with
       orders n and n + 1:
       j(n + 1, x)/j(n, x)
       y(n + 1, x)/y(n, x)
    */
    #define SMALL       (EPS*EPS*EPS*EPS)

    {{ T.float_t.name }} f = SMALL;
    {{ T.float_t.name }} C = f;
    {{ T.float_t.name }} D = FP_0;

    for(size_t i = 0; i < SPHERICAL_BESSEL_MAXITER; ++i) {
        {{ T.float_t.name }} a = (i == 0) ? FP_1 : -FP_1;
        {{ T.float_t.name }} b = (2*n + 3 + 2*i)/x;
        C = b + a/C;
        C = (C == FP_0) ? SMALL : C;
        D = b + a*D;
        D = (D == FP_0) ? SMALL : D;
        D = FP_1/D;
        {{ T.float_t.name }} delta = C*D;
        f *= delta;
        if (fabs(delta - FP_1) < tol) {
            #if DEBUG
                printf("spherical_jn_frac(%d, %f) - "
                       "converge in %zu iterations\\n", n, x, i + 1);
            #endif
            break;
        }
        #if DEBUG
            if (i >= SPHERICAL_BESSEL_MAXITER - 1) {
                printf("spherical_jn_frac(%d, %f) - "
                       "failed to converge in %zu iterations\\n", n, x, i + 1);
            }
        #endif
    }
    return f;

    #undef SMALL
}

{{ T.complex_t.name }} spherical_jn_cplx_frac(int n, {{ T.complex_t.name }} x, {{ T.float_t.name }} tol) {
    /* Returns the ratio of two spherical bessel functions j or y with
       orders n and n + 1:
       j(n + 1, x)/j(n, x)
       y(n + 1, x)/y(n, x)
    */
    #define SMALL       (EPS*EPS*EPS*EPS)

    {{ T.complex_t.name }} f = SMALL;
    {{ T.complex_t.name }} C = f;
    {{ T.complex_t.name }} D = FP_0;

    for(size_t i = 0; i < SPHERICAL_BESSEL_MAXITER; ++i) {
        {{ T.float_t.name }} a = (i == 0) ? FP_1 : -FP_1;
        // {{ T.float_t.name }} b = (2*n + 3 + 2*i)/x;
        {{ T.complex_t.name }} b = (2*n + 3 + 2*i)*cplx_inv(x);
        //C = b + a/C;
        C = b + a*cplx_inv(C);
        C = (C == FP_0) ? SMALL : C;
        D = b + a*D;
        D = (D == FP_0) ? SMALL : D;
        // D = FP_1/D;
        D = cplx_inv(D);
        //{{ T.complex_t.name }} delta = C*D;
        {{ T.complex_t.name }} delta = cplx_mul(C, D);
        //f *= delta;
        f = cplx_mul(f, delta);
        if (length(delta - FP_1) < tol) {
            #if DEBUG
                printf("spherical_jn_frac(%d, %f + 1j*%f) - "
                       "converge in %zu iterations\\n", n, x.x, x.y, i + 1);
            #endif
            break;
        }
        #if DEBUG
            if (i >= SPHERICAL_BESSEL_MAXITER - 1) {
                printf("spherical_jn_frac(%d, %f + 1j*%f) - "
                       "failed to converge in %zu iterations\\n", n, x.x, x.y, i + 1);
            }
        #endif
    }
    return f;

    #undef SMALL
}

__kernel void kernel_spherical_bessel_jn_test(
    {{ T.uint_t.name }} nmax,
    {{ T.uint_t.name }} nx,
    __global {{ T.float_t.name }} const *x,
    __global {{ T.float_t.name }} *out)
{
    size_t global_id = get_global_id(0);
    if (global_id >= nx)
        return;

    {{ T.float_t.name }} arg = x[global_id];
    {{ T.float_t.name }} sin_arg, cos_arg;
    sin_arg = sincos(arg, &cos_arg);

    size_t out_offset = global_id*(nmax + 1);

    // order n = 0
    {{ T.float_t.name }} j_2 = (arg != FP_0) ? sin_arg/arg : FP_0;

    // order n = 1
    {{ T.float_t.name }} j_1 = (arg != FP_0) ? FP_1/arg*(sin_arg/arg - cos_arg) : FP_0;

    {{ T.float_t.name }} j;

    if (nmax >= 0) out[out_offset] = j_2;
    if (nmax >= 1) out[out_offset + 1] = j_1;
    
    for(size_t n = 2; n <= nmax; ++n) {
        // order n >= 2
        if (arg >= n) // forward recursion while argument (rho) comparable or exceeds the value of order (n)
            j = j_1*(2*n - 1)/arg - j_2;
        else          // forward recursion through continued fractions for small arguments
            j = j_1*spherical_jn_frac(n - 1, arg, EPS);

        out[out_offset + n] = j;
        j_2 = j_1;
        j_1 = j;
    }
}

{{ T.complex_t.name }} sin_cplx({{ T.complex_t.name }} const x) {
    {{ T.float_t.name }} cos_r, sin_r, cosh_i, sinh_i;
    sin_r = sincos(x.x, &cos_r);
    sinh_i = sinh(x.y);
    cosh_i = cosh(x.y);
    return ({{ T.complex_t.name }})(sin_r*cosh_i, cos_r*sinh_i);
}

{{ T.complex_t.name }} cos_cplx({{ T.complex_t.name }} const x) {
    {{ T.float_t.name }} cos_r, sin_r, cosh_i, sinh_i;
    sin_r = sincos(x.x, &cos_r);
    sinh_i = sinh(x.y);
    cosh_i = cosh(x.y);
    return ({{ T.complex_t.name }})(cos_r*cosh_i, -sin_r*sinh_i);
}

{{ T.complex_t.name }} sincos_cplx({{ T.complex_t.name }} const x, {{ T.complex_t.name }} *c) {
    {{ T.float_t.name }} cos_r, sin_r, cosh_i, sinh_i;
    sin_r = sincos(x.x, &cos_r);
    sinh_i = sinh(x.y);
    cosh_i = cosh(x.y);
    *c = ({{ T.complex_t.name }})(cos_r*cosh_i, -sin_r*sinh_i);
    return ({{ T.complex_t.name }})(sin_r*cosh_i, cos_r*sinh_i);
}

__kernel void kernel_spherical_bessel_jn_cplx_test(
    {{ T.uint_t.name }} nmax,
    {{ T.uint_t.name }} nx,
    __global {{ T.complex_t.name }} const *x,
    __global {{ T.complex_t.name }} *out)
{
    size_t global_id = get_global_id(0);
    if (global_id >= nx)
        return;

    {{ T.complex_t.name }} arg = x[global_id];
    {{ T.complex_t.name }} sin_arg, cos_arg;
    sin_arg = sincos_cplx(arg, &cos_arg);

    size_t out_offset = global_id*(nmax + 1);

    // order n = 0
    {{ T.complex_t.name }} j_2 = (arg != FP_0) ? 
        cplx_div(sin_arg, arg) : FP_0;

    // order n = 1
    {{ T.complex_t.name }} j_1 = (arg != FP_0) ? cplx_mul(cplx_inv(arg), j_2 - cos_arg) : FP_0;

    {{ T.complex_t.name }} j;

    if (nmax >= 0) out[out_offset] = j_2;
    if (nmax >= 1) out[out_offset + 1] = j_1;
    
    for(size_t n = 2; n <= nmax; ++n) {
        // order n >= 2
        if (length(arg) >= n) // forward recursion while argument (rho) comparable or exceeds the value of order (n)
            j = cplx_div(j_1*(2*n - 1), arg) - j_2;
        else          // forward recursion through continued fractions for small arguments
            j = cplx_mul(j_1, spherical_jn_cplx_frac(n - 1, arg, EPS));

        out[out_offset + n] = j;
        j_2 = j_1;
        j_1 = j;
    }
}

__kernel void kernel_spherical_bessel_yn_test(
    {{ T.uint_t.name }} nmax,
    {{ T.uint_t.name }} nx,
    __global {{ T.float_t.name }} const *x,
    __global {{ T.float_t.name }} *out)
{
    size_t global_id = get_global_id(0);
    if (global_id >= nx)
        return;

    {{ T.float_t.name }} arg = x[global_id];
    {{ T.float_t.name }} sin_arg, cos_arg;
    sin_arg = sincos(arg, &cos_arg);

    size_t out_offset = global_id*(nmax + 1);

    // order n = 0
    {{ T.float_t.name }} y_2 = (arg != FP_0) ? -cos_arg/arg : FP_0;

    // order n = 1
    {{ T.float_t.name }} y_1 = (arg != FP_0) ? -FP_1/arg*(cos_arg/arg + sin_arg) : FP_0;

    {{ T.float_t.name }} y;

    if (nmax >= 0) out[out_offset] = y_2;
    if (nmax >= 1) out[out_offset + 1] = y_1;
    
    for(size_t n = 2; n <= nmax; ++n) {
        // order n >= 2
        y = y_1*(2*n - 1)/arg - y_2;

        out[out_offset + n] = y;
        y_2 = y_1;
        y_1 = y;
    }
}

__kernel void kernel_spherical_bessel_yn_cplx_test(
    {{ T.uint_t.name }} nmax,
    {{ T.uint_t.name }} nx,
    __global {{ T.complex_t.name }} const *x,
    __global {{ T.complex_t.name }} *out)
{
    size_t global_id = get_global_id(0);
    if (global_id >= nx)
        return;

    {{ T.complex_t.name }} arg = x[global_id];
    {{ T.complex_t.name }} sin_arg, cos_arg;
    sin_arg = sincos_cplx(arg, &cos_arg);

    size_t out_offset = global_id*(nmax + 1);

    // order n = 0
    {{ T.complex_t.name }} y_2 = (arg != FP_0) ? -cplx_div(cos_arg, arg) : FP_0;

    // order n = 1
    {{ T.complex_t.name }} y_1 = (arg != FP_0) ? cplx_mul(cplx_inv(arg), y_2 - sin_arg) : FP_0;

    {{ T.complex_t.name }} y;

    if (nmax >= 0) out[out_offset] = y_2;
    if (nmax >= 1) out[out_offset + 1] = y_1;
    
    for(size_t n = 2; n <= nmax; ++n) {
        // order n >= 2
        y = cplx_div(y_1*(2*n - 1), arg) - y_2;

        out[out_offset + n] = y;
        y_2 = y_1;
        y_1 = y;
    }
}

void __kernel kernel_mie_near_field_rect_grid_ehp(
    __constant {{ T.complex_t.name }} const *an,
    __constant {{ T.complex_t.name }} const *bn,
    __global {{ T.uint_t.name }} const *an_bn_len,
    __global {{ T.complex_t.name }} const *k,
    __global {{ T.complex_t.name }} const *e0,
    __global {{ T.float_t.name }} const *grid_origin,
    __global {{ T.float_t.name }} const *grid_step,
    __constant {{ T.float_t.name }} const *Tin,
    __constant {{ T.float_t.name }} const *Tout,
    __constant {{ T.float_t.name }} const *apodization_params,
    __global {{ T.int_t.name }} const *total_field_flag,
    __global {{ T.int_t.name }} const *accumulate_field_flag,
    __global {{ T.complex_t.name }} *E_out,
    __global {{ T.complex_t.name }} *H_out,
    __global {{ T.complex_t.name }} *P_out)
{
    {{ T.complex_t.name }} const cplx_1j = ({{ T.complex_t.name }})(FP_0, FP_1);

    size_t i_x = get_global_id(2);
    size_t i_y = get_global_id(1);
    size_t i_z = get_global_id(0);
    
    size_t grid_width = get_global_size(2);
    size_t grid_height = get_global_size(1);
    size_t grid_depth = get_global_size(0);

    if (i_x >= grid_width || i_y >= grid_height || i_z >= grid_depth)
        return;

    {{ T.float_t.name }} x_g = grid_origin[0] + i_x*grid_step[0];
    {{ T.float_t.name }} y_g = grid_origin[1] + i_y*grid_step[1];
    {{ T.float_t.name }} z_g = grid_origin[2] + i_z*grid_step[2];

    {{ T.float_t.name }} x = Tin[0]*x_g + Tin[1]*y_g + Tin[2]*z_g + Tin[3];
    {{ T.float_t.name }} y = Tin[4]*x_g + Tin[5]*y_g + Tin[6]*z_g + Tin[7];
    {{ T.float_t.name }} z = Tin[8]*x_g + Tin[9]*y_g + Tin[10]*z_g + Tin[11];
 
    {{ T.float_t.name }} r = sqrt(x*x + y*y + z*z);
    {{ T.complex_t.name }} rho = (*k)*r;
    {{ T.complex_t.name }} inv_rho = cplx_inv(rho);
    {{ T.complex_t.name }} rho_rho = cplx_mul(rho, rho);
    {{ T.complex_t.name }} sin_rho, cos_rho;
    sin_rho = sincos_cplx(rho, &cos_rho);

    {{ T.float_t.name }} cos_phi, sin_phi;
    {{ T.float_t.name }} r_xy = sqrt(x*x + y*y);
    cos_phi = (r_xy > FP_0) ? x/r_xy : FP_1;
    sin_phi = (r_xy > FP_0) ? y/r_xy : FP_0;
    //{{ T.float_t.name }} phi = atan2(y, x);
    //sin_phi = sincos(phi, &cos_phi);

    {{ T.float_t.name }} cos_theta, sin_theta;
    cos_theta = (r > FP_0) ? z/r : FP_1;
    sin_theta = sqrt(fmax(FP_1 - cos_theta*cos_theta, FP_0));
    //{{ T.float_t.name }} theta = acos(z/r);
    //sin_theta = sincos(theta, &cos_theta);

    {{ T.float_t.name }} tau_2 = cos_theta;
    {{ T.float_t.name }} tau_1 = FP(3.0)*(cos_theta*cos_theta - sin_theta*sin_theta);

    {{ T.float_t.name }} pi_2 = FP_1;
    {{ T.float_t.name }} pi_1 = FP(3.0)*cos_theta;

    {{ T.complex_t.name }} pol = *e0;

    {{ T.complex_t.name }} Es_r = ({{ T.complex_t.name }})(FP_0, FP_0);
    {{ T.complex_t.name }} Es_theta = ({{ T.complex_t.name }})(FP_0, FP_0);
    {{ T.complex_t.name }} Es_phi = ({{ T.complex_t.name }})(FP_0, FP_0);

    {{ T.complex_t.name }} Hs_r = ({{ T.complex_t.name }})(FP_0, FP_0);
    {{ T.complex_t.name }} Hs_theta = ({{ T.complex_t.name }})(FP_0, FP_0);
    {{ T.complex_t.name }} Hs_phi = ({{ T.complex_t.name }})(FP_0, FP_0);

    {{ T.complex_t.name }} spherical_j_2, spherical_y_2;

    {{ T.complex_t.name }} spherical_j_1 = cplx_mul(sin_rho, inv_rho);
    {{ T.complex_t.name }} spherical_y_1 = cplx_mul(-cos_rho, inv_rho);

    // starting with order n = 1 of spherical j and y
    {{ T.complex_t.name }} spherical_j = cplx_mul(inv_rho, spherical_j_1 - cos_rho);
    {{ T.complex_t.name }} spherical_y = cplx_mul(inv_rho, spherical_y_1 - sin_rho);

    for(size_t i=0; i < *an_bn_len; ++i) {
        {{ T.int_t.name }} n = ({{ T.int_t.name }})i + 1;
        {{ T.float_t.name }} n_fp = i + 1;
        {{ T.float_t.name }} n_plus_1 = n + 1;
        {{ T.float_t.name }} n_times_n_plus_1 = n_plus_1*n;

        {{ T.float_t.name }} amp_e_n = (2*n + FP_1)/(n*(n + FP_1));
        {{ T.complex_t.name }} e_n = 
            ((n & 3) == 0) ? ({{ T.complex_t.name }})( FP_1*amp_e_n,  FP_0) :
            ((n & 3) == 1) ? ({{ T.complex_t.name }})( FP_0,          FP_1*amp_e_n) :
            ((n & 3) == 2) ? ({{ T.complex_t.name }})(-FP_1*amp_e_n,  FP_0) :
                             ({{ T.complex_t.name }})( FP_0,         -FP_1*amp_e_n);

        // i = 0 ... starting with order n = 1 of spherical_j an spherical_y 
        if (i > 0) {
            if (length(rho) >= n) // forward recursion while argument (rho) comparable or exceeds the value of order (n)
                spherical_j = cplx_mul(spherical_j_1*(2*n - 1), inv_rho) - spherical_j_2;
            else          // forward recursion through continued fractions for small arguments
                spherical_j = cplx_mul(spherical_j_1, spherical_jn_cplx_frac(n - 1, rho, EPS));

            spherical_y = cplx_mul(spherical_y_1*(2*n - 1), inv_rho) - spherical_y_2;
        }

        {{ T.complex_t.name }} rho_spherical_j_prime =
            cplx_mul(rho, spherical_j_1) - spherical_j*(n + 1);
        {{ T.complex_t.name }} rho_spherical_y_prime =
            cplx_mul(rho, spherical_y_1) - spherical_y*(n + 1);

        {{ T.complex_t.name }} const CPLX_IMAG = ({{ T.complex_t.name }})(FP_0, FP_1);
        {{ T.complex_t.name }} xi =
            cplx_mul(rho, spherical_j) + cplx_mul(CPLX_IMAG, cplx_mul(rho, spherical_y));
        {{ T.complex_t.name }} xi_prime =
            (rho_spherical_j_prime + spherical_j) +
            cplx_mul(CPLX_IMAG, rho_spherical_y_prime + spherical_y);

        {{ T.float_t.name }} pi = (i == 0) ? pi_2 : (i == 1) ? pi_1 :
            pi_1*cos_theta*(2*n - 1)/(n - 1) - pi_2*n/(n - 1);

        {{ T.float_t.name }} tau = (i == 0) ? tau_2 : (i == 1) ? tau_1 :
            cos_theta*pi*n - pi_1*n_plus_1;

        {{ T.complex_t.name }} ai = an[i];
        {{ T.complex_t.name }} bi = bn[i];

        // Es_r = pol*cos(phi)*sin(theta)/(rho**2)*e_n*n*(n+1)*1j*an*xin*pin
        {{ T.complex_t.name }} cplx_amp = cplx_mul(cplx_mul(pol, e_n), cplx_mul_3(ai, xi, cplx_1j));
        Es_r += cplx_div(cplx_amp, rho_rho)*(cos_phi*sin_theta*n_times_n_plus_1*pi);

        // Es_theta = pol*cos(phi)/rho*e_n*(1j*an*xin_prime*taun - bn*xin*pin)
        {{ T.complex_t.name }} ai_xi_prime_tau_1j = cplx_mul_3(ai, xi_prime, cplx_1j)*tau;
        {{ T.complex_t.name }} bi_xi_pi = cplx_mul(bi, xi)*pi;
        cplx_amp = cplx_mul_3(pol, e_n, ai_xi_prime_tau_1j - bi_xi_pi);
        Es_theta += cplx_mul(cplx_amp, inv_rho)*(cos_phi);

        // Es_phi = pol*sin(phi)/rho*e_n*(bn*xin*taun - 1j*an*xin_prime*pin)
        {{ T.complex_t.name }} bi_xi_tau = cplx_mul(bi, xi)*tau;
        {{ T.complex_t.name }} ai_xi_prime_1j_pin = cplx_mul_3(ai, xi_prime, cplx_1j)*pi;
        cplx_amp = cplx_mul_3(pol, e_n, bi_xi_tau - ai_xi_prime_1j_pin);
        Es_phi += cplx_mul(cplx_amp, inv_rho)*(sin_phi);

        // Hs_r = pol*sin(phi)*sin(theta)/(rho**2)*e_n*n*(n+1)*1j*bn*xin*pin
        cplx_amp = cplx_mul(cplx_mul(pol, e_n), cplx_mul_3(bi, xi, cplx_1j));
        Hs_r += cplx_div(cplx_amp, rho_rho)*(sin_phi*sin_theta*pi*n_times_n_plus_1);

        // Hs_theta = pol*sin(phi)/rho*e_n*(1j*bn*xin_prime*taun - an*xin*pin)
        {{ T.complex_t.name }} bi_xi_prime_tau_1j = cplx_mul_3(bi, xi_prime, cplx_1j)*tau;
        {{ T.complex_t.name }} ai_xi_pi = cplx_mul(ai, xi)*pi;
        cplx_amp = cplx_mul_3(pol, e_n, bi_xi_prime_tau_1j - ai_xi_pi);
        Hs_theta += cplx_mul(cplx_amp, inv_rho)*(sin_phi);

        // Hs_phi = pol*cos(phi)/rho*e_n*(1j*bn*xin_prime*pin - an*xin*taun)
        {{ T.complex_t.name }} bi_xi_prime_1j_pi = cplx_mul_3(bi, xi_prime, cplx_1j)*pi;
        {{ T.complex_t.name }} ai_xi_tau = cplx_mul(ai, xi)*tau;
        cplx_amp = cplx_mul_3(pol, e_n, bi_xi_prime_1j_pi - ai_xi_tau);
        Hs_phi += cplx_mul(cplx_amp, inv_rho)*(cos_phi);

        if (i > 1) {
            pi_2 = pi_1;
            pi_1 = pi;
            tau_2 = tau_1;
            tau_1 = tau;
        }
        spherical_j_2 = spherical_j_1;
        spherical_y_2 = spherical_y_1;
        spherical_j_1 = spherical_j;
        spherical_y_1 = spherical_y;
    }

    // Transform the scattered fields E an H from spherical to cartesian coordinates
    {{ T.complex_t.name }} Es_x = (cos_phi*sin_theta)*Es_r + (cos_phi*cos_theta)*Es_theta - sin_phi*Es_phi;
    {{ T.complex_t.name }} Es_y = (sin_phi*sin_theta)*Es_r + (sin_phi*cos_theta)*Es_theta + cos_phi*Es_phi;
    {{ T.complex_t.name }} Es_z = cos_theta*Es_r           - sin_theta*Es_theta           + FP_0*Es_phi;

    {{ T.complex_t.name }} Hs_x = (cos_phi*sin_theta)*Hs_r + (cos_phi*cos_theta)*Hs_theta - sin_phi*Hs_phi;
    {{ T.complex_t.name }} Hs_y = (sin_phi*sin_theta)*Hs_r + (sin_phi*cos_theta)*Hs_theta + cos_phi*Hs_phi;
    {{ T.complex_t.name }} Hs_z = cos_theta*Hs_r           - sin_theta*Hs_theta           + FP_0*Hs_phi;

    {% if apodization is not none %}
    {{ T.float_t.name }} k_apo = apodization_{{ apodization }}(apodization_params[0], r_xy);
    Hs_x *= k_apo; Hs_y *= k_apo; Hs_z *= k_apo;
    Es_x *= k_apo; Es_y *= k_apo; Es_z *= k_apo;
    {% endif %}

    // Add input plane wave field to the scattered field if required.
    if (*total_field_flag) {
        {{ T.float_t.name }} c, s;
        s = sincos(((*k).x)*z, &c);
        {{ T.complex_t.name }} exp_1jkz = (({{ T.complex_t.name }})(c, s))*exp(-((*k).y)*z);;
        {{ T.complex_t.name }} Ein_x = cplx_mul(pol, exp_1jkz);
        {{ T.complex_t.name }} Hin_y = Ein_x;

        Es_x += Ein_x;
        Hs_y += Hin_y;
    }

    // Compute flat index into the output arrays.
    size_t pos = (i_x + (i_y + i_z*grid_height)*grid_width)*3;

    // Apply output transformation / rotation to E, H fields and save the results.
    {{ T.complex_t.name }} Es_out_x = Tout[0]*Es_x + Tout[1]*Es_y + Tout[2]*Es_z;
    {{ T.complex_t.name }} Es_out_y = Tout[4]*Es_x + Tout[5]*Es_y + Tout[6]*Es_z;
    {{ T.complex_t.name }} Es_out_z = Tout[8]*Es_x + Tout[9]*Es_y + Tout[10]*Es_z;

    {{ T.complex_t.name }} Hs_out_x = Tout[0]*Hs_x + Tout[1]*Hs_y + Tout[2]*Hs_z;
    {{ T.complex_t.name }} Hs_out_y = Tout[4]*Hs_x + Tout[5]*Hs_y + Tout[6]*Hs_z;
    {{ T.complex_t.name }} Hs_out_z = Tout[8]*Hs_x + Tout[9]*Hs_y + Tout[10]*Hs_z;

    E_out[pos]     = (*accumulate_field_flag) ? E_out[pos] + Es_out_x : Es_out_x;
    E_out[pos + 1] = (*accumulate_field_flag) ? E_out[pos + 1] + Es_out_y : Es_out_y;
    E_out[pos + 2] = (*accumulate_field_flag) ? E_out[pos + 2] + Es_out_z : Es_out_z;

    H_out[pos]     = (*accumulate_field_flag) ? H_out[pos] + Hs_out_x : Hs_out_x;
    H_out[pos + 1] = (*accumulate_field_flag) ? H_out[pos + 1] + Hs_out_y : Hs_out_y;
    H_out[pos + 2] = (*accumulate_field_flag) ? H_out[pos + 2] + Hs_out_z : Hs_out_z;

    // Compute and save the Poynting vector of the accumulated E, H fields.
    if (*accumulate_field_flag) {
        // reload the accumulated field if accumulating
        Es_out_x = E_out[pos]; Es_out_y = E_out[pos + 1]; Es_out_z = E_out[pos + 2];
        Hs_out_x = H_out[pos]; Hs_out_y = H_out[pos + 1]; Hs_out_z = H_out[pos + 2];
    }

    Hs_out_x.y = -Hs_out_x.y;
    Hs_out_y.y = -Hs_out_y.y;
    Hs_out_z.y = -Hs_out_z.y;

    P_out[pos]     =  cplx_mul(Es_out_y, Hs_out_z) - cplx_mul(Es_out_z, Hs_out_y);
    P_out[pos + 1] = -cplx_mul(Es_out_x, Hs_out_z) + cplx_mul(Es_out_z, Hs_out_x);
    P_out[pos + 2] =  cplx_mul(Es_out_x, Hs_out_y) - cplx_mul(Es_out_y, Hs_out_x);
}
'''

CL_MIE_FAR_FIELD_TEMPLATE = \
'''
void __kernel kernel_mie_far_field_rect_grid_ehp(
    __constant {{ T.complex_t.name }} const *an,
    __constant {{ T.complex_t.name }} const *bn,
    __global {{ T.uint_t.name }} const *an_bn_len,
    __global {{ T.complex_t.name }} const *k,
    __global {{ T.complex_t.name }} const *e0,
    __global {{ T.float_t.name }} const *grid_origin,
    __global {{ T.float_t.name }} const *grid_step,
    __constant {{ T.float_t.name }} const *Tin,
    __constant {{ T.float_t.name }} const *Tout,
    __constant {{ T.float_t.name }} const *apodization_params,
    __global {{ T.int_t.name }} const *total_field_flag,
    __global {{ T.int_t.name }} const *accumulate_field_flag,
    __global {{ T.complex_t.name }} *E_out,
    __global {{ T.complex_t.name }} *H_out,
    __global {{ T.complex_t.name }} *P_out)
{
    if (get_work_dim() != 3)
        return;

    size_t i_x = get_global_id(2);
    size_t i_y = get_global_id(1);
    size_t i_z = get_global_id(0);
    
    size_t grid_width = get_global_size(2);
    size_t grid_height = get_global_size(1);
    size_t grid_depth = get_global_size(0);

    if (i_x >= grid_width || i_y >= grid_height || i_z >= grid_depth)
        return;

    {{ T.float_t.name }} x_g = grid_origin[0] + i_x*grid_step[0];
    {{ T.float_t.name }} y_g = grid_origin[1] + i_y*grid_step[1];
    {{ T.float_t.name }} z_g = grid_origin[2] + i_z*grid_step[2];

    {{ T.float_t.name }} x = Tin[0]*x_g + Tin[1]*y_g + Tin[2]*z_g + Tin[3];
    {{ T.float_t.name }} y = Tin[4]*x_g + Tin[5]*y_g + Tin[6]*z_g + Tin[7];
    {{ T.float_t.name }} z = Tin[8]*x_g + Tin[9]*y_g + Tin[10]*z_g + Tin[11];
 
    {{ T.float_t.name }} r = sqrt(x*x + y*y + z*z);
    {{ T.complex_t.name }} rho = (*k)*r;
    {{ T.complex_t.name }} inv_rho = (({{ T.complex_t.name }})(rho.x, -rho.y))/(rho.x*rho.x + rho.y*rho.y);
    {{ T.complex_t.name }} inv_rho_rho = cplx_mul(inv_rho, inv_rho);

    {{ T.float_t.name }} cos_phi, sin_phi;
    {{ T.float_t.name }} r_xy = sqrt(x*x + y*y);
    cos_phi = (r_xy > FP_0) ? x/r_xy : FP_1;
    sin_phi = (r_xy > FP_0) ? y/r_xy : FP_0;
    //{{ T.float_t.name }} phi = atan2(y, x);
    //sin_phi = sincos(phi, &cos_phi);

    {{ T.float_t.name }} cos_theta, sin_theta;
    cos_theta = (r > FP_0) ? z/r : FP_1;
    sin_theta = sqrt(fmax(FP_1 - cos_theta*cos_theta, FP_0));
    //{{ T.float_t.name }} theta = acos(z/r);
    //sin_theta = sincos(theta, &cos_theta);

    {{ T.float_t.name }} tau_2 = cos_theta;
    {{ T.float_t.name }} tau_1 = FP(3.0)*(cos_theta*cos_theta - sin_theta*sin_theta);

    {{ T.float_t.name }} pi_2 = FP_1;
    {{ T.float_t.name }} pi_1 = FP(3.0)*cos_theta;

    {{ T.float_t.name }} s, c;
    s = sincos(rho.x, &c);
    {{ T.complex_t.name }} exp_1jrho = (({{ T.complex_t.name }})(c, s))*exp(-rho.y);
    {{ T.complex_t.name }} exp_1jrho_div_1jrho =
        (({{ T.complex_t.name }})(-rho.y*c + rho.x*s, -rho.y*s - rho.x*c))*
        (exp(-rho.y)/(rho.x*rho.x + rho.y*rho.y));
    // {{ T.complex_t.name }} exp_1jrho = ({{ T.complex_t.name }})(c, s);
    // {{ T.complex_t.name }} exp_1jrho_div_1jrho = (({{ T.complex_t.name }})(s, -c))/rho;

    {{ T.complex_t.name }} Es_r = ({{ T.complex_t.name }})(FP_0, FP_0);
    {{ T.complex_t.name }} Es_theta = ({{ T.complex_t.name }})(FP_0, FP_0);
    {{ T.complex_t.name }} Es_phi = ({{ T.complex_t.name }})(FP_0, FP_0);

    {{ T.complex_t.name }} Hs_r = ({{ T.complex_t.name }})(FP_0, FP_0);
    {{ T.complex_t.name }} Hs_theta = ({{ T.complex_t.name }})(FP_0, FP_0);
    {{ T.complex_t.name }} Hs_phi = ({{ T.complex_t.name }})(FP_0, FP_0);

    {{ T.complex_t.name }} pol = *e0;

    for(size_t i=0; i < *an_bn_len; ++i) {
        {{ T.int_t.name }} n = ({{ T.int_t.name }})i + 1;
        {{ T.float_t.name }} n_plus_1 = n + 1;
        {{ T.float_t.name }} n2_plus_1 = 2*n + 1;
        {{ T.float_t.name }} n2_plus_1_div_nn_plus_n = n2_plus_1/(n*(n + 1));

        {{ T.float_t.name }} pi = (i == 0) ? pi_2 : (i == 1) ? pi_1 : 
            pi_1*cos_theta*(2*n - 1)/(n - 1) - pi_2*n/(n - 1);

        {{ T.float_t.name }} tau = (i == 0) ? tau_2 : (i == 1) ? tau_1 :
            cos_theta*pi*n - pi_1*n_plus_1;

        // Es_r = pol*np.cos(phi)*sin(theta)/(rho**2)*exp(1j*rho)*(2*n + 1)*an*pi
        //{{ T.complex_t.name }} cplx_amp = cplx_mul_3(pol, exp_1jrho, ({{ T.complex_t.name }})an[i]);
        //Es_r += cplx_amp*(cos_phi*sin_theta*n2_plus_1*pi/rho_rho);
        {{ T.complex_t.name }} cplx_amp = cplx_mul_3(
            pol, exp_1jrho, cplx_mul(({{ T.complex_t.name }})an[i], inv_rho_rho));
        Es_r += cplx_amp*(cos_phi*sin_theta*n2_plus_1*pi);

        // Es_theta = pol*cos(phi)/(-1j*rho)*exp(1j*rho)*(2*n + 1)/(n*(n + 1))*(an*tau + bn*pi)
        {{ T.complex_t.name }} an_tau = an[i]*tau;
        {{ T.complex_t.name }} bn_pi = bn[i]*pi;
        cplx_amp = cplx_mul_3(pol, exp_1jrho_div_1jrho, an_tau + bn_pi);
        Es_theta += cplx_amp*(-cos_phi*n2_plus_1_div_nn_plus_n);

        // Es_phi = pol*sin(phi)/(1j*rho)*exp(1j*rho)*(2*n + 1)/(n*(n + 1))*(an*pi + bn*tau)
        {{ T.complex_t.name }} an_pi = an[i]*pi;
        {{ T.complex_t.name }} bn_tau = bn[i]*tau;
        cplx_amp = cplx_mul_3(pol, exp_1jrho_div_1jrho, an_pi + bn_tau);
        Es_phi += cplx_amp*(sin_phi*n2_plus_1_div_nn_plus_n);

        // Hs_r = pol*sin(phi)*sin(theta)/(rho**2)*exp(1j*rho)*(2*n + 1)*bn*pi
        //cplx_amp = cplx_mul_3(pol, exp_1jrho, bn[i]);
        //Hs_r += cplx_amp*(sin_phi*sin_theta*pi*n2_plus_1/rho_rho);
        cplx_amp = cplx_mul_3(pol, exp_1jrho, cplx_mul(bn[i], inv_rho_rho));
        Hs_r += cplx_amp*(sin_phi*sin_theta*pi*n2_plus_1);

        // Hs_theta = pol*sin(phi)/(-1j*rho)*exp(1j*rho)*(2*n + 1)/(n*(n + 1))*(bn*tau + an*pi)
        cplx_amp = cplx_mul_3(pol, exp_1jrho_div_1jrho, an_pi + bn_tau);
        Hs_theta += cplx_amp*(-sin_phi*n2_plus_1_div_nn_plus_n);

        // Hs_phi = pol*cos(phi)/(-1j*rho)*exp(1j*rho)*(2*n + 1)/(n*(n + 1))*(bn*pi + an*tau)
        cplx_amp = cplx_mul_3(pol, exp_1jrho_div_1jrho, an_tau + bn_pi);
        Hs_phi += cplx_amp*(-cos_phi*n2_plus_1_div_nn_plus_n);

        if (i > 1) {
            pi_2 = pi_1;
            pi_1 = pi;
            tau_2 = tau_1;
            tau_1 = tau;
        }
    }

    // Transform the scattered fields E an H from spherical to cartesian coordinates
    {{ T.complex_t.name }} Es_x = (cos_phi*sin_theta)*Es_r + (cos_phi*cos_theta)*Es_theta - sin_phi*Es_phi;
    {{ T.complex_t.name }} Es_y = (sin_phi*sin_theta)*Es_r + (sin_phi*cos_theta)*Es_theta + cos_phi*Es_phi;
    {{ T.complex_t.name }} Es_z = cos_theta*Es_r           - sin_theta*Es_theta           + FP_0*Es_phi;

    {{ T.complex_t.name }} Hs_x = (cos_phi*sin_theta)*Hs_r + (cos_phi*cos_theta)*Hs_theta - sin_phi*Hs_phi;
    {{ T.complex_t.name }} Hs_y = (sin_phi*sin_theta)*Hs_r + (sin_phi*cos_theta)*Hs_theta + cos_phi*Hs_phi;
    {{ T.complex_t.name }} Hs_z = cos_theta*Hs_r           - sin_theta*Hs_theta           + FP_0*Hs_phi;


    {% if apodization is not none %}
    {{ T.float_t.name }} k_apo = apodization_{{ apodization }}(apodization_params[0], r_xy);
    Hs_x *= k_apo; Hs_y *= k_apo; Hs_z *= k_apo;
    Es_x *= k_apo; Es_y *= k_apo; Es_z *= k_apo;
    {% endif %}

    // Add input plane wave field to the scattered field if required.
    if (*total_field_flag) {
        s = sincos(((*k).x)*z, &c);
        {{ T.complex_t.name }} exp_1jkz = (({{ T.complex_t.name }})(c, s))*exp(-((*k).y)*z);
        {{ T.complex_t.name }} Ein_x = cplx_mul(pol, exp_1jkz);
        {{ T.complex_t.name }} Hin_y = Ein_x;

        Es_x += Ein_x;
        Hs_y += Hin_y;
    }

    // Compute flat index into the output arrays.
    size_t pos = (i_x + (i_y + i_z*grid_height)*grid_width)*3;

    // Apply output transformation / rotation to E, H fields and save the results.
    {{ T.complex_t.name }} Es_out_x = Tout[0]*Es_x + Tout[1]*Es_y + Tout[2]*Es_z;
    {{ T.complex_t.name }} Es_out_y = Tout[4]*Es_x + Tout[5]*Es_y + Tout[6]*Es_z;
    {{ T.complex_t.name }} Es_out_z = Tout[8]*Es_x + Tout[9]*Es_y + Tout[10]*Es_z;

    {{ T.complex_t.name }} Hs_out_x = Tout[0]*Hs_x + Tout[1]*Hs_y + Tout[2]*Hs_z;
    {{ T.complex_t.name }} Hs_out_y = Tout[4]*Hs_x + Tout[5]*Hs_y + Tout[6]*Hs_z;
    {{ T.complex_t.name }} Hs_out_z = Tout[8]*Hs_x + Tout[9]*Hs_y + Tout[10]*Hs_z;

    E_out[pos]     = (*accumulate_field_flag) ? E_out[pos] + Es_out_x : Es_out_x;
    E_out[pos + 1] = (*accumulate_field_flag) ? E_out[pos + 1] + Es_out_y : Es_out_y;
    E_out[pos + 2] = (*accumulate_field_flag) ? E_out[pos + 2] + Es_out_z : Es_out_z;

    H_out[pos]     = (*accumulate_field_flag) ? H_out[pos] + Hs_out_x : Hs_out_x;
    H_out[pos + 1] = (*accumulate_field_flag) ? H_out[pos + 1] + Hs_out_y : Hs_out_y;
    H_out[pos + 2] = (*accumulate_field_flag) ? H_out[pos + 2] + Hs_out_z : Hs_out_z;

    // Compute and save the Poynting vector of the accumulated E, H fields.
    if (*accumulate_field_flag) {
        // reload the accumulated field if accumulating
        Es_out_x = E_out[pos]; Es_out_y = E_out[pos + 1]; Es_out_z = E_out[pos + 2];
        Hs_out_x = H_out[pos]; Hs_out_y = H_out[pos + 1]; Hs_out_z = H_out[pos + 2];
    }

    Hs_out_x.y = -Hs_out_x.y;
    Hs_out_y.y = -Hs_out_y.y;
    Hs_out_z.y = -Hs_out_z.y;

    P_out[pos]     =  cplx_mul(Es_out_y, Hs_out_z) - cplx_mul(Es_out_z, Hs_out_y);
    P_out[pos + 1] = -cplx_mul(Es_out_x, Hs_out_z) + cplx_mul(Es_out_z, Hs_out_x);
    P_out[pos + 2] =  cplx_mul(Es_out_x, Hs_out_y) - cplx_mul(Es_out_y, Hs_out_x);
};
'''


class Sphere(ClWorker):
    def __init__(self, *args,
                 apodization: Literal['cosine', 'hann', 'welch', 'nuttall',
                                      'blackman_nuttall', 'blackman_harris']
                                      | None = None,
                 **kwargs):
        '''
        Parameters
        ----------
        apodization: Literal['cosine', 'hann', 'welch', 'nuttall', 'blackman_nuttall', 'blackman_harris'] | None
            Scattered field apodization window function or None if apodization
            is not used.
        '''
        super().__init__(*args, **kwargs)

        self._apodization = apodization

        self._cl_an = self._cl_bn = self._cl_an_bn_len = None
        self._cl_grid_shape = self._cl_grid_origin = self._cl_grid_step = None
        self._cl_map_in = self._cl_map_out = None
        self._cl_k = None
        self._cl_total_field_flag = None
        self._cl_k = None
        self._cl_field_e = self._cl_field_h = self._cl_field_p = None
        self._cl_apodization_params = None

        self._np_an = self._np_bn = self._np_an_bn_len = None
        self._np_grid_shape = self._np_grid_origin = self._np_grid_step = None
        self._np_map_in = self._np_map_out = None
        self._np_k = None
        self._np_total_field_flag = None
        self._np_field_dx = self._np_field_dy = None
        self._np_field_e = self._np_field_h = self._np_field_p = None
        self._np_apodization_params = None

        self._np_map_in_pol_x = self._np_map_out_pol_x = None
        self._np_map_in_pol_y = self._np_map_out_pol_y = None

        self._kernel_mie_far_field_rect_grid_ehp_call = None
        self._kernel_mie_near_field_rect_grid_ehp_call = None

        self._initialized = False

        # building the OpenCL program
        if self.verbose:
            print(self.cl_source())

        t = time.perf_counter()
        if self.verbose:
            print('Starting OpenCL build ...')
        self.build()
        if self.verbose:
            print('OpenCL build complete ...')
        dt = time.perf_counter() - t
        if self.verbose:
            print('Kernel built in {:.6f} s'.format(dt))

    def cl_source(self) -> str:
        '''
        Returns OpenCL source code ready to be compiled.
        '''
        base_src = super().cl_source()
        src = '\n'.join([base_src,
                         CL_MIE_COMMON,
                         CL_MIE_FAR_FIELD_TEMPLATE,
                         CL_MIE_NEAR_FIELD_TEMPLATE])
        src_template = Environment(loader=BaseLoader).from_string(src)
        return src_template.render(T=self.types, apodization=self._apodization)

    def initialize(self, n_sphere: float | complex, n_medium: float | complex,
                   wavelength: float, diameter: float):
        '''
        Initialize the OpenCL pipeline for scattering by a spherical particle.
        Note that the spherical particle scatterer is located at
        (x, y, z) = (0, 0, 0).

        Parameters
        n_sphere: float | complex
            Refractive index of the sphere.
        n_mededium: float | complex
            Refractive index of the surrounding medium.
        wavelength: float
            Wavelength of light (m).
        diameter: float
            Sphere diameter (m)
        '''
        self._m = n_sphere/n_medium
        self._x = 2*np.pi*(diameter*0.5)/(wavelength/n_medium)
        self._n_stop = int(np.round(n_stop(self._x)))
        self._an, self._bn = an_bn(self._m, self._x, self._n_stop)

        self._n_sphere = n_sphere
        self._n_medium = n_medium
        self._wavelength = wavelength
        self._diameter = diameter
        self._k = 2.0*np.pi*n_medium/wavelength

        fp_dtype = self.types.float_t.dtype
        cplx_dtype = self.types.complex_t.dtype
        uint_dtype = self.types.uint_t.dtype
        int_dtype = self.types.int_t.dtype

        self._np_an = np.array(self._an, dtype=cplx_dtype)
        self._np_bn = np.array(self._bn, dtype=cplx_dtype)
        self._np_an_bn_len = np.array([len(self._an)], dtype=uint_dtype)
        self._np_k = np.array([self._k], dtype=cplx_dtype)
        self._np_ex0 = np.array([1.0], dtype=cplx_dtype)
        self._np_grid_origin = np.array([0.0, 0.0, 0.0], dtype=fp_dtype)
        self._np_grid_step = np.array([0.0, 0.0, 0.0], dtype=fp_dtype)
        self._np_total_field_flag = np.array([0], dtype=int_dtype)
        self._np_accumulate_field_flag = np.array([0], dtype=int_dtype)
        self._np_map_in = np.eye(4, dtype=fp_dtype)
        self._np_map_out = np.eye(4, dtype=fp_dtype)
        self._np_apodization_params = np.array([np.inf], dtype=fp_dtype)

        self._np_map_in_pol_x = np.eye(4, dtype=fp_dtype)
        self._np_map_out_pol_x = self._np_map_in_pol_x

        self._np_map_in_pol_y = np.array([[ 0, 1, 0, 0],
                                          [-1, 0, 0, 0],
                                          [ 0, 0, 1, 0],
                                          [ 0, 0, 0, 1]], dtype=fp_dtype)
        self._np_map_out_pol_y = np.array([[0, -1, 0, 0],
                                           [1,  0, 0, 0],
                                           [0,  0, 1, 0],
                                           [0,  0, 0, 1]], dtype=fp_dtype)

        mf = cl.mem_flags

        self._cl_an = cl.Buffer(
            self.cl_context, mf.READ_ONLY | mf.COPY_HOST_PTR,
            hostbuf=self._np_an)
        self._cl_bn = cl.Buffer(
            self.cl_context, mf.READ_ONLY | mf.COPY_HOST_PTR,
            hostbuf=self._np_bn)
        self._cl_an_bn_len = cl.Buffer(
            self.cl_context, mf.READ_ONLY | mf.COPY_HOST_PTR,
            hostbuf=self._np_an_bn_len)

        self._cl_k = cl.Buffer(
            self.cl_context, mf.READ_ONLY | mf.COPY_HOST_PTR,
            hostbuf=self._np_k)
        self._cl_ex0 = cl.Buffer(
            self.cl_context, mf.READ_ONLY | mf.COPY_HOST_PTR,
            hostbuf=self._np_ex0)

        self._cl_grid_origin = cl.Buffer(
            self.cl_context, mf.READ_ONLY | mf.COPY_HOST_PTR,
            hostbuf=self._np_grid_origin)
        self._cl_grid_step = cl.Buffer(
            self.cl_context, mf.READ_ONLY | mf.COPY_HOST_PTR,
            hostbuf=self._np_grid_step)

        self._cl_map_in = cl.Buffer(
            self.cl_context, mf.READ_ONLY | mf.COPY_HOST_PTR,
            hostbuf=self._np_map_in)
        self._cl_map_out = cl.Buffer(
            self.cl_context, mf.READ_ONLY | mf.COPY_HOST_PTR,
            hostbuf=self._np_map_out)

        self._cl_apodization_params = cl.Buffer(
            self.cl_context, mf.READ_ONLY | mf.COPY_HOST_PTR,
            hostbuf=self._np_apodization_params)

        self._cl_total_field_flag = cl.Buffer(
            self.cl_context, mf.READ_ONLY | mf.COPY_HOST_PTR,
            hostbuf=self._np_total_field_flag)
        self._cl_accumulate_field_flag = cl.Buffer(
            self.cl_context, mf.READ_ONLY | mf.COPY_HOST_PTR,
            hostbuf=self._np_accumulate_field_flag)

        self._kernel_mie_near_field_rect_grid_ehp_call = \
            self.program.kernel_mie_near_field_rect_grid_ehp
        self._kernel_mie_far_field_rect_grid_ehp_call = \
            self.program.kernel_mie_far_field_rect_grid_ehp
        for item in (self._kernel_mie_near_field_rect_grid_ehp_call,
                     self._kernel_mie_far_field_rect_grid_ehp_call):
            item.set_args(
                self._cl_an,                    # arg 0
                self._cl_bn,                    # arg 1
                self._cl_an_bn_len,             # arg 2
                self._cl_k,                     # arg 3
                self._cl_ex0,                   # arg 4
                self._cl_grid_origin,           # arg 5
                self._cl_grid_step,             # arg 6
                self._cl_map_in,                # arg 7
                self._cl_map_out,               # arg 8
                self._cl_apodization_params,    # arg 9
                self._cl_total_field_flag,      # arg 10
                self._cl_accumulate_field_flag, # arg 11
                self._cl_field_e,               # arg 12
                self._cl_field_h,               # arg 13
                self._cl_field_p,               # arg 14
            )

        self._initialized = True

    def _prepare_grid_kernel(self, grid_shape: Tuple[int, int, int]):
        '''
        Prepares the OpenCL grid kernel and related buffers for the given
        grid shape.

        Parameters
        ----------
        grid_shape: Tuple[int, int, int]
            Grid shape as a tuple (nz, ny, nx).
        '''
        n = np.prod(grid_shape)

        cplx_dtype = self.types.complex_t.dtype
        cplx_itemsize = cplx_dtype.itemsize
        field_size_bytes = int(cplx_itemsize*n*3)

        mf = cl.mem_flags

        if self._cl_field_e is None or self._cl_field_e.size < field_size_bytes:
            self._cl_field_e = cl.Buffer(
                self.cl_context, mf.READ_WRITE, field_size_bytes)
            self._kernel_mie_near_field_rect_grid_ehp_call.set_arg(
                12, self._cl_field_e)
            self._kernel_mie_far_field_rect_grid_ehp_call.set_arg(
                12, self._cl_field_e)

        if self._cl_field_h is None or self._cl_field_h.size < field_size_bytes:
            self._cl_field_h = cl.Buffer(
                self.cl_context, mf.READ_WRITE, field_size_bytes)
            self._kernel_mie_near_field_rect_grid_ehp_call.set_arg(
                13, self._cl_field_h)
            self._kernel_mie_far_field_rect_grid_ehp_call.set_arg(
                13, self._cl_field_h)

        if self._cl_field_p is None or self._cl_field_p.size < field_size_bytes:
            self._cl_field_p = cl.Buffer(
                self.cl_context, mf.READ_WRITE, field_size_bytes)
            self._kernel_mie_near_field_rect_grid_ehp_call.set_arg(
                14, self._cl_field_p)
            self._kernel_mie_far_field_rect_grid_ehp_call.set_arg(
                14, self._cl_field_p)

    def _field_grid(
            self,
            kernel: cl.Kernel,
            origin: Tuple[float, float, float],
            step: Tuple[float, float, float],
            size: Tuple[int, int, int],
            total: bool = False,
            polarization: Tuple[float | complex, float | complex] = (1.0, 0.0),
            e_out : np.ndarray | None = None,
            h_out : np.ndarray | None = None,
            p_out : np.ndarray | None = None,
            verbose: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        '''
        Computes scattered or total field for an incident plane
        wave in the direction of positive z-axis. The particle is located
        in the origin of the coordinate system (0, 0, 0).

        Parameters
        ----------
        kernel: cl.Kernel
            OpenCL kernel that will compute the fields.
        origin: Tuple[float, float, float]
            Origin of the rectangular grid as a tuple (xo, yo, zo) (m).
        step: Tuple[float, float, float]
            Grid step as a tuple (dx, dy, dz) (m).
        size: Tuple[int, int, int]
            Size of the grid as a tuple (nx, ny, nz).
        total: bool
            If True, total field is computed (scattered + incident) else ony
            the scattered field.
        polarization: Tuple[float | complex, float | complex]
            Polarization of the incident field in the x-y plane at z=0 as
            a tuple of complex numbers (Ex, Ey). Note that the length of the
            vector is normalized to unity before computations.
        e_out: np.ndarray | None
            Output numpy array for the computed electric field that must
            of the OpenCL floating-point type and shape (nz, ny, nx, 3),
            where the components of the electric field are organized as
            (Ex, Ey, Ez).
        h_out: np.ndarray | None
            Output numpy array for the computed magnetic field that must
            be of the OpenCL floating-point type and shape (nz, ny, nx, 3),
            where the components of the magnetic field are organized as
            (Hx, Hy, Hz).
        p_out: np.ndarray | None
            Output numpy array for the computed Poynting vector that must
            be of the OpenCL floating-point type and shape (nz, ny, nx, 3),
            where the components of the Poynting vector are organized as
            (Px, Py, Pz). Note that the components are complex numbers.

        Returns
        -------
        field_e: np.ndarray
            The computed electric field as a numpy array of shape
            (nz, ny, nx, 3), where the components of the electric field are
            organized as (Ex, Ey, Ez).
        field_h: np.ndarray
            The computed magnetic field as a numpy array of shape
            (nz, ny, nx, 3), where the components of the magnetic field are
            organized as (Hx, Hy, Hz).
        poynting: np.ndarray
            The computed Poynting vector as a numpy array of shape
            (nz, ny, nx, 3), where the components of the Poynting vector are
            organized as (Px, Py, Pz).
        '''
        t_1 = time.perf_counter()

        polarization = np.asarray(polarization)/np.linalg.norm(polarization)

        if not self._initialized:
            raise ValueError('OpenCL pipeline is uninitialized!')

        if len(origin) != 3:
            raise ValueError('Grid origin must be a tuple of 3 floats (x, y, z)!')

        if len(step) != 3:
            raise ValueError('Grid step / spacing must be a tuple of 3 floats (dx, dy, dz)!')

        if len(size) != 3:
            raise ValueError('Size of the grid must be a tuple of 3 integers (nx, ny, nz)!')

        total = bool(total)
        if bool(self._np_total_field_flag[0]) != total:
            self._np_total_field_flag[0] = total
            cl.enqueue_copy(self.cl_queue, self._cl_total_field_flag, self._np_total_field_flag)

        if np.any(self._np_grid_origin != origin):
            np.copyto(self._np_grid_origin, origin)
            cl.enqueue_copy(self.cl_queue, self._cl_grid_origin, self._np_grid_origin)

        if np.any(self._np_grid_step != step):
            np.copyto(self._np_grid_step, step)
            cl.enqueue_copy(self.cl_queue, self._cl_grid_step, self._np_grid_step)

        if self._np_accumulate_field_flag[0]:
            self._np_accumulate_field_flag[0] = 0
            cl.enqueue_copy(self.cl_queue, self._cl_accumulate_field_flag,
                            self._np_accumulate_field_flag)

        grid_shape = tuple(size[::-1])
        field_shape = grid_shape + (3,)

        self._prepare_grid_kernel(grid_shape)

        t_2 = time.perf_counter()

        if polarization[0] != 0:
            if np.any(self._np_map_in != self._np_map_in_pol_x):
                np.copyto(self._np_map_in, self._np_map_in_pol_x)
                cl.enqueue_copy(self.cl_queue,
                                self._cl_map_in, self._np_map_in)
                np.copyto(self._np_map_out, self._np_map_out_pol_x)
                cl.enqueue_copy(self.cl_queue,
                                self._cl_map_out, self._np_map_out)

            pol_x = complex(polarization[0])
            if self._np_ex0[0] != pol_x:
                self._np_ex0[0] = pol_x
                cl.enqueue_copy(self.cl_queue, self._cl_ex0, self._np_ex0)

            cl.enqueue_nd_range_kernel(
                self.cl_queue, kernel,
                grid_shape, None
            ).wait()

            if polarization[1] != 0:
                self._np_accumulate_field_flag[0] = 1
                cl.enqueue_copy(self.cl_queue,
                                self._cl_accumulate_field_flag,
                                self._np_accumulate_field_flag)

        if polarization[1] != 0:
            if np.any(self._np_map_in != self._np_map_in_pol_y):
                np.copyto(self._np_map_in, self._np_map_in_pol_y)
                cl.enqueue_copy(self.cl_queue,
                                self._cl_map_in, self._np_map_in)
                np.copyto(self._np_map_out, self._np_map_out_pol_y)
                cl.enqueue_copy(self.cl_queue,
                                self._cl_map_out, self._np_map_out)

            pol_y = complex(polarization[1])
            if self._np_ex0[0] != pol_y:
                self._np_ex0[0] = pol_y
                cl.enqueue_copy(self.cl_queue, self._cl_ex0, self._np_ex0)

            cl.enqueue_nd_range_kernel(
                self.cl_queue, kernel,
                grid_shape, None
            ).wait()

        t_3 = time.perf_counter()

        cplx_dtype = self.types.complex_t.dtype

        if e_out is None:
            e_out = np.empty(field_shape, dtype=cplx_dtype)
        if h_out is None:
            h_out = np.empty(field_shape, dtype=cplx_dtype)
        if p_out is None:
            p_out = np.empty(field_shape, dtype=cplx_dtype)

        cl.enqueue_copy(self.cl_queue, e_out, self._cl_field_e)
        cl.enqueue_copy(self.cl_queue, h_out, self._cl_field_h)
        cl.enqueue_copy(self.cl_queue, p_out, self._cl_field_p)

        t_4 = time.perf_counter()

        if self.verbose or verbose:
            print('Sphere._field_grid() with shape {}):'.format(grid_shape))
            print('  Kernel  :', kernel.function_name)
            print('  Prepare : {:.3f} s'.format(t_2 - t_1))
            print('  Compute : {:.3f} s'.format(t_3 - t_2))
            print('  Download: {:.3f} s'.format(t_4 - t_3))

        return e_out, h_out, p_out

    def near_field_grid(self, *args, **kwargs):
        '''
        Computes scattered or total near field for an incident plane
        wave in the direction of positive z-axis. The particle is located
        in the origin of the coordinate system (0, 0, 0).

        Parameters
        ----------
        origin: Tuple[float, float, float]
            Origin of the rectangular grid as a tuple (xo, yo, zo) (m).
        step: Tuple[float, float, float]
            Grid step as a tuple (dx, dy, dz) (m).
        size: Tuple[int, int, int]
            Size of the grid as a tuple (nx, ny, nz).
        total: bool
            If True, total field is computed (scattered + incident) else ony
            the scattered field.
        polarization: Tuple[float | complex, float | complex]
            Polarization of the incident field in the x-y plane at z=0 as
            a tuple of complex numbers (Ex, Ey). Note that the length of the
            vector is normalized to unity before computations.
        e_out: np.ndarray | None
            Output numpy array for the computed electric field that must
            of the OpenCL floating-point type and shape (nz, ny, nx, 3),
            where the components of the electric field are organized as
            (Ex, Ey, Ez).
        h_out: np.ndarray | None
            Output numpy array for the computed magnetic field that must
            be of the OpenCL floating-point type and shape (nz, ny, nx, 3),
            where the components of the magnetic field are organized as
            (Hx, Hy, Hz).
        p_out: np.ndarray | None
            Output numpy array for the computed Poynting vector that must
            be of the OpenCL floating-point type and shape (nz, ny, nx, 3),
            where the components of the Poynting vector are organized as
            (Px, Py, Pz). Note that the components are complex numbers.

        Returns
        -------
        field_e: np.ndarray
            The computed electric field as a numpy array of shape
            (nz, ny, nx, 3), where the components of the electric field are
            organized as (Ex, Ey, Ez).
        field_h: np.ndarray
            The computed magnetic field as a numpy array of shape
            (nz, ny, nx, 3), where the components of the magnetic field are
            organized as (Hx, Hy, Hz).
        poynting: np.ndarray
            The computed Poynting vector as a numpy array of shape
            (nz, ny, nx, 3), where the components of the Poynting vector are
            organized as (Px, Py, Pz).
        '''
        return self._field_grid(
            self._kernel_mie_near_field_rect_grid_ehp_call, *args, **kwargs)

    def far_field_grid(self, *args, **kwargs):
        '''
        Computes scattered or total far field for an incident plane
        wave in the direction of positive z-axis. The particle is located
        in the origin of the coordinate system (0, 0, 0).

        Parameters
        ----------
        origin: Tuple[float, float, float]
            Origin of the rectangular grid as a tuple (xo, yo, zo) (m).
        step: Tuple[float, float, float]
            Grid step as a tuple (dx, dy, dz) (m).
        size: Tuple[int, int, int]
            Size of the grid as a tuple (nx, ny, nz).
        total: bool
            If True, total field is computed (scattered + incident) else ony
            the scattered field.
        polarization: Tuple[float | complex, float | complex]
            Polarization of the incident field in the x-y plane at z=0 as
            a tuple of complex numbers (Ex, Ey). Note that the length of the
            vector is normalized to unity before computations.
        e_out: np.ndarray | None
            Output numpy array for the computed electric field that must
            of the OpenCL floating-point type and shape (nz, ny, nx, 3),
            where the components of the electric field are organized as
            (Ex, Ey, Ez).
        h_out: np.ndarray | None
            Output numpy array for the computed magnetic field that must
            be of the OpenCL floating-point type and shape (nz, ny, nx, 3),
            where the components of the magnetic field are organized as
            (Hx, Hy, Hz).
        p_out: np.ndarray | None
            Output numpy array for the computed Poynting vector that must
            be of the OpenCL floating-point type and shape (nz, ny, nx, 3),
            where the components of the Poynting vector are organized as
            (Px, Py, Pz). Note that the components are complex numbers.

        Returns
        -------
        field_e: np.ndarray
            The computed electric field as a numpy array of shape
            (nz, ny, nx, 3), where the components of the electric field are
            organized as (Ex, Ey, Ez).
        field_h: np.ndarray
            The computed magnetic field as a numpy array of shape
            (nz, ny, nx, 3), where the components of the magnetic field are
            organized as (Hx, Hy, Hz).
        poynting: np.ndarray
            The computed Poynting vector as a numpy array of shape
            (nz, ny, nx, 3), where the components of the Poynting vector are
            organized as (Px, Py, Pz).
        '''
        return self._field_grid(
            self._kernel_mie_far_field_rect_grid_ehp_call, *args, **kwargs)

    def cl_jn(self, n: int, x: np.ndarray) -> np.ndarray:
        '''
        Computes spherical bessel function of the first kind with real argument.

        Parameters
        ----------
        n: int
            Maximum order of the spherical Bessel function to to compute.
        x: np.ndarray
            A vector of real arguments for the spherical Bessel.

        Returns
        -------
        jn: np.ndarray
            A 2D numpy array of spherical Bessel functions with shape
            (nmax + 1, x.size):
            [[j_0(x[0]), j_0(x[1]), ... j_0(x[-1])],
             [j_1(x[0]), j_1(x[1]), ... j_1(x[-1])],
             ...
             [j_n(x[0]), j_n(x[1]), ... j_n(x[-1])]]
        '''
        fp_dtype = self.types.float_t.dtype
        fp_itemsize = fp_dtype.itemsize
        uint_dtype = self.types.uint_t.dtype
        uint_type = uint_dtype.type

        n_max = int(n)

        if np.isscalar(x):
            x = [x]
        np_x = np.ascontiguousarray(x, dtype=fp_dtype)

        mf = cl.mem_flags
        cl_x = cl.Buffer(self.cl_context, mf.READ_ONLY | mf.COPY_HOST_PTR,
                         hostbuf=np_x)
        cl_out = cl.Buffer(self.cl_context, mf.WRITE_ONLY,
                           np_x.size*(n_max + 1)*fp_itemsize)

        kernel = self.program.kernel_spherical_bessel_jn_test
        kernel.set_args(
            uint_type(n_max),
            uint_type(np_x.size),
            cl_x,
            cl_out)

        cl.enqueue_nd_range_kernel(
            self.cl_queue, kernel,
            [np_x.size], None
        ).wait()

        out = np.empty((np_x.size, n_max + 1), dtype=fp_dtype)
        cl.enqueue_copy(self.cl_queue, out, cl_out)

        return out

    def cl_jn_cplx(self, n: int, x: np.ndarray) -> np.ndarray:
        '''
        Computes spherical bessel function of the first kind
        with complex argument.

        Parameters
        ----------
        n: int
            Maximum order of the spherical Bessel function to to compute.
        x: np.ndarray
            A vector of complex arguments for the spherical Bessel.

        Returns
        -------
        jn: np.ndarray
            A 2D complex numpy array of spherical Bessel functions with shape
            (nmax + 1, x.size):
            [[j_0(x[0]), j_0(x[1]), ... j_0(x[-1])],
             [j_1(x[0]), j_1(x[1]), ... j_1(x[-1])],
             ...
             [j_n(x[0]), j_n(x[1]), ... j_n(x[-1])]]
        '''
        cplx_dtype = self.types.complex_t.dtype
        cplx_itemsize = cplx_dtype.itemsize
        uint_dtype = self.types.uint_t.dtype
        uint_type = uint_dtype.type

        n_max = int(n)

        if np.isscalar(x):
            x = [x]
        np_x = np.ascontiguousarray(x, dtype=cplx_dtype)

        mf = cl.mem_flags
        cl_x = cl.Buffer(self.cl_context, mf.READ_ONLY | mf.COPY_HOST_PTR,
                         hostbuf=np_x)
        cl_out = cl.Buffer(self.cl_context, mf.WRITE_ONLY,
                           np_x.size*(n_max + 1)*cplx_itemsize)

        kernel = self.program.kernel_spherical_bessel_jn_cplx_test
        kernel.set_args(
            uint_type(n_max),
            uint_type(np_x.size),
            cl_x,
            cl_out)

        cl.enqueue_nd_range_kernel(
            self.cl_queue, kernel,
            [np_x.size], None
        ).wait()

        out = np.empty((np_x.size, n_max + 1), dtype=cplx_dtype)
        cl.enqueue_copy(self.cl_queue, out, cl_out)

        return out

    def cl_yn(self, n: int, x: np.ndarray) -> np.ndarray:
        '''
        Computes spherical bessel function of the second kind.

        Parameters
        ----------
        n: int
            Maximum order of the spherical Bessel function to to compute.
        x: np.ndarray
            A vector of arguments for the spherical Bessel.

        Returns
        -------
        yn: np.ndarray
            A 2D numpy array of spherical Bessel functions with shape
            (nmax + 1, x.size):
            [[j_0(x[0]), j_0(x[1]), ... j_0(x[-1])],
             [j_1(x[0]), j_1(x[1]), ... j_1(x[-1])],
             ...
             [j_n(x[0]), j_n(x[1]), ... j_n(x[-1])]]
        '''
        fp_dtype = self.types.float_t.dtype
        fp_itemsize = fp_dtype.itemsize
        uint_dtype = self.types.uint_t.dtype
        uint_type = uint_dtype.type

        n_max = int(n)

        if np.isscalar(x):
            x = [x]
        np_x = np.ascontiguousarray(x, dtype=fp_dtype)

        mf = cl.mem_flags
        cl_x = cl.Buffer(self.cl_context, mf.READ_ONLY | mf.COPY_HOST_PTR,
                         hostbuf=np_x)
        cl_out = cl.Buffer(self.cl_context, mf.WRITE_ONLY,
                           np_x.size*(n_max + 1)*fp_itemsize)

        kernel = self.program.kernel_spherical_bessel_yn_test
        kernel.set_args(
            uint_type(n_max),
            uint_type(np_x.size),
            cl_x,
            cl_out)

        cl.enqueue_nd_range_kernel(
            self.cl_queue, kernel,
            [np_x.size], None
        ).wait()

        out = np.empty((np_x.size, n_max + 1), dtype=fp_dtype)
        cl.enqueue_copy(self.cl_queue, out, cl_out)

        return out

    def cl_yn_cplx(self, n: int, x: np.ndarray) -> np.ndarray:
        '''
        Computes spherical bessel function of the second kind with complex
        argument.

        Parameters
        ----------
        n: int
            Maximum order of the spherical Bessel function to to compute.
        x: np.ndarray
            A vector of complex arguments for the spherical Bessel.

        Returns
        -------
        yn: np.ndarray
            A 2D complex numpy array of spherical Bessel functions with shape
            (nmax + 1, x.size):
            [[j_0(x[0]), j_0(x[1]), ... j_0(x[-1])],
             [j_1(x[0]), j_1(x[1]), ... j_1(x[-1])],
             ...
             [j_n(x[0]), j_n(x[1]), ... j_n(x[-1])]]
        '''
        cplx_dtype = self.types.complex_t.dtype
        cplx_itemsize = cplx_dtype.itemsize
        uint_dtype = self.types.uint_t.dtype
        uint_type = uint_dtype.type

        n_max = int(n)

        if np.isscalar(x):
            x = [x]
        np_x = np.ascontiguousarray(x, dtype=cplx_dtype)

        mf = cl.mem_flags
        cl_x = cl.Buffer(self.cl_context, mf.READ_ONLY | mf.COPY_HOST_PTR,
                         hostbuf=np_x)
        cl_out = cl.Buffer(self.cl_context, mf.WRITE_ONLY,
                           np_x.size*(n_max + 1)*cplx_itemsize)

        kernel = self.program.kernel_spherical_bessel_yn_cplx_test
        kernel.set_args(
            uint_type(n_max),
            uint_type(np_x.size),
            cl_x,
            cl_out)

        cl.enqueue_nd_range_kernel(
            self.cl_queue, kernel,
            [np_x.size], None
        ).wait()

        out = np.empty((np_x.size, n_max + 1), dtype=cplx_dtype)
        cl.enqueue_copy(self.cl_queue, out, cl_out)

        return out

    @property
    def kz(self) -> float:
        ''' Wave number of the incident wave (0, 0, kz) '''
        return self._k

    @property
    def apodization(self) -> str | None:
        ''' Apodization window function or None. '''
        return self._apodization

    def get_apodization_r(self) -> float:
        ''' Apodization window radius (m). '''
        return self._np_apodization_params[0]

    def set_apodization_r(self, r: float):
        ''' Apodization window radius (m). '''
        if not self._initialized:
            raise ValueError('OpenCL pipeline is uninitialized!')
        if self._apodization is None:
            raise ValueError('Apodization is not available!')
        r = float(r)
        if r != self._np_apodization_params[0]:
            self._np_apodization_params[0] = r
            cl.enqueue_copy(self.cl_queue, self._cl_apodization_params,
                            self._np_apodization_params)

    apodization_r = property(get_apodization_r, set_apodization_r, None,
                             'Apodization window radius (m).')

    def get_diameter(self) -> float:
        ''' Sphere diameter (m). '''
        return self._diameter

    def set_diameter(self, d: float) -> float:
        ''' Sphere diameter (m). '''
        if not self._initialized:
            raise ValueError('OpenCL pipeline is uninitialized!')
        self._update_parameters(diameter=d)

    diameter = property(get_diameter, set_diameter, None,
                        'Sphere diameter (m).')

    def get_n_sphere(self) -> float | complex:
        ''' Refractive index of the sphere. '''
        return self._n_sphere

    def set_n_sphere(self, n: float | complex):
        ''' Set the refractive index of the surrounding medium. '''
        if not self._initialized:
            raise ValueError('OpenCL pipeline is uninitialized!')
        self._update_parameters(n_sphere=n)

    n_sphere = property(get_n_sphere, set_n_sphere, None,
                        'Refractive index of the sphere.')

    def get_n_medium(self) -> float | complex:
        ''' Refractive index of the surrounding medium. '''
        return self._n_medium

    def set_n_medium(self, n: float | complex):
        ''' Set the refractive index of the surrounding medium. '''
        if not self._initialized:
            raise ValueError('OpenCL pipeline is uninitialized!')
        self._update_parameters(n_medium=n)

    n_medium = property(get_n_medium, set_n_medium, None,
                        'Refractive index of the medium.')

    def get_wavelength(self) -> float:
        ''' Wavelength of light (m). '''
        return self._wavelength

    def set_wavelength(self, wavelength: float):
        ''' Change the wavelength (m) of light. '''
        if not self._initialized:
            raise ValueError('OpenCL pipeline is uninitialized!')

        self._update_params(wavelength=wavelength)

    wavelength = property(get_wavelength, set_wavelength, None,
                          'Wavelength of light (m).')

    def _update_parameters(self, wavelength: float | None = None,
                           n_sphere: float | complex | None = None,
                           n_medium: float | complex | None = None,
                           diameter: float | None = None):
        '''
        Update one or more parameters of the sphere, surrounding medium
        or wavelength of light, recompute the required parameters and
        update the OpenCL pipeline.

        Parameters
        ----------
        wavelength: float | None
            A new value for the wavelength (m) of light or None.
        n_sphere: float | complex | None
            A new value for the refractive index of the sphere or None.
        n_medium: float | complex | None
            A new value for the refractive index of the medium or None.
        diameter: float | None.
            A new value for the sphere diameter (m).
        '''
        wavelength = self._wavelength if wavelength is None else float(wavelength)
        n_sphere = self._n_sphere if n_sphere is None else n_sphere
        n_medium = self._n_medium if n_medium is None else n_medium
        diameter = self._diameter if diameter is None else float(diameter)
        m = n_sphere/n_medium

        wavelength = float(wavelength)
        x = 2.0*np.pi*(diameter*0.5)/(wavelength/n_medium)
        n_stop = int(np.round(n_stop(x)))

        if x != self._x or n_stop != self._n_stop or m != self._m:
            self._an, self._bn = an_bn(m, x, n_stop)
            if n_stop == self._n_stop:
                np.copyto(self._np_an, self._an)
                np.copyto(self._np_bn, self._bn)
            else:
                cplx_dtype = self.types.complex_t.dtype
                self._np_an = np.array(self._an, dtype=cplx_dtype)
                self._np_bn = np.array(self._bn, dtype=cplx_dtype)
                self._np_an_bn_len[0] = self._an.size
                cl.enqueue_copy(self.cl_queue,
                                self._cl_an_bn_len, self._np_an_bn_len)
            self.realloc_min(self._cl_an, None, self._np_an)
            self.realloc_min(self._cl_bn, None, self._np_bn)
            self._n_stop = n_stop
            self._x = x
            self._m = m
            k = 2.0*np.pi*n_medium/wavelength
            if self._k != k:
                self._k = k
                self._np_k[0] = k
                cl.enqueue_copy(self.cl_queue, self._cl_k, self._np_k)

        self._diameter = diameter
        self._wavelength = wavelength
        self._n_sphere = n_sphere
        self._n_medium = n_medium


if __name__ == '__main__':
    from xholo.common.visualization.field import plot_fields, plot_compare_fields
    import matplotlib.pyplot as pp

    dx = dy = dz = 0.0025e-6
    width, height = 1000, 1000
    depth = 1
    z_detector = 1.0e-6
    total_field = False
    n_sphere = 1.6 # + 1j*0.1
    n_medium = 1.33 # + 1j*0.1
    d_sphere = 1e-6
    wavelength = 550e-9
    polarization = (1.0, 0.0)
    k = 2.0*np.pi*n_medium/wavelength
    jn_yn_test = True
    apodization = None # None, 'cosine'
    apodization_r = 75e-6
    cl_types = ClTypesDouble
    cl_build_options = [] # '-cl-opt-disable', '-cl-mad-enable'

    extent = (-dx*(width - 1)*0.5 if width > 1 else -0.5*dx,
              dx*(width - 1)*0.5 if width > 1 else 0.5*dx,
              dy*(height - 1)*0.5 if height > 1 else 0.5*dy,
              -dy*(height - 1)*0.5 if height > 1 else -0.5*dy)

    sf = Sphere(cl.create_some_context(False),
                cl_types=cl_types,
                cl_build_options=cl_build_options,
                apodization=apodization, verbose=True)

    sf.initialize(n_sphere=n_sphere, n_medium=n_medium,
                  wavelength=wavelength, diameter=d_sphere)
    if apodization is not None:
        sf.apodization_r = apodization_r

    sn = Sphere(cl.create_some_context(False),
                cl_types=cl_types,
                cl_build_options=cl_build_options,
                apodization=apodization, verbose=True)

    sn.initialize(n_sphere=n_sphere, n_medium=n_medium,
                  wavelength=wavelength, diameter=d_sphere)
    if apodization is not None:
        sn.apodization_r = apodization_r

    jn_cl = yn_cl = jn_py = yn_py = None
    if jn_yn_test:
        from scipy.special import spherical_jn, spherical_yn

        x = np.arange(-0.5*dx*(width - 1), 0.5*dx*width, dx)
        y = np.arange(-0.5*dy*(height - 1), 0.5*dy*height, dy)
        z = np.array([z_detector])
        Z, Y, X = np.meshgrid(z, y, x, indexing='ij')
        R = np.sqrt(X**2 + Y**2 + Z**2)
        rho = R*k
        rho_flat = rho.flatten()
        nmax = sf._n_stop

        jn_cl = sf.cl_jn_cplx(nmax, rho_flat)
        yn_cl = sf.cl_yn_cplx(nmax, rho_flat)

        jn_py = np.empty((rho_flat.size, nmax + 1), dtype=complex)
        yn_py = np.empty((rho_flat.size, nmax + 1), dtype=complex)
        for n in range(nmax + 1):
            jn_py[:, n] = spherical_jn(n, rho_flat)
            yn_py[:, n] = spherical_yn(n, rho_flat)

        djn = (jn_cl - jn_py)/np.abs(jn_py)
        djn.shape = (*X.shape, nmax + 1)
        dyn = (yn_cl - yn_py)/np.abs(yn_py)
        dyn.shape = (*X.shape, nmax + 1)

        nw = int(np.ceil(np.sqrt(nmax + 1)))

        fig_jn, ax_jn = pp.subplots(nw, nw)
        if nw == 1:
            ax_jn = np.reshape(ax_jn, (1, 1))
        fig_jn.canvas.manager.set_window_title('Jn Errors')

        fig_yn, ax_yn = pp.subplots(nw, nw)
        if nw == 1:
            ax_yn = np.reshape(ax_yn, (1, 1))
        fig_yn.canvas.manager.set_window_title('Yn Errors')
        for n in range(nmax + 1):
            djn_vals = np.squeeze(djn[..., n])
            dyn_vals = np.squeeze(dyn[..., n])
            if djn_vals.ndim <= 1:
                djn_vals.shape = dyn_vals.shape = (djn_vals.size, 1)
            ax_jn[n//nw, n % nw].set_title('j_{}'.format(n))
            ax_jn[n//nw, n % nw].imshow(np.abs(djn_vals), extent=extent)
            ax_yn[n//nw, n % nw].set_title('y_{}'.format(n))
            ax_yn[n//nw, n % nw].imshow(np.abs(dyn_vals), extent=extent)

    Ef, Hf, Pf = sf.far_field_grid(
        origin=[-dx*(width - 1)*0.5, -dy*(height - 1)*0.5, z_detector],
        step=[dx, dy, dz],
        size=[width, height, depth],
        total=total_field,
        polarization=polarization
    )
    plot_fields(Ef, Hf, Pf, 'OpenCL - Far field', extent)

    En, Hn, Pn = sn.near_field_grid(
        origin=[-dx*(width - 1)*0.5, -dy*(height - 1)*0.5, z_detector],
        step=[dx, dy, dz],
        size=[width, height, depth],
        total=total_field,
        polarization=polarization
    )
    plot_fields(En, Hn, Pn, 'OpenCL - Near field', extent)

    plot_compare_fields(En, Hn, Pn, Ef, Hf, Pf, 'OpenCL Near vs Far field')


    from xholo.mie.sphere import Sphere as PySphere
    s_py = PySphere(n_sph=n_sphere, n_med=n_medium,
                    wavelength=wavelength, diameter=d_sphere)

    x = np.arange(-dx*(width - 1)*0.5, dx*width*0.5, dx)
    y = np.arange(-dy*(height - 1)*0.5, dy*height*0.5, dy)
    z = np.array([z_detector])
    Z, Y, X = np.meshgrid(z, y, x, indexing='ij')

    t1 = time.perf_counter()
    Ef_py_s, Hf_py_s = s_py.far_field(X, Y, Z, polarization=polarization)
    pw = s_py.incident_wave(z, polarization=polarization)
    if total_field:
        Ef_py = Ef_py_s + pw.E[0]
        Hf_py = Hf_py_s + pw.H[0]
    else:
        Ef_py, Hf_py = Ef_py_s, Hf_py_s
    Pf_py = np.cross(Ef_py, Hf_py.conj())
    t2 = time.perf_counter()
    print('Sphere.far_field: {:.3f}'.format(t2 - t1))
    plot_fields(Ef_py, Hf_py, Pf_py, 'Python - Far field', extent)
    plot_compare_fields(Ef, Hf, Pf, Ef_py, Hf_py, Pf_py, 'OpenCL vs Python - Far field')


    t1 = time.perf_counter()
    En_py_s, Hn_py_s = s_py.near_field(X, Y, Z, polarization=polarization)
    pw = s_py.incident_wave(z, polarization=polarization)
    if total_field:
        En_py = En_py_s + pw.E[0]
        Hn_py = Hn_py_s + pw.H[0]
    else:
        En_py, Hn_py = En_py_s, Hn_py_s
    Pn_py = np.cross(En_py, Hn_py.conj())
    t2 = time.perf_counter()
    plot_fields(En_py, Hn_py, Pn_py, 'Python - Near field', extent)
    plot_compare_fields(En, Hn, Pn, En_py, Hn_py, Pn_py, 'OpenCL vs Python - Near field')
    print('Sphere.near_field: {:.3f}'.format(t2 - t1))

    pp.show()
