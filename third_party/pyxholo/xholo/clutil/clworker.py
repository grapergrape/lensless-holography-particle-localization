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
from typing import List, Tuple

import numpy as np
import pyopencl as cl
from jinja2 import Environment, BaseLoader

from xholo.clutil import cltypes


CL_COMMON_CODE = '\n'.join([
    '{% if T.float_t.name == "float" %}',
    '#define FP(value)   value##f',
    '#define EPS         FP(1.1920929e-07)',
    '{%- else -%}',
    '#define FP(value)   value',
    '#define EPS         FP(2.220446049250313e-16)',
    '{%- endif %}',
    '',
    '#define PI          FP(3.141592653589793)',
    '#define FP_0        FP(0.0)',
    '#define FP_1        FP(1.0)',
    '#define FP_2        FP(2.0)',
    '#define FP_4        FP(4.0)',
    '#define FP_9        FP(9.0)',
])


class ClTypes:
    pass


class ClTypesSingle(ClTypes):
    int_t = cltypes.cl_int
    uint_t = cltypes.cl_uint
    float_t = cltypes.cl_float
    complex_t = cltypes.cl_complex64


class ClTypesDouble(ClTypes):
    int_t = cltypes.cl_int
    uint_t = cltypes.cl_uint
    float_t = cltypes.cl_double
    complex_t = cltypes.cl_complex128


class ClWorker:
    def __init__(self, cl_devices: str | cl.Device | List['cl.Device'] |
                 cl.Context | cl.CommandQueue | None = None,
                 cl_build_options: List[str] | None = None,
                 cl_types: ClTypes = ClTypesSingle, verbose: bool = False):
        '''
        Initialize and prepare an OpenCL worker.

        Parameters
        ----------
        cl_devices: str | cl.Device | List['cl.Device'] | cl.Context | cl.CommandQueue | None
            Opencl device, device list, opencl context or opencl queue.
        cl_types: ClTypes
            A set of data types that will be used by this worker instance.
        verbose: bool
            Enables verbose output.
        '''
        self._cl_types = cl_types
        if cl_build_options is None:
            cl_build_options = []
        self._cl_build_options = cl_build_options
        self._queue = None

        self._program = None

        self._verbose = bool(verbose)

        if cl_devices is None:
            cl_devices = cl.create_some_context()

        if isinstance(cl_devices, cl.Device):
            self._queue = cl.CommandQueue(cl.Context([cl_devices]))
        elif isinstance(cl_devices, (list, tuple)):
            self._queue = cl.CommandQueue(cl.Context(cl_devices))
        elif isinstance(cl_devices, cl.Context):
            self._queue = cl.CommandQueue(cl_devices)
        elif isinstance(cl_devices, cl.CommandQueue):
            self._queue = cl_devices

    def cl_defines(self) -> List[Tuple[str, int | str | float]]:
        ''' Returns a list of OpenCL defines. '''
        return []

    def cl_declarations(self) -> str:
        ''' Returns OpenCL declarations as a string. '''
        return ''

    def cl_source(self) -> str:
        ''' Returns OpenCL source code as a string. '''
        return ''

    def build(self):
        # check uniqueness of defines
        defines = self.cl_defines()
        names = tuple(name for name, _ in defines)
        names_set = set(names)
        if len(names_set) < len(names):
            for name in names:
                if names.count(name) > 1:
                    raise ValueError('Found duplicate defines for "{}"!'.format())
        defines_list = []
        for name, value in defines:
            if isinstance(value, (str, int)):
                defines_list.append('#define {} {}'.format(name, value))
            else:
                raise ValueError("Unsupported define value {}!".format(value))
        defines_str = '\n'.join(defines_list)

        src = '\n'.join([
            Environment(loader=BaseLoader).from_string(
                CL_COMMON_CODE).render(T=self.types), '',
            defines_str, '',
            self.cl_declarations(), '',
            self.cl_source()
        ])
        self._program = cl.Program(self.cl_context, src).build(
            options=self.cl_build_options)

    def realloc_min(self, buffer: cl.Buffer, minsize: int | None = None,
                    hostbuf: np.ndarray | None = None) -> cl.Buffer:
        '''
        Reallocate an existing buffer to meat the specified minimum
        size (bytes) or size of the hostbuf. If the existing buffer is
        sufficiently large, keep the buffer.

        Parameters
        ----------
        buffer: cl.Buffer
            Existing OpenCL buffer instance.
        minsize: int | None
            The required minimum buffer size in bytes. If None, hostbuf
            must be specified.
        hostbuf: np.ndarray
            Host buffer / numpy array that should fit inside the OpenCL buffer.
            If None, the required buffer size (bytes) must be specified.
            If not None, the OpenCL buffer is initialized with the
            hostbuf  data.

        Returns
        -------
        buffer: cl.Buffer
            OpenCl buffer with the required minimum size and if hostbuf is
            not None, initialized with data from hostbuf.
        '''
        if size is None and hostbuf is None:
            raise ValueError('At least one of the size or hostbuf arguments '
                             'must be specified!')
        if size is None:
            size = hostbuf.size*hostbuf.dtype.itemsize
        if buffer.size < size:
            buffer = cl.Buffer(self.cl_context, buffer.flags, size)
        if hostbuf is not None:
            cl.enqueue_copy(self.cl_queue, buffer, hostbuf)

        return buffer

    @property
    def cl_queue(self) -> cl.CommandQueue | None:
        return self._queue

    @property
    def cl_context(self) -> cl.Context | None:
        if self._queue is not None:
            return self._queue.context
        return None

    @property
    def cl_devices(self) -> List[cl.Device] | None:
        if self._queue is not None:
            return self._queue.context.devices
        return None

    @property
    def is_valid(self) -> bool:
        return self._queue is not None

    @property
    def types(self) -> ClTypes:
        return self._cl_types

    @property
    def cl_build_options(self) -> List[str]:
        return self._cl_build_options

    @property
    def verbose(self) -> bool:
        return self._verbose

    @property
    def program(self) -> cl.Program | None:
        return self._program
