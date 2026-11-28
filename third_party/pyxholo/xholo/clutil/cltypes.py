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

import ctypes
import numpy as np

class _CLScalar:
    def __repr__(self):
        return '{}({})'.format(self.__class__.__name__, self.value)

    @classmethod
    def vector(cls, n: int):
        if n not in (2, 3, 4, 8, 16):
            raise ValueError(
                'OpenCL vector types must be of length 2, 3, 4, 8 or 16!')
        return cls._VECTORS[{2:0, 3:1, 4:2, 8:3, 16:4}.get(n)]

    def __str__(self):
        return self.__repr__()


class _CLVector2:
    def _get_x(self):
        return self[0]

    def _set_x(self, value):
        self[0] = value

    x = property(_get_x, _set_x)

    def _get_y(self):
        return self[1]

    def _set_y(self, value):
        self[1] = value

    y = property(_get_y, _set_y)

    def __repr__(self):
        return '{}({}, {})'.format(
            self.__class__.__name__, self[0], self[1])

    def __str__(self):
        return self.__repr__()


class _CLVector3(_CLVector2):
    def _get_z(self):
        return self[2]

    def _set_z(self, value):
        self[2] = value

    z = property(_get_z, _set_z)

    def __repr__(self):
        return '{}({}, {}, {})'.format(
            self.__class__.__name__, self[0], self[1], self[2])


class _CLVector4(_CLVector3):
    def _get_w(self):
        return self[3]

    def _set_w(self, value):
        self[3] = value

    w = property(_get_w, _set_w)

    def __repr__(self):
        return '{}{}'.format(self.__class__.__name__, tuple(self))


class _CLVector8(_CLVector4):
    pass

class _CLVector16(_CLVector8):
    pass

class _np_dtype_int8:
    dtype = np.dtype(np.int8)
class _np_dtype_uint8:
    dtype = np.dtype(np.uint8)

class _np_dtype_int16:
    dtype = np.dtype(np.int16)
class _np_dtype_uint16:
    dtype = np.dtype(np.uint16)

class _np_dtype_int32:
    dtype = np.dtype(np.int32)
class _np_dtype_uint32:
    dtype = np.dtype(np.uint32)

class _np_dtype_int64:
    dtype = np.dtype(np.int64)
class _np_dtype_uint64:
    dtype = np.dtype(np.uint64)

class _np_dtype_float32:
    dtype = np.dtype(np.float32)
class _np_dtype_float64:
    dtype = np.dtype(np.float64)

class _np_dtype_complex64:
    dtype = np.dtype(np.complex64)
class _np_dtype_complex128:
    dtype = np.dtype(np.complex128)

class cl_char2(_CLVector2, _np_dtype_int8, ctypes.c_char*2):
    name = 'char2'
class cl_char3(_CLVector3, _np_dtype_int8, ctypes.c_char*4):
    name = 'char3'
class cl_char4(_CLVector4, _np_dtype_int8, ctypes.c_char*4):
    name = 'char4'
class cl_char8(_CLVector8, _np_dtype_int8, ctypes.c_char*8):
    name = 'char8'
class cl_char16(_CLVector16, _np_dtype_int8, ctypes.c_char*16):
    name = 'char16'
class cl_char(_CLScalar,_np_dtype_int8, ctypes.c_char):
    name = 'char'
    _VECTORS = (cl_char2, cl_char3, cl_char4, cl_char8, cl_char16)

class cl_uchar2(_CLVector2, _np_dtype_uint8, ctypes.c_ubyte*2):
    name = 'uchar2'
class cl_uchar3(_CLVector3, _np_dtype_uint8, ctypes.c_ubyte*4):
    name = 'uchar3'
class cl_uchar4(_CLVector4, _np_dtype_uint8, ctypes.c_ubyte*4):
    name = 'uchar4'
class cl_uchar8(_CLVector8, _np_dtype_uint8, ctypes.c_ubyte*8):
    name = 'uchar8'
class cl_uchar16(_CLVector16, _np_dtype_uint8, ctypes.c_ubyte*16):
    name = 'uchar16'
class cl_uchar(_CLScalar, _np_dtype_uint8, ctypes.c_ubyte):
    name = 'uchar'
    _VECTORS = (cl_uchar2, cl_uchar3, cl_uchar4, cl_uchar8, cl_uchar16)

class cl_short2(_CLVector2, _np_dtype_int16, ctypes.c_int16*2):
    name = 'short2'
class cl_short3(_CLVector3, _np_dtype_int16, ctypes.c_int16*4):
    name = 'short3'
class cl_short4(_CLVector4, _np_dtype_int16, ctypes.c_int16*4):
    name = 'short4'
class cl_short8(_CLVector8, _np_dtype_int16, ctypes.c_int16*8):
    name = 'short8'
class cl_short16(_CLVector16, _np_dtype_int16, ctypes.c_int16*16):
    name = 'short16'
class cl_short(_CLScalar, _np_dtype_int16, ctypes.c_int16):
    name = 'short'
    _VECTORS = (cl_short2, cl_short3, cl_short4, cl_short8, cl_short16)

class cl_ushort2(_CLVector2, _np_dtype_uint16, ctypes.c_uint16*2):
    name = 'ushort2'
class cl_ushort3(_CLVector3, _np_dtype_uint16, ctypes.c_uint16*4):
    name = 'ushort3'
class cl_ushort4(_CLVector4, _np_dtype_uint16, ctypes.c_uint16*4):
    name = 'ushort4'
class cl_ushort8(_CLVector8, _np_dtype_uint16, ctypes.c_uint16*8):
    name = 'ushort8'
class cl_ushort16(_CLVector16, _np_dtype_uint16, ctypes.c_uint16*16):
    name = 'ushort16'
class cl_ushort(_CLScalar, _np_dtype_uint16, ctypes.c_uint16):
    name = 'ushort'
    _VECTORS = (cl_ushort2, cl_ushort3, cl_ushort4, cl_ushort8, cl_ushort16)

class cl_int2(_CLVector2, _np_dtype_int32, ctypes.c_int32*2):
    name = 'int2'
class cl_int3(_CLVector3, _np_dtype_int32, ctypes.c_int32*4):
    name = 'int3'
class cl_int4(_CLVector4, _np_dtype_int32, ctypes.c_int32*4):
    name = 'int4'
class cl_int8(_CLVector8, _np_dtype_int32, ctypes.c_int32*8):
    name = 'int8'
class cl_int16(_CLVector16, _np_dtype_int32, ctypes.c_int32*16):
    name = 'int16'
class cl_int(_CLScalar, _np_dtype_int32, ctypes.c_int32):
    name = 'int'
    _VECTORS = (cl_int2, cl_int3, cl_int4, cl_int8, cl_int16)

class cl_uint2(_CLVector2, _np_dtype_uint32, ctypes.c_uint32*2):
    name = 'uint2'
class cl_uint3(_CLVector3, _np_dtype_uint32, ctypes.c_uint32*4):
    name = 'uint3'
class cl_uint4(_CLVector4, _np_dtype_uint32, ctypes.c_uint32*4):
    name = 'uint4'
class cl_uint8(_CLVector8, _np_dtype_uint32, ctypes.c_uint32*8):
    name = 'uint8'
class cl_uint16(_CLVector16, _np_dtype_uint32, ctypes.c_uint32*16):
    name = 'uint16'
class cl_uint(_CLScalar, _np_dtype_uint32, ctypes.c_uint32):
    name = 'uint'
    _VECTORS = (cl_uint2, cl_uint3, cl_uint4, cl_uint8, cl_uint16)

class cl_long2(_CLVector2, _np_dtype_int64, ctypes.c_int64*2):
    name = 'long2'
class cl_long3(_CLVector3, _np_dtype_int64, ctypes.c_int64*4):
    name = 'long3'
class cl_long4(_CLVector4, _np_dtype_int64, ctypes.c_int64*4):
    name = 'long4'
class cl_long8(_CLVector8, _np_dtype_int64, ctypes.c_int64*8):
    name = 'long8'
class cl_long16(_CLVector16, _np_dtype_int64, ctypes.c_int64*16):
    name = 'long16'
class cl_long(_CLScalar, _np_dtype_int64, ctypes.c_int64):
    name = 'long'
    _VECTORS = (cl_long2, cl_long3, cl_long4, cl_long8, cl_long16)

class cl_ulong2(_CLVector2, _np_dtype_uint64, ctypes.c_uint64*2):
    name = 'ulong2'
class cl_ulong3(_CLVector3, _np_dtype_uint64, ctypes.c_uint64*4):
    name = 'ulong3'
class cl_ulong4(_CLVector4, _np_dtype_uint64, ctypes.c_uint64*4):
    name = 'ulong4'
class cl_ulong8(_CLVector8, _np_dtype_uint64, ctypes.c_uint64*8):
    name = 'ulong8'
class cl_ulong16(_CLVector16, _np_dtype_uint64, ctypes.c_uint64*16):
    name = 'ulong16'
class cl_ulong(_CLScalar, _np_dtype_uint64, ctypes.c_uint64):
    name = 'ulong'
    _VECTORS = (cl_ulong2, cl_ulong3, cl_ulong4, cl_ulong8, cl_ulong16)

class cl_float2(_CLVector2, _np_dtype_float32, ctypes.c_float*2):
    name = 'float2'
class cl_float3(_CLVector3, _np_dtype_float32, ctypes.c_float*4):
    name = 'float3'
class cl_float4(_CLVector4, _np_dtype_float32, ctypes.c_float*4):
    name = 'float4'
class cl_float8(_CLVector8, _np_dtype_float32, ctypes.c_float*8):
    name = 'float8'
class cl_float16(_CLVector16, _np_dtype_float32, ctypes.c_float*16):
    name = 'float16'
class cl_float(_CLScalar, _np_dtype_float32, ctypes.c_float):
    name = 'float'
    _VECTORS = (cl_float2, cl_float3, cl_float4, cl_float8, cl_float16)

class cl_double2(_CLVector2, _np_dtype_float64, ctypes.c_double*2):
    name = 'double2'
class cl_double3(_CLVector3, _np_dtype_float64, ctypes.c_double*4):
    name = 'double3'
class cl_double4(_CLVector4, _np_dtype_float64, ctypes.c_double*4):
    name = 'double4'
class cl_double8(_CLVector8, _np_dtype_float64, ctypes.c_double*8):
    name = 'double8'
class cl_double16(_CLVector16, _np_dtype_float64, ctypes.c_double*16):
    name = 'double16'
class cl_double(_CLScalar, _np_dtype_float64, ctypes.c_double):
    name = 'double'
    _VECTORS = (cl_double2, cl_double3, cl_double4, cl_double8, cl_double16)


class _CLComplex:
    def _get_real(self):
        return self[0]

    def _set_real(self, value):
        self[0] = value

    real = property(_get_real, _set_real)

    def _get_imag(self):
        return self[1]

    def _set_imag(self, value):
        self[1] = value

    imag = property(_get_imag, _set_imag)

    def __repr__(self):
        return '{}({}, 1j * {})'.format(
            self.__class__.__name__, self[0], self[1])

    def __str__(self):
        return self.__repr__()


class cl_complex64(_CLComplex, _np_dtype_complex64, _CLVector2, ctypes.c_float*2):
    name = 'float2'

class cl_complex128(_CLComplex, _np_dtype_complex128, _CLVector2, ctypes.c_double*2):
    name = 'double2'

# aliases
cl_byte = cl_char
cl_ubyte = cl_uchar
cl_int8_t = cl_char
cl_uint8_t = cl_uchar
cl_int16_t = cl_short
cl_uint16_t = cl_ushort
cl_int32_t = cl_int
cl_uint32_t = cl_uint
cl_int64_t = cl_long
cl_uint64_t = cl_ulong
cl_float32_t = cl_float
cl_float64_t = cl_double

sizeof = ctypes.sizeof
ARRAY = ctypes.ARRAY
Array = ctypes.Array
byref = ctypes.byref
addressof = ctypes.addressof

class Structure(ctypes.Structure):
    def __str__(self):
        fields = []
        for field_name, field_type in self._fields_:
            field_value = getattr(self, field_name)
            value = getattr(field_value, 'value', field_value)

            fields.append('{:s}={:s}'.format(field_name, str(value)))

        return '{:s}({:s})'.format(self.__class__.__name__, ', '.join(fields))

    def __repr__(self):
        return '{:s} #id {}'.format(self.__str__(), id(self))


if __name__ == '__main__':
    class T(Structure):
        _pack_ = 1
        _fields_ = [
            ('a', cl_int3),
            ('b', ctypes.c_float*2)
        ]
    print(T((1,2,4), (2, 2)))
