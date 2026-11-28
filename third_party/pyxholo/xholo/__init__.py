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

import os
import sys


ROOT_PATH = os.path.dirname(os.path.abspath(__file__))
''' The package directory. '''

BIN_PATH = os.path.join(ROOT_PATH, 'bin')
''' Directory of binary/executable files. '''

SRC_PATH = os.path.join(ROOT_PATH, 'src')
''' Location of source code. '''

if not os.path.isdir(BIN_PATH):
    try:
        os.makedirs(BIN_PATH)
    except Exception as err:
        print('Failed to create "{}" directory '
              'for compiled executables!'.format(BIN_PATH))
        print(err)

def build_mstm():
    import subprocess
    if sys.platform.startswith('linux'):
        os.environ['MSTM_SRC_DIR'] = os.path.join(SRC_PATH, 'mstm')
        for ver in ('3.0',):
            os.environ['MSTM_VERSION'] = ver
            result = subprocess.run(
                ['sh', 'build.sh'],
                cwd= os.path.join(SRC_PATH, 'mstm')
            )
            if result.returncode != 0:
                raise ValueError('Failed to build MTM version {}!'.format(ver))
    elif sys.platform.startswith('win'):
        os.environ['MSTM_SRC_DIR'] = os.path.join(SRC_PATH, 'mstm')
        for ver in ('3.0',):
            os.environ['MSTM_VERSION'] = ver
            result = subprocess.run(
                ['build.bat'],
                cwd= os.path.join(SRC_PATH, 'mstm')
            )
            if result.returncode != 0:
                raise ValueError('Failed to build MTM version {}!'.format(ver))
    else:
        raise RuntimeError('Unsupported platform ({})!'.format(sys.platform))

def rebuild():
    '''
    Try to rebuild all source submodules.
    '''
    build_mstm()