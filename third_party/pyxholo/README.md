# PyXHolo (subset)

Lorenz-Mie field evaluation (OpenCL) from PyXHolo, Laboratory of Imaging
Technologies, Faculty of Electrical Engineering, University of Ljubljana.
Licensed under the GNU General Public License v3 or later (see `COPYING` and
the header of every file).

Only the modules needed for the single-sphere near-field simulation are
included: `xholo.mie`, `xholo.clutil` and `xholo.common.wave`.

Modification made for this project: the Mie size parameter is
computed with the wavelength in the medium, `x = 2*pi*a*n_medium/lambda`, in
`xholo/mie/clsphere.py` (`Sphere.initialize`, `Sphere._update_parameters`) and
`xholo/mie/sphere.py` (`Sphere.__init__`).
