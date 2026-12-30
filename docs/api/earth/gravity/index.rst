Gravity (`pygeoid.earth.gravity`)
=================================

.. automodule:: pygeoid.earth.gravity

Normal fields and level ellipsoids are provided by
``thegeodesy.gravity``. Select the normal field explicitly for reductions.

Use ``thegeodesy.gravity.centrifugal`` for rotation about the body-fixed
z axis. Supply angular speed in radians per second. Model evaluations
already include rotation when an angular speed is specified.

Global Gravity Field Model (`pygeoid.models`)
---------------------------------------------

Use :class:`pygeoid.models.GravityModel` for a published coefficient
model. :func:`pygeoid.models.evaluate_model` returns a
:class:`pygeoid.models.ModelEvaluation` with the selected model and
harmonic results. Use :func:`pygeoid.models.convert_tide` for a change
of tide convention.

Spherical-Harmonic Gravity Helpers (`pygeoid.reductions`)
---------------------------------------------------------

.. autoclass:: pygeoid.reductions.HarmonicReduction
   :members:

.. autofunction:: pygeoid.reductions.harmonic_reduction

Gravity Integrals (`pygeoid.bvp`)
---------------------------------

.. automodule:: pygeoid.bvp
   :members:
   :imported-members:

Gravity Reduction (`pygeoid.earth.gravity.reduction`)
-----------------------------------------------------

.. automodule:: pygeoid.earth.gravity.reduction

.. autofunction:: pygeoid.reductions.terrain_kernel

.. _gravity-reduction:

To replace the 0.0.6 Astropy calls in
``pygeoid.earth.gravity.reduction.atmosphere``, import these functions
from ``pygeoid.reductions`` in 0.0.7. Supply finite, unmasked heights
above sea level as
:doc:`Pint lengths <../../conventions/index>`. Each returns a Pint
correction in mGal with the input shape.

* ``grs80_atm_corr_interp`` → ``grs80_atmospheric_correction``.
  The default ``kind="linear"`` extrapolates outside 0–40 km.
* ``wenzel_atm_corr`` → ``wenzel_atmospheric_correction``.
  The polynomial accepts negative heights.
* ``pz90_atm_corr`` → ``pz90_atmospheric_correction``.
  Negative heights give NaN and, by default, a warning.

Choose one atmospheric model. Add either the GRS80 or the Wenzel
correction to measured gravity, or the PZ-90 term to the anomaly.

``thegeodesy.earth.ussa76_density`` requires a Pint geopotential height
from −5,000 to 84,852 m and returns kg/m³ with the same shape. The
Astropy ``ussa76_density`` wrapper defaults to sea level, extrapolates below
−5,000 m and returns a one-element array for a scalar. To match PyGeoid's
printed base pressures set ``tabulated_pressure=True``. The Pint default
propagates pressure continuously.

``iag_atm_corr_sph`` passes the entire height grid to an Astropy density
callback. PyGeoid 0.0.7 replaces the float default ``1e4`` with the integer
``samples=10_000`` and weights density by each layer's squared radius.
The fixed station radius in 0.0.6 underestimated positive mass aloft.

For Pint, replace the callback with samples and use two functions
from ``thegeodesy.gravity``.

* Sample geometric heights ``z`` from station to model top, including both
  endpoints. Convert these heights to geopotential heights before calling
  ``ussa76_density`` unless deliberately reproducing the approximation
  that treats them as equal.
  Pass ``shell_mass(radii, density)`` at least two strictly increasing
  radii ``6378 * u.km + z`` in one dimension and a scalar density or one
  value per radius. ``ShellMass`` gives ``mass`` in kg, the count ``samples``
  and ``coarse_mass`` for checking grid sensitivity (``None`` for two samples).
* Pass ``mass`` to ``mass_correction`` with the station radius
  ``evaluation_radius=6378 * u.km + height`` and an explicit
  ``gravitational_constant``. Add the inward correction to the anomaly.
  Convert from m/s² to mGal to compare with the Astropy scalar.

.. automodule:: pygeoid.earth.gravity.reduction.atmosphere
   :members:

For ``pygeoid.earth.gravity.reduction.topography``, use
``thegeodesy.gravity.slab_attraction`` for ``bouguer_plate`` and
``thegeodesy.gravity.spherical_cap_attraction`` for ``spherical_bouguer_cap``.
Pass finite, unmasked signed heights. To match PyGeoid's defaults specify
``density_contrast=2670 * u.kg / u.m**3`` and ``gravitational_constant``
with Astropy's configured value of ``G``. Use shared Pint units throughout.

For the cap set ``reference_radius=6371 * u.km``, ``arc_length=166.735 * u.km``
and ``negative_height="continuation"``. The default ``"inner"`` evaluates
the physical inner face below sea level. Both calls return signed attractions
in m/s² (Astropy returns mGal). Apply the reduction sign separately.
Bullard B is cap minus slab.

.. automodule:: pygeoid.earth.gravity.reduction.topography
   :members:
