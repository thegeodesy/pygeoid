Gravity fields
==============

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

Gravity reductions (`pygeoid.reductions`)
--------------------------------------------

.. autofunction:: pygeoid.reductions.terrain_kernel

Choose one atmospheric model. Add either the GRS80 or the Wenzel
correction to measured gravity, or the PZ-90 term to the anomaly.

.. autofunction:: pygeoid.reductions.grs80_atmospheric_correction

.. autofunction:: pygeoid.reductions.wenzel_atmospheric_correction

.. autofunction:: pygeoid.reductions.pz90_atmospheric_correction
