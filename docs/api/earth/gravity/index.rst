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

.. automodule:: pygeoid.earth.gravity.reduction.atmosphere
   :members:

.. automodule:: pygeoid.earth.gravity.reduction.topography
   :members:
