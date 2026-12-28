Gravity (`pygeoid.earth.gravity`)
=================================

.. automodule:: pygeoid.earth.gravity

Normal fields and level ellipsoids are provided by
``thegeodesy.gravity``. Select the normal field explicitly for reductions.

Centrifugal Potential (`pygeoid.earth.gravity.centrifugal`)
-----------------------------------------------------------

.. autoclass:: pygeoid.earth.gravity.centrifugal.Centrifugal
   :members:
   :inherited-members:

Global Gravity Field Model (`pygeoid.fields`)
---------------------------------------------

.. autoclass:: pygeoid.fields.GravityModel
   :members:

.. autoclass:: pygeoid.fields.ModelEvaluation
   :members:

.. autofunction:: pygeoid.fields.evaluate_model

.. autofunction:: pygeoid.fields.convert_tide

Spherical-Harmonic Gravity Helpers (`pygeoid.reductions`)
---------------------------------------------------------

.. autoclass:: pygeoid.reductions.HarmonicReduction
   :members:

.. autofunction:: pygeoid.reductions.harmonic_reduction

Gravity Integrals (`pygeoid.earth.gravity.integrals`)
-----------------------------------------------------

.. automodule:: pygeoid.earth.gravity.integrals

.. automodule:: pygeoid.earth.gravity.integrals.stokes
   :members:
   :inherited-members:

.. automodule:: pygeoid.earth.gravity.integrals.veningmeinesz
   :members:
   :inherited-members:

.. automodule:: pygeoid.earth.gravity.integrals.truncation
   :members:

Gravity Reduction (`pygeoid.earth.gravity.reduction`)
-----------------------------------------------------

.. automodule:: pygeoid.earth.gravity.reduction

.. automodule:: pygeoid.earth.gravity.reduction.atmosphere
   :members:

.. automodule:: pygeoid.earth.gravity.reduction.topography
   :members:
