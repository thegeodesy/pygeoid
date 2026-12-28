Fields (`pygeoid.fields`)
=========================

.. automodule:: pygeoid.fields

.. autoclass:: pygeoid.fields.core.FieldBase
   :members:

.. autoclass:: pygeoid.fields.core.ScalarField
   :members:

.. autoclass:: pygeoid.fields.core.VectorField
   :members:

.. autoclass:: pygeoid.fields.core.TensorField
   :members:

.. autoclass:: pygeoid.fields.potential.base.PotentialBase
   :members:

Potential (`pygeoid.fields.potential`)
--------------------------------------

.. automodule:: pygeoid.fields.potential

Potential Bases (`pygeoid.fields.potential.base`)
-------------------------------------------------

.. automodule:: pygeoid.fields.potential.base

Use ``thegeodesy.gravity.prism_field`` for exterior attraction. Its
Hessian is the derivative of acceleration for positive Newtonian potential.
This reverses the historical sign of ``Prism.hessian``. Supply the
Cartesian components on the final array axis.

Integral Bases (`pygeoid.fields.integrals`)
-------------------------------------------

.. automodule:: pygeoid.fields.integrals
   :members:
