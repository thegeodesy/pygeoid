Fields (`pygeoid.fields`)
=========================

.. automodule:: pygeoid.fields

Use ``thegeodesy.fields`` for sites, scalar, vector and tensor samples
and their spatial derivatives.

Use ``thegeodesy.gravity.prism_field`` for exterior attraction. Its
Hessian is the derivative of acceleration for positive Newtonian potential.
This reverses the historical sign of ``Prism.hessian``. Supply the
Cartesian components on the final array axis.

Integral Bases (`pygeoid.fields.integrals`)
-------------------------------------------

.. automodule:: pygeoid.fields.integrals
   :members:
