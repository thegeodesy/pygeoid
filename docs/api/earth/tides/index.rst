Tides
=====

Use ``thegeodesy.earth.permanent_tide`` for the direct tide-generating
potential and ``thegeodesy.earth.tide_corrections`` for the spherical
surface response. The deformation potential is the degree-two Love
number times the direct potential. To change the permanent tide convention
of an Earth gravity model, use :func:`pygeoid.models.convert_tide`.

.. autofunction:: pygeoid.reductions.tide_reduction

.. autoclass:: pygeoid.reductions.TideReduction
   :members:
