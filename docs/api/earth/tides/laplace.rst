
************************************************************************
Laplace's tidal representation  (`pygeoid.earth.tides.laplace`)
************************************************************************

For **apparent positions**, keep ``LaplaceTidalEquation`` from
``pygeoid.earth.tides.laplace``. Pass ``astropy.time.Time`` and Astropy
quantities for geocentric latitude, east longitude and radius. The class
returns Astropy quantities using ``get_body`` positions transformed to
ITRS, including light travel time. In 0.0.7 lookups stay offline.
An explicit ``ephemeris`` must match Astropy's active selection
(initially ``"builtin"``).

Recheck 0.0.6 results even with the same inputs. The corrected degree-two
zonal term uses the body's latitude in place of twice that angle. This can
change potential, gravity, displacement, tilt and heights. Two calculations
formerly used the latitude derivative in error. The east component in
``gradient`` now uses the longitude derivative and ``deformation_potential``
uses ``k2`` times the direct potential.

**Simultaneous geometric positions** omit light travel time, so results
can differ at the same epoch. Choose the Pint interface by observable.

* ``thegeodesy.gravity.degree_two_tide`` takes Cartesian station coordinates
  and a mapping of names to ``(position, GM)`` pairs in common geocentric
  axes. Supply positive scalar GM values and distinct ``terms`` (default
  zonal, tesseral and sectorial). The ``TidalField`` contains potential,
  Cartesian gradient (the class gives its norm) and Hessian.
* Pass the field and positive reference ``gravity`` to
  ``thegeodesy.earth.tide_response``. The ``TideResponse`` gives north
  and east tilt in radians and moves displacement components (north,
  east, outward) from the first axis to the last. For the class defaults
  use 9.80665 m/s², ``gravimetric_factor=1.1563`` and
  ``diminishing_factor=0.6947``. At a pole set ``pole_longitude`` to the
  station longitude. For the same geometry, the default elastic
  ``tilt`` with an azimuth gives ``response.tilt_along(azimuth)``.
  Without an azimuth it gives the negative norm of the two components.
  For rigid tilt set ``diminishing_factor=1`` and negate the directed
  value, or use the positive norm without an azimuth.
* For dated gravity use ``from pygeoid.reductions import tide_reduction``.
  Supply accelerations in a ``thegeodesy.data.ObservationVector`` and
  ``thegeodesy.fields.FieldSites`` (Earth, Cartesian ITRS, matching IDs
  in order). Defaults are Moon and Sun, all three orders and factor
  1.1563. Use 1 for the direct tide.

For offline vectors, pass a ``thegeodesy.referencing.Epoch`` (UTC, TAI or TT)
and body names to ``thegeodesy.celestial.body_positions``. Select
``frame="terrestrial"`` for ITRS (default inertial). ``tide_reduction``
selects ITRS internally. Both require ``ephemeris="erfa"`` and epochs
in ``[1950-01-01, 2050-01-01)`` TT. ERFA uses TT for the Moon and TDB
for the other bodies. For ITRS, supply local ``ut1`` and ``pole`` grids
(``thegeodesy.referencing.EarthOrientation``) bracketing all source and
target epochs, including masked rows. The final UTC midnight is excluded.
Use ``EarthOrientation(table, component="pole")`` for the pole flags and
the same leap second table throughout.

``TideReduction.result`` includes ``signed_term`` and preserves the
delivered IDs, order, mask and unit. Effects are positive inwards.
The added term is ``target_effect - source_effect - already_applied``.
Omit ``target`` for removal (no target term). Supply the signed amount
previously **added** as an observation vector with matching IDs, order
and mask. Omitting ``already_applied`` assumes raw gravity and risks
double correction. Full removal includes the permanent part. Handle
the :doc:`permanent tide convention <index>` separately.

.. autoclass:: pygeoid.earth.tides.laplace.LaplaceTidalEquation
   :members:
