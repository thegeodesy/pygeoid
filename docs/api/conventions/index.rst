Conventions (`pygeoid.conventions`)
===================================

.. automodule:: pygeoid.conventions

Units (`pygeoid.conventions.units`)
-----------------------------------

.. automodule:: pygeoid.conventions.units
   :members:

``from pygeoid import u`` and ``from thegeodesy import u`` give the same
Pint registry. ``from pygeoid.conventions import units as old`` gives
Astropy units. Convert explicitly with ``.to_value`` (Astropy) or ``.m_as``
(Pint) before attaching the corresponding unit. Replace ``old.m_per_s2``
and ``old.m2_per_s2`` with ``u.m / u.s**2`` and ``u.m**2 / u.s**2``.
Both support ``E`` (``Eotvos``, 10⁻⁹ s⁻²) and ``rev`` (``revolution``,
one turn). For ECSV columns labelled ``E`` or ``rev``, read the table
inside ``with old.add_enabled_units([old.E, old.rev]):``.

This offline example converts a trusted, synthetic ECSV table to a new
CSV. It keeps the IDs, time labels and scales, including a UTC leap second.
The TT column shows that the readings are one second apart.

.. doctest::

   >>> import csv
   >>> from pathlib import Path
   >>> from tempfile import TemporaryDirectory
   >>> from astropy.table import QTable
   >>> from pygeoid import u
   >>> from pygeoid.conventions import units as old
   >>> from thegeodesy.referencing import Epoch
   >>> def convert(source, output):
   ...     rows = QTable.read(source, format="ascii.ecsv")
   ...     with output.open("x", encoding="ascii", newline="") as stream:
   ...         writer = csv.writer(stream)
   ...         writer.writerow(["id", "time", "scale", "tt", "g_m/s^2"])
   ...         for row in rows:
   ...             g = row["g"].to_value(old.mGal) * u.mGal
   ...             t = Epoch.from_iso(row["time"], scale=row["scale"])
   ...             tt = t.to_scale("tt").isoformat()
   ...             writer.writerow([row["id"], row["time"], row["scale"],
   ...                              tt, g.m_as(u.m / u.s**2)])
   >>> sample = QTable({"id": ["02", "01"], "g": [981000, 982000] * old.mGal,
   ...                  "time": ["2016-12-31T23:59:60", "2017-01-01T00:00:37.0"],
   ...                  "scale": ["utc", "tai"]})
   >>> with TemporaryDirectory() as folder:
   ...     source = Path(folder) / "original.ecsv"
   ...     output = Path(folder) / "converted.csv"
   ...     sample.write(source, format="ascii.ecsv")
   ...     original = source.read_bytes()
   ...     convert(source, output)
   ...     assert source.read_bytes() == original
   ...     print(output.read_text(encoding="ascii"), end="")
   id,time,scale,tt,g_m/s^2
   02,2016-12-31T23:59:60,utc,2017-01-01T00:01:08.184000000,9.81
   01,2017-01-01T00:00:37.0,tai,2017-01-01T00:01:09.184000000,9.82

Constants (`pygeoid.conventions.constants`)
-------------------------------------------

.. automodule:: pygeoid.conventions.constants

Use ``from astropy import constants`` for forwarded ``Constant`` objects.
The Pint alternative, ``from thegeodesy.conventions import constants``,
covers only ``c``, ``G``, ``g0`` and ``omega``. Check its CODATA 2022 ``G``
against Astropy's configured value. ``iers2010.G`` uses an earlier edition.

All three thegeodesy catalogues return fresh nominal Pint quantities.
Read ``.magnitude`` and ``.units`` in place of ``.value`` and ``.unit``.
Use ``info(symbol)``, e.g. ``constants.info("G")``, for a ``ConstantInfo``
record with source, edition and ``standard_uncertainty`` in the stated
unit. Uncertainties do not propagate automatically. ``None`` means
unreported and zero means fixed.

DE440 Constants (`pygeoid.conventions.constants.de440`)
-------------------------------------------------------

Use ``from thegeodesy.conventions import de440`` for the same ``GM_*``
symbols in km³/s². ``de440.GM_earth.m_as(u.m**3 / u.s**2)`` preserves
TDB compatibility. The ``_system`` values include satellites. For missing
uncertainties the Astropy ``DE440`` objects use ``""`` and Pint catalogue
records use ``None``.

.. automodule:: pygeoid.conventions.constants.de440
   :members:

IERS 2010 Constants (`pygeoid.conventions.constants.iers2010`)
--------------------------------------------------------------

Use ``from thegeodesy.conventions import iers2010``. The Astropy
``IERS2010`` interface aliases ``W0_IHRF`` to ``W0``. The Pint catalogue
distinguishes the fixed ``W0_IHRF`` from the estimate ``W0`` (same value,
standard uncertainty 0.02 m²/s²). For ``J2_sun``, ``None`` replaces NaN.

Recheck weights and propagated uncertainties even with Astropy imports.
In 0.0.7 three standard uncertainties change without affecting nominal
values. For ``ge`` the uncertainty falls from ``1e-5`` to ``1e-6`` m/s².
Both Earth GM uncertainties were ``8e15`` m³/s² in 0.0.6. They are now
``8e5`` m³/s² for ``GM_earth_tcg`` and ``8e5 * (1 - L_G)`` m³/s² for
``GM_earth_tt``. These represent one estimate on two time scales.

* ``thegeodesy.referencing.scaling.tcg_to_tt_gm`` replaces ``tcg_to_tt``
  only for positive finite TCG-compatible gravitational parameters.
  Supply a Pint quantity or ``thegeodesy.metrology.Quantity`` (scalar or
  non-empty vector). The unrounded TT result preserves units and uncertainty
  sources. Bare numbers and arbitrary arrays require the old helper.
  Neither converts epochs.
* ``thegeodesy.earth.love_shida`` combines ``h2_love_number`` and
  ``l2_shida_number``. Replace Astropy angles or bare radians with a Pint
  geocentric latitude in [−90°, 90°]. The result is a numeric pair
  ``(h2, l2)``, nominally ``(0.6078, 0.0847)`` without latitude.
* ``iers2010.DEGREE2_LOVE_NUMBERS`` changes from a dictionary of Astropy
  constants to a read-only ``ConstantCollection`` of Pint quantities.
  Its keys ``"k"``, ``"h"`` and ``"l"`` select ``k2``, ``h2`` and ``l2``.
  The separate ``iers2010.k`` is the Gaussian constant.

.. automodule:: pygeoid.conventions.constants.iers2010
   :members:
