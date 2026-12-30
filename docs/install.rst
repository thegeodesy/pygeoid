.. _install:

Installing
==========

Installing a release
--------------------

You can install ``pygeoid`` using the `pip package manager
<https://pypi.org/project/pip/>`__::

    python -m pip install pygeoid

To migrate from 0.0.6, install ``pygeoid==0.0.7`` in a separate environment
with Python 3.12 or newer. It requires ``thegeodesy>=0.0.20``. Both releases
expose the shared Pint registry via ``from pygeoid import u``.

PyGeoid 0.0.7 deprecates the Astropy interfaces in ``pygeoid.conventions``
and ``pygeoid.earth``. These imports remain available for at least two minor
releases and six months after 0.0.7. Removal requires a major release or
an explicitly announced breaking release. Some results change in 0.0.7
even with the existing imports. See
:doc:`units, saved observations and constants <api/conventions/index>`,
:ref:`atmosphere and topography <gravity-reduction>` and
:doc:`Laplace tides <api/earth/tides/laplace>`.

For historical replay, pin ``pygeoid==0.0.6`` and its original dependencies.
Keep the original observations, units, model settings, constants, ephemeris,
Earth orientation and leap second data.


Installing the latest development version
-----------------------------------------

You can use ``pip`` to install the latest version of the source code from
GitHub::

    python -m pip install --upgrade "git+https://github.com/thegeodesy/pygeoid@main"

The development branch requires Python 3.12 or newer. Released versions can
have different Python requirements; pip selects a compatible release.
Development APIs can change between minor versions.

For an editable checkout::

    git clone --branch main https://github.com/thegeodesy/pygeoid.git
    cd pygeoid
    uv venv --python 3.15 .venv
    source .venv/bin/activate
    uv pip install --upgrade -e .

See :doc:`developer/development` for testing and documentation commands.
