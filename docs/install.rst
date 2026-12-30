.. _install:

Installing
==========

Installing a release
--------------------

You can install ``pygeoid`` using the `pip package manager
<https://pypi.org/project/pip/>`__::

    python -m pip install pygeoid

**Breaking change in 0.0.8.** PyGeoid no longer installs Astropy and has
removed ``pygeoid.conventions`` and ``pygeoid.earth``. Use
``from pygeoid import u`` for the shared Pint registry. Use
``thegeodesy.conventions`` for constants, ``pygeoid.reductions`` for
atmospheric corrections and dated gravity tides, ``thegeodesy.gravity``
for slabs, caps and shells, and ``thegeodesy.earth`` for USSA76 density.

Upgrading can leave Astropy installed for other packages. For an
editable installation, use a fresh checkout or clear stale
``__pycache__`` directories under the two removed package paths and
restart Python. Otherwise empty directories can appear as importable
namespace packages.

If your scripts or saved objects depend on the former imports, install
``pygeoid==0.0.7`` in a separate environment before converting the data.
Preserve the originals. For the unit conversions, time scales, model
choices and changes to numerical results, see the
`0.0.7 conventions <https://github.com/thegeodesy/pygeoid/blob/v0.0.7/docs/api/conventions/index.rst>`_,
`gravity reductions <https://github.com/thegeodesy/pygeoid/blob/v0.0.7/docs/api/earth/gravity/index.rst>`_
and `Laplace tides <https://github.com/thegeodesy/pygeoid/blob/v0.0.7/docs/api/earth/tides/laplace.rst>`_.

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
