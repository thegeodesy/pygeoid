<p align="center">
  <img src="logo/pygeoid_logo_red_blue_with_text_200dpi.png" width="420" alt="PyGeoid">
</p>

<!-- DOCS-START -->

<p align="center">
  Gravity field modelling and computational geodesy in Python
</p>

<p align="center">
  <a href="https://pypi.org/project/pygeoid/">
    <img src="https://img.shields.io/pypi/v/pygeoid"
      alt="PyPI version">
  </a>
  <a href="https://pypi.org/project/pygeoid/">
    <img src="https://img.shields.io/pypi/pyversions/pygeoid"
      alt="Python versions">
  </a>
  <a href="https://pypi.org/project/pygeoid/">
    <img src="https://img.shields.io/pypi/status/pygeoid"
      alt="Development Status">
  </a>
</p>
<p align="center">
  <a href="https://github.com/thegeodesy/pygeoid/actions">
    <img src="https://img.shields.io/github/actions/workflow/status/thegeodesy/pygeoid/ci.yml?branch=main"
      alt="CI">
  </a>
  <a href="https://coveralls.io/github/thegeodesy/pygeoid">
    <img src="https://coveralls.io/repos/github/thegeodesy/pygeoid/badge.svg"
      alt="Tests coverage">
  </a>
  <a href="https://pygeoid.thegeodesy.com">
    <img src="https://app.readthedocs.org/projects/pygeoid/badge/?version=latest"
      alt="Documentation Status">
  </a>
</p>
<p align="center">
  <a href="https://doi.org/10.5281/zenodo.4692429">
    <img src="https://zenodo.org/badge/DOI/10.5281/zenodo.4692429.svg"
      alt="DOI">
  </a>
  <a href="https://github.com/thegeodesy/pygeoid/blob/main/LICENSE.txt">
    <img src="https://img.shields.io/github/license/thegeodesy/pygeoid"
      alt="License">
  </a>
</p>

# Overview

PyGeoid implements computational methods for modelling and analysing 
the Earth's gravity field and related geodetic quantities.

The library is intended for research and educational use in geodesy.

The project is under **active development**.
APIs may and will change between minor versions.

# Installation

Install from `PyPI`:

```bash
python -m pip install pygeoid
```

Use `python -m pip install "pygeoid[fetch]"` to download regional data.
Local reading and verification work offline with the base installation.
For the existing pyshtools gravity models and Legendre functions, install
`"pygeoid[harmonics]"`. That backend also installs Pooch.

Install the development version (Python 3.12 or newer):

```bash
python -m pip install -U "git+https://github.com/thegeodesy/pygeoid@main"
```

# Documentation

https://pygeoid.thegeodesy.com

# Citation

If you use PyGeoid in academic work, please cite it.

Citation metadata is available in:

- `CITATION.cff`
- Zenodo DOI: https://doi.org/10.5281/zenodo.4692429

# Contributing

Contributions related to theory, algorithms, validation, and documentation are welcome.

For substantial changes, please open an issue first to discuss your proposal.

Participation in this project is governed by the Code of Conduct.

# License

MIT License.
