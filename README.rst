|Icon| |title|_
===============

.. |title| replace:: pyobjcryst
.. _title: https://diffpy.github.io/pyobjcryst

.. |Icon| image:: https://avatars.githubusercontent.com/diffpy
        :target: https://diffpy.github.io/pyobjcryst
        :height: 100px

|PyPI| |Forge| |PythonVersion| |PR|

|CI| |Codecov| |Black| |Tracking|

.. |Black| image:: https://img.shields.io/badge/code_style-black-black
        :target: https://github.com/psf/black

.. |CI| image:: https://github.com/diffpy/pyobjcryst/actions/workflows/matrix-and-codecov.yml/badge.svg
        :target: https://github.com/diffpy/pyobjcryst/actions/workflows/matrix-and-codecov.yml

.. |Codecov| image:: https://codecov.io/gh/diffpy/pyobjcryst/branch/main/graph/badge.svg
        :target: https://codecov.io/gh/diffpy/pyobjcryst

.. |Forge| image:: https://img.shields.io/conda/vn/conda-forge/pyobjcryst
        :target: https://anaconda.org/conda-forge/pyobjcryst

.. |PR| image:: https://img.shields.io/badge/PR-Welcome-29ab47ff
        :target: https://github.com/diffpy/pyobjcryst/pulls

.. |PyPI| image:: https://img.shields.io/pypi/v/pyobjcryst
        :target: https://pypi.org/project/pyobjcryst/

.. |PythonVersion| image:: https://img.shields.io/pypi/pyversions/pyobjcryst
        :target: https://pypi.org/project/pyobjcryst/

.. |Tracking| image:: https://img.shields.io/badge/issue_tracking-github-blue
        :target: https://github.com/diffpy/pyobjcryst/issues

Python bindings to ObjCryst++, the Object-Oriented Crystallographic Library.

For more information about the pyobjcryst library, please consult our `online documentation <https://diffpy.github.io/pyobjcryst>`_.

``pyobjcryst`` is an open-source software package originally developed as a part of the DiffPy-CMI
complex modeling initiative which originated in the DANSE project
at Columbia University. It was further developed at Brookhaven National Laboratory,
and Columbia University and the European Synchrotron Radiation Source (ESRF) and is now
maintained at University of California, Santa Barbara and ESRF.
The pyobjcryst sources are hosted at https://github.com/diffpy/pyobjcryst.

Citation
--------

If you use ``pyobjcryst`` in a scientific publication, please cite the following papers.


   P. Juhás, C. L. Farrow, X. Yang, K. R. Knox and S. J. L. Billinge,
   `Complex modeling: a strategy and software program for combining
   multiple information sources to solve ill posed structure and
   nanostructure inverse problems
   <http://dx.doi.org/10.1107/S2053273315014473>`__,
   *Acta Crystallogr. A* **71**, 562-568 (2015).

and

   V. Favre-Nicolin and R. Cerný,
   `FOX, 'free objects for crystallography': a modular approach to
   ab initio structure determination from powder diffraction
   <https://doi.org/10.1107/S0021889802015236>`__,
   *J. Appl. Cryst.*  **35**, 734-743 (2002)

The second paper describes the c++ crystallographic objects in
``ObjCryst++`` that are wrapped by ``pyobjcryst``

Installation
------------

The latest release of ``pyobjcryst`` supports Python 3.12 through 3.15.
For an older Python version, choose an earlier compatible release.

Install with Conda
^^^^^^^^^^^^^^^^^^

Create and activate an environment with ``pyobjcryst`` from conda-forge::

        conda create -n pyobjcryst-env -c conda-forge pyobjcryst
        conda activate pyobjcryst-env

pyobjcryst is also included in the ``diffpy.cmi`` collection of packages for
structure analysis and so can be installed by ::

        conda install -c conda-forge diffpy.cmi

and following the instructions in the `diffpy.cmi documentation <https://www.diffpy.org/diffpy.cmi/>`_ to install packs containing pyobjcryst
and its libraries.

Install with pip
^^^^^^^^^^^^^^^^

Run the following command in your Python environment to install from
`PyPI <https://pypi.org/project/pyobjcryst/#files>`_::

        python -m pip install pyobjcryst

Pip installs NumPy and Packaging automatically. The prebuilt wheels can be
installed without Conda or a compiler.
Wheels are available for Linux x86-64 (glibc), macOS (Intel and Apple silicon)
and Windows x86-64. If a compatible wheel is unavailable, pip can fall back
to a source build, which requires the tools described under `Build from source`_.

Verify the installation
^^^^^^^^^^^^^^^^^^^^^^^

Use the same Python environment to import the package and print the installed
version::

        python -c "import pyobjcryst; print(pyobjcryst.__version__)"

Optional graphical dependencies for Jupyter notebooks
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Install the optional graphical dependencies with pip::

        python -m pip install ipywidgets matplotlib ipympl py3dmol

* a Crystal structure can be displayed in 3D: this requires the
  ``py3dmol`` and ``ipywidgets`` modules. See the notebook
  ``docs/examples/crystal_3d_widget.ipynb``
* a PowderPattern can be displayed (and live-updated) if
  ``matplotlib`` and ``ipympl`` are installed. See the
  notebook ``docs/examples/structure-solution-powder-cimetidine.ipynb``

Getting Started
---------------

See the `tutorials and API reference <https://diffpy.github.io/pyobjcryst>`_.

Build from source
-----------------

A source build requires a C++17 compiler and Python development headers.
With build isolation enabled, pip installs the build dependencies, including
nanobind and the Boost headers. The build backend installs CMake if needed.
Clone with ``--recurse-submodules`` to check out the pinned ObjCryst++ sources::

        git clone --recurse-submodules https://github.com/diffpy/pyobjcryst.git
        cd pyobjcryst
        python -m pip install .

In an existing clone, run ``git submodule update --init --recursive`` before
building. On Ubuntu, you can install the compiler and Python development headers
with the following command if your Python environment needs them::

        sudo apt-get install build-essential python3-dev

Testing your installation
-------------------------

The installation integrity can be verified by executing the included tests.

First install test dependencies then type pytest::

        conda install --file requirements/tests.txt
        pytest


Support and Contribute
----------------------

If you see a bug or want to request a feature, please `report it as an issue <https://github.com/diffpy/pyobjcryst/issues>`_ and/or `submit a fix as a PR <https://github.com/diffpy/pyobjcryst/pulls>`_.

Feel free to fork the project and contribute. To install pyobjcryst
in a development mode, with its sources being directly used by Python
rather than copied to a package directory, use the following in the root
directory ::

        pip install -e .

To ensure code quality and to prevent accidental commits into the default branch, please set up the use of our pre-commit
hooks.

1. Install pre-commit in your working environment by running ``conda install pre-commit``.

2. Initialize pre-commit (one time only) ``pre-commit install``.

Thereafter your code will be linted by black and isort and checked against flake8 before you can commit.
If it fails by black or isort, just rerun and it should pass (black and isort will modify the files so should
pass after they are modified). If the flake8 test fails please see the error messages and fix them manually before
trying to commit again.

When developing it is preferable to compile the extension module with
debug information and C-assertions checks ::

        pip install -e . -Ccmake.build-type=Debug

Improvements and fixes are always appreciated.

Before contributing, please read our `Code of Conduct <https://github.com/diffpy/pyobjcryst/blob/main/CODE-OF-CONDUCT.rst>`_.

Contact
-------

For more information on pyobjcryst please visit the project `web-page <https://diffpy.github.io/>`_ or email Simon Billinge at sbillinge@ucsb.edu.

You can also contact Vincent Favre-Nicolin (favre@esrf.fr) if you are using pyobjcryst outside diffpy, e.g. to display structures in a notebook, refine powder patterns or solve structures using the global optimisation algorithms, etc..

Acknowledgements
----------------

The Python extension statically links ObjCryst++ and bundled C++ code from
the following projects. When building a wheel, CMake copies the bundled
license and copyright notices into ``pyobjcryst/licenses/`` inside the wheel.

* The `Computational Crystallography Toolbox (cctbx) <https://github.com/cctbx/cctbx_project>`_
  supplies crystallographic routines, including space-group symmetry and
  scattering-factor calculations. See R. W. Grosse-Kunstleve et al.,
  `The Computational Crystallography Toolbox: crystallographic algorithms in a
  reusable software framework <https://doi.org/10.1107/S0021889801017824>`__,
  *J. Appl. Cryst.* **35**, 126–136 (2002).
* `NEWMAT11 <https://www.robertnz.net/nm11.htm>`_ is Robert B. Davies’s C++
  matrix library.

This package bundles the following IUCr data files for bona fide research use:

- **cpd-1a.prn:** Powder diffraction dataset from the `IUCr CPD Round Robin on Quantitative Phase Analysis <https://www.iucr.org/__data/iucr/powder/QARR/index.html>`_.

  Source: https://www.iucr.org/__data/iucr/powder/QARR/col/cpd-1a.prn

  Round Robin on Quantitative Phase Analysis: Madsen, I. (1997) ‘Round Robin on Quantitative Phase Analysis’, Powder Diffraction, 12(1), pp. 1–2. Available at: https://doi.org/10.1017/S0885715600020212.


``pyobjcryst`` is built and maintained with `scikit-package <https://scikit-package.github.io/scikit-package/>`_.
