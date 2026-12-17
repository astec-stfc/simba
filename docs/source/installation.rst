.. _installation:

Installation
============

.. note::
   | **SIMBA** is compatible only with python `3.11` and above.
   | Contact `Alex Brynes <mailto:alexander.brynes@stfc.ac.uk>`_ in case of any issues during installation / testing / etc.

Cloning from Github
-------------------

Clone :mod:`SIMBA` from Github:

.. code-block:: bash

    git clone https://github.com/astec-stfc/simba.git

Install via pip
---------------

(It is recommended to activate a ``python3.11`` (or higher) virtual environment to run :mod:`SIMBA`.)

The package and its dependencies can be installed using the following command in the :mod:`SIMBA` directory:

.. code-block:: bash

    pip install .

In order to enable :mod:`SIMBA` to access the simulation codes, refer to the instructions
:ref:`here <simcodes>` -- this step is necessary to perform the tests.

To check that the install was completed successfully, run this command from the top level:

.. code-block:: bash

    pytest --cov

Tests that need a code GitHub's CI cannot obtain (ASTRA and CSRTrack, which cannot be redistributed) are marked
``local_only``. CI deselects them with ``-m "not local_only"``; a plain ``pytest`` runs them, so put ASTRA and CSRTrack
in your SimCodes directory first (see :ref:`here <simcodes>`), or add ``-m "not local_only"`` yourself.



Install from pypi / conda-forge
-------------------------------

:mod:`SIMBA` is available from pypi:

.. code-block:: bash

    pip install simba-accelerator

Required Dependencies
---------------------

Check out the ``pyproject.toml`` file for a full list of dependencies for ``SIMBA``.

Optional Dependencies
---------------------

In order to set up the :mod:`SimCodes` required for running simulations, refer to
:ref:`SimCodes <simcodes>`
