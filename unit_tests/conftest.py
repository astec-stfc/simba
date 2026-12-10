"""Shared fixtures."""

import pytest
from helpers import fodo_quads

try:
    # RF-Track's import-time update check segfaults in its bundled OpenSSL if pybdsim
    # (ROOT, pyarrow) loaded first in the process; imported first, it does not
    import RF_Track  # noqa: F401
except ImportError:
    pass


@pytest.fixture
def fodo_elements():
    """A fresh QUAD1F / QUAD1D pair."""
    return fodo_quads()
