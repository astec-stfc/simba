from types import SimpleNamespace

import pytest

pytest.importorskip("ocelot")
from simba.codes.ocelot.mbi import MBI


def test_csr_impedance_negative_bend():
    pos = MBI.csrimpedance(None, 1e-5, SimpleNamespace(l=0.2, angle=0.1))
    assert pos != 0 and MBI.csrimpedance(None, 1e-5, SimpleNamespace(l=0.2, angle=-0.1)) == pos
