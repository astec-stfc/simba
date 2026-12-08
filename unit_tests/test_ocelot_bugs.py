from types import SimpleNamespace as NS

import pytest

pytest.importorskip("ocelot")
from simba.Codes.Ocelot.mbi import MBI


def test_csr_impedance_negative_bend():
    pos = MBI.csrimpedance(None, 1e-5, NS(l=0.2, angle=0.1))
    assert pos != 0 and MBI.csrimpedance(None, 1e-5, NS(l=0.2, angle=-0.1)) == pos


@pytest.mark.parametrize("bounds, step_profile", [(None, False), ([-0.2, 0.3], True)])
def test_lsc_takes_bounds_and_a_step_profile_only_when_asked(bounds, step_profile):
    from ocelot.cpbd.sc import LSC
    from simba.Codes.Ocelot.Ocelot import ocelotLattice

    default = LSC()
    line = NS(objectname="L", smooth_param=0.1, lsc_bounds=bounds, lsc_step_profile=step_profile)
    lsc = ocelotLattice.physproc_lsc(line)
    assert lsc.smooth_param == 0.1
    assert lsc.bounds == (bounds or default.bounds)
    assert lsc.step_profile is step_profile


def test_csr_stays_off_the_cavities():
    """A physics process slices what it spans, and a sliced cavity changes the chirp."""
    from types import SimpleNamespace

    from ocelot import Cavity, Drift, Quadrupole, SBend
    from simba.Codes.Ocelot.Ocelot import ocelotLattice

    seq = [Cavity(l=1, v=0.01), Drift(l=1), SBend(l=0.5, angle=0.1), Drift(l=1),
           SBend(l=0.5, angle=-0.1), Quadrupole(l=0.1), Drift(l=1), Cavity(l=1, v=0.01),
           SBend(l=0.5, angle=0.0), Drift(l=1), SBend(l=0.5, angle=0.05), Drift(l=1)]
    fake = SimpleNamespace(lat_obj=SimpleNamespace(sequence=seq))
    assert ocelotLattice.csr_regions(fake) == [(seq[2], seq[6]), (seq[10], seq[11])]
