from types import SimpleNamespace

import pytest

pytest.importorskip("ocelot")
from simba.codes.ocelot.mbi import MBI


def test_csr_impedance_negative_bend():
    pos = MBI.csrimpedance(None, 1e-5, SimpleNamespace(l=0.2, angle=0.1))
    assert pos != 0 and MBI.csrimpedance(None, 1e-5, SimpleNamespace(l=0.2, angle=-0.1)) == pos


@pytest.mark.parametrize("bounds, step_profile", [(None, False), ([-0.2, 0.3], True)])
def test_lsc_takes_bounds_and_a_step_profile_only_when_asked(bounds, step_profile):
    from ocelot.cpbd.sc import LSC
    from simba.codes.ocelot.ocelot import OcelotLattice

    default = LSC()
    line = SimpleNamespace(objectname="L", smooth_param=0.1, lsc_bounds=bounds, lsc_step_profile=step_profile)
    lsc = OcelotLattice.physproc_lsc(line)
    assert lsc.smooth_param == 0.1
    assert lsc.bounds == (bounds or default.bounds)
    assert lsc.step_profile is step_profile


def test_csr_stays_off_the_cavities():
    """A physics process slices what it spans, and a sliced cavity changes the chirp."""
    from types import SimpleNamespace

    from ocelot import Cavity, Drift, Quadrupole, SBend
    from simba.codes.ocelot.ocelot import OcelotLattice

    seq = [Cavity(l=1, v=0.01), Drift(l=1), SBend(l=0.5, angle=0.1), Drift(l=1),
           SBend(l=0.5, angle=-0.1), Quadrupole(l=0.1), Drift(l=1), Cavity(l=1, v=0.01),
           SBend(l=0.5, angle=0.0), Drift(l=1), SBend(l=0.5, angle=0.05), Drift(l=1)]
    fake = SimpleNamespace(lat_obj=SimpleNamespace(sequence=seq))
    # from just after the cavity before (or the start), for the straight approach
    assert OcelotLattice.csr_regions(fake) == [(seq[1], seq[6]), (seq[8], seq[11])]
    assert OcelotLattice.csr_regions(SimpleNamespace(lat_obj=SimpleNamespace(sequence=seq[1:])))[0][0] is seq[1]


def test_csr_gets_the_design_energy_where_it_starts_and_its_steps():
    """Ocelot's CSR refuses an undulator in its region without the energy."""
    from types import SimpleNamespace

    from ocelot import Cavity, Drift, SBend
    from simba.codes.ocelot.ocelot import OcelotLattice

    seq = [Cavity(l=1, v=0.01), Drift(l=1), SBend(l=0.5, angle=0.1), Drift(l=1),
           Cavity(l=1, v=0.02, phi=60), SBend(l=0.5, angle=0.1), Drift(l=1)]
    fake = SimpleNamespace(lat_obj=SimpleNamespace(sequence=seq), file_block={}, pin=SimpleNamespace(E=0.13),
                           nbin_csr=400, csr_bins=100, mbin_csr=5, sigmamin_csr=1e-5,
                           csr_traj_step=0.0005, csr_apply_step=0.001)
    fake.csr_regions = lambda: OcelotLattice.csr_regions(fake)
    csr, _, _ = OcelotLattice.physproc_csr(fake)
    assert [c.energy for c in csr] == pytest.approx([0.14, 0.15])
    assert {(c.traj_step, c.apply_step) for c in csr} == {(0.0005, 0.001)}


def test_csr_spans_a_laser_heater_undulator():
    """A laser-heater chicane is one CSR region, undulator and all: with the energy
    (see the test above), Ocelot's CSR follows its Runge-Kutta orbit through it."""
    from types import SimpleNamespace

    from ocelot import Drift, SBend, Undulator
    from simba.codes.ocelot.ocelot import OcelotLattice

    seq = [SBend(l=0.1, angle=0.03), Drift(l=0.4), SBend(l=0.1, angle=-0.03), Drift(l=0.4),
           Undulator(lperiod=0.05, nperiods=10, Kx=2.7), Drift(l=0.4),
           SBend(l=0.1, angle=-0.03), Drift(l=0.4), SBend(l=0.1, angle=0.03), Drift(l=1)]
    fake = SimpleNamespace(lat_obj=SimpleNamespace(sequence=seq))
    assert OcelotLattice.csr_regions(fake) == [(seq[0], seq[9])]


def test_mbi_keeps_the_bunching_it_tracked(tmp_path):
    """Ocelot tracks a deep copy of the navigator's processes, so the MBI kept on the
    line (and saved to <line>_mbi.dat) must be that copy, not the empty original."""
    import os
    import shutil

    import numpy as np
    import simba.framework as fw
    from helpers import fodo_machine
    from simba.codes.generators import FrameworkGenerator

    np.random.seed(1)
    FrameworkGenerator(global_parameters={"master_subdir": str(tmp_path)}, filename="seed.openpmd.hdf5",
                       initial_momentum=100e6, sigma_x=1e-4, sigma_px=1e3, sigma_y=1e-4, sigma_py=1e3,
                       sigma_z=1e-3, sigma_pz=1e4, charge=100e-12, number_of_particles=20000).write()
    machine, _, section = fodo_machine(tmp_path)
    settings = fw.FrameworkSettings()
    settings.files = {"FODO": {"code": "ocelot", "input": {},
                               "output": {"start_element": "M1", "end_element": "M3"}}}
    settings.layout, settings.section, settings.element_list = machine.layout, section, f"{tmp_path}/lattice"
    framework = fw.Framework(machine=machine, directory=str(tmp_path / "run"), clean=True, verbose=False)
    framework.load_settings(settings=settings)
    line = framework.lattice_objects["FODO"]
    line.mbi = {"set_mbi": True, "min": 1e-5, "max": 2e-5, "nstep": 2, "slices": 0}
    shutil.copy(tmp_path / "seed.openpmd.hdf5", os.path.join(framework.subdirectory, "M1.openpmd.hdf5"))
    framework.track()
    bf = framework.lattice_objects["FODO"].mbi_navi.bf
    assert len(bf) == 2 and len(bf[0]) > 1
