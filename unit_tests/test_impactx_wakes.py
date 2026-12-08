"""Structure wakes in ImpactX: a per-cell table, scaled by ``n_cells``, on the drift after a cavity's kick."""

import types

import numpy as np
import pytest

impactx = pytest.importorskip("impactx")

from laura.translator.conversion_rules.codes.impactx_conversion import lattice
from laura.translator.utils.fields import FieldMap
from laura.translator.utils.fields.field_parameter import FieldParameter
from laura.translator.utils.units import UnitValue

from simba.Codes.ImpactX.ImpactX import has_short_range_wakes, impactxLattice, simulation

S = np.linspace(0.0, 0.01, 2001)
W0, DECAY = 1e13, 3e-3
CELLS, CHARGE, N, SIGMA, MASS = 10, 250e-12, 100000, 3e-4, 0.51099895


@pytest.mark.skipif(not impactx.Config.have_fft, reason="ImpactX wakes need FFT")
@pytest.mark.skipif(not has_short_range_wakes(), reason="ImpactX before 26.11 has no short-range wakes")
def test_energy_loss_is_the_convolution_of_the_bunch_with_n_cells_of_the_table():
    wake = W0 * np.exp(-S / DECAY)
    field = FieldMap(
        field_type="LongitudinalWake",
        z=FieldParameter(name="z", value=UnitValue(-S[::-1], units="m")),
        Wz=FieldParameter(name="Wz", value=UnitValue(wake[::-1], units="V/C")),
    )
    line = types.SimpleNamespace(
        objectname="L",
        dicts=[
            {"type": "Drift", "name": "C_in", "ds": 0.3},
            {"type": "ShortRF", "name": "C", "freq": 1e9, "V": 0.0, "phase": 0.0},
            {"type": "Drift", "name": "C_out", "ds": 0.3},
        ],
        wake_tables=lambda code: {"C": (field, CELLS)},
    )
    wakes = impactxLattice._wakes(line)
    assert list(wakes) == ["C_out"]
    dicts = [impactxLattice._with_wake(d, wakes[d["name"]]) if d["name"] in wakes else d for d in line.dicts]

    sim = simulation()
    sim.short_range_wakefields = True
    try:
        sim.beam.clear()
        ref = sim.beam.ref
        ref.reset()
        ref.set_charge_qe(-1).set_mass_MeV(MASS).set_kin_energy_MeV(1000.0)
        zero = np.zeros(N)
        t = np.random.default_rng(3).normal(0.0, SIGMA, N)
        sim.beam.add_n_particles(zero, zero, t, zero, zero, zero, -1e-6 / MASS, CHARGE)
        sim.lattice.clear()
        sim.lattice.extend(lattice(dicts))
        sim.track_particles()
        df = sim.beam.to_df(local=True)
    finally:
        sim.short_range_wakefields = False
    gain = -df["momentum_t"].to_numpy() * ref.beta_gamma * MASS * 1e6
    t = df["position_t"].to_numpy()
    # t is positive behind the reference: each particle feels those at smaller t
    edges = np.linspace(t.min(), t.max(), 401)
    mid = (edges[1:] + edges[:-1]) / 2
    lam = np.histogram(t, edges)[0] / N
    volts = [CHARGE * CELLS * np.sum(lam[mid <= z] * W0 * np.exp(-(z - mid[mid <= z]) / DECAY)) for z in mid]
    expected = -np.interp(t, mid, volts)
    assert gain.mean() == pytest.approx(expected.mean(), rel=0.02)
    assert np.abs(gain - expected).max() < 0.02 * np.abs(expected).max()
