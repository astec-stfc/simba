"""simba's Ocelot ``Navigator``; see :mod:`simba.Codes.Ocelot.navigator`.

The oracle is Ocelot's own ``Navigator``: a pass through it and through
:class:`PassNavigator` must step the same way and give the same particles, bit
for bit.
"""

import copy
from contextlib import nullcontext

import numpy as np
import pytest

pytest.importorskip("ocelot")

from ocelot.cpbd.beam import ParticleArray  # noqa: E402
from ocelot.cpbd.elements import Drift, Marker, Quadrupole, SBend  # noqa: E402
from ocelot.cpbd.magnetic_lattice import MagneticLattice  # noqa: E402
from ocelot.cpbd.navi import Navigator  # noqa: E402
from ocelot.cpbd.physics_proc import PhysProc  # noqa: E402
from ocelot.cpbd.track import track  # noqa: E402

from simba.Codes.Ocelot.navigator import PassNavigator, lattice_pass  # noqa: E402


class Recorder(PhysProc):
    """Logs where it is applied. The log is the class's: the Navigator applies
    deep copies of the processes it was given."""

    log = []

    def __init__(self, name, step=1):
        super().__init__(step=step)
        self.name = name

    def apply(self, p_array, dz):
        Recorder.log.append((self.name, float(p_array.s), float(dz)))


def lattice(cells=60):
    """Lengths that do not add up exactly, over more elements than numpy sums
    in one block."""
    sequence = [Marker(eid="START")]
    for i in range(cells):
        sequence += [
            Drift(l=0.1, eid=f"D{i}A"),
            Quadrupole(l=1 / 3, k1=0.7 * (-1) ** i, eid=f"Q{i}"),
            Drift(l=0.3, eid=f"D{i}B"),
            SBend(l=0.7, angle=0.01, eid=f"B{i}"),
            Marker(eid=f"M{i}"),
            Drift(l=0.2 + 1e-9 * i, eid=f"D{i}C"),
        ]
    sequence.append(Marker(eid="END"))
    return MagneticLattice(sequence)


def beam(n=40):
    p = ParticleArray(n=n)
    p.rparticles[:] = np.random.default_rng(7).normal(scale=1e-4, size=(6, n))
    p.q_array[:] = 1e-12 / n
    p.E = 1.0
    return p


def one_pass(navigator_class):
    lat = lattice()
    navi = navigator_class(lat)
    seq = lat.sequence
    navi.add_physics_processes(
        [Recorder("kick"), Recorder("range", step=2)],
        [seq[5 * 6 + 5], seq[20 * 6 + 1]],
        [seq[5 * 6 + 5], seq[40 * 6 + 3]],
    )
    Recorder.log = []
    navi.go_to_start()
    ours = navigator_class is PassNavigator
    with lattice_pass(lat) if ours else nullcontext():
        tws, p = track(lat, beam(), navi=navi, print_progress=False)
    return Recorder.log, [t.s for t in tws], p.rparticles.copy()


def test_a_pass_is_ocelots_bit_for_bit():
    log0, s0, x0 = one_pass(Navigator)
    log1, s1, x1 = one_pass(PassNavigator)
    assert log1 == log0
    assert s1 == s0
    assert np.array_equal(x1, x0)
    assert {name for name, *_ in log0} == {"kick", "range"}


def test_element_ends_are_ocelots_sums():
    lat = lattice()
    navi = PassNavigator(lat)
    seq = lat.sequence
    for n in range(len(seq)):
        ocelot = np.sum(np.array([elem.l for elem in seq[: n + 1]]))
        assert navi.element_end(n) == ocelot


def test_the_length_is_fixed_and_the_lattice_shared_only_within_a_pass():
    lat = lattice()
    length = lat.totalLen
    with lattice_pass(lat):
        assert lat.totalLen == length
        assert isinstance(lat, MagneticLattice)
        assert copy.deepcopy({"lat": lat})["lat"] is lat
        with lattice_pass(lat):
            assert lat.totalLen == length
        assert lat.totalLen == length
    assert type(lat) is MagneticLattice
    assert not hasattr(lat, "_pass_length")
    assert copy.deepcopy(lat) is not lat


def test_the_lattice_is_restored_when_a_pass_fails():
    lat = lattice()
    with pytest.raises(RuntimeError), lattice_pass(lat):
        raise RuntimeError
    assert type(lat) is MagneticLattice


@pytest.mark.parametrize(
    "sequence, unit_step, step",
    [
        # ten steps of 0.1 stop 1e-16 m short of 1.0: inside Ocelot's 1e-10 m, before the kick
        (lambda: [Drift(l=1.0, eid="D"), Marker(eid="END")], 0.1, 1),
        # a drift under 1e-10 m before the end
        (lambda: [Drift(l=1.0, eid="D"), Drift(l=7.5e-11, eid="S"), Marker(eid="END")], 1, None),
    ],
    ids=["rounded-short", "sliver-drift"],
)
def test_a_kick_at_the_end_is_applied(sequence, unit_step, step):
    """simba saves each section's beam with a kick at its last element."""

    def saves(navigator_class):
        seq = sequence()
        lat = MagneticLattice(seq)
        navi = navigator_class(lat, unit_step=unit_step)
        processes, starts, stops = [Recorder("save")], [seq[-1]], [seq[-1]]
        if step:
            processes.append(Recorder("range", step))
            starts.append(seq[0])
            stops.append(seq[-1])
        navi.add_physics_processes(processes, starts, stops)
        Recorder.log = []
        _, p = track(lat, beam(), navi=navi, print_progress=False, calc_tws=False)
        assert p.s == pytest.approx(lat.totalLen, abs=1e-10)
        return [name for name, *_ in Recorder.log].count("save")

    assert saves(Navigator) == 0
    assert saves(PassNavigator) == 1


def test_a_reset_rebuilds_the_element_ends():
    lat = lattice(cells=2)
    navi = PassNavigator(lat)
    before = navi.element_end(len(lat.sequence) - 1)
    lat.sequence[1].l = 0.5
    navi.go_to_start()
    assert navi.element_end(len(lat.sequence) - 1) == pytest.approx(before + 0.4)


def test_deferred_screen_beams_reach_the_callers_list():
    """The Navigator applies copies of its processes; ``pending`` must stay the caller's."""
    from simba.Codes.Ocelot.savebeamopenpmd import PendingBeams, SaveBeamOpenPMD

    lat = lattice(cells=2)
    pending = PendingBeams()
    navi = PassNavigator(lat)
    screen = SaveBeamOpenPMD("unused.h5", pending=pending)
    navi.add_physics_processes([screen], [lat.sequence[5]], [lat.sequence[5]])
    navi.go_to_start()
    with lattice_pass(lat):
        track(lat, beam(), navi=navi, print_progress=False)
    assert len(pending) == 1
