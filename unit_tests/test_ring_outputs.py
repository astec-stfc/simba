"""What a ring run writes, and where, the same in every code."""

import json
import os
import re
import shutil
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

import simba.framework as fw
import simba.framework_lattices as lattices
import simba.modules.beams as rbf
import simba.modules.twiss as rtf
from helpers import BMAD_SO, needs_elegant, skip_missing, use_local_bmad
from laura import LAURA
from laura.exporters.yaml_exporter import export_machine
from laura.models.element import Marker, Quadrupole
from simba.codes.generators import FrameworkGenerator
from simba.framework_objects import OUTPUT_TURN_SEPARATOR as SEPARATOR
from simba.framework_objects import FrameworkLattice
from simba.modules import constants

TURNS = 4
RING_CODES = ["elegant", "xsuite", "madx", "ocelot", "impactx"]
END_Z = 3.25 + 1.0
TURN_CODES = RING_CODES + ["bmad"]
"""Codes that write the line's end every turn; Bmad writes its other screens on the last turn only."""


def _recorded(code, element):
    """The turns ``element`` is written on, writing every turn."""
    if code == "bmad" and element != "M3":
        return [TURNS]
    return list(range(1, TURNS + 1))


def _machine(tmp_path):
    """A FODO cell with a marker in the middle, called a ring."""
    elements = [
        Marker(
            name="M1", machine_area="FODO", hardware_class="Marker",
            physical={"middle": {"x": 0.0, "y": 0.0, "z": 0.0}},
        ),
        Quadrupole(
            name="QUAD1F", machine_area="FODO",
            magnetic={"length": 1.0, "k1l": -1},
            physical={"length": 1.0, "middle": {"x": 0.0, "y": 0.0, "z": 0.75}},
        ),
        Marker(
            name="MID", machine_area="FODO", hardware_class="Marker",
            physical={"middle": {"x": 0.0, "y": 0.0, "z": 2.0}},
        ),
        Quadrupole(
            name="QUAD1D", machine_area="FODO",
            magnetic={"length": 1.0, "k1l": 1.0},
            physical={"length": 1.0, "middle": {"x": 0.0, "y": 0.0, "z": 3.25}},
        ),
        Marker(
            name="M3", machine_area="FODO", hardware_class="Marker",
            physical={"middle": {"x": 0.0, "y": 0.0, "z": END_Z}},
        ),
    ]
    names = [e.name for e in elements]
    section = {"sections": {"FODO": {"elements": names, "geometry": "closed"}}}
    machine = LAURA(
        element_list=elements,
        layout={"default_layout": "line1", "layouts": {"line1": ["FODO"]}},
        section=section,
    )
    export_machine(path=f"{tmp_path}/lattice", machine=machine, overwrite=True)
    return machine, section


@pytest.fixture(scope="module")
def seed_beam(tmp_path_factory):
    """Generated once, from a fixed seed: ``frameworkGenerator`` draws from NumPy's
    global generator, so an unseeded beam depends on the draws of every test before
    it, and ``test_the_reference_is_the_incoming_beams_before_sampling`` fails for a
    beam whose every-other-particle mean is within 1e-6 of the full mean (about 3 %
    of beams; seed 3 gives 2.6e-5). The global state is put back afterwards.
    At s = 100 m, so an s taken from it rather than the lattice shows."""
    directory = tmp_path_factory.mktemp("seed")
    state = np.random.get_state()
    np.random.seed(3)
    FrameworkGenerator(
        global_parameters={"master_subdir": str(directory)},
        filename="M1.openpmd.hdf5", initial_momentum=5e6,
        sigma_x=1e-4, sigma_px=1e3, sigma_y=1e-4, sigma_py=1e3,
        sigma_z=1e-4, sigma_pz=1e3,
        gaussian_cutoff_x=3, gaussian_cutoff_y=3, gaussian_cutoff_z=3,
        gaussian_cutoff_px=3, gaussian_cutoff_py=3, gaussian_cutoff_pz=3,
        charge=1e-15, number_of_particles=64,
    ).write()
    np.random.set_state(state)
    path = os.path.join(str(directory), "M1.openpmd.hdf5")
    beam = _read(path)
    beam.s = 100.0
    rbf.openpmd.write_openpmd_beam_file(beam, path)
    return path


def _read(path):
    beam = rbf.Beam()
    rbf.openpmd.read_openpmd_beam_file(beam, path)
    return beam


def _framework(tmp_path, code, tracking, seed_beam, inputs=None):
    skip_missing(code)
    machine, section = _machine(tmp_path)
    settings = fw.FrameworkSettings()
    settings.files = {
        "FODO": {
            "code": code,
            "charge": {"space_charge_mode": "False"},
            "input": inputs or {},
            "output": {"start_element": "M1", "end_element": "M3"},
            "tracking": tracking,
            "lsc_enable": False,
            "csr_enable": False,
        }
    }
    settings.layout = machine.layout
    settings.section = section
    settings.element_list = f"{tmp_path}/lattice"
    framework = fw.Framework(machine=machine, directory=str(tmp_path), clean=True, verbose=False)
    framework.load_settings(settings=settings)
    shutil.copy(seed_beam, os.path.join(framework.subdirectory, "M1.openpmd.hdf5"))
    if code == "bmad":
        use_local_bmad(framework)
    return framework


def _track(tmp_path, code, tracking, seed_beam):
    framework = _framework(tmp_path, code, tracking, seed_beam)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        framework.track()
    return framework.subdirectory


def _turn(subdir, element, turn):
    """``element``'s beam on ``turn``, from its one multi-turn file."""
    beam = rbf.Beam()
    rbf.openpmd.read_openpmd_beam_file(
        beam, os.path.join(subdir, f"{element}.openpmd.hdf5"), turn=turn
    )
    return beam


def _turns(subdir, element):
    return rbf.openpmd.openpmd_turns(os.path.join(subdir, f"{element}.openpmd.hdf5"))


@pytest.fixture(scope="module")
def runs(tmp_path_factory, seed_beam):
    """Each code's ring run, writing every turn; cached, since each is real."""
    cache = {}

    def get(code, **tracking):
        key = (code, tuple(sorted(tracking.items())))
        if key not in cache:
            directory = tmp_path_factory.mktemp(code)
            cache[key] = _track(
                directory, code, {"turns": TURNS, "write_turns": True, **tracking},
                seed_beam,
            )
        return cache[key]

    return get


@pytest.mark.parametrize("code", TURN_CODES)
@pytest.mark.parametrize("element", ["MID", "M3"])
def test_a_marker_is_recorded_on_every_turn(code, element, runs):
    assert _turns(runs(code), element) == _recorded(code, element), code


@pytest.mark.parametrize("code", TURN_CODES)
def test_no_file_is_written_per_turn(code, runs):
    subdir = runs(code)
    per_turn = re.compile(rf"{SEPARATOR}\d+\.")
    assert not [name for name in os.listdir(subdir) if per_turn.search(name)]


@pytest.mark.parametrize("code", TURN_CODES)
def test_each_turn_says_its_turn(code, runs):
    subdir = runs(code)
    for turn in _recorded(code, "MID"):
        assert _turn(subdir, "MID", turn).turn == turn


@pytest.mark.parametrize("code", TURN_CODES)
@pytest.mark.parametrize(
    "tracking, turns, last",
    [({}, list(range(1, TURNS + 1)), TURNS), ({"write_turns": False}, [], TURNS), ({"turns": 1}, [], 1)],
    ids=["every_turn", "last_turn", "one_turn"],
)
def test_the_end_of_the_line_reads_as_its_last_turn(code, tracking, turns, last, runs):
    """What the next line takes; a single beam unless every turn is written."""
    subdir = runs(code, **tracking)
    assert _turns(subdir, "M3") == turns
    assert _read(os.path.join(subdir, "M3.openpmd.hdf5")).turn == last


@pytest.mark.parametrize("code", TURN_CODES)
@pytest.mark.parametrize(
    "tracking",
    [{}, {"write_turns": False}, {"turns": 1}],
    ids=["every_turn", "last_turn", "one_turn"],
)
def test_the_input_beam_is_not_overwritten(code, tracking, runs, seed_beam):
    """Xsuite's first version recorded over the start marker's file."""
    written = _read(os.path.join(runs(code, **tracking), "M1.openpmd.hdf5"))
    assert written.turn is None
    np.testing.assert_array_equal(written.x.val, _read(seed_beam).x.val)


@needs_elegant
@pytest.mark.parametrize("code", [c for c in TURN_CODES if c != "elegant"])
@pytest.mark.parametrize("element", ["MID", "M3"])
def test_every_code_records_the_same_turn_as_elegant(code, element, runs):
    """The mismatched beam's size changes turn to turn; each code's turn ``k``
    must be nearest elegant's. Nearest, as MAD-X's thin lenses are up to 4%
    out, as far as one turn is from the next."""
    def sizes(subdir, turns):
        return np.array([
            [
                _turn(subdir, element, turn).sigmas.sigma_x.val,
                _turn(subdir, element, turn).sigmas.sigma_y.val,
            ]
            for turn in turns
        ])

    turns = _recorded(code, element)
    ours, theirs = sizes(runs(code), turns), sizes(runs("elegant"), range(1, TURNS + 1))
    for turn, size in zip(turns, ours):
        distance = np.linalg.norm((theirs - size) / theirs, axis=1)
        assert np.argmin(distance) == turn - 1, (code, element, turn, distance)


@pytest.mark.parametrize("code", TURN_CODES)
def test_each_turn_tracks_on_from_the_last(code, runs):
    """Not the input beam again: each particle has moved on from the turn before.

    Not the bunch's size, which the unseeded beam can leave all but unchanged from one
    turn to the next."""
    subdir = runs(code)
    x = [np.asarray(_turn(subdir, "M3", turn).x.val) for turn in range(1, TURNS + 1)]
    steps = [np.max(np.abs(b - a)) / np.std(a) for a, b in zip(x, x[1:])]
    assert min(steps) > 1e-2


@pytest.mark.parametrize("tracking", [{}, {"turns": 1}], ids=["turns", "one_turn"])
def test_xsuite_writes_its_twiss_and_the_turn_it_is_from(tracking, runs):
    """A multi-turn run raised ``IndexError`` off an empty ``beam_data``,
    then ``KeyError`` on ``momentum`` in the twiss reader."""
    pd = pytest.importorskip("pandas")
    subdir = runs("xsuite", write_turns=False, **tracking)
    df = pd.read_csv(os.path.join(subdir, "FODO_twiss.csv"))
    for column in ("momentum", "sigma_x", "sigma_y", "emit_xn", "mean_x"):
        assert column in df.columns, sorted(df.columns)
    t = rtf.Twiss()
    t.read_hdf5_twiss_file(os.path.join(subdir, "Twiss_Summary.hdf5"))
    assert set(np.array(t.turn.val).tolist()) == {tracking.get("turns", TURNS)}


@pytest.mark.parametrize("tracking", [{}, {"write_turns": False}], ids=["every_turn", "last_turn"])
def test_madx_single_particle_mode_writes_what_tracking_does(tracking, runs):
    """It kept each screen's beam in ``beam_data`` and wrote none, so
    ``write_turns`` did nothing there."""
    single = runs("madx", single_particle=True, **tracking)
    full = runs("madx", **tracking)

    def beam_files(subdir):
        return sorted(f for f in os.listdir(subdir) if f.endswith(".openpmd.hdf5"))

    assert beam_files(single) == beam_files(full)
    for name in ("M1", "MID", "M3"):
        assert _turns(single, name) == _turns(full, name), name


@pytest.mark.parametrize("element", ["MID", "M3"])
def test_xsuite_superperiods_record_the_last_pass_of_each_turn(element, runs):
    """Turn ``k`` of two superperiods is turn ``2k`` of the cell, exactly."""
    two = runs("xsuite", nsuperperiods=2)
    cells = _track_cells(runs)
    for turn in range(1, TURNS + 1):
        ours = _turn(two, element, turn)
        theirs = _turn(cells, element, 2 * turn)
        np.testing.assert_allclose(ours.x.val, theirs.x.val, rtol=0, atol=1e-15)


def _track_cells(runs):
    """The single cell, ``2 * TURNS`` times."""
    return runs("xsuite", turns=2 * TURNS)


def test_xsuite_superperiods_record_every_turn(runs):
    """The monitors were sized to ``turns``, short of a run of passes."""
    two = runs("xsuite", nsuperperiods=2)
    for turn in range(1, TURNS + 1):
        assert _turn(two, "MID", turn).turn == turn


def test_xsuite_reads_back_the_total_momentum_as_cp(runs):
    """Xsuite's ``p0c * (1 + delta)``."""
    subdir = runs("xsuite")
    # the last turn's, which Xsuite also writes as its own
    with open(os.path.join(subdir, "MID.xsuite.json")) as handle:
        particles = json.load(handle)
    total = np.asarray(particles["p0c"]) * (1 + np.asarray(particles["delta"]))
    alive = np.asarray(particles["state"]) > 0
    cp = _turn(subdir, "MID", TURNS).cp.val
    np.testing.assert_allclose(cp, total[alive], rtol=1e-12)


def test_madx_and_impactx_program_a_quadrupole_as_xsuite_does(tmp_path, seed_beam):
    def program(code):
        # ``parameter`` is the code's own name for it
        return {"element": "QUAD1F", "parameter": "k" if code == "impactx" else "k1",
                "turns": [1, TURNS], "values": [-1.05, -0.9]}

    def sizes(code, **extra):
        subdir = _track(
            tmp_path / f"{code}{len(extra)}", code,
            {"turns": TURNS, "write_turns": True, **extra}, seed_beam,
        )
        return np.array([
            _turn(subdir, "MID", turn).sigmas.sigma_x.val for turn in range(1, TURNS + 1)
        ])

    effect = {
        code: sizes(code, programs=[program(code)]) - sizes(code)
        for code in ("madx", "xsuite", "impactx")
    }
    assert np.min(np.abs(effect["xsuite"])) > 5e-6
    np.testing.assert_allclose(effect["madx"], effect["xsuite"], rtol=0.1)
    np.testing.assert_allclose(effect["impactx"], effect["xsuite"], rtol=1e-3)


@pytest.mark.parametrize("block, name", [
    ({}, "M1"),
    ({"input": {}}, "M1"),
    ({"input": {"particle_definition": "initial_distribution"}}, "laser"),
    ({"input": {"particle_definition": "BEAM"}}, "BEAM"),
])
def test_the_input_beam_is_named_once_for_every_code(block, name):
    line = SimpleNamespace(file_block=block, start="M1")
    assert FrameworkLattice.input_particle_definition.fget(line) == name


class _ReadError(Exception):
    pass


@pytest.mark.parametrize("code", [
    "astra", "csrtrack", "elegant", "genesis", "gpt", "opal", "ocelot",
    "xsuite", "bmad", "madx", "cheetah", "waket",
])
@pytest.mark.parametrize("block, name", [
    ({}, "M1"),
    ({"particle_definition": "initial_distribution"}, "laser"),
    ({"particle_definition": "BEAM"}, "BEAM"),
])
def test_every_code_reads_the_input_beam_it_is_given(
    code, block, name, tmp_path, seed_beam, monkeypatch
):
    """CSRTrack, elegant and Genesis read the start's file whatever was stated."""
    def read(self, prefix, definition, *args, **kwargs):
        raise _ReadError(definition)

    monkeypatch.setattr(FrameworkLattice, "load_input_beam", read)
    line = _framework(tmp_path, code, {}, seed_beam, inputs=block)["FODO"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(_ReadError) as read_from:
            line.pre_process()
    assert str(read_from.value) == name


@pytest.mark.parametrize("species", ["proton", "positron"])
@pytest.mark.parametrize("code, refused", [
    ("elegant", True), ("ocelot", True), ("cheetah", True),
    ("xsuite", False), ("madx", False), ("bmad", False),
])
def test_an_electron_only_code_refuses_anything_else(
    code, refused, species, tmp_path, seed_beam
):
    beam = _read(seed_beam)
    beam.set_species(species)
    (tmp_path / "beam").mkdir()
    other = str(tmp_path / "beam" / "other.openpmd.hdf5")
    rbf.openpmd.write_openpmd_beam_file(beam, other)
    line = _framework(tmp_path / "run", code, {}, other)["FODO"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if refused:
            with pytest.raises(ValueError, match="tracks only electrons"):
                line.pre_process()
        else:
            line.pre_process()
            assert line.reference_charge == 1


FLAGS = [
    "turns", "periodic", "frequency_map", "single_particle", "dynamic_aperture",
    "nsuperperiods", "radiation", "programs", "ramp",
]
# every other code, and the base class, can do none of them: a backend gains
# one by declaring it, never by omission
CAN = {
    "elegant": {"turns", "periodic", "frequency_map", "dynamic_aperture", "radiation", "programs", "ramp"},
    "xsuite": {"turns", "periodic", "frequency_map", "dynamic_aperture", "radiation", "programs", "ramp",
               "nsuperperiods"},
    "ocelot": {"turns", "periodic", "frequency_map", "dynamic_aperture", "radiation", "programs", "ramp",
               "nsuperperiods"},
    "madx": {"turns", "periodic", "frequency_map", "dynamic_aperture", "programs", "ramp",
             "nsuperperiods", "single_particle"},
    "impactx": {"turns", "periodic", "frequency_map", "dynamic_aperture", "nsuperperiods", "radiation",
                "programs", "ramp"},
    # turns through long_term_tracking; its scans track a turn at a time through
    # Tao, measured in test_bmad_turn_handback.py
    "bmad": {"turns", "periodic", "frequency_map", "dynamic_aperture", "radiation", "programs", "ramp"},
    # circular mode, round a line that closes geometrically
    "bdsim": {"turns"},
}
LATTICES = {
    cls.model_fields["code"].default: cls
    for cls in vars(lattices).values()
    if isinstance(cls, type) and issubclass(cls, FrameworkLattice)
}


@pytest.mark.parametrize("code", sorted(LATTICES) + ["base"])
def test_what_each_code_can_do(code):
    cls = LATTICES.get(code, FrameworkLattice)
    assert {flag for flag in FLAGS if getattr(cls, f"supports_{flag}")} == CAN.get(code, set())


@pytest.mark.parametrize("flag", FLAGS)
def test_the_codes_that_can_are_read_off_the_codes(flag):
    """The warnings named them by hand, and had fallen behind."""
    can = sorted(code for code, flags in CAN.items() if flag in flags)
    sentence = FrameworkLattice.codes_that_can(f"supports_{flag}")
    assert can, flag
    for code in can:
        assert code in sentence, (flag, code)
    assert sentence.count(",") + sentence.count(" and ") == len(can) - 1


@pytest.mark.parametrize("code", TURN_CODES)
@pytest.mark.parametrize("element", ["MID", "M3"])
def test_every_code_writes_the_input_charge(code, element, runs, seed_beam):
    """No particle is lost here. Xsuite's was ``sum(q0)``, -1 C a particle."""
    written = _turn(runs(code), element, TURNS)
    seed = _read(seed_beam)
    assert len(written.x.val) == len(seed.x.val)
    np.testing.assert_allclose(
        float(written.total_charge.val), float(seed.total_charge.val), rtol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(written.particle_charge.val), -constants.elementary_charge,
        rtol=1e-12,
    )


def test_xsuite_macroparticles_carry_the_bunchs_charge(seed_beam, tmp_path):
    pytest.importorskip("xtrack")
    seed = _read(seed_beam)
    particles = rbf.Beam.write_xsuite_beam_file(seed, write=False)
    charge = abs(float(seed.total_charge.val))
    real = np.sum(np.asarray(particles.weight)) * constants.elementary_charge
    assert real == pytest.approx(charge, rel=1e-12)
    back = rbf.Beam()
    rbf.xsuite.read_xsuite_beam_file(back, particles)
    assert float(back.total_charge.val) == pytest.approx(-charge, rel=1e-12)


def _xsuite_with_losses(lost):
    """Four macroparticles of 10 e each, those in ``lost`` lost and moved to
    the end, as Xsuite does."""
    import xtrack as xt

    particles = xt.Particles(
        p0c=5e6, mass0=xt.ELECTRON_MASS_EV, q0=-1,
        x=[0.0, 1e-4, 2e-4, 3e-4], weight=[10.0] * 4,
    )
    particles.state[list(lost)] = -1
    order = [i for i in range(4) if i not in lost] + list(lost)
    for name in ("x", "state", "particle_id", "weight", "zeta", "delta"):
        getattr(particles, name)[:] = np.asarray(getattr(particles, name))[order]
    return particles


def test_xsuite_drops_its_lost_particles():
    """They were read back as part of the beam, charge and all."""
    pytest.importorskip("xtrack")
    beam = rbf.Beam()
    rbf.xsuite.read_xsuite_beam_file(beam, _xsuite_with_losses([1]))
    np.testing.assert_array_equal(beam.x.val, [0.0, 2e-4, 3e-4])
    assert float(beam.total_charge.val) == pytest.approx(
        -30 * constants.elementary_charge, rel=1e-12
    )
    assert np.shape(beam.z.val) == (3,)


def test_xsuite_reads_a_monitor_with_zero_filled_lost_rows():
    """A screen's monitor zero-fills particles lost upstream (gamma0 = 0): xtrack refused the whole beam."""
    pytest.importorskip("xtrack")
    payload = _xsuite_with_losses([]).to_dict()
    for key, value in payload.items():
        if np.ndim(value) == 1 and len(value) == 4:
            payload[key] = np.asarray(value).copy()
            payload[key][3] = 0
    beam = rbf.Beam()
    rbf.xsuite.read_xsuite_beam_file(beam, payload)
    np.testing.assert_array_equal(beam.x.val, [0.0, 1e-4, 2e-4])


@pytest.mark.parametrize("lost, index, found", [([1], 2, 1), ([1], 1, None), ([], 2, 2)])
def test_xsuite_finds_the_reference_by_its_id(lost, index, found):
    """Lost particles move to the end, so it is found by ``particle_id``; a
    lost reference is no reference."""
    pytest.importorskip("xtrack")
    beam = rbf.Beam()
    rbf.xsuite.read_xsuite_beam_file(beam, _xsuite_with_losses(lost), ref_index=index)
    assert beam.reference_particle_index == found


def test_xsuite_without_a_reference_has_one_z_per_particle():
    """``t[None]`` made z a (1, N) array."""
    pytest.importorskip("xtrack")
    beam = rbf.Beam()
    rbf.xsuite.read_xsuite_beam_file(beam, _xsuite_with_losses([]))
    assert np.shape(beam.z.val) == (4,)


@pytest.mark.parametrize("code", TURN_CODES)
def test_s_is_the_lattices_not_the_incoming_beams(code, runs):
    subdir = runs(code)
    middle = _turn(subdir, "MID", TURNS)
    end = _turn(subdir, "M3", TURNS)
    assert float(np.mean(middle.s.val)) == pytest.approx(2.0, abs=1e-6), code
    assert float(np.mean(end.s.val)) == pytest.approx(END_Z, abs=1e-6), code


@pytest.mark.parametrize(
    "name, turns, writes",
    [("M1", 1, False), ("M1", 4, False), ("MID", 1, True), ("MID", 4, True)],
)
def test_the_start_is_never_written(name, turns, writes):
    """Its file is the incoming beam; in a ring its turns are the end's."""
    line = SimpleNamespace(
        start="M1", end="M3", end_name="M3", turns=turns, global_parameters={}, elements={}
    )
    assert FrameworkLattice.writes_output(line, name) is writes


@pytest.mark.parametrize("end_beams_only", [False, True])
@pytest.mark.parametrize(
    "name, end, writes",
    [
        ("SCR", "END", {False: True, True: False}),
        ("BPM", "END", {False: False, True: False}),
        ("END", "END", {False: True, True: True}),
        ("BPM", "BPM", {False: True, True: True}),
    ],
)
def test_bpms_and_end_beams_only(name, end, writes, end_beams_only):
    """No beam at a BPM; with ``end_beams_only``, only at the end; the end always, BPM or not."""
    elements = {
        "SCR": SimpleNamespace(hardware_type="Screen"),
        "BPM": SimpleNamespace(hardware_type="Beam_Position_Monitor"),
        "END": SimpleNamespace(hardware_type="Marker"),
    }
    line = SimpleNamespace(
        start="M1", end=end, end_name=end, elements=elements,
        global_parameters={"end_beams_only": end_beams_only},
    )
    assert FrameworkLattice.writes_output(line, name) is writes[end_beams_only]


def test_end_beams_only_set_later_writes_less_but_keeps_ocelots_steps(tmp_path, seed_beam, monkeypatch):
    """Every beam writer is a kick, and a kick ends a step, so a screen not written keeps a kick
    that does nothing; the setting also reaches lines loaded before it was set."""
    from simba.codes.ocelot.ocelot import OcelotLattice

    framework = _framework(tmp_path, "ocelot", {}, seed_beam)
    lattice = framework.lattice_objects["FODO"]
    monkeypatch.setattr(OcelotLattice, "reference_p0c", property(lambda self: 1e9))  # no beam read
    lattice.tw_focusing = False
    lattice.reference_start = (0.0, 0.0, 1e9)
    lattice.write_elements()

    def kicks():
        navi = lattice.navi_setup(write_beams=True)
        return [(p.indx0, type(p).__name__) for p in navi.process_table.kick_proc_list]

    written = kicks()
    framework.end_beams_only = True
    assert lattice.global_parameters["end_beams_only"] is True
    assert lattice.output_elements == []
    unwritten = kicks()
    assert [i for i, _ in unwritten] == [i for i, _ in written]
    assert ("SaveBeamOpenPMD" in dict(written).values()) and (set(dict(unwritten).values()) == {"PhysProc", "SaveBeamOpenPMD"})


@pytest.mark.parametrize(
    "index, interval, sampled",
    [(None, 4, None), (8, 4, 2), (6, 4, None), (6, 1, 6), (0, 8, 0)],
)
def test_the_reference_particle_follows_the_sampling(index, interval, sampled):
    """Ocelot sampled the beam and kept the full beam's reference index."""
    line = SimpleNamespace(sample_interval=interval)
    assert FrameworkLattice.sampled_index(line, index) == sampled


@pytest.mark.parametrize("code", RING_CODES + ["bmad"])
def test_every_code_tracks_every_nth_particle(code, tmp_path, seed_beam):
    if code == "bmad" and not os.path.exists(BMAD_SO):
        pytest.skip("Bmad libtao not installed")
    seed = _read(seed_beam)

    def track(interval, beam):
        framework = _framework(
            tmp_path / str(interval), code, {}, beam,
            inputs={"sample_interval": interval},
        )
        if code == "bmad":
            framework["FODO"].libtao = BMAD_SO
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            framework.track()
        return _read(os.path.join(framework.subdirectory, "M3.openpmd.hdf5"))

    sampled, full = track(2, seed_beam), track(1, seed_beam)
    assert len(sampled.x) == len(seed.x) // 2
    np.testing.assert_allclose(sampled.x.val, full.x.val[::2], rtol=0, atol=1e-15)
    np.testing.assert_allclose(sampled.cp.val, full.cp.val[::2], rtol=1e-14)
    assert float(sampled.total_charge) == pytest.approx(float(seed.total_charge))
    if code != "xsuite":
        # a single Xsuite pass recentres zeta on the beam's own mean before
        # every element (Xsuite.run), so its t is still the sample's
        np.testing.assert_allclose(sampled.t.val, full.t.val[::2], rtol=0, atol=1e-18)


def _referenced(beam, recorded=None):
    line = SimpleNamespace(
        global_parameters={"beam": beam}, _input_reference=recorded, design_p0c=None,
        fixed_reference=False,
    )
    line._input_mean = lambda coord: FrameworkLattice._input_mean(line, coord)
    return line


def test_the_reference_is_the_incoming_beams_before_sampling(seed_beam):
    seed = _read(seed_beam)
    full = float(np.mean(seed.cp.val))
    every_other = SimpleNamespace(sample_interval=2)
    every_other.sampled_index = lambda i: FrameworkLattice.sampled_index(every_other, i)
    sampled = FrameworkLattice.sample_beam(every_other, seed)
    line = _referenced(sampled, {"cp": full, "t": 1e-9, "z": 0.25})
    assert FrameworkLattice.reference_p0c.fget(line) == full
    assert FrameworkLattice.reference_t0.fget(line) == 1e-9
    assert FrameworkLattice.reference_z0.fget(line) == 0.25
    assert float(np.mean(sampled.cp.val)) != pytest.approx(full, rel=1e-6)


def test_without_one_recorded_the_reference_is_the_beams_own(seed_beam):
    seed = _read(seed_beam)
    line = _referenced(seed)
    assert FrameworkLattice.reference_p0c.fget(line) == pytest.approx(
        float(np.mean(seed.cp.val)), rel=1e-15
    )


def test_xsuite_measures_delta_and_zeta_from_the_reference_its_given(seed_beam):
    """``delta`` was taken from the beam's own mean, so any other p0c put
    every particle off."""
    pytest.importorskip("xtrack")
    seed = _read(seed_beam)
    p0c, t0 = 1.001 * float(np.mean(seed.cp.val)), float(np.mean(seed.t.val)) + 1e-12
    particles = seed.write_xsuite_beam_file(write=False, p0c=p0c, t0=t0)
    np.testing.assert_allclose(
        np.asarray(particles.p0c) * (1 + np.asarray(particles.delta)),
        seed.cp.val, rtol=1e-14,
    )
    beta0 = float(np.asarray(particles.beta0)[0])
    np.testing.assert_allclose(
        -np.asarray(particles.zeta) / (beta0 * constants.speed_of_light) + t0,
        seed.t.val, rtol=0, atol=1e-21,
    )


def test_cheetah_gets_back_the_energies_it_was_given(seed_beam):
    """Cheetah's delta is dE / p0c; simba wrote dE / E. The 2e-6 eV left is
    Cheetah's electron mass."""
    pytest.importorskip("cheetah")
    seed = _read(seed_beam)
    energy = 1.001 * float(np.mean(seed.energy.val))
    particle_beam = seed.write_cheetah_beam_file(write=False, energy=energy)
    np.testing.assert_allclose(
        particle_beam.energies.numpy(), seed.energy.val, rtol=0, atol=1e-4
    )


def _spread_beam(seed_beam):
    """The seed with a 1% momentum spread, so p_x / p0 and p_x / p_z differ."""
    seed = _read(seed_beam)
    rng = np.random.default_rng(1)
    scale = 1 + 0.01 * rng.standard_normal(len(seed.x))
    for coord in ("px", "py", "pz"):
        setattr(seed._beam, coord, getattr(seed._beam, coord) * scale)
    return seed


def test_ocelot_is_given_px_over_p0_and_read_back_from_it(seed_beam):
    """simba wrote and read the slope p_x / p_z, and the round trip hid it."""
    pytest.importorskip("ocelot")
    from simba.modules.beams import ocelot as rbf_ocelot

    beam = _spread_beam(seed_beam)
    energy = float(np.mean(beam.energy.val))
    p0c = np.sqrt(energy**2 - float(beam.E0_eV) ** 2)
    parray = rbf_ocelot.particle_group_to_parray(beam, energy=energy)
    np.testing.assert_allclose(parray.px(), beam.cpx.val / p0c, rtol=1e-12)
    np.testing.assert_allclose(parray.py(), beam.cpy.val / p0c, rtol=1e-12)

    back = rbf.Beam()
    rbf_ocelot.particle_array_to_beam(back, parray)
    for coord in ("cpx", "cpy", "cpz"):
        np.testing.assert_allclose(
            getattr(back, coord).val, getattr(beam, coord).val, rtol=1e-10
        )


def test_cheetah_is_given_px_over_p0c_and_read_back_from_it(seed_beam):
    pytest.importorskip("cheetah")
    from simba.modules.beams import cheetah as rbf_cheetah

    beam = _spread_beam(seed_beam)
    energy = float(np.mean(beam.energy.val))
    p0c = np.sqrt(energy**2 - float(beam.E0_eV) ** 2)
    particle_beam = beam.write_cheetah_beam_file(write=False, energy=energy)
    np.testing.assert_allclose(particle_beam.px.numpy(), beam.cpx.val / p0c, rtol=1e-12)
    np.testing.assert_allclose(particle_beam.py.numpy(), beam.cpy.val / p0c, rtol=1e-12)

    back = rbf.Beam()
    rbf_cheetah.interpret_cheetah_particle_beam(back, particle_beam)
    # Cheetah's electron is 0.0125 eV lighter than simba's: 1e-9 in cp here
    for coord in ("cpx", "cpy", "cpz"):
        np.testing.assert_allclose(
            getattr(back, coord).val, getattr(beam, coord).val, rtol=1e-8
        )


def _fake(start_s, first_length):
    line = SimpleNamespace(
        start_s=start_s,
        start_object=SimpleNamespace(physical=SimpleNamespace(length=first_length)),
    )
    return FrameworkLattice.entrance_s.fget(line)


def test_the_entrance_is_the_start_on_a_marker():
    assert _fake(12.0, 0.0) == 12.0


def test_the_entrance_is_before_a_first_element_with_length():
    """`start_s` is at the exit of the first element."""
    assert _fake(12.0, 0.5) == 11.5


@pytest.mark.parametrize("code", RING_CODES + ["bmad"])
def test_every_code_rematches_to_the_input_twiss(code, tmp_path, seed_beam):
    framework = _framework(
        tmp_path, code, {"turns": 1}, seed_beam,
        inputs={"twiss": {"beta_x": 7.0, "alpha_x": -1.5}},
    )
    lattice = framework["FODO"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lattice.pre_process()
    twiss = lattice.global_parameters["beam"].twiss
    assert float(twiss.beta_x.val) == pytest.approx(7.0, rel=1e-6), code
    assert float(twiss.alpha_x.val) == pytest.approx(-1.5, rel=1e-6), code


@pytest.mark.parametrize("code", RING_CODES + ["bmad"])
def test_a_plane_without_twiss_is_left_alone(code, tmp_path, seed_beam):
    framework = _framework(
        tmp_path, code, {"turns": 1}, seed_beam,
        inputs={"twiss": {"beta_x": 7.0, "alpha_x": -1.5}},
    )
    lattice = framework["FODO"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lattice.pre_process()
    # not exactly: rematching x keeps each particle's cp and y', so moving x'
    # moves py a little (measured: beta_y by 3.6e-8, `rematchXPlane` alone)
    beta_y = float(lattice.global_parameters["beam"].twiss.beta_y.val)
    assert beta_y == pytest.approx(float(_read(seed_beam).twiss.beta_y.val), rel=1e-6)


def _one_turn_map(tmp_path, code, tracking, seed_beam):
    framework = _framework(tmp_path, code, tracking, seed_beam)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        framework.track()
    return np.asarray(framework["FODO"].one_turn_map)


@pytest.mark.parametrize(
    "tracking",
    [
        {"turns": 3},
        {"turns": 3, "write_turns": True},
        {"turns": 1, "nsuperperiods": 2},
    ],
    ids=["turns", "write_turns", "superperiods"],
)
def test_madxs_one_turn_map_is_the_lines_however_it_is_tracked(
    tracking, tmp_path, seed_beam
):
    """MAD-X's turn loop accumulated the sector maps: three turns gave M^3,
    two superperiods M^2, and recording every turn no map at all."""
    one = _one_turn_map(tmp_path / "one", "madx", {"turns": 1}, seed_beam)
    looped = _one_turn_map(
        tmp_path / "looped", "madx", {**tracking, "native_turns": False}, seed_beam
    )
    np.testing.assert_allclose(looped, one, rtol=0, atol=1e-12)


def _clock(seed_beam, element_s, turn):
    """The reference's time at ``element_s`` on ``turn``: the incoming beam's
    mean ``t``, plus a period per turn before it."""
    beam = _read(seed_beam)
    cp = float(np.mean(beam.cp.val))
    beta0 = cp / np.hypot(cp, beam.E0_eV.val)
    c = 299792458.0
    return float(np.mean(beam.t.val)) + ((turn - 1) * END_Z + element_s) / (beta0 * c)


@pytest.mark.parametrize("code", TURN_CODES)
@pytest.mark.parametrize("element, element_s", [("MID", 2.0), ("M3", END_Z)])
def test_t_is_on_the_reference_clock(code, element, element_s, runs, seed_beam):
    """The centroid moves 8 fs off the reference in four turns, as in elegant."""
    subdir = runs(code)
    for turn in _recorded(code, element):
        t = _turn(subdir, element, turn).t.val
        clock = _clock(seed_beam, element_s, turn)
        assert float(np.mean(t)) == pytest.approx(clock, abs=2e-14), (code, turn)


@needs_elegant
@pytest.mark.parametrize("code", [c for c in TURN_CODES if c != "elegant"])
@pytest.mark.parametrize("element", ["MID", "M3"])
def test_every_code_gives_each_particle_the_t_elegant_does(code, element, runs):
    for turn in _recorded(code, element):
        ours = _turn(runs(code), element, turn).t.val
        theirs = _turn(runs("elegant"), element, turn).t.val
        np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-15)


def test_xsuite_native_time_is_its_own_zeta(runs, tmp_path, seed_beam):
    """Its ``.xsuite.json`` is the last turn's, so turn 1 is a one-turn run's."""
    framework = _framework(
        tmp_path, "xsuite", {"turns": TURNS, "write_turns": True}, seed_beam
    )
    lattice = framework["FODO"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lattice.pre_process()
    for element in ("MID", "M3"):
        for turn, subdir in ((1, runs("xsuite", turns=1)), (TURNS, runs("xsuite"))):
            with open(os.path.join(subdir, f"{element}.xsuite.json")) as handle:
                particles = json.load(handle)
            alive = np.asarray(particles["state"]) > 0
            beam = _read(os.path.join(subdir, f"{element}.openpmd.hdf5"))
            np.testing.assert_allclose(
                lattice.native_times(beam, element, turn),
                np.asarray(particles["zeta"])[alive],
                rtol=0, atol=1e-12,
            )


class _Clocked:
    """A line on a two-pass clock, borrowing a code's native time."""

    def __init__(self, code):
        self.reference_clock = (1e-9, np.array([0.0, 2e-8, 4e-8]), np.array([0.9, 0.95]), None)
        self.native_time_scale = LATTICES[code].native_time_scale

    reference_time = FrameworkLattice.reference_time
    time_to_native = FrameworkLattice.time_to_native
    time_from_native = FrameworkLattice.time_from_native


@pytest.mark.parametrize("code", RING_CODES)
def test_native_time_round_trips(code):
    line = _Clocked(code)
    t = line.reference_time(1.5, 1) + np.array([-1e-12, 0.0, 2e-12])
    native = line.time_to_native(t, 1.5, 1)
    np.testing.assert_allclose(line.time_from_native(native, 1.5, 1), t, rtol=0, atol=1e-24)


@pytest.mark.parametrize(
    "code, sign", [("xsuite", -1), ("ocelot", +1), ("madx", -1)]
)
def test_a_late_particle_has_each_codes_own_sign(code, sign):
    """zeta < 0 in Xsuite, tau > 0 in Ocelot, T < 0 in MAD-X."""
    line = _Clocked(code)
    late = line.reference_time(1.5, 1) + 1e-12
    assert np.sign(line.time_to_native(late, 1.5, 1)) == sign


def test_elegants_native_time_is_t():
    line = _Clocked("elegant")
    assert line.time_to_native(3e-9, 1.5, 1) == 3e-9


def test_xsuite_zeta_scales_with_beta0():
    """``zeta = -beta0 c (t - t_ref)``: a picosecond late at beta0 = 0.95."""
    line = _Clocked("xsuite")
    late = line.reference_time(1.5, 1) + 1e-12
    assert line.time_to_native(late, 1.5, 1) == pytest.approx(-0.95 * 299792458.0 * 1e-12)


def test_xsuite_on_the_gpu_hands_the_conversion_workers_cpu_data(tmp_path, seed_beam, monkeypatch):
    """A forked worker cannot use CUDA, so what it converts must already be numpy: a
    monitor copied to the CPU still has its data on the GPU."""
    skip_missing("xsuite")
    from simba.codes.xsuite.xsuite import has_cupy, XsuiteLattice

    if not has_cupy:
        pytest.skip("no GPU")
    items = []

    def convert_outputs(self, convert, outputs):
        items.extend(outputs)
        for output in outputs:
            convert(output)

    monkeypatch.setattr(XsuiteLattice, "convert_outputs", convert_outputs)
    framework = _framework(tmp_path, "xsuite", {"turns": 2, "context": "gpu"}, seed_beam)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        framework.track()
    assert items
    for _, data in items:
        assert isinstance(data, dict) and isinstance(data["x"], np.ndarray)


def test_sampling_takes_every_per_particle_array():
    """Sampling went through a fixed list of keys and skipped any it could not
    slice: `clock` (one per particle on an ASTRA beam) was not in the list, and a
    unitless `nmacro` array failed, so both stayed the full beam's length."""
    from simba.modules.units import UnitValue
    beam = FrameworkGenerator(
        initial_momentum=5e6, sigma_x=1e-4, sigma_px=1e3, sigma_y=1e-4, sigma_py=1e3,
        sigma_z=1e-3, sigma_pz=1e3, charge=100e-12, number_of_particles=400,
    ).generate()
    n = len(beam.x)
    beam.particles.clock = UnitValue(np.arange(n, dtype=float), "s")
    beam.particles.nmacro = np.full(n, 3.0)
    every_fourth = SimpleNamespace(sample_interval=4)
    every_fourth.sampled_index = lambda i: FrameworkLattice.sampled_index(every_fourth, i)
    sampled = FrameworkLattice.sample_beam(every_fourth, beam)._beam
    for key in ["x", "px", "t", "clock", "nmacro", "particle_mass", "charge"]:
        assert len(np.atleast_1d(getattr(getattr(sampled, key), "val", getattr(sampled, key)))) == n // 4, key
    np.testing.assert_array_equal(np.asarray(sampled.clock.val), np.arange(0, n, 4))
    assert float(np.sum(sampled.charge.val)) == pytest.approx(float(np.sum(beam.charge.val)))
    assert np.ndim(getattr(sampled.particle_rest_energy, "val", sampled.particle_rest_energy)) == 0
