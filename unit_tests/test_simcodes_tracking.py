import importlib.util
import os
import warnings
import numpy as np
import pytest
import simba.framework as fw
from laura.translator.converters.codes import cheetah as laura_cheetah
from simba.codes.generators import FrameworkGenerator
from laura.models.element import Marker, Plasma, Wiggler
from laura import LAURA
from laura.exporters.yaml_exporter import export_machine
from helpers import skip_missing, BMAD_SO
from simba.codes.executables import Executables, is_found

needs_container = pytest.mark.needs_container
local_only = pytest.mark.local_only


def native(code):
    """Skip unless ``code`` runs natively here, looked for as ``simba-codes check`` does (after ``simba-codes fetch``)."""
    simcodes = os.environ.get("SIMCODES")
    ex = Executables({"simcodes_location": os.path.join(simcodes, "") if simcodes else None})
    return pytest.mark.skipif(not is_found(getattr(ex, code)), reason=f"{code} not found natively; `simba-codes fetch`")


CODES = [
    pytest.param("astra", "docker", id="astra", marks=[needs_container, local_only]),
    pytest.param("astra", None, id="astra-native", marks=native("astra")),
    pytest.param("elegant", "docker", id="elegant", marks=needs_container),
    pytest.param("csrtrack", "docker", id="csrtrack", marks=[needs_container, local_only]),
    pytest.param("csrtrack", None, id="csrtrack-native", marks=native("csrtrack")),
    pytest.param("ocelot", None, id="ocelot"),
    pytest.param("xsuite", None, id="xsuite"),
    pytest.param("cheetah", None, id="cheetah"),
    pytest.param("slipstream", None, id="slipstream"),
    pytest.param(
        "rftrack", None, id="rftrack",
        marks=pytest.mark.skipif(importlib.util.find_spec("RF_Track") is None, reason="RF-Track is not installed"),
    ),
    pytest.param("impactx", None, id="impactx"),
    pytest.param("opal", "docker", id="opal", marks=needs_container),
    pytest.param(
        "gpt", None, id="gpt",
        marks=pytest.mark.skipif("GPTLICENSE" not in os.environ, reason="requires a local GPT install and GPTLICENSE env var"),
    ),
    pytest.param(
        "gpt", "docker", id="gpt-docker",
        marks=[needs_container, pytest.mark.skipif("GPTLICENSE" not in os.environ, reason="requires GPTLICENSE")],
    ),
]


def _track_lattice(tmp_path, code, container_runtime, middle_elements, before_track=None):
    framework = _run_lattice(tmp_path, code, container_runtime, middle_elements, before_track=before_track)
    return os.path.join(framework.subdirectory, "M3.openpmd.hdf5")


def _run_lattice(tmp_path, code, container_runtime, middle_elements, sigma_pz=1e3, cheetah_settings=None, before_track=None, files=None, fel=None):
    m1 = Marker(name="M1", machine_area="FODO", hardware_class="Marker", physical={"middle": {"x": 0.0, "y": 0.0, "z": 0.0}})
    end_z = middle_elements[-1].physical.middle.z + middle_elements[-1].physical.length
    m3 = Marker(name="M3", machine_area="FODO", hardware_class="Marker", physical={"middle": {"x": 0.0, "y": 0.0, "z": end_z}})
    element_names = ["M1"] + [e.name for e in middle_elements] + ["M3"]
    sections = {"sections": {"FODO": element_names}}
    layouts = {"default_layout": "line1", "layouts": {"line1": ["FODO"]}}
    machine = LAURA(element_list=[m1, *middle_elements, m3], layout=layouts, section=sections)
    export_machine(path=f"{tmp_path}/lattice", machine=machine, overwrite=True)

    settings = fw.FrameworkSettings()
    files = files or {"FODO": (code, "M1", "M3")}  # name: (code, start element, end element), tracked in turn
    settings.files = {
        name: {
            "code": c,
            "charge": {"space_charge_mode": "False"},
            "input": {},
            "output": {"start_element": start, "end_element": end},
        }
        for name, (c, start, end) in files.items()
    }
    settings.layout = machine.layout
    settings.section = {"sections": {"FODO": element_names}}
    settings.element_list = f"{tmp_path}/lattice"
    if fel:
        settings.files["FODO"]["fel"] = fel
    if cheetah_settings:
        settings["global"] = {**(settings.get("global") or {}), "CHEETAHsettings": cheetah_settings}

    framework = fw.Framework(
        machine=machine,
        directory=str(tmp_path),
        clean=True,
        verbose=False,
        container_runtime=container_runtime,
    )
    framework.load_settings(settings=settings)

    gen = FrameworkGenerator(
        global_parameters={"master_subdir": framework.subdirectory},
        filename="M1.openpmd.hdf5",
        initial_momentum=5e6,
        sigma_x=1e-4, sigma_px=1e3, sigma_y=1e-4, sigma_py=1e3, sigma_z=1e-3, sigma_pz=sigma_pz,
        gaussian_cutoff_x=3, gaussian_cutoff_y=3, gaussian_cutoff_z=3,
        gaussian_cutoff_px=3, gaussian_cutoff_py=3, gaussian_cutoff_pz=3,
        charge=100e-12,
    )
    gen.write()
    if before_track:
        before_track(framework)

    try:
        framework.track()
    except FileNotFoundError as error:  # ASTRA, CSRTrack, GPT: not in the image, and no copy of the user's to mount
        if "simba-codes fetch" in str(error):
            pytest.skip(str(error))
        raise
    return framework


@pytest.mark.parametrize("code,container_runtime", CODES)
def test_code_tracks(tmp_path, code, container_runtime, monkeypatch, fodo_elements):
    skip_missing(code)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    output_file = _track_lattice(tmp_path, code, container_runtime, fodo_elements)
    assert os.path.isfile(output_file)
    assert not any(cwd.iterdir())


@pytest.mark.skipif(
    not hasattr(laura_cheetah, "choose_cheetah_tracking_method"), reason="needs a LAURA with cheetah_tracking_method"
)
@pytest.mark.parametrize("sigma_pz, settings, expected", [
    (1e3, None, "linear"),
    (2.5e5, None, "second_order"),
    (2.5e5, {"cheetah_tracking_method": "linear"}, "linear"),
])
def test_cheetah_auto_switches_to_second_order_for_a_large_energy_spread(tmp_path, fodo_elements, sigma_pz, settings, expected):
    """With a 5% energy spread, linear tracking through the FODO misses its chromatic
    aberration, so "auto" switches to second order and warns; a setting overrides it."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        framework = _run_lattice(
            tmp_path, "cheetah", None, fodo_elements, sigma_pz=sigma_pz, cheetah_settings=settings
        )
    switched = [w for w in caught if "set cheetah_tracking_method" in str(w.message)]
    assert len(switched) == (expected == "second_order")
    segment = framework.lattice_objects["FODO"].segment
    import cheetah
    methods = {
        type(e).__name__: e.tracking_method for e in segment.flattened().elements
        if isinstance(e, (cheetah.Drift, cheetah.Quadrupole))
    }
    assert methods == {"Drift": expected, "Quadrupole": expected}


@pytest.mark.parametrize("code,container_runtime", [
    ("ocelot", None), ("xsuite", None), ("cheetah", None),
    pytest.param("astra", "docker", id="astra", marks=[needs_container, local_only]),
    pytest.param("astra", None, id="astra-native", marks=native("astra")),
    pytest.param("opal", "docker", id="opal", marks=needs_container),
])
def test_output_timestamps(tmp_path, code, container_runtime, fodo_elements):
    """The bunch arrives L/(beta c) after it set off: Ocelot added the start z on top,
    Xsuite and Cheetah divided by c alone and dropped the input time, and Cheetah put
    every output at the start. Ocelot and Cheetah also read total energy as momentum.
    ASTRA's output dropped its reference particle's clock, and OPAL started again at 0 (the bunch sets off
    at 1 ns here)."""
    from scipy.constants import c
    from pmd_beamphysics import ParticleGroup
    import simba.modules.beams as rbf
    from simba.modules.beams import load_file
    from simba.modules.beams.openpmd import read_particle_group
    from simba.modules.units import UnitValue

    def later(framework):
        path = os.path.join(framework.subdirectory, "M1.openpmd.hdf5")
        beam = rbf.Beam()
        read_particle_group(beam, ParticleGroup(h5=path))
        beam.particles.t = UnitValue(np.array(beam.particles.t.val) + 1e-9, "s")
        beam.write_openpmd_beam_file(path)

    framework = _run_lattice(tmp_path, code, container_runtime, fodo_elements, before_track=later)
    output_file = os.path.join(framework.subdirectory, "M3.openpmd.hdf5")
    if code == "opal":  # postProcess on its own, as after a remote run, started OPAL's clock at 0 again
        framework["FODO"].start_time = 0.0
        framework["FODO"].post_process()
    beam_in = load_file(os.path.join(os.path.dirname(output_file), "M1.openpmd.hdf5"))
    beam = load_file(output_file)
    flight = np.mean(beam.t.val) - np.mean(beam_in.t.val)
    # SIMBA read ASTRA's t as when each particle reaches the reference particle, not the screen: ~0.3 ps here
    assert flight == pytest.approx(4.25 / (np.mean(beam_in.bz.val) * c), abs=1e-13)
    assert np.mean(beam.z.val) == pytest.approx(4.25, abs=1e-3)
    assert np.mean(beam.energy.val) == pytest.approx(np.mean(beam_in.energy.val), rel=1e-6)


def test_bmad_times_the_bunch_not_its_reference_particle(tmp_path, fodo_elements):
    """Bmad's lattice timed the mean but its beam file put z relative to the reference particle, so a bunch
    whose reference was off its centroid lost the difference: 0.25 ps a segment in the LCLS linac."""
    from scipy.constants import c
    from pmd_beamphysics import ParticleGroup
    import simba.modules.beams as rbf
    from simba.modules.beams import load_file
    from simba.modules.beams.openpmd import read_particle_group
    skip_missing("bmad")
    # the library the other tests start Tao from: pytao can start only one per process
    libtao = BMAD_SO
    if not os.path.exists(libtao):
        pytest.skip("Bmad libtao not installed")

    def lead(framework):  # the reference is the particle at the front, mm ahead of the centroid
        path = os.path.join(framework.subdirectory, "M1.openpmd.hdf5")
        group, beam = ParticleGroup(h5=path), rbf.Beam()
        read_particle_group(beam, group, reference_particle_index=int(np.argmax(group.z)))
        beam.write_openpmd_beam_file(path)
        framework["FODO"].libtao = libtao

    framework = _run_lattice(tmp_path, "bmad", None, fodo_elements, before_track=lead)
    beam_in, beam = (load_file(os.path.join(framework.subdirectory, f"{n}.openpmd.hdf5")) for n in ("M1", "M3"))
    assert beam_in.reference_particle_index is not None
    flight = np.mean(beam.t.val) - np.mean(beam_in.t.val)
    assert flight == pytest.approx(4.25 / (np.mean(beam_in.bz.val) * c), abs=1e-13)


def test_reference_time_through_acceleration():
    """5 to 50 MeV, linearly in s, against the integral of ds/(beta c)."""
    from scipy.constants import c
    from simba.framework_helper_functions import reference_time
    mass, length = 0.511e6, 2.0
    energy = np.linspace(5e6, 50e6, 100001)
    p = np.sqrt(energy**2 - mass**2)
    expected = 1e-9 + np.trapezoid(energy / p, dx=length / 100000) / c
    assert reference_time(3.0 + length, p[-1], mass, (1e-9, 3.0, p[0])) == pytest.approx(expected, rel=1e-9)
    assert reference_time(length, p[0], mass) == pytest.approx(length * energy[0] / (p[0] * c))


def _cavity_line(tmp_path, code):
    from laura.models.element import RFCavity, Quadrupole
    code, _, cavity_model = code.partition(":")  # "madx:sliced": the code, then its cavity_model
    skip_missing(code)
    cavity = RFCavity(
        name="CAV1", machine_area="FODO", physical={"length": 0.5, "middle": {"x": 0.0, "y": 0.0, "z": 1.25}},
        cavity={"frequency": 3e9, "phase": 0.0, "n_cells": 10, "cell_length": 0.05, "structure_Type": "StandingWave"},
        simulation={"field_amplitude": 25e6},
    )
    m2 = Marker(name="M2", machine_area="FODO", hardware_class="Marker", physical={"middle": {"x": 0.0, "y": 0.0, "z": 1.5}})
    drift = Quadrupole(  # no strength: a drift that ends the line, at z = 5
        name="Q0", machine_area="FODO", magnetic={"length": 1.0, "k1l": 0.0},
        physical={"length": 1.0, "middle": {"x": 0.0, "y": 0.0, "z": 4.0}},
    )
    before = (lambda framework: setattr(framework["FODO"], "cavity_model", cavity_model)) if cavity_model else None
    return _run_lattice(tmp_path, code, None, [cavity, m2, drift], before_track=before)


@pytest.mark.parametrize("code", ["ocelot", "xsuite", "cheetah", "impactx", "madx", "madx:sliced", "madx:thin"])
def test_output_timestamps_across_a_cavity(tmp_path, code):
    """1 m of drift, then 0.5 m of cavity taking 5 to 30 MeV/c, linearly in s: int E/p ds = L dp/dE. MAD-X
    crossed it at the entrance's speed, 7 ps late here; its sliced model 66 fs and its thin one 3 ps."""
    from scipy.constants import c
    from simba.modules.beams import load_file
    framework = _cavity_line(tmp_path, code)
    start, after = (load_file(os.path.join(framework.subdirectory, f"{n}.openpmd.hdf5")) for n in ("M1", "M2"))
    e0, e1, p0, p1 = (np.mean(b.val) for b in (start.energy, after.energy, start.cpz, after.cpz))
    flight = np.mean(after.t.val) - np.mean(start.t.val)
    # Xsuite's and ImpactX's kicks, 3 a cell, are 10 fs short of the ramp here; one kick was 3 ps
    assert flight == pytest.approx((1.0 * np.mean(start.energy.val / start.cpz.val) + 0.5 * (p1 - p0) / (e1 - e0)) / c, abs=2e-14)


@pytest.mark.parametrize("code", ["ocelot", "xsuite", "cheetah", "impactx", "madx"])
def test_output_timestamps_after_a_cavity(tmp_path, code):
    """In the drift after a cavity the bunch takes L/(beta c) at its new momentum,
    whatever the code's cavity model. The reference's time was the energy gain spread
    over the whole run from its start, 2.4 ps/m wrong here at 5 to 30 MeV/c."""
    from scipy.constants import c
    from simba.modules.beams import load_file
    framework = _cavity_line(tmp_path, code)
    after, end = (load_file(os.path.join(framework.subdirectory, f"{n}.openpmd.hdf5")) for n in ("M2", "M3"))
    assert np.mean(end.cp.val) > 25e6  # it did accelerate
    inv_beta = np.mean(after.energy.val / after.cpz.val)  # per particle, and pz: the angles are worth 1 fs here
    flight = np.mean(end.t.val) - np.mean(after.t.val)
    assert flight == pytest.approx(3.5 * inv_beta / c, abs=1e-15)


def _chicane_line(tmp_path, code, container_runtime=None, files=None, before_track=None):
    """Four 0.1 rad rectangular dipoles: 4 m of path from M1 to screen M2 in 3.989 m of z, then 1.5 m of drift to M3."""
    from laura.models.element import Dipole, Drift, Quadrupole, Screen
    from laura.models.element_list import MachineModel
    for c in {code, *(f[0] for f in (files or {}).values())} - {None}:
        skip_missing(c)

    def dipole(name, angle, e1, e2):
        return Dipole(
            name=name, hardware_class="Magnet", machine_area="FODO", physical={"length": 0.2},
            magnetic={"length": 0.2, "k0l": angle, "entrance_edge_angle": e1, "exit_edge_angle": e2},
            simulation={"csr_enable": False},  # CSR took 1.7 keV off the bunch in ImpactX: 18 fs in the drift after
        )

    def drift(name, length):
        return Drift(name=name, machine_area="FODO", physical={"length": length})

    line = [
        Marker(name="M1", machine_area="FODO", hardware_class="Marker"), drift("O1", 0.5),
        dipole("D1", 0.1, 0.0, 0.1), drift("O2", 1.0), dipole("D2", -0.1, -0.1, 0.0), drift("O3", 0.5),
        dipole("D3", -0.1, 0.0, -0.1), drift("O4", 1.0), dipole("D4", 0.1, 0.1, 0.0), drift("O5", 0.2),
        Screen(name="M2", machine_area="FODO", hardware_class="Diagnostic"),  # ASTRA and OPAL write only at diagnostics
    ]
    # LAURA lays the line out, then the elements go in at the positions it found, as _run_lattice wants them
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        placed = MachineModel(
            elements={e.name: e for e in line}, section={"sections": {"FODO": [e.name for e in line]}},
            layout={"layouts": {"L": ["FODO"]}, "default_layout": "L"},
        ).elements
    stated = []
    for element in line[1:]:
        if isinstance(element, Drift):
            continue
        p, data = placed[element.name].physical, element.model_dump(exclude_none=True)
        data["physical"].update(middle=p.middle.model_dump(), rotation=p.rotation.model_dump())
        stated.append(type(element).model_validate(data))
    assert placed["M2"].physical.s == pytest.approx(4.0) and placed["M2"].physical.middle.x == pytest.approx(0.0, abs=1e-12)
    end = placed["M2"].physical.middle.z
    stated.append(Quadrupole(  # no strength: a drift from M2, then 0.5 m more to M3
        name="Q0", machine_area="FODO", magnetic={"length": 1.0, "k1l": 0.0},
        physical={"length": 1.0, "middle": {"x": 0.0, "y": 0.0, "z": end + 0.5}},
    ))
    return _run_lattice(tmp_path, code, container_runtime, stated, before_track=before_track, files=files)


def _chicane_flights(framework):
    """Each bunch's flight M1 to M2 and M2 to M3, and what 4 m and then 1.5 m take at its speed."""
    from scipy.constants import c
    from simba.modules.beams import load_file
    start, after, end = (load_file(os.path.join(framework.subdirectory, f"{n}.openpmd.hdf5")) for n in ("M1", "M2", "M3"))
    inv_beta = np.mean(start.energy.val / start.cp.val)
    return (
        (np.mean(after.t.val) - np.mean(start.t.val), 4.0 * inv_beta / c),
        (np.mean(end.t.val) - np.mean(after.t.val), 1.5 * inv_beta / c),
    )


def _bmad_libtao():
    # the library the other tests start Tao from: pytao can start only one per process
    libtao = BMAD_SO
    if not os.path.exists(libtao):
        pytest.skip("Bmad libtao not installed")
    return libtao


@pytest.mark.parametrize("code,container_runtime", [
    ("ocelot", None), ("xsuite", None), ("cheetah", None), ("impactx", None), ("madx", None), ("bmad", None),
    pytest.param("elegant", "docker", id="elegant", marks=needs_container),
    pytest.param("astra", "docker", id="astra", marks=needs_container),
    pytest.param("opal", "docker", id="opal", marks=needs_container),
])
def test_output_timestamps_through_a_chicane(tmp_path, code, container_runtime):
    """Through a chicane the bunch takes its path, not its z, over beta c: 4 m against 3.989 m here, 37 ps.
    LAURA's surveyed sections restarted s after a bend, OPAL's rbend took the arc for its straight length,
    and ELEGANT's beam gave its s as z, which put the next code's start 93 ps out after JFEL's chicane.
    Here ASTRA bent the wrong way, 18 ps, and drew the faces of D2 and D4 askew; OPAL's dipoles took the
    momentum for their kinetic energy, 4 ps, and its monitors sat 0.5 mm off its screens, 1.8 ps; Ocelot
    wrote nothing at M3."""
    libtao = _bmad_libtao() if code == "bmad" else None

    def use_libtao(framework):
        framework["FODO"].libtao = libtao

    framework = _chicane_line(tmp_path, code, container_runtime, before_track=use_libtao if libtao else None)
    (chicane, chicane_expected), (drift, drift_expected) = _chicane_flights(framework)
    # the angles add 0.5 fs of path through the chicane and 0.1 fs through the drift; ASTRA's and OPAL's
    # soft-edge fringes, from the 32 mm gap, take 70 fs and 35 fs off the arc (-4 fs and +4 fs at 8 mm)
    assert chicane == pytest.approx(chicane_expected, abs=1.5e-13 if code in ("astra", "opal") else 2e-15)
    assert drift == pytest.approx(drift_expected, abs=2e-15)


@needs_container
def test_timestamps_carry_from_elegant_through_a_chicane_into_astra(tmp_path):
    """ELEGANT tracks the chicane and ASTRA the drift after it, from where ELEGANT left the bunch."""
    from simba.modules.beams import load_file
    framework = _chicane_line(
        tmp_path, None, "docker", files={"CHICANE": ("elegant", "M1", "M2"), "DRIFT": ("astra", "M2", "M3")}
    )
    (chicane, chicane_expected), (drift, drift_expected) = _chicane_flights(framework)
    # the angles add 0.5 fs of path through the chicane and 0.1 fs through the drift
    assert chicane == pytest.approx(chicane_expected, abs=2e-15)
    assert drift == pytest.approx(drift_expected, abs=2e-15)
    def z(beam):  # where the reference was when it crossed; the bunch's mean is up to 3 mm off it here
        ref = beam.reference_particle_index
        return np.mean(beam.z.val) if ref is None else np.asarray(beam.z.val)[ref]

    after, end = (load_file(os.path.join(framework.subdirectory, f"{n}.openpmd.hdf5")) for n in ("M2", "M3"))
    assert z(after) == pytest.approx(3.98868, abs=1e-4)  # z, not the 4 m of s
    assert z(end) == pytest.approx(3.98868 + 1.5, abs=1e-4)


def test_waket_tracks(tmp_path):
    plasma = Plasma(
        name="TEST-PLASMA-01",
        machine_area="FODO",
        physical={"length": 0.01, "middle": {"x": 0.0, "y": 0.0, "z": 0.005}},
        laser={
            "profile_type": "gaussian",
            "initial_position": 0.00006,
            "waist": 0.00007,
            "pulse_energy": 3.0,
            "pulse_duration_fwhm": 50e-15,
            "wavelength": 800e-9,
        },
        plasma={
            "density": 1e23,
            "ramp_up": 0.001,
            "ramp_down": 0.001,
            "plateau": 0.01,
            "ramp_decay_length": 0.002,
            "density_profile": True,
        },
        simulation={
            "wakefield_model": "quasistatic_2d",
            "r_max": 0.001,
            "n_longitudinal": 100,
            "n_radial": 100,
            "n_out": 100,
            "min_longitudinal_position": -0.0001,
            "max_longitudinal_position": 0.0001,
        },
    )
    output_file = _track_lattice(tmp_path, "waket", None, [plasma])
    assert os.path.isfile(output_file)


def _wiggler():
    return Wiggler(
        name="TEST-WIGGLER-01",
        machine_area="FODO",
        physical={"middle": {"x": 0.0, "y": 0.0, "z": 1.0}, "length": 1.968},
        magnetic={
            "length": 1.968,
            "strength": 8.524,
            "period": 0.082,
            "num_periods": 24,
            "helical": True,
            "quadratic_roll_off_x": 0.5,
            "quadratic_roll_off_y": 0.5,
        },
    )


@needs_container
def test_genesis_tracks(tmp_path):
    output_file = _track_lattice(tmp_path, "genesis", "docker", [_wiggler()])
    assert os.path.isfile(output_file)


@needs_container
@pytest.mark.parametrize("code", ["opal", "genesis"])
def test_mpi_in_the_container(tmp_path, monkeypatch, fodo_elements, code):
    """OPAL and Genesis run on `ncpu` MPI processes in the container, each with the MPI it was built against."""
    prepare = fw.Framework.prepare_executables
    monkeypatch.setattr(
        fw.Framework, "prepare_executables", lambda self, location=None, ncpu=1: prepare(self, location=location, ncpu=2)
    )
    framework = _run_lattice(tmp_path, code, "docker", fodo_elements if code == "opal" else [_wiggler()])
    command = framework.executables[code]
    assert command[command.index("-np") + 1] == "2"
    assert os.path.isfile(os.path.join(framework.subdirectory, "M3.openpmd.hdf5"))


@needs_container
def test_genesis_takes_the_4_6_13_options(tmp_path):
    """FFT solver, undulator field errors and ``&alter_field`` (Genesis >= 4.6.13)."""
    import glob

    import h5py

    fel = {
        "track_settings": {"fft_fieldsolver": True},
        "lattice_settings": {"fielderror": 1e-3, "seed": 7},
        "alter_field": {"scale_power": 2.0},
    }
    framework = _run_lattice(tmp_path, "genesis", "docker", [_wiggler()], fel=fel)
    assert os.path.isfile(os.path.join(framework.subdirectory, "M3.openpmd.hdf5"))
    with h5py.File(glob.glob(os.path.join(framework.subdirectory, "*.out.h5"))[0]) as out:
        aw = np.asarray(out["Lattice/aw"])
    assert np.std(aw[aw > 0]) > 0  # the field errors reached the lattice
