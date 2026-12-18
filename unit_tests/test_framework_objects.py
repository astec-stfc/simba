import os
import types
import warnings

import pytest
from laura.models.element import (
    CombinedCorrector, Dipole, HorizontalCorrector, PhysicalBaseElement, Quadrupole, RFCavity,
)
from laura.models.physical import PhysicalElement
from laura.translator.utils.fields import FieldMap

from simba.framework_objects import FrameworkGroup, FrameworkLattice, R56Group
from simba.framework_helper_functions import convert_numpy_types, convert_outputs


def _element(z, length):
    return PhysicalBaseElement(
        name="E", hardware_class="Magnet", hardware_type="Quadrupole", machine_area="A",
        physical=PhysicalElement(middle=[0, 0, z + length / 2.0], length=length),
    )


def test_end_from_zstop():
    latt = types.SimpleNamespace(
        file_block={"output": {"zstop": 2.0}},
        element_objects={"A": _element(0.0, 1.0), "B": _element(1.0, 1.0), "C": _element(2.0, 1.0)},
    )
    assert FrameworkLattice.end.fget(latt) == "B"


def test_lattice_repr_is_a_string():
    latt = types.SimpleNamespace(name="L", elements={"A": None, "B": None})
    latt.__str__ = lambda: FrameworkLattice.__str__(latt)
    assert FrameworkLattice.__repr__(latt) == "L = (A, B, )"


def test_lattice_set_element_type():
    q1 = Quadrupole(name="Q1", hardware_class="Magnet", machine_area="A")
    d1 = Dipole(name="D1", hardware_class="Magnet", machine_area="A")
    FrameworkLattice.set_element_type(types.SimpleNamespace(get_element_type=lambda typ: [q1]), "quadrupole", "virtual_name", ["V"])
    assert q1.virtual_name == "V"
    FrameworkLattice.set_element_type(types.SimpleNamespace(get_element_type=lambda typ: [d1]), "dipole", "angle", [0.1])
    assert d1.magnetic.multipoles.K0L.normal == pytest.approx(0.1)


def test_wakefields_and_cavity_wakefields_skips_cavities_without_wakes():
    with_wake = RFCavity(name="C1", hardware_class="RF", machine_area="A")
    with_wake.simulation.wakefield_definition = "wake.sdds"
    without = RFCavity(name="C2", hardware_class="RF", machine_area="A")
    latt = types.SimpleNamespace(cavities=[with_wake, without], get_element_type=lambda typ: [])
    assert FrameworkLattice.wakefields_and_cavity_wakefields.fget(latt) == [with_wake]


def test_type_properties_match_laura_hardware_types():
    elements = {
        "C1": RFCavity(name="C1", hardware_class="RF", machine_area="A"),
        "H1": HorizontalCorrector(name="H1", machine_area="A"),
        "K1": CombinedCorrector(name="K1", machine_area="A"),
        "Q1": Quadrupole(name="Q1", hardware_class="Magnet", machine_area="A"),
    }
    latt = types.SimpleNamespace(elements=elements)
    latt.get_element_type = types.MethodType(FrameworkLattice.get_element_type, latt)
    assert [e.name for e in FrameworkLattice.cavities.fget(latt)] == ["C1"]
    assert sorted(e.name for e in FrameworkLattice.kickers.fget(latt)) == ["H1", "K1"]


def test_convert_numpy_types_dumps_laura_fieldmap():
    assert isinstance(convert_numpy_types(FieldMap()), dict)


def _framework(*names):
    elements = {n: Quadrupole(name=n, hardware_class="Magnet", machine_area="A") for n in names}
    return types.SimpleNamespace(element_objects=elements, group_objects={})


def test_group_get_parameter_prefers_group_attribute():
    group = FrameworkGroup("G", _framework("Q1"), "element_group", ["Q1"])
    group.custom = 5
    assert group.get_parameter("custom") == 5
    assert group.get_parameter("machine_area") == "A"


def test_r56_group_update_elements_with_a_list():
    fw = _framework("Q1", "Q2", "Q3")
    group = R56Group("R", fw, "r56_group", ["Q1", ["Q2", "Q3"]], ratios=[], keys=[])
    group.update_elements(["Q2", "Q3"], "virtual_name", "V")
    assert [fw.element_objects[n].virtual_name for n in ("Q1", "Q2", "Q3")] == ["", "V", "V"]


@pytest.mark.parametrize("workers", [1, 3])
def test_convert_outputs_converts_every_item(tmp_path, workers):
    names = [f"S{i}" for i in range(7)]
    convert_outputs(lambda n: (tmp_path / n).write_text(n), names, workers)
    assert sorted(p.name for p in tmp_path.iterdir()) == names


def test_convert_outputs_runs_torch_after_the_parent_started_torch_s_threads():
    """A forked worker running torch waited forever once torch's thread pool had started in the parent
    (Cheetah's postProcess after its tracking). In a subprocess, so that a hang fails the test."""
    import os
    import signal
    import subprocess
    import sys
    script = (
        "import torch\n"
        "from simba.framework_helper_functions import convert_outputs\n"
        "torch.rand(4_000_000, dtype=torch.float64).sqrt().sum()\n"
        "convert_outputs(lambda i: torch.rand(4_000_000, dtype=torch.float64).sqrt().sum(), range(6), workers=3)\n"
    )
    run = subprocess.Popen([sys.executable, "-c", script], start_new_session=True)
    try:
        assert run.wait(timeout=120) == 0
    finally:
        if run.poll() is None:
            os.killpg(run.pid, signal.SIGKILL)  # the parent and its hung workers
            pytest.fail("convert_outputs hung")


def test_convert_outputs_raises_a_workers_error(tmp_path):
    def convert(n):
        if n == "BAD":
            raise ValueError("no beam file for BAD")
    with pytest.raises(ValueError, match="BAD"):
        convert_outputs(convert, ["S1", "BAD", "S2"], workers=2)


class _TwoArgumentError(Exception):
    """Like MultipleSpeciesError: pickles, but cannot be unpickled with one argument."""

    def __init__(self, a, b):
        super().__init__(f"{a} {b}")


@pytest.mark.parametrize("fail", [lambda: os._exit(1), lambda: (_ for _ in ()).throw(_TwoArgumentError(1, 2))],
                         ids=["worker dies", "unpicklable error"])
def test_convert_outputs_raises_rather_than_hangs(fail):
    """Pool.map waited forever for a dead worker, or for an error its result thread could not unpickle."""
    from concurrent.futures.process import BrokenProcessPool

    def convert(n):
        if n == "BAD":
            fail()
    with pytest.raises((BrokenProcessPool, _TwoArgumentError)):
        convert_outputs(convert, ["S1", "BAD", "S2"], workers=2)


@pytest.mark.parametrize("workers", [1, 2])
def test_convert_outputs_passes_on_a_workers_warnings(workers):
    def convert(n):
        warnings.warn(f"Screen Error {n}", UserWarning)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        convert_outputs(convert, ["S1", "S2", "S3", "S4"], workers)
    screen = sorted(str(w.message) for w in caught if w.category is UserWarning)  # not fork()'s DeprecationWarning
    assert screen == [f"Screen Error S{i}" for i in range(1, 5)]
