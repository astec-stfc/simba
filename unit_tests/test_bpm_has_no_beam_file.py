"""A BPM never writes a beam file, and that is not a problem."""

import types

import pytest
from simba.Codes.Elegant.Elegant import elegantLattice
from simba.Framework_objects import frameworkLattice


class FakeScreen:
    def __init__(self, name, hardware_type):
        self.name = name
        self.hardware_type = hardware_type


def convert(tmp_path, screen):
    """Run the conversion against an empty directory, so nothing is on disk."""
    lattice = types.SimpleNamespace(
        global_parameters={"master_subdir": str(tmp_path)},
        turns=1,
        elementObjects={},
    )
    elegantLattice.sdds_to_hdf5(lattice, screen)


def test_a_missing_bpm_file_is_not_worth_a_warning(tmp_path, recwarn):
    convert(tmp_path, FakeScreen("BPMQD", "Beam_Position_Monitor"))
    assert [str(w.message) for w in recwarn] == []


@pytest.mark.parametrize(
    "hardware_type", ["Screen", "Marker", "Bunch_Length_Monitor", "Diagnostic"]
)
def test_a_missing_watch_file_still_warns(tmp_path, hardware_type):
    with pytest.warns(UserWarning, match="elegant wrote no beam file"):
        convert(tmp_path, FakeScreen("OTRDMP", hardware_type))


@pytest.mark.parametrize("beam_outputs", [True, False])
def test_output_elements_are_where_laura_dumps_the_beam(beam_outputs):
    """Screens, markers and wire scanners in z order; not BPMs, nor the start, nor the end (the final beam)."""
    elements = [
        FakeScreen("START", "Marker"), FakeScreen("WS", "WireScanner"), FakeScreen("SCR", "Screen"),
        FakeScreen("BPM", "Beam_Position_Monitor"), FakeScreen("MARK", "Marker"), FakeScreen("END", "Marker"),
    ]
    for z, e in zip([0, 3, 1, 2, 4, 5], elements):
        e.physical = types.SimpleNamespace(start=types.SimpleNamespace(z=z))
    line = types.SimpleNamespace(
        start="START", end="END", end_name="END", elements={e.name: e for e in elements}, beam_outputs=beam_outputs,
    )
    names = [e.name for e in frameworkLattice.output_elements.fget(line)]
    assert names == (["SCR", "WS", "MARK"] if beam_outputs else [])
