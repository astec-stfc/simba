"""A BPM never writes an elegant beam file, and that is not a problem."""

import types

import pytest
from simba.codes.elegant.elegant import ElegantLattice


class FakeScreen:
    def __init__(self, name, hardware_type):
        self.name = name
        self.hardware_type = hardware_type


def convert(tmp_path, screen):
    """Run the conversion against an empty directory, so nothing is on disk."""
    lattice = types.SimpleNamespace(
        global_parameters={"master_subdir": str(tmp_path)},
        turns=1,
        element_objects={},
    )
    ElegantLattice.sdds_to_hdf5(lattice, screen)


def test_a_missing_bpm_file_is_not_worth_a_warning(tmp_path, recwarn):
    convert(tmp_path, FakeScreen("BPMQD", "Beam_Position_Monitor"))
    assert [str(w.message) for w in recwarn] == []


@pytest.mark.parametrize(
    "hardware_type", ["Screen", "Marker", "Bunch_Length_Monitor", "Diagnostic"]
)
def test_a_missing_watch_file_still_warns(tmp_path, hardware_type):
    with pytest.warns(UserWarning, match="elegant wrote no beam file"):
        convert(tmp_path, FakeScreen("OTRDMP", hardware_type))
