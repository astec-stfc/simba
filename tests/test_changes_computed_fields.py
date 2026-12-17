"""
Computed fields (e.g. a dipole's ``magnetic.rho``) are derived and read-only, so
they must not be saved as changes, and changes files that contain them (written
by v0.7.2) must still load.

Plain asserts, no framework: run directly with `python tests/test_changes_computed_fields.py`.
"""

import tempfile

from laura.models.element import Dipole

from simba.framework import Framework
from simba.framework_helper_functions import compare_multiple_models


def dipole(angle):
    return Dipole(
        name="BX11", hardware_class="Magnet", hardware_type="Dipole",
        machine_area="A", magnetic={"angle": angle, "length": 0.2},
    )


def test_compare_skips_computed_fields():
    changes = compare_multiple_models([(dipole(0.0935745202043), dipole(0.093574))])
    # LAURA stores a dipole's angle as K0L; rho (computed from it) must not appear
    assert set(changes["BX11"]["magnetic"]) == {"multipoles"}


def test_apply_skips_saved_computed_fields():
    f = Framework(directory=tempfile.mkdtemp(), generator_defaults=None, master_lattice=None, simcodes=None)
    f.element_objects["BX11"] = dipole(0.1)
    f.apply_changes({"BX11": {"magnetic": {
        "angle": {"new": 0.2, "old": 0.1},
        "rho": {"new": 1.0, "old": 2.0},
    }}})
    assert f.element_objects["BX11"].magnetic.angle == 0.2


if __name__ == "__main__":
    test_compare_skips_computed_fields()
    test_apply_skips_saved_computed_fields()
    print("ok")
