import os
import pytest
import shutil
import types
import warnings
from pydantic import ValidationError
import simba.framework as fw
from simba.framework_objects import Chicane
from simba.codes.generators import (
    FrameworkGenerator,
    ASTRAGenerator,
    GPTGenerator,
)
from simba.framework_lattices import (
    ElegantLattice,
    AstraLattice,
    CheetahLattice,
    BmadLattice,
)
from laura.models.element import Dipole, Quadrupole, Marker, PhysicalBaseElement
from laura import LAURA
from laura.exporters.yaml_exporter import export_machine

@pytest.fixture
def simple_machine(tmp_path):
    # not beside this file: under xdist, one test's rmtree raced another's
    # writes, and left unit_tests/framework behind
    outdir = str(tmp_path / "framework")
    m1 = Marker(
        name="M1",
        machine_area="FODO",
        hardware_class="Marker",
        physical={"middle": {"x": 0.0, "y": 0.0, "z": 0.0}}
    )
    q1f = Quadrupole(
        name="QUAD1F",
        machine_area="FODO",
        magnetic={"length": 1.0, "k1l": -1},
        physical={"length": 1.0, "middle": {"x": 0.0, "y": 0.0, "z": 0.75}}
    )
    q1d = Quadrupole(
        name="QUAD1D",
        machine_area="FODO",
        magnetic={"length": 1.0, "k1l": 1.0},
        physical={"length": 1.0, "middle": {"x": 0.0, "y": 0.0, "z": 3.25}}
    )
    m3 = Marker(
        name="M3",
        machine_area="FODO",
        hardware_class="Marker",
        physical={"middle": {"x": 0.0, "y": 0.0, "z": 4.0}}
    )
    sections = {"sections": {"FODO": ["M1", "QUAD1F", "QUAD1D", "M3"]}}
    layouts = {"default_layout": "line1", "layouts": {"line1": ["FODO"]}}
    machine = LAURA(element_list=[m1, q1f, q1d, m3], layout=layouts, section=sections)
    export_machine(path=f"{outdir}/lattice", machine=machine, overwrite=True)
    return machine, outdir

@pytest.fixture
def simple_generator(tmp_path):
    gen = FrameworkGenerator(
        global_parameters={"master_subdir": str(tmp_path)},
        filename="M1.openpmd.hdf5",
        initial_momentum=5e6,
        sigma_x=1e-4,
        sigma_px=1e3,
        sigma_y=1e-4,
        sigma_py=1e3,
        sigma_z=1e-3,
        sigma_pz=1e3,
        gaussian_cutoff_x=3,
        gaussian_cutoff_y=3,
        gaussian_cutoff_z=3,
        gaussian_cutoff_px=3,
        gaussian_cutoff_py=3,
        gaussian_cutoff_pz=3,
        charge=100e-12,
    )
    gen.write()
    return tmp_path

def test_framework_initialization(simple_machine):
    machine, outdir = simple_machine
    framework = fw.Framework(
        machine=machine,
        directory=os.path.join(outdir, "ocelot"),
        clean=True,
        verbose=True
    )
    assert framework.machine == machine
    assert framework.directory == os.path.join(outdir, "ocelot")

@pytest.fixture
def sample_framework(tmp_path):
    fw_obj = fw.Framework(directory=str(tmp_path))
    e1 = PhysicalBaseElement(name="E1", hardware_class="Magnet", hardware_type="Dipole", machine_area="A1")
    e2 = PhysicalBaseElement(name="E2", hardware_class="Magnet", hardware_type="Quadrupole", machine_area="A1")
    fw_obj.element_objects = {"E1": e1, "E2": e2}
    fw_obj.original_element_objects = {"E1": e1.model_copy(deep=True), "E2": e2.model_copy(deep=True)}
    return fw_obj

@pytest.fixture
def framework_with_machine(simple_machine):
    machine, outdir = simple_machine
    settings = fw.FrameworkSettings()
    files = {}
    for sec, elems in machine.sections.items():
        files[sec] = {
            "code": "ocelot",
            "charge": {"space_charge_mode": "False"},
            "input": {
                "twiss": {
                    "beta_x": 3.2844606,
                    "alpha_x": 2.48956886,
                    "nemit_x": 1e-6,
                    "beta_y": 3.2846606,
                    "alpha_y": -2.48956886,
                    "nemit_y": 1e-6,
                }
            },
            "output": {
                "start_element": elems[0].name,
                "end_element": elems[-1].name,
            },
        }
    settings.files = files
    settings.layout = machine.layout
    settings.section = {"sections": {name: e.names for name, e in machine.sections.items()}}
    settings.element_list = os.path.join(outdir, "lattice")
    framework = fw.Framework(
        machine=machine,
        directory=os.path.join(outdir, "ocelot"),
        clean=True,
        verbose=True
    )
    framework.load_settings(settings=settings)
    return framework

def test_framework_settings_and_tracking(framework_with_machine, simple_generator):
    framework = framework_with_machine
    framework.save_settings("test.def", directory=str(simple_generator))
    framework.load_settings(filename=str(simple_generator / "test.def"))
    framework["FODO"].lsc_enable = False
    framework["FODO"].csr_enable = False
    framework.set_lattice_prefix("FODO", f"{simple_generator}/")
    framework.track()
    assert os.path.isfile(os.path.join(framework.directory, "M3.openpmd.hdf5"))
    # the settings.def saved beside the run loads the lattice saved with it
    saved = os.path.join(framework.subdirectory, "lattice")
    rerun = fw.Framework(directory=str(simple_generator / "rerun"))
    rerun.load_settings(filename=os.path.join(framework.subdirectory, "settings.def"))
    assert rerun.settings["element_list"] == os.path.join(saved, "summary.yaml")
    assert rerun.settings["section"] == os.path.join(saved, "_sections.yaml")
    assert rerun.settings["layout"] == os.path.join(saved, "_layouts.yaml")
    assert rerun.machine.sections["FODO"].names == ["M1", "QUAD1F", "QUAD1D", "M3"]
    with pytest.raises(FileNotFoundError):
        framework.load_settings(filename="non_existent.def")
    with pytest.raises(ValueError):
        framework.load_settings()

def test_get_element(sample_framework):
    fw_obj = sample_framework
    assert fw_obj.get_element("E1").name == "E1"
    assert fw_obj.get_element("E1", "hardware_type") == "Dipole"
    with pytest.warns(UserWarning):
        assert fw_obj.get_element("NonExistent") == {}

def test_original_elements_are_copies_sharing_one_trajectory(framework_with_machine):
    """Copied per element, each took the section trajectory: CLIC DR needed 8.8 GB."""
    fw_obj = framework_with_machine
    names = [n for n in fw_obj.element_objects if fw_obj.element_objects[n].physical._trajectory]
    assert len(names) > 1
    originals = [fw_obj.original_element_objects[n] for n in names]
    assert all(o is not fw_obj.element_objects[n] for o, n in zip(originals, names))
    assert len({id(o.physical._trajectory) for o in originals}) == 1
    assert originals[0].physical._trajectory is not fw_obj.element_objects[names[0]].physical._trajectory


def test_get_element_type(framework_with_machine):
    fw_obj = framework_with_machine
    quads = fw_obj.get_element_type("Quadrupole")
    assert any(e["name"] == "QUAD1F" for e in quads)
    elements = fw_obj.get_element_type(["Quadrupole", "Marker"])
    assert any(e["name"] == "QUAD1F" for e in elements[0])
    assert any(e["name"] == "M1" for e in elements[1])

def test_modify_element(sample_framework):
    fw_obj = sample_framework
    fw_obj.modify_element("E1", "name", "NewE1")
    assert fw_obj.element_objects["E1"].name == "NewE1"


def test_check_lattice_after_chicane_angle_change(sample_framework):
    dipoles = {
        f"D{index + 1}": Dipole(
            name=f"D{index + 1}",
            machine_area="A1",
            magnetic={"length": 0.2, "angle": 0.0},
            physical={"length": 0.2, "middle": {"x": 0, "y": 0, "z": index}},
        )
        for index in range(4)
    }
    sample_framework.element_objects = dipoles

    Chicane(
        "bunch_compressor",
        sample_framework,
        "chicane",
        list(dipoles),
    ).set_angle(0.1)

    assert sample_framework.check_lattice()


def test_check_lattice_catches_a_magnet_the_layout_was_not_told_about(sample_framework):
    """A field change without a move leaves tracking and layout disagreeing."""
    def dipole(layout_angle):
        return Dipole(
            name="D1",
            machine_area="A1",
            magnetic={"length": 0.2, "angle": 0.1},
            physical={
                "length": 0.2,
                "middle": {"x": 0, "y": 0, "z": 1.0},
                "physical_angle": layout_angle,
            },
        )

    sample_framework.element_objects = {"D1": dipole(0.1)}
    assert sample_framework.check_lattice()

    sample_framework.element_objects = {"D1": dipole(0.13)}
    assert not sample_framework.check_lattice()


def test_modify_elements(sample_framework):
    fw_obj = sample_framework
    fw_obj.modify_elements(["E1", "E2"], "alias", "mag")
    assert all(e.alias == ["mag"] for e in fw_obj.element_objects.values())

def test_modify_element_type(sample_framework):
    fw_obj = sample_framework
    fw_obj.modify_element_type("Dipole", "machine_area", "new_area")
    assert fw_obj.element_objects["E1"].machine_area == "new_area"

@pytest.mark.parametrize(
    "kwargs", [{}, {"elements": ["E1"]}, {"elementtype": "Dipole"}], ids=["all", "single", "by_type"]
)
def test_detect_changes(sample_framework, kwargs):
    fw_obj = sample_framework
    fw_obj.modify_element("E1", "machine_area", "new_area")
    changes = fw_obj.detect_changes(**kwargs)
    assert "E1" in changes
    assert "machine_area" in str(changes["E1"])

def test_the_whole_machine_is_saved_as_one_summary_file(framework_with_machine, tmp_path):
    framework_with_machine.save_lattice(directory=str(tmp_path), filename="lattice.yaml")
    saved = tmp_path / "lattice"
    assert sorted(os.listdir(saved)) == ["_layouts.yaml", "_sections.yaml", "summary.yaml"]
    reloaded = LAURA(
        layout=str(saved / "_layouts.yaml"),
        section=str(saved / "_sections.yaml"),
        element_list=str(saved / "summary.yaml"),
    )
    assert reloaded.sections["FODO"].names == ["M1", "QUAD1F", "QUAD1D", "M3"]

def test_save_and_load_changes_file(sample_framework, tmp_path):
    fw_obj = sample_framework
    fw_obj.modify_element("E2", "virtual_name", "VE2")
    changes_file = tmp_path / "changes.yaml"
    fw_obj.save_changes_file(filename=str(changes_file))
    assert changes_file.exists()
    loaded_changes = fw_obj.load_changes_file(filename=str(changes_file), apply=False)
    assert "E2" in loaded_changes
    with pytest.raises(ValueError):
        fw_obj.save_changes_file()
    assert isinstance(fw_obj.save_changes_file(dictionary=True), dict)
    fw_obj_copy = sample_framework
    fw_obj_copy.apply_changes(fw_obj.save_changes_file(dictionary=True))

def test_clear(sample_framework):
    fw_obj = sample_framework
    fw_obj.clear()
    assert fw_obj.element_objects == {}
    assert fw_obj.lattice_objects == {}
    assert fw_obj.command_objects == {}
    assert fw_obj.group_objects == {}

def test_change_subdirectory(sample_framework):
    fw_obj = sample_framework
    fw_obj.change_subdirectory(direc="./new_subdir")
    assert os.path.isdir(fw_obj.global_parameters["master_subdir"])
    assert fw_obj.subdirectory == os.path.abspath("./new_subdir")
    shutil.rmtree("./new_subdir")

def test_change_lattice_code(framework_with_machine):
    framework_with_machine.change_lattice_code("FODO", "elegant")
    assert isinstance(framework_with_machine.lattice_objects["FODO"], ElegantLattice)
    framework_with_machine.change_lattice_code("FODO", "bmad")
    assert isinstance(framework_with_machine.lattice_objects["FODO"], BmadLattice)
    framework_with_machine.change_lattice_code("All", "cheetah")
    assert isinstance(framework_with_machine.lattice_objects["FODO"], CheetahLattice)
    framework_with_machine.change_lattice_code(["FODO"], "astra")
    assert isinstance(framework_with_machine.lattice_objects["FODO"], AstraLattice)


def test_modify_lattices(framework_with_machine):
    framework_with_machine.modify_lattices("FODO", "lsc_enable", False)
    assert not framework_with_machine.lattice_objects["FODO"].lsc_enable
    framework_with_machine.modify_lattices(["FODO"], "csr_enable", False)
    assert not framework_with_machine.lattice_objects["FODO"].csr_enable

def test_change_generator(framework_with_machine):
    framework_with_machine.add_generator(code="astra")
    assert isinstance(framework_with_machine.lattice_objects["generator"], ASTRAGenerator)
    framework_with_machine.add_generator(code="gpt")
    assert isinstance(framework_with_machine.lattice_objects["generator"], GPTGenerator)
    framework_with_machine.add_generator(code="simba")
    assert isinstance(framework_with_machine.lattice_objects["generator"], FrameworkGenerator)
    framework_with_machine.change_generator("gpt")
    assert isinstance(framework_with_machine.lattice_objects["generator"], GPTGenerator)
    framework_with_machine.change_generator("simba")
    assert isinstance(framework_with_machine.lattice_objects["generator"], FrameworkGenerator)
    with pytest.raises(ValidationError), pytest.warns(UserWarning):
        framework_with_machine.change_generator("none")
    framework_with_machine.change_generator("ASTRA")
    assert isinstance(framework_with_machine.lattice_objects["generator"], ASTRAGenerator)


def test_modify_lattice_with_lists(framework_with_machine):
    framework_with_machine.modify_lattice("FODO", ["lsc_enable", "csr_enable"], [False, False])
    assert not framework_with_machine.lattice_objects["FODO"].lsc_enable
    assert not framework_with_machine.lattice_objects["FODO"].csr_enable


def test_detect_changes_generator_reports_only_changed_fields(sample_framework, tmp_path):
    gen = FrameworkGenerator(global_parameters={"master_subdir": str(tmp_path)}, charge=1e-12)
    sample_framework.generator = gen
    sample_framework.original_element_objects["generator"] = gen.model_copy(deep=True)
    gen.charge = 2e-12
    assert sample_framework.detect_changes(elements=["generator"]) == {"generator": {"charge": 2e-12}}


def test_framework_directory_element_prints_laura_element(sample_framework):
    directory = types.SimpleNamespace(framework=sample_framework)
    assert fw.FrameworkDirectory.element(directory, "E1").name == "E1"


def test_yaml_checker_builds_a_framework(tmp_path, monkeypatch):
    from simba import yaml_checker
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):
        yaml_checker.main([str(tmp_path / "missing.def")])


def test_an_unknown_def_key_warns(tmp_path):
    """A misspelt top-level key (`fiels:`) was dropped without a word."""
    import yaml
    path = tmp_path / "typo.def"
    # settingsFilename is in every saved .def: FrameworkSettings is a Munch, so it is saved as a key
    path.write_text(yaml.safe_dump({"fiels": {}, "settingsFilename": "typo.def", "files": {}}))
    with pytest.warns(UserWarning, match="fiels") as record:
        fw.FrameworkSettings().load_settings(str(path))
    assert not any("settingsFilename" in str(w.message) for w in record)


def test_apply_changes_to_an_unknown_name_raises_and_changes_nothing(sample_framework):
    with pytest.raises(ValueError, match="NO-SUCH-ELEMENT"):
        sample_framework.apply_changes(
            {"E1": {"machine_area": "B1"}, "NO-SUCH-ELEMENT": {"k1l": 1.0}}
        )
    assert sample_framework.element_objects["E1"].machine_area == "A1"


def test_apply_changes_raises_when_a_parameter_cannot_be_set(sample_framework):
    """It printed "### ERROR" and carried on."""
    with pytest.raises(AttributeError, match="E1"):
        sample_framework.apply_changes({"E1": {"no_such_group": {"k1l": 1.0}}})


def test_an_unknown_framework_keyword_warns(tmp_path):
    """`simcodes_location=` (from the docs) was accepted and ignored."""
    with pytest.warns(UserWarning, match="simcodes_location"):
        fw.Framework(directory=str(tmp_path), simcodes_location=str(tmp_path), verbose=False)


def test_a_laura_error_is_not_hidden_by_a_retry(framework_with_machine, monkeypatch):
    """A failed LAURA(..., eager_mode=...) was retried without eager_mode, and the
    first error, usually the useful one, was lost."""
    calls = []

    def failing_laura(**kwargs):
        calls.append(kwargs)
        raise ValueError("the real error")

    monkeypatch.setattr(fw, "LAURA", failing_laura)
    with pytest.raises(ValueError, match="the real error"):
        framework_with_machine.load_settings(settings=framework_with_machine.settings)
    for name in ("layout", "section", "element_list"):
        setattr(framework_with_machine, name, None)
    with pytest.raises(ValueError, match="the real error"):
        framework_with_machine.setup_laura()
    assert len(calls) == 2


def test_s_values_skip_the_generator_and_do_not_hide_errors(framework_with_machine, monkeypatch):
    assert len(framework_with_machine.get_s_values()) == len(
        framework_with_machine.get_s_values_elements()
    )
    monkeypatch.setattr(
        type(framework_with_machine.lattice_objects["FODO"]), "get_s_values",
        lambda self: 1 / 0,
    )
    with pytest.raises(ZeroDivisionError):
        framework_with_machine.get_s_values()


def test_path_arc_lengths_warns_when_laura_cannot_give_them(framework_with_machine, monkeypatch):
    class Broken:
        def arc_lengths(self):
            raise ValueError("no path")

    monkeypatch.setattr(framework_with_machine, "_default_layout", lambda: Broken())
    with pytest.warns(UserWarning, match="no path"):
        assert framework_with_machine.path_arc_lengths() == {}


def test_copylink_raises_when_the_copy_fails(tmp_path):
    """A missing GPT field file was printed and the run went on without it."""
    from simba.framework_helper_functions import copylink
    with pytest.raises(FileNotFoundError):
        copylink(str(tmp_path / "missing.gdf"), str(tmp_path / "out.gdf"))
    (tmp_path / "field.gdf").write_text("x")
    copylink(str(tmp_path / "field.gdf"), str(tmp_path / "field.gdf"))  # onto itself: nothing to do


def test_an_unknown_name_in_brackets_raises(sample_framework):
    """framework["NAME"] returned None for a misspelt name, so the error came
    later, as an AttributeError on None."""
    assert sample_framework["E1"].name == "E1"
    assert sample_framework["directory"] == sample_framework.directory
    with pytest.raises(KeyError, match="NO-SUCH"):
        sample_framework["NO-SUCH"]


@pytest.fixture
def tracked_directory(framework_with_machine, simple_generator):
    framework = framework_with_machine
    framework["FODO"].lsc_enable = False
    framework["FODO"].csr_enable = False
    framework.set_lattice_prefix("FODO", f"{simple_generator}/")
    framework.track()
    return framework.directory


def test_load_directory_is_quiet_unless_asked(tracked_directory, capsys):
    capsys.readouterr()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fwdir = fw.load_directory(tracked_directory, beams=True)
    assert [str(w.message) for w in caught] == []
    assert capsys.readouterr().out == ""
    assert len(fwdir.beams) > 0


def test_load_directory_reads_the_settings_file_it_is_given(tracked_directory):
    shutil.copy(
        os.path.join(tracked_directory, "settings.def"),
        os.path.join(tracked_directory, "other.def"),
    )
    fwdir = fw.load_directory(tracked_directory, settings="other.def")
    assert fwdir.framework.settings.settings_filename.endswith("other.def")


def test_find_master_lattice_from_saved_settings(tmp_path):
    # #22: a run's settings.def keeps the .def's relative element_list; the master
    # lattice is the ancestor of the original .def where that path resolves
    (tmp_path / "ML" / "YAML").mkdir(parents=True)
    (tmp_path / "ML" / "Lattices").mkdir()
    run = tmp_path / "run"
    run.mkdir()
    (run / "settings.def").write_text(
        f"settingsFilename: {tmp_path / 'ML' / 'Lattices' / 'x.def'}\nelement_list: ./YAML/\n"
    )
    assert fw._find_master_lattice(str(run / "settings.def")) == str(tmp_path / "ML")
    (run / "settings.def").write_text("element_list: ./YAML/\n")
    assert fw._find_master_lattice(str(run / "settings.def")) is None


def test_saved_settings_keep_the_legacy_filename_key(framework_with_machine, tmp_path):
    # _find_master_lattice and released SIMBA read settingsFilename from a saved .def
    import yaml
    framework_with_machine.save_settings(directory=str(tmp_path))
    saved = yaml.safe_load((tmp_path / "settings.def").read_text())
    assert saved["settingsFilename"] == framework_with_machine.settings.settings_filename
    assert "settings_filename" not in saved


def test_ocelot_reads_the_track_beam_settings_key(framework_with_machine):
    # the settings key kept its camelCase spelling when the field became track_beam
    framework = framework_with_machine
    framework.settings["files"]["FODO"]["trackBeam"] = False
    framework.load_settings(settings=framework.settings)
    assert framework["FODO"].track_beam is False


def test_change_lattice_code_is_saved(framework_with_machine, tmp_path):
    # #23: settings.def kept the .def's code after change_Lattice_Code
    framework = framework_with_machine
    framework.change_lattice_code("FODO", "elegant")
    assert type(framework["FODO"]).__name__ == "ElegantLattice"
    assert framework["FODO"].code == "elegant"
    framework.save_settings(directory=str(tmp_path))
    saved = fw.FrameworkSettings(str(tmp_path / "settings.def"))
    assert saved["files"]["FODO"]["code"] == "elegant"


def test_remote_password_is_not_saved_or_shown(framework_with_machine, tmp_path):
    framework = framework_with_machine
    block = framework.settings.files["FODO"]
    block["code"] = "elegant"
    block["remote"] = {"server": "apclara1", "username": "u", "password": "s3cret"}
    framework.read_lattice("FODO", block)
    line = framework["FODO"]
    assert line.remote_setup["password"] == "s3cret"
    framework.save_settings(directory=str(tmp_path))
    assert "s3cret" not in (tmp_path / "settings.def").read_text()
    assert "s3cret" not in repr(line) + str(line)
    assert "s3cret" not in str(fw.Framework(directory=str(tmp_path), password="s3cret"))
    # no password: SSH keys / agent
    block["remote"] = {"server": "apclara1", "username": "u"}
    framework.read_lattice("FODO", block)
    assert framework["FODO"].remote_setup["password"] is None
