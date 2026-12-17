"""
SIMBA Framework: load lattice settings and track a particle distribution through them.

Classes:
    - :class:`~simba.framework.Framework`: load, modify and track through lattice settings.
    - :class:`~simba.framework.FrameworkDirectory`: load the Beam and Twiss files of a finished run.
"""
from simba._compat import DeprecatedMethodAliases, deprecated_aliases, deprecated_kwargs

import gc
import glob
import os
import pickle
import yaml
import inspect
from typing import Any, ClassVar, Dict, Literal
from pprint import pprint
import numpy as np
from copy import deepcopy
from functools import reduce
from laura import LAURA
from laura.models.element import PhysicalBaseElement
from laura.models.element_list import flatten_occurrence, split_occurrence
from laura.exporters.yaml_exporter import export_machine_combined_file, export_elements

from .modules import beams as rbf
from .modules import twiss as rtf
from .modules import wavefronts as rwf
from .modules import constants
from .codes import executables as exes
from .codes.fetch_codes import FETCHED_SIMCODES
from .codes.generators import (
    ASTRAGenerator,
    GPTGenerator,
    FrameworkGenerator,
)
from .framework_objects import RunSetup
from . import framework_lattices
from . import framework_elements
from .framework_settings import FrameworkSettings
from .framework_helper_functions import (
    clean_directory,
    convert_numpy_types,
    compare_multiple_models,
    set_deep_attr,
    flatten_changes_dict,
    is_computed_field,
)
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
)
from warnings import warn

try:
    import MasterLattice  # type: ignore

    if MasterLattice.__file__ is not None:
        MasterLatticeLocation = os.path.dirname(MasterLattice.__file__) + "/"
    else:
        MasterLatticeLocation = None
except ImportError:
    MasterLatticeLocation = None
try:
    import SimCodes  # type: ignore

    SimCodesLocation = os.path.dirname(SimCodes.__file__) + "/"
except ImportError:
    SimCodesLocation = None
try:
    import simba.modules.plotting.plotting as groupplot

    use_matplotlib = True
except ImportError as e:
    print("Import error - plotting disabled. Missing package:", e)
    use_matplotlib = False
from tqdm import tqdm

_mapping_tag = yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG


def dict_representer(dumper, data):
    return dumper.represent_dict(iter(list(data.items())))


def dict_constructor(loader, node):
    return dict(loader.construct_pairs(node))

def numpy_array_representer(dumper, data):
    return dumper.represent_list(data.tolist())

def numpy_scalar_representer(dumper, data):
    if np.issubdtype(type(data), np.floating):
        return dumper.represent_float(float(data))
    elif np.issubdtype(type(data), np.integer):
        return dumper.represent_int(int(data))
    else:
        return dumper.represent_str(str(data))

yaml.SafeDumper.add_representer(np.ndarray, numpy_array_representer)
yaml.SafeDumper.add_representer(np.generic, numpy_scalar_representer)

class NumpySafeDumper(yaml.SafeDumper):
    pass

NumpySafeDumper.add_representer(np.ndarray, numpy_array_representer)
NumpySafeDumper.add_representer(np.generic, numpy_scalar_representer)
NumpySafeDumper.add_representer(np.float64, numpy_scalar_representer)
NumpySafeDumper.add_representer(np.float32, numpy_scalar_representer)
NumpySafeDumper.add_representer(np.int64, numpy_scalar_representer)
NumpySafeDumper.add_representer(np.int32, numpy_scalar_representer)
NumpySafeDumper.add_representer(np.bool_, numpy_scalar_representer)

yaml.add_representer(dict, dict_representer)
yaml.add_constructor(_mapping_tag, dict_constructor)

lattice_classes = [
    obj[1] for obj in inspect.getmembers(framework_lattices) if inspect.isclass(obj[1])
]

with open(os.path.dirname(os.path.abspath(__file__)) + "/hosts.yaml") as infile:
    hosts = yaml.safe_load(infile)

disallowed = [
    "allowedkeywords",
    "conversion_rules",
    "objectdefaults",
    "global_parameters",
    "objectname",
    "subelement",
    "beam",
]

disallowed_changes = [
    "allowedkeywords",
    "conversion_rules",
    "objectdefaults",
    "global_parameters",
    "beam",
    "field_definition",
    "wakefield_definition",
    "generator_keywords",
    "allowedKeyWords",
    "allowed_key_words",
    "executables",
]


supported_codes = list(framework_lattices.LATTICE_CLASSES)

class Framework(DeprecatedMethodAliases, BaseModel):
    """
    The main class for tracking a particle distribution through a lattice.

    Settings files of one or more `LAURA <https://github.com/astec-stfc/laura/>`_ YAML files
    become :class:`~simba.framework_objects.FrameworkLattice` objects of
    :class:`~laura.models.element.Element` objects. Each lattice is tracked by its code in turn;
    output beams are converted to OpenPMD HDF5, and Twiss and beam summaries are written afterwards.
    """
    _DEPRECATED_METHOD_ALIASES = {
        "_addLists": "_add_lists",
        "add_Generator": "add_generator",
        "change_Lattice_Code": "change_lattice_code",
        "commandObjects": "command_objects",
        "elementObjects": "element_objects",
        "fileSettings": "file_settings",
        "generatorSettings": "generator_settings",
        "getElement": "get_element",
        "getElementType": "get_element_type",
        "getSValues": "get_s_values",
        "getSValuesElements": "get_s_values_elements",
        "getZValuesElements": "get_z_values_elements",
        "globalSettings": "global_settings",
        "groupObjects": "group_objects",
        "latticeObjects": "lattice_objects",
        "loadElementErrors": "load_element_errors",
        "loadParametersFile": "load_parameters_file",
        "loadSettings": "load_settings",
        "load_Elements_File": "load_elements_file",
        "modifyElement": "modify_element",
        "modifyElementType": "modify_element_type",
        "modifyElements": "modify_elements",
        "modifyLattice": "modify_lattice",
        "modifyLattices": "modify_lattices",
        "offsetElements": "offset_elements",
        "original_elementObjects": "original_element_objects",
        "postProcess": "post_process",
        "pushRunSettings": "push_run_settings",
        "read_Lattice": "read_lattice",
        "runSetup": "run_setup",
        "saveParametersFile": "save_parameters_file",
        "setElementScan": "set_element_scan",
        "setElementType": "set_element_type",
        "setMasterLatticeLocation": "set_master_lattice_location",
        "setNRuns": "set_n_runs",
        "setSeedValue": "set_seed_value",
        "setSimCodesLocation": "set_sim_codes_location",
        "setSubDirectory": "set_sub_directory",
        "settingsFilename": "settings_filename",
        "setupGeneratorDefaults": "setup_generator_defaults",
        "setupLAURA": "setup_laura",
        "updateGlobalParameters": "update_global_parameters",
    }

    model_config = ConfigDict(
        extra="allow",
        arbitrary_types_allowed=True,
        validate_assignment=True,
    )

    directory: str
    """Directory for simulation files."""

    master_lattice: str | None = None
    """Location of the master lattice files; found automatically if the package is installed."""

    simcodes: str | None = None
    """Location of the simulation codes; else ``$SIMCODES``, else found automatically if the package is installed."""

    overwrite: bool | None = None
    """Whether existing files are overwritten. #TODO deprecated?"""

    runname: str = "CLARA_240"
    """Name of the run. #TODO deprecated?"""

    clean: bool = False
    """Remove all files already in :attr:`directory`."""

    verbose: bool = True
    """Print status updates during tracking."""

    sddsindex: int = 0
    """Index for SDDS files."""

    delete_output_files: bool = False
    """Delete code output files after tracking."""

    conversion_workers: int = 1
    """Forked processes for converting screen outputs to openPMD; 1 converts them one by one.
    More than 1 is faster for many large beams, but forks a process that may hold native threads."""

    end_beams_only: bool = False
    """Write output beams only at the end of each line, not at its screens and markers.
    Native output files are still written."""

    _global_keys: ClassVar[Dict[str, str]] = {
        "delete_output_files": "delete_tracking_files",
        "conversion_workers": "conversion_workers",
        "end_beams_only": "end_beams_only",
    }
    """Fields copied into :attr:`global_parameters`, kept in step when set later."""

    global_parameters: Dict = {}
    """Global parameters shared with all lattices and elements."""

    element_objects: Dict = {}
    """All :class:`~laura.models.element.Element` objects, by name."""

    lattice_objects: Dict = {}
    """All :class:`~simba.framework_objects.FrameworkLattice` objects, by name."""

    command_objects: Dict = {}
    """All :class:`~simba.framework_objects.FrameworkCommand` objects."""

    group_objects: Dict = {}
    """All :class:`~simba.framework_objects.FrameworkGroup` objects, by name."""

    file_settings: Dict = {}
    """File settings."""

    global_settings: Dict = {}
    """Global settings."""

    generator_settings: Dict = {}
    """Generator settings."""

    _original_elements: Dict | bytes = PrivateAttr(default_factory=dict)
    """Backing store for :attr:`original_elementObjects`; pickled until first read."""

    progress: int | float = 0
    """Current progress of tracking."""

    tracking: bool = False
    """Whether the Framework is tracking."""

    generator: FrameworkGenerator | None = None
    """The :class:`~simba.codes.generators.generators.FrameworkGenerator`."""

    settings: FrameworkSettings | None = None
    """Settings for the lattice."""

    settings_filename: str | None = None
    """Lattice settings filename."""

    machine: LAURA = None
    """LAURA model of the lattice."""

    generator_defaults: str | None = None
    """Defaults file for the :class:`~simba.codes.generators.generators.FrameworkGenerator`."""

    generator_keywords: Dict = {}
    """Generator keywords loaded from :attr:`generator_defaults` in ``master_lattice``/Generators."""

    username: str = ""
    """Username for remote execution."""

    password: str = Field("", repr=False)
    """Password for remote execution."""

    eager_mode: bool = False
    """Bypass lazy loading for LAURA."""

    container_runtime: Literal["docker", "apptainer", "auto"] | None = None
    """Container runtime for the codes; if None, executables are looked for locally; ``auto`` runs each code locally
    if it is found and otherwise in the container (Docker, else Apptainer)."""

    fetch_codes: bool = False
    """With :attr:`container_runtime`, download ASTRA and CSRTrack from DESY into the SimCodes directory the first time a
    run needs them and they are not there (the image cannot carry them). Setting it accepts DESY's terms for them:
    free of charge for non-commercial and non-military use only, and not to be passed on to third parties."""

    executables: exes.Executables | None = None
    """Commands for running the simulation codes."""

    executables_ready: bool = False
    """Whether :attr:`executables` are ready."""

    def model_post_init(self, __context):
        ignored = sorted(set(self.model_extra or {}) - {"layout", "section", "element_list"})
        if ignored:
            warn(f"Framework ignores unknown keywords {ignored}")
        gptlicense = os.environ.get("GPTLICENSE", "")
        astra_use_wsl = os.environ.get("WSL_ASTRA", 1)
        self.global_parameters = {
            "beam": rbf.Beam(sddsindex=self.sddsindex),
            "GPTLICENSE": gptlicense,
            "delete_tracking_files": self.delete_output_files,
            "conversion_workers": self.conversion_workers,
            "end_beams_only": self.end_beams_only,
            "astra_use_wsl": astra_use_wsl,
            "master_lattice": self.master_lattice,
            "container_runtime": self.container_runtime,
            "fetch_codes": self.fetch_codes,
            "tangents": {},
            "resume_tangents": {},
        }
        self.set_sub_directory(self.directory)
        self.set_master_lattice_location(self.master_lattice)
        self.set_sim_codes_location(self.simcodes)
        if self.fetch_codes and self.global_parameters["simcodes_location"] is None:
            self.set_sim_codes_location(FETCHED_SIMCODES)  # where the downloads go, as `simba-codes fetch` puts them
        self.setup_generator_defaults(self.generator_defaults)

        self.executables = self.prepare_executables(location=self.container_runtime)
        if self.verbose and not any(route != "not found" for _, route, _ in self.executables.routes()):
            warn("None of the external codes is found, in "
                 "`simcodes`, $SIMCODES or on PATH, and `container_runtime` is not set; Python-based codes "
                 "still work. `simba-codes check` shows where each code is looked for, and `simba-codes fetch` downloads ASTRA and CSRTrack.")

        # object encoding settings for simulations with multiple runs
        self.run_setup = RunSetup()

    def __repr__(self) -> repr:
        return repr(
            {
                "master_lattice": self.global_parameters[
                    "master_lattice"
                ],
                "subdirectory": self.subdirectory,
                "settingsFilename": self.settings_filename,
            }
        )

    def setup_laura(self) -> None:
        """Set up the LAURA :attr:`machine`."""
        self.machine = LAURA(layout=self.layout, section=self.section, element_list=self.element_list, eager_mode=self.eager_mode)

    def prepare_executables(
            self,
            location: str=None,
            ncpu: int = 1,
    ):
        executables = exes.Executables(self.global_parameters)
        executables.define_astra_command(
            override_location=location,
            ncpu=ncpu,
        )
        executables.define_elegant_command(
            override_location=location,
            ncpu=ncpu,
        )
        executables.define_csrtrack_command(
            override_location=location,
            ncpu=ncpu,
        )
        executables.define_gpt_command(
            override_location=location,
            ncpu=ncpu,
        )
        executables.define_genesis_command(
            override_location=location,
            ncpu=ncpu,
        )
        executables.define_opal_command(
            override_location=location,
            ncpu=ncpu,
        )
        executables.define_tao_command(
            override_location=location,
            ncpu=ncpu,
        )
        executables.define_bdsim_command(
            override_location=location,
            ncpu=ncpu,
        )
        executables.define_ptarmigan_command(override_location=location)
        executables.define_astra_generator_command(override_location=location)
        self.executables_ready = True
        return executables

    def clear(self) -> None:
        """Clear :attr:`elementObjects`, :attr:`latticeObjects`, :attr:`commandObjects` and :attr:`groupObjects`."""
        self.element_objects = {}
        self.lattice_objects = {}
        self.command_objects = {}
        self.group_objects = {}

    def change_subdirectory(self, *args, **kwargs) -> None:
        """Alias of :meth:`setSubDirectory`."""
        self.set_sub_directory(*args, **kwargs)

    def set_sub_directory(self, direc: str) -> None:
        """
        Set the directory (and ``master_subdir``) for lattice and beam files, emptying it if :attr:`clean`.

        Parameters
        ----------
        direc: str
            Output directory; created if missing.
        """
        self.subdirectory = os.path.abspath(direc)
        self.global_parameters["master_subdir"] = self.subdirectory
        if not os.path.exists(self.subdirectory):
            os.makedirs(self.subdirectory, exist_ok=True)
        else:
            if self.clean is True:
                clean_directory(self.subdirectory)
        if self.overwrite is None:
            self.overwrite = True
        self.update_global_parameters()

    def __setattr__(self, name, value):
        name = self._renamed(name)
        super().__setattr__(name, value)
        if name in self._global_keys:
            self.global_parameters[self._global_keys[name]] = getattr(self, name)
            self.update_global_parameters()

    def update_global_parameters(self):
        for object_lists in [self.lattice_objects, self.group_objects]:
            for obj in object_lists.values():
                obj.global_parameters = self.global_parameters
                obj.global_settings = self.global_settings

    def _resolve_package_location(
            self,
            explicit: str | None,
            cached: str | None,
            candidates: list[str],
            label: str,
            kwarg_name: str,
    ) -> str | None:
        """
        Resolve a package directory: ``explicit``, else ``cached``, else the first existing ``candidates`` entry.

        Parameters
        ----------
        explicit: str, optional
            Path given by the caller; used as-is.
        cached: str, optional
            Location from an earlier ``Framework`` or an installed package.
        candidates: list[str]
            Paths relative to this file, in priority order.
        label: str
            Package name for verbose messages.
        kwarg_name: str
            Keyword argument to suggest if nothing is found.

        Returns
        -------
        str or None
            Absolute location ending in a slash, or None if not found.
        """
        if explicit is not None:
            return os.path.join(os.path.abspath(explicit), "./")
        if cached is not None:
            resolved = cached.replace("\\", "/")
            if self.verbose:
                print(f"Found {label} Package =", resolved)
            return resolved
        here = os.path.dirname(os.path.abspath(__file__))
        for candidate in candidates:
            path = os.path.abspath(os.path.join(here, candidate)) + "/"
            if os.path.isdir(path):
                resolved = path.replace("\\", "/")
                if self.verbose:
                    print(f"Found {label} Directory at '{candidate}' =", resolved)
                return resolved
        if self.verbose:
            print(f"{label} not available - specify using {kwarg_name}=<location>")
        return None

    def set_master_lattice_location(self, master_lattice: str | None = None) -> None:
        """
        Set the MasterLattice location, as ``master_lattice`` in :attr:`global_parameters`.

        Parameters
        ----------
        master_lattice: str
            Path to the MasterLattice folder.
        """
        global MasterLatticeLocation
        location = self._resolve_package_location(
            master_lattice,
            MasterLatticeLocation,
            ["../../MasterLattice/MasterLattice", "../MasterLattice/MasterLattice", "../MasterLattice"],
            "MasterLattice",
            "master_lattice",
        )
        self.global_parameters["master_lattice"] = "." if location is None else location
        MasterLatticeLocation = self.global_parameters["master_lattice"]
        self.update_global_parameters()

    def set_sim_codes_location(self, simcodes: str | None = None) -> None:
        """
        Set the :ref:`SimCodes` location, as ``simcodes_location`` in :attr:`global_parameters`.

        Parameters
        ----------
        simcodes: str
            Path to the SimCodes folder.
        """
        global SimCodesLocation
        self.global_parameters["simcodes_location"] = self._resolve_package_location(
            simcodes if simcodes is not None else os.environ.get("SIMCODES") or None,
            SimCodesLocation,
            ["../../SimCodes/SimCodes", "../SimCodes/SimCodes", "../SimCodes", FETCHED_SIMCODES],
            "SimCodes",
            "simcodes",
        )
        SimCodesLocation = self.global_parameters["simcodes_location"]
        self.update_global_parameters()

    def setup_generator_defaults(self, generator_defaults: str | None):
        with open(os.path.dirname(os.path.abspath(__file__)) + "/codes/generators/keywords.yaml") as infile:
            self.generator_keywords = {"keywords": yaml.safe_load(infile)}

        if not generator_defaults:
            return self.generator_keywords
        if os.path.isfile(self.global_parameters["master_lattice"] + f"Generators/{generator_defaults}"):
            defaults = self.global_parameters["master_lattice"] + f"Generators/{generator_defaults}"
        elif os.path.isfile(generator_defaults):
            defaults = generator_defaults
        else:
            raise FileNotFoundError(f"Could not find generator file {generator_defaults}")
        with open(defaults) as infile:
            fi = yaml.safe_load(infile)
            defaults = fi["defaults"]
            self.generator_keywords.update({"defaults": defaults})
            for k, v in fi.items():
                if k != "defaults":
                    self.generator_keywords.update({k: defaults | (v or {})})

    def load_settings(
        self,
        filename: str | None = None,
        settings: FrameworkSettings | None = None,
    ) -> None:
        """
        Load lattice settings (lines, their settings, YAML files and global parameters).

        Parameters
        ----------
        filename: str or None
            Settings (.def) file, looked for as given, then in the subdirectory, then in the master lattice.
        settings: FrameworkSettings or None
            Settings to use if no ``filename`` is given.
        """
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            self._load_settings(filename, settings)
        finally:
            if gc_was_enabled:
                gc.enable()

    def _load_settings(
        self, filename: str | None, settings: FrameworkSettings | None
    ) -> None:
        """Body of :meth:`loadSettings`, run with GC off."""
        if isinstance(filename, str):
            self.settings_filename = filename
            self.settings = FrameworkSettings()
            if os.path.isfile(filename):
                self.settings.load_settings(filename)
            elif os.path.isfile(os.path.join(self.subdirectory, filename)):
                self.settings.load_settings(os.path.join(self.subdirectory, filename))
            elif os.path.isfile(os.path.join(self.global_parameters["master_lattice"], filename)):
                self.settings.load_settings(
                    os.path.join(self.global_parameters["master_lattice"], filename)
                )
            else:
                raise FileNotFoundError(f"Could not find settings file with name {filename}")
        elif isinstance(settings, FrameworkSettings):
            self.settings_filename = settings.settings_filename
            self.settings = settings
        else:
            raise ValueError("Could not instantiate lattice settings")

        self.global_settings = self.settings["global"]
        if "generator" in self.settings and len(self.settings["generator"]) > 0:
            self.generator_settings = self.settings["generator"]
            self.add_generator(**self.generator_settings)
        self.file_settings = self.settings.get("files", {})
        groups = (
            self.settings["groups"]
            if "groups" in self.settings and self.settings["groups"] is not None
            else {}
        )
        changes = (
            self.settings["changes"]
            if "changes" in self.settings and self.settings["changes"] is not None
            else {}
        )
        if self.settings.layout:
            self.machine = LAURA(
                layout=self.settings["layout"],
                section=self.settings["section"],
                functional_definitions=self.settings["functional_definitions"],
                resolve_functional=self.settings["resolve_functional"],
                element_list=self.settings["element_list"],
                master_lattice=self.global_parameters["master_lattice"],
                exclude_keys=["controls", "electrical", "manufacturer", "reference"],
                eager_mode=self.eager_mode,
            )

            if self.settings.get("default_layout"):
                path = self.settings["default_layout"]
                if path not in self.machine.lattices:
                    raise ValueError(
                        f"default_layout {path!r} is not a layout in "
                        f"{self.settings['layout']}; layouts are {list(self.machine.lattices)}"
                    )
                self.machine.default_path = path

            for k in list(self.machine.elements.keys()):
                _ = self.machine.elements[k]

            self.element_objects = dict(self.machine.elements)

            for name, group in list(groups.items()):
                if "type" in group:
                    group_object = framework_elements.GROUP_CLASSES[group["type"]](
                        name, self, global_parameters=self.global_parameters, **group
                    )
                    self.group_objects[name] = group_object

            for name, lattice in list(self.file_settings.items()):
                self.read_lattice(name, lattice)

            self.apply_changes(changes)
            snapshot = {**self.element_objects, "generator": self.generator}
            try:
                self._original_elements = pickle.dumps(
                    snapshot, protocol=pickle.HIGHEST_PROTOCOL
                )
            except (pickle.PicklingError, TypeError, AttributeError):
                self._original_elements = deepcopy(snapshot)
            self.update_global_parameters()

    @property
    def original_element_objects(self) -> Dict:
        """All :class:`~laura.models.element.Element` objects as loaded, before changes."""
        if isinstance(self._original_elements, bytes):
            self._original_elements = pickle.loads(self._original_elements)
        return self._original_elements

    @original_element_objects.setter
    def original_element_objects(self, value: Dict) -> None:
        self._original_elements = value

    def save_settings(
        self,
        filename: str | None = None,
        directory: str = ".",
        elements: dict | None = None,
        lattice_files: dict | None = None,
    ) -> None:
        """
        Save lattice settings to a file.

        Parameters
        ----------
        filename: str or None
            Defaults to ``settings.def``.
        directory: str
            Output directory.
        elements: dict or None
            Replaces the ``elements`` entry of the saved settings.
        lattice_files: dict or None
            Replaces the ``layout``, ``section`` and ``element_list`` entries
            it gives, as returned by :meth:`save_lattice`.
        """
        if filename is None:
            filename = "settings.def"
        settings = self.settings.copy()
        if elements is not None:
            settings["elements"] = elements
        settings.update(lattice_files or {})
        settings = convert_numpy_types(settings)
        with open(os.path.join(directory, filename), "w") as yaml_file:
            yaml.default_flow_style = True
            yaml.dump(settings, yaml_file, sort_keys=False, Dumper=NumpySafeDumper)

    def read_lattice(self, name: str, lattice: dict) -> None:
        """
        Create a ``<code>Lattice`` (see :class:`~simba.framework_objects.FrameworkLattice`) in :attr:`latticeObjects`.

        Parameters
        ----------
        name: str
            Name of the lattice line.
        lattice: dict
            Settings for the lattice line.
        """
        remote = lattice.get("remote")
        password = remote.pop("password", None) if isinstance(remote, dict) else None
        if "code" not in lattice:
            raise KeyError(f"code must be provided for {lattice}")
        code = lattice["code"]
        if code.lower() not in supported_codes:
            raise NotImplementedError(f"code {code} is not supported")
        self.lattice_objects[name] = framework_lattices.LATTICE_CLASSES[code.lower()](
            name=name,
            objectname=name,
            objecttype=code.lower() + "Lattice",
            file_block=lattice,
            element_objects=self.element_objects,
            group_objects=self.group_objects,
            run_settings=self.run_setup,
            settings=self.settings,
            executables=self.executables,
            global_parameters=self.global_parameters,
            machine=self.machine,
            global_settings=self.global_settings,
            verbose=self.verbose,
        )
        if remote is not None:
            self.setup_remote_execution(
                lattice=name,
                code=code.lower(),
                password=password,
                **remote,
            )

    def detect_changes(
        self,
        elementtype: str | None = None,
        elements: list | None = None,
    ) -> dict:
        """
        Detect changes from the lattice as loaded.

        Parameters
        ----------
        elementtype: str or None
            Element type to check; all if None.
        elements: list or None
            Elements to check; all if None.

        Returns
        -------
        dict
            Changed parameters, by element name.
        """
        changedict = {}
        if elementtype is not None:
            changeelements = self.get_element_type(elementtype, "name")
        elif elements is not None:
            changeelements = elements
        else:
            changeelements = ["generator"] + list(self.element_objects.keys())
        if (
            len(changeelements) > 0
            and isinstance(changeelements[0], (list, tuple, dict))
            and len(changeelements[0]) > 1
        ):
            for ek in changeelements:
                new = None
                e, k = ek[:2]
                if e in self.element_objects:
                    new = self.element_objects[e]
                elif e in self.group_objects:
                    new = self.group_objects[e]
                if new is not None:
                    if e not in changedict:
                        changedict[e] = {}
                    changedict[e][k] = {
                        "new": convert_numpy_types(getattr(new, k)),
                        "old": convert_numpy_types(
                            getattr(self.original_element_objects[e], k)
                        ),
                    }
        else:
            for e in changeelements:
                element = None
                if e in self.element_objects:
                    element = self.element_objects[e]
                elif e == "generator":
                    element = self.generator
                    e = "generator"
                if isinstance(element, PhysicalBaseElement):
                    orig = self.original_element_objects[e]
                    pairs = [(orig, element)]

                    changes = compare_multiple_models(pairs)
                    if changes[element.name]:
                        changedict.update(**changes)
                elif isinstance(element, FrameworkGenerator):
                    cond = False
                    new = element
                    orig = self.original_element_objects[e]
                    kval = [k for k in new.model_dump() if k not in disallowed_changes]
                    new_model_fields = {
                        k: v
                        for k, v in new.model_dump().items()
                        if k not in disallowed_changes
                    }
                    orig_model_fields = {
                        k: v
                        for k, v in orig.model_dump().items()
                        if k not in disallowed_changes
                    }
                    for k in kval:
                        if k not in orig_model_fields or new_model_fields[k] != orig_model_fields[k]:
                            cond = True
                    if cond:
                        orig = self.original_element_objects[e]
                        new = element
                        changedict[e] = {
                            k: convert_numpy_types(getattr(new, k))
                            for k in kval
                            if k not in orig_model_fields
                               or new_model_fields[k] != orig_model_fields[k]
                        }
        return changedict

    def save_changes_file(
        self,
        filename: str | None = None,
        typ: str | None = None,
        elements: dict | None = None,
        dictionary: bool = False,
    ) -> dict | None:
        """
        Save, or return, the changes from the lattice as loaded; see :meth:`detect_changes`.

        Parameters
        ----------
        filename: str or None
            Defaults to ``<settings file stem>_changes.yaml``.
        typ: str or None
            Element type to check; all if None.
        elements: dict or None
            Elements to check; all if None.
        dictionary: bool
            Return the changes instead of saving them.

        Returns
        -------
        dict or None
            The changes if ``dictionary``, otherwise None.
        """
        changedict = self.detect_changes(elementtype=typ, elements=elements)
        if dictionary:
            return changedict
        if filename is None:
            if self.settings_filename is not None:
                pre, ext = os.path.splitext(os.path.basename(self.settings_filename))
                filename = pre + "_changes.yaml"
            else:
                raise ValueError("settingsFilename not set; cannot determine changes filename")
        with open(filename, "w") as yaml_file:
            yaml.default_flow_style = True
            yaml.dump(changedict, yaml_file, Dumper=NumpySafeDumper)

    def save_lattice(
        self,
        lattice: str | None = None,
        filename: str | None = None,
        directory: str = ".",
    ) -> dict | None:
        """
        Export the machine, or one lattice line's elements, to LAURA YAML.

        Parameters
        ----------
        lattice: str or None
            Lattice line to export; if None, the whole machine, written to
            ``<directory>/<stem>/`` as ``summary.yaml`` plus ``_sections.yaml``,
            ``_layouts.yaml`` and, if the machine has any,
            ``_functional_definitions.yaml``.
        filename: str or None
            Its stem names the output, with ``_<lattice>_lattice`` appended for a line;
            defaults to the settings filename.
        directory: str
            Output directory.

        Returns
        -------
        dict or None
            For the whole machine, the absolute paths written, as the ``layout``,
            ``section``, ``element_list`` and ``functional_definitions`` settings
            that load it back.
        """
        if filename is None:
            if self.settings_filename is not None:
                pre, ext = os.path.splitext(os.path.basename(self.settings_filename))
            else:
                raise ValueError("settingsFilename not set; cannot determine lattice filename")
        else:
            pre, ext = os.path.splitext(os.path.basename(filename))
        if lattice is None:
            path = os.path.abspath(os.path.join(directory, pre))
            export_machine_combined_file(path, self.machine)
            written = {
                "layout": os.path.join(path, "_layouts.yaml"),
                "section": os.path.join(path, "_sections.yaml"),
                "element_list": os.path.join(path, "summary.yaml"),
                "functional_definitions": os.path.join(path, "_functional_definitions.yaml"),
            }
            return {key: p for key, p in written.items() if os.path.isfile(p)}
        else:
            if self.lattice_objects[lattice].elements is None:
                warn(f"No elements found in {lattice} to save")
                return
            filename = pre + "_" + lattice + "_lattice"
            export_elements(
                os.path.join(directory, filename),
                list(self.lattice_objects[lattice].section.element_objects.values()),
            )

    def load_changes_file(
        self,
        filename: str | tuple | list | None = None,
        apply: bool = True,
        verbose: bool = False,
    ) -> dict | list | None:
        """
        Load a changes file and, by default, apply it; see :meth:`apply_changes`.

        Parameters
        ----------
        filename: str or list or tuple or None
            Changes file(s); defaults to ``<settings file stem>_changes.yaml``.
        apply: bool
            Apply the changes.
        verbose: bool
            Print the changes applied.

        Returns
        -------
        dict or list or None
            None if applied, otherwise the changes; a list of results for a list of files.
        """
        if isinstance(filename, (tuple, list)):
            return [self.load_changes_file(c, apply, verbose) for c in filename]
        else:
            if filename is None:
                pre, ext = os.path.splitext(os.path.basename(self.settings_filename))
                filename = pre + "_changes.yaml"
            with open(filename) as infile:
                changes = dict(yaml.safe_load(infile))
            if apply:
                self.apply_changes(changes, verbose=verbose)
                return None
            return changes

    def apply_changes(self, changes: dict, verbose: bool = False) -> None:
        """
        Apply changes to the current lattice.

        Parameters
        ----------
        changes: dict
            Parameters and values to change, by element or group name.
        verbose: bool
            Print each change.
        """
        unknown = [
            e for e in changes
            if e not in self.element_objects and e not in self.group_objects and e != "generator"
        ]
        if unknown:
            raise ValueError(f"No element or group called {unknown}; nothing was changed")
        for e, d in list(changes.items()):
            if e in self.element_objects or e == "generator":
                flat = flatten_changes_dict(d)
                for param in flat:
                    if is_computed_field(self.element_objects.get(e), param[0]):
                        continue
                    try:
                        self.modify_element(e, param[0], param[1])
                    except AttributeError as ex:
                        raise AttributeError(f"Cannot set {e} [{param[0]}] = {param[1]}: {ex}") from ex
                    if verbose:
                        print("modifying ", e, "[", param[0], "]", " = ", param[1])
            if e in self.group_objects:
                for k, v in list(d.items()):
                    self.group_objects[e].change_parameter(k, v)
                    if verbose:
                        print("modifying ", e, "[", k, "]", " = ", v)

    def check_lattice(self, decimals: int = 4) -> bool:
        """
        Check the lattice for positioning errors, printing any found.

        Parameters
        ----------
        decimals: int
            Tolerance, as ``10 ** -decimals``.

        Returns
        -------
        bool
            True if no errors are detected.
        """
        noerror = True
        for elem in self.element_objects.values():
            if not isinstance(elem, PhysicalBaseElement):
                continue
            physical = elem.physical
            middle = np.array(physical.middle.array)
            end = np.array(physical.end.array)
            angle = physical._physical_angle

            cend = middle + physical.offset_from_middle("end")
            diff = cend - end
            if not np.allclose(diff, 0, atol=10 ** (-decimals)):
                noerror = False
                print(f"check_lattice error: {elem.name}")
                print(f"  Middle: {middle}")
                print(f"  Calculated end: {cend}")
                print(f"  Actual end: {end}")
                print(f"  Difference: {diff}")
                print(f"  Physical angle: {angle}")
                print(
                    f"  Global rotation: [{physical.global_rotation.phi}, {physical.global_rotation.psi}, {physical.global_rotation.theta}]")

            magnet_angle = physical.magnet_angle
            if magnet_angle is not None and not np.isclose(
                    abs(angle), abs(magnet_angle), atol=10 ** (-decimals)):
                noerror = False
                print(f"check_lattice error: {elem.name}")
                print(f"  Layout angle: {angle}")
                print(f"  Magnet angle: {magnet_angle}")

        return noerror

    def change_lattice_code(
            self,
            latticename: str,
            code: str,
            exclude: str | list | tuple | None = None,
            nowarn: bool = False,
    ) -> None:
        """
        Change the tracking code for a lattice line.

        Parameters
        ----------
        latticename: str
            Line in :attr:`latticeObjects`, a list of them, or ``All``.
        code: str
            Simulation code.
        exclude: str or list or tuple, optional
            Lines to leave unchanged.
        nowarn: bool
            Suppress the warning that remote execution is reset.
        """
        if latticename == "All":
            [self.change_lattice_code(lo, code, exclude, nowarn) for lo in self.lattice_objects]
        elif isinstance(latticename, (tuple, list)):
            [self.change_lattice_code(ln, code, exclude, nowarn) for ln in latticename]
        else:
            if latticename != "generator" and not (
                latticename == exclude
                or (isinstance(exclude, (list, tuple)) and latticename in exclude)
            ):
                if code.lower() not in supported_codes:
                    raise NotImplementedError(f"code {code} is not supported")
                current_lattice = self.lattice_objects[latticename]
                if current_lattice.remote_setup and not nowarn:
                    warn(f"Resetting lattice {latticename} to local tracking;"
                         f"call setup_remote_execution to run remotely")
                current_lattice.file_block["code"] = code.lower()
                if latticename in (self.settings.get("files") or {}):
                    self.settings["files"][latticename]["code"] = code.lower()
                self.lattice_objects[latticename] = framework_lattices.LATTICE_CLASSES[code.lower()](
                    name=current_lattice.objectname,
                    file_block=current_lattice.file_block,
                    element_objects=self.element_objects,
                    group_objects=self.group_objects,
                    run_settings=self.run_setup,
                    settings=self.settings,
                    executables=self.executables,
                    global_parameters=self.global_parameters,
                    machine=self.machine,
                    global_settings=self.global_settings,
                    verbose=self.verbose,
                )

    def get_element(
        self,
        element: str,
        param: str | None = None,
    ) -> dict | Any | PhysicalBaseElement:
        """
        Get an element, or one of its parameters.

        Parameters
        ----------
        element: str
            Element name.
        param: str or None
            Parameter to get; if None, the whole element.

        Returns
        -------
        dict or Any or :class:`~laura.models.element.Element`
            The parameter, or the element (also if it lacks ``param``), or ``{}`` if there is no such element.
        """
        try:
            found = self.__getitem__(element) is not None
        except KeyError:
            found = False
        if found:
            if param is not None:
                param = param.lower()
                try:
                    return getattr(self.__getitem__(element), param)
                except AttributeError:
                    warn(f"WARNING: Element {element} does not have parameter {param}; returning full element")
                    return self.__getitem__(element)
            else:
                return self.__getitem__(element)
        else:
            warn(f"WARNING: Element {element} does not exist")
            return {}

    def get_element_type(
        self,
        typ: str | list | tuple,
        param: str | list | tuple | None = None,
    ) -> dict | list | Any:
        """
        Get all elements of a hardware type, or one parameter of each.

        Parameters
        ----------
        typ: list or str or tuple
            Type, or types.
        param: str or list or tuple or None
            Parameter(s) to get; if None, each element as a dict with its ``name``.

        Returns
        -------
        dict or list or Any
            A list per type; for several ``param``, a zip of their lists.
        """
        if isinstance(typ, (list, tuple)):
            return [self.get_element_type(t, param=param) for t in typ]
        if isinstance(param, (list, tuple)):
            return zip(*[self.get_element_type(typ, param=p) for p in param])
        return [
            (
                {"name": element, **self.element_objects[element].model_dump()}
                if param is None
                else getattr(self.element_objects[element], param)
            )
            for element in list(self.element_objects.keys())
            if isinstance(self.element_objects[element], PhysicalBaseElement) and self.element_objects[element].hardware_type.lower() == typ.lower()
        ]

    def set_element_type(
        self,
        typ: str,
        setting: str,
        values: Any,
    ) -> None:
        """
        Set a parameter on every element of a hardware type.

        Parameters
        ----------
        typ: str
            Hardware type.
        setting: str
            Parameter to set.
        values: Any
            One value per element.

        Raises
        ------
        ValueError
            If ``values`` and the elements differ in number.
        """
        elems = self.get_element_type(typ)
        if len(elems) == len(values):
            for e, v in zip(elems, values):
                setattr(self[e["name"]], setting, v)
                if self[e["name"]].hardware_type.lower() == "dipole" and setting == "angle":
                    self[e["name"]].magnetic.multipoles.K0L.normal = v

        else:
            raise ValueError

    def _default_layout(self):
        """This machine's default beam path, or ``None`` if it has no machine."""
        machine = getattr(self, "machine", None)
        if machine is None:
            return None
        return machine.lattices.get(machine.default_path)

    def _warn_if_shared_across_passes(self, element_name: str) -> None:
        """Warn when a change reaches every pass through one device; per-pass values go in layout ``overrides``."""
        layout = self._default_layout()
        if layout is None or not getattr(layout, "is_multipass", False):
            return
        passes = [
            name
            for name in layout.elements
            if split_occurrence(name)[0] == element_name
        ]
        if len(passes) > 1:
            warn(
                f"'{element_name}' is entered {len(passes)} times by beam path "
                f"'{layout.name}' ({', '.join(passes)}) and is one device, so "
                "this change applies to every pass. Use a per-pass "
                "'overrides' entry in the layout if you meant only one."
            )

    @deprecated_kwargs(elementName="element_name")
    def modify_element(
        self,
        element_name: str,
        parameter: str | list | dict,
        value: Any = None,
    ) -> None:
        """
        Modify an element (or group) parameter.

        Parameters
        ----------
        elementName: str
            Element name.
        parameter: list or str or dict
            Parameter(s); a dict maps parameters to values when ``value`` is None.
        value: Any
            Value(s) to set.
        """
        if isinstance(parameter, dict) and value is None:
            for p, v in parameter.items():
                self.modify_element(element_name, p, v)
        elif isinstance(parameter, list) and isinstance(value, list):
            if len(parameter) != len(value):
                warn("parameter and value must be of the same length")
            for p, v in zip(parameter, value):
                self.modify_element(element_name, p, v)
        elif element_name in self.group_objects:
            self.group_objects[element_name].change_parameter(parameter, value)
        elif element_name in self.element_objects:
            self._warn_if_shared_across_passes(element_name)
            if "." in parameter:
                obj = self.element_objects[element_name]
                set_deep_attr(obj, parameter, value)
            else:
                setattr(self.element_objects[element_name], parameter, value)
        elif element_name == "generator":
            setattr(self.generator, parameter, value)
        else:
            warn("incorrect parameters passed to modifyElement")

    @deprecated_kwargs(elementNames="element_names")
    def modify_elements(
        self,
        element_names: str | list,
        parameter: str | list | dict,
        value: Any = None,
    ) -> None:
        """
        Modify parameters on several elements; see :meth:`modifyElement`.

        Parameters
        ----------
        elementNames: str or list
            Element name(s), or ``all``.
        parameter: list or str or dict
            Parameter(s) to modify.
        value: Any
            Value(s) to set.
        """
        if isinstance(element_names, str):
            if element_names.lower() == "all":
                element_names = self.element_objects.keys()
            else:
                element_names = [element_names]
        for elem in element_names:
            self.modify_element(elem, parameter, value)

    @deprecated_kwargs(elementType="element_type")
    def modify_element_type(
        self,
        element_type: str,
        parameter: str,
        value: Any,
    ) -> None:
        """
        Set one value on every element of a hardware type.

        Parameters
        ----------
        elementType: str
            Hardware type.
        parameter: str
            Parameter to modify.
        value: Any
            Value to set.
        """
        elems = self.get_element_type(element_type)
        for element_name in [e["name"] for e in elems]:
            self.modify_element(element_name, parameter, value)

    @deprecated_kwargs(latticeName="lattice_name")
    def modify_lattice(
        self,
        lattice_name: str,
        parameter: str | list | dict,
        value: Any = None,
    ) -> None:
        """
        Modify a lattice line's attributes.

        Parameters
        ----------
        latticeName: str
            Lattice name.
        parameter: str or list or dict
            Parameter(s); a dict maps parameters to values when ``value`` is None.
        value: Any
            Value(s) to set.
        """
        if isinstance(parameter, dict) and value is None:
            for p, v in parameter.items():
                self.modify_lattice(lattice_name, p, v)
        elif isinstance(parameter, list) and isinstance(value, list):
            for p, v in zip(parameter, value):
                self.modify_lattice(lattice_name, p, v)
        elif lattice_name in self.lattice_objects:
            setattr(self.lattice_objects[lattice_name], parameter, value)

    @deprecated_kwargs(latticeNames="lattice_names")
    def modify_lattices(
        self,
        lattice_names: str | list,
        parameter: str | list | dict,
        value: Any = None,
    ) -> None:
        """
        Modify several lattice lines; see :meth:`modifyLattice`.

        Parameters
        ----------
        latticeNames: str or list
            Lattice name(s), or ``all``.
        parameter: str or list or dict
            Parameter(s) to modify.
        value: Any
            Value(s) to set.
        """
        if isinstance(lattice_names, str):
            if lattice_names.lower() == "all":
                lattice_names = self.lattice_objects.keys()
            else:
                lattice_names = [lattice_names]
        for latt in lattice_names:
            self.modify_lattice(latt, parameter, value)

    def add_generator(
        self,
        default: str | None = None,
        **kwargs,
    ) -> None:
        """
        Set :attr:`generator` (and ``latticeObjects["generator"]``) from keyword arguments.

        Parameters
        ----------
        default: str or None
            Key in :attr:`generator_keywords` whose defaults override ``kwargs``.
        """
        if "code" in kwargs:
            if kwargs["code"].lower() == "gpt":
                code = GPTGenerator
            elif kwargs["code"].lower() == "astra":
                code = ASTRAGenerator
            elif kwargs["code"].lower() in ["generic", "framework", "simba"]:
                code = FrameworkGenerator
            else:
                raise NotImplementedError(f"Generator {kwargs['code']} not supported; must be ASTRA or GPT")
        else:
            warn("No generator code provided; defaulting to ASTRA")
            code = ASTRAGenerator
        if default in list(self.generator_keywords.keys()):
            self.generator = code(
                executables=self.executables,
                global_parameters=self.global_parameters,
                generator_keywords=self.generator_keywords,
                **(kwargs | self.generator_keywords[default]),
            )
        else:
            self.generator = code(
                executables=self.executables,
                global_parameters=self.global_parameters,
                generator_keywords=self.generator_keywords,
                **kwargs,
            )
        self.lattice_objects["generator"] = self.generator
        self._propagate_generator()

    def _propagate_generator(self) -> None:
        """
        Hand the generator to any lattice with a ``generator`` field.

        Codes that generate and track in one run (OPAL) describe the cathode from its settings.
        """
        for name, lattice in self.lattice_objects.items():
            if name == "generator":
                continue
            if "generator" in getattr(type(lattice), "model_fields", {}):
                lattice.generator = self.generator

    def change_generator(
        self,
        generator: str,
    ) -> None:
        """
        Change the generator's code, keeping its settings.

        Parameters
        ----------
        generator: str
            New generator code.
        """
        old_kwargs = self.generator.model_dump()
        old_kwargs["code"] = generator
        if generator.lower() == "gpt":
            generator = GPTGenerator(**old_kwargs)
        elif generator.lower() in ["generic", "framework", "simba"]:
            generator = FrameworkGenerator(**old_kwargs)
        else:
            if generator.lower() != "astra":
                warn(f"generator {generator} not supported; defaulting to ASTRA")
            generator = ASTRAGenerator(**old_kwargs)
        self.lattice_objects["generator"] = generator
        self.generator = generator

    def set_lattice_prefix(
        self,
        lattice: str,
        prefix: str,
    ) -> None:
        """
        Set a lattice's prefix, which determines where it looks for its starting beam.

        Parameters
        ----------
        lattice: str
            Lattice name.
        prefix: str
            Lattice prefix.
        """
        if lattice in self.lattice_objects:
            self.lattice_objects[lattice].set_prefix(prefix)
        else:
            warn(
                f"{lattice} not found in latticeObjects; valid lattices are {list(self.lattice_objects.keys())}"
            )

    def set_lattice_sample_interval(
        self,
        lattice: str,
        interval: int,
    ) -> None:
        """
        Set a lattice's :attr:`~simba.framework_objects.FrameworkLattice.sample_interval`.

        Parameters
        ----------
        lattice: str
            Lattice name.
        interval: int
            Track every ``interval``-th particle.
        """
        if lattice in self.lattice_objects:
            self.lattice_objects[lattice].sample_interval = interval
        else:
            warn(
                f"{lattice} not found in latticeObjects; valid lattices are {list(self.lattice_objects.keys())}"
            )

    def setup_remote_execution(
            self,
            lattice: str,
            code: str,
            server: str,
            ncpu: int = 1,
            ngpu: int = 1,
            exclude: str | list | tuple | None = None,
            username: str = None,
            password: str = None,
    ) -> None:
        """
        Set up a lattice line to run on a server in ``hosts.yaml``, via its ``remote_setup`` and ``executables``.

        Parameters
        ----------
        lattice: str
            Lattice line, a list of them, or ``All``.
        code: str
            Code to run; the line is switched to it with :meth:`change_Lattice_Code` if needed.
        server: str
            Server name in ``hosts.yaml``.
        ncpu: int
            Number of CPUs.
        ngpu: int
            Number of GPUs; not yet implemented.
        exclude: str | list | tuple | None, optional
            Lattice line(s) to leave local.
        username: str | None, optional
            SSH username; defaults to :attr:`username`.
        password: str | None, optional
            SSH password; defaults to :attr:`password`, else SSH keys or agent are used.
            Pass it here or to the Framework rather than in the ``.def``.

        Raises
        ------
        ValueError
            If ``server`` is unknown, ``code`` is not available on it, or there is no username.
        """
        if server not in list(hosts.keys()):
            raise ValueError(f"Server '{server}' not found in defined hosts.")
        if username is None:
            if self.username != "":
                username = self.username
            else:
                raise ValueError("Username must be provided for remote execution.")
        if password is None:
            password = self.password or None
        if lattice == "All":
            [self.setup_remote_execution(lo, code, server, ncpu, ngpu, exclude, username, password) for lo in self.lattice_objects]
        elif isinstance(lattice, (tuple, list)):
            [self.setup_remote_execution(ln, code, server, ncpu, ngpu, exclude, username, password) for ln in lattice]
        else:
            if lattice != "generator" and not (
                lattice == exclude
                or (isinstance(exclude, (list, tuple)) and lattice in exclude)
            ):
                if code.lower() not in hosts[server]["codes"]:
                    raise ValueError(f"Code {code} not available on server {server}.")
                if self.lattice_objects[lattice].code.lower() != code.lower():
                    self.change_lattice_code(lattice, code, nowarn=True)
                remote_setup = {
                    "host": hosts[server],
                    "username": username,
                    "password": password,
                }
                executables = self.prepare_executables(location=server, ncpu=ncpu)
                self.lattice_objects[lattice].remote_setup = remote_setup
                self.lattice_objects[lattice].executables = executables
                if self.verbose:
                    print(f"Setting up remote execution for {lattice} on {server} with {code}.")

    def __getitem__(self, key: str) -> Any:
        if key in list(self.element_objects.keys()):
            return self.element_objects.get(key)
        elif key in list(self.lattice_objects.keys()):
            return self.lattice_objects.get(key)
        elif key in list(self.group_objects.keys()):
            return self.group_objects.get(key)
        else:
            try:
                return getattr(self, key)
            except AttributeError:
                raise KeyError(f"No element, line, group or attribute called {key!r}") from None

    @property
    def elements(self) -> list:
        """Names of all elements in :attr:`elementObjects`."""
        return list(self.element_objects.keys())

    @property
    def groups(self) -> list:
        """Names of all groups in :attr:`groupObjects`."""
        return list(self.group_objects.keys())

    @property
    def lines(self) -> list:
        """Names of all lattice lines."""
        return list(self.lattice_objects.keys())

    @property
    def lattices(self) -> list:
        """Alias of :attr:`lines`."""
        return self.lines

    @property
    def commands(self) -> list:
        """Names of all command objects."""
        return list(self.command_objects.keys())

    def path_arc_lengths(self) -> dict:
        """Each element's arc length along the beam path, from :meth:`~laura.models.element_list.MachineLayout.arc_lengths`.

        Keys are converted from pass names (``NAME#N``) to the line's flattened names (``NAME.N``).
        """
        layout = self._default_layout()
        if layout is None:
            return {}
        try:
            return {
                flatten_occurrence(name): s for name, s in layout.arc_lengths().items()
            }
        except Exception as ex:
            warn(f"LAURA could not give arc lengths ({ex!r}); each line is placed after the one before")
            return {}

    def get_s_values(self) -> list:
        """
        S values of every line (:meth:`~simba.framework_objects.FrameworkLattice.getSValues`) along the beam path.

        Each line, which starts at zero itself, is offset by its start in :meth:`path_arc_lengths`,
        or by the previous line's end if the layout cannot place it.

        Returns
        -------
        list
            S values for all elements.
        """
        offsets = self.path_arc_lengths()
        s0 = 0
        all_s = []
        for name, lo in self.lattice_objects.items():
            if name == "generator":
                continue
            start = offsets.get(flatten_occurrence(lo.start), s0)
            lattice_s = [a + start for a in lo.get_s_values()]
            all_s = all_s + lattice_s
            if all_s:
                s0 = all_s[-1]
        return all_s

    def get_s_values_elements(self) -> list:
        """
        (name, element, s) for every line; see :meth:`~simba.framework_objects.FrameworkLattice.getSNamesElems`.

        Returns
        -------
        list
            ``(name, element, s)`` tuples, offset as in :meth:`getSValues`.
        """
        offsets = self.path_arc_lengths()
        s0 = 0
        all_s = []
        for lo in self.lattice_objects:
            if lo != "generator":
                latt = self.lattice_objects[lo]
                names, elems, svals = latt.get_s_names_elems()
                start = offsets.get(flatten_occurrence(latt.start), s0)
                lattice_s = [a + start for a in svals]
                selems = list(zip(names, elems, lattice_s))
                all_s = all_s + selems
                s0 = lattice_s[-1]
        return all_s

    def get_z_values_elements(self) -> list:
        """
        (name, element, z) for every line; see :meth:`~simba.framework_objects.FrameworkLattice.getZNamesElems`.

        Returns
        -------
        list
            ``(name, element, z)`` tuples, sorted by the first z value.
        """
        all_z = []
        for lo in self.lattice_objects:
            if lo != "generator":
                names, elems, zvals = self.lattice_objects[lo].get_z_names_elems()
                zelems = list(zip(names, elems, zvals))
                all_z = all_z + zelems
        return sorted(all_z, key=lambda x: x[2][0])

    def _line_output_names(self, lattice_name: str) -> set:
        """Element names ``lattice_name`` writes an output beam for: those of its screens, markers
        and BPMs it :meth:`~simba.framework_objects.FrameworkLattice.writes_output` for, and its end."""
        latt = self.lattice_objects.get(lattice_name)
        if latt is None:
            return set()
        names = {
            element.name
            for element in getattr(latt, "screens_and_markers_and_bpms", [])
            if latt.writes_output(element.name)
        }
        end = getattr(latt, "end", None)
        if isinstance(end, str):
            names.add(end)
        return names

    def _feeder_lines(self, lattice_name: str) -> list:
        """The lines upstream of ``lattice_name``, nearest first: the one that writes its input beam, then that one's, and so on."""
        chain, latt = [], self.lattice_objects[lattice_name]
        while True:
            feeder = next((
                name for name in self.lines
                if name != lattice_name and name not in chain
                and latt.input_particle_definition in self._line_output_names(name)
            ), None)
            if feeder is None:
                return chain
            chain.append(feeder)
            latt = self.lattice_objects[feeder]

    def _mark_colliding_outputs(self, files: list) -> None:
        """Tell each line which of its outputs another line also writes, as beam files are named by element alone.

        A handoff element (one line's end, the next's start) is not marked: the downstream
        line reads it by its plain name.
        """
        seen: Dict[str, int] = {}
        per_line = {}
        starts, ends = set(), set()
        for lattice_name in files:
            if lattice_name == "generator":
                continue
            latt = self.lattice_objects[lattice_name]
            per_line[lattice_name] = self._line_output_names(lattice_name)
            for side, names in ((latt.start, starts), (latt.end, ends)):
                if isinstance(side, str):
                    names.add(side)
            for name in per_line[lattice_name]:
                seen[name] = seen.get(name, 0) + 1
        handoffs = {name for name in starts & ends if seen.get(name, 0) == 2}
        shared = {name for name, count in seen.items() if count > 1} - handoffs
        for lattice_name, names in per_line.items():
            self.lattice_objects[lattice_name].colliding_outputs = names & shared

    @deprecated_kwargs(frameworkDirec="framework_direc")
    def track(
        self,
        files: list | None = None,
        startfile: str | None = None,
        endfile: str | None = None,
        preprocess: bool = True,
        write: bool = True,
        track: bool = True,
        postprocess: bool = True,
        save_summary: bool = True,
        framework_direc: bool = False,
        check_lattice: bool = True,
    ) -> Any | None:
        """
        Track each line of the machine, or of ``files``, with its code.

        Afterwards the lattice (:meth:`save_lattice`) and settings (:meth:`save_settings`) are saved.

        Parameters
        ----------
        files: list or None
            Lattice names to track; all if None.
        startfile: str or None
            First lattice to track.
        endfile: str or None
            Last lattice to track.
        preprocess: bool
            Call :meth:`~simba.framework_objects.FrameworkLattice.preProcess` on each line.
        write: bool
            Write each lattice file.
        track: bool
            Track each lattice.
        postprocess: bool
            Call :meth:`~simba.framework_objects.FrameworkLattice.postProcess` on each line.
        save_summary: bool
            Save beam and Twiss summary files.
        frameworkDirec: bool
            Return a :class:`~simba.framework.FrameworkDirectory`.
        check_lattice: bool
            Call :meth:`check_lattice` first.

        Returns
        -------
        :class:`~simba.framework.FrameworkDirectory` or None
            The run's directory if ``frameworkDirec``.
        """
        if check_lattice and not self.check_lattice():
            raise Exception("Lattice Error - check definitions")
        if not self.executables_ready:
            raise Exception("Executables not ready - check setup and paths")
        # Lattice objects are rebuilt by change_Lattice_Code after the generator
        # is created, so hand it over here rather than only at construction.
        self._propagate_generator()
        self.global_parameters["tangents"].clear()
        self.tracking = True
        self.progress = 0
        if files is None:
            files = (
                ["generator"] + self.lines
                if not hasattr(self, "generator")
                else self.lines
            )
        if startfile is not None and startfile in files:
            index = files.index(startfile)
            files = files[index:]
        if endfile is not None and endfile in files:
            index = files.index(endfile)
            files = files[: index + 1]
        self._mark_colliding_outputs(files)
        # the first line may pick its gradients up from its input beam's run; see load_input_beam.
        # Updated in place: each lattice holds a shallow copy of global_parameters
        parameters = (self.settings["global"].get("gradients") or {}).get("parameters") or []
        self.global_parameters["resume_tangents"].clear()
        if files[0] != "generator" and parameters:
            self.global_parameters["resume_tangents"].update(
                values={
                    p: float(reduce(getattr, p.split(":")[1].split("."), self.element_objects[p.split(":")[0]]))
                    for p in parameters if p.split(":")[0] in self.element_objects
                },
                upstream=[
                    p for name in self._feeder_lines(files[0])
                    for p in self.lattice_objects[name].gradient_parameters
                ],
            )
        if self.verbose:
            pbar = tqdm(total=len(files) * 4)
        percentage_step = 100 / len(files)
        for i in range(len(files)):
            base_percentage = 100 * (i / len(files))
            lattice_name = files[i]
            self.progress = base_percentage
            if lattice_name == "generator" and hasattr(self, "generator"):
                latt = self.generator
                base_description = "Generator[" + self.generator.code + "]"
            else:
                latt = self.lattice_objects[lattice_name]
                base_description = lattice_name + "[" + latt.code + "]"
            if self.verbose:
                pbar.set_description(base_description + ":              ")  # noqa E701
            if preprocess and lattice_name != "generator":

                if self.verbose:
                    pbar.set_description(
                        base_description + ": pre-process  "
                    )  # noqa E701
                latt.pre_process()
                self.progress = base_percentage + 0.25 * percentage_step
            if self.verbose:
                pbar.update()  # noqa E701
            if write:
                if self.verbose:
                    pbar.set_description(
                        base_description + ": write        "
                    )  # noqa E701
                latt.write()
                self.progress = base_percentage + 0.5 * percentage_step
            if self.verbose:
                pbar.update()  # noqa E701
            if track:
                if self.verbose:
                    pbar.set_description(
                        base_description + ": track        "
                    )  # noqa E701
                # its beams are about to change, so its old gradients no longer describe them
                for old in glob.glob(f'{self.global_parameters["master_subdir"]}/{lattice_name}_gradients.*.hdf5'):
                    os.remove(old)
                latt.run()
                self.progress = base_percentage + 0.75 * percentage_step
            if self.verbose:
                pbar.update()  # noqa E701
            if postprocess:
                if self.verbose:
                    pbar.set_description(
                        base_description + ": post-process "
                    )  # noqa E701
                latt.post_process()
                self.progress = base_percentage + 1 * percentage_step
                if lattice_name != "generator":
                    # first: it reruns the line, rewriting the end-of-line file the other species are added to
                    latt.finite_difference_tangents()
                    latt.carry_other_species()
                    for name, elem in latt.element_objects.items():
                        if name in self.element_objects:
                            self.element_objects[name] = elem
            if self.verbose:
                pbar.update()  # noqa E701
        if self.verbose:
            pbar.set_description(base_description + ": Finished! ")
            pbar.close()
        self.save_settings(
            directory=self.subdirectory,
            filename="settings.def",
            lattice_files=self.save_lattice(directory=self.subdirectory, filename="lattice.yaml"),
        )
        if save_summary:
            self.save_summary_files()
        self.tracking = False
        if framework_direc:
            return FrameworkDirectory(
                directory=self.subdirectory,
                twiss=True,
                beams=True,
                verbose=self.verbose,
            )

    def post_process(
        self,
        files: list | None = None,
        startfile: str | None = None,
        endfile: str | None = None,
    ) -> None:
        """
        Post-process tracking files and convert them to HDF5; see :meth:`~simba.framework_objects.FrameworkLattice.postProcess`.

        Parameters
        ----------
        files: list or None
            Lattice names; all if None.
        startfile: str or None
            First lattice to process.
        endfile: str or None
            Last lattice to process.
        """
        if files is None:
            files = (
                ["generator"] + self.lines
                if not hasattr(self, "generator")
                else self.lines
            )
        if startfile is not None and startfile in files:
            index = files.index(startfile)
            files = files[index:]
        if endfile is not None and endfile in files:
            index = files.index(endfile)
            files = files[: index + 1]
        for i in range(len(files)):
            latt = files[i]
            if latt == "generator" and hasattr(self, "generator"):
                self.generator.post_process()
            else:
                self.lattice_objects[latt].post_process()

    def save_summary_files(self, twiss: bool = True, beams: bool = True) -> None:
        """
        Save HDF5 summaries of the Twiss and beam files in the subdirectory.

        Parameters
        ----------
        twiss: bool
            Save ``Twiss_Summary.hdf5``, via :func:`~simba.modules.twiss.load_directory`.
        beams: bool
            Save ``Beam_Summary.hdf5``, via :func:`~simba.modules.beams.save_hdf5_summary_file`.
        """
        if twiss:
            t = rtf.load_directory(self.subdirectory)
            self.stamp_twiss_turns(t)
            t.save_hdf5_twiss_file(os.path.join(self.subdirectory, "Twiss_Summary.hdf5"))
        if beams:
            rbf.save_hdf5_summary_file(
                self.subdirectory, os.path.join(self.subdirectory, "Beam_Summary.hdf5")
            )

    def stamp_twiss_turns(self, t: "rtf.twiss") -> None:
        """
        Fill the ``turn`` column (:attr:`~simba.modules.twiss.Twiss.turn`) of a loaded twiss object.

        Rows are matched to a line by ``lattice_name``, taken from the filename.

        Parameters
        ----------
        t: :class:`~simba.modules.twiss.Twiss`
            Modified in place.
        """
        names = np.array(t.lattice_name.val, dtype=str)
        if len(names) == 0:
            return
        turns = {
            n: o.turns
            for n, o in self.lattice_objects.items()
            if not isinstance(o, FrameworkGenerator)
        }
        t.turn.val = np.array(
            [
                turns.get(n, turns.get(n.removesuffix("_twiss"), 0))
                for n in names
            ],
            dtype=int,
        )

    def push_run_settings(self) -> None:
        """Push :attr:`runSetup` to each lattice."""
        for lattice_object in self.lattice_objects.values():
            if isinstance(lattice_object, tuple(lattice_classes)):
                lattice_object.update_run_settings(self.run_setup)

    def set_n_runs(self, nruns: int) -> None:
        """
        Set the number of runs for all lattices; see :meth:`~simba.framework_objects.RunSetup.setNRuns`.

        Parameters
        ----------
        nruns: int
            Number of runs.
        """
        self.run_setup.set_n_runs(nruns)
        self.push_run_settings()

    def set_seed_value(self, seed: int) -> None:
        """
        Set the random seed for all lattices; see :meth:`~simba.framework_objects.RunSetup.setSeedValue`.

        Parameters
        ----------
        seed: int
            Random number seed.
        """
        self.run_setup.set_seed_value(seed)
        self.push_run_settings()

    def load_element_errors(self, file: str) -> None:
        """
        Load an element errors file; see :meth:`~simba.framework_objects.RunSetup.loadElementErrors`.

        Parameters
        ----------
        file: str
            Errors file.
        """
        self.run_setup.load_element_errors(file)
        self.push_run_settings()

    def set_element_scan(
        self,
        name: str,
        item: str,
        scanrange: list,
        multiplicative: bool = False,
    ) -> None:
        """
        Scan one element parameter; see :meth:`~simba.framework_objects.RunSetup.setElementScan`.

        Parameters
        ----------
        name: str
            Element name.
        item: str
            Parameter to scan.
        scanrange: list
            ``(min, max)`` of the scan.
        multiplicative: bool
            Values multiply the original rather than add to it.
        """
        self.run_setup.set_element_scan(
            name=name, item=item, scanrange=scanrange, multiplicative=multiplicative
        )
        self.push_run_settings()


def _find_master_lattice(settings_file: str) -> str | None:
    """
    Guess the master lattice a saved ``settings.def`` was written against.

    Its ``element_list`` is relative to the master lattice, and its ``settingsFilename`` is the
    original ``.def``; returns the nearest ancestor of that ``.def`` in which ``element_list`` exists.
    """
    with open(settings_file) as stream:
        settings = yaml.safe_load(stream) or {}
    original, element_list = settings.get("settingsFilename"), settings.get("element_list")
    if not original or not isinstance(element_list, str) or os.path.isabs(element_list):
        return None
    path = os.path.dirname(os.path.abspath(original))
    while not os.path.exists(os.path.join(path, element_list)):
        parent = os.path.dirname(path)
        if parent == path:
            return None
        path = parent
    return path


class FrameworkDirectory(DeprecatedMethodAliases, BaseModel):
    """Load the Beam and Twiss files of a finished tracking run."""
    _DEPRECATED_METHOD_ALIASES = {
        "getScreen": "get_screen",
        "getScreenNames": "get_screen_names",
    }

    directory: str | None = None
    """Directory of the run."""

    twiss: bool | rtf.Twiss = True
    """Load Twiss files; replaced by the loaded Twiss."""

    beams: bool | rbf.BeamGroup | None = False
    """Load beam files; replaced by the loaded beams."""

    wavefronts: bool | rwf.WavefrontGroup | None = False
    """Load wavefront files; replaced by the loaded wavefronts."""

    verbose: bool = False
    """Print status updates."""

    settings: str = "settings.def"
    """Framework settings filename."""

    changes: str = "changes.yaml"
    """Lattice changes filename."""

    rest_mass: float | None = None
    """Particle rest mass; defaults to the beams' own, or the electron's."""

    framework: Framework | None = None
    """The run's :class:`~simba.framework.Framework`; built from :attr:`settings` if not given,
    with this loader's :attr:`verbose` and any keywords that are not this loader's own fields."""

    def __init__(
        self,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(
            *args,
            **kwargs,
        )
        if not isinstance(self.framework, Framework):
            directory = (
                "." if self.directory is None else os.path.abspath(self.directory)
            )
            settings_file = os.path.join(directory, self.settings)
            if kwargs.get("master_lattice") is None:
                kwargs["master_lattice"] = _find_master_lattice(settings_file)
            # the loader's own options (settings filename, beams, ...) are not Framework's
            own = type(self).model_fields.keys() - {"directory"}
            self.framework = Framework(
                verbose=self.verbose,
                **{k: v for k, v in kwargs.items() if k not in own},
            )
            self.framework.load_settings(settings_file)
        else:
            if self.directory is None:
                directory = os.path.abspath(self.framework.subdirectory)
            else:
                directory = self.directory

        if os.path.exists(os.path.join(directory, self.changes)):
            self.framework.load_changes_file(os.path.join(directory, self.changes))
        if self.beams:
            self.beams = rbf.load_hdf5_summary_file(
                os.path.join(directory, "Beam_Summary.hdf5")
            )
            if len(self.beams) < 1:
                print("No Summary File! Globbing...")
                self.beams = rbf.load_directory(directory)
            if self.rest_mass is None:
                if len(self.beams.param("particle_mass")) > 0:
                    rest_mass = self.beams.param("particle_mass")[0][0]
                else:
                    rest_mass = constants.m_e
            else:
                rest_mass = self.rest_mass
            self.twiss = rtf.Twiss(rest_mass=rest_mass)
        else:
            self.beams = None
            self.twiss = rtf.Twiss(rest_mass=self.rest_mass)
        if self.wavefronts:
            self.wavefronts = rwf.load_directory(directory)
        if self.twiss:
            self.twiss.load_directory(directory, verbose=self.verbose)

    if use_matplotlib:

        def plot(self, *args, **kwargs):
            """See :func:`~simba.modules.plotting.plotting.plot`."""
            return groupplot.plot(self, *args, **kwargs)

        def general_plot(self, *args, **kwargs):
            """See :func:`~simba.modules.plotting.plotting.general_plot`."""
            return groupplot.general_plot(self, *args, **kwargs)

    def __repr__(self):
        return repr(
            {"framework": self.framework, "twiss": self.twiss, "beams": self.beams}
        )

    def save_summary_files(self, twiss: bool = True, beams: bool = True):
        """
        Save summary files in the framework's subdirectory; see :meth:`Framework.save_summary_files`.

        Parameters
        ----------
        twiss: bool
            Save ``Twiss_Summary.hdf5``.
        beams: bool
            Save ``Beam_Summary.hdf5``.
        """
        self.framework.save_summary_files(twiss=twiss, beams=beams)

    def get_screen(self, screen: str) -> rbf.Beam | None:
        """
        Get the beam at a screen; see :meth:`~simba.modules.beams.BeamGroup.getScreen`.

        Parameters
        ----------
        screen: str
            Screen name.

        Returns
        -------
        :class:`~simba.modules.beams.Beam`

        Raises
        ------
        ValueError
            If the beams have not been loaded.
        """
        if isinstance(self.beams, rbf.BeamGroup):
            return self.beams.get_screen(screen)
        else:
            raise ValueError("Beam files have not been read in")

    def get_screen_names(self) -> dict:
        """
        Get the beams at all screens.

        Returns
        -------
        dict
            :class:`~simba.modules.beams.Beam` objects by screen name.

        Raises
        ------
        ValueError
            If the beams have not been loaded.
        """
        if isinstance(self.beams, rbf.BeamGroup):
            return self.beams.get_screens()
        else:
            raise ValueError("Beam files have not been read in")

    def element(self, element: str, field: str | None = None) -> Any | PhysicalBaseElement:
        """
        Get an element, or one of its fields; with no field, also print the element.

        Parameters
        ----------
        element: str
            Element name.
        field: str | None
            Field to get.

        Returns
        -------
        Any or :class:`~laura.models.element.Element`
            The field, or the whole element.
        """
        elem = self.framework.get_element(element)
        if field:
            try:
                return getattr(elem, field)
            except AttributeError:
                warn(f"{elem} does not have field {field}; returning entire element")
                return elem
        else:
            pprint(
                {
                    k.replace("object", ""): v
                    for k, v in dict(elem).items()
                    if k not in disallowed
                }
            )
            return elem


def load_directory(
    directory: str = ".", twiss: bool = True, beams: bool = False, wavefronts: bool = False, **kwargs
) -> FrameworkDirectory:
    """Load a SIMBA tracking run as a :class:`frameworkDirectory`."""
    return FrameworkDirectory(directory=directory, twiss=twiss, beams=beams, wavefronts=wavefronts, **kwargs)


__getattr__ = deprecated_aliases(
    __name__,
    globals(),
    {
        "frameworkDirectory": "FrameworkDirectory",
        "frameworkGenerator": "FrameworkGenerator",
        "latticeClasses": "lattice_classes",
        "runSetup": "RunSetup",
    },
)
