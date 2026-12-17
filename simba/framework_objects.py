"""
SIMBA lattices, commands and element groups.

Classes:
    - :class:`~simba.framework_objects.RunSetup`: single runs, element scans or error studies.
    - :class:`~simba.framework_objects.FrameworkObject`: base class for code commands.
    - :class:`~simba.framework_objects.FrameworkLattice`: base class for a line of LAURA elements tracked by one code.
    - :class:`~simba.framework_objects.FrameworkGroup`: elements controlled together.
    - :class:`~simba.framework_objects.ElementGroup`: a plain group. # TODO is this ever used?
    - :class:`~simba.framework_objects.R56Group`: a group with an R56. # TODO is this ever used?
    - :class:`~simba.framework_objects.Chicane`: a 4-dipole bunch compressor chicane.
    - :class:`~simba.framework_objects.GetGrids`: number of space-charge grids for a number of particles.
"""
from simba._compat import DeprecatedMethodAliases, deprecated_aliases, deprecated_kwargs

import math
import os
import subprocess
from warnings import warn, catch_warnings, simplefilter
import shutil
import tempfile
from functools import reduce
import stat
import yaml
from copy import deepcopy
import time

from laura import LAURA
from laura.models.element_list import (
    SectionLattice,
    ElementList,
    flatten_occurrence,
)
from laura.models.magnetic import brho as laura_brho
from laura.models.physical import Position
from laura.models.element import PhysicalBaseElement, Quadrupole, Sextupole, Octupole
from laura.translator.converters.section import SectionLatticeTranslator
from laura.translator.converters.base import wake_weight  # one rule for LAURA's codes and SIMBA's
from laura.utils.rotation_matrix import euler_angles_to_rotation_matrix

from . import exceptions
from .modules.device_program import DeviceProgram
from .modules.energy_ramp import (
    RF_MODES,
    EnergyRamp,
    beta_from_p0c,
    rf_phase_slip,
    wrap_phase,
)
from .modules.math_parser import MathParser
from .framework_settings import FrameworkSettings
from .framework_helper_functions import convert_outputs, expand_substitution, set_deep_attr
from .modules import beams as rbf
from .modules.gradients import lab_array, lab_coordinates, saved_tangent, write_gradients
from .modules.units import UnitValue
from .codes import executables as exes
from .modules import constants
from .modules.constants import speed_of_light

try:
    import numpy as np
except ImportError:
    np = None
from pydantic import (
    BaseModel,
    field_validator,
    PositiveInt,
    computed_field,
    ConfigDict,
    Field,
)
from typing import (
    Callable,
    ClassVar,
    Dict,
    Iterable,
    List,
    Any,
    Set,
)

OUTPUT_TURN_SEPARATOR = "-t"
"""Separates an element name from a turn index in an output beam filename (multi-turn only)."""

OUTPUT_LINE_SEPARATOR = "-"
"""Separates a line name from an element name in an output beam filename."""

with open(os.path.dirname(os.path.abspath(__file__)) + "/codes/elegant/commands_Elegant.yaml") as infile:
    commandkeywords_elegant = yaml.safe_load(infile)

with open(os.path.dirname(os.path.abspath(__file__)) + "/codes/opal/commands_Opal.yaml") as infile:
    commandkeywords_opal = yaml.safe_load(infile)

with open(os.path.dirname(os.path.abspath(__file__)) + "/codes/genesis/commands_Genesis.yaml") as infile:
    commandkeywords_genesis = yaml.safe_load(infile)

commandkeywords = commandkeywords_elegant | commandkeywords_opal
commandkeywords = commandkeywords | commandkeywords_genesis

with open(os.path.dirname(os.path.abspath(__file__)) + "/elementkeywords.yaml") as infile:
    elementkeywords = yaml.safe_load(infile)

with open(
    os.path.dirname(os.path.abspath(__file__))
    + "/codes/elegant/keyword_conversion_rules_elegant.yaml"
) as infile:
    keyword_conversion_rules_elegant = yaml.safe_load(infile)


class RunSetup(DeprecatedMethodAliases):
    """Settings for multi-run simulations such as error studies or parameter scans."""
    _DEPRECATED_METHOD_ALIASES = {
        "loadElementErrors": "load_element_errors",
        "setElementScan": "set_element_scan",
        "setNRuns": "set_n_runs",
        "setSeedValue": "set_seed_value",
    }

    def __init__(self):
        self.nruns = 1
        self.seed = 0

        self.element_errors = None
        self.elementScan = None

    def set_n_runs(self, nruns: int | float) -> None:
        """
        Set the number of runs.

        Parameters
        ----------
        nruns : int or float
            Number of runs; truncated to an integer.

        Raises
        ------
        TypeError
            If ``nruns`` is not a number.
        """
        if isinstance(nruns, (int, float)):
            self.nruns = int(nruns)
        else:
            raise TypeError(
                "Argument nruns passed to runSetup instance must be an integer"
            )

    def set_seed_value(self, seed: int | float) -> None:
        """
        Set the random number seed.

        Parameters
        ----------
        seed : int or float
            Seed; truncated to an integer.

        Raises
        ------
        TypeError
            If ``seed`` is not a number.
        """
        if isinstance(seed, (int, float)):
            self.seed = int(seed)
        else:
            raise TypeError("Argument seed passed to runSetup must be an integer")

    def load_element_errors(self, file: str | dict) -> None:
        """
        Load element error definitions (and optional ``nruns`` and ``seed``) into ``elementErrors``.

        Parameters
        ----------
        file: str or dict
            YAML file path, or the definitions themselves.
        """
        error_setup = None
        if isinstance(file, str) and (".yaml" in file):
            with open(file) as inputfile:
                error_setup = dict(yaml.safe_load(inputfile))
        # define errors from dictionary
        elif isinstance(file, dict):
            error_setup = file
        else:
            warn("error_setup must be a str or dict")

        if error_setup is not None and "elements" in list(error_setup.keys()):
            # assign the element error definitions
            self.element_errors = error_setup["elements"]
            self.elementScan = None

            # set the number of runs and random number seed, if available
            if "nruns" in error_setup:
                self.set_n_runs(error_setup["nruns"])
            if "seed" in error_setup:
                self.set_seed_value(error_setup["seed"])

    def set_element_scan(
        self,
        name: str,
        item: str,
        scanrange: list | tuple | np.ndarray,
        multiplicative: bool = False,
    ) -> None:
        """
        Scan one parameter of one element.

        Parameters
        ----------
        name : str
            Element name.
        item : str
            Parameter to scan.
        scanrange : list or tuple or np.ndarray
            ``(min, max)`` of the scan.
        multiplicative : bool, optional
            Values multiply the original rather than add to it.
        """
        if not (isinstance(name, str) and isinstance(item, str)):
            raise TypeError(
                "Machine element name and item (parameter) must be defined as strings"
            )

        if (
            isinstance(scanrange, (list, tuple, np.ndarray))
            and (len(scanrange) == 2)
            and all(isinstance(x, (float, int)) for x in scanrange)
        ):
            minval, maxval = scanrange
        else:
            raise TypeError("Scan range (min. and max.) must be defined as floats")

        if not isinstance(multiplicative, bool):
            raise ValueError(
                "Argument multiplicative passed to runSetup.setElementScan must be a boolean"
            )

        self.elementScan = {
            "name": name,
            "item": item,
            "min": minval,
            "max": maxval,
            "multiplicative": multiplicative,
        }
        self.element_errors = None


class FrameworkObject(DeprecatedMethodAliases, BaseModel):
    """Base class for code commands, whose allowed keywords come from the command and element keyword files."""
    _DEPRECATED_METHOD_ALIASES = {
        "change_Parameter": "change_parameter",
    }

    model_config = ConfigDict(
        extra="allow",
        arbitrary_types_allowed=True,
        validate_assignment=True,
        populate_by_name=True,
    )

    objectname: str = Field(alias="name")
    """Unique name of the object."""

    objecttype: str = Field(alias="type")
    """Type of the object, which sets its allowed keywords."""

    objectdefaults: Dict = {}
    """Default property values."""

    allowedkeywords: List | Dict = {}
    """Keywords that can be set as properties."""

    global_parameters: Dict = {}
    """Global parameters to be cascaded through all objects."""

    def model_post_init(self, __context):
        if self.objecttype in commandkeywords:
            self.allowedkeywords = commandkeywords[self.objecttype]
        elif self.objecttype in elementkeywords:
            self.allowedkeywords = elementkeywords[self.objecttype]["keywords"] | elementkeywords["common"]["keywords"]
            if "framework_keywords" in elementkeywords[self.objecttype]:
                self.allowedkeywords = self.allowedkeywords | elementkeywords[self.objecttype]["framework_keywords"]
        else:
            raise NameError(f"Unknown type = {self.objecttype}")
        self.allowedkeywords = [x.lower() for x in self.allowedkeywords]

    @field_validator("objectname", mode="before")
    @classmethod
    def validate_objectname(cls, value: str) -> str:
        """Require a string objectname."""
        if not isinstance(value, str):
            raise ValueError("objectname must be a string.")
        return value

    @field_validator("objecttype", mode="before")
    @classmethod
    def validate_objecttype(cls, value: str) -> str:
        """Require a string objecttype."""
        if not isinstance(value, str):
            raise ValueError("objecttype must be a string.")
        return value

    def change_parameter(self, key: str, value: Any) -> None:
        """
        Set an attribute.

        Parameters
        ----------
        key: str
            Parameter name.
        value: Any
            New value.
        """
        setattr(self, key, value)

    def add_property(self, key: str, value: Any) -> None:
        """
        Set an attribute if ``key`` (case-insensitive) is in :attr:`allowedkeywords`.

        Parameters
        ----------
        key: str
            Property name.
        value: Any
            Value to set.
        """
        key = key.lower()
        if key in self.allowedkeywords:
            try:
                setattr(self, key, value)
            except Exception as e:
                warn(f"add_property error: ({self.objecttype} [{key}]: {e}")

    def add_properties(self, **keyvalues: dict) -> None:
        """
        Set several properties; see :meth:`add_property`.

        Parameters
        ----------
        **keyvalues: dict
            Property names and values.
        """
        for key, value in keyvalues.items():
            key = key.lower()
            if key in self.allowedkeywords:
                try:
                    setattr(self, key, value)
                except Exception as e:
                    warn(f"add_properties error: ({self.objecttype} [{key}]: {e}")

    def __repr__(self):
        string = ""
        for k in self.model_fields_set:
            if k in self.allowedkeywords:
                string += f"{k} = {getattr(self, k)}" + "\n"
        return string


def _charged_species(carried: dict | None) -> list:
    """Names of the charged species in a ``{species: beam}`` dict."""
    return [name for name, b in (carried or {}).items() if rbf.SPECIES[b.species][1] != 0]


class FrameworkLattice(DeprecatedMethodAliases, BaseModel):
    """
    A line of elements and groups tracked by one code: writing, running and post-processing it.

    See :ref:`getting-started` and :ref:`loading-a-lattice`.
    """
    _DEPRECATED_METHOD_ALIASES = {
        "allElements": "all_elements",
        "createDrifts": "create_drifts",
        "elementObjects": "element_objects",
        "endObject": "end_object",
        "findS": "find_s",
        "getElement": "get_element",
        "getElementType": "get_element_type",
        "getElems": "get_elems",
        "getInitialTwiss": "get_initial_twiss",
        "getNames": "get_names",
        "getSNames": "get_s_names",
        "getSNamesElems": "get_s_names_elems",
        "getSValues": "get_s_values",
        "getZAtS": "get_z_at_s",
        "getZNamesElems": "get_z_names_elems",
        "getZValues": "get_z_values",
        "globalSettings": "global_settings",
        "groupObjects": "group_objects",
        "groupSettings": "group_settings",
        "postProcess": "post_process",
        "preProcess": "pre_process",
        "runSettings": "run_settings",
        "setElementType": "set_element_type",
        "startObject": "start_object",
        "updateRunSettings": "update_run_settings",
    }

    model_config = ConfigDict(
        extra="allow",
        arbitrary_types_allowed=True,
        validate_assignment=True,
    )

    name: str
    """Name of the lattice, used as a prefix for output files and commands."""

    objectname: str = ""
    """Same as :attr:`name`."""

    objecttype: str = ""
    """Lattice class name, e.g. ``elegantLattice``."""

    file_block: Dict
    """This line's ``files:`` entry: input, output and tracking settings."""

    colliding_outputs: Set[str] = set()
    """Element names another line in this run also writes an output for.

    Set by :meth:`~simba.framework.Framework.track`; see :meth:`output_basename`."""

    machine: LAURA
    """LAURA model of the lattice."""

    element_objects: Dict
    """Element objects, by name."""

    group_objects: Dict
    """Group objects, by name."""

    run_settings: RunSetup
    """Number of runs, seed, errors and scans."""

    settings: FrameworkSettings
    """The framework settings."""

    executables: exes.Executables
    """Commands for running the codes; see :class:`~simba.codes.executables.Executables`."""

    global_parameters: Dict
    """Global parameters, including ``master_subdir``."""

    global_settings: Dict = {"charge": None}
    """Global settings, including charge."""

    allow_negative_drifts: bool = False
    """Allow negative drifts in the lattice."""

    _lsc_enable: bool | None = None
    """LSC for the whole line, if the settings file says; None leaves it to the elements (see :attr:`lsc_enable`)."""

    _csr_enable: bool | None = None
    """CSR for the whole line, if the settings file says; None leaves it to the elements (see :attr:`csr_enable`)."""

    _wakefield_enable: bool = True
    """Enable structure wakefields."""

    _tw_focusing: bool = True
    """Flag to use travelling-wave focusing for TravellingWave cavities."""

    _lsc_bins: int = 20
    """Number of bins for LSC drifts."""

    _csr_bins: int | None = None
    """Number of bins for CSR, or None if nobody has chosen one."""

    lsc_high_frequency_cutoff_start: float = -1
    """Spatial frequency at which smoothing filter begins; if not positive, no smoothing. See `Elegant manual LSC drift`_

    .. _Elegant manual LSC drift: https://ops.aps.anl.gov/manuals/elegant_latest/elegantsu168.html#x179-18000010.58"""

    lsc_high_frequency_cutoff_end: float = -1
    """Spatial frequency at which smoothing filter is 0. See `Elegant manual LSC drift`_"""

    lsc_low_frequency_cutoff_start: float = -1
    """Highest spatial frequency at which low-frequency cutoff filter is zero. See `Elegant manual LSC drift`_"""

    lsc_low_frequency_cutoff_end: float = -1
    """Lowest spatial frequency at which low-frequency cutoff filter is 1. See `Elegant manual LSC drift`_"""

    sample_interval: int = 1
    """Track every ``sample_interval``-th incoming particle, keeping the total charge.

    Sampled once, as the beam is read (:meth:`load_input_beam`)."""

    group_settings: Dict = {}
    """Group settings for this line."""

    all_elements: List = []
    """All element names in the lattice."""

    initial_twiss: Dict = {}
    """Initial Twiss parameters."""

    ref_idx: int | None = None
    """Index of the incoming beam's reference particle; see :meth:`load_input_beam`."""

    incoming_tangents: Dict | None = None
    """``parameters``, ``values`` and the (n, 6, P) ``tangent`` an upstream line left with
    the input beam file; see :meth:`check_incoming_tangents`."""

    native_time: ClassVar[tuple[str, str]] = ("t", "s")
    """The code's own longitudinal time coordinate, as ``(name, units)``; see :meth:`native_time_scale`."""

    _reference_clock: tuple | None = None
    """Fixed when the input beam is read; see :attr:`reference_clock`."""

    _input_reference: dict | None = None
    """The incoming beam's means, before sampling; see :attr:`reference_p0c`."""

    _input_particle: dict | None = None
    """The incoming reference particle's ``t`` and ``z``, if any; see :attr:`reference_t0`."""

    _input_shift: np.ndarray | None = None
    """(n, 6) nudge to the input beam's lab coordinates; see :meth:`finite_difference_tangents`."""

    _section: SectionLatticeTranslator = None
    """LAURA section translator."""

    _start_s: float = None
    """Cached s at the start of the lattice; see :attr:`start_s`."""

    reference_start: tuple | None = None
    """(t, s, p) of the input beam's reference, so codes that track relative to it can
    write absolute times; see :func:`~simba.framework_helper_functions.reference_clock`."""

    remote_setup: Dict = Field({}, repr=False)
    """Settings for running executables remotely; holds the SSH password."""

    files: List = []
    """Files needed to run the lattice."""

    verbose: bool = True
    """Flag to display verbose output (debug messages, warnings, etc.)."""

    code: str = None
    """Code to run the lattice."""

    supports_turns: ClassVar[bool] = False
    """Whether this code can track a line more than once.

    :meth:`codes_that_can` lists the codes with any of these flags."""

    supports_periodic: ClassVar[bool] = False
    """Whether this code can give the periodic (closed) optics rather than propagate the incoming Twiss."""

    supports_frequency_map: ClassVar[bool] = False
    """Whether this code can produce a tune footprint; see :meth:`run_frequency_map`."""

    supports_single_particle: ClassVar[bool] = False
    """Whether this code can track 13 probes and carry the distribution through their map; see :attr:`single_particle`."""

    supports_dynamic_aperture: ClassVar[bool] = False
    """Whether this code can run a dynamic-aperture scan; see :meth:`run_dynamic_aperture`."""

    supports_nsuperperiods: ClassVar[bool] = False
    """Whether this code can track one sector of an N-fold ring N times per turn; see :attr:`nsuperperiods`."""

    radiates_by_default: ClassVar[bool] = False
    """Whether this code radiates unasked."""

    merges_carried_species: ClassVar[bool] = False
    """Whether a species carried past this line is merged into one the code made itself (BDSIM's photons),
    rather than skipped because the code already tracked it."""

    supports_radiation: ClassVar[bool] = False
    """Whether simba can switch radiation on for this code; see :meth:`check_radiation_supported`."""

    supports_csr: ClassVar[bool] = False
    """Whether simba can switch CSR on for this code; see :meth:`check_collective_supported`."""

    supports_lsc: ClassVar[bool] = False
    """Whether simba can switch LSC on for this code; see :meth:`check_collective_supported`."""

    supports_laser_modulation: ClassVar[bool] = False
    """Whether this code applies a wiggler's laser (a laser heater); 
    see :meth:`check_laser_modulation_supported`."""

    supports_laser_time_profile: ClassVar[bool] = False
    """Whether this code takes a laser's time profile (``laser.field_definition``); 
    see :meth:`check_laser_modulation_supported`."""

    space_charge_modes_off: ClassVar[tuple] = ("", "false", "none", "0", "off", "no")
    """``charge: space_charge_mode`` values that mean no space charge; see :attr:`space_charge_mode`."""

    supports_programs: ClassVar[bool] = False
    """Whether this code can vary an element from turn to turn; see :class:`~simba.modules.device_program.DeviceProgram`."""

    supports_ramp: ClassVar[bool] = False
    """Whether this code can track an energy ramp; see :class:`~simba.modules.energy_ramp.EnergyRamp`."""

    supports_gradients: ClassVar[bool] = False
    """Whether this code can differentiate its tracking; see :attr:`gradient_parameters`."""

    electrons_only: ClassVar[bool] = False
    """Whether this code tracks only electrons; other beams are refused by :meth:`check_species`."""

    tracks_multiple_species: ClassVar[bool] = False
    """Whether this code tracks several charged species in one run.

    If so, :meth:`load_input_beam` merges the input's other charged species into the
    tracked beam (:meth:`~simba.modules.beams.Beam.absorb`), and the openPMD writer
    splits them out again. If not, :meth:`check_other_species` refuses them."""

    native_rf: ClassVar[str | None] = None
    """How this code's cavities keep time left to themselves, ``fixed`` or ``synchronous``.

    Subtracted by :meth:`rf_phase_corrections`; None where simba cannot move a
    cavity's phase pass by pass, so cannot impose :attr:`rf_mode`."""

    rf_phase_sign: ClassVar[float] = 1.0
    """Sign of the code's cavity phase against the phase the reference sees, measured per code; see :meth:`rf_phase_shifts`."""

    rf_phase_per_radian: ClassVar[float] = 180 / math.pi
    """The code's cavity phase units per radian (degrees by default)."""

    _rf_corrections: dict | None = None
    """This run's :meth:`rf_phase_corrections`; see :meth:`begin_rf_phases`."""

    _rf_phase0: dict | None = None
    """Each moved cavity's phase as given to the code this run, by name; see :meth:`apply_rf_phases`."""

    otm_convention: ClassVar[str] = ""
    """The coordinate order of :attr:`one_turn_map` as this code writes it; see :meth:`one_turn_map_canonical`.

    Only the longitudinal coordinates differ: Ocelot by a sign from MAD-X, Xsuite by
    ``beta0`` in each, and elegant by an additive term, as its fifth coordinate is path length.
    """

    otm_longitudinal_sign: ClassVar[int] = 1
    """Sign of this code's fifth coordinate against the canonical one (Xsuite, Bmad)."""

    otm_longitudinal_scale: ClassVar[int | None] = None
    """Power of ``beta0`` in ``R56``, split evenly between the fifth and sixth coordinates; None if it is not a rescale (elegant)."""

    optics_summary: Any = None
    """The code's own tune and chromaticity; see :meth:`read_optics_summary`."""

    dynamic_aperture: Any = None
    """Last :meth:`run_dynamic_aperture` result."""

    frequency_map: Any = None
    """Last :meth:`run_frequency_map` result."""

    closed_orbit: Any = None
    """The periodic orbit at the start of the line, a 6-vector in :attr:`otm_convention`; see :meth:`read_closed_orbit`."""

    one_turn_map: Any = None
    """The 6x6 linear one-turn map in :attr:`otm_convention`, read by :meth:`read_one_turn_map`.

    None unless the line is :attr:`periodic` and the code can produce one.
    """

    program_attributes: ClassVar[dict] = {}
    """``(horizontal, vertical)`` attribute an unqualified program sets, per code element type; see :meth:`program_attribute`."""

    local_frame: bool | None = None
    """Write the deck in the lattice's own frame (see :meth:`to_local`) rather than world
    coordinates, for codes that place elements by position. None means
    on when the line starts rotated; ``local_frame`` in the file block sets it."""

    def model_post_init(self, __context):
        for key, value in list(self.element_objects.items()):
            setattr(self, key, value)
        self.all_elements = list(self.element_objects.keys())
        self.objectname = self.name
        self.remote_setup = {}
        self.files = []

        # define settings for simulations with multiple runs
        self.update_run_settings(self.run_settings)
        if not isinstance(self.file_block, dict):
            raise ValueError("file_block must be a dictionary.")
        if "groups" in self.file_block and self.file_block["groups"] is not None:
            self.group_settings = self.file_block["groups"]
        if "input" in self.file_block:
            if "sample_interval" in self.file_block["input"]:
                self.sample_interval = self.file_block["input"]["sample_interval"]
        else:
            self.file_block.update({"input": {}})
        if "tw_focusing" in self.file_block:
            self._tw_focusing = bool(self.file_block["tw_focusing"])
        if "local_frame" in self.file_block:
            self.local_frame = bool(self.file_block["local_frame"])
        self._apply_collective_settings()
        self.global_settings = self.settings["global"]
        self.update_groups()

    def __setattr__(self, name, value):
        name = self._renamed(name)
        if name in FrameworkLattice.model_fields or name in self.__private_attributes__:
            return super().__setattr__(name, value)
        object.__setattr__(self, name, value)

    def _frame_rotation(self) -> float:
        """Rotation about y [rad] that takes world directions into the deck's frame."""
        return -float(self.start_object.physical.global_rotation.theta)

    @property
    def in_local_frame(self) -> bool:
        """Whether the deck is written in the local frame: :attr:`local_frame`, else whether the line starts rotated."""
        if self.local_frame is not None:
            return self.local_frame
        return abs(self._frame_rotation()) > 1e-9

    def to_local(self, point) -> np.ndarray:
        """
        Map a world position into the deck's frame: origin at the first element's entrance, along +z.

        Parameters
        ----------
        point: Position | Sequence[float]
            LAURA ``Position`` or ``(x, y, z)``

        Returns
        -------
        np.ndarray
            ``(x, y, z)`` in the deck's frame; unchanged if not :attr:`in_local_frame`
        """
        p = np.asarray(getattr(point, "array", point), dtype=float)
        if not self.in_local_frame:
            return p
        physical = self.start_object.physical
        origin = np.asarray(physical.start.array, dtype=float)
        local = physical.rotation_matrix.T @ (p - origin)
        return np.round(local, 9)

    def local_z(self, point) -> float:
        """z of a world position in the deck's frame (see :meth:`to_local`)."""
        return float(self.to_local(point)[2])

    @property
    def deck_section(self) -> SectionLatticeTranslator:
        """
        The section as written out; in the local frame, a deep copy moved into it.

        Returns
        -------
        SectionLatticeTranslator
        """
        if not self.in_local_frame:
            return self.section
        section = self.section.model_copy(deep=True)
        for element in section.elements.elements.values():
            physical = getattr(element, "physical", None)
            if physical is None or physical.middle is None:
                continue
            x, y, z = self.to_local(physical.middle)
            # a rigid move keeps s (OPAL places by it); unguarded, LAURA re-projects it onto the world trajectory
            physical._syncing = True
            physical.middle = Position(x=x, y=y, z=z)
            physical._syncing = False
            physical.global_rotation.theta += self._frame_rotation()
        return section

    def _apply_collective_settings(self) -> None:
        """
        Take ``csr_enable`` / ``lsc_enable`` / ``csr_bins`` from this line's settings block.

        A stated flag overrides every element; unstated, each element keeps its own
        LAURA setting. A ring defaults CSR off. ``csr_bins``, from here or the LAURA
        section's ``number_of_bins``, is put on every element so all codes bin alike.
        """
        if self.file_block.get("csr_enable") is None and (
            self.closed_geometry or self.periodic
        ):
            self.csr_enable = False
        for flag in ("csr_enable", "lsc_enable"):
            stated = self.file_block.get(flag)
            if stated is not None:
                setattr(self, flag, bool(stated))
        bins = self.file_block.get("csr_bins")
        if bins is None:
            bins = getattr(self._machine_space_charge(), "number_of_bins", None)
        if bins is not None:
            self.csr_bins = int(bins)

    def _apply_radiation_to_section(self) -> None:
        """Push :attr:`radiation` onto LAURA's ``sr_enable``/``isr_enable``."""
        model = self.radiation
        if model is None:
            return
        for element in self.element_objects.values():
            try:
                element.simulation.sr_enable = model != "off"
                element.simulation.isr_enable = model == "quantum"
            except (AttributeError, ValueError):
                pass
        try:
            self.section.sr_enable = model != "off"
            self.section.isr_enable = model == "quantum"
        except (AttributeError, ValueError):
            pass

    @property
    def csr_enable(self) -> bool:
        """
        Whether this line models CSR: as set for the line, else whether any dipole asks for it.

        Setting it puts it on the section and every element.
        """
        if self._csr_enable is not None:
            return self._csr_enable
        return any(
            getattr(getattr(d, "simulation", None), "csr_enable", False)
            for d in self.dipoles
        )

    @csr_enable.setter
    def csr_enable(self, csr: bool) -> None:
        self._csr_enable = csr
        self.section.csr_enable = csr
        for elem in self.element_objects.values():
            try:
                elem.simulation.csr_enable = csr
            except ValueError:
                pass
            except AttributeError:
                pass

    @property
    def csr_bins(self) -> int:
        """
        Number of CSR bins: as set for the line (or the LAURA section's ``number_of_bins``),
        else the most any dipole asks for, else 20.
        """
        if self._csr_bins is not None:
            return self._csr_bins
        bins = [
            getattr(getattr(d, "simulation", None), "csr_bins", None)
            for d in self.dipoles
        ]
        return max((b for b in bins if b), default=20)

    @csr_bins.setter
    def csr_bins(self, csr: int) -> None:
        self._csr_bins = csr
        for elem in self.element_objects.values():
            try:
                elem.simulation.csr_bins = csr
            except ValueError:
                pass
            except AttributeError:
                pass

    @property
    def lsc_enable(self) -> bool:
        """
        Whether this line models LSC: as set for the line, else whether any element asks for it.

        Setting it puts it on the section and every element.
        """
        return self.lsc_in_use if self._lsc_enable is None else self._lsc_enable

    @lsc_enable.setter
    def lsc_enable(self, lsc: bool) -> None:
        self._lsc_enable = lsc
        self.section.lsc_enable = lsc
        for elem in self.element_objects.values():
            try:
                elem.simulation.lsc_enable = lsc
            except ValueError:
                pass
            except AttributeError:
                pass

    @property
    def tw_focusing(self) -> bool:
        """
        Property to get or set the travelling-wave focusing flag. When True
        (the default), TravellingWave cavities get travelling-wave transverse
        focusing in every code; when False they get the
        standing-wave model like any other cavity. Use ``tw_focusing: false``
        in the .def file to use the code's default.
        """
        return self._tw_focusing

    @tw_focusing.setter
    def tw_focusing(self, tw: bool) -> None:
        self._tw_focusing = tw
        self.section.tw_focusing = tw

    @property
    def lsc_in_use(self) -> bool:
        """Whether any element in this lattice actually asks the code for LSC."""
        return any(
            getattr(getattr(elem, "simulation", None), "lsc_enable", False)
            for elem in self.element_objects.values()
        )

    @property
    def wakefield_enable(self) -> bool:
        """Apply cavity structure wakefields; turning it off keeps their definitions."""
        return self._wakefield_enable

    @wakefield_enable.setter
    def wakefield_enable(self, wake: bool) -> None:
        self._wakefield_enable = wake
        self.section.wakefield_enable = wake
        for elem in self.element_objects.values():
            try:
                elem.simulation.wakefield_enable = wake
            except ValueError:
                pass
            except AttributeError:
                pass

    @property
    def lsc_bins(self) -> int:
        """Number of LSC bins."""
        return self._lsc_bins

    @lsc_bins.setter
    def lsc_bins(self, lsc: int) -> None:
        self._lsc_bins = lsc
        self.section.lsc_bins = lsc
        for elem in self.element_objects.values():
            try:
                elem.simulation.lsc_bins = lsc
            except ValueError:
                pass
            except AttributeError:
                pass

    @property
    def turns(self) -> int:
        """How many times this line is tracked; 1 unless the ``tracking`` block says::

            files:
              RING:
                code: elegant
                tracking: {turns: 1000}
        """
        tracking = self.file_block.get("tracking") or {}
        return int(tracking.get("turns", 1))

    @property
    def periodic(self) -> bool:
        """
        Whether to ask the code for the closed (periodic) optics solution.

        Defaults to :attr:`closed_geometry`; the ``tracking`` block overrides it
        either way, e.g. for an injection-mismatch study::

            files:
              RING:
                code: elegant
                tracking: {turns: 1000, periodic: false}
        """
        tracking = self.file_block.get("tracking") or {}
        if "periodic" in tracking:
            return bool(tracking["periodic"])
        return self.closed_geometry

    @property
    def closed_geometry(self) -> bool:
        """Whether LAURA's section ``geometry`` is closed; :attr:`periodic` can override it."""
        geometry = self._machine_geometry()
        return getattr(geometry, "value", geometry) == "closed"

    @property
    def radiation(self) -> str | None:
        """
        Synchrotron-radiation model: ``off``, ``mean`` or ``quantum``; None if not stated.

        ``mean`` gives damping and energy loss; ``quantum`` adds excitation, needed for an
        equilibrium emittance. None leaves each code on its own (differing) default::

            files:
              RING:
                code: xsuite
                tracking: {turns: 100000, radiation: quantum}
        """
        tracking = self.file_block.get("tracking") or {}
        if "radiation" not in tracking:
            return None
        model = tracking["radiation"]
        if model in (None, False):
            return "off"
        return "mean" if model is True else str(model)

    def check_radiation(self, turns_that_matter: int = 10000) -> None:
        """
        Warn when a long lepton ring is tracked with radiation switched off.

        Parameters
        ----------
        turns_that_matter: int
            Turns enough to reach equilibrium with radiation on.
        """
        if self.radiation is not None or not self.periodic:
            return
        if self.radiates_by_default:
            return
        if self.turns < turns_that_matter:
            return
        warn(exceptions.NoRadiationWarning(self.objectname, self.turns))

    @classmethod
    def codes_that_can(cls, flag: str) -> str:
        """
        The codes with ``flag`` set, as the closing sentence of a warning.

        Parameters
        ----------
        flag: str
            A ``supports_*`` class flag.

        Returns
        -------
        str
        """
        from . import framework_lattices  # noqa: F401 -- defines every code's class

        def subclasses(klass):
            for sub in klass.__subclasses__():
                yield sub
                yield from subclasses(sub)

        names = sorted({
            sub.model_fields["code"].default
            for sub in subclasses(FrameworkLattice)
            if sub.__module__.startswith("simba.codes.")
            and getattr(sub, flag, False)
            and sub.model_fields["code"].default
        })
        if not names:
            return "No code can."
        if len(names) == 1:
            return f"{names[0]} is the code that can."
        return f"{', '.join(names[:-1])} and {names[-1]} are the codes that can."

    def check_periodic_supported(self) -> None:
        """Warn when the periodic solution was asked for and this code cannot."""
        if self.periodic and not self.supports_periodic:
            warn(exceptions.PeriodicUnsupportedWarning(
                self.objectname, self.code, self.codes_that_can("supports_periodic")
            ))

    def check_radiation_supported(self) -> None:
        """Warn when :attr:`radiation` was asked for and this code has no switch for it."""
        if self.radiation is None or self.supports_radiation:
            return
        warn(exceptions.RadiationUnsupportedWarning(
            self.objectname, self.code, self.radiation, self.radiates_by_default,
            self.codes_that_can("supports_radiation"),
        ))

    def check_collective_supported(self) -> None:
        """Warn when this line asks for CSR (with a bend in it) or LSC and simba has no switch for them in this code."""
        asked = [
            ("CSR", "supports_csr", self.csr_enable and bool(self.dipoles)),
            ("LSC", "supports_lsc", self.lsc_enable),
        ]
        for effect, flag, on in asked:
            if on and not getattr(self, flag):
                warn(exceptions.CollectiveUnsupportedWarning(
                    self.objectname, self.code, effect, self.codes_that_can(flag)
                ))

    def check_laser_modulation_supported(self) -> None:
        """Warn when a wiggler carries a laser and this code ignores it, or ignores its time profile."""
        heaters = [
            w for w in self.get_element_type("wiggler")
            if getattr(w, "laser", None) is not None and (w.laser.pulse_energy or 0) > 0
        ]
        if heaters and not self.supports_laser_modulation:
            warn(exceptions.LaserModulationUnsupportedWarning(
                self.objectname, self.code, [w.name for w in heaters],
                self.codes_that_can("supports_laser_modulation"),
            ))
            return
        profiled = [w.name for w in heaters if w.laser.field_definition is not None]
        if profiled and not self.supports_laser_time_profile:
            warn(exceptions.LaserTimeProfileUnsupportedWarning(
                self.objectname, self.code, profiled, self.codes_that_can("supports_laser_time_profile")
            ))

    @property
    def space_charge_mode(self) -> str:
        """
        ``charge: space_charge_mode`` from this line's settings block, else from the ``global`` one.

        Lower-cased; ``""`` if neither says, or it says off (:attr:`space_charge_modes_off`)::

            global:
              charge: {space_charge_mode: 3d}
            files:
              L01: {charge: {space_charge_mode: off}}  # wins for L01
        """
        for block in (self.file_block, self.global_settings):
            mode = ((block or {}).get("charge") or {}).get("space_charge_mode")
            if mode is not None:
                mode = str(mode).strip().lower()
                return "" if mode in self.space_charge_modes_off else mode
        return ""

    @space_charge_mode.setter
    def space_charge_mode(self, mode: str) -> None:
        self.file_block.setdefault("charge", {})["space_charge_mode"] = mode

    @property
    def write_turns(self) -> bool:
        """
        Whether a multi-turn run keeps every turn's beams; off by default (see :attr:`bundles_turns`)::

            files:
              RING:
                code: xsuite
                tracking: {turns: 1000, write_turns: true}
        """
        tracking = self.file_block.get("tracking") or {}
        return bool(tracking.get("write_turns", False))

    @property
    def bundles_turns(self) -> bool:
        """
        Whether each screen's file holds every turn (multi-turn with :attr:`write_turns`); see :meth:`write_beam_file`.

        Read one with ``beam.read_beam_file(filename, turn=...)``.
        """
        return self.turns > 1 and self.write_turns

    @property
    def programs(self) -> list:
        """
        Elements whose strength is a program over turn number, from the ``tracking`` block::

            files:
              RING:
                code: elegant
                tracking:
                  turns: 10
                  programs:
                    - element: KICK1
                      turns:  [1, 4, 5]
                      values: [0.0, 1.0e-3, 0.0]
                      interpolation: hold

        See :mod:`simba.modules.device_program`.

        Returns
        -------
        list
            One :class:`~simba.modules.device_program.DeviceProgram` per entry;
            an unreadable entry warns and is dropped.
        """
        tracking = self.file_block.get("tracking") or {}
        entries = tracking.get("programs") or []
        if isinstance(entries, dict):
            entries = [entries]
        programs = []
        for entry in entries:
            try:
                programs.append(DeviceProgram.from_dict(entry))
            except ValueError as error:
                warn(exceptions.UnreadableSettingWarning(self.objectname, error))
        return programs

    def check_programs_supported(self) -> None:
        """Warn when a device program was asked for and this code cannot run one."""
        if not self.programs or self.supports_programs:
            return
        warn(exceptions.ProgramsUnsupportedWarning(
            self.objectname, self.code, [p.element for p in self.programs],
            self.codes_that_can("supports_programs"),
        ))

    @property
    def gradient_parameters(self) -> list:
        """
        The ``ELEMENT:keyword`` entries of ``global: gradients: parameters`` whose element is in this line::

            global:
              gradients:
                parameters: [QUAD1F:k1l, CAV1:phase]
        """
        gradients = self.settings["global"].get("gradients") or {}
        return [p for p in gradients.get("parameters") or [] if p.split(":")[0] in self.elements]

    @property
    def finite_difference_step(self) -> float | None:
        """
        The relative step of :meth:`finite_difference_tangents`, from the file block, or None when off::

            gradients:
              finite_difference: true     # or {step: 1.0e-3}; the default step is 1e-4
        """
        stated = (self.file_block.get("gradients") or {}).get("finite_difference")
        if not stated:
            return None
        return 1e-4 if stated is True else float(stated["step"])

    @property
    def carries_gradients(self) -> bool:
        """This code differentiates its tracking, or this line asks for :meth:`finite_difference_tangents`."""
        return self.supports_gradients or self.finite_difference_step is not None

    def check_gradients_supported(self) -> None:
        """Warn when gradients were asked for in this line and it cannot carry them."""
        if not self.gradient_parameters or self.carries_gradients:
            return
        warn(exceptions.GradientsUnsupportedWarning(
            self.objectname, self.code, self.gradient_parameters,
            self.codes_that_can("supports_gradients"),
        ))

    def check_incoming_tangents(self, n_particles: int) -> None:
        """
        Drop :attr:`incoming_tangents`, with a warning, where this code cannot carry them on,
        and refuse the input steps they cannot follow.

        Parameters
        ----------
        n_particles: int
            Particles in the input beam file, which the tangents must match row for row.

        Raises
        ------
        :class:`~simba.exceptions.GradientChainError`
            On sampling, rematching, or a tangent that does not match the beam.
        """
        if self.incoming_tangents is None:
            return
        if not self.carries_gradients:
            warn(exceptions.GradientsUnsupportedWarning(
                self.objectname, self.code, self.incoming_tangents["parameters"],
                self.codes_that_can("supports_gradients"),
            ))
            self.incoming_tangents = None
            return
        if int(self.sample_interval) > 1:
            raise exceptions.GradientChainError(self.objectname, "it samples the beam (sample_interval)")
        if any(v for plane in self.initial_twiss.values() for v in plane.values()):
            raise exceptions.GradientChainError(self.objectname, "it rematches the beam to input: twiss")
        if len(self.incoming_tangents["tangent"]) != n_particles:
            raise exceptions.GradientChainError(
                self.objectname,
                f"its {n_particles} particles do not match the {len(self.incoming_tangents['tangent'])} "
                "the tangents were computed for",
            )

    def resume_tangents(self, filepath: str, values: dict, upstream: list) -> Dict | None:
        """
        The tangent saved with the input beam by the run that wrote it, for the first line
        :meth:`~simba.framework.Framework.track` runs; see :func:`~simba.modules.gradients.saved_tangent`.

        Parameters
        ----------
        filepath: str
            The input beam file.
        values: dict
            ``ELEMENT:keyword`` -> value now, for every gradient parameter in the machine.
        upstream: list
            The gradient parameters in the lines that feed this one, which the saved tangent should carry.

        Warns
        -----
        :class:`~simba.exceptions.GradientsNotResumedWarning`
            If the saved tangent lacks some of ``upstream``, or there is none.
        :class:`~simba.exceptions.StaleGradientsWarning`
            If the beam was tracked with other values.
        """
        saved = saved_tangent(filepath)
        missing = [p for p in upstream if saved is None or p not in saved["parameters"]]
        if missing:
            warn(exceptions.GradientsNotResumedWarning(self.objectname, saved and saved["file"], missing))
        if saved is None:
            return None
        changed = {
            p: (old, values[p]) for p, old in zip(saved["parameters"], saved["values"])
            if p in values and not np.isclose(old, values[p], rtol=1e-12, atol=0)
        }
        if changed:
            warn(exceptions.StaleGradientsWarning(self.objectname, saved["file"], changed))
        return saved

    def finite_difference_tangents(self) -> None:
        """
        Carry gradients through a code that cannot differentiate (:attr:`finite_difference_step`),
        by re-running the line in a scratch directory nudged either side along each column:
        every input particle along its :attr:`incoming_tangents` for an upstream parameter, the
        parameter itself for one of this line's :attr:`gradient_parameters`.

        Each pair of runs gives its column at every beam file the line writes and along its
        Twiss, through a reference that follows the beam and through collective effects, so
        long as the code's output is smooth. With the real run in the middle, each pair is also
        checked for a jump or kink: the second difference must be small next to the first.

        The tangents at each beam file go on to the line that reads it
        next, and with the Twiss ones to ``<line>_gradients.<code>.hdf5``.

        Raises
        ------
        :class:`~simba.exceptions.GradientChainError`
            If a run loses particles or changes its Twiss sampling, or the line tracks more
            than one turn.

        Warns
        -----
        :class:`~simba.exceptions.GradientNotSmoothWarning`
            For each column whose output is not smooth at this step.
        """
        from .modules import twiss as rtf
        step = self.finite_difference_step
        local = self.gradient_parameters
        if step is None or self.supports_gradients or not (local or self.incoming_tangents):
            return
        if self.turns > 1:
            raise exceptions.GradientChainError(self.objectname, "finite differences follow only one turn")
        subdir = self.global_parameters["master_subdir"]
        names = [e.name for e in self.screens_and_markers_and_bpms if e.name not in (self.start, self.end)]
        names = [name for name in names + [self.end] if os.path.isfile(self.output_beam_file(name))]

        def outputs(line, directory):
            beams = {name: self.lab_particles(line.output_beam_file(name)) for name in names}
            twiss = rtf.load_directory(directory, preglob=line.objectname)
            twiss = {k: np.asarray(v.val) for k, v in dict(twiss).items() if isinstance(v, rtf.TwissParameter)}
            twiss = {k: v for k, v in twiss.items() if len(v) and v.dtype.kind in "fi"}
            return beams, twiss, {k: twiss.pop(k, np.array([])) for k in ("s", "z")}

        *real, grid = outputs(self, subdir)
        scratch = tempfile.mkdtemp(dir=subdir)

        def rerun(shift=None, parameter=None, value=None):
            line = deepcopy(self)
            line.global_parameters["master_subdir"] = scratch
            line.global_parameters["tangents"] = {}
            line.set_prefix(self.prefix)
            line._input_shift = shift
            if parameter is not None:
                name, key = parameter.split(":")
                set_deep_attr(line.elements[name], key, value)
            with catch_warnings():
                simplefilter("ignore")  # the real run has warned already
                line.pre_process()
                line.write()
                line.run()
                line.post_process()
            beams, twiss, sampling = outputs(line, scratch)
            if any(len(beams[name]) != len(real[0][name]) for name in names):
                raise exceptions.GradientChainError(self.objectname, "it loses particles")
            if np.shape(sampling["s"]) != np.shape(grid["s"]):
                raise exceptions.GradientChainError(self.objectname, "its Twiss sampling moves")
            return beams, twiss

        def derivative(h, column, **plus_minus):
            plus, minus = (rerun(**{k: v[i] for k, v in plus_minus.items()}) for i in (0, 1))
            rough = [
                k for p, m, r in zip(plus, minus, real) for k in p
                # smooth: f(h) - 2 f(0) + f(-h) ~ f'' h^2, well below f(h) - f(-h) ~ 2 f' h;
                # the floor is round-off in values this large
                if np.any(np.abs(p[k] - 2 * r[k] + m[k]).max(0)
                          > 1e-2 * np.abs(p[k] - m[k]).max(0) + 1e-9 * np.abs(r[k]).max(0))
            ]
            if rough:
                warn(exceptions.GradientNotSmoothWarning(self.objectname, column, rough))
            return [{k: (p[k] - m[k]) / (2 * h) for k in p} for p, m in zip(plus, minus)]

        try:
            columns = []
            if self.incoming_tangents is not None:
                spread = np.std(self.lab_particles(
                    self.read_input_file(self.prefix, self.input_particle_definition, read_file=False)
                ), axis=0)
                for column, direction in zip(
                    self.incoming_tangents["parameters"], np.moveaxis(self.incoming_tangents["tangent"], -1, 0)
                ):
                    # the largest nudge is step times its coordinate's spread
                    scale = np.max(np.abs(direction) / spread)
                    h = step / scale if scale else 1.0
                    columns.append(derivative(h, column, shift=(h * direction, -h * direction)))
            values = []
            for parameter in local:
                name, key = parameter.split(":")
                value = float(reduce(getattr, key.split("."), self.elements[name]))
                h = step * max(abs(value), 1.0)
                values.append(value)
                columns.append(derivative(h, parameter, parameter=(parameter, parameter), value=(value + h, value - h)))
        finally:
            shutil.rmtree(scratch)
        beams, twiss = ({k: np.stack([c[i][k] for c in columns], -1) for k in columns[0][i]} for i in (0, 1))
        incoming = self.incoming_tangents or {"parameters": [], "values": []}
        parameters = list(incoming["parameters"]) + local
        values = list(incoming["values"]) + values
        for name in names:
            # for the line that reads this file next; see check_incoming_tangents
            self.global_parameters.get("tangents", {})[os.path.abspath(self.output_beam_file(name))] = {
                "parameters": parameters, "values": values, "tangent": beams[name],
            }
        write_gradients(
            f"{subdir}/{self.objectname}_gradients.{self.code}.hdf5",
            parameters,
            values,
            {**twiss, **grid},
            {self.output_basename(name): beams[name] for name in names},
            code=self.code,
            lattice=self.objectname,
            coordinates=list(lab_coordinates),
            method="finite_difference",
        )

    @staticmethod
    def lab_particles(filename: str) -> np.ndarray:
        """An openPMD beam file's particles as an (n, 6) array of :data:`~simba.modules.gradients.lab_coordinates`."""
        beam = rbf.Beam()
        rbf.openpmd.read_openpmd_beam_file(beam, filename)
        return lab_array(beam)

    def check_programs_fit(self) -> None:
        """Warn about knots past the last turn, or a non-zero last knot held for the rest of the run."""
        for program in self.programs:
            if program.last_turn > self.turns:
                warn(exceptions.ProgramOverrunWarning(
                    self.objectname, program.element, program.last_turn, self.turns
                ))
            elif program.last_turn < self.turns and program.values[-1]:
                warn(exceptions.ProgramHeldWarning(
                    self.objectname, program.element, program.last_turn,
                    program.values[-1], self.turns - program.last_turn,
                ))

    @property
    def ramp(self) -> EnergyRamp | None:
        """
        The reference momentum over turn number, from the ``tracking`` block::

            files:
              RING:
                code: xsuite
                tracking:
                  turns: 2000
                  ramp:
                    turns: [1, 1000]
                    momentum: [1.0e9, 2.0e9]

        See :mod:`simba.modules.energy_ramp`.

        Returns
        -------
        :class:`~simba.modules.energy_ramp.EnergyRamp` | None
            None if there is none; an unreadable ramp warns and is ignored.
        """
        tracking = self.file_block.get("tracking") or {}
        entry = tracking.get("ramp")
        if not entry:
            return None
        try:
            return EnergyRamp.from_dict(entry)
        except ValueError as error:
            warn(exceptions.UnreadableSettingWarning(self.objectname, error))
            return None

    @property
    def ramped(self) -> bool:
        """Whether this run ramps: a :attr:`ramp`, a code that supports one, and more than one turn."""
        return self.supports_ramp and self.turns > 1 and self.ramp is not None

    @property
    def fixed_reference(self) -> bool:
        """
        Whether the reference momentum is the line's own (under a :attr:`ramp`, or in a ring) rather than the beam's.

        Cavities then accelerate particles but leave the reference alone.
        """
        return self.ramped or self.periodic or self.closed_geometry

    def _apply_fixed_reference_to_section(self) -> None:
        """Push :attr:`fixed_reference` onto LAURA's cavity ``change_p0``."""
        if not self.fixed_reference:
            return
        for element in self.element_objects.values():
            simulation = getattr(element, "simulation", None)
            if simulation is not None and "change_p0" in type(simulation).model_fields:
                simulation.change_p0 = 0

    @property
    def rest_energy(self) -> float:
        """The beam's rest energy in eV; for a beam of several species, the tracked (primary) one's."""
        beam = (self.global_parameters or {}).get("beam")
        if beam is not None and getattr(beam, "is_mixed", False):
            return rbf.SPECIES[beam.species][0] * constants.speed_of_light**2 / constants.elementary_charge
        for name, scale in (
            ("particle_rest_energy_eV", 1.0),
            ("particle_mass", constants.speed_of_light**2 / constants.elementary_charge),
        ):
            value = getattr(beam, name, None) if beam is not None else None
            value = getattr(value, "val", value)
            if value is not None and np.size(value):
                return float(np.mean(value)) * scale
        return constants.m_e * constants.speed_of_light**2 / constants.elementary_charge

    @property
    def reference_charge(self) -> int:
        """The tracked species' charge, in units of e; for a beam of several species, the primary one's."""
        beam = (self.global_parameters or {}).get("beam")
        if beam is not None and getattr(beam, "is_mixed", False):
            return rbf.SPECIES[beam.species][1]
        charge = getattr(getattr(beam, "particle_charge", None), "val", None)
        if charge is not None and np.size(charge):
            sign = int(np.sign(np.mean(charge)))
            if sign:
                return sign
        return -1

    def rigidity(self, p0c: float) -> float:
        """Rigidity ``p / q`` [T*m] at `p0c` [eV/c], negative for electrons."""
        return p0c / (speed_of_light * self.reference_charge)

    def check_species(self) -> None:
        """
        Refuse a neutral beam, and anything but electrons if :attr:`electrons_only`.

        Raises
        ------
        :class:`~simba.exceptions.NeutralSpeciesError`
            If the tracked species has no charge (photons, chosen by ``input: species``).
        :class:`~simba.exceptions.WrongSpeciesError`
            If the beam's rest energy or charge is not an electron's.
        """
        species = self.global_parameters["beam"].species
        if rbf.SPECIES.get(species, (None, 1))[1] == 0:
            raise exceptions.NeutralSpeciesError(self.objectname, self.code, species)
        if not self.electrons_only:
            return
        electron = constants.m_e * constants.speed_of_light**2 / constants.elementary_charge
        if self.reference_charge != -1 or not np.isclose(self.rest_energy, electron, rtol=1e-6):
            raise exceptions.WrongSpeciesError(
                self.objectname, self.code, self.rest_energy, self.reference_charge
            )

    def check_other_species(self) -> None:
        """
        Decide what happens to the other charged species in the input.

        * ``input: species`` set: only that one is tracked, and the other charged
          species are dropped (:class:`~simba.exceptions.SpeciesDroppedWarning`).
        * otherwise, if :attr:`tracks_multiple_species`: they are kept, to be merged
          into the tracked beam by :meth:`merge_other_species`.
        * otherwise: refused, because carrying them through untracked
          (:meth:`carry_other_species`) is fine for photons, but charged particles
          would have been steered by the magnets.

        Raises
        ------
        :class:`~simba.exceptions.MultipleSpeciesError`
            In the last case.
        """
        charged = _charged_species(getattr(self, "_carried_species", None))
        if not charged:
            return
        tracked = self.global_parameters["beam"].species
        if (self.file_block.get("input") or {}).get("species") is not None:
            warn(exceptions.SpeciesDroppedWarning(self.objectname, tracked, charged))
            self._carried_species = {
                n: b for n, b in self._carried_species.items() if n not in charged
            }
        elif not self.tracks_multiple_species:
            raise exceptions.MultipleSpeciesError(self.objectname, self.code, tracked, charged)

    def merge_other_species(self) -> list:
        """
        Merge the carried charged species into the tracked beam, for a code that
        :attr:`tracks_multiple_species`; they then leave the carried set.

        Returns
        -------
        list
            The species merged.
        """
        carried = getattr(self, "_carried_species", None)
        charged = _charged_species(carried) if self.tracks_multiple_species else []
        if not charged:
            return []
        beam = self.global_parameters["beam"]
        beam.absorb([self._carried_species[n] for n in charged])
        self._carried_species = {n: b for n, b in self._carried_species.items() if n not in charged}
        return charged

    def ramp_p0c(self, turn: int) -> float | None:
        """
        The reference momentum on ``turn`` under :attr:`ramp`.

        Parameters
        ----------
        turn: int
            Turn number, 1-based.

        Returns
        -------
        float | None
            ``p0c`` in eV, or None unless this run is :attr:`ramped`.
        """
        if not self.ramped:
            return None
        return self.ramp.p0c_at(turn, self.rest_energy)

    def ramp_clock(self, pass_length: float | None = None):
        """
        Seconds at the start of each turn of a ramped run.

        Parameters
        ----------
        pass_length: float | None
            Length of one pass in metres; this line's length if not given.

        Returns
        -------
        :class:`~simba.modules.energy_ramp.RampClock` | None
            None unless this run is :attr:`ramped`.
        """
        if not self.ramped:
            return None
        if pass_length is None:
            pass_length = self.pass_length
        return self.ramp.clock(
            self.turns, pass_length, self.rest_energy, self.passes_per_turn
        )

    @property
    def rf_mode(self) -> str:
        """
        How the RF keeps time from pass to pass, the same in every code::

            files:
              RING:
                code: madx
                tracking:
                  turns: 1000
                  rf: follow    # or fixed

        ``follow`` (default) scales each cavity's frequency with the reference speed;
        ``fixed`` keeps it constant. See :func:`~simba.modules.energy_ramp.rf_phase_slip`
        and :meth:`rf_phase_corrections`.

        Returns
        -------
        str
            ``follow`` or ``fixed``; anything else warns and is ``follow``.
        """
        tracking = self.file_block.get("tracking") or {}
        mode = str(tracking.get("rf", "follow")).lower()
        if mode not in RF_MODES:
            warn(exceptions.UnknownRFModeWarning(self.objectname, mode, RF_MODES))
            return "follow"
        return mode

    def pass_p0c(self) -> np.ndarray:
        """
        The reference momentum on every pass: the :attr:`ramp`'s, else :attr:`reference_p0c`; see :attr:`reference_clock`.

        Returns
        -------
        np.ndarray
            ``turns * passes_per_turn`` values of ``p0c``, in eV.
        """
        clock = getattr(self, "_reference_clock", None)
        if clock is not None:
            return clock[3]
        passes = self.turns * self.passes_per_turn
        if self.ramped:
            return self.ramp.p0c_per_pass(
                self.turns, self.rest_energy, self.passes_per_turn
            )[:passes]
        return np.full(passes, self.reference_p0c)

    def _input_mean(self, coord: str) -> float:
        """The incoming beam's mean ``coord`` as :meth:`load_input_beam` read it; else the current beam's."""
        if self._input_reference is not None and coord in self._input_reference:
            return self._input_reference[coord]
        beam = self.global_parameters["beam"]
        return float(np.mean(getattr(beam, coord).val))

    @property
    def plasma_box_origin(self) -> float:
        """
        Lattice ``z`` placed at the origin of a co-moving plasma-code box
        (Wake-T ``xi = 0``, FBPIC ``z = 0``), which plasma and laser positions
        are given relative to.

        The incoming beam's reference particle if it has one; otherwise its
        charge-weighted mean ``z``, so a light bunch carried by many
        macroparticles (electrons injected in an earlier stage, say) does not
        drag the box away from the driver.
        """
        if self._input_particle is not None:
            return self._input_particle["z"]
        beam = self.global_parameters["beam"]
        charge = np.abs(np.asarray(beam.particles.charge.val, dtype=float))
        return float(np.average(np.asarray(beam.z.val, dtype=float), weights=charge))

    @property
    def design_p0c(self) -> float | None:
        """
        A ring's design ``p0c`` in eV, from its section's ``reference_energy``.

        None on an open line, under a :attr:`ramp`, or when the section does not say.
        """
        if self.ramped or not (self.periodic or self.closed_geometry):
            return None
        energy = self._machine_reference_energy()
        if energy is None:
            return None
        return float(np.sqrt(energy**2 - self.rest_energy**2))

    @property
    def reference_p0c(self) -> float:
        """The reference ``p0c`` in eV: :attr:`design_p0c` if any, else the incoming mean ``cp`` before :meth:`sample_beam`."""
        design = self.design_p0c
        if design is not None:
            return design
        return self._input_mean("cp")

    @property
    def reference_energy(self) -> float:
        """Total energy of a particle at :attr:`reference_p0c`, in eV."""
        return float(np.hypot(self.reference_p0c, self.rest_energy))

    @property
    def reference_t0(self) -> float:
        """
        The time the reference particle enters, in s, which cavities are phased to.

        On an open line, the incoming mean ``t`` before sampling. With a
        :attr:`fixed_reference`, where the mean would absorb an injection timing
        error, the ``tracking`` setting comes first::

            files:
              RING:
                tracking:
                  reference_t0: 1.0e-9   # s

        then the beam's reference particle, if it has one, then the mean.
        """
        if self.fixed_reference:
            tracking = self.file_block.get("tracking") or {}
            if tracking.get("reference_t0") is not None:
                return float(tracking["reference_t0"])
            if self._input_particle is not None:
                return self._input_particle["t"]
        return self._input_mean("t")

    @property
    def reference_z0(self) -> float:
        """
        The reference particle's ``z`` as it enters, in m, following :attr:`reference_t0`.

        A ``reference_t0`` setting shifts the mean ``z`` by the distance the reference travels in between.
        """
        if self.fixed_reference:
            tracking = self.file_block.get("tracking") or {}
            if tracking.get("reference_t0") is not None:
                beta0 = beta_from_p0c(self.reference_p0c, self.rest_energy)
                return self._input_mean("z") + beta0 * speed_of_light * (
                    self._input_mean("t") - self.reference_t0
                )
            if self._input_particle is not None:
                return self._input_particle["z"]
        return self._input_mean("z")

    def pass_beta0(self) -> float | np.ndarray:
        """
        Reference speed over ``c`` on every pass; see :meth:`pass_p0c`.

        Returns
        -------
        np.ndarray
            ``turns * passes_per_turn`` values.
        """
        return beta_from_p0c(self.pass_p0c(), self.rest_energy)

    def pass_index(self, turn: int, sector: int = 1) -> int:
        """0-based index of pass ``sector`` of ``turn``, both 1-based; see :attr:`passes_per_turn`."""
        return (turn - 1) * self.passes_per_turn + sector - 1

    def last_pass(self, turn: int) -> int:
        """0-based index of the last pass of ``turn`` (1-based), on which its outputs are recorded."""
        return turn * self.passes_per_turn - 1

    @property
    def uses_reference_clock(self) -> bool:
        """Whether every code reports ``t`` on :meth:`reference_time`."""
        return self.fixed_reference

    def reset_reference_clock(self) -> None:
        """Fix :meth:`reference_time` for this run, from the beam just read."""
        self._reference_clock = None
        beam = (self.global_parameters or {}).get("beam")
        t = getattr(getattr(beam, "t", None), "val", None)
        if t is None or not np.size(t):
            return
        p0c = self.pass_p0c()
        beta0 = beta_from_p0c(p0c, self.rest_energy)
        starts = np.concatenate(
            ([0.0], np.cumsum(self.pass_length / (beta0 * speed_of_light)))
        )
        self._reference_clock = (self.reference_t0, starts, beta0, p0c)

    @property
    def reference_clock(self) -> tuple:
        """
        ``(t0, starts, beta0, p0c)``: :attr:`reference_t0`, then per pass its start after ``t0``,
        reference speed over ``c`` and momentum in eV; see :meth:`reference_time`.
        """
        if self._reference_clock is None:
            self.reset_reference_clock()
        return self._reference_clock

    def reference_time(self, s: float, pass_index: int = 0) -> float:
        """
        Absolute time the reference particle reaches ``s`` on a pass.

        ``T_j(s) = t0 + sum_{k<j} C / (beta_k c) + s / (beta_j c)``, with ``t0`` the
        :attr:`reference_t0`, ``C`` the pass length and ``beta_k`` from :meth:`pass_beta0`.
        The same for all codes; :meth:`time_to_native` converts to the code's own.

        Parameters
        ----------
        s: float
            Metres from the lattice entrance, within the pass.
        pass_index: int
            0-based pass; see :meth:`pass_index`.

        Returns
        -------
        float
            Seconds.
        """
        t0, starts, beta0, _ = self.reference_clock
        return float(t0 + starts[pass_index] + s / (beta0[pass_index] * speed_of_light))

    def pass_start_times(self) -> np.ndarray:
        """
        The absolute time each pass starts, on :meth:`reference_time`.

        Returns
        -------
        np.ndarray
            ``turns * passes_per_turn`` values, in seconds.
        """
        t0, starts, _, _ = self.reference_clock
        return t0 + starts[: self.turns * self.passes_per_turn]

    @staticmethod
    def pass_staircase(starts, values) -> tuple:
        """
        A per-pass table against time, flat for a quarter pass either side of each pass's start.

        So a bunch off the reference still reads its own pass's value.

        Parameters
        ----------
        starts: array-like
            Seconds at the start of each pass.
        values: array-like
            One per pass.

        Returns
        -------
        tuple
            ``(times, values)``, two knots per pass.
        """
        starts = np.asarray(starts, dtype=float)
        periods = np.diff(starts) if len(starts) > 1 else np.ones(1)
        before = np.concatenate(([periods[0]], periods))
        after = np.append(periods, periods[-1])[: len(starts)]
        times, table = [], []
        for start, back, ahead, value in zip(starts, before, after, values):
            times += [start - back / 4, start + ahead / 4]
            table += [value, value]
        return times, table

    @classmethod
    def native_time_scale(cls, beta0: float) -> float | None:
        """
        ``scale`` in ``native = scale * (t - reference_time)``, for the code's :attr:`native_time`.

        Parameters
        ----------
        beta0: float
            Reference speed over ``c``.

        Returns
        -------
        float | None
            None if the code's own ``t`` is already absolute (elegant's is).
        """
        return None

    def time_from_native(
        self, native, s: float, pass_index: int, beta0=None
    ) -> np.ndarray:
        """
        Absolute ``t`` from the code's own time coordinate.

        Parameters
        ----------
        native: array-like
            The code's coordinate, in :attr:`native_time` units.
        s: float
            Metres from the lattice entrance, within the pass.
        pass_index: int
            0-based pass.
        beta0: float | array-like | None
            Reference speed over ``c``, per particle if the code has it;
            defaults to the pass's from :attr:`reference_clock`.

        Returns
        -------
        np.ndarray
            Seconds.
        """
        if beta0 is None:
            beta0 = self.reference_clock[2][pass_index]
        scale = self.native_time_scale(beta0)
        native = np.asarray(native, dtype=float)
        if scale is None:
            return native
        return self.reference_time(s, pass_index) + native / scale

    def time_to_native(self, t, s: float, pass_index: int, beta0=None) -> np.ndarray:
        """The code's own time coordinate from absolute ``t``; the inverse of :meth:`time_from_native`."""
        if beta0 is None:
            beta0 = self.reference_clock[2][pass_index]
        scale = self.native_time_scale(beta0)
        t = np.asarray(t, dtype=float)
        if scale is None:
            return t
        return scale * (t - self.reference_time(s, pass_index))

    def native_times(self, beam, element: str | None = None, turn: int | None = None):
        """
        Each particle's time in the code's own coordinate, for a beam this line wrote.

        Parameters
        ----------
        beam: :class:`~simba.modules.beams.Beam`
            A beam this line wrote.
        element: str | None
            Where; defaults to the end of the line.
        turn: int | None
            Defaults to the beam's own ``turn``, else 1.

        Returns
        -------
        np.ndarray
            In :attr:`native_time` units.
        """
        element = element or self.end
        if turn is None:
            turn = getattr(beam, "turn", None) or 1
        s = self.get_s_values(as_dict=True)[element]
        return self.time_to_native(beam.t.val, s, self.last_pass(turn))

    def accelerating_cavities(self) -> dict:
        """
        This line's accelerating cavities, excluding deflecting and crab cavities.

        Returns
        -------
        dict
            The elements, by name.
        """
        cavities = {}
        for name, element in self.elements.items():
            hardware = str(getattr(element, "hardware_type", "") or "").lower()
            if "cavity" not in hardware or "deflect" in hardware or "crab" in hardware:
                continue
            cavities[name] = element
        return cavities

    def live_cavities(self) -> dict:
        """The :meth:`accelerating_cavities` with a voltage and a frequency, so whose phase matters."""
        return {
            name: element
            for name, element in self.accelerating_cavities().items()
            if self.cavity_voltage(element)
            and getattr(getattr(element, "cavity", None), "frequency", None)
        }

    def rf_phase_corrections(self) -> dict:
        """
        Phase moves per cavity and pass so this code runs :attr:`rf_mode`.

        The :attr:`rf_mode` slip less the :attr:`native_rf` slip, both from
        :func:`~simba.modules.energy_ramp.rf_phase_slip`.

        Returns
        -------
        dict
            Radians, one per pass, by cavity name; empty when nothing needs moving.

        Warns
        -----
        :class:`~simba.exceptions.RFPhasesUnsupportedWarning`
            If corrections are needed and this code cannot make them.
        """
        passes = self.turns * self.passes_per_turn
        cavities = self.live_cavities()
        if passes <= 1 or not cavities:
            return {}
        beta0 = self.pass_beta0()
        s_in = self.get_s_values(as_dict=True, at_entrance=True)
        s_out = self.get_s_values(as_dict=True)
        corrections = {}
        for name, element in cavities.items():
            frequency = element.cavity.frequency
            s = 0.5 * (s_in[name] + s_out[name])
            args = (float(frequency), s, self.pass_length, beta0)
            correction = wrap_phase(
                rf_phase_slip(self.rf_mode, *args) - self.native_rf_slip(*args)
            )
            if np.max(np.abs(correction)) > 1e-4:
                corrections[name] = correction
        if corrections and self.native_rf is None:
            warn(exceptions.RFPhasesUnsupportedWarning(
                self.objectname, self.rf_mode, corrections, self.code
            ))
            return {}
        return corrections

    def native_rf_slip(self, frequency, s, pass_length, beta0) -> np.ndarray:
        """The phase this code's own RF slips by; :func:`~simba.modules.energy_ramp.rf_phase_slip` of :attr:`native_rf`."""
        return rf_phase_slip(
            self.native_rf or "synchronous", frequency, s, pass_length, beta0
        )

    def cavity_phase(self, name: str) -> float | None:
        """
        A cavity's current phase in the code's units (:attr:`rf_phase_per_radian`), for :meth:`apply_rf_phases`.

        Overridden by the codes that move phases pass by pass.

        Parameters
        ----------
        name: str
            Cavity name, as simba names it.

        Returns
        -------
        float | None
            None if the code's lattice has no such cavity.
        """
        return None

    def set_cavity_phase(self, name: str, phase: float) -> None:
        """Set a cavity's phase in the code's own units; the inverse of :meth:`cavity_phase`."""
        raise NotImplementedError(
            f"{self.code} reads cavity phases but cannot set them"
        )

    def rf_phase_shifts(self, correction) -> np.ndarray:
        """An :meth:`rf_phase_corrections` entry in the code's phase units and sign convention."""
        return self.rf_phase_sign * self.rf_phase_per_radian * np.asarray(correction)

    def begin_rf_phases(self) -> dict:
        """
        Store and return this run's :meth:`rf_phase_corrections`, forgetting phases read on earlier runs.
        """
        self._rf_corrections = self.rf_phase_corrections()
        self._rf_phase0 = {}
        return self._rf_corrections

    def apply_rf_phases(self, pass_index: int | None) -> None:
        """
        Move each cavity's phase for ``pass_index``; see :meth:`rf_phase_corrections`.

        Shifts are from the phase first read by :meth:`cavity_phase`.

        Parameters
        ----------
        pass_index: int | None
            0-based pass (:meth:`pass_index`); None restores the given phases.
        """
        if not self._rf_corrections:
            return
        for name, correction in self._rf_corrections.items():
            if name not in self._rf_phase0:
                phase = self.cavity_phase(name)
                if phase is None:
                    continue
                self._rf_phase0[name] = phase
            shift = 0.0 if pass_index is None else self.rf_phase_shifts(correction)[pass_index]
            self.set_cavity_phase(name, self._rf_phase0[name] + shift)

    def run_turns(self, track_pass, start_turn=None) -> None:
        """
        Turn loop for codes SIMBA drives a pass at a time, restoring turn 1 after (:meth:`end_turns`).

        Parameters
        ----------
        track_pass: callable
            ``track_pass(turn, pass_index, name_turn, record)`` tracks one pass;
            ``record`` is True on the last pass of a turn :meth:`output_turns` keeps.
        start_turn: callable, optional
            ``start_turn(turn)``, called once a turn's programs are set.
        """
        wanted = dict(self.output_turns())
        self.begin_rf_phases()
        passes = self.passes_per_turn
        try:
            for turn in range(1, self.turns + 1):
                key = turn if self.turns > 1 else None
                self.apply_programs(turn)
                if start_turn is not None:
                    start_turn(turn)
                for sector in range(1, passes + 1):
                    index = self.pass_index(turn, sector)
                    self.apply_rf_phases(index)
                    track_pass(
                        turn, index, wanted.get(key), sector == passes and key in wanted
                    )
        finally:
            self.end_turns()

    def end_turns(self) -> None:
        """Restore every cavity phase as given and every program to turn 1."""
        self.apply_rf_phases(None)
        missing = set(self._rf_corrections or {}) - set(self._rf_phase0 or {})
        if missing:
            warn(exceptions.MissingCavitiesWarning(self.objectname, missing, self.code))
        if self.turns > 1:
            self.apply_programs(1)

    @property
    def rf_voltage(self) -> float:
        """Total accelerating cavity amplitude on one turn, in volts, ignoring phase."""
        total = sum(
            self.cavity_voltage(element)
            for element in self.accelerating_cavities().values()
        )
        return total * self.passes_per_turn

    @staticmethod
    def cavity_voltage(element) -> float:
        """A cavity's ``|field_amplitude|`` in volts, or 0 if it has none."""
        simulation = getattr(element, "simulation", None)
        try:
            amplitude = simulation.resolved("field_amplitude")
        except (AttributeError, TypeError, ValueError):
            amplitude = getattr(simulation, "field_amplitude", 0.0)
        return abs(float(amplitude or 0.0))

    def check_ramp(self) -> None:
        """Warn about a ramp this run will not track as written; beam checks are in :meth:`check_ramp_beam`."""
        ramp = self.ramp
        if ramp is None:
            return
        if not self.supports_ramp:
            warn(exceptions.RampUnsupportedWarning(
                self.objectname, self.code, self.codes_that_can("supports_ramp")
            ))
            return
        if self.turns <= 1:
            warn(exceptions.RampOneTurnWarning(self.objectname))
            return
        if ramp.last_turn > self.turns:
            warn(exceptions.RampOverrunWarning(self.objectname, ramp.last_turn, self.turns))

    def check_design_energy(self) -> None:
        """Warn when a ring's beam enters more than 1 % from its :attr:`design_p0c`."""
        design = self.design_p0c
        if design is None or self._input_reference is None:
            return
        entering = self._input_mean("cp")
        if abs(entering / design - 1) > 1e-2:
            warn(exceptions.OffDesignEnergyWarning(self.objectname, design, entering))

    def check_ramp_beam(self) -> None:
        """Warn if the input beam is off the ramp's start, the RF is too weak to follow it,
        or, with ``rf: follow``, a cavity is off a whole harmonic at injection."""
        if not self.ramped:
            return
        ramp = self.ramp
        beam = (self.global_parameters or {}).get("beam")
        if beam is None:
            return
        rest_energy = self.rest_energy
        start = ramp.p0c_at(1, rest_energy)
        entering = self._input_mean("cp")
        if entering and abs(start / entering - 1) > 1e-3:
            warn(exceptions.OffRampWarning(self.objectname, start, entering))
        if self.rf_mode == "follow":
            beta = start / np.hypot(start, rest_energy)
            period = self.passes_per_turn * self.pass_length / (beta * speed_of_light)
        for name, element in self.live_cavities().items() if self.rf_mode == "follow" else ():
            harmonic = float(element.cavity.frequency) * period
            if abs(harmonic - round(harmonic)) > 1e-4:  # 0.036 degrees a turn
                warn(exceptions.OffHarmonicWarning(self.objectname, name, harmonic))
        needed = float(np.max(np.abs(ramp.energy_gain_per_turn(self.turns, rest_energy))))
        if not needed:
            return
        voltage = self.rf_voltage
        if not voltage:
            warn(exceptions.RampWithoutRFWarning(self.objectname))
        elif needed > voltage:
            warn(exceptions.RampTooSteepWarning(self.objectname, needed, voltage))

    @property
    def pass_length(self) -> float:
        """Length of one pass of this line, in metres."""
        return float(
            self.machine.get_elements_s_pos(end=self.end)[self.end] - self.entrance_s
        )

    @property
    def revolution_period(self) -> float:
        """Seconds per turn, ``passes_per_turn * C / (beta0 * c)``, or 0.0 without a beam."""
        beam = (self.global_parameters or {}).get("beam")
        if beam is None:
            return 0.0
        beta = float(np.mean(beam.beta_gamma) / np.mean(beam.gamma))
        if not beta:
            return 0.0
        return self.passes_per_turn * self.pass_length / (beta * speed_of_light)

    def program_is_vertical(self, name: str) -> bool:
        """Whether element ``name``'s ``hardware_type`` marks it vertical."""
        element = self.elements.get(name)
        hardware = str(getattr(element, "hardware_type", "") or "")
        return hardware.lower().startswith("vertical")

    def program_attribute(self, program, element_type: str | None) -> str | None:
        """
        The attribute ``program`` sets: its ``parameter``, else :attr:`program_attributes` for the element's plane.

        Parameters
        ----------
        program: :class:`~simba.modules.device_program.DeviceProgram`
        element_type: str | None
            The programmed element's type, as this code names it.

        Returns
        -------
        str | None
            None if there is none to set.
        """
        if element_type is None:
            warn(exceptions.ProgramMissingElementWarning(
                self.objectname, program.element, self.code
            ))
            return None
        if program.parameter is not None:
            return program.parameter
        planes = self.program_attributes.get(element_type)
        if planes is None:
            warn(exceptions.ProgramNoAttributeWarning(
                self.objectname, program.element, self.code, element_type
            ))
            return None
        return planes[1] if self.program_is_vertical(program.element) else planes[0]

    def apply_programs(self, turn: int) -> None:
        """Set each programmed element to its value for ``turn`` (1-based)."""

    def output_turns(self) -> list:
        """
        ``(data_turn, name_turn)`` for each beam a run should write.

        ``name_turn`` is passed to :meth:`write_beam_file` and :meth:`output_basename`.
        """
        if self.turns <= 1:
            return [(None, None)]
        if self.write_turns:
            return [(turn, turn) for turn in range(1, self.turns + 1)]
        return [(self.turns, None)]

    def beam_turn(self, turn: int | None) -> int:
        """The 1-based turn for either half of an :meth:`output_turns` pair; None means the last."""
        return self.turns if turn is None else turn

    def output_beam_file(self, name: str) -> str:
        """The openPMD file a beam recorded at ``name`` goes to, every turn of it."""
        return os.path.join(
            self.global_parameters["master_subdir"],
            f"{self.output_basename(name)}.openpmd.hdf5",
        )

    def write_beam_file(self, beam, name: str, turn: int | None = None) -> bool:
        """
        Write ``beam``, recorded at ``name``, to :meth:`output_beam_file`.

        ``turn`` is an :meth:`output_turns` ``name_turn``. When the run
        :attr:`bundles_turns`, turns go into one file and must come in order;
        no turn then means the last.

        Returns
        -------
        bool
            Whether it was written (see :meth:`writes_output`).
        """
        if not self.writes_output(name):
            return False
        rbf.openpmd.write_openpmd_beam_file(
            beam, self.output_beam_file(name),
            turn=self.beam_turn(turn) if self.bundles_turns else None,
        )
        return True

    @property
    def da_settings(self) -> dict:
        """
        Grid for a dynamic-aperture scan, from the ``tracking`` block::

            files:
              RING:
                code: ocelot
                tracking:
                  turns: 1000
                  dynamic_aperture: {nx: 20, ny: 10, x_max: 0.02, y_max: 0.01, n_lines: 11}

        The aperture is searched along ``n_lines`` rays (:meth:`da_rays`), the
        frequency map over the ``nx`` by ``ny`` grid (:meth:`da_grid`).
        """
        tracking = self.file_block.get("tracking") or {}
        return tracking.get("dynamic_aperture") or {}

    def da_grid(self):
        """``(xs, ys)`` starting amplitudes, each from one step off zero; see :attr:`da_settings`."""
        settings = self.da_settings
        nx = max(1, int(settings.get("nx", 10)))
        ny = max(1, int(settings.get("ny", 1)))
        x_max = float(settings.get("x_max", 0.01))
        y_max = float(settings.get("y_max", 0.001))
        return (
            np.linspace(x_max / nx, x_max, nx),
            np.linspace(y_max / ny, y_max, ny),
        )

    def da_rays(self) -> list:
        """
        ``(x, y)`` starts along the rays of elegant's ``find_aperture`` ``n-line`` mode.

        ``n_lines`` rays from +x round to -x, each with ``nx - 1`` points out to the
        ellipse through ``(x_max, 0)`` and ``(0, y_max)``, so every code tracks the same starts.
        """
        settings = self.da_settings
        nx = max(2, int(settings.get("nx", 10)))
        n_lines = max(2, int(settings.get("n_lines", 11)))
        x_max = float(settings.get("x_max", 0.01))
        y_max = float(settings.get("y_max", 0.001))
        return [
            (x_max * j / (nx - 1) * math.cos(angle), y_max * j / (nx - 1) * math.sin(angle))
            for angle in (math.pi * k / (n_lines - 1) for k in range(n_lines))
            for j in range(1, nx)
        ]

    def dynamic_aperture_boundary(self, results) -> list:
        """
        The last survivor before the first loss on each ray, as elegant's ``find_aperture`` reports it.

        See :func:`~simba.modules.plotting.ring.aperture_boundary` for the survival rule.

        Parameters
        ----------
        results : list
            From :meth:`run_dynamic_aperture`.

        Returns
        -------
        list
            ``(x, y)`` from +x round to -x; a ray lost at its first point is absent.
        """
        from .modules.plotting.ring import aperture_boundary

        return aperture_boundary(results, self.turns)

    @staticmethod
    def tune_from_harmonic(line_position: float, reference_tune: float) -> float:
        """
        Rebuild a tune from a ``freq_analysis`` harmonic position.

        ``freq_analysis`` reports ``|nearest integer - Q|``; the reference tune picks the side.

        Parameters
        ----------
        line_position : float
            ``|nearest integer - Q|``.
        reference_tune : float
            A tune on the right side of the nearest integer.

        Returns
        -------
        float
        """
        nearest = round(reference_tune)
        return (
            nearest - line_position
            if reference_tune < nearest
            else nearest + line_position
        )

    @property
    def single_particle(self) -> bool:
        """
        Track 13 probes and carry the distribution through the linear map they measure.

        A tracking setting, like :attr:`turns`::

            files:
              RING:
                code: madx
                tracking: {single_particle: true}
        """
        tracking = self.file_block.get("tracking") or {}
        return bool(tracking.get("single_particle", False))

    @property
    def nsuperperiods(self) -> int:
        """
        How many times the line is traversed per turn, for one sector of an N-fold-symmetric ring::

            files:
              RING:
                code: ocelot
                tracking: {turns: 1000, nsuperperiods: 4}

        This tracks 4000 passes, but outputs still count 1000 turns. Defaults to 1.
        """
        tracking = self.file_block.get("tracking") or {}
        value = tracking.get("nsuperperiods", 1)
        try:
            count = int(value)
        except (TypeError, ValueError):
            warn(exceptions.BadSuperperiodsWarning(self.objectname, value))
            return 1
        if count < 1:
            warn(exceptions.BadSuperperiodsWarning(self.objectname, count))
            return 1
        return count

    @property
    def passes_per_turn(self) -> int:
        """:attr:`nsuperperiods` if this code supports it, else 1."""
        return self.nsuperperiods if self.supports_nsuperperiods else 1

    def check_nsuperperiods_supported(self) -> None:
        """Warn when superperiods were asked for and cannot be given."""
        if self.nsuperperiods <= 1 or self.supports_nsuperperiods:
            return
        warn(exceptions.SuperperiodsUnsupportedWarning(
            self.objectname, self.code, self.nsuperperiods,
            self.codes_that_can("supports_nsuperperiods"),
        ))

    def check_single_particle_supported(self) -> None:
        """Warn when single-particle mode was asked for and cannot be given."""
        if self.single_particle and not self.supports_single_particle:
            warn(exceptions.SingleParticleUnsupportedWarning(
                self.objectname, self.code,
                self.codes_that_can("supports_single_particle"),
            ))

    def track_reference_particle(self) -> dict:
        """
        The reference particle's trajectory, turn by turn.

        Returns
        -------
        dict
            ``x``/``px``/``y``/``py`` arrays of length :attr:`turns`, or
            ``{}`` if this code cannot produce one.
        """
        return {}

    def normalisation_twiss(self) -> dict:
        """
        Periodic Twiss and closed orbit for :func:`~simba.modules.matrices.tune_diffusion`.

        Returns
        -------
        dict
            Empty without a one-turn map, so tunes come from raw coordinates.
        """
        parameters = self.ring_parameters()
        wanted = (
            "beta_x",
            "alpha_x",
            "beta_y",
            "alpha_y",
            "closed_orbit_x",
            "closed_orbit_px",
            "closed_orbit_y",
            "closed_orbit_py",
        )
        twiss = {k: parameters[k] for k in wanted if k in parameters}
        if not all(k in twiss for k in ("beta_x", "alpha_x", "beta_y", "alpha_y")):
            return {}
        return twiss

    def run_frequency_map(self) -> list:
        """
        Tune per starting amplitude over :meth:`da_grid`.

        Returns
        -------
        list
            ``(x, y, tune_x, tune_y)`` per surviving grid point; empty, with a
            warning, if this code cannot do it.
        """
        warn(exceptions.FrequencyMapUnsupportedWarning(
            self.objectname, self.code, self.codes_that_can("supports_frequency_map")
        ))
        return []

    def _footprint(self, tracks) -> list:
        """
        Tunes of tracked survivors, stored as :attr:`frequency_map`.

        Parameters
        ----------
        tracks: iterable
            ``(x, y, xs, pxs, ys, pys)`` per surviving start: its grid point and
            turn-by-turn coordinates.

        Returns
        -------
        list
            ``(x, y, tune_x, tune_y, diffusion)`` for each start that gave a tune.
        """
        from .modules.matrices import tune_diffusion

        twiss = self.normalisation_twiss()
        footprint = []
        for x, y, xs, pxs, ys, pys in tracks:
            tune_x, tune_y, diffusion = tune_diffusion(xs, pxs, ys, pys, twiss=twiss)
            if not math.isnan(tune_x):
                footprint.append((float(x), float(y), tune_x, tune_y, diffusion))
        if not footprint:
            warn(exceptions.NoFootprintWarning(self.objectname))
        self.frequency_map = footprint
        return footprint

    def run_dynamic_aperture(self) -> list:
        """
        Track one particle per grid point for :attr:`turns` and record which survive.

        Returns
        -------
        list
            ``(x, y, turns_survived)`` per grid point; empty, with a warning,
            if this code cannot do it.
        """
        warn(exceptions.DynamicApertureUnsupportedWarning(
            self.objectname, self.code, self.codes_that_can("supports_dynamic_aperture")
        ))
        return []

    def check_turns_supported(self) -> None:
        """Warn when turns were asked for and this code cannot do them."""
        if self.turns > 1 and not self.supports_turns:
            warn(exceptions.TurnsUnsupportedWarning(
                self.objectname, self.code, self.turns,
                self.codes_that_can("supports_turns"),
            ))

    def check_turns_closed(self, tolerance: float = 1e-4) -> None:
        """Warn when a line that does not close is treated as though it did.

        Compares LAURA's first entrance and last exit, to ``tolerance`` relative to
        the path length; superperiods go to :meth:`check_superperiods_close`.
        """
        if self.turns <= 1 and not self.periodic:
            return
        if self.nsuperperiods > 1:
            self.check_superperiods_close()
            return
        try:
            entrance = self.start_object.physical.start
            exit_ = self.end_object.physical.end
        except (AttributeError, TypeError):
            return
        gap = math.dist(
            (entrance.x, entrance.y, entrance.z), (exit_.x, exit_.y, exit_.z)
        )
        length = sum(
            e.physical.length or 0.0
            for e in self.elements.values()
            if getattr(e, "physical", None) is not None
        )
        if not length or gap <= tolerance * length:
            return
        warn(exceptions.NotClosedWarning(
            self.objectname, self.turns, gap, length, self.net_bend_angle
        ))

    def check_superperiods_close(self) -> None:
        """Warn when the declared superperiod count and the geometry disagree."""
        count = self.nsuperperiods
        angle = abs(self.net_bend_angle)
        if angle <= 1e-9:
            return
        turns_of_bend = count * angle / (2 * math.pi)
        if abs(round(turns_of_bend) - turns_of_bend) < 1e-3:
            return
        warn(exceptions.SuperperiodsDoNotCloseWarning(self.objectname, count, angle))

    @property
    def net_bend_angle(self) -> float:
        """Total bending angle of the line, in radians; ``2*pi`` for a closed planar ring."""
        total = 0.0
        for element in self.elements.values():
            magnetic = getattr(element, "magnetic", None)
            if magnetic is None:
                continue
            try:
                total += float(magnetic.KnL(0))
            # a solenoid's magnet has no KnL
            except (AttributeError, TypeError, ValueError, KeyError):
                continue
        return total

    def check_pass_rigidity(self, brho: float, tolerance: float = 0.01) -> None:
        """Warn if the beam's ``brho`` disagrees with this pass's stated momentum.

        Field-based codes take ``Brho`` from the loaded beam, but ``k`` was resolved at the stated momentum.
        """
        stated = None
        layout = None
        machine = getattr(self, "machine", None)
        if machine is not None:
            layout = machine.lattices.get(machine.default_path)
        if layout is not None:
            stated = layout.pass_momentum(self.start)
        if stated is None or not brho:
            return
        expected = laura_brho(stated)
        if abs(brho - expected) > tolerance * expected:
            warn(exceptions.RigidityMismatchWarning(
                self.objectname, brho, self.start, stated, expected
            ))

    def output_basename(self, name: str, turn: int | None = None) -> str:
        """Filename stem for ``name``'s output beam file, qualified if needed.

        Prefixed with the line name only if in :attr:`colliding_outputs`, and
        suffixed with ``turn`` when given on a multi-turn run.
        """
        qualified = name in self.colliding_outputs
        name = flatten_occurrence(name)
        if qualified:
            name = f"{self.objectname}{OUTPUT_LINE_SEPARATOR}{name}"
        if turn is not None and self.turns > 1:
            name = f"{name}{OUTPUT_TURN_SEPARATOR}{turn:0{len(str(self.turns))}d}"
        return name

    def sampled_index(self, index: int | None) -> int | None:
        """A particle's index after :meth:`sample_beam`, or None if sampling drops it."""
        if index is None:
            return None
        interval = max(1, int(self.sample_interval))
        return int(index) // interval if int(index) % interval == 0 else None

    def sample_beam(self, bm):
        """Every :attr:`sample_interval`-th particle of a beam, conserving the total charge."""
        from .modules.units import UnitValue

        interval = max(1, int(self.sample_interval))
        newbeam = deepcopy(bm)
        nb = newbeam._beam
        idx = slice(None, None, interval)
        n = len(bm.x)
        for key in type(nb).model_fields:
            val = getattr(nb, key, None)
            if key in ("charge", "offset") or val is None:
                continue
            arr = np.asarray(getattr(val, "val", val))
            if arr.ndim == 1 and len(arr) == n:
                setattr(nb, key, UnitValue(arr[idx], units=val.units) if isinstance(val, UnitValue) else arr[idx])
        charge = np.array(bm.charge.val)
        kept = charge[idx]
        nb.charge = UnitValue(kept * (np.sum(charge) / np.sum(kept)), units="C")
        nb.total_charge = UnitValue(float(np.sum(charge)), units="C")
        newbeam.reference_particle_index = self.sampled_index(bm.reference_particle_index)
        return newbeam

    def writes_output(self, name: str) -> bool:
        """
        Whether a beam recorded at ``name`` gets an :meth:`output_beam_file`.

        Always at the end of the line; never at the start (that is the input beam, the
        previous line's end) or at a BPM; nowhere else with ``end_beams_only``.
        """
        if name == self.start:
            return False
        if name in (self.end, self.end_name):
            return True
        if self.global_parameters.get("end_beams_only", False):
            return False
        element = self.elements.get(flatten_occurrence(name))
        return element is None or element.hardware_type.lower() != "beam_position_monitor"

    def convert_outputs(self, convert: Callable, items: Iterable) -> None:
        """:func:`~simba.framework_helper_functions.convert_outputs` in ``conversion_workers`` processes."""
        convert_outputs(convert, items, self.global_parameters.get("conversion_workers", 1))

    def get_prefix(self) -> str:
        """The ``input: prefix`` of the file block, defaulting to the master subdirectory."""
        if "input" not in self.file_block:
            self.file_block["input"] = {}
        if "prefix" not in self.file_block["input"]:
            self.file_block["input"]["prefix"] = self.global_parameters["master_subdir"] + "/"
        return self.file_block["input"]["prefix"]

    def set_prefix(self, prefix: str) -> None:
        """Set the ``input: prefix`` of the file block."""
        if not hasattr(self, "file_block") or self.file_block is None:
            self.file_block = {}
        if "input" not in self.file_block or self.file_block["input"] is None:
            self.file_block["input"] = {}
        self.file_block["input"]["prefix"] = prefix

    @computed_field
    @property
    def prefix(self) -> str:
        return self.get_prefix()

    @prefix.setter
    def prefix(self, prefix: str) -> None:
        self.set_prefix(prefix)

    def read_input_file(self, prefix, particle_definition, read_file=True):
        filepath = ""
        if read_file:
            self._carried_species = {}
        hdf5_filename = prefix + particle_definition + ".openpmd.hdf5"
        given = "$" in particle_definition or os.path.isabs(particle_definition)
        if given:
            if os.path.isfile(expand_substitution(self, particle_definition + ".openpmd.hdf5")):
                filepath = expand_substitution(self, particle_definition + ".openpmd.hdf5")
            else:
                filepath = expand_substitution(self, particle_definition + ".openpmd.hdf5")
        elif os.path.isfile(expand_substitution(self, hdf5_filename)):
            filepath = expand_substitution(self, hdf5_filename)
        elif os.path.isfile(self.global_parameters["master_subdir"] + "/" + hdf5_filename):
            filepath = self.global_parameters["master_subdir"] + "/" + hdf5_filename
        if os.path.isfile(filepath):
            if read_file:
                beam = self.global_parameters["beam"]
                rbf.openpmd.read_openpmd_beam_file(
                    beam,
                    os.path.abspath(filepath),
                    species=(self.file_block.get("input") or {}).get("species"),
                )
                # the line now owns them: off the beam, so that no code writes them
                # into its screen files, only carry_other_species into the end file
                self._carried_species = dict(beam.others)
                beam.others.clear()
                self.get_initial_twiss()
            return filepath
        hdf5_filename = prefix + particle_definition + ".hdf5"
        if given:
            if os.path.isfile(expand_substitution(self, particle_definition + ".hdf5")):
                filepath = expand_substitution(self, particle_definition + ".hdf5")
            else:
                filepath = expand_substitution(self, particle_definition + ".hdf5")
        if os.path.isfile(expand_substitution(self, hdf5_filename)):
            filepath = expand_substitution(self, hdf5_filename)
        elif os.path.isfile(os.path.join(self.global_parameters["master_subdir"], hdf5_filename)):
            filepath = os.path.join(self.global_parameters["master_subdir"], hdf5_filename)
        if os.path.isfile(filepath):
            if read_file:
                rbf.hdf5.read_hdf5_beam_file(
                    self.global_parameters["beam"],
                    os.path.abspath(filepath),
                )
            return filepath
        raise Exception(
            f'HDF5 input file {expand_substitution(self, prefix + particle_definition)}.[openpmd.].hdf5 does not exist!')

    @property
    def input_particle_definition(self) -> str:
        """
        The input beam's file stem: ``input: particle_definition`` (``initial_distribution`` maps to ``laser``), else :attr:`start`.
        """
        stated = (self.file_block.get("input") or {}).get("particle_definition")
        if stated is None:
            return self.start
        return "laser" if stated == "initial_distribution" else stated

    def load_input_beam(self, prefix: str, particle_definition: str) -> str:
        """
        Read the incoming beam and prepare it for this lattice, shared by every code's ``preProcess``.

        Records the reference for :attr:`reference_p0c` and :attr:`reference_t0`,
        samples (:meth:`sample_beam`), runs :meth:`check_species`, rematches to
        ``input: twiss``, sets :attr:`ref_idx`, runs :meth:`check_design_energy` and
        :meth:`check_ramp_beam`, and resets the :meth:`reference_time` clock.

        Parameters
        ----------
        prefix: str
            Prefix of the input beam file.
        particle_definition: str
            Input beam file name, without its extension.

        Returns
        -------
        str
            Path of the file read by :meth:`read_input_file`.
        """
        filepath = self.read_input_file(prefix, particle_definition)
        full = self.global_parameters["beam"]
        if self._input_shift is not None:
            x, cpx, y, cpy, t, cpz = (lab_array(full) + self._input_shift).T
            full._beam.z = UnitValue(full._beam.z - full._beam.bz * speed_of_light * self._input_shift[:, 4], "m")
            full._beam.x, full._beam.y, full._beam.t = UnitValue(x, "m"), UnitValue(y, "m"), UnitValue(t, "s")
            full.set_momenta(cpx, cpy, cpz)
        self._input_reference = {
            coord: float(np.mean(getattr(full, coord).val)) for coord in ("cp", "t", "z")
        }
        index = full.reference_particle_index
        self._input_particle = (
            {coord: float(getattr(full, coord).val[index]) for coord in ("t", "z")}
            if index is not None and 0 <= index < len(full.t.val)
            else None
        )
        self.incoming_tangents = self.global_parameters.get("tangents", {}).get(os.path.abspath(filepath))
        resume = dict(self.global_parameters.get("resume_tangents", {}))
        self.global_parameters.get("resume_tangents", {}).clear()  # only the first line resumes
        if self.incoming_tangents is None and resume:
            self.incoming_tangents = self.resume_tangents(filepath, **resume)
        self.check_incoming_tangents(len(full.x.val))
        if int(self.sample_interval) > 1:
            self.global_parameters["beam"] = self.sample_beam(self.global_parameters["beam"])
        self.check_species()
        self.check_other_species()
        beam = self.global_parameters["beam"]
        beam.beam.rematch_x_plane(**self.initial_twiss["horizontal"])
        beam.beam.rematch_y_plane(**self.initial_twiss["vertical"])
        self.ref_idx = beam.reference_particle_index
        self.check_design_energy()
        self.check_ramp_beam()
        self.reset_reference_clock()
        self.merge_other_species()
        return filepath

    def update_groups(self) -> None:
        """Update the group objects in the lattice with their settings."""
        for g in list(self.group_settings.keys()):
            if g in self.group_objects:
                setattr(self, g, self.group_objects[g])
                if self.group_settings[g] is not None:
                    self.group_objects[g].update(**self.group_settings[g])

    def get_element(self, element: str, param: str = None) -> dict | PhysicalBaseElement:
        """
        Get an element or group by name, or one of its parameters.

        Parameters
        ----------
        element: str
        param: str, optional
            Parameter to return instead of the object.

        Returns
        -------
        dict | :class:`~laura.models.element.Element`
            Empty dict, with a warning, if the name is unknown.
        """
        if element in self.elements:
            if param is not None:
                return getattr(self.element_objects[element], param.lower())
            else:
                return self.element_objects[element]
        elif element in list(self.group_objects.keys()):
            if param is not None:
                return getattr(self.group_objects[element], param.lower())
            else:
                return self.group_objects[element]
        else:
            warn(exceptions.MissingElementWarning(element))
            return {}

    def get_element_type(
        self,
        typ: list | tuple | str,
        param: list | tuple | str = None,
    ) -> list | tuple | zip:
        """
        Get all elements of a hardware type, or their parameters.

        Parameters
        ----------
        typ: list, tuple, or str
            Type(s); a sequence gives one list per type.
        param: list, tuple, or str, optional
            Parameter(s) to return instead of the elements.

        Returns
        -------
        list | zip
            A zip of per-parameter values when ``param`` is a sequence.
        """
        if isinstance(typ, (list, tuple)):
            return [self.get_element_type(t, param=param) for t in typ]
        if isinstance(param, (list, tuple)):
            return zip(*[self.get_element_type(typ, param=p) for p in param])
        return [
            self.elements[element] if param is None else getattr(self.elements[element], param)
            for element in list(self.elements.keys())
            if self.elements[element].hardware_type.lower() == typ.lower()
        ]

    def set_element_type(
        self, typ: list | tuple | str, setting: str, values: list | tuple | Any
    ) -> None:
        """
        Set ``setting`` on every element of a hardware type, one value each.

        Parameters
        ----------
        typ: list, tuple, or str
        setting: str
        values: list, tuple, or Any
            One per element.

        Raises
        ------
        ValueError
            If the element and value counts differ.
        """
        elems = self.get_element_type(typ)
        if len(elems) == len(values):
            for e, v in zip(elems, values):
                setattr(e, setting, v)
                if e.hardware_type.lower() == "dipole" and setting == "angle":
                    e.magnetic.multipoles.K0L.normal = v
        else:
            raise ValueError

    @property
    def quadrupoles(self) -> list:
        """All quadrupoles in the lattice."""
        return self.get_element_type("quadrupole")

    @property
    def cavities(self) -> list:
        """All RF cavities in the lattice."""
        return self.get_element_type("RFCavity")

    @property
    def solenoids(self) -> list:
        """All solenoids in the lattice."""
        return self.get_element_type("solenoid")

    @property
    def dipoles(self) -> list:
        """All dipoles in the lattice."""
        return self.get_element_type("dipole")

    @property
    def kickers(self) -> list:
        """All horizontal, vertical and combined correctors in the lattice."""
        return sum(
            (self.get_element_type(t) for t in ("Horizontal_Corrector", "Vertical_Corrector", "Combined_Corrector")),
            [],
        )

    @property
    def dipoles_and_kickers(self) -> list:
        """All dipoles and kickers, sorted by end ``z``."""
        return sorted(
            self.dipoles + self.kickers,
            key=lambda x: x.physical.end.z,
        )

    @property
    def field_maps(self) -> bool:
        """
        ``tracking: field_maps``: track elements through their field maps where a code
        that otherwise writes a hard edge or a thin kick can::

            files:
              LINE:
                code: xsuite
                tracking: {field_maps: true}

        Off by default. Read by:

        - Xsuite: solenoids with an on-axis map, as ``SplineBoris`` pieces.
        - Ocelot: solenoids with an on-axis map, by Runge-Kutta; its linear optics (Twiss)
          and saved lattice file keep the hard edge.
        - ImpactX: standing-wave cavities as thick ``RFCavity``, crested by its
          ``autophase`` (RF focusing, but no RF curvature, as ImpactX pushes the beam
          through with a linear map), and solenoids with an on-axis map as ``SoftSolenoid``.
        """
        return bool(((self.file_block or {}).get("tracking") or {}).get("field_maps", False))

    @property
    def wakefields(self) -> list:
        """All wakefield elements in the lattice."""
        return self.get_element_type("wakefield")

    @property
    def wakefields_and_cavity_wakefields(self) -> list:
        """Cavities with a wakefield definition, then wakefield elements."""
        cavities = [
            cav
            for cav in self.cavities
            if cav.simulation.wakefield_definition
        ]
        wakes = self.get_element_type("wakefield")
        return cavities + wakes

    def wake_tables(self, code: str) -> dict:
        """
        ``{name: (field, weight)}``: the wake field map of each element of
        :attr:`wakefields_and_cavity_wakefields` with ``wakefield_enable``, and
        how many of its table the element adds up to
        (:func:`~laura.translator.converters.base.wake_weight`).
        One that will not load is warned of, as ``code`` drops it, and so are
        the parts of a ``TaylorWake`` beyond its longitudinal and dipole wakes.
        """
        from laura.translator.utils.fields import FieldMap
        from laura.translator.utils.functions import expand_substitution

        tables = {}
        for elem in self.wakefields_and_cavity_wakefields:
            if not getattr(elem.simulation, "wakefield_enable", True):
                continue
            field = elem.simulation.wakefield_definition
            cells = getattr(getattr(elem, "cavity", None), "n_cells", None) or 1
            if isinstance(field, str):
                filename = expand_substitution(elem, field, self.global_parameters["master_lattice"])
                try:
                    field = FieldMap(filename=filename, n_cells=cells)
                except Exception as exc:
                    warn(exceptions.UnreadableWakeWarning(self.objectname, elem.name, filename, exc, code))
                    continue
            if isinstance(field, FieldMap):
                field._warn_dropped_wake(code)
            tables[elem.name] = (field, wake_weight(elem, field))
        return tables

    @property
    def screens(self) -> list:
        """All screens in the lattice."""
        return self.get_element_type("screen")

    @property
    def screens_and_bpms(self) -> list:
        """All screens and BPMs, sorted by start ``z``."""
        return sorted(
            self.get_element_type("screen")
            + self.get_element_type("beam_position_monitor"),
            key=lambda x: x.physical.start.z,
        )

    @property
    def screens_and_markers_and_bpms(self) -> list:
        """All screens, markers and BPMs, sorted by start ``z``."""
        return sorted(
            self.get_element_type("screen")
            + self.get_element_type("marker")
            + self.get_element_type("beam_position_monitor"),
            key=lambda x: x.physical.start.z,
        )

    @property
    def output_elements(self) -> list:
        """The screens and markers that :meth:`writes_output`, but not the end, written as the final beam."""
        return [
            e for e in self.screens_and_markers_and_bpms
            if self.writes_output(e.name) and e.name not in (self.end, self.end_name)
        ]

    @property
    def apertures(self) -> list:
        """All apertures and collimators, sorted by start ``z``."""
        return sorted(
            self.get_element_type("aperture") + self.get_element_type("collimator"),
            key=lambda x: x.physical.start.z,
        )

    @property
    def wigglers(self) -> list:
        """All wigglers in the lattice."""
        return self.get_element_type("wiggler")

    @property
    def photon_monitors(self) -> list:
        """All photon monitors in the lattice."""
        return self.get_element_type("photon_monitor")

    @property
    def start(self) -> str:
        """
        Name of the lattice's first element.

        ``output: start_element`` if given, else the element starting at ``zstart``
        (preferring one with length), else the first on the beam path.
        """
        if "start_element" in self.file_block["output"]:
            return self.file_block["output"]["start_element"]
        beam_path = self.machine.elements_between(end=self.end)
        if "zstart" in self.file_block["output"]:
            zstart = self.file_block["output"]["zstart"]
            candidates = [
                name
                for name in beam_path
                if isinstance(self.element_objects.get(name), PhysicalBaseElement)
                and not self.element_objects[name].subelement
                and np.isclose(self.element_objects[name].physical.start.z, zstart, atol=1e-2)
            ]
            for name in candidates:
                if self.element_objects[name].physical.length > 0:
                    return name
            if candidates:
                return candidates[0]
        return beam_path[0]

    @property
    def start_object(self) -> "PhysicalBaseElement":
        """The element named by :attr:`start` (this line's copy for one pass, ``NAME#N``)."""
        return self._named_element(self.start)

    def _named_element(self, name: str) -> "PhysicalBaseElement":
        if name in self.element_objects:
            return self.element_objects[name]
        return self.elements[flatten_occurrence(name)]

    @property
    def start_name(self) -> str:
        """:attr:`start` as this line names it: ``NAME.N`` for one pass (``NAME#N``) of a multipass element."""
        return flatten_occurrence(self.start)

    @property
    def end_name(self) -> str:
        """:attr:`end` as this line names it; see :attr:`start_name`."""
        return flatten_occurrence(self.end)

    @property
    def end(self) -> str:
        """
        Name of the lattice's last element.

        ``output: end_element`` if given, else the element ending at or past ``zstop``,
        else the last element.
        """
        if "end_element" in self.file_block["output"]:
            return self.file_block["output"]["end_element"]
        elif "zstop" in self.file_block["output"]:
            endelems = []
            for name, elem in self.element_objects.items():
                if isinstance(elem, PhysicalBaseElement):
                    if (
                        np.isclose(elem.physical.end.z,
                        self.file_block["output"]["zstop"], atol=1e-2)
                    ) and not elem.subelement:
                        endelems.append(name)
                    elif (
                        elem.physical.end.z
                        > self.file_block["output"]["zstop"]
                        and len(endelems) == 0
                    ) and not elem.subelement:
                        endelems.append(name)
            return endelems[-1]
        else:
            return list(self.element_objects.keys())[-1]

    @property
    def end_object(self) -> "PhysicalBaseElement":
        """The element named by :attr:`end` (this line's copy for one pass, ``NAME#N``)."""
        return self._named_element(self.end)

    @property
    def start_s(self) -> float:
        """
        ``s`` at the exit of the first element, along the reference path from the machine start.

        Not ``startObject.physical.start.z``: bends make the path longer than its z projection.
        """
        if self._start_s is None:
            self._start_s = self.machine.get_elements_s_pos(end=self.start)[self.start]
        return self._start_s

    @property
    def entrance_s(self) -> float:
        """
        ``s`` of the lattice entrance: :attr:`start_s` less the first element's length.

        Per-element ``s`` positions are measured from here.
        """
        return float(self.start_s - self.start_object.physical.length)

    def _machine_space_charge(self):
        """
        Space-charge settings of this lattice's LAURA section, or None for code defaults.

        A ``csr_bins`` in this lattice's settings block wins over its ``number_of_bins``.
        """
        for section in (getattr(self.machine, "sections", None) or {}).values():
            if self.start in getattr(section, "order", ()):
                return section.space_charge
        return None

    def _machine_geometry(self):
        """
        The LAURA section's ``geometry`` (``open``/``closed``, as Bmad's), or None; see :attr:`periodic`.
        """
        for section in (getattr(self.machine, "sections", None) or {}).values():
            if self.start in getattr(section, "order", ()):
                return getattr(section, "geometry", None)
        return None

    def _machine_reference_energy(self) -> float | None:
        """The LAURA section's design total energy in eV, or None; see :attr:`design_p0c`."""
        for section in (getattr(self.machine, "sections", None) or {}).values():
            if self.start in getattr(section, "order", ()):
                energy = getattr(section, "reference_energy", None)
                return float(energy) if energy else None
        return None

    @computed_field
    @property
    def section(self) -> SectionLatticeTranslator:
        """The lattice's elements as a LAURA ``SectionLatticeTranslator``, built once and cached."""
        if not isinstance(self._section, SectionLatticeTranslator):
            keys = self.machine.elements_between(start=self.start, end=self.end)
            layout = self.machine.lattices.get(self.machine.default_path)
            order, vals = [], {}
            for key in keys:
                element = layout.element_on_pass(key) if layout is not None else None
                if element is None:
                    element = self.machine.get_element(key)
                if not isinstance(element, PhysicalBaseElement):
                    continue
                flat = flatten_occurrence(key)
                order.append(flat)
                vals[flat] = element
            section = SectionLattice(
                order=order,
                elements=ElementList(elements=vals),
                name=self.objectname,
                master_lattice=self.global_parameters["master_lattice"],
                functional_definitions=self.settings["functional_definitions"],
                resolve_functional=self.settings["resolve_functional"],
                space_charge=self._machine_space_charge(),
                geometry=self._machine_geometry(),
            )
            slt = SectionLatticeTranslator.from_section(section)
            # None lets LAURA's synthesised drifts follow the elements
            slt.lsc_enable = self._lsc_enable
            slt.csr_enable = self._csr_enable
            slt.tw_focusing = self.tw_focusing
            slt.lsc_bins = self.lsc_bins
            slt.directory = self.global_parameters["master_subdir"]
            slt.verbose = self.verbose
            self._section = slt
            return slt
        self._section.directory = self.global_parameters["master_subdir"]
        return self._section

    @property
    def elements(self) -> dict:
        """The lattice's elements, by name."""
        return self.section.elements.elements

    def output_s(self, name: str) -> float:
        """
        The ``s`` an output beam at element ``name`` is placed at.
        The machine element's own ``s``, except for one pass of a multipass
        element (``NAME.N`` in a line): that is
        placed at its arc length along the beam path.
        """
        element = self.element_objects.get(name)
        if element is not None:
            return element.physical.s
        layout = self.machine.lattices.get(self.machine.default_path)
        arc = {flatten_occurrence(k): s for k, s in layout.arc_lengths().items()} if layout else {}
        return arc[name] if name in arc else self.elements[name].physical.s

    def write(self):
        pass

    def run_command(self, command: list, logfile: str, **kwargs) -> None:
        """
        Run a simulation code, logging to ``logfile``, and raise if it exits non-zero.

        Otherwise a failed run surfaces later as missing output.

        Parameters
        ----------
        command: list
        logfile: str
            Its tail is quoted if the code fails.
        kwargs:
            Passed to :func:`subprocess.call`.

        Raises
        ------
        RuntimeError
            If the code exits with a non-zero status.
        """
        with open(logfile, "w") as f:
            status = subprocess.call(
                command, stdout=f, stderr=subprocess.STDOUT, **kwargs
            )
        if status == 0:
            return
        try:
            with open(logfile) as f:
                tail = "".join(f.readlines()[-20:]).strip()
        except OSError:
            tail = ""
        raise RuntimeError(
            f"{self.code} exited with status {status} running {self.objectname}.\n"
            f"Last lines of {logfile}:\n{tail}"
        )

    def run(self) -> None:
        """
        Run the code on this lattice's input file, logging to ``<name>.log`` in the master subdirectory.

        Calls :meth:`run_remote` instead if :attr:`remote_setup` is set.

        Raises
        ------
        FileNotFoundError
            If the executable for the specified code is not found in the executables dictionary.
        RuntimeError
            If the code exits with a non-zero status.
        """
        if self.remote_setup:
            self.run_remote()
        else:
            command = self.executables[self.code] + [self.name]
            workdir = os.path.abspath(self.global_parameters["master_subdir"])
            command = self.executables.build_command(command, workdir)
            self.run_command(
                command,
                os.path.relpath(
                    self.global_parameters["master_subdir"] + "/" + self.name + ".log",
                    ".",
                ),
                cwd=self.global_parameters["master_subdir"],
            )

    def run_remote(self) -> None:
        """
        Run the simulation on a remote server over SSH (:meth:`connect_remote`).

        Uploads the input, beam and field files to a directory named after
        ``master_subdir``, runs, then fetches every file modified since the start.
        """
        ssh = self.connect_remote()
        subdir = self.global_parameters["master_subdir"]
        cod = self.code.lower() if self.code.lower() != "elegant" else "sdds"
        for e in self.elements.values():
            if hasattr(e.simulation, "field_definition") and isinstance(e.simulation.field_definition, str):
                fn = e.simulation.field_definition.split('/')[-1].split('\\')[-1]
                filename = os.path.splitext(fn)[0]
                if cod in ["opal", "gpt", "astra"]:
                    self.files.append(f'{subdir}/{filename}.{cod.lower()}')
            if hasattr(e.simulation, "wakefield_definition") and isinstance(e.simulation.wakefield_definition, str):
                fn = e.simulation.wakefield_definition.split('/')[-1].split('\\')[-1]
                filename = os.path.splitext(fn)[0]
                self.files.append(f'{subdir}/{filename}.{cod.lower()}')
        starttime = time.time()
        subdir = self.global_parameters["master_subdir"]
        rel_subdir = f"/home/{self.remote_setup['username']}/{os.path.basename(subdir)}"
        cmd = f"mkdir -p {rel_subdir}"
        ssh.exec_command(f"mkdir -p {rel_subdir}")
        stdin, stdout, stderr = ssh.exec_command(cmd)
        stdout.channel.recv_exit_status()
        sent = []
        for file in self.files:
            remote_file = os.path.join(rel_subdir, os.path.basename(file))
            if file not in sent:
                with ssh.open_sftp() as sftp:
                    sftp.put(file, remote_file)
            sent.append(file)
        suffix = ".ele" if self.code.lower() == "elegant" else ".in"
        command = self.objectname + suffix
        full_command = ""
        if self.code.lower() == "elegant":
            full_command += f'export RPN_DEFNS={self.remote_setup["host"]["rpn"]} && '
        full_command += f"cd {rel_subdir} && "
        full_command +=  f"{' '.join(self.executables[self.code])} {command}"
        stdin, stdout, stderr = ssh.exec_command(full_command, get_pty=True)
        stdout.channel.recv_exit_status()

        with ssh.open_sftp() as sftp:
            for attr in sftp.listdir_attr(rel_subdir):
                if stat.S_ISDIR(attr.st_mode):
                    continue
                if attr.st_mtime >= starttime:
                    remote_path = os.path.join(rel_subdir, attr.filename)
                    local_path = os.path.join(self.global_parameters["master_subdir"], attr.filename)
                    sftp.get(remote_path, local_path)

        sftp.close()
        cmd = f"rm -rf '{rel_subdir}'"
        stdin, stdout, stderr = ssh.exec_command(cmd)
        stdout.channel.recv_exit_status()
        ssh.close()

    def connect_remote(self) -> Any:
        """
        Open an SSH connection from :attr:`remote_setup`'s ``host``, ``username`` and ``password``.

        Returns
        -------
        paramiko.SSHClient

        Raises
        ------
        KeyError
            If a required key is missing.
        paramiko.AuthenticationException
            If authentication fails.
        TimeoutError
            If the server is unreachable.
        """
        if not all(name in self.remote_setup for name in ["host", "username"]):
            raise KeyError("remote_setup must contain 'host' and 'username'")
        import paramiko
        ssh = paramiko.SSHClient()
        ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            ssh.connect(
                self.remote_setup["host"]["address"],
                username=self.remote_setup["username"],
                password=self.remote_setup.get("password"),
            )
            return ssh
        except paramiko.SSHException:
            ssh.connect(
                self.remote_setup["host"]["address"],
                username=self.remote_setup["username"],
                password=self.remote_setup.get("password"),
                allow_agent=False, look_for_keys=False
            )
            return ssh
        except TimeoutError as e:
            raise TimeoutError(f"Connection to {self.remote_setup['host']} timed out") from e

    def get_initial_twiss(self) -> dict:
        """
        The ``input: twiss`` alpha, beta and normalised emittance per plane.

        Returns
        -------
        dict
            ``horizontal`` and ``vertical`` entries; missing values are False.
        """
        if (
            "input" in self.file_block
            and "twiss" in self.file_block["input"]
            and self.file_block["input"]["twiss"]
        ):
            twiss = self.file_block["input"]["twiss"]
            alpha_x = twiss.get("alpha_x", False)
            alpha_y = twiss.get("alpha_y", False)
            beta_x = twiss.get("beta_x", False)
            beta_y = twiss.get("beta_y", False)
            nemit_x = twiss.get("nemit_x", False)
            nemit_y = twiss.get("nemit_y", False)
            return {
                "horizontal": {
                    "alpha": alpha_x,
                    "beta": beta_x,
                    "n_emit": nemit_x,
                },
                "vertical": {
                    "alpha": alpha_y,
                    "beta": beta_y,
                    "n_emit": nemit_y,
                },
            }
        else:
            return {
                "horizontal": {
                    "alpha": False,
                    "beta": False,
                    "n_emit": False,
                },
                "vertical": {
                    "alpha": False,
                    "beta": False,
                    "n_emit": False,
                },
            }

    def longitudinal_match(self, settings) -> None:
        harmonics = {}
        harm_number = 0
        if "cavities" in settings:
            cavs = [c for c in self.cavities if c.name in settings["cavities"]]
            freq = list({c.cavity.frequency for c in cavs})
            if len(freq) > 1:
                raise ValueError("All accelerating cavities must have the same frequency")
            freq = freq[0]
        else:
            raise KeyError("settings must contain `cavities` key containing names of cavities")
        if "harmonics" in settings:
            harmonics = [c for c in self.cavities if c.name in settings["harmonics"]]
            harm_freq = list({c.cavity.frequency for c in harmonics})
            if len(harm_freq) > 1:
                raise ValueError("All harmonic cavities must have the same frequency")
            harm_freq = harm_freq[0]
            if not harm_freq % freq == 0:
                raise ValueError("Harmonic cavity frequency is not a harmonic of the main frequency")
            harm_number = int(harm_freq / freq)
        if "chirp" in settings:
            chirp = settings["chirp"]
        else:
            raise ValueError("Chirp must be defined")
        curvature = settings.get("curvature", 0)
        skewness = settings.get("skewness", 0)

        k = 2 * np.pi * freq / speed_of_light
        M = np.array(
            [
                [1, 0, 1, 0],
                [0, -k, 0, -(harm_number * k)],
                [-k ** 2, 0, -(harm_number * k) ** 2, 0],
                [0, k ** 3, 0, (harm_number * k) ** 3]
            ]
        )

        initial_energy = self.global_parameters["beam"].centroids.mean_cpz.val * 1e-9
        final_energy = self.global_parameters["beam"].centroids.mean_cpz.val * 1e-9
        for cav in cavs:
            final_energy += (cav.simulation.resolved("field_amplitude") * np.cos(cav.cavity.resolved("phase"))) * 1e-9
        if harmonics:
            for harm in harmonics:
                final_energy += (harm.simulation.resolved("field_amplitude") * np.cos(harm.cavity.resolved("phase"))) * 1e-9

        chirps = self.global_parameters["beam"].slice.get_chirp_coeffs()

        energy_gain = final_energy - initial_energy
        r = np.array(
            [
                energy_gain,
                chirp * final_energy - (initial_energy * chirps["order_1"]),
                curvature * final_energy - ((initial_energy * chirps["order_2"]) / 2),
                skewness * final_energy - ((initial_energy * chirps["order_3"]) / 6),
            ]
        )

        if not harmonics:
            M = np.array([[1, 0],
                          [0, -k]])
            r = np.array(
                [
                    energy_gain,
                    chirp * final_energy - (initial_energy * chirps["order_1"]),
                ]
            )
        rf = np.dot(np.linalg.inv(M), r)
        X1 = rf[0]
        Y1 = rf[1]
        rad2deg = 180 / np.pi
        v1 = np.sqrt(X1 ** 2 + Y1 ** 2) * 1e9
        phi1 = (np.arctan(Y1 / X1) + np.pi / 2 * (1 - np.sign(X1))) * rad2deg
        for cav in cavs:
            cav.simulation.field_amplitude = v1
            cav.cavity.phase = ((-phi1 + 180) % 360)# - 180
        print(f"Longitudinal matching gave cavity phase of {phi1} and field amplitude of {v1}")
        if harmonics:
            X13 = rf[2]
            Y13 = rf[3]
            vh = np.sqrt(X13 ** 2 + Y13 ** 2) * 1e9
            phih = (np.arctan(Y13 / X13) + np.pi / 2 * (1 - np.sign(X13)) - 2 * np.pi) * rad2deg
            for harm in harmonics:
                harm.simulation.field_amplitude = vh
                harm.cavity.phase = ((-phih + 180) % 360)# - 180
                print(f"Longitudinal matching gave harmonic phase of {phih} and field amplitude of {vh}")

    def pre_process(self) -> None:
        """
        Run the pre-tracking checks, apply section settings, read :meth:`getInitialTwiss` and do any matching.
        """
        self.check_turns_supported()
        self.check_periodic_supported()
        self.check_radiation()
        self.check_radiation_supported()
        self.check_collective_supported()
        self.check_laser_modulation_supported()
        self.check_single_particle_supported()
        self.check_nsuperperiods_supported()
        self.check_programs_supported()
        self.check_programs_fit()
        self.check_gradients_supported()
        self.check_ramp()
        self._apply_radiation_to_section()
        self._apply_fixed_reference_to_section()
        self.check_turns_closed()
        ast = self.section.astra_headers.copy()
        self.initial_twiss = self.get_initial_twiss()
        if "match" in self.file_block:
            domatch = True
            if "enable" in self.file_block["match"] and not self.file_block["match"]["enable"]:
                domatch = False
            if domatch:
                self.match(self.file_block["match"])
        if "longitudinal_match" in self.file_block:
            self.longitudinal_match(self.file_block["longitudinal_match"])
        self.section.astra_headers = ast

    def read_closed_orbit(self):
        """
        The closed orbit at the start of the line; zero on a perfectly aligned lattice.

        Returns
        -------
        numpy.ndarray | None
            6 components in this code's :attr:`otm_convention` order, or None
            if the code did not give one.
        """

    def read_optics_summary(self) -> dict:
        """
        The code's own full tune and chromaticity, from its periodic solution.

        Returns
        -------
        dict
            Any of ``tune_x_total``, ``tune_y_total``, ``chromaticity_x``,
            ``chromaticity_y`` and, for a code whose one-turn map cannot be rescaled,
            ``momentum_compaction``; empty if the code reports none.
        """
        return {}

    def read_one_turn_map(self):
        """This code's 6x6 one-turn map, or None; overridden by the backends that can.

        Returns
        -------
        numpy.ndarray | None
            A 6x6 matrix in :attr:`otm_convention` coordinates.
        """

    def one_turn_map_canonical(
        self, beta0: float | None = None, magnitude: bool = True
    ):
        """
        :attr:`one_turn_map` in Xsuite's ``(x, px, y, py, zeta, delta)``, so codes compare.

        A diagonal similarity ``D R D^-1`` that rescales only the longitudinal
        coordinates, so tunes are unchanged. Elegant's fifth coordinate is path length, not time
        of flight, so it cannot be rescaled (a drift has ``R56 = 0``).

        Parameters
        ----------
        beta0: float | None
            Reference ``v/c``; read from the beam if not given. Unused without ``magnitude``.
        magnitude: bool
            Convert sizes as well as signs; False applies only :attr:`otm_longitudinal_sign`.

        Returns
        -------
        numpy.ndarray | None
            None when ``magnitude`` is set and this code's conversion is not a rescale.
        """
        matrix = self.one_turn_map
        if matrix is None or np is None:
            return None
        ratio = float(self.otm_longitudinal_sign)
        momentum = 1.0
        if magnitude:
            if self.otm_longitudinal_scale is None:
                return None
            if beta0 is None:
                try:
                    betagamma = float(
                        np.mean(self.global_parameters["beam"].beta_gamma)
                    )
                    beta0 = betagamma / math.sqrt(1.0 + betagamma**2)
                except (KeyError, TypeError, AttributeError, ValueError):
                    return None
            if not beta0:
                return None
            # zeta = beta0 * t and delta = pt / beta0: scaling only one would leave R16 and R51 off by beta0
            momentum = beta0 ** (-self.otm_longitudinal_scale / 2)
            ratio /= momentum
        matrix = np.asarray(matrix, dtype=float)
        diagonal = np.array([1.0, 1.0, 1.0, 1.0, ratio, momentum])
        return (diagonal[:, None] * matrix) / diagonal[None, :]

    def ring_parameters(self) -> dict:
        """
        Tune and periodic Twiss from the one-turn map, plus momentum compaction from its canonical form.

        Also merges :attr:`optics_summary` and :attr:`closed_orbit`. Chromaticity
        needs more than one map, so comes only from the code's own summary, as does
        the momentum compaction of a code whose map cannot be rescaled (elegant).

        Returns
        -------
        dict
            ``{}`` without a map; else ``stable_*``, fractional ``tune_*``, ``beta_*``,
            ``alpha_*``, ``gamma_*``, ``closed_orbit_*`` and, where the convention
            allows, ``slip_factor`` and ``momentum_compaction``.
        """
        from .modules.matrices import (
            fractional_tune,
            is_stable,
            momentum_compaction,
            periodic_twiss,
            slip_factor,
        )

        matrix = self.one_turn_map
        if matrix is None or np is None:
            return {}
        result = {}
        for plane in ("x", "y"):
            result[f"stable_{plane}"] = is_stable(matrix, plane)
            result[f"tune_{plane}"] = fractional_tune(matrix, plane)
            for key, value in periodic_twiss(matrix, plane).items():
                result[f"{key}_{plane}"] = value
        result.update(self.optics_summary or {})
        if self.closed_orbit is not None:
            orbit = np.asarray(self.closed_orbit, dtype=float)
            for index, name in enumerate(
                ("x", "px", "y", "py", "zeta", "delta")[: len(orbit)]
            ):
                result[f"closed_orbit_{name}"] = float(orbit[index])
        canonical = self.one_turn_map_canonical()
        circumference = sum(
            e.physical.length or 0.0
            for e in self.elements.values()
            if getattr(e, "physical", None) is not None
        )
        try:
            betagamma = float(np.mean(self.global_parameters["beam"].beta_gamma))
            gamma0 = math.sqrt(1.0 + betagamma**2)
        except (KeyError, TypeError, AttributeError, ValueError):
            gamma0 = None
        if canonical is not None and circumference:
            result["slip_factor"] = slip_factor(canonical, circumference)
            if gamma0:
                result["momentum_compaction"] = momentum_compaction(
                    canonical, circumference, gamma0
                )
        elif gamma0 and "momentum_compaction" in result:
            # a code whose map cannot be rescaled (elegant's path length) reports its
            # own momentum compaction; the slip factor follows from it
            result["slip_factor"] = result["momentum_compaction"] - 1.0 / gamma0**2
        return result

    def check_one_turn_map(self, tolerance: float = 1e-3) -> None:
        """Warn when the one-turn map is not 6x6 or its determinant is not 1 to ``tolerance``."""
        matrix = self.one_turn_map
        if matrix is None or np is None:
            return
        matrix = np.asarray(matrix, dtype=float)
        if matrix.shape != (6, 6):
            warn(exceptions.BadOneTurnMapWarning(
                self.objectname, self.code, shape=matrix.shape
            ))
            return
        determinant = float(np.linalg.det(matrix))
        if abs(determinant - 1.0) > tolerance:
            warn(exceptions.BadOneTurnMapWarning(
                self.objectname, self.code, determinant=determinant
            ))

    def post_process(self):
        """For a periodic run, read back the one-turn map, optics summary and closed orbit."""
        if self.periodic and self.supports_periodic:
            self.one_turn_map = self.read_one_turn_map()
            self.check_one_turn_map()
            self.optics_summary = self.read_optics_summary()
            self.closed_orbit = self.read_closed_orbit()

    def carry_other_species(self) -> list:
        """
        Add the species this line did not track (the input file's
        :attr:`~simba.modules.beams.Beam.others`) to its end-of-line beam file,
        so that the next line receives them.

        Called after :meth:`postProcess`, because every code writes its own output files.

        Returns
        -------
        list
            The species that were added.
        """
        # carried unchanged, at the input positions; a straight-line
        # drift for neutrals in global coordinates is the upgrade
        carried = getattr(self, "_carried_species", None)
        if not carried:
            return []
        filename = self.output_beam_file(self.end)
        if not os.path.isfile(filename):
            warn(exceptions.SpeciesNotCarriedWarning(self.objectname, filename, list(carried)))
            return []
        return rbf.openpmd.append_species(filename, carried.values(), merge=self.merges_carried_species)

    def __repr__(self):
        return self.__str__()

    def __str__(self):
        str = self.name + " = ("
        for e in self.elements:
            if len((str + e).splitlines()[-1]) > 60:
                str += "&\n"
            str += e + ", "
        return str + ")"

    def create_drifts(self) -> dict:
        """The lattice's elements with drifts inserted between them."""
        return self.section.create_drifts()

    def get_s_values(
        self,
        as_dict: bool = False,
        at_entrance: bool = False,
        drifts: bool = True,
    ) -> list | dict:
        """
        Cumulative ``s`` of each element from the lattice entrance.

        Parameters
        ----------
        as_dict: bool, optional
            Return ``{name: s}`` instead of a list.
        at_entrance: bool, optional
            Give each element's entrance ``s`` rather than its exit.
        drifts: bool, optional
            Include drifts.

        Returns
        -------
        list | dict
        """
        if drifts:
            lengths = self.section.drift_lengths()
            names, lengths = list(lengths), list(lengths.values())
        else:
            names = [e.name for e in self.elements.values()]
            lengths = [e.physical.length for e in self.elements.values()]
        s = [0]
        for length in lengths:
            s.append(s[-1] + length)
        s = s[:-1] if at_entrance else s[1:]
        if as_dict:
            return dict(zip(names, s))
        return list(s)

    def get_z_values(self, drifts: bool = True, as_dict: bool = False) -> list | dict:
        """
        ``[start z, end z]`` of each element.

        Parameters
        ----------
        drifts: bool, optional
            Include drifts.
        as_dict: bool, optional
            Return ``{name: [start, end]}`` instead of a list.

        Returns
        -------
        list | dict
        """
        elems = self.create_drifts() if drifts else self.elements
        if as_dict:
            return {e.name: [e.physical.start.z, e.physical.end.z] for e in elems.values()}
        return [[e.physical.start.z, e.physical.end.z] for e in elems.values()]

    def get_z_at_s(self, s: list | np.ndarray) -> np.ndarray:
        """
        Get the lattice Z at each S tracked along this lattice (e.g. Twiss output).

        Parameters
        ----------
        s: list | np.ndarray
            S values in lattice order, starting at the lattice entrance and including every
            element boundary (as Twiss output does).

        Returns
        -------
        np.ndarray
            Z value at each S.
        """
        lengths = [e.physical.length for e in self.create_drifts().values()]
        lat_z = [a[-1] for a in self.get_z_values()]
        path = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(s)))])
        return np.interp(path, np.cumsum(np.abs(lengths)), lat_z)

    def get_names(self, drifts: bool = True) -> list:
        """
        Names of the elements in the lattice.

        Parameters
        ----------
        drifts: bool, optional
            Include drifts.

        Returns
        -------
        list
        """
        elems = self.create_drifts() if drifts else self.elements
        return [e.name for e in list(elems.values())]

    def get_elems(self, drifts: bool = True, as_dict: bool = False) -> list | dict:
        """
        The elements in the lattice.

        Parameters
        ----------
        drifts: bool, optional
            Include drifts.
        as_dict: bool, optional
            Return ``{name: element}`` instead of a list.

        Returns
        -------
        list | dict
        """
        elems = self.create_drifts() if drifts else self.elements
        if as_dict:
            return {e.name: e for e in list(elems.values())}
        return list(elems.values())

    def get_s_names(self) -> list:
        """``(name, s)`` for each element, drifts included; see :meth:`getSValues`."""
        s = self.get_s_values()
        names = self.get_names()
        return list(zip(names, s))

    def get_s_names_elems(self) -> tuple:
        """``(names, elements, s)`` lists, drifts included."""
        s = self.get_s_values()
        names = self.get_names()
        elems = self.get_elems()
        return names, elems, s

    def get_z_names_elems(self) -> tuple:
        """``(names, elements, z)`` lists, drifts included; ``z`` as in :meth:`getZValues`."""
        z = self.get_z_values()
        names = self.get_names()
        elems = self.get_elems()
        return names, elems, z

    def find_s(self, elem) -> list:
        """
        ``(name, s)`` entries of :meth:`getSNames` for element ``elem``.

        Parameters
        ----------
        elem: str

        Returns
        -------
        list
            Empty if the element is not in the lattice.
        """
        if elem in self.all_elements:
            s_names = self.get_s_names()
            return [a for a in s_names if a[0] == elem]
        return []

    @deprecated_kwargs(runSettings="run_settings")
    def update_run_settings(self, run_settings: RunSetup) -> None:
        """
        Replace the lattice's run settings.

        Parameters
        ----------
        runSettings: :class:`runSetup`

        Raises
        ------
        TypeError
            If ``runSettings`` is not a :class:`runSetup`.
        """
        if isinstance(run_settings, RunSetup):
            self.run_settings = run_settings
        else:
            raise TypeError(
                "runSettings argument passed to frameworkLattice.updateRunSettings is not a runSetup instance"
            )

    def setup_xsuite_line(self) -> tuple:
        """
        Build an Xsuite line from this lattice, reading the input beam.

        Returns
        -------
        tuple
            ``(xt.Line, beam copy, element names)``.
        """
        prefix = self.get_prefix()
        self.read_input_file(prefix, self.particle_definition)
        import xtrack as xt
        beam = self.global_parameters["beam"]
        particle_ref = xt.Particles(
            p0c=[beam.centroids.mean_cp.val],
            mass0=[beam.particle_rest_energy_eV.val],
            q0=-1,
            zeta=0.0,
        )
        line = self.section.to_xsuite(
            beam_length=len(self.global_parameters["beam"].x.val),
            particle_ref=particle_ref,
        )
        beam = deepcopy(self.global_parameters["beam"])
        return line, beam, self.get_names()

    def r_matrix(
            self,
            start: str = None,
            end: str = None,
            element_by_element: bool = True,
    ) -> np.ndarray:
        """
        Transfer matrix by Xsuite finite differences.

        Parameters
        ----------
        start: str, optional
            First element; defaults to the line start.
        end: str, optional
            Last element; defaults to the line end.
        element_by_element: bool, optional
            Return each element's matrix rather than the whole line's.

        Returns
        -------
        np.ndarray
        """
        line, beam, names = self.setup_xsuite_line()
        matrix = line.compute_one_turn_matrix_finite_differences(
            start=start,
            end=end,
            particle_on_co=line.particle_ref,
            element_by_element=True
        )
        if element_by_element:
            return matrix["R_matrix_ebe"]
        return matrix["R_matrix"]

    def match(self, params: Dict) -> None:
        """
        Transverse matching with Ocelot's ``match``, setting the variables' strengths in place.

        ``variables`` are quadrupole, sextupole or octupole names; ``targets`` maps
        element names (or ``global``) to Ocelot Twiss constraints; ``max_iterations``
        defaults to 10000:

        .. code-block:: yaml

            files:
              line:
                match:
                  variables: [Q1, Q2, S1]
                  targets:
                    SCR1: {beta_x: 10.0, alpha_x: 0.0}
                    SCR2: {beta_y: 12.0, alpha_y: 0.0}
                    SCR3: {beta_x: {mode: greaterthan, value: 8.0}}

        Parameters
        ----------
        params: Dict
            The ``match`` block.

        Raises
        ------
        ValueError
            If ``variables`` or ``targets`` is missing, or no variable is a usable magnet.
        """
        if "variables" not in params:
            raise ValueError("No matching variables provided")
        if "targets" not in params:
            raise ValueError("No matching targets provided")
        from .framework_lattices import OcelotLattice
        from ocelot.cpbd.beam import Twiss
        from ocelot.cpbd.match import match as match_oce
        latcopy = deepcopy(self)
        lat = OcelotLattice(
            name=f"{latcopy.name}_match",
            file_block=latcopy.file_block,
            machine=latcopy.machine,
            element_objects=latcopy.element_objects,
            group_objects=latcopy.group_objects,
            run_settings=latcopy.run_settings,
            executables=latcopy.executables,
            global_parameters=latcopy.global_parameters,
            settings=latcopy.settings,
        )
        prefix = lat.get_prefix()
        prefix = prefix if lat.track_beam else prefix + lat.particle_definition
        lat.read_input_file(prefix, lat.particle_definition)
        lat.ref_idx = self.global_parameters["beam"].reference_particle_index
        lat.hdf5_to_npz(prefix)
        lat.write_elements()
        beam = lat.global_parameters["beam"]
        twsobj = Twiss(
            beta_x=beam.twiss.beta_x.val,
            beta_y=beam.twiss.beta_y.val,
            alpha_x=beam.twiss.alpha_x.val,
            alpha_y=beam.twiss.alpha_y.val,
            E=beam.centroids.mean_cp.val * 1e-9
        )
        matchelems = [e for e in lat.lat_obj.sequence if e.id in params["targets"]]
        constr = {e: params["targets"][e.id] for e in matchelems}
        if "global" in params["targets"]:
            constr.update({"global": params["targets"]["global"]})
        varelems = [
            [e for e in lat.lat_obj.sequence if e.id == p][0]
            for p in params["variables"]
            if p in self.elements and type(self.elements[p]) in [Quadrupole, Sextupole, Octupole]
        ]
        try:
            max_iter = params["max_iterations"]
        except KeyError:
            max_iter = 10000
        if len(varelems) == 0:
            raise ValueError("No variables added; make sure quadrupoles/sextupoles/octupoles are used for matching")
        res = match_oce(lat=lat.lat_obj, constr=constr, vars=varelems, tw=twsobj, verbose=False, max_iter=max_iter)
        print("Matching results:")
        for v, r in zip(varelems, res):
            elem = self.element_objects[v.id]
            magnetic_order = elem.magnetic.order
            magnetic_length = elem.magnetic.length
            setattr(elem, f"k{magnetic_order}l", r * magnetic_length)
            print("\t", elem.name, f"k{magnetic_order}l =", r * magnetic_length)

class GlobalError(FrameworkObject):
    """A global error element."""
    _DEPRECATED_METHOD_ALIASES = {
        "_write_ASTRA": "_write_astra",
        "_write_GPT": "_write_gpt",
        "add_Error": "add_error",
    }

class FrameworkCommand(FrameworkObject):
    """A command written into a simulation code's setup file."""
    _DEPRECATED_METHOD_ALIASES = {
        "write_Elegant": "write_elegant",
        "write_Genesis": "write_genesis",
        "write_MAD8": "write_mad8",
    }

    def model_post_init(self, __context):
        if self.objecttype not in commandkeywords:
            raise NameError(f"Command '{self.objecttype}' does not exist")
        super().model_post_init(__context)

    def write_elegant(self) -> str:
        """The ``&command ... &end`` block for ELEGANT."""
        string = "&" + self.objecttype + "\n"
        for key in commandkeywords[self.objecttype]:
            if (
                key.lower() in self.allowedkeywords
                and key != "objectname"
                and key != "objecttype"
                and hasattr(self, key)
                and getattr(self, key.lower()) is not None
            ):
                string += "\t" + key + " = " + str(getattr(self, key.lower())) + "\n"
        string += "&end\n"
        return string

    def write_genesis(self) -> str:
        """The ``&command ... &end`` block for Genesis. TODO: deprecated?"""
        string = "&" + self.objecttype + "\n"
        for key in commandkeywords_genesis[self.objecttype]:
            if (
                key.lower() in self.allowedkeywords
                and key != "objectname"
                and key != "objecttype"
                and hasattr(self, key)
            ):
                # Genesis keys are case-sensitive (isTime, doLoss), and so are the fields
                val = getattr(self, key)
                val = int(val) if isinstance(val, bool) else val
                if val is not None:
                    string += "\t" + key + " = " + str(val) + "\n"
        string += "&end\n"
        return string


class FrameworkGroup(DeprecatedMethodAliases):
    """A named group of elements acted on together."""
    _DEPRECATED_METHOD_ALIASES = {
        "allElementObjects": "all_element_objects",
        "allGroupObjects": "all_group_objects",
        "change_Parameter": "change_parameter",
        "get_Parameter": "get_parameter",
    }

    def __init__(self, name, framework, type, elements, **kwargs):
        super().__init__()
        self.objectname = name
        self.type = type
        self.framework = framework
        self.elements = elements

    @property
    def all_element_objects(self):
        return self.framework.element_objects

    @property
    def all_group_objects(self):
        return self.framework.group_objects

    def update(self, **kwargs):
        pass

    def get_parameter(self, p: str) -> Any:
        """
        A group parameter (e.g. a chicane's angle), else the first member's.

        Parameters
        ----------
        p: str

        Returns
        -------
        Any
        """
        try:
            return getattr(self, p)
        except Exception:
            if self.elements[0] in self.all_group_objects:
                return getattr(self.all_group_objects[self.elements[0]], p)
            return getattr(self.all_element_objects[self.elements[0]], p)

    def change_parameter(self, p: Any, v: Any) -> None:
        """
        Set a group parameter, else set it on every member.

        Parameters
        ----------
        p: str
        v: Any
        """
        try:
            getattr(self, p)
            setattr(self, p, v)
            if p == "angle":
                self.set_angle(v)
        except Exception:
            for e in self.elements:
                setattr(self.all_element_objects[e], p, v)

    def __repr__(self):
        return str([self.all_element_objects[e].name for e in self.elements])

    def __str__(self):
        return str([self.all_element_objects[e].name for e in self.elements])

    def __getitem__(self, key):
        return self.get_parameter(key)

    def __setitem__(self, key, value):
        return self.change_parameter(key, value)


class ElementGroup(FrameworkGroup):
    """A plain :class:`frameworkGroup` of elements."""

    @deprecated_kwargs(elementObjects="element_objects")
    def __init__(self, name, element_objects, type, elements, **kwargs):
        super().__init__(name, element_objects, type, elements, **kwargs)

    def __str__(self):
        return str([self.all_element_objects[e] for e in self.elements])


class R56Group(FrameworkGroup):
    """A group whose members' settings follow a total R56 through ``ratios`` expressions."""
    _DEPRECATED_METHOD_ALIASES = {
        "get_Parameter": "get_parameter",
        "updateElements": "update_elements",
    }

    @deprecated_kwargs(elementObjects="element_objects")
    def __init__(self, name, element_objects, type, elements, ratios, keys, **kwargs):
        super().__init__(name, element_objects, type, elements, **kwargs)
        self.ratios = ratios
        self.keys = keys
        self._r56 = None

    def __str__(self):
        return str(dict(zip(self.elements, self.keys)))

    def get_parameter(self, p: str) -> Any:
        """As :meth:`frameworkGroup.get_Parameter`, plus ``r56``."""
        if str(p) == "r56":
            return self.r56
        else:
            return super().get_parameter(p)

    @property
    def r56(self) -> float:
        """The group's R56; setting it updates each member from ``ratios``."""
        return self._r56

    @r56.setter
    def r56(self, r56: float) -> None:
        """Set the R56 and update each member."""
        self._r56 = r56
        data = {"r56": self._r56}
        parser = MathParser(data)
        values = [parser.parse(e) for e in self.ratios]
        for e, k, v in zip(self.elements, self.keys, values):
            self.update_elements(e, k, v)

    def update_elements(self, element: str | list | tuple, key: str, value: Any) -> None:
        """
        Set ``key`` on one or more elements or groups.

        Parameters
        ----------
        element: str, list or tuple
        key: str
        value: Any
        """
        if isinstance(element, (list, tuple)):
            [self.update_elements(e, key, value) for e in element]
        else:
            if element in self.all_element_objects:
                setattr(self.all_element_objects[element], key, value)
            if element in self.all_group_objects:
                self.all_group_objects[element].change_parameter(key, value)


class Chicane(FrameworkGroup):
    """A 4-dipole chicane."""

    @deprecated_kwargs(elementObjects="element_objects")
    def __init__(self, name, element_objects, type, elements, **kwargs):
        super().__init__(name, element_objects, type, elements, **kwargs)
        self.ratios = (1, -1, -1, 1)
        self.element_objects = [self.all_element_objects[e] for e in self.elements]

    def update(self, **kwargs) -> None:
        """
        Update any of ``dipoleangle``, ``width`` and ``gap`` on every dipole; other keys are ignored.
        """
        if "dipoleangle" in kwargs:
            self.set_angle(kwargs["dipoleangle"])
        if "width" in kwargs:
            self.change_parameter("width", kwargs["width"])
        if "gap" in kwargs:
            self.change_parameter("gap", kwargs["gap"])

    @property
    def drift_d1_to_d2(self) -> float:
        """Straight-line distance from dipole 1's exit to dipole 2's entrance."""
        e1 = self.element_objects[0]
        e2 = self.element_objects[1]
        return np.sqrt(np.sum([(getattr(e2.start, d) - getattr(e1.end, d)) ** 2 for d in ["x", "y", "z"]]))

    @property
    def r56(self) -> float:
        """R56 of the chicane, ``2 * angle**2 * (drift_d1_to_d2 + 2/3 * dipole length)``."""
        e1 = self.element_objects[0]
        ld = self.drift_d1_to_d2
        return 2 * self.angle ** 2 * (ld + 2 * e1.magnetic.length / 3)

    @property
    def delay(self) -> float:
        """Path-length excess of the chicane, ``r56 / 2`` (Genesis's ``delay``)."""
        return self.r56 / 2

    @property
    def angle(self) -> float:
        """The first dipole's bending angle; setting it calls :meth:`set_angle`."""
        obj = [self.all_element_objects[e] for e in self.elements]
        return float(obj[0].magnetic.KnL(0))

    @angle.setter
    def angle(self, theta: float) -> None:
        """Set the bending angle; see :meth:`set_angle`."""
        self.set_angle(theta)

    def set_angle(self, a: float) -> None:
        """
        Set the chicane bending angle, re-laying out the dipoles and everything between them.

        Dipoles keep their entrance and exit along the axis (:meth:`_design_spans`) and lengths become the arc.
        The offset is in the plane the first dipole bends in, so a tilted (e.g. vertical) chicane stays one.

        Parameters
        ----------
        a: float
            Bending angle of the first dipole, in radians; the others follow ``ratios``.
        """
        layout, origin = self._design_axis
        across, along = layout[:, 0], layout[:, 2]

        def spos(e):
            # Not every element in the machine is on the beamline (lasers, etc.)
            try:
                return float(np.dot(np.asarray(e.physical.middle.array) - origin, along))
            except AttributeError:
                return None

        def to_global(u, s):
            p = origin + u * across + s * along
            return Position(x=p[0], y=p[1], z=p[2])

        def point(e, p):
            self._point_along(e.physical, np.cos(p) * along + np.sin(p) * across)

        dipole_names = list(self.elements)
        dipoles = [self.all_element_objects[e] for e in dipole_names]
        ss = [spos(d) for d in dipoles]
        between = [
            (s, e)
            for s, e in ((spos(e), e) for e in self.all_element_objects.values())
            if s is not None and min(ss) <= s <= max(ss)
        ]
        obj = [e for _, e in sorted(between, key=lambda se: se[0])]

        spans = self._design_spans(dipoles)

        x, phi, s_cursor = 0.0, 0.0, spans[0][0]
        dipole_number = 0
        for e in obj:
            s_here = spos(e)
            if e.name in dipole_names:
                s_entry, s_exit = spans[dipole_number]
                lz = s_exit - s_entry
                ang = a * self.ratios[dipole_number]
                x += (s_entry - s_cursor) * np.tan(phi)
                p0, p1 = phi, phi + ang
                if abs(ang) > 1e-12:
                    # radius fixed by having to cross `lz` in z while turning p0 -> p1
                    r = lz / (np.sin(p1) - np.sin(p0))
                    dx, arc = r * (np.cos(p0) - np.cos(p1)), r * (p1 - p0)
                    pm = 0.5 * (p0 + p1)
                    mid_u = x + r * (np.cos(p0) - np.cos(pm))
                    mid_s = s_entry + r * (np.sin(pm) - np.sin(p0))
                else:
                    dx, arc = 0.0, lz
                    mid_u, mid_s = x, s_entry + lz / 2.0
                e.physical.middle = to_global(mid_u, mid_s)
                point(e, p0)
                e.magnetic.angle = ang
                e.physical.set_physical_angle(ang)
                e.magnetic.length = arc
                e.physical.length = arc
                x, phi, s_cursor = x + dx, p1, s_exit
                dipole_number += 1
            elif dipole_number > 0:
                x_here = x + (s_here - s_cursor) * np.tan(phi)
                e.physical.middle = to_global(x_here, s_here)
                point(e, phi)

    @staticmethod
    def _point_along(physical, direction) -> None:
        """
        Yaw and pitch an element, its roll kept, so that its beam axis runs along ``direction``.

        Sets ``global_rotation`` so that it and the element's own ``rotation`` add up to the orientation.
        """
        # two angles only, as LAURA drops a magnet's tilt once global_rotation.psi is set;
        # exact unless a chicane is tilted on an axis that is itself yawed (then ~um off on a re-layout)
        r, g = physical.rotation, physical.global_rotation
        psi = float(r.psi + g.psi)
        dx, dy, dz = euler_angles_to_rotation_matrix(0.0, 0.0, -psi) @ np.asarray(direction)
        g.theta = float(np.arctan2(-dx, np.hypot(dy, dz))) - float(r.theta)
        g.phi = float(np.arctan2(-dy, dz)) - float(r.phi)

    @property
    def _design_axis(self) -> tuple:
        """
        ``(layout_matrix, entrance)`` of the first dipole: the frame :meth:`set_angle` lays out in.

        The layout matrix is the dipole's orientation rolled into the plane it bends in (LAURA's
        ``_layout_matrix``, which follows ``magnetic.tilt``): its columns are the offset direction,
        the normal to the bend plane and the axis.
        Cached on first use, because :meth:`set_angle` moves the entrance it is read from.
        """
        if not hasattr(self, "_axis"):
            d0 = self.all_element_objects[self.elements[0]].physical
            layout = np.array(d0._layout_matrix)
            along = layout[:, 2]
            entrance = np.asarray(d0.start.array, dtype=float)
            upstream = None
            for element in self.all_element_objects.values():
                if element.name in self.elements:
                    continue
                try:
                    middle = np.asarray(element.physical.middle.array, dtype=float)
                    axis = np.asarray(element.physical.rotation_matrix)[:, 2]
                except AttributeError:
                    continue
                gap = float(np.dot(entrance - middle, along))
                if gap < 0 or np.linalg.norm(axis - along) > 1e-9:
                    continue
                if upstream is None or gap < upstream[0]:
                    upstream = (gap, middle)
            if upstream is not None:
                entrance = upstream[1] + upstream[0] * along
            self._axis = (layout, entrance)
        return self._axis

    def _design_spans(self, dipoles: list) -> list:
        """
        ``(s_entry, s_exit)`` of each dipole along the axis, held fixed as the angle changes.

        From the dipoles' entrance and exit, not their length: a bend's length is its arc.
        Cached on first use because :meth:`set_angle` moves them.
        """
        if not hasattr(self, "_design_s_spans"):
            layout, origin = self._design_axis
            along = layout[:, 2]
            self._design_s_spans = [
                tuple(float(np.dot(np.asarray(p.array, dtype=float) - origin, along))
                      for p in (d.physical.start, d.physical.end))
                for d in dipoles
            ]
        return self._design_s_spans

    def __str__(self):
        return str(
            [
                [
                    self.all_element_objects[e].name,
                    self.all_element_objects[e].magnetic.angle,
                    self.all_element_objects[e].physical.global_rotation.z,
                    self.all_element_objects[e].physical.start,
                    self.all_element_objects[e].physical.end,
                ]
                for e in self.elements
            ]
        )



class SChicane(Chicane):
    """An s-type chicane: :class:`chicane` with bending ratios ``(-1, 2, -2, 1)``."""

    @deprecated_kwargs(elementObjects="element_objects")
    def __init__(self, name, element_objects, type, elements, **kwargs):
        super().__init__(name, element_objects, type, elements, **kwargs)
        self.ratios = (-1, 2, -2, 1)


class GetGrids(DeprecatedMethodAliases):
    """Space-charge grid size per dimension: the power of 2 nearest the cube root of the particle count."""
    _DEPRECATED_METHOD_ALIASES = {
        "getGridSizes": "get_grid_sizes",
    }

    def __init__(self):
        self.powersof8 = np.asarray([2**j for j in range(1, 20)])

    def get_grid_sizes(self, x: PositiveInt) -> int:
        """
        Space-charge grid size for ``x`` particles, at least 4.

        Parameters
        ----------
        x: PositiveInt
            Number of particles.

        Returns
        -------
        int
        """
        self.x = abs(x)
        self.cuberoot = int(round(self.x ** (1.0 / 3)))
        return max([4, self.find_nearest(self.powersof8, self.cuberoot)])

    def find_nearest(self, array: np.ndarray | list, value: int) -> int:
        """
        The entry of ``array`` nearest ``value``.

        Parameters
        ----------
        array: np.ndarray or list
        value: int

        Returns
        -------
        int
        """
        self.array = array
        self.value = value
        self.idx = (np.abs(self.array - self.value)).argmin()
        return self.array[self.idx]


__getattr__ = deprecated_aliases(
    __name__,
    globals(),
    {
        "chicane": "Chicane",
        "element_group": "ElementGroup",
        "frameworkCommand": "FrameworkCommand",
        "frameworkGroup": "FrameworkGroup",
        "frameworkLattice": "FrameworkLattice",
        "frameworkObject": "FrameworkObject",
        "getGrids": "GetGrids",
        "global_error": "GlobalError",
        "r56_group": "R56Group",
        "runSetup": "RunSetup",
        "s_chicane": "SChicane",
    },
)
