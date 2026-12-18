"""
ELEGANT backend: the lattice, and one class per ``&command`` of the input file.

See the `Elegant manual`_.

.. _Elegant manual: https://ops.aps.anl.gov/manuals/elegant_latest/elegant.html
"""
from simba._compat import deprecated_aliases, deprecated_kwargs

import math
import os
import subprocess
from copy import copy
from pathlib import Path
import numpy as np
from warnings import warn
try:
    import sdds
except Exception:
    print("No SDDS available!")
from typing import ClassVar
from ...framework_objects import (
    FrameworkLattice,
    FrameworkCommand,
    elementkeywords,
    keyword_conversion_rules_elegant,
)
from ... import exceptions
from ...framework_helper_functions import save_file
from ...modules import beams as rbf
from ...modules.constants import speed_of_light
from ...modules.units import UnitValue
from ...modules.sdds_file import SddsTypes, SDDSFile
from typing import Dict, List, Any
from laura.models.diagnostic import DiagnosticElement
from laura.translator.converters.converter import translate_elements
from laura.translator.utils.functions import sanitize_string

DEFNS_RPN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "defns.rpn")
"""The SDDS ToolKit's RPN definitions (unmodified; licence in ``SDDS_LICENSE`` beside it)."""
os.environ.setdefault("RPN_DEFNS", DEFNS_RPN)


def elegant_element_name(name: str) -> str:
    """The name ELEGANT knows an element by: LAURA writes names to the lte as they
    are (hyphens and all), and ELEGANT reads them in upper case."""
    return name.upper()


class ElegantLattice(FrameworkLattice):
    """
    A line written as ELEGANT lattice (``.lte``) and command (``.ele``) files.
    """
    _DEPRECATED_METHOD_ALIASES = {
        "commandFiles": "command_files",
        "commandFilesOrder": "command_files_order",
        "createCommandFiles": "create_command_files",
        "elegantCommandFile": "elegant_command_file",
        "postProcess": "post_process",
        "preProcess": "pre_process",
        "processElementErrors": "process_element_errors",
        "processElementScan": "process_element_scan",
        "processRunSettings": "process_run_settings",
        "trackBeam": "track_beam",
        "writeElements": "write_elements",
    }


    code: str = "elegant"
    """The lattice object type."""

    supports_csr: ClassVar[bool] = True
    supports_laser_modulation: ClassVar[bool] = True
    supports_laser_time_profile: ClassVar[bool] = True
    supports_lsc: ClassVar[bool] = True

    electrons_only: ClassVar[bool] = True
    """elegant can track other species with ``&change_particle``, but simba
    does not write it, so anything else would be tracked as electrons."""

    supports_turns: ClassVar[bool] = True
    """``run_control``'s ``n_passes``."""

    supports_radiation: ClassVar[bool] = True
    """``SYNCH_RAD`` and ``ISR`` on the bends, which LAURA writes from the
    elements' own ``sr_enable``/``isr_enable``."""

    radiates_by_default: ClassVar[bool] = True
    """LAURA's elegant bends radiate unless told not to."""

    supports_dynamic_aperture: ClassVar[bool] = True
    """``&find_aperture``, elegant's own search."""

    supports_frequency_map: ClassVar[bool] = True
    """``&frequency_map``, which also writes the tune *diffusion* between
    the two halves of the run."""

    supports_periodic: ClassVar[bool] = True
    """``twiss_output``'s ``matched = 1``."""

    supports_programs: ClassVar[bool] = True
    """For a ``BUMPER``/``MBUMPER``, and only for one -- see
    :meth:`program_commands`."""

    supports_ramp: ClassVar[bool] = True
    """By a ``RAMPP`` element at the head of the line; see :meth:`insert_ramp`."""

    ramp_element: ClassVar[str] = "SIMBA_RAMP"
    """Name of the ``RAMPP`` simba puts at the head of a ramped line."""

    native_rf: ClassVar[str] = "fixed"
    """Measured: an ``RFCA`` gains the same, turn by turn, ramped or not --
    on absolute time, a free-running oscillator. ``follow`` is
    ``&modulate_elements`` on its ``PHASE``; see :meth:`rf_phase_commands`."""

    otm_convention: ClassVar[str] = "x, xp, y, yp, s, delta"
    """One-turn map convention."""

    otm_longitudinal_sign: ClassVar[int] = -1
    """One-turn map longitudinal sign (i.e. R56; opposite to MAD-X, Xsuite)."""

    otm_longitudinal_scale: ClassVar[int | None] = None
    """Not a rescale. ``s`` is geometric path length, so a drift measured
    ``R56 = 0`` as opposed to ``L/(beta0.gamma0)**2``."""

    allow_negative_drifts: bool = False
    """Whether negative drifts are allowed."""

    particle_definition: str | None = None
    """Name of the initial particle distribution."""

    bunch_charge: float | None = None
    """Bunch charge [C]; defaults to the input beam's."""

    q: Any = None
    """Charge element."""

    track_beam: bool = True
    """Whether to track the beam."""

    betax: float | None = None
    """Initial beta_x for matching"""

    betay: float | None = None
    """Initial beta_y for matching"""

    alphax: float | None = None
    """Initial alpha_x for matching"""

    alphay: float | None = None
    """Initial alpha_y for matching"""

    command_files: Dict = {}
    """:class:`elegantCommandFile` objects for the input file, by key."""

    final_screen: Any = None
    """Screen at the end of the line."""

    command_files_order: List = []
    """Order of :attr:`commandFiles` in the input file."""

    program_elements: ClassVar[tuple] = ("bumper", "mbumper")
    """The elegant element types a device program can be written onto: the
    only ones with a ``WAVEFORM``."""

    def model_post_init(self, __context):
        super().model_post_init(__context)
        self.particle_definition = self.input_particle_definition

    def write_elements(self) -> str:
        """
        The ELEGANT lattice file, via LAURA, with any ramp inserted.

        Returns
        -------
        str
        """
        if self.bunch_charge is not None:
            q = abs(self.bunch_charge)
        else:
            q = abs(self.global_parameters["beam"].q)
        return self.insert_ramp(self.section.to_elegant(charge=q))

    def write_ramp_waveform(self) -> str:
        """
        Write :attr:`ramp` as a ``RAMPP`` waveform beside the lattice.

        ``RAMPP`` reads it at the bunch's mean arrival time, so it is a staircase
        on :meth:`~simba.framework_objects.FrameworkLattice.ramp_clock` plus the
        bunch's mean ``t``, flat a quarter turn either side of each turn's start.
        The ratio is to ``run_setup``'s ``p_central``.

        Returns
        -------
        str
            Basename of the SDDS ``WAVEFORM`` file
        """
        from ...modules.sdds_file import SDDSFile

        rest_energy = self.rest_energy
        p0c = self.ramp.p0c_per_pass(self.turns, rest_energy)
        p_central = self.reference_p0c
        starts = np.asarray(self.ramp_clock().times) + self.reference_t0
        times, ratios = self.pass_staircase(starts, p0c / p_central)
        basename = f"{self.objectname}_ramp.sdds"
        sdds = SDDSFile(index=1, ascii=True)
        sdds.add_columns(
            ["t", "ratio"],
            [times, ratios],
            [SddsTypes.SDDS_DOUBLE, SddsTypes.SDDS_DOUBLE],
            ["s", ""],
            ["", ""],
        )
        path = os.path.join(self.global_parameters["master_subdir"], basename)
        sdds.write_file(path)
        self.files.append(path)
        return basename

    def rf_fiducial_corrections(self) -> dict:
        """
        How far to move each cavity's phase so elegant phases it to the ring's
        :attr:`reference_t0` rather than to the bunch.

        Returns
        -------
        dict
            Radians by cavity name; empty on an open line, whose reference is the bunch
        """
        if not self.fixed_reference:
            return {}
        cavities = self.live_cavities()
        if not cavities:
            return {}
        beam = self.global_parameters["beam"]
        t = np.asarray(beam.t.val, dtype=float)
        cp = np.asarray(beam.cp.val, dtype=float)
        beta = cp / np.hypot(cp, self.rest_energy)
        s_in = self.get_s_values(as_dict=True, at_entrance=True)
        corrections = {}
        for name, element in cavities.items():
            s = s_in[name]
            late = np.mean(t + s / (beta * speed_of_light)) - self.reference_time(s)
            correction = 2 * math.pi * float(element.cavity.frequency) * late
            if abs(correction) > 1e-4:
                corrections[name] = correction
        return corrections

    def rf_phase_corrections(self) -> dict:
        """
        :meth:`~simba.framework_objects.FrameworkLattice.rf_phase_corrections`,
        plus every pass's :meth:`rf_fiducial_corrections`.
        """
        corrections = super().rf_phase_corrections()
        passes = self.turns * self.passes_per_turn
        for name, correction in self.rf_fiducial_corrections().items():
            corrections[name] = corrections.get(name, np.zeros(passes)) + correction
        return corrections

    def rf_phase_commands(self) -> dict:
        """
        ``&modulate_elements`` commands moving each cavity's ``PHASE`` pass by
        pass, so elegant's fixed oscillators run as :attr:`rf_mode` asks.

        Like ``RAMPP``, ``modulate_elements`` reads its table at the bunch's time.

        Returns
        -------
        dict
            Command files to insert, keyed for ``commandFiles``; empty unless
            a correction is needed
        """
        from ...modules.sdds_file import SDDSFile

        corrections = self.rf_phase_corrections()
        if not corrections:
            return {}
        starts = self.pass_start_times()
        commands = {}
        for element, correction in corrections.items():
            name = sanitize_string(element)
            times, degrees = self.pass_staircase(starts, self.rf_phase_shifts(correction))
            basename = f"{name}_rf_phase.sdds"
            sdds = SDDSFile(index=1, ascii=True)
            sdds.add_columns(
                ["t", "phase"],
                [times, degrees],
                [SddsTypes.SDDS_DOUBLE, SddsTypes.SDDS_DOUBLE],
                ["s", "deg"],
                ["", ""],
            )
            path = os.path.join(self.global_parameters["master_subdir"], basename)
            sdds.write_file(path)
            self.files.append(path)
            key = f"rf_phase_{name}"
            command = ElegantCommandFile(objectname=key, objecttype="modulate_elements")
            for prop, value in (
                ("name", elegant_element_name(element)),
                ("item", "PHASE"),
                ("filename", f'"{basename}"'),
                ("time_column", '"t"'),
                ("amplitude_column", '"phase"'),
                ("differential", 1),
                ("multiplicative", 0),
                ("refresh_matrix", 1),
            ):
                command.add_property(prop, value)
            commands[key] = command
        return commands

    def insert_ramp(self, lattice: str) -> str:
        """
        Put a ``RAMPP`` at the head of the beamline, if the line is :attr:`ramped`.

        Parameters
        ----------
        lattice: str
            Lattice file LAURA wrote

        Returns
        -------
        str
            `lattice`, with the ``RAMPP`` defined and first in the line
        """
        if not self.ramped:
            return lattice
        head = f"{self.objectname}: LINE = ("
        if head not in lattice:
            warn(
                f"Line '{self.objectname}' is ramped, but simba could not find "
                "its LINE in the elegant lattice to put the RAMPP in. The run "
                "is tracked at a fixed energy."
            )
            return lattice
        waveform = self.write_ramp_waveform()
        element = f'{self.ramp_element}: RAMPP, WAVEFORM="{waveform}=t+ratio"\n'
        return lattice.replace(head, f"{element}{head}{self.ramp_element}, ", 1)

    def process_run_settings(self) -> tuple:
        """
        Number of runs, seed, and this section's element errors and scan from ``runSettings``.

        Returns
        -------
        tuple
            ``(nruns, seed, elementErrors, elementScan)``; the last two may be None
        """
        nruns = self.run_settings.nruns
        seed = self.run_settings.seed
        element_errors = (
            None
            if (self.run_settings.element_errors is None)
            else self.process_element_errors(self.run_settings.element_errors)
        )
        element_scan = (
            None
            if (self.run_settings.elementScan is None)
            else self.process_element_scan(self.run_settings.elementScan, nruns)
        )
        return nruns, seed, element_errors, element_scan

    @deprecated_kwargs(elementErrors="element_errors")
    def process_element_errors(self, element_errors: Dict) -> Dict:
        """
        Turn `elementErrors` into ``&error_elements`` settings for this section.

        Element names may use ``*`` wildcards; errors on matches are bound together.

        Parameters
        ----------
        elementErrors: Dict
            Element name to ``{parameter: error definition}``

        Returns
        -------
        Dict
            Element name to ``{elegant keyword: error settings}``
        """

        output = {}
        default_err = {
            "amplitude": 1e-6,
            "fractional": 0,
            "type": '"gaussian"',
        }

        for ele, error_defn in element_errors.items():
            # identify element names with wildcard characters
            wildcard = "*" in ele

            # raise errors for non-wildcarded element names that don't exist in the global lattice
            if (ele not in self.all_elements) and (not wildcard):
                raise KeyError(
                    f"Lattice element {ele} does not exist in the current lattice"
                )

            # check if the lattice element (or a wildcard match) exist in the local lattice section
            # fetch the element type (or the types of matching elements, if using a wildcard name)
            element_exists = False
            if (ele in self.elements) and not wildcard:
                element_exists = True
                element_types = [self.element_objects[ele].hardware_type]
            elif wildcard:
                element_matches = [
                    x for x in self.elements if (ele.replace("*", "") in x)
                ]
                if len(element_matches) != 0:
                    element_exists = True
                    element_types = [
                        self.element_objects[x].hardware_type for x in element_matches
                    ]

            # if the element exists in the local lattice, do processing
            if element_exists:
                output[ele] = {}

                # check that all matching elements have the same type
                ele_type = str(element_types[0])
                has_expected_type = [(x == ele_type) for x in element_types]
                if not all(has_expected_type):
                    raise TypeError(
                        "All lattice elements matching a wilcarded element name must have the same type"
                    )

                # check error definition associated with each of the element parameters
                # for example, an element corresponding to an RF cavity might have parameters 'amplitude' and 'phase'
                for param in error_defn:
                    # check that the current element type has this parameter
                    if param not in elementkeywords[ele_type]["keywords"]:
                        raise KeyError(
                            f"Element type {ele_type} has no associated keyword {param}"
                        )

                    # e.g. simba's cavity 'amplitude' is elegant's 'voltage'
                    conversions = keyword_conversion_rules_elegant[ele_type]
                    keyword = conversions.get(param, param)
                    output[ele][keyword] = copy(default_err)

                    # fill in the define error parameters
                    for k in default_err:
                        if k in error_defn[param]:
                            output[ele][keyword][k] = error_defn[param][k]

                    # bind errors across wildcarded elements
                    if wildcard:
                        output[ele][keyword]["bind"] = 1
                        output[ele][keyword]["bind_across_names"] = 1
        return output

    @deprecated_kwargs(elementScan="element_scan")
    def process_element_scan(self, element_scan: Dict, nsteps: int) -> Dict | None:
        """
        Turn `elementScan` into ``&scan_elements`` settings, writing the scan values to SDDS.

        Parameters
        ----------
        elementScan: Dict
            ``name``, ``item``, ``min``, ``max`` and ``multiplicative`` of the scan
        nsteps: int
            Number of steps, the first being the unchanged baseline

        Returns
        -------
        Dict or None
            The scan settings, or None if the element is not in this section
        """
        # extract the name of the beamline element, and the parameter to scan
        ele, param = element_scan["name"], element_scan["item"]

        # raise errors for element names that don't exist anywhere in the global lattice
        if ele not in self.all_elements:
            raise KeyError(
                f"Lattice element {ele} does not exist in the current lattice"
            )

        # check if the lattice element exists in the local lattice section and fetch the element type
        element_exists = ele in self.elements
        if element_exists:
            ele_type = self.element_objects[ele].hardware_type

            # check that the element type has the parameter corresponding to the scan variable
            if param not in elementkeywords[ele_type]["keywords"]:
                raise KeyError(
                    f"Element type {ele_type} has no associated parameter {param}"
                )

            conversions = keyword_conversion_rules_elegant[ele_type]
            keyword = conversions.get(param, param)

            # build the scan value array
            scan_values = np.linspace(
                element_scan["min"], element_scan["max"], int(nsteps) - 1
            )

            # the first scan step is always the baseline simulation, for fiducialization
            multiplicative = element_scan["multiplicative"]
            if multiplicative:
                if 1.0 not in list(scan_values):
                    scan_values = [1.0] + list(scan_values)
            else:
                if 0.0 not in list(scan_values):
                    scan_values = [0.0] + list(scan_values)

            # build the SDDS file with the scan values
            scan_fname = f"{ele}-{param}.sdds"
            scan_sdds = SddsFile()
            scan_sdds.add_parameter("name", [ele], type=sdds.SDDS(0).SDDS_STRING)
            scan_sdds.add_parameter("item", [keyword], type=sdds.SDDS(0).SDDS_STRING)
            scan_sdds.add_parameter("multiplicative", [int(multiplicative)])
            scan_sdds.add_parameter("nominal", [getattr(self.elements[ele], param)])
            scan_sdds.add_column("values", scan_values)
            scan_sdds.save(self.global_parameters["master_subdir"] + "/" + scan_fname)

            return {
                "name": ele,
                "item": keyword,
                "differential": int(not multiplicative),
                "multiplicative": int(multiplicative),
                "enumeration_file": scan_fname,
                "enumeration_column": "values",
            }

        else:
            return None

    def write(self) -> None:
        """
        Write the lattice (:meth:`writeElements`) and command files (from
        :meth:`createCommandFiles`) to `master_subdir`.
        """
        lattice_file = (
            self.global_parameters["master_subdir"] + "/" + self.objectname + ".lte"
        )
        save_file(lattice_file, self.write_elements())
        self.files.append(lattice_file)
        command_file = (
            self.global_parameters["master_subdir"] + "/" + self.objectname + ".ele"
        )
        save_file(command_file, "", "w")
        self.files.append(command_file)
        if len(self.command_files_order) > 0:
            for cfileid in self.command_files_order:
                if cfileid in self.command_files:
                    cfile = self.command_files[cfileid]
                    save_file(command_file, cfile.write_elegant(), "a")
                    self.files.append(command_file)
        else:
            warn("commandFilesOrder length is zero; run createCommandFiles first")

    def _elegant_type(self, name: str) -> str:
        """
        The elegant element type LAURA writes `name` as, lowercased.

        Parameters
        ----------
        name: str
            Element name

        Returns
        -------
        str
            ELEGANT element type, or "" if unknown
        """
        element = self.elements.get(name)
        if element is None:
            return ""
        translator = translate_elements([element]).get(name)
        if translator is None:
            return ""
        return translator._convert_type_elegant(translator.hardware_type).lower()

    def write_program_waveform(self, program) -> str:
        """
        Write one program's ``(t, factor)`` table beside the lattice, timed in
        seconds from the firing pass, where elegant starts a ``WAVEFORM``.

        Parameters
        ----------
        program: :class:`~simba.modules.device_program.DeviceProgram`
            Program to write

        Returns
        -------
        str
            Basename of the SDDS ``WAVEFORM`` file
        """
        from ...modules.sdds_file import SDDSFile

        times, factors = program.factor_knots(
            self.revolution_period,
            origin_turn=program.first_turn,
            clock=self.ramp_clock(),
        )
        basename = f"{sanitize_string(program.element)}_program.sdds"
        sdds = SDDSFile(index=1, ascii=True)
        sdds.add_columns(
            ["t", "factor"],
            [times, factors],
            [SddsTypes.SDDS_DOUBLE, SddsTypes.SDDS_DOUBLE],
            ["s", ""],
            ["", ""],
        )
        path = os.path.join(self.global_parameters["master_subdir"], basename)
        sdds.write_file(path)
        self.files.append(path)
        return basename

    def program_commands(self) -> dict:
        """
        ``&alter_elements`` commands for each program's peak, firing pass and waveform.

        ``FIRE_ON_PASS`` is zero-based (measured): ``FIRE_ON_PASS=2`` first kicks
        on the third pass.

        Returns
        -------
        dict
            Command files to insert, keyed for ``commandFiles``; empty if
            nothing is programmed
        """
        commands = {}
        for program in self.programs:
            etype = self._elegant_type(program.element)
            if etype not in self.program_elements:
                warn(
                    f"Line '{self.objectname}' programs '{program.element}', "
                    f"which elegant writes as a {etype or 'missing element'}. "
                    "Only a BUMPER or MBUMPER carries a WAVEFORM"
                )
                continue
            name = sanitize_string(program.element)
            waveform = self.write_program_waveform(program)
            for item, key, value in (
                ("ANGLE", "value", program.peak),
                ("FIRE_ON_PASS", "value", program.first_turn - 1),
                ("WAVEFORM", "string_value", f'"{waveform}=t+factor"'),
            ):
                key_name = f"program_{name}_{item.lower()}"
                command = ElegantCommandFile(
                    objectname=key_name,
                    objecttype="alter_elements",
                    item=item,
                    **{key: value},
                )
                command.add_property("name", elegant_element_name(program.element))
                commands[key_name] = command
        return commands

    def create_command_files(self) -> None:
        """
        Fill :attr:`commandFiles` and :attr:`commandFilesOrder` from the run settings,
        lattice and beam, unless already filled.
        """
        if not isinstance(self.command_files, dict) or self.command_files == {}:
            nruns, seed, element_errors, element_scan = self.process_run_settings()
            self.command_files["global_settings"] = ElegantGlobalSettingsCommand(
                warning_limit=0
            )
            self.command_files["run_setup"] = ElegantRunSetupCommand(
                lattice=self.objectname + ".lte",
                p_central=self.reference_p0c / self.rest_energy,
                random_number_seed=seed or None,
                s_start=self.entrance_s,
                use_beamline=self.objectname,
                **({"always_change_p0": 0} if self.fixed_reference else {}),
            )

            for key, command in self.program_commands().items():
                self.command_files[key] = command
            for key, command in self.rf_phase_commands().items():
                self.command_files[key] = command

            if element_errors is not None:
                self.command_files["run_control"] = ElegantRunControlCommand(
                    n_steps=nruns,
                    n_passes=self.turns,
                    reset_rf_for_each_step=0,
                    first_is_fiducial=1,
                )
                self.command_files["error_elements"] = ElegantErrorElementsCommand(
                    lattice=self, element_errors=element_errors, nruns=nruns
                )
                for e in element_errors:
                    for item in element_errors[e]:
                        self.command_files["error_element_" + e + "_" + item] = (
                            ElegantCommandFile(
                                objectname="error_element",
                                objecttype="error_element",
                                name=elegant_element_name(e),
                                item=item,
                                allow_missing_elements=1,
                                **element_errors[e][item],
                            )
                        )
            elif element_scan is not None:
                self.command_files["run_control"] = ElegantRunControlCommand(
                    n_steps=nruns - 1,
                    n_passes=self.turns,
                    n_indices=1,
                    reset_rf_for_each_step=0,
                    first_is_fiducial=1,
                )
                self.command_files["scan_elements"] = ElegantScanElementsCommand(
                    name=elegant_element_name(element_scan["name"]),
                    item=element_scan["item"],
                    enumeration_file=element_scan["enumeration_file"],
                    enumeration_column=element_scan["enumeration_column"],
                    multiplicative=int(element_scan["multiplicative"]),
                    nruns=nruns,
                )
            else:
                self.command_files["run_control"] = ElegantRunControlCommand(
                    n_steps=1, n_passes=self.turns
                )

            if not self.lsc_in_use:
                beamtwiss = self.global_parameters["beam"].twiss
                self.command_files["twiss_output"] = ElegantTwissOutputCommand(
                    beam=self.global_parameters["beam"],
                    matched=int(self.periodic),
                    beta_x=None if self.periodic else beamtwiss.beta_x_corrected,
                    beta_y=None if self.periodic else beamtwiss.beta_y_corrected,
                    alpha_x=None if self.periodic else beamtwiss.alpha_x_corrected,
                    alpha_y=None if self.periodic else beamtwiss.alpha_y_corrected,
                )
            self.command_files["floor_coordinates"] = ElegantFloorCoordinatesCommand(
                X0=self.start_object.physical.start.x,
                Y0=self.start_object.physical.start.y,
                Z0=self.start_object.physical.start.z,
            )
            if not self.lsc_in_use:
                self.command_files["matrix_output"] = ElegantMatrixOutputCommand()
            else:
                warn(
                    f"{self.objectname}: no twiss or matrix output -- elegant builds those "
                    "matrices before any beam exists, and an element doing LSC has no "
                    "matrix without a charge ('No charge defined for LSC'). Tracking is "
                    "unaffected; set lsc_enable = False on the lattice to get the optics."
                )
            self.command_files["sdds_beam"] = ElegantSddsBeamCommand(
                lattice=self,
                input=self.objectname + "_input.sdds",
                reuse_bunch=1,
                fiducialization_bunch=0,
                center_arrival_time=0,
            )
            self.command_files["track"] = ElegantTrackCommand(
                track_beam=self.track_beam
            )
            self.command_files_order = list(
                self.command_files.keys()
            )

    def pre_process(self) -> None:
        """
        Load the input beam, write it as SDDS, and create the command files.
        """
        super().pre_process()
        prefix = self.get_prefix()
        self.load_input_beam(prefix, self.particle_definition)
        self.check_laser_pulse()
        if self.track_beam:
            self.hdf5_to_sdds()
        self.create_command_files()

    def check_laser_pulse(self) -> None:
        """
        Warn when a laser heater without a time profile has a pulse not much longer
        than the bunch, or a timing offset: elegant's laser is then CW, so it over-heats
        and ignores the offset.
        """
        for w in self.get_element_type("wiggler"):
            laser = getattr(w, "laser", None)
            if laser is None or not laser.peak_power or laser.field_definition is not None:
                continue
            sigma_b = np.std(self.global_parameters["beam"].t.val)
            reasons = []
            sigma_l = laser.pulse_duration_fwhm / (2 * np.sqrt(np.log(2)))
            overheat = np.sqrt(1 + 2 * (sigma_b / sigma_l) ** 2)
            if overheat > 1.1:
                reasons.append(
                    f"a {laser.pulse_duration_fwhm * 1e12:.3g} ps FWHM pulse on a "
                    f"{sigma_b * 1e12:.3g} ps rms bunch, so the heating (added variance) "
                    f"is about {overheat:.2f}x a Gaussian pulse's"
                )
            if laser.initial_position:
                reasons.append(f"initial_position = {laser.initial_position} m is ignored")
            if reasons:
                warn(exceptions.LaserPulseIgnoredWarning(self.objectname, w.name, reasons))

    def _ring_study_deck(self, suffix: str, *commands) -> str | None:
        """
        Write a second, focused ``.ele`` for a ring study and run it.

        It runs in its own directory, since LAURA's ``WATCH`` filenames are
        ``./<name>.SDDS`` and would overwrite the tracking run's.

        Returns
        -------
        str | None
            Stem of the run, or None if elegant was not run.
        """
        parent = self.global_parameters["master_subdir"]
        lattice = os.path.join(parent, f"{self.objectname}.lte")
        if not os.path.isfile(lattice):
            save_file(lattice, self.write_elements())
        stem = f"{self.objectname}_{suffix}"
        workdir = os.path.join(parent, stem)
        os.makedirs(workdir, exist_ok=True)
        setup = ElegantRunSetupCommand(
            lattice=os.path.join("..", f"{self.objectname}.lte"),
            p_central=self.reference_p0c / self.rest_energy,
            use_beamline=self.objectname,
            **({"always_change_p0": 0} if self.fixed_reference else {}),
        )
        twiss = ElegantTwissOutputCommand(
            beam=self.global_parameters["beam"], matched=1
        )
        deck = os.path.join(workdir, f"{stem}.ele")
        save_file(deck, "", "w")
        for part in (setup, twiss, *commands):
            save_file(deck, part.write_elegant(), "a")
        self.files.append(deck)
        subdir = workdir
        command_line = self.executables.build_command(
            self.executables[self.code] + [f"{stem}.ele"], os.path.abspath(subdir)
        )
        try:
            subprocess.run(
                command_line, cwd=os.path.abspath(subdir), check=True,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except (subprocess.CalledProcessError, FileNotFoundError, OSError) as error:
            warn(f"elegant {suffix} run failed for {self.objectname}: {error}")
            return None
        return stem

    @staticmethod
    def _without_watch_output() -> "ElegantCommandFile":
        """``&alter_elements`` disabling every ``WATCH``."""
        command = ElegantCommandFile(
            objectname="no_watch_output", objecttype="alter_elements",
            item="DISABLE", value=1, allow_missing_elements=1,
        )
        command.add_property("name", "*")
        command.add_property("type", "WATCH")
        return command

    def track_reference_particle(self) -> dict:
        """
        One particle (``&bunched_beam``), recorded every turn by a screen's ``WATCH``.

        Returns
        -------
        dict
            ``x``/``px``/``y``/``py`` per turn, or ``{}`` if elegant wrote
            no watch file.
        """
        screens = self.screens_and_markers_and_bpms
        if not screens:
            warn(
                f"Line '{self.objectname}' has no screen, so elegant has "
                "nowhere to record a trajectory."
            )
            return {}
        nudge = float((self.da_settings or {}).get("x_max", 1e-3)) / 100.0
        stem = self._ring_study_deck(
            "reference",
            ElegantRunControlCommand(n_steps=1, n_passes=self.turns),
            ElegantBunchedBeamCommand(
                n_particles_per_bunch=1,
                centroid_x=nudge,
                centroid_y=nudge,
            ),
            ElegantTrackCommand(),
        )
        if stem is None:
            return {}
        path = (
            Path(self.global_parameters["master_subdir"])
            / stem
            / f"{screens[0].name}.SDDS"
        )
        if not path.is_file():
            warn(f"elegant wrote no watch file for {self.objectname}")
            return {}
        from ...modules.sdds_file import SDDSFile

        trajectory = {name: [] for name in ("x", "px", "y", "py")}
        columns = {"x": "x", "px": "xp", "y": "y", "py": "yp"}
        try:
            pages = rbf.sdds.count_sdds_pages(str(path))
            for page in range(pages):
                sdds = SDDSFile(index=1)
                sdds.read_file(str(path), page=page)
                data = sdds.columns()
                for name, column in columns.items():
                    trajectory[name].append(float(np.atleast_1d(data[column].data)[0]))
        except Exception as error:
            warn(f"elegant watch file unreadable for {self.objectname}: {error}")
            return {}
        return {name: np.asarray(values) for name, values in trajectory.items()}

    def _da_bounds(self) -> dict:
        """``find_aperture``'s box and ray count, the rays :meth:`da_rays`
        gives the other codes."""
        xs, ys = self.da_grid()
        return {
            "xmin": -float(xs[-1]),
            "xmax": float(xs[-1]),
            "ymin": 0.0,
            "ymax": float(ys[-1]),
            "nx": max(2, int(len(xs))),
            "ny": int(len(ys)),
            "n_lines": max(2, int(self.da_settings.get("n_lines", 11))),
        }

    def run_dynamic_aperture(self) -> list:
        """
        ``&find_aperture``'s own search for the boundary (not a survival grid).

        Returns
        -------
        list
            ``(x, y, turns_survived)`` along the aperture boundary.
        """
        stem = self._ring_study_deck(
            "aperture",
            self._without_watch_output(),
            ElegantRunControlCommand(n_steps=1, n_passes=self.turns),
            ElegantFindApertureCommand(
                output=f"{self.objectname}_aperture.aper", **self._da_bounds()
            ),
        )
        if stem is None:
            return []
        path = Path(self.global_parameters["master_subdir"]) / stem / f"{stem}.aper"
        if not path.is_file():
            warn(f"elegant wrote no aperture file for {self.objectname}")
            return []
        try:
            from ...modules.sdds_file import SDDSFile

            sdds = SDDSFile(index=1)
            sdds.read_file(str(path))
            columns = sdds.columns()
            xs = np.atleast_1d(columns["x"].data)
            ys = np.atleast_1d(columns["y"].data)
        except Exception as error:
            warn(f"elegant aperture file unreadable for {self.objectname}: {error}")
            return []
        self.dynamic_aperture = [
            (float(x), float(y), self.turns) for x, y in zip(xs, ys)
        ]
        return self.dynamic_aperture

    def run_frequency_map(self) -> list:
        """
        ``&frequency_map``, whose own tunes are an independent check on
        :func:`~simba.modules.matrices.tune_from_trajectory`.

        Returns
        -------
        list
            ``(x, y, tune_x, tune_y, diffusion)`` per surviving grid point.
        """
        grid_x, grid_y = self.da_grid()
        bounds = {
            "xmin": float(grid_x[0]),
            "xmax": float(grid_x[-1]),
            "ymin": float(grid_y[0]),
            "ymax": float(grid_y[-1]),
            "nx": int(len(grid_x)),
            "ny": int(len(grid_y)),
        }
        stem = self._ring_study_deck(
            "fma",
            self._without_watch_output(),
            ElegantRunControlCommand(n_steps=1, n_passes=self.turns),
            ElegantFrequencyMapCommand(
                output=f"{self.objectname}_fma.fma", **bounds
            ),
        )
        if stem is None:
            return []
        path = Path(self.global_parameters["master_subdir"]) / stem / f"{stem}.fma"
        if not path.is_file():
            warn(f"elegant wrote no frequency map for {self.objectname}")
            return []
        try:
            from ...modules.sdds_file import SDDSFile

            sdds = SDDSFile(index=1)
            sdds.read_file(str(path))
            columns = sdds.columns()
            xs = np.atleast_1d(columns["x"].data)
            ys = np.atleast_1d(columns["y"].data)
            qxs = np.atleast_1d(columns["nux"].data)
            qys = np.atleast_1d(columns["nuy"].data)
            # `include_changes` writes the tune drift between the halves of
            # the run, which is the diffusion the other codes report.
            dxs = np.atleast_1d(columns["dnux"].data) if "dnux" in columns else None
            dys = np.atleast_1d(columns["dnuy"].data) if "dnuy" in columns else None
        except Exception as error:
            warn(f"elegant frequency map unreadable for {self.objectname}: {error}")
            return []
        self.frequency_map = []
        for index, (x, y, qx, qy) in enumerate(zip(xs, ys, qxs, qys)):
            if qx < 0 or qy < 0:
                continue
            if dxs is None or dys is None:
                diffusion = float("nan")
            else:
                diffusion = math.log10(
                    max(math.hypot(float(dxs[index]), float(dys[index])), 1e-16)
                )
            self.frequency_map.append(
                (float(x), float(y), float(qx), float(qy), diffusion)
            )
        return self.frequency_map

    def read_optics_summary(self) -> dict:
        """elegant writes the lot into the ``%s.twi`` parameters;
        with ``matched = 1`` they are the ring's."""
        path = Path(self.global_parameters["master_subdir"]) / f"{self.objectname}.twi"
        if not path.is_file():
            return {}
        try:
            from ...modules.sdds_file import SDDSFile

            sdds = SDDSFile(index=1)
            sdds.read_file(str(path))
            params = sdds.parameters()
        except Exception as error:
            warn(f"elegant twiss parameters unreadable for {self.objectname}: {error}")
            return {}
        keys = {
            "tune_x_total": "nux",
            "tune_y_total": "nuy",
            "chromaticity_x": "dnux/dp",
            "chromaticity_y": "dnuy/dp",
            "momentum_compaction": "alphac",
        }
        summary = {}
        for name, key in keys.items():
            if key in params:
                summary[name] = float(np.atleast_1d(params[key].data)[-1])
        return summary

    def read_one_turn_map(self):
        """
        The last cumulative matrix in elegant's ``%s.mat``: the whole line.

        Returns
        -------
        numpy.ndarray | None
            The 6x6 map, or None if elegant wrote no matrix file (as with LSC;
            see :meth:`createCommandFiles`).
        """
        from ...modules.matrices import Matrices

        path = Path(self.global_parameters["master_subdir"]) / f"{self.objectname}.mat"
        if not path.is_file():
            return None
        matrix = Matrices()
        matrix.load(str(path), reset=True, cumulative=True)
        cumulative = matrix.cumulative_r()
        if not len(cumulative) or not len(cumulative[0]):
            return None
        return np.asarray(cumulative[0][-1], dtype=float)

    def post_process(self) -> None:
        """
        Convert the screens' and markers' outputs, in ``conversion_workers`` processes
        (see :func:`~simba.framework_helper_functions.convert_outputs`), and clear :attr:`commandFiles`.
        """
        super().post_process()
        if self.track_beam:
            screens = list(self.screens_and_markers_and_bpms)
            if (
                self.final_screen is not None
                and self.final_screen.output_filename.lower()
                not in [s.output_filename.lower() for s in screens]
            ):
                screens.append(self.final_screen)
            toffset = -1 * np.mean(self.global_parameters["beam"].particles.t)
            self.convert_outputs(
                lambda s: self.sdds_to_hdf5(s, toffset=toffset, ref_index=self.ref_idx),
                screens,
            )
        self.command_files = {}

    def hdf5_to_sdds(self, write: bool = True) -> None:
        """
        Write the input beam as ``<objectname>_input.sdds``, if `write`.
        """
        sddsbeamfilename = self.objectname + "_input.sdds"
        if write:
            rbf.sdds.write_sdds_file(
                self.global_parameters["beam"],
                self.global_parameters["master_subdir"] + "/" + sddsbeamfilename,
            )
            self.files.append(self.global_parameters["master_subdir"] + "/" + sddsbeamfilename)

    def sdds_to_hdf5(
            self,
            screen: DiagnosticElement,
            toffset: float = 0.0,
            ref_index: int = None
    ) -> None:
        """
        Convert a screen's SDDS output to simba beam files, one per output turn.

        Parameters
        ----------
        screen: laura.models.diagnostic.DiagnosticElement
            The screen
        toffset: float, optional
            Unused
        ref_index: int, optional
            Reference particle index
        """
        rootname = f"{self.global_parameters['master_subdir']}/{screen.name}"
        elegantbeamfilename = f"{rootname}.SDDS"
        if not os.path.isfile(elegantbeamfilename):
            if screen.hardware_type != "Beam_Position_Monitor":
                warn(f"{screen.name}: elegant wrote no beam file, nothing to convert")
            return
        xyzoffset = [0.0, 0.0, screen.physical.middle.z]
        wanted = self.output_turns()
        # one load for every page
        sdds_file = SDDSFile(index=1)
        if self.turns > 1:
            npages = sdds_file.count_pages(elegantbeamfilename)
            pages = [
                (min(data_turn, npages) - 1, name_turn)
                for data_turn, name_turn in wanted
            ]
        else:
            pages = [(-1, None)]
        for page, turn in pages if self.writes_output(screen.name) else []:
            beam = rbf.Beam()
            rbf.sdds.read_sdds_beam_file(
                beam,
                elegantbeamfilename,
                page=page,
                xyzoffset=xyzoffset,
                ref_index=ref_index,
                sdds_file=sdds_file,
            )
            beam._beam.s = UnitValue(self.output_s(screen.name), units="m")
            beam.turn = self.beam_turn(turn)
            self.write_beam_file(beam, screen.name, turn)
        if self.global_parameters["delete_tracking_files"]:
            os.remove(elegantbeamfilename)

    def run(self):
        """Run elegant on ``<objectname>.ele``."""
        command = self.executables[self.code] + [self.objectname + ".ele"]
        workdir = os.path.abspath(self.global_parameters["master_subdir"])
        command = self.executables.build_command(command, workdir)
        logfile = os.path.join(workdir, self.objectname + ".log")
        if self.remote_setup:
            super().run_remote()
        elif os.name != "nt":
            my_env = {**os.environ}
            if self.global_parameters["simcodes_location"] is not None:
                rpn_defns = os.path.join(
                    os.path.abspath(self.global_parameters["simcodes_location"]),
                    "Elegant",
                    "defns_linux.rpn",
                )
                if os.path.isfile(rpn_defns):
                    my_env["RPN_DEFNS"] = rpn_defns
            self.run_command(
                command,
                logfile,
                cwd=self.global_parameters["master_subdir"],
                env=my_env,
            )
        else:
            code_string = " ".join(self.executables[self.code]).lower()
            # a container command (docker/apptainer/wsl) stays POSIX-style; only a
            # native Windows executable needs its paths in native backslash form
            is_container_command = command and command[0] in ("docker", "apptainer", "wsl")
            if "pelegant" in code_string:
                if self.global_parameters["simcodes_location"] is not None:
                    rpn_defns = (
                        os.path.abspath(self.global_parameters["simcodes_location"])
                        + "/Elegant/defns.rpn"
                    )
                    if not is_container_command:
                        rpn_defns = rpn_defns.replace("/", "\\")
                    command = (
                        [command[0]]
                        + ["-env", "RPN_DEFNS", rpn_defns]
                        + command[1:]
                    )
                if not is_container_command:
                    command = [c.replace("/", "\\") for c in command]
                self.run_command(
                    command, logfile, cwd=self.global_parameters["master_subdir"]
                )
            else:
                if not is_container_command:
                    command = [c.replace("/", "\\") for c in command]
                my_env = {**os.environ}
                if self.global_parameters["simcodes_location"] is not None:
                    rpn_defns = (
                        os.path.abspath(self.global_parameters["simcodes_location"])
                        + "/Elegant/defns.rpn"
                    )
                    if not is_container_command:
                        rpn_defns = rpn_defns.replace("/", "\\")
                    my_env["RPN_DEFNS"] = rpn_defns
                self.run_command(
                    command,
                    logfile,
                    cwd=self.global_parameters["master_subdir"],
                    env=my_env,
                )

    def elegant_command_file(self, *args, **kwargs):
        return ElegantCommandFile(*args, **kwargs)


class ElegantCommandFile(FrameworkCommand):
    """
    A generic ``&command`` of an ELEGANT input file.
    """


class ElegantGlobalSettingsCommand(ElegantCommandFile):
    """
    Global settings for an ELEGANT input file; see `Elegant global settings`_

    .. _Elegant global settings: https://ops.aps.anl.gov/manuals/elegant_latest/elegantsu37.html#x45-440007.28
    """

    inhibit_fsync: int = 0
    """See `Elegant global settings`_."""

    mpi_io_force_file_sync: int = 0
    """See `Elegant global settings`_."""

    mpi_io_read_buffer_size: int = 16777216
    """See `Elegant global settings`_."""

    mpi_io_write_buffer_size: int = 16777216
    """See `Elegant global settings`_."""

    usleep_mpi_io_kludge: int = 0
    """See `Elegant global settings`_."""

    objectname: str = "global_settings"
    """Name of object for frameworkObject"""

    objecttype: str = "global_settings"
    """Type of object for frameworkObject"""


class ElegantRunSetupCommand(ElegantCommandFile):
    """
    Run setup for an ELEGANT input file; see `Elegant run setup`_

    .. _Elegant run setup: https://ops.aps.anl.gov/manuals/elegant_latest/elegantsu69.html#x77-760007.60
    """

    pcentral: float = 0.0
    """Central momentum in units of beta-gamma"""

    random_number_seed: int | None = None
    """Seed for random number generators; None leaves elegant's default (fixed), 0 is from the clock."""

    always_change_p0: int = 1
    """Match the reference momentum to the beam momentum after each element."""

    default_order: int = 3
    """The default order of transfer matrices used for elements having matrices."""

    lattice: FrameworkLattice | str = None
    """Lattice filename."""

    centroid: str = "%s.cen"
    """File to which centroid data is to be written"""

    sigma: str = "%s.sig"
    """File to which sigma data is to be written"""

    lattice_filename: str = None
    """Name of lattice filename for ELEGANT"""

    s_start: float = 0.0
    """Starting s position"""

    objectname: str = "run_setup"
    """Name of objectname for elegant run_setup"""

    objecttype: str = "run_setup"
    """Name of objecttype for elegant run_setup"""


class ElegantErrorElementsCommand(ElegantCommandFile):
    """
    Error control for an ELEGANT input file; see `Elegant error control`_

    .. _Elegant error control: https://ops.aps.anl.gov/manuals/elegant_latest/elegantsu33.html#x41-400007.24
    """
    _DEPRECATED_METHOD_ALIASES = {
        "elementErrors": "element_errors",
    }

    element_errors: Dict = None
    """Dictionary of elements with errors"""

    nruns: int = 1
    """Number of error runs to perform"""

    lattice: FrameworkLattice = None
    """:class:`~simba.framework_objects.FrameworkLattice` object"""

    no_errors_for_first_step: int = 1
    """Perform the first run without errors"""

    error_log: str = "%s.erl"
    """File to which errors are to be logged"""

    objectname: str = "error_control"
    """Name of frameworkObject objectname"""

    objecttype: str = "error_control"
    """Name of frameworkObject objecttype"""


class ElegantScanElementsCommand(ElegantCommandFile):
    """
    Element scan for an ELEGANT input file; see `Elegant vary element`_

    .. _Elegant vary element: https://ops.aps.anl.gov/manuals/elegant_latest/elegantsu85.html#x93-920007.76
    """

    name: str
    """Element name to scan"""

    item: str
    """Parameter to scan"""

    enumeration_file: str
    """SDDS file of the scan values"""

    enumeration_column: str
    """Column of the scan values in `enumeration_file`"""

    multiplicative: int = 0
    """Whether to multiply the original value by the values in the scan range"""

    nruns: int = 1
    """Number of runs to perform"""

    index_number: int = 0
    """Scan number index"""

    lattice: FrameworkLattice = None
    """:class:`~simba.framework_objects.FrameworkLattice` object"""

    objectname: str = "vary_element"
    """Name of frameworkObject objectname"""

    objecttype: str = "vary_element"
    """Name of frameworkObject objecttype"""


class ElegantRunControlCommand(ElegantCommandFile):
    """
    Run control for an ELEGANT input file; see `Elegant run control`_

    .. _Elegant run control: https://ops.aps.anl.gov/manuals/elegant_latest/elegantsu68.html#x76-750007.59
    """

    objectname: str = "run_control"
    """Name of frameworkObject objectname"""

    objecttype: str = "run_control"
    """Name of frameworkObject objecttype"""

    n_steps: int = 1
    """Number of steps"""

    n_passes: int = 1
    """Number of passes"""


class ElegantTwissOutputCommand(ElegantCommandFile):
    """
    Twiss output for an ELEGANT input file; see `Elegant twiss output`_

    .. _Elegant twiss output: https://ops.aps.anl.gov/manuals/elegant_latest/elegantsu82.html#x90-890007.73
    """

    beam: rbf.Beam
    """Particle distribution"""

    beta_x: float | None = None
    """Initial beta_x; if `None`, take it from `beam`"""

    beta_y: float | None = None
    """Initial beta_y; if `None`, take it from `beam`"""

    alpha_x: float | None = None
    """Initial alpha_x; if `None`, take it from `beam`"""

    alpha_y: float | None = None
    """Initial alpha_y; if `None`, take it from `beam`"""

    eta_x: float | None = None
    """Initial eta_x; if `None`, take it from `beam`"""

    eta_xp: float | None = None
    """Initial eta_xp; if `None`, take it from `beam`"""

    matched: int = 0
    """Flag to indicate whether beam is matched"""

    output_at_each_step: int = 0
    """Flag to indicate whether to output twiss at each step"""

    radiation_integrals: int = 1
    """Calculate radiation integrals"""

    statistics: int = 1
    """Calculate beam statistics"""

    filename: str = "%s.twi"
    """Twiss output file"""

    objectname: str = "twiss_output"
    """Name of object"""

    objecttype: str = "twiss_output"
    """Type of object"""


class ElegantFloorCoordinatesCommand(ElegantCommandFile):
    """
    Floor coordinates for an ELEGANT input file; see `Elegant floor coordinates`_

    .. _Elegant floor coordinates: https://ops.aps.anl.gov/manuals/elegant_latest/elegantsu35.html#x43-420007.26
    """
    lattice: FrameworkLattice = None
    """:class:`~simba.framework_objects.FrameworkLattice` object"""

    filename: str = "%s.flr"
    """Filename for elegant .flr file"""

    X0: float = 0.0
    """Initial horizontal floor position"""

    Y0: float = 0.0
    """Initial vertical floor position"""

    Z0: float = 0.0
    """Initial longitudinal floor position"""

    theta0: float = 0.0
    """Initial global rotation"""

    magnet_centers: float = 0
    """Output magnet centres rather than ends"""

    objectname: str = "floor_coordinates"
    """Name of object"""

    objecttype: str = "floor_coordinates"
    """Type of object"""

    @property
    def x0(self) -> float:
        return self.X0

    @property
    def y0(self) -> float:
        return self.Y0

    @property
    def z0(self) -> float:
        return self.Z0


class ElegantBunchedBeamCommand(ElegantCommandFile):
    """
    Bunch generation for an ELEGANT input file; see `Elegant bunched beam`_

    .. _Elegant bunched beam: https://ops.aps.anl.gov/manuals/elegant_latest/elegantsu19.html
    """
    _DEPRECATED_METHOD_ALIASES = {
        "write_Elegant": "write_elegant",
    }

    n_particles_per_bunch: int = 1
    """Particles generated. ``1`` is the reference-particle case."""

    one_random_bunch: int = 1
    """Reuse one bunch rather than regenerating it per step."""

    centroid_x: float | None = None
    """Launch offset in ``x``; written as ``centroid[0]``."""

    centroid_y: float | None = None
    """Launch offset in ``y``; written as ``centroid[2]``."""

    objectname: str = "bunched_beam"
    """Name of object"""

    objecttype: str = "bunched_beam"
    """Type of object"""

    def write_elegant(self) -> str:
        """Adds ``centroid[0]`` and ``centroid[2]``, array components the generic
        writer cannot address."""
        text = super().write_elegant()
        offsets = "".join(
            f"\t{name} = {value}\n"
            for name, value in (
                ("centroid[0]", self.centroid_x),
                ("centroid[2]", self.centroid_y),
            )
            if value is not None
        )
        return text.replace("&end\n", offsets + "&end\n") if offsets else text


class ElegantFindApertureCommand(ElegantCommandFile):
    """
    Dynamic-aperture search for an ELEGANT input file; see `Elegant find aperture`_

    .. _Elegant find aperture: https://ops.aps.anl.gov/manuals/elegant_latest/elegantsu40.html
    """

    output: str = "%s.aper"
    """File the aperture boundary is written to"""

    mode: str = "n-line"
    """Search mode; ``n-line`` scans along rays from the origin"""

    xmin: float = -0.01
    """Smallest horizontal amplitude searched"""

    xmax: float = 0.01
    """Largest horizontal amplitude searched"""

    ymin: float = 0.0
    """Smallest vertical amplitude searched"""

    ymax: float = 0.01
    """Largest vertical amplitude searched"""

    nx: int = 21
    """Horizontal grid points"""

    ny: int = 11
    """Vertical grid points"""

    n_lines: int = 11
    """Rays searched in ``n-line`` mode"""

    verbosity: int = 0
    """Chatter level"""

    objectname: str = "find_aperture"
    """Name of object"""

    objecttype: str = "find_aperture"
    """Type of object"""


class ElegantFrequencyMapCommand(ElegantCommandFile):
    """
    Frequency map for an ELEGANT input file; see `Elegant frequency map`_

    .. _Elegant frequency map: https://ops.aps.anl.gov/manuals/elegant_latest/elegantsu41.html
    """

    output: str = "%s.fma"
    """File the map is written to"""

    xmin: float = -0.01
    """Smallest horizontal amplitude scanned"""

    xmax: float = 0.01
    """Largest horizontal amplitude scanned"""

    ymin: float = 0.0
    """Smallest vertical amplitude scanned"""

    ymax: float = 0.01
    """Largest vertical amplitude scanned"""

    delta_min: float = 0.0
    """Smallest momentum deviation scanned"""

    delta_max: float = 0.0
    """Largest momentum deviation scanned"""

    nx: int = 21
    """Horizontal grid points"""

    ny: int = 11
    """Vertical grid points"""

    ndelta: int = 1
    """Momentum grid points"""

    include_changes: int = 1
    """Write the tune change between the run's two halves (the diffusion)"""

    full_grid_output: int = 1
    """Write every grid point, not only the surviving ones"""

    verbosity: int = 0
    """Chatter level"""

    objectname: str = "frequency_map"
    """Name of object"""

    objecttype: str = "frequency_map"
    """Type of object"""


class ElegantMatrixOutputCommand(ElegantCommandFile):
    """
    Matrix output for an ELEGANT input file; see `Elegant matrix output`_

    .. _Elegant matrix output: https://ops.aps.anl.gov/manuals/elegant_latest/elegantsu49.html#x57-560007.40
    """

    full_matrix_only: int = 0
    """A flag indicating that only the matrix of the entire accelerator is to be output."""

    SDDS_output_order: int = 2
    """Matrix output order for the SDDS file"""

    SDDS_output: str = "%s.mat"
    """File to which matrix data is to be written"""

    objectname: str = "matrix_output"
    """Name of object"""

    objecttype: str = "matrix_output"
    """Type of object"""

    @property
    def sdds_output_order(self) -> int:
        return self.SDDS_output_order

    @property
    def sdds_output(self) -> str:
        return self.SDDS_output


class ElegantSddsBeamCommand(ElegantCommandFile):
    """
    SDDS beam input for an ELEGANT input file; see `Elegant sdds beam`_

    .. _Elegant sdds beam: https://ops.aps.anl.gov/manuals/elegant_latest/elegantsu72.html#x80-790007.63
    """

    input: str = ""
    """Input filename for ELEGANT"""

    objectname: str = "sdds_beam"
    """Name of object"""

    objecttype: str = "sdds_beam"
    """Type of object"""

    sample_interval: float | int = 1
    """Use only every n-th particle"""

    reuse_bunch: int = 1
    """Reuse the bunch every step"""

    fiducialization_bunch: int = 0
    """Index of the bunch used for fiducialization"""

    center_arrival_time: int = 0
    """Centre the arrival time"""


class ElegantTrackCommand(ElegantCommandFile):
    """
    Track command for an ELEGANT input file; see `Elegant track`_

    .. _Elegant track: https://ops.aps.anl.gov/manuals/elegant_latest/elegantsu83.html#x91-900007.74
    """
    _DEPRECATED_METHOD_ALIASES = {
        "trackBeam": "track_beam",
    }

    track_beam: bool = True
    """Whether to write the track command"""

    objectname: str = "track"
    """Name of object"""

    objecttype: str = "track"
    """Type of object"""


class SddsFile:
    """Writes column and parameter data to a new SDDS file."""

    def __init__(self):
        self.sdds = sdds.SDDS(0)

    def add_column(self, name, data, **kwargs):
        """add a column of floating point numbers to the file"""
        if not isinstance(name, str):
            raise TypeError("Column names must be string types")
        self.sdds.defineColumn(
            name,
            symbol=kwargs.get("symbol", ""),
            units=kwargs.get("units", ""),
            description=kwargs.get("description", ""),
            formatString="",
            type=self.sdds.SDDS_DOUBLE,
            fieldLength=0,
        )

        if isinstance(data, (tuple, list, np.ndarray)):
            self.sdds.setColumnValueList(name, list(data), page=1)
        else:
            raise TypeError("Column data must be a list, tuple or array-like type")

    def add_parameter(self, name, data, **kwargs):
        """add a parameter of floating point numbers to the file"""
        if not isinstance(name, str):
            raise TypeError("Parameter names must be string types")
        self.sdds.defineParameter(
            name,
            symbol=kwargs.get("symbol", ""),
            units=kwargs.get("units", ""),
            description=kwargs.get("description", ""),
            formatString="",
            type=kwargs.get("type", self.sdds.SDDS_DOUBLE),
            fixedValue="",
        )

        if isinstance(data, (tuple, list, np.ndarray)):
            self.sdds.setParameterValueList(name, list(data))
        else:
            raise TypeError("Parameter data must be a list, tuple or array-like type")

    def save(self, fname):
        """save the sdds data structure to file"""
        if not isinstance(fname, str):
            raise TypeError("SDDS file name must be a string!")
        self.sdds.save(fname)


__getattr__ = deprecated_aliases(
    __name__,
    globals(),
    {
        "SDDS_Types": "SddsTypes",
        "elegantCommandFile": "ElegantCommandFile",
        "elegantLattice": "ElegantLattice",
        "elegant_bunched_beam_command": "ElegantBunchedBeamCommand",
        "elegant_error_elements_command": "ElegantErrorElementsCommand",
        "elegant_find_aperture_command": "ElegantFindApertureCommand",
        "elegant_floor_coordinates_command": "ElegantFloorCoordinatesCommand",
        "elegant_frequency_map_command": "ElegantFrequencyMapCommand",
        "elegant_global_settings_command": "ElegantGlobalSettingsCommand",
        "elegant_matrix_output_command": "ElegantMatrixOutputCommand",
        "elegant_run_control_command": "ElegantRunControlCommand",
        "elegant_run_setup_command": "ElegantRunSetupCommand",
        "elegant_scan_elements_command": "ElegantScanElementsCommand",
        "elegant_sdds_beam_command": "ElegantSddsBeamCommand",
        "elegant_track_command": "ElegantTrackCommand",
        "elegant_twiss_output_command": "ElegantTwissOutputCommand",
        "frameworkCommand": "FrameworkCommand",
        "frameworkLattice": "FrameworkLattice",
        "saveFile": "save_file",
        "sddsFile": "SddsFile",
    },
)
