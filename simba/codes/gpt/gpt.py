"""
SIMBA GPT module: writes GPT input files, runs GPT and converts its output.

The GPT header commands (``GptSetFile``, ``GptTout``, ...) live in
:mod:`laura.translator.converters.codes.gpt`.
"""
from simba._compat import deprecated_aliases

import os
import re
import numpy as np
from warnings import warn
from laura.models.diagnostic import DiagnosticElement

from ...framework_objects import FrameworkLattice
from ...framework_helper_functions import save_file, gpt_environment
from ..executables import CONTAINER_RUNTIMES
from ...modules import beams as rbf
from ...modules.constants import elementary_charge, electron_mass, speed_of_light
from ...modules.units import UnitValue
from ...modules.gdf_beam import GdfBeam
from typing import ClassVar, Dict, Any
from laura.translator.converters.codes.gpt import (
    GptSetFile,
    GptAccuracy,
    GptSpaceCharge,
    GptTout,
    GptCsr1D,
    GptWriteFloorPlan,
)

gpt_defaults = {}


def _without_spaces(path: str) -> str:
    """``mr`` passes gpt's path to cmd unquoted, which stops at "Program Files": on Windows use the 8.3 name."""
    if os.name != "nt" or " " not in path:
        return path
    import ctypes

    buffer = ctypes.create_unicode_buffer(260)
    return buffer.value if ctypes.windll.kernel32.GetShortPathNameW(path, buffer, 260) else path


GPT_V_MIN_MARGIN = 0.99
"""Factor on the slowest particle's speed that closes an aperture's ``dtmaxt`` window: about 1%
of the travel time to the aperture as slack (0.3 ns at 10 m)."""


class GptLattice(FrameworkLattice):
    """A :class:`~simba.framework_objects.FrameworkLattice` written as a GPT input file."""
    _DEPRECATED_METHOD_ALIASES = {
        "Brho": "brho",
        "endScreenObject": "end_screen_object",
        "override_meanBz": "override_mean_bz",
        "postProcess": "post_process",
        "preProcess": "pre_process",
        "writeElements": "write_elements",
    }

    code: str = "gpt"
    """String indicating the lattice object type"""

    supports_csr: ClassVar[bool] = True

    tracks_multiple_species: ClassVar[bool] = True
    """GPT takes each particle's charge and mass from the ``q`` and ``m`` columns of its GDF input."""

    allow_negative_drifts: bool = True
    """Flag to indicate whether negative drifts are allowed"""

    bunch_charge: float | None = None
    """Bunch charge"""

    headers: Dict = {}
    """Headers to be included in the GPT lattice file"""

    ignore_start_screen: Any = None
    """Flag to indicate whether to ignore the first screen in the lattice"""

    screen_step_size: float = 0.1
    """Step size for screen output"""

    time_step_size: float = 5e-10
    """Interval between ``tout`` beam dumps [s]; GPT's own step is adaptive (:attr:`accuracy`)."""

    override_mean_bz: float | int | None = None
    """Set the average particle longitudinal velocity manually"""

    override_tout: float | int | None = None
    """Set the time step output manually"""

    accuracy: int = 6
    """Tracking accuracy"""

    end_screen_object: Any = None
    """Final screen object for dumping particle distributions"""

    brho: UnitValue | None = None
    """Magnetic rigidity"""

    particle_definition: str = None
    """Initial particle definition"""

    dtmin: float | None = None
    """Integration time step size"""

    crest_scan_particles: int = 10
    """Particles kept for :meth:`find_crest`; the crest is single-particle, so a handful will do."""

    auto_phase: bool = True
    """Phase the section's cavities with :func:`~autophase` before each run, as
    ASTRA's ``Auto_Phase`` does; GPT itself tracks at whatever crest it is given."""

    def model_post_init(self, __context):
        super().model_post_init(__context)
        self.particle_definition = self.input_particle_definition
        self.headers["setfile"] = GptSetFile(
            set='"beam"', filename='"' + self.name + '.gdf"'
        )
        self.headers["floorplan"] = GptWriteFloorPlan(
            filename='"' + self.objectname + '_floor.gdf"'
        )

    def write_elements(self) -> str:
        """
        Build the :attr:`headers` and render the section as GPT input.

        Returns
        -------
        str
            GPT input file text
        """
        self.headers["accuracy"] = GptAccuracy(accuracy=self.accuracy)
        space_charge_dict = (self.global_settings.get("charge") or {}) | (self.file_block.get("charge") or {})
        space_charge_dict["space_charge_mode"] = self.space_charge_mode or "False"
        space_charge = self.global_parameters | space_charge_dict
        self.headers["spacecharge"] = GptSpaceCharge(**space_charge)
        if self.particle_definition == "laser" and self.space_charge_mode:
            self.headers["spacecharge"].npart = len(self.global_parameters["beam"].x)
        if (
            self.csr_enable
            and len(self.dipoles) > 0
            and max([abs(d.magnetic.KnL(0)) for d in self.dipoles]) > 0
        ):
            if self.particle_definition == "laser":
                # csr1d cannot handle a bunch that is still being emitted from the cathode
                warn(f"{self.objectname}: GPT starts at the cathode, so csr1d (CSR) is left out")
            else:
                self.headers["csr1d"] = GptCsr1D()
        self.headers["setfile"].particle_definition = self.particle_definition
        self.check_pass_rigidity(self.global_parameters["beam"].brho)
        section = self.deck_section
        section.gpt_headers = self.headers
        text = section.to_gpt(
            startz=self.local_z(self.start_object.physical.start),
            endz=self.local_z(self.end_object.physical.end),
            Brho=self.global_parameters["beam"].brho,
            dtmin=self.dtmin,
            aperture_dtmax=True,
        )
        self.section.gpt_screen_positions = section.gpt_screen_positions
        return self._bunch_timing() + text if "bunch_t_head" in text else text

    def _bunch_timing(self) -> str:
        """
        The GPT variables timing LAURA's ``dtmaxt`` windows around each aperture, which
        hold the time step down while the bunch passes so that GPT does not step over it.

        ``s`` of a particle is that of the start element plus its z from there. Without
        ``t`` in the beam file every particle starts at t = 0, so the window stays open
        to the end. ``bunch_v_min`` is :data:`GPT_V_MIN_MARGIN` of the slowest particle's
        speed.

        Returns
        -------
        str
            ``bunch_t_head``, ``bunch_t_tail`` and ``bunch_v_min`` as GPT assignments
        """
        beam = self.global_parameters["beam"]
        start = self.start_object.physical
        z_ref = self.local_z(start.middle)
        s_ref = z_ref if start.s is None else start.s + {
            "start": 0.5, "middle": 0.0, "end": -0.5
        }[start.s_point] * start.length
        v_min = max(float(np.min(np.asarray(beam.bz))), 1e-6) * speed_of_light * GPT_V_MIN_MARGIN
        if self.particle_definition == "laser":
            t = np.asarray(beam.t)
            s_head = s_tail = s_ref - z_ref  # emitted at z = 0
            t_head, t_tail = float(np.min(t)), float(np.max(t))
        else:
            s = s_ref + np.asarray(beam.z) - z_ref
            s_head, s_tail = float(np.max(s)), float(np.min(s))
            t_head = t_tail = 0.0
        return (
            f"bunch_t_head = {t_head - s_head / speed_of_light};\n"
            f"bunch_t_tail = {t_tail - s_tail / v_min};\n"
            f"bunch_v_min = {v_min};\n"
        )

    def write(self) -> None:
        """Write :meth:`writeElements` to ``<master_subdir>/<objectname>.in``."""
        code_file = (
            self.global_parameters["master_subdir"] + "/" + self.objectname + ".in"
        )
        save_file(code_file, self.write_elements())
        self.files.append(code_file)

    def _cavity_phase_variable(self, name: str, text: str) -> str:
        """
        Find the GPT phase variable of a cavity, by matching ``map1D_TM`` lines to its start z.

        Parameters
        ----------
        name: str
            Cavity name
        text: str
            Generated GPT input file

        Returns
        -------
        str
            e.g. ``phi119357``
        """
        element = self.element_objects[name]
        zpos = self.local_z(element.physical.start)
        pattern = re.compile(
            r'map1D_TM\(\s*"[^"]*"\s*,\s*"[^"]*"\s*,\s*([-\d.eE+]+)\s*,'
            r'[^)]*?,\s*(phi\w+)\s*,'
        )
        matches = [(float(z), var) for z, var in pattern.findall(text)]
        if not matches:
            raise ValueError(f"no map1D_TM cavity found in the GPT input for {name}")
        z, var = min(matches, key=lambda m: abs(m[0] - zpos))
        if abs(z - zpos) > 1e-3:
            raise ValueError(
                f"no GPT cavity within 1 mm of {name} at z = {zpos}; "
                f"closest is {var} at z = {z}"
            )
        return var

    def find_crest(
        self,
        name: str,
        phase_range: tuple = (0.0, 350.0),
        step: float = 10.0,
        refine: bool = True,
    ) -> float:
        """
        Find a cavity's crest phase as the maximum ``avgG`` of a GPT ``mr`` phase scan.

        The converter writes ``phi = crest + 90 - phase``, so a peak at ``phi*`` is ``crest = phi* - 90``.

        Parameters
        ----------
        name: str
            Cavity name
        phase_range: tuple
            ``(from, to)`` of the coarse scan [deg]
        step: float
            Coarse scan step [deg]
        refine: bool
            Rescan one coarse step either side of the peak at a tenth of the step

        Returns
        -------
        float
            Crest phase [deg], also written back onto the element
        """
        self.write()
        subdir = self.global_parameters["master_subdir"]
        base = os.path.join(subdir, self.objectname)
        with open(base + ".in") as f:
            text = f.read()
        var = self._cavity_phase_variable(name, text)

        # The scanned symbol has to be *undefined* in the input file: mr supplies
        # it on the GPT command line, and a local assignment would shadow it.
        scan_text = re.sub(
            rf"^\s*{var}\s*=.*$", f"{var} = crestscan/deg;", text, flags=re.MULTILINE
        )
        if "crestscan" not in scan_text:
            raise ValueError(f"could not substitute the phase assignment for {var}")

        for collective in (r"spacecharge\w*", "wakefield", r"csr\w*", "Wakefield"):
            scan_text = re.sub(
                rf"^\s*{collective}\(.*$", "", scan_text, flags=re.MULTILINE
            )
        scan_text = re.sub(r"^\s*tout\(.*$", "", scan_text, flags=re.MULTILINE)
        scan_text = re.sub(
            r'^(\s*setfile\(.*)$',
            rf'\1\nsetreduce("beam",{self.crest_scan_particles});',
            scan_text, count=1, flags=re.MULTILINE,
        )
        z_eval = self.local_z(self.element_objects[name].physical.end)
        z_start = self.local_z(self.start_object.physical.start)
        scan_text += (
            f'\nscreen("wcs","I",{z_eval});\n'
            f'zminmax("wcs","I",{z_start - 0.01},{z_eval + 1e-3});\n'
        )

        def scan(lo, hi, dx):
            save_file(base + "_crest.in", scan_text)
            save_file(base + "_crest.mr", f"crestscan {lo} {hi} {dx}\n")
            gpt, mr, gdfa = self.gpt_inner(), self.gpt_tool("mr"), self.gpt_tool("gdfa")
            env = gpt_environment(self.global_parameters)
            workdir = os.path.abspath(subdir)
            self.run_command(
                self.executables.build_command(
                    mr + ["-o", self.objectname + "_crest_out.gdf", self.objectname + "_crest.mr"]
                    + gpt + [self.objectname + "_crest.in"],
                    workdir,
                ),
                base + "_crest.log", cwd=subdir, env=env,
            )
            self.run_command(
                self.executables.build_command(
                    gdfa + ["-o", self.objectname + "_crest_avg.gdf", self.objectname + "_crest_out.gdf",
                            "crestscan", "avgG", "numpar"],
                    workdir,
                ),
                base + "_crest_gdfa.log", cwd=subdir, env=env,
            )
            return self._read_crest_scan(base + "_crest_avg.gdf", z_eval)

        rest_energy = electron_mass * speed_of_light**2 / elementary_charge
        gamma_max = float(self.global_parameters["beam"].beam.centroids.mean_gamma.val) + sum(
            abs(float(getattr(c, "field_amplitude", 0.0) or 0.0)) * float(c.physical.length)
            for c in self.cavities  # this line's only: elementObjects holds the whole machine
            if z_start - 1e-6 <= self.local_z(c.physical.start) < z_eval
        ) / rest_energy

        phases, energies = scan(phase_range[0], phase_range[1], step)
        peak = self._crest_peak(phases, energies, gamma_max)
        if refine:
            fine_p, fine_e = scan(peak - step, peak + step, step / 10.0)
            if (fine_e <= gamma_max).any():
                peak = self._crest_peak(fine_p, fine_e, gamma_max)

        element = self.element_objects[name]
        crest = (float(peak) - 90.0) % 360.0
        element.crest = crest
        return crest

    def autophase(
        self,
        names: list | None = None,
        phase_range: tuple = (0.0, 350.0),
        step: float = 10.0,
        refine: bool = True,
    ) -> dict:
        """
        Phase every RF cavity in the section with :meth:`find_crest`, upstream to downstream.

        A slow beam's arrival time depends on upstream energy gain, so each cavity
        is scanned with those before it already on crest.

        Parameters
        ----------
        names: list or None
            Cavities to phase, in any order; None means every accelerating cavity in the section
        phase_range: tuple
            ``(from, to)`` of the coarse scan [deg]
        step: float
            Coarse scan step [deg]
        refine: bool
            Follow each coarse scan with a finer one around the peak

        Returns
        -------
        dict
            ``{name: crest}`` in phasing order
        """
        if names is None:
            z0 = float(self.start_object.physical.start.z)
            z1 = float(self.end_object.physical.end.z)
            names = []
            for e in self.cavities:
                if getattr(e, "crest", None) is None:
                    continue
                if not float(getattr(e, "field_amplitude", 0.0) or 0.0):
                    continue
                z = float(e.physical.start.z)
                if z0 - 1e-6 <= z <= z1 + 1e-6:
                    names.append(e.name)
        ordered = sorted(names, key=lambda n: float(self.element_objects[n].physical.start.z))
        crests = {}
        for name in ordered:
            crests[name] = self.find_crest(
                name, phase_range=phase_range, step=step, refine=refine
            )
        return crests

    @staticmethod
    def _crest_peak(phases: np.ndarray, energies: np.ndarray, gamma_max: float) -> float:
        """Phase of the highest ``avgG`` that is physically reachable (at most ``gamma_max``)."""
        possible = energies <= gamma_max
        if not possible.any():
            raise ValueError(f"every crest-scan point is above the reachable gamma {gamma_max:.4g}")
        return float(phases[possible][np.argmax(energies[possible])])

    @staticmethod
    def _read_crest_scan(filename: str, z_eval: float | None = None) -> tuple:
        """
        Read ``(crestscan, avgG)`` arrays from a ``gdfa`` aggregate file.

        Parameters
        ----------
        filename: str
            ``gdfa`` aggregate file
        z_eval: float or None
            Use the screen at or just beyond this z; None means the furthest downstream
        """
        import easygdf

        data = easygdf.load(filename)
        found = []
        for block in data["blocks"]:
            children = {
                str(np.atleast_1d(c["name"])[0]): np.atleast_1d(c["value"])
                for c in block.get("children", [])
            }
            if "crestscan" in children and "avgG" in children:
                pos = float(np.atleast_1d(block.get("value", np.nan)).ravel()[0])
                npar = children.get("numpar")
                found.append((pos, children["crestscan"], children["avgG"], npar))
        if not found:
            return np.array([]), np.array([])
        if z_eval is None:
            pos, ph, en, npar = max(found, key=lambda f: f[0])
        else:
            downstream = [f for f in found if f[0] >= z_eval - 1e-6]
            pos, ph, en, npar = min(
                downstream or found, key=lambda f: abs(f[0] - z_eval)
            )
        if npar is not None and len(npar) == len(en):
            keep = npar >= np.median(npar)
            if keep.any():
                ph, en = ph[keep], en[keep]
        return ph, en

    def _gpt_split(self) -> tuple[list, int, int]:
        """GPT's command, where gpt is in it, and where gpt's own arguments start less one: after the image, if
        the command runs gpt in a docker container, else after gpt."""
        cmd = self.executables[self.code]
        i = next((k for k, c in enumerate(cmd) if isinstance(c, str)
                  and os.path.basename(c).removesuffix(".exe") == "gpt"), 0)
        image = getattr(self.executables, "settings", {}).get("docker", {}).get("image")
        j = cmd.index(image) if cmd[0] == "docker" and image in cmd else i
        return cmd, i, j

    def gpt_tool(self, name: str) -> list:
        """
        The command for GPT's companion program ``name`` (``gdfa``, ``mr``), next to gpt and run as gpt is: natively,
        or in the container (where the user's GPT is mounted), without gpt's own arguments.
        """
        cmd, i, j = self._gpt_split()
        program = cmd[i]
        base = os.path.basename(program)
        return cmd[:i] + [program[: len(program) - len(base)] + base.replace("gpt", name)] + cmd[i + 1: j + 1]

    def gpt_inner(self) -> list:
        """gpt and its arguments, as a companion program run by :meth:`gpt_tool` sees them (``mr`` runs gpt)."""
        cmd, i, j = self._gpt_split()
        program = cmd[i] if cmd[0] in CONTAINER_RUNTIMES else _without_spaces(cmd[i])
        return [program, *cmd[j + 1:]]

    def pre_process(self) -> None:
        """Convert the input beam to GDF via :meth:`hdf5_to_gdf`."""
        super().pre_process()
        self.headers["setfile"].particle_definition = self.objectname + ".gdf"
        prefix = self.get_prefix()
        self.hdf5_to_gdf(prefix)

    def run(self) -> None:
        """
        Run GPT, then ``gdfa`` for the averaged beam properties (``_emit.gdf``, ``_emitt.gdf``, ``traj.gdf``).

        Needs ``GPTLICENSE`` in :attr:`global_parameters`.

        With :attr:`~auto_phase`, the cavities are phased first and the input file
        rewritten with their crests.
        """
        if not self.global_parameters["GPTLICENSE"]:
            raise RuntimeError("GPT needs a licence: set the GPTLICENSE environment variable")
        if self.auto_phase and self.autophase():
            self.write()
        main_command = (
            self.executables[self.code]
            + ["-o", self.objectname + "_out.gdf"]
            + [self.objectname + ".in"]
        )
        my_env = gpt_environment(self.global_parameters)
        # GPT installs as <root>/bin/gpt with its shared libraries in <root>/lib
        cmd, i, _ = self._gpt_split()  # gpt itself, not a container runtime in front of it
        gpt_lib = os.path.join(os.path.dirname(os.path.dirname(cmd[i])), "lib")
        my_env["LD_LIBRARY_PATH"] = os.pathsep.join(
            filter(None, [my_env.get("LD_LIBRARY_PATH"), gpt_lib])
        )
        post_command = (
            self.gpt_tool("gdfa")
            + ["-o", self.objectname + "_emit.gdf"]
            + [self.objectname + "_out.gdf"]
            + [
                "position",
                "Q",
                "avgx",
                "avgy",
                "avgz",
                "stdx",
                "stdBx",
                "stdy",
                "stdBy",
                "stdz",
                "stdt",
                "nemixrms",
                "nemiyrms",
                "nemizrms",
                "numpar",
                "nemirrms",
                "avgG",
                "avgp",
                "stdG",
                "avgt",
                "avgBx",
                "avgBy",
                "avgBz",
                "CSalphax",
                "CSalphay",
                "CSbetax",
                "CSbetay",
            ]
        )
        post_command_t = (
            self.gpt_tool("gdfa")
            + ["-o", self.objectname + "_emitt.gdf"]
            + [self.objectname + "_out.gdf"]
            + [
                "time",
                "Q",
                "avgx",
                "avgy",
                "avgz",
                "stdx",
                "stdBx",
                "stdy",
                "stdBy",
                "stdz",
                "nemixrms",
                "nemiyrms",
                "nemizrms",
                "numpar",
                "nemirrms",
                "avgG",
                "avgp",
                "stdG",
                "avgBx",
                "avgBy",
                "avgBz",
                "CSalphax",
                "CSalphay",
                "CSbetax",
                "CSbetay",
                "avgfBx",
                "avgfEx",
                "avgfBy",
                "avgfEy",
                "avgfBz",
                "avgfEz",
            ]
        )
        post_command_traj = (
            self.gpt_tool("gdfa")
            + ["-o", self.objectname + "traj.gdf"]
            + [self.objectname + "_out.gdf"]
            + ["time", "Q", "avgx", "avgy", "avgz"]
        )
        with open(
            os.path.abspath(
                self.global_parameters["master_subdir"] + "/" + self.objectname + ".bat"
            ),
            "w",
        ) as batfile:
            for command in [
                main_command,
                post_command,
                post_command_t,
                post_command_traj,
            ]:
                output = '"' + command[0] + '" '
                for c in command[1:]:
                    output += c + " "
                output += "\n"
                batfile.write(output)
        subdir = self.global_parameters["master_subdir"]
        log = os.path.abspath(f"{subdir}/{self.objectname}")
        workdir = os.path.abspath(subdir)
        self.run_command(self.executables.build_command(main_command, workdir), log + ".log", cwd=subdir, env=my_env)
        for command in (post_command, post_command_t, post_command_traj):
            self.run_command(self.executables.build_command(command, workdir), log + "_gdfa.log", cwd=subdir)

    def post_process(self) -> None:
        """Write the beam at each screen and the end from the GPT output, via :meth:`gdf_to_hdf5`."""
        super().post_process()
        cathode = self.particle_definition == "laser"
        svals = self.get_s_values(as_dict=True)
        gdfbeam = rbf.gdf.read_gdf_beam_file_object(
            f'{self.global_parameters["master_subdir"]}/{self.objectname}_out.gdf'
        )
        outputs = [
            (e, svals[e.name]) for e in self.screens_and_markers_and_bpms
            if e.name != self.end_name and self.writes_output(e.name)
        ] + [(self.end_object, svals[self.end_name])]
        self.convert_outputs(
            lambda output: self.gdf_to_hdf5(
                gptbeamfilename=self.objectname + "_out.gdf",
                screen=output[0],
                cathode=cathode,
                gdf=gdfbeam,
                t0=self.headers["setfile"].time,
                sval=output[1] - output[0].physical.length / 2 + self.entrance_s,
            ),
            outputs,
        )
        if self.global_parameters["delete_tracking_files"]:
            os.remove(
                os.path.join(
                    self.global_parameters["master_subdir"], self.objectname + "_out.gdf"
                )
            )

    def hdf5_to_gdf(self, prefix: str="") -> None:
        """
        Load the input beam, write it as GDF and set the ``setfile``/``tout`` :attr:`headers`.

        Parameters
        ----------
        prefix: str
            HDF5 file prefix
        """
        self.load_input_beam(prefix, self.particle_definition)
        if self.particle_definition == "laser":
            self.global_parameters["beam"].z = UnitValue(0 * self.global_parameters["beam"].t, units="m")
        self.headers["setfile"].time = np.mean(self.global_parameters["beam"].t)
        if self.override_mean_bz is not None and isinstance(
            self.override_mean_bz, (int, float)
        ):
            mean_bz = self.override_mean_bz
        else:
            mean_bz = np.mean(self.global_parameters["beam"].bz)
            if mean_bz < 0.5:
                mean_bz = 0.75

        if self.override_tout is not None and isinstance(
            self.override_tout, (int, float)
        ):
            self.headers["tout"] = GptTout(
                starttime=0, endpos=self.override_tout, step=str(self.time_step_size)
            )
        else:
            endpos = (
                    self.find_s(self.end_object.name)[0][1]
                    - self.find_s(self.start_object.name)[0][1]
            )
            self.headers["tout"] = GptTout(
                starttime=0,
                endpos=endpos / mean_bz / speed_of_light,
                step=str(self.time_step_size),
            )
        self.global_parameters["beam"].beam.rematch_x_plane(
            **self.initial_twiss["horizontal"]
        )
        self.global_parameters["beam"].beam.rematch_y_plane(
            **self.initial_twiss["vertical"]
        )
        gdfbeamfilename = self.objectname + ".gdf"
        cathode = self.particle_definition == "laser"
        rbf.gdf.write_gdf_beam_file(
            self.global_parameters["beam"],
            self.global_parameters["master_subdir"] + "/" + gdfbeamfilename,
            normalise_x=float(self.to_local(self.start_object.physical.middle)[0]),
            cathode=cathode,
        )
        self.brho = self.global_parameters["beam"].brho
        self.files.append(self.global_parameters["master_subdir"] + "/" + gdfbeamfilename)

    def gdf_to_hdf5(
            self,
            screen: DiagnosticElement,
            gptbeamfilename: str,
            cathode: bool = False,
            gdf: GdfBeam | None = None,
            t0: float = 0.0,
            sval: float = 0.0,
    ) -> None:
        """
        Read the beam at a screen from GPT output and write it as openPMD.

        Parameters
        ----------
        screen: laura.models.diagnostic.DiagnosticElement
        gptbeamfilename: str
            GPT output file, relative to `master_subdir`
        cathode: bool
            Unused
        gdf: gdf_beam or None
            Already-loaded GDF file, to avoid re-reading it
        t0: float
            Time offset added to the beam [s]
        sval: float
            s of the screen [m]
        """
        beam = rbf.Beam()
        positions = getattr(self.section, "gpt_screen_positions", {})
        try:
            rbf.gdf.read_gdf_beam_file(
                beam,
                os.path.join(self.global_parameters["master_subdir"], gptbeamfilename),
                position=positions.get(screen.name, self.local_z(screen.physical.middle)),
                gdfbeam=gdf,
            )
        except ValueError as exc:
            warn(f"GPT screen {screen.name} not converted: {exc}")
            return
        beam._beam.t = UnitValue(beam._beam.t.val + t0, units="s")
        beam._beam.s = UnitValue(sval, units="m")
        # GDF holds no species name; the tracked one is the primary (the per-particle
        # q and m say what each particle is, so a mixed beam is split on writing)
        beam.species = self.global_parameters["beam"].species
        hdf5_filename = self.output_basename(screen.name) + ".openpmd.hdf5"
        rbf.openpmd.write_openpmd_beam_file(
            beam,
            self.global_parameters["master_subdir"] + "/" + hdf5_filename,
        )


__getattr__ = deprecated_aliases(
    __name__,
    globals(),
    {
        "frameworkLattice": "FrameworkLattice",
        "gdf_beam": "GdfBeam",
        "gptLattice": "GptLattice",
        "saveFile": "save_file",
    },
)
