"""
Genesis 1.3 v4 backend: the lattice, and one class per ``&command`` of the input file.

SASE and HGHG are supported (EEHG is not). For HGHG, put the seed laser on the first
undulator (the modulator), give the lattice a :attr:`~genesisLattice.split_element` and
a chicane after the modulator; one input file tracks the modulator at the laser
wavelength, then ``&alter_setup`` switches to the harmonic resonant with the first
undulator after the split. See the `Genesis manual`_.

.. _Genesis manual: https://github.com/svenreiche/Genesis-1.3-Version4/tree/master/manual
"""
from simba._compat import deprecated_aliases

import os
from copy import deepcopy
import numpy as np
import subprocess
from warnings import warn
from scipy.constants import speed_of_light
from random import randint

from pydantic import (
    Field,
    field_validator,
)

try:
    import sdds
except Exception:
    print("No SDDS available!")
from ...framework_objects import (
    FrameworkLattice,
    FrameworkCommand,
)
from ...framework_helper_functions import save_file
from ...modules import beams as rbf
from typing import Dict, List, Literal, ClassVar
import h5py
from laura.translator.utils.fields import FieldMap

command_files_order = [
    "setup",
    "time",
    "lattice",
    "profile_file",
    "profile_const",
    "profile_polynom",
    "profile_gauss",
    "field",
    "importdistribution",
    "importbeam",
    "importfield",
    "beam",
    "track_first",
    "alter_setup",
    "alter_beam",
    "alter_field",
    "field_2",
    "sort",
    "track",
    "write",
    "end",
]

beam_profile_properties = [
    "betax",
    "betay",
    "alphax",
    "alphay",
    "gamma",
    "delgam",
    "current",
    "ex",
    "ey"
]

class GenesisLattice(FrameworkLattice):
    """
    A line written as Genesis lattice (``.lat``) and input (``.in``) files.
    """
    _DEPRECATED_METHOD_ALIASES = {
        "commandFiles": "command_files",
        "commandFilesOrder": "command_files_order",
        "postProcess": "post_process",
        "preProcess": "pre_process",
        "trackBeam": "track_beam",
        "writeElements": "write_elements",
    }

    code: str = "genesis"
    """The lattice object type."""

    allow_negative_drifts: bool = False
    """Whether negative drifts are allowed."""

    particle_definition: str | None = None
    """Name of the initial particle distribution."""

    bunch_charge: float | None = None
    """Bunch charge [C]"""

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
    """:class:`genesisCommandFile` objects (or lists of them) for the input file, by key."""

    command_files_order: List = []
    """Unused; the order is the module's ``command_files_order``."""

    element_name_converted: Dict = {}
    """Unused."""

    fundamental_wavelength: float = None
    """Fundamental wavelength [m]; by default from the beam energy and first undulator."""

    shot_noise: bool = True
    """Include shot noise in the calculation"""

    npart: int = None
    """Number of macro particles per slice; if not provided, calculate from the beam"""

    nbins: int = 16
    """Number of macro particles to be grouped into beamlets"""

    seed: int = Field(default_factory=lambda: randint(1, 10000000))
    """Random number seed"""

    match_location: float = None
    """``zmatch`` [m] for :class:`genesis_lattice_command`; unset means no matching."""

    field_power: float = 1e3
    """Initial power [W] for :class:`genesis_field_command`; see :meth:`get_field_power`."""

    dgrid: float = 1e-3
    """Grid extent [m] for :class:`genesis_field_command`"""

    ngrid: int = 251
    """Number of grid points for :class:`genesis_field_command`"""

    waist_size: float = 1e-5
    """Waist size [m] for :class:`genesis_field_command`; see :meth:`get_waist_size`."""

    beam_type: Literal["beam", "profile", "distribution"] = "beam"
    """How the beam is loaded: ``beam`` uses ``&beam`` with average values,
    ``profile`` uses ``&beam`` with profiles, ``distribution`` uses ``&importdistribution``."""

    beam_slices: int = 128
    """Number of slices for ``profile``, and that a steady-state output beam is
    replicated over for the next code."""

    slicewidth: float = 0.01
    """Fraction of the distribution length used for each slice with ``distribution``;
    see :class:`genesis_importdistribution_command`."""

    sample: int = 1
    """Simulate only every `sample`-th wavelength when time-dependent; a long bunch
    usually needs this above 1."""

    time_window: float = 99.8
    """Percentile range of the bunch the simulation window covers; see :meth:`beam_length`."""

    slippage_window: bool = True
    """For a time-dependent run from an imported distribution, extend the window
    ahead of the bunch by the radiation's slippage through the undulators
    so the radiation stays in the window to the end of
    the line instead of leaving it once it has slipped past the bunch head."""

    steady_state: bool = True
    """Run steady-state; if False, run time-dependent over :meth:`beam_length`."""

    one4one: bool = False
    """Run one-for-one; if False, use :attr:`npart` and :attr:`nbins`."""

    chicanes: str | list = None
    """Names of the chicanes, each a ``chicane`` group in the configuration file."""

    split_element: str = None
    """Element at which to split the lattice for harmonic conversion (one split only)."""

    track_settings: Dict = {}
    """Extra :class:`genesis_track_command` keys, for every ``&track``, e.g.
    ``{"fft_fieldsolver": True}``."""

    lattice_settings: Dict = {}
    """Extra :class:`genesis_lattice_command` keys, e.g. undulator field errors
    ``{"fielderror": 1e-3, "seed": 7}`` (no ``element``: errors apply to every undulator)."""

    alter_field: Dict = {}
    """:class:`genesis_alter_field_command` keys; if set, ``&alter_field`` runs before
    the (second) ``&track``."""

    electrons_only: ClassVar[bool] = True
    """FELs are electrons only."""

    supports_laser_modulation: ClassVar[bool] = True
    """A laser on the first undulator is the seed field (HGHG modulator)."""

    supports_laser_time_profile: ClassVar[bool] = True


    def model_post_init(self, __context):
        super().model_post_init(__context)
        # the settings key trackBeam sets the field track_beam
        fields = {f: f for f in type(self).model_fields} | {"trackBeam": "track_beam"}
        for f, attr in fields.items():
            if "fel" in self.file_block:
                if f in self.file_block["fel"]:
                    setattr(self, attr, self.file_block["fel"][f])
            elif f in self.file_block:
                setattr(self, attr, self.file_block[f])
        self.particle_definition = self.input_particle_definition

    def write_elements(self) -> str:
        """
        Genesis lattice string for this section, with chicanes from :attr:`chicanes`.

        Returns
        -------
        str
            The Genesis lattice
        """
        chicane_dict = {}
        if self.chicanes is not None:
            if isinstance(self.chicanes, str):
                self.chicanes = [self.chicanes]
            for chicane in self.chicanes:
                if chicane in self.group_objects:
                    chicane_dict.update(
                        {
                            chicane: {
                                "start": self.group_objects[chicane].element_objects[0].name,
                                "end": self.group_objects[chicane].element_objects[-1].name,
                                "r56": self.group_objects[chicane].r56,
                                "dipole_length": self.group_objects[chicane].element_objects[0].magnetic.length,
                                "drift_length": self.group_objects[chicane].element_objects[1].physical.start.z -
                                                self.group_objects[chicane].element_objects[0].physical.end.z,
                                "length": self.group_objects[chicane].element_objects[-1].physical.end.z -
                                          self.group_objects[chicane].element_objects[0].physical.start.z,
                            },
                        },
                    )
        return self.section.to_genesis(split_element=self.split_element, chicanes=chicane_dict)

    def write(self) -> None:
        """
        Write the ``.lat`` and ``.in`` files to `master_subdir`; run :meth:`preProcess` first.
        """
        lattice_file = (
            self.global_parameters["master_subdir"] + "/" + self.objectname + ".lat"
        )
        save_file(lattice_file, self.write_elements())
        self.files.append(lattice_file)
        command_file = (
            self.global_parameters["master_subdir"] + "/" + self.objectname + ".in"
        )
        save_file(command_file, "", "w")
        if len(command_files_order) > 0:
            for cfileid in command_files_order:
                if cfileid in self.command_files:
                    cfile = self.command_files[cfileid]
                    if isinstance(cfile, GenesisCommandFile):
                        save_file(command_file, cfile.write_genesis(), "a")
                    elif isinstance(cfile, list):
                        for cf in cfile:
                            save_file(command_file, cf.write_genesis(), "a")
            self.files.append(command_file)
        else:
            warn("commandFiles length is zero; run preProcess first")

    def pre_process(self) -> None:
        """
        Load the input beam and build the command files.
        """
        super().pre_process()
        prefix = self.get_prefix()
        self.load_input_beam(prefix, self.particle_definition)
        if not self.npart:
            beamlen = len(self.global_parameters["beam"].x.val)
            self.npart = beamlen
            warn(f"npart not provided; setting npart to {self.npart}")
        self.hdf5_to_genesis()
        self.write_setup_file()
        if not self.steady_state:
            self.write_time()
        lattice = dict(self.lattice_settings)
        if self.match_location:
            lattice["zmatch"] = self.match_location
        if lattice:
            self.command_files["lattice"] = GenesisLatticeCommand(**lattice)
        self.command_files["field"] = GenesisFieldCommand(
            power=self.get_field_power(),
            ngrid=self.ngrid,
            dgrid=self.dgrid,
            waist_size=self.get_waist_size(),
            waist_pos=self.wigglers[0].physical.middle.z - self.start_object.physical.start.z
        )
        self.command_files["track"] = GenesisTrackCommand(**self.track_settings)
        if self.alter_field:
            self.command_files["alter_field"] = GenesisAlterFieldCommand(**self.alter_field)
        if isinstance(self.split_element, str):
            first_wiggler = None
            after_split = False
            for elem in self.elements.values():
                if elem.name == self.split_element:
                    after_split = True
                elif after_split and elem.hardware_type.lower() == "wiggler":
                    first_wiggler = elem
                    break
            if first_wiggler is None:
                raise ValueError(f"No undulator found after split_element {self.split_element}")
            gamma0 = self.global_parameters["beam"].beam.centroids.mean_gamma.val
            lambda0_from_und = first_wiggler.period / (2 * gamma0 ** 2) * (1 + first_wiggler.normalized_strength ** 2)
            harmonic_number = int(round(self.fundamental_wavelength / lambda0_from_und))
            self.command_files["track_first"] = GenesisTrackCommand(**self.track_settings)
            self.command_files["alter_setup"] = GenesisAlterSetupCommand(
                beamline=f"{self.objectname}_SPLIT_2",
                delz=first_wiggler.period,
                harmonic=harmonic_number,
            )
            self.command_files["field_2"] = GenesisFieldCommand(
                power=0,
                ngrid=self.ngrid,
                dgrid=self.dgrid,
                accumulate=True,
            )
        self.command_files["write"] = GenesisWriteCommand(
            field=f"{self.end}_FIELD",
            beam=f"{self.end}_BEAM",
        )

    def post_process(self) -> None:
        """
        Write the final beam to openPMD, rename monitor outputs, shift output ``z`` to
        lattice coordinates and clear :attr:`commandFiles`.
        """
        super().post_process()
        beam = rbf.Beam()
        rootname = f"{self.global_parameters['master_subdir']}/{self.end}"
        genesisbeamfilename = f"{rootname}_BEAM.par.h5"
        expand = {}
        if self.steady_state:
            expand = {
                "steady_state": True,
                "bunch_length": self.beam_length(),
                "n_slices": self.beam_slices,
            }
        rbf.genesis.read_genesis_beam_file(beam, genesisbeamfilename, **expand)
        hdf5_filename = (
            f"{self.global_parameters['master_subdir']}/"
            f"{self.output_basename(self.end)}.openpmd.hdf5"
        )
        rbf.openpmd.write_openpmd_beam_file(
            beam,
            hdf5_filename,
            pos=[0.0, 0.0, self.end_object.physical.start.z],
        )
        self.command_files = {}
        outfields = sorted(
            [
                e for e in os.listdir(self.global_parameters["master_subdir"]) if ".fld.h5" in e and self.end not in e
            ]
        )
        outbeams = sorted(
            [
                e for e in os.listdir(self.global_parameters["master_subdir"]) if ".par.h5" in e and self.end not in e
            ]
        )
        subd = self.global_parameters["master_subdir"]
        for outf, photon in zip(outfields, self.get_element_type("photon_monitor")):
            os.rename(f"{subd}/{outf}", f"{subd}/{photon.name}.fld.h5")
        for outb, scr in zip(outbeams, self.get_element_type("screen")):
            os.rename(f"{subd}/{outb}", f"{subd}/{scr.name}.par.h5")
        with h5py.File(f"{self.global_parameters['master_subdir']}/{self.objectname}.out.h5", "r+") as f:
            dset = f["/Lattice/z"]
            dset[:] = dset[:] + self.start_object.physical.start.z
        try:
            with h5py.File(f"{self.global_parameters['master_subdir']}/{self.objectname}.Run2.out.h5", "r+") as f:
                dset = f["/Lattice/z"]
                dset[:] = dset[:] + self.element_objects[self.split_element].physical.start.z
        except FileNotFoundError:
            pass

    def write_setup_file(self) -> None:
        gamma0 = self.global_parameters["beam"].beam.centroids.mean_gamma.val
        first_wiggler = self.wigglers[0]
        if not self.fundamental_wavelength and first_wiggler.laser and first_wiggler.laser.wavelength:
            self.fundamental_wavelength = first_wiggler.laser.wavelength  # the seed sets lambda0
        if not self.fundamental_wavelength:
            self.fundamental_wavelength = first_wiggler.period / (2 * gamma0**2)
            self.fundamental_wavelength *= (1 + first_wiggler.normalized_strength**2)
        else:
            lambda0_from_und = first_wiggler.period / (2 * gamma0**2) * (1 + first_wiggler.normalized_strength**2)
            if not np.isclose([self.fundamental_wavelength], [lambda0_from_und]):
                warn("First undulator strength is not close to fundamental_wavelength")
        delz = first_wiggler.period
        if isinstance(self.split_element, str):
            if self.split_element in self.elements:
                beamline = f"{self.objectname}_SPLIT_1"
            else:
                raise ValueError(f"split_element {self.split_element} not found in elements")
        else:
            beamline = self.objectname
        self.command_files["setup"] = GenesisSetupCommand(
            rootname=self.objectname,
            lattice=self.objectname + ".lat",
            beamline=beamline,
            one4one=self.one4one,
            lambda0=self.fundamental_wavelength,
            gamma0=gamma0,
            delz=delz,
            shotnoise=self.shot_noise,
            nbins=self.nbins,
            npart=self.npart,
            seed=self.seed,
        )

    def beam_length(self) -> float:
        """Length [m] of the input bunch over the :attr:`time_window` percentile range.

        Percentiles stop a few far-tail particles (e.g. after an arc) setting the
        window, which the slice count and run time scale with.
        """
        t = np.asarray(self.global_parameters["beam"].t)
        edges = [50 - self.time_window / 2, 50 + self.time_window / 2]
        return float(np.ptp(np.percentile(t, edges))) * speed_of_light

    @property
    def _windows_slippage(self) -> bool:
        """Whether this run sets its own window covering the slippage; see
        :attr:`slippage_window`."""
        return self.slippage_window and not self.steady_state and self.beam_type == "distribution"

    def slippage_length(self) -> float:
        """Slippage [m] of the radiation over the electrons through this line's
        undulators: one ``lambda0`` per period."""
        periods = sum(
            int(w.magnetic.num_periods or round(w.magnetic.length / w.magnetic.period))
            for w in self.wigglers
            if w.magnetic.period
        )
        return periods * float(self.fundamental_wavelength or 0.0)

    def write_time(self) -> None:
        slen = self.beam_length()
        if self._windows_slippage:
            t = np.asarray(self.global_parameters["beam"].t)
            slen = float(np.ptp(t)) * speed_of_light + self.slippage_length()
        self.command_files["time"] = GenesisTimeCommand(
            s0=0.0,
            slen=slen,
            time=True,
            sample=self.sample,
        )

    def hdf5_to_genesis(self) -> None:
        """
        Set up the beam command(s) for :attr:`beam_type`, writing a Genesis beam file if needed.
        """
        hdf5outname = f'{self.global_parameters["master_subdir"]}/{self.start}.hdf5'
        genesisbeamfilename = hdf5outname.replace("hdf5", "genesis.hdf5")
        if self.beam_type == "profile":
            rbf.genesis.write_genesis_beam_file(
                self.global_parameters["beam"],
                genesisbeamfilename,
                n_slice = int(self.beam_slices),
            )
            props = {}
            self.command_files["profile_file"] = []
            for b in beam_profile_properties:
                self.command_files["profile_file"].append(
                    GenesisProfileFileCommand(
                        label=f"{b}_profile",
                        xdata=f"{self.start}.genesis.hdf5/s",
                        ydata=f"{self.start}.genesis.hdf5/{b}",
                    )
                )
                props.update({b: f"@{b}_profile"})
            self.command_files["beam"] = GenesisBeamCommand(**props)
            self.files.append(f"{self.global_parameters['master_subdir']}/{self.start}.genesis.hdf5")
        elif self.beam_type == "beam":
            beam_properties = self.get_average_beam_properties()
            self.command_files["beam"] = GenesisBeamCommand(**beam_properties)
        elif self.beam_type == "distribution":
            if self.steady_state:
                raise ValueError("beam_type 'distribution' needs steady_state = False")
            rbf.genesis.write_genesis_beam_distribution(
                self.global_parameters["beam"],
                genesisbeamfilename,
                pos=[0.0, 0.0, -self.start_object.physical.start.z],   # longitudinal only, as on output
            )
            self.command_files["importdistribution"] = GenesisImportdistributionCommand(
                file=f"{self.start}.genesis.hdf5",
                charge=abs(float(self.global_parameters["beam"].total_charge)),
                slicewidth=self.slicewidth,
                gamma0=float(self.global_parameters["beam"].beam.centroids.mean_gamma.val),
                settimewindow=not self._windows_slippage,
            )
            self.files.append(genesisbeamfilename)
        else:
            raise ValueError(f"beam_type {self.beam_type} not understood")

    def get_average_beam_properties(self) -> Dict:
        beam = deepcopy(self.global_parameters["beam"])
        if isinstance(float(beam.E0_eV.val), float):
            E0_eV = float(beam.E0_eV.val)
        else:
            E0_eV = float(beam.E0_eV.val[0])
        slmom = beam.slice.slice_momentum_spread.val
        lenslmom = len(slmom)
        delgam = float(np.mean(slmom[int(lenslmom/2 - 3): int(lenslmom/2 + 3)])) / E0_eV
        return {
            "betax": float(beam.twiss.beta_x.val),
            "betay": float(beam.twiss.beta_y.val),
            "alphax": float(beam.twiss.alpha_x.val),
            "alphay": float(beam.twiss.alpha_y.val),
            "gamma": float(beam.centroids.mean_gamma.val),
            "delgam": delgam,
            "current": float(beam.slice.peak_current.val),
            "ex": float(beam.emittance.normalized_horizontal_emittance.val),
            "ey": float(beam.emittance.normalized_vertical_emittance.val),
        }

    def bunch_centre_s(self) -> float:
        """Genesis ``s`` [m] of the bunch centroid; Genesis puts the head at larger ``s``."""
        if self.beam_type == "beam":
            return self.command_files["time"].slen / 2  # uniform current over the window
        with h5py.File(f'{self.global_parameters["master_subdir"]}/{self.start}.genesis.hdf5', "r") as f:
            if self.beam_type == "profile":
                return float(np.average(f["s"][()], weights=f["current"][()]))
            t = f["t"][()]
        return float(speed_of_light * (t.max() - t.mean()))  # &importdistribution: s = c*(t_max - t)

    def get_field_power(self) -> float | str:
        """
        Initial field power: the seed laser on the first undulator, else :attr:`field_power`.

        The laser's ``initial_position`` is measured from the bunch centroid, positive
        towards the head. Steady-state runs take its power at the centroid; time-dependent
        runs get a ``&profile_gauss``, or a ``&profile_file`` from its time profile.

        Returns
        -------
        float | str
            The power [W], or the ``@<name>_laser_profile`` label
        """
        first_wiggler = self.wigglers[0]
        others = [w.name for w in self.wigglers[1:] if w.laser is not None and w.laser.peak_power]
        if others:
            warn(f"Genesis seeds only from the first undulator; the lasers on {others} are ignored")
        laser = first_wiggler.laser
        if laser is None or not laser.peak_power:
            return self.field_power
        label = first_wiggler.name + "_laser_profile"
        profile = laser.field_definition
        if isinstance(profile, FieldMap):
            s = laser.initial_position - speed_of_light * np.asarray(profile.t.value.val)
            power = laser.peak_power * np.asarray(profile.Ex.value.val) ** 2
            order = np.argsort(s)
            s, power = s[order], power[order]
            if self.steady_state:
                return float(np.interp(0.0, s, power, left=0.0, right=0.0))
            pad = 1e-6 * np.ptp(s)  # Genesis holds the end values outside the table
            s = np.concatenate([[s[0] - pad], s, [s[-1] + pad]]) + self.bunch_centre_s()
            power = np.concatenate([[0.0], power, [0.0]])
            filename = f"{label}.h5"
            with h5py.File(f'{self.global_parameters["master_subdir"]}/{filename}', "w") as f:
                f["s"], f["power"] = s, power
            self.files.append(f'{self.global_parameters["master_subdir"]}/{filename}')
            self.command_files["profile_file"] = self.command_files.get("profile_file", []) + [
                GenesisProfileFileCommand(label=label, xdata=f"{filename}/s", ydata=f"{filename}/power")
            ]
            return f"@{label}"
        sig = laser.pulse_duration_fwhm / (2 * np.sqrt(2 * np.log(2))) * speed_of_light
        if self.steady_state:
            return float(laser.peak_power * np.exp(-(laser.initial_position**2) / (2 * sig**2)))
        self.command_files["profile_gauss"] = GenesisProfileGaussCommand(
            label=label,
            c0=laser.peak_power,
            s0=self.bunch_centre_s() + laser.initial_position,
            sig=sig,
        )
        return f"@{label}"

    def get_waist_size(self) -> float:
        """
        Waist size [m] of the first undulator's laser, else :attr:`waist_size`.
        """
        first_wiggler = self.wigglers[0]
        if first_wiggler.laser:
            return first_wiggler.laser.waist
        else:
            return self.waist_size

    def run(self) -> None:
        """
        Run Genesis in `master_subdir`, logging to ``<name>.log``; uses :meth:`run_remote`
        if :attr:`remote_setup` is set.
        """
        if self.remote_setup:
            self.run_remote()
        else:
            command = self.executables[self.code] + [self.name + ".in"]
            workdir = os.path.abspath(self.global_parameters["master_subdir"])
            command = self.executables.build_command(command, workdir)
            with open(
                os.path.relpath(
                    self.global_parameters["master_subdir"] + "/" + self.name + ".log",
                    ".",
                ),
                "w",
            ) as f:
                subprocess.call(
                    command, stdout=f, cwd=self.global_parameters["master_subdir"]
                )

class GenesisCommandFile(FrameworkCommand):
    """
    Base class for Genesis input-file namelists.
    """

class GenesisSetupCommand(GenesisCommandFile):
    """
    ``&setup`` namelist.
    """

    objectname: str = "setup"
    """Name of the namelist object."""

    objecttype: str = "setup"
    """Type of the namelist object."""

    rootname: str
    """Prefix for all output files unless overridden by ``&write``."""

    lattice: str
    """Lattice filename, relative to the input file."""

    beamline: str
    """Beamline name, defined in the lattice file."""

    gamma0: float
    """Reference energy in units of the electron rest mass."""

    lambda0: float
    """Reference wavelength [m]; also sets the sample spacing in time-dependent runs."""

    delz: float
    """Preferred integration step [m]."""

    seed: int = Field(default_factory=lambda: randint(1, 10000000))
    """Random seed for shot noise and lattice errors."""

    npart: int
    """Macroparticles per slice; must be a multiple of :attr:`nbins`. Ignored if :attr:`one4one`."""

    nbins: int
    """Macroparticles per beamlet for shot noise. Ignored if :attr:`one4one`."""

    one4one: bool = False
    """Resolve every electron; needed for sorting/slicing but can use a lot of memory."""

    shotnoise: bool = True
    """Add shot noise per slice; best off for steady-state or scans."""

    beam_global_stat: bool = False
    """Write whole-bunch beam statistics to ``Beam/Global``."""

    field_global_stat: bool = False
    """Write whole-pulse field statistics, as :attr:`beam_global_stat`."""

    exclude_spatial_output: bool = False
    """Omit transverse position/size datasets from the output."""

    exclude_fft_output: bool = False
    """Omit field divergence/pointing (skips the FFT)."""

    exclude_intensity_output: bool = False
    """Omit near/far-field intensity and phase; spectra then cannot be computed."""

    exclude_energy_output: bool = False
    """Omit mean energy and energy spread datasets."""

    exclude_aux_output: bool = False
    """Omit auxiliary datasets (currently the long-range longitudinal field)."""

    exclude_current_output: bool = True
    """Write the current profile only once; set False when it can change
    (one-for-one with sorting, e.g. ESASE/HGHG)."""

    exclude_field_dump: bool = False
    """Skip the field dump to ``.fld.h5``."""

class GenesisAlterSetupCommand(GenesisCommandFile):
    """
    ``&alter_setup`` namelist.
    """

    objectname: str = "alter_setup"
    """Name of the namelist object."""

    objecttype: str = "alter_setup"
    """Type of the namelist object."""

    rootname: str | None = None
    """New output-file prefix; see :class:`genesis_write_command`."""

    beamline: str
    """Beamline to switch to, defined in the lattice file."""

    delz: float
    """Preferred integration step [m]; Genesis may adjust it."""

    harmonic: int = 1
    """Up-convert to this harmonic: scales wavelength, sample rate and phases, and
    keeps only the matching harmonic field as the new fundamental."""

    subharmonic: int = 1
    """Down-convert by this factor; the fundamental becomes a harmonic, so a new
    fundamental field must be defined before tracking."""

    resample: bool = False
    """With :attr:`~genesis_setup_command.one4one`, resample slices to the new
    wavelength on (sub)harmonic conversion."""

    disable: bool = False
    """Disable non-matching radiation harmonic."""


class GenesisLatticeCommand(GenesisCommandFile):
    """
    ``&lattice`` namelist.
    """

    objectname: str = "lattice"
    """Name of the namelist object."""

    objecttype: str = "lattice"
    """Type of the namelist object."""

    zmatch: float = 0.0
    """If non-zero, position [m] at which to compute periodic matched optics, used as
    the default for the following beam."""

    element: str = ""
    """Element type to alter (first 4 letters suffice; MARKER unsupported)."""

    field: str = ""
    """Element attribute to alter, as named in the lattice file."""

    value: float | str = 0.0
    """New value, or a sequence reference."""

    instance: int = 0
    """Which occurrence to alter; 0 means all."""

    add: bool = True
    """Add to the existing value rather than overwrite it."""

    fielderror: float | None = None
    """Relative rms error of the undulator field (4.6.13)."""

    orbiterror: bool | None = None
    """Kick the orbit to follow the field errors; planar (x) kicks only (4.6.13)."""

    seed: int | None = None
    """Random seed for :attr:`fielderror` (4.6.13)."""


class GenesisTimeCommand(GenesisCommandFile):
    """
    ``&time`` namelist; its presence makes the run time-dependent.
    """

    objectname: str = "time"
    """Name of the namelist object."""

    objecttype: str = "time"
    """Type of the namelist object."""

    s0: float = 0.0
    """Start of the time window [m]."""

    slen: float = 0.0
    """Length of the time window [m]; may be enlarged to fit the MPI size."""

    sample: int = 1
    """Sample rate in units of ``lambda0``; slices = slen / lambda0 / sample."""

    time: bool = True
    """Time-dependent run; False gives a scan (no slippage)."""


class GenesisProfileConstCommand(GenesisCommandFile):
    """
    ``&profile_const`` namelist.
    """

    objectname: str = "profile_const"
    """Name of the namelist object."""

    objecttype: str = "profile_const"
    """Type of the namelist object."""

    label: str
    """Profile name, referenced as ``@label``."""

    c0: float
    """Constant value."""


class GenesisProfileGaussCommand(GenesisCommandFile):
    """
    ``&profile_gauss`` namelist.
    """

    objectname: str = "profile_gauss"
    """Name of the namelist object."""

    objecttype: str = "profile_gauss"
    """Type of the namelist object."""

    label: str
    """Profile name, referenced as ``@label``."""

    c0: float
    """Peak value."""

    s0: float
    """Centre of the Gaussian [m]."""

    sig: float
    """RMS width of the Gaussian [m]."""

class GenesisProfileStepCommand(GenesisCommandFile):
    """
    ``&profile_step`` namelist.
    """

    objectname: str = "profile_step"
    """Name of the namelist object."""

    objecttype: str = "profile_step"
    """Type of the namelist object."""

    label: str
    """Profile name, referenced as ``@label``."""

    c0: float
    """Value inside the step."""

    s_start: float
    """Start of the step [m]."""

    s_end: float
    """End of the step [m]."""

class GenesisProfilePolynomCommand(GenesisCommandFile):
    """
    ``&profile_polynom`` namelist.
    """

    objectname: str = "profile_polynom"
    """Name of the namelist object."""

    objecttype: str = "profile_polynom"
    """Type of the namelist object."""

    label: str
    """Profile name, referenced as ``@label``."""

    c0: float
    """Constant term."""

    c1: float = 0.0
    """Term proportional to s."""

    c2: float = 0.0
    """Term proportional to s^2."""

    c3: float = 0.0
    """Term proportional to s^3."""

    c4: float = 0.0
    """Term proportional to s^4."""

class GenesisProfileFileCommand(GenesisCommandFile):
    """
    ``&profile_file`` namelist (look-up table from HDF5).
    """

    objectname: str = "profile_file"
    """Name of the namelist object."""

    objecttype: str = "profile_file"
    """Type of the namelist object."""

    label: str
    """Profile name, referenced as ``@label``."""

    xdata: str
    """HDF5 dataset of s-positions, as ``filename/group/.../dataset``."""

    ydata: str
    """HDF5 dataset of values, as :attr:`xdata`."""

    isTime: bool = False  # noqa: N815 -- a Genesis input keyword, written as named
    """:attr:`xdata` is time, multiplied by c to give position."""

    reverse: bool = False
    """Reverse the table order (time and position can differ in sign)."""

    autoassign: bool = False
    """Use the HDF5 file from :attr:`xdata`."""


class GenesisSequenceConstCommand(GenesisCommandFile):
    """
    ``&sequence_const`` namelist.
    """

    objectname: str = "sequence_const"
    """Name of the namelist object."""

    objecttype: str = "sequence_const"
    """Type of the namelist object."""

    label: str
    """Sequence name, referenced in the lattice."""

    c0: float
    """Constant value."""

class GenesisSequencePolynomCommand(GenesisCommandFile):
    """
    ``&sequence_polynom`` namelist.
    """

    objectname: str = "sequence_polynom"
    """Name of the namelist object."""

    objecttype: str = "sequence_polynom"
    """Type of the namelist object."""

    label: str
    """Sequence name, referenced in the lattice."""

    c0: float
    """Constant term."""

    c1: float = 0.0
    """Term proportional to s."""

    c2: float = 0.0
    """Term proportional to s^2."""

    c3: float = 0.0
    """Term proportional to s^3."""

    c4: float = 0.0
    """Term proportional to s^4."""

class GenesisSequencePowerCommand(GenesisCommandFile):
    """
    ``&sequence_power`` namelist.
    """

    objectname: str = "sequence_power"
    """Name of the namelist object."""

    objecttype: str = "sequence_power"
    """Type of the namelist object."""

    label: str
    """Sequence name, referenced in the lattice."""

    c0: float
    """Constant term."""

    dc: float
    """Scale of the power series added to :attr:`c0`."""

    alpha: float
    """Power of the series."""

    n0: int = 1
    """Index at which the power growth starts."""

    c4: float = 0.0
    """Not a Genesis ``&sequence_power`` parameter."""

class GenesisSequenceRandomCommand(GenesisCommandFile):
    """
    ``&sequence_random`` namelist.
    """

    objectname: str = "sequence_random"
    """Name of the namelist object."""

    objecttype: str = "sequence_random"
    """Type of the namelist object."""

    label: str
    """Sequence name, referenced in the lattice."""

    c0: float = 0.0
    """Mean value."""

    dc: float = 0.0
    """RMS (normal) or half-range (uniform) of the error."""

    seed: int = 100
    """Random seed."""

    normal: bool = True
    """Gaussian distribution; if False, uniform."""


class GenesisBeamCommand(GenesisCommandFile):
    """
    ``&beam`` namelist; any value may be a ``@profile`` label.
    """

    objectname: str = "beam"
    """Name of the namelist object."""

    objecttype: str = "beam"
    """Type of the namelist object."""

    gamma: float | str
    """Mean energy in units of the electron rest mass."""

    delgam: float | str
    """RMS energy spread in units of the electron rest mass."""

    current: float | str
    """Current [A]."""

    ex: float | str
    """Normalised horizontal emittance [m-rad]."""

    ey: float | str
    """Normalised vertical emittance [m-rad]."""

    betax: float | str
    """Initial horizontal beta [m]; defaults to the matched value if
    :attr:`genesis_lattice_command.zmatch` was used."""

    betay: float | str
    """Initial vertical beta [m]; see :attr:`betax`."""

    alphax: float | str
    """Initial horizontal alpha; see :attr:`betax`."""

    alphay: float | str
    """Initial vertical alpha; see :attr:`betax`."""

    xcenter: float | str = 0.0
    """Horizontal centroid [m]."""

    ycenter: float | str = 0.0
    """Vertical centroid [m]."""

    pxcenter: float | str = 0.0
    """Horizontal centroid momentum [γβx]."""

    pycenter: float | str = 0.0
    """Vertical centroid momentum [γβy]."""

    bunch: float | str = 0.0
    """Initial bunching."""

    bunchphase: float | str = 0.0
    """Initial bunching phase."""

    emod: float | str = 0.0
    """Energy modulation at the reference wavelength, in units of the electron rest mass."""

    emodphase: float | str = 0.0
    """Energy modulation phase."""


class GenesisAlterBeamCommand(GenesisCommandFile):
    """
    ``&alter_beam`` namelist.
    """

    objectname: str = "alter_beam"
    """Name of the namelist object."""

    objecttype: str = "alter_beam"
    """Type of the namelist object."""

    dgamma: float | str = 0.0
    """Sinusoidal energy modulation amplitude, in units of the electron rest mass."""

    phase: float | str = 0.0
    """Energy modulation phase [rad]."""

    # lambda (a Python keyword): wavelength in m of the external energy modulation;
    # pass it as an extra field, e.g. ``**{"lambda": 1e-6}``, so write_Genesis finds it.

    r56: float = 0
    """Chicane R56 [m]."""


class GenesisFieldCommand(GenesisCommandFile):
    """
    ``&field`` namelist (Gauss-Hermite mode).
    """

    objectname: str = "field"
    """Name of the namelist object."""

    objecttype: str = "field"
    """Type of the namelist object."""

    # lambda (a Python keyword): central frequency of the radiation mode, defaulting to
    # genesis_setup_command.lambda0; pass it as an extra field, e.g. ``**{"lambda": 1e-9}``.

    power: float | str = 0.0
    """Radiation power [W]."""

    phase: float | str = 0.0
    """Radiation phase [rad]; a linear profile shifts the wavelength."""

    waist_pos: float | str = 0.0
    """Focus position relative to the undulator entrance [m]; negative is upstream."""

    waist_size: float | str | None = None
    """Waist size w0 (Siegman's definition) [m]."""

    xcenter: float = 0.0
    """Horizontal centre [m]."""

    ycenter: float = 0.0
    """Vertical centre [m]."""

    xangle: float = 0.0
    """Horizontal injection angle [rad]."""

    yangle: float = 0.0
    """Vertical injection angle [rad]."""

    dgrid: float = 0.001
    """Half-width of the grid [m]."""

    ngrid: int = Field(default=151, gt=1)
    """Grid points per dimension; must be odd so a point sits on axis."""

    harm: int = 1
    """Harmonic of the reference wavelength."""

    nx: int = 0
    """Horizontal mode number."""

    ny: int = 0
    """Vertical mode number."""

    accumulate: bool = True
    """Add to an existing field rather than overwrite it."""

    @field_validator("ngrid")
    def check_odd(cls, v: int) -> int:
        if v % 2 == 0:
            raise ValueError("ngrid must be odd")
        return v


class GenesisImportdistributionCommand(GenesisCommandFile):
    """
    ``&importdistribution`` namelist.
    """

    objectname: str = "importdistribution"
    """Name of the namelist object."""

    objecttype: str = "importdistribution"
    """Type of the namelist object."""

    file: str
    """Distribution filename."""

    charge: float
    """Total charge [C]."""

    slicewidth: float
    """Fraction of the distribution length used to reconstruct each slice."""

    center: bool = False
    """Recentre position, momentum and energy to the values below."""

    gamma0: float
    """New mean energy with :attr:`center`, in units of the electron rest mass."""

    x0: float = 0.0
    """New horizontal centre with :attr:`center` [m]."""

    y0: float = 0.0
    """New vertical centre with :attr:`center` [m]."""

    px0: float = 0.0
    """New horizontal mean momentum with :attr:`center` [γβx]."""

    py0: float = 0.0
    """New vertical mean momentum with :attr:`center` [γβy]."""

    match: bool = False
    """Match the distribution to the optics below."""

    betax: float = 15.0
    """New horizontal beta with :attr:`match` [m]."""

    betay: float = 15.0
    """New vertical beta with :attr:`match` [m]."""

    alphax: float = 0.0
    """New horizontal alpha with :attr:`match`."""

    alphay: float = 0.0
    """New vertical alpha with :attr:`match`."""

    eval_start: float = 0.0
    """Evaluation start."""

    eval_end: float = 1.0
    """Evaluation end."""

    settimewindow: bool = False
    """Set time window."""


class GenesisImportbeamCommand(GenesisCommandFile):
    """
    ``&importbeam`` namelist.
    """

    objectname: str = "importbeam"
    """Name of the namelist object."""

    objecttype: str = "importbeam"
    """Type of the namelist object."""

    file: str
    """Genesis 1.3 slice-wise particle dump (HDF5)."""

    time: bool = True
    """If False and no time window is set, run as a scan (no slippage)."""


class GenesisImportfieldCommand(GenesisCommandFile):
    """
    ``&importfield`` namelist.
    """

    objectname: str = "importfield"
    """Name of the namelist object."""

    objecttype: str = "importfield"
    """Type of the namelist object."""

    file: str
    """Genesis 1.3 field dump (HDF5)."""

    harmonic: int = 1
    """Harmonic the field is imported as."""

    time: bool = True
    """If False and no time window is set, run as a scan (no slippage)."""

    attenuation: float = 1.0
    """Scale factor applied to the imported field."""

    offset: float = 0.0
    """Time-frame offset of the field; should be a multiple of the dump's slice length."""


class GenesisImporttransformationCommand(GenesisCommandFile):
    """
    ``&importtransformation`` namelist.
    """

    objectname: str = "importtransformation"
    """Name of the namelist object."""

    objecttype: str = "importtransformation"
    """Type of the namelist object."""

    file: str
    """HDF5 file holding the vector and matrix."""

    vector: str
    """Dataset of the vector, shape (6) or (n,6)."""

    matrix: str
    """Dataset of the matrix, shape (6,6) or (n,6,6)."""

    slen: float = 0.0
    """Spacing [m] between sample points for interpolation; 0 applies the first entry globally."""


class GenesisEfieldCommand(GenesisCommandFile):
    """
    ``&efield`` namelist (space charge).
    """

    objectname: str = "efield"
    """Name of the namelist object."""

    objecttype: str = "efield"
    """Type of the namelist object."""

    longrange: bool = False
    """Compute the long-range space-charge field."""

    rmax: float = 0.0
    """Radial grid size [m]; enlarged automatically if the beam outgrows it."""

    nz: int = 0.0
    """Longitudinal Fourier components of the short-range field; keep compatible with the beamlet size."""

    nphi: int = 0.0
    """Azimuthal modes of the short-range field."""

    ngrid: int = 100
    """Radial grid points of the short-range field."""


class GenesisSponradCommand(GenesisCommandFile):
    """
    ``&sponrad`` namelist (spontaneous radiation).
    """

    objectname: str = "sponrad"
    """Name of the namelist object."""

    objecttype: str = "sponrad"
    """Type of the namelist object."""

    seed: int = 1234
    """Random seed for quantum fluctuations."""

    doLoss: bool = False  # noqa: N815 -- a Genesis input keyword, written as named
    """Apply spontaneous-radiation energy loss."""

    doSpread: bool = False  # noqa: N815 -- a Genesis input keyword, written as named
    """Apply quantum-fluctuation energy spread growth."""


class GenesisWakeCommand(GenesisCommandFile):
    """
    ``&wake`` namelist.
    """

    objectname: str = "wake"
    """Name of the namelist object."""

    objecttype: str = "wake"
    """Type of the namelist object."""

    loss: float | str = 0.0
    """Global loss [eV/m], independent of the current profile."""

    radius: float = 0.0025
    """Pipe radius, or half-gap for parallel plates [m]."""

    roundpipe: bool = True
    """Round pipe; if False, parallel plates."""

    conductivity: float = 0.0
    """Wall conductivity for resistive-wall wakes."""

    relaxation: float = 0.0
    """Wall relaxation distance (mean free path) for resistive-wall wakes."""

    material: Literal["CU", "AL", ""] = ""
    """Set conductivity and relaxation for copper or aluminium, overriding both."""

    gap: float = 0.0
    """Longitudinal gap length [mm] for geometric wakes."""

    lgap: float = 1.0
    """Length [m] over which one gap applies (its period)."""

    hrough: float = 0.0
    """Roughness corrugation amplitude [m]."""

    lrough: float = 0.0
    """Roughness corrugation period [m]."""

    transient: bool = False
    """Model wake catch-up from :attr:`ztrans` (slower; updates every step); False is steady-state."""

    ztrans: float = 0.0
    """Position of the wake source relative to the undulator start [m]."""

    output: str = ""
    """Root of the ``.wake.h5`` file for single-particle wakes."""


class GenesisSortCommand(GenesisCommandFile):
    """
    ``&sort`` namelist.
    """

    objectname: str = "sort"
    """Name of the namelist object."""

    objecttype: str = "sort"
    """Type of the namelist object."""

class GenesisWriteCommand(GenesisCommandFile):
    """
    ``&write`` namelist.
    """

    objectname: str = "write"
    """Name of the namelist object."""

    objecttype: str = "write"
    """Type of the namelist object."""

    field: str = ""
    """Root of the ``.fld.h5`` field dump (all harmonics, suffixed ``.hNNN``)."""

    beam: str = ""
    """Root of the ``.par.h5`` particle dump."""


class GenesisTrackCommand(GenesisCommandFile):
    """
    ``&track`` namelist.
    """

    objectname: str = "track"
    """Name of the namelist object."""

    objecttype: str = "track"
    """Type of the namelist object."""

    zstop: float = 1e9
    """Stop tracking here [m] if shorter than the lattice."""

    output_step: int = 1
    """Integration steps between output samples."""

    field_dump_step: int = 0
    """Integration steps between field dumps (files can be large when time-dependent)."""

    beam_dump_step: int = 0
    """Integration steps between particle dumps (files can be large when time-dependent)."""

    sort_step: int = 0
    """Integration steps between particle sorts (one-for-one only)."""

    s0: float = None
    """Override the :class:`genesis_time_command` window start."""

    slen: float = None
    """Override the :class:`genesis_time_command` window length."""

    field_dump_at_undexit: bool = False
    """Dump the field at each undulator exit."""

    bunchharm: int = Field(default=1, ge=1)
    """Bunching harmonic for output."""

    periodic: bool | None = None
    """Periodic time window: radiation slipping out re-enters from the other side (4.6.13)."""

    fft_fieldsolver: bool | None = None
    """FFT field solver instead of ADI; better for divergent modes, ~3x slower (4.6.12)."""

    source_filter: bool | None = None
    """Filter the field source term with a 2D sigmoid; FFT solver only (4.6.12)."""

    xcut: float | None = None
    """Relative x spatial-frequency cut of :attr:`source_filter`; 1 is half the maximum."""

    ycut: float | None = None
    """Relative y spatial-frequency cut of :attr:`source_filter`."""

    sigmoid: float | None = None
    """Relative steepness of the :attr:`source_filter` sigmoid."""


class GenesisAlterFieldCommand(GenesisCommandFile):
    """
    ``&alter_field`` namelist (4.6.13): scale the radiation power or apply a spiral
    phase plate. Unset fields are not written, so Genesis uses its defaults.
    """

    objectname: str = "alter_field"
    """Name of the namelist object."""

    objecttype: str = "alter_field"
    """Type of the namelist object."""

    harm: int | None = None
    """Harmonic of the field to alter."""

    scale_power: float | None = None
    """Factor to scale the radiation power by."""

    spp_phi0: float | None = None
    """Global phase shift [rad]."""

    spp_l: float | None = None
    """Spiral phase plate angular momentum: adds ``spp_l`` times the azimuthal angle."""

    spp_nsect: int | None = None
    """Model the spiral phase plate as this many discrete sections."""


__getattr__ = deprecated_aliases(
    __name__,
    globals(),
    {
        "commandFilesOrder": "command_files_order",
        "frameworkCommand": "FrameworkCommand",
        "frameworkLattice": "FrameworkLattice",
        "genesisCommandFile": "GenesisCommandFile",
        "genesisLattice": "GenesisLattice",
        "genesis_alter_beam_command": "GenesisAlterBeamCommand",
        "genesis_alter_field_command": "GenesisAlterFieldCommand",
        "genesis_alter_setup_command": "GenesisAlterSetupCommand",
        "genesis_beam_command": "GenesisBeamCommand",
        "genesis_efield_command": "GenesisEfieldCommand",
        "genesis_field_command": "GenesisFieldCommand",
        "genesis_importbeam_command": "GenesisImportbeamCommand",
        "genesis_importdistribution_command": "GenesisImportdistributionCommand",
        "genesis_importfield_command": "GenesisImportfieldCommand",
        "genesis_importtransformation_command": "GenesisImporttransformationCommand",
        "genesis_lattice_command": "GenesisLatticeCommand",
        "genesis_profile_const_command": "GenesisProfileConstCommand",
        "genesis_profile_file_command": "GenesisProfileFileCommand",
        "genesis_profile_gauss_command": "GenesisProfileGaussCommand",
        "genesis_profile_polynom_command": "GenesisProfilePolynomCommand",
        "genesis_profile_step_command": "GenesisProfileStepCommand",
        "genesis_sequence_const_command": "GenesisSequenceConstCommand",
        "genesis_sequence_polynom_command": "GenesisSequencePolynomCommand",
        "genesis_sequence_power_command": "GenesisSequencePowerCommand",
        "genesis_sequence_random_command": "GenesisSequenceRandomCommand",
        "genesis_setup_command": "GenesisSetupCommand",
        "genesis_sort_command": "GenesisSortCommand",
        "genesis_sponrad_command": "GenesisSponradCommand",
        "genesis_time_command": "GenesisTimeCommand",
        "genesis_track_command": "GenesisTrackCommand",
        "genesis_wake_command": "GenesisWakeCommand",
        "genesis_write_command": "GenesisWriteCommand",
        "saveFile": "save_file",
    },
)
