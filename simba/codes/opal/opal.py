from simba._compat import deprecated_aliases
import contextlib
import glob
import os
from warnings import warn
import subprocess
import h5py
import numpy as np
import yaml
from typing import Any, Dict

from ...framework_objects import (
    FrameworkLattice,
    GetGrids,
)
from ...framework_helper_functions import save_file
from ...modules import beams as rbf
from ...modules.beams.opal import find_opal_s_positions
from ...modules.sdds_file import SDDSFile

from laura.translator.converters.codes.opal import (
    OpalOption,
    OpalDistribution,
    OpalFieldSolver,
    OpalBeam,
    OpalTrack,
    OpalRun,
)

from ...modules.constants import speed_of_light, elementary_charge, m_e
from ...modules.units import UnitValue

#: Magnetic rigidity of a particle with beta*gamma = 1 [T m], i.e. m_e*c/e.
BRHO_BETAGAMMA_1 = m_e * speed_of_light / elementary_charge


def _rms_emittance(u: np.ndarray, pu: np.ndarray) -> float:
    """
    RMS emittance of a single plane, with ``pu`` normalised to ``beta*gamma``.
    """
    u = u - u.mean()
    pu = pu - pu.mean()
    return np.sqrt(
        max((u * u).mean() * (pu * pu).mean() - (u * pu).mean() ** 2, 0.0)
    )


def _monitor_has_beam(filename: str) -> bool:
    """Whether OPAL wrote a beam into this monitor file: a monitor the bunch never crossed
    still gets a file, with no ``Step#0``."""
    if not os.path.exists(filename):
        return False
    with h5py.File(filename, "r") as f:
        return "Step#0" in f


def _steps(files, bz_ref=None):
    """
    The steps of OPAL particle files as ``(s, bz, step)``, ``step`` being the open HDF5 group.

    A dump of the whole section (``<name>.h5``) has a step per dump and the field at the reference
    particle in ``B-ref``. A monitor file (``<element>_opal.h5``) has one step and no field, so
    ``bz_ref(s)`` gives it (the ``Bz_ref`` column of the ``.stat`` file, say).
    """
    for filename in [files] if isinstance(files, (str, os.PathLike)) else files:
        with h5py.File(filename, "r") as f:
            for key in f:
                if not key.startswith("Step#"):
                    continue
                step = f[key]
                spos = float(np.atleast_1d(step.attrs["SPOS"])[0])
                if "B-ref" in step.attrs:
                    bz = float(np.atleast_1d(step.attrs["B-ref"])[-1])
                else:
                    bz = float(bz_ref(spos)) if bz_ref else 0.0
                yield spos, bz, step


def canonical_emittances(files, bz_ref=None, b_threshold: float = 1e-6) -> Dict[float, tuple]:
    """
    Transverse emittances of OPAL particle files from canonical momenta, keyed by s.

    OPAL uses mechanical momenta, which inside a solenoid inflate the emittance
    (often tenfold); every other code reports the canonical one.

    Parameters
    ----------
    files: str | list of str
        OPAL particle dump (``<name>.h5``) or monitor files (``<element>_opal.h5``)
    bz_ref: callable, optional
        ``bz_ref(s)`` gives the field [T] for files that do not hold it (monitor files)
    b_threshold: float
        Field below which no correction is needed [T]

    Returns
    -------
    Dict[float, tuple]
        ``{s: (emit_x, emit_y)}`` for the steps that needed correcting
    """
    corrected = {}
    for spos, bz, step in _steps(files, bz_ref):
        if abs(bz) < b_threshold:
            continue
        k = bz / (2 * BRHO_BETAGAMMA_1)
        x, y = step["x"][()], step["y"][()]
        corrected[spos] = (
            _rms_emittance(x, step["px"][()] + k * y),
            _rms_emittance(y, step["py"][()] - k * x),
        )
    return corrected


def _dispersion(u: np.ndarray, delta: np.ndarray, var_delta: float) -> float:
    """
    Linear regression of ``u`` against ``delta``: ``<u*delta>/<delta**2>``.
    """
    return float(((u - u.mean()) * delta).mean() / var_delta)


def dispersions(files, min_spread: float = 1e-6) -> Dict[float, tuple]:
    """
    Dispersion and its derivative at each step of OPAL particle files, keyed by s.

    Parameters
    ----------
    files: str | list of str
        OPAL particle dump (``<name>.h5``) or monitor files (``<element>_opal.h5``)
    min_spread: float
        Relative momentum spread below which no dispersion is reported

    Returns
    -------
    Dict[float, tuple]
        ``{s: (Dx, Dxp, Dy, Dyp)}`` for the steps with enough spread to fit
    """
    disp = {}
    for spos, _, step in _steps(files):
        px, py, pz = step["px"][()], step["py"][()], step["pz"][()]
        if pz.size == 0 or pz.min() <= 0:
            continue
        p = np.sqrt(px**2 + py**2 + pz**2)
        p0 = p.mean()
        if p0 <= 0:
            continue
        delta = p / p0 - 1.0
        var_delta = (delta * delta).mean()
        if np.sqrt(var_delta) < min_spread:
            continue
        disp[spos] = tuple(
            _dispersion(u, delta, var_delta)
            for u in (step["x"][()], px / pz, step["y"][()], py / pz)
        )
    return disp


def update_globals(global_settings, beamlen=None, sample_interval=1):
    grids = GetGrids()
    with open(
            os.path.join(os.path.dirname(__file__), "globals_Opal.yaml")
    ) as file:
        opalglobal = yaml.load(file, Loader=yaml.Loader)
    for sc in ['x', 'y', 'z']:
        if f"SC_3D_N{sc}f" in global_settings:
            scconv = sc.upper().replace('Z', 'T')
            global_settings.update({f"M{scconv}": global_settings[f"SC_3D_N{sc}f"]})
    for typ, vals in opalglobal.items():
        for k in vals:
            if k in global_settings:
                opalglobal[typ][k] = global_settings[k]
    if beamlen:
        gridsize = grids.get_grid_sizes(beamlen / sample_interval)
        opalglobal["fieldsolver"].update({"MX": gridsize, "MY": gridsize, "MT": gridsize})
    return opalglobal

class OpalLattice(FrameworkLattice):
    """A :class:`~simba.framework_objects.FrameworkLattice` written as an OPAL input file."""
    _DEPRECATED_METHOD_ALIASES = {
        "postProcess": "post_process",
        "preProcess": "pre_process",
    }

    code: str = "opal"
    """String indicating the lattice object type"""

    headers: Dict = {}
    """Headers to be included in the OPAL lattice file"""

    particle_definition: str = None
    """Name of initial particle distribution"""

    time_step_size: float | list | tuple = 2e-12
    """Tracking step [s]; a sequence stages it along the line at :attr:`time_step_boundaries`
    (e.g. a fine step only near the cathode)."""

    time_step_boundaries: list | tuple | None = None
    """z [m] from the section start where :attr:`time_step_size` moves to its next value;
    one fewer entry than ``time_step_size``."""

    breakstr: str = "//----------------------------------------------------------------------------"
    """String used for separating headers in the input file"""

    version: str = "202210"
    """Version of OPAL"""

    maxsteps: int = 1000000
    """Maximum number of tracking steps"""

    space_charge_grid: int | tuple[int, int, int] | list | None = None
    """Space-charge mesh: one size for all three axes, or ``(MX, MY, MT)``; None sizes
    it from the particle count. OPAL requires ``npart >= MX*MY*MT``."""

    bbox_increase: float | None = None
    """OPAL's ``BBOXINCR``: % enlargement of the space-charge box; None means OPAL's 2%."""

    force_all_in_one: bool | None = None
    """Override :attr:`all_in_one`: True generates the bunch in OPAL, False imports a file."""

    generator: Any = None
    """The framework's beam generator, set by the framework; used by :attr:`all_in_one`."""

    start_time: float = 0.0
    """When the particles were where the file :meth:`hdf5_to_opal` wrote puts them [s]: OPAL's time 0, so
    every time it reports is after it. 0 for a bunch OPAL emits or generates."""

    def model_post_init(self, __context):
        super().model_post_init(__context)
        self.particle_definition = self.input_particle_definition

    def write(self):
        section = self.deck_section
        section.opal_headers = self.headers
        section.opal_version = self.version
        output = section.to_opal(
            momentum=self.global_parameters["beam"].centroids.mean_cpz.val,
            breakstr=self.breakstr,
            particle=self.global_parameters["beam"].species,
        )
        command_file = (
                self.global_parameters["master_subdir"] + "/" + self.objectname + ".in"
        )
        save_file(command_file, output, "w")
        self.files.append(command_file)

    @property
    def emitted(self) -> bool:
        """Whether the bunch is emitted from a cathode; :meth:`hdf5_to_opal` then writes emission times."""
        return self.particle_definition == "laser"

    def option_settings(self) -> dict:
        """
        OPAL ``OPTION`` settings: ``globals_Opal.yaml``'s ``option`` and ``global`` blocks, overridden
        by global settings.

        Returns
        -------
        dict
            Keyword arguments for :class:`~laura.translator.converters.codes.opal.OpalOption`
        """
        opalglobal = update_globals(self.global_settings)
        settings = {**(opalglobal.get("option") or {}), **(opalglobal.get("global") or {})}
        allowed = OpalOption.model_fields
        dropped = [k for k in settings if k not in allowed]
        for k in dropped:
            warn(f"OPAL OPTION has no attribute {k}; ignoring")
            settings.pop(k)
        return settings

    @property
    def all_in_one(self) -> bool:
        """
        Whether OPAL generates the bunch itself rather than importing a particle file.

        By default, true for an emitted beam with ``charge.cathode`` and a generator:
        a particle file loses the emission time structure. :attr:`force_all_in_one` overrides.
        """
        auto = bool(
            self.emitted
            and (self.file_block.get("charge", {}) or {}).get("cathode")
            and self.generator is not None
        )
        if self.force_all_in_one is None:
            return auto
        if self.force_all_in_one and self.generator is None:
            warn(
                "force_all_in_one=True but no generator is attached; falling "
                "back to importing a distribution file."
            )
            return False
        return self.force_all_in_one

    def native_distribution_block(self) -> str | None:
        """
        OPAL ``DISTRIBUTION`` block from the generator, via
        :class:`~simba.codes.generators.opal.OPALGenerator`, if :attr:`all_in_one`.

        Returns
        -------
        str or None
            None if not :attr:`all_in_one` or it could not be built
        """
        if not self.all_in_one:
            return None
        from ..generators.opal import OPALGenerator

        kwargs = self.generator.model_dump()
        kwargs["code"] = "opal"
        try:
            generator = OPALGenerator(**kwargs)
            return generator._write_distribution()
        except Exception as e:
            warn(
                f"Could not build a native OPAL distribution from the generator "
                f"settings ({type(e).__name__}: {e}); falling back to importing "
                f"the generated particle file."
            )
            return None

    def emission_settings(self) -> dict:
        """
        Cathode-emission settings for the OPAL ``DISTRIBUTION`` namelist; empty if not :attr:`emitted`.

        ``EMITTED`` is required, else OPAL reads the file's emission times as metres.
        ``TEMISSION`` is left out: OPAL rejects it for ``FROMFILE``.

        Returns
        -------
        dict
            Keyword arguments for :class:`~laura.translator.converters.codes.opal.OpalDistribution`
        """
        charge = self.file_block.get("charge", {}) or {}
        mirror = charge.get("mirror_charge", False)
        if not self.emitted:
            if mirror:
                warn(
                    "mirror_charge is set but the bunch is not emitted from a "
                    "cathode, so OPAL will not apply image charges: its FFT "
                    "Poisson solver only adds the image charges at -z while a "
                    "bunch is being emitted. Set the section to start from the "
                    "cathode (particle_definition: initial_distribution) if the "
                    "image charge is wanted."
                )
            return {}
        opalglobal = update_globals(self.global_settings)
        dist = opalglobal.get("distribution", {})
        settings = {"emitted": True}
        if "EMISSIONMODEL" in dist:
            settings["emission_model"] = dist["EMISSIONMODEL"]
        if "EMISSIONSTEPS" in dist:
            settings["emission_steps"] = int(dist["EMISSIONSTEPS"])
        if "NBIN" in dist:
            settings["n_bins"] = int(dist["NBIN"])
        return settings

    def pre_process(self):
        super().pre_process()
        prefix = self.get_prefix()
        self.load_input_beam(prefix, self.particle_definition)
        self.hdf5_to_opal()
        beamlen = len(self.global_parameters["beam"].x)
        pc = np.mean(self.global_parameters["beam"].cpz.val) / 1e9
        bcurrent = abs(self.global_parameters["beam"].total_charge * 1e6)
        chargesign = int(self.global_parameters["beam"].chargesign[0])
        # the file hdf5_to_opal wrote
        initobj = os.path.basename(self.particle_definition)
        self.headers["option"] = OpalOption(**self.option_settings())
        native = self.native_distribution_block()
        self.headers["distribution"] = OpalDistribution(
            input_particle_definition=f"\"{initobj}.opal\"",
            raw_block=native,
            **({} if native else self.emission_settings()),
        )
        self.headers["fieldsolver"] = OpalFieldSolver(
            npart=beamlen,
            space_charge_mode=self.space_charge_mode or "False",
            grid_size_override=self.space_charge_grid,
            BBOXINCR=self.bbox_increase,
        )
        self.headers["beam"] = OpalBeam(
            PC=pc,
            NPART=beamlen,
            CHARGE=chargesign,
            PARTICLE=self.global_parameters["beam"].species.upper(),
            BCURRENT=bcurrent,
        )
        bounds = None
        if isinstance(self.time_step_size, (list, tuple)):
            bounds = list(self.time_step_boundaries or [])
            if len(bounds) != len(self.time_step_size) - 1:
                raise ValueError(
                    f"time_step_boundaries needs {len(self.time_step_size) - 1} "
                    f"entries for {len(self.time_step_size)} time steps, got {len(bounds)}"
                )
        self.headers["track"] = OpalTrack(
            DT=self.time_step_size,
            MAXSTEPS=self.maxsteps,
            LINE=self.objectname,
            ZSTOP=self.local_z(self.end_object.physical.end) - self.local_z(self.start_object.physical.start),
            ZSTOP_STAGES=bounds,
        )
        self.headers["run"] = OpalRun()
        self.files.append(f"{self.global_parameters['master_subdir']}/{initobj}.opal")
        self.write()

    def read_element_beam(self, name, opalbeamname, spositions, default_step=None, at=None):
        """
        The beam at element ``name``: from its MONITOR file if OPAL wrote one,
        else from the dump in ``opalbeamname`` at step ``spositions[name]``,
        else ``default_step``; ``None`` if there is neither. A monitor's beam is
        moved to the plane through ``at``, a world position, if given.
        """
        monitor = f'{self.global_parameters["master_subdir"]}/{name}_opal.h5'
        if _monitor_has_beam(monitor):
            filename, step = monitor, 0
        elif name in spositions or default_step is not None:
            filename, step = opalbeamname, spositions.get(name, default_step)
        else:
            return None
        beam = rbf.Beam()
        beam.read_opal_beam_file(filename=filename, step=step)
        t = beam._beam.t.val + self.start_time
        if at is not None and filename == monitor:
            with h5py.File(monitor, "r") as f:
                ref = np.asarray(f["Step#0"].attrs["RefPartR"], dtype=float)
                direction = np.asarray(f["Step#0"].attrs["RefPartP"], dtype=float)
            past = (ref - self.to_local(at) + self.to_local(self.start_object.physical.start)) @ direction
            t = t - past / np.linalg.norm(direction) / (np.asarray(beam._beam.bz) * speed_of_light)
        beam._beam.t = UnitValue(t, "s")
        return beam

    def post_process(self):
        if os.path.exists(self._start_time_file):
            with open(self._start_time_file) as f:
                self.start_time = float(f.read())
        outputs = self.output_elements  # the end is written below
        entrance = self.get_s_values(as_dict=True, at_entrance=True)
        svals = {s.name: entrance[s.name] + s.physical.length / 2 for s in outputs}
        svals[self.end_object.name] = entrance[self.end_object.name] + self.end_object.physical.length
        subdir = self.global_parameters["master_subdir"]
        opalbeamname = f"{subdir}/{self.objectname}.h5"
        # only an element without a monitor file needs the dump
        unmonitored = {n: s for n, s in svals.items() if not _monitor_has_beam(f"{subdir}/{n}_opal.h5")}
        spositions = find_opal_s_positions(opalbeamname, unmonitored, tolerance=0.05) if unmonitored else {}

        def convert(elem):
            beam = self.read_element_beam(elem.name, opalbeamname, spositions, at=elem.physical.middle)
            if beam is not None:
                zpos = self.local_z(elem.physical.middle)
                beam._beam.z = UnitValue(beam._beam.z.val + zpos, "m")
                rbf.openpmd.write_openpmd_beam_file(
                    beam,
                    f'{self.global_parameters["master_subdir"]}/'
                    f'{self.output_basename(elem.name)}.openpmd.hdf5',
                )

        self.convert_outputs(convert, outputs)
        beam = self.read_element_beam(
            self.end_object.name, opalbeamname, spositions, default_step=-1, at=self.end_object.physical.end
        )
        zpos = self.local_z(self.end_object.physical.end)
        beam._beam.z = UnitValue(beam._beam.z.val + zpos, "m")
        rbf.openpmd.write_openpmd_beam_file(
            beam,
            f'{self.global_parameters["master_subdir"]}/'
            f'{self.output_basename(self.end_object.name)}.openpmd.hdf5',
        )
        self.command_files = {}
        opal_object = SDDSFile()
        opal_object.read_file(f"{self.global_parameters['master_subdir']}/{self.objectname}.stat")
        opal_data = opal_object.data
        for k in opal_data:
            # handling for multiple elegant runs per file (e.g. error simulations)
            # by default extract only the first run (in ELEGANT this is the fiducial)
            if isinstance(opal_data[k], np.ndarray) and (opal_data[k].ndim > 1):
                opal_data[k] = opal_data[k][0]
            else:
                opal_data[k] = np.array(opal_data[k])
        # OPAL's own emittances use mechanical momenta, so replace them with
        # canonical ones wherever a solenoid is on -- see canonical_emittances.
        svals_stat = np.asarray(opal_data["s"], dtype=float)
        with h5py.File(opalbeamname, "r") as f:
            dumped = sum(k.startswith("Step#") for k in f) > 1
        if dumped:  # a dump every PSDUMPFREQ steps: the rows of the .stat file that coincide with one
            sources, bz_ref, tolerance = opalbeamname, None, 1e-6
        else:  # the default, no dump: the rows nearest the monitors, with the field of the .stat file
            sources = sorted(glob.glob(f"{subdir}/*_opal.h5"))

            def bz_ref(s):
                return np.interp(s, svals_stat, opal_data["Bz_ref"])

            tolerance = np.median(np.diff(svals_stat)) / 2 if len(svals_stat) > 1 else 0.0
        corrected = canonical_emittances(sources, bz_ref)
        if corrected:
            for spos, (ex, ey) in corrected.items():
                idx = int(np.argmin(np.abs(svals_stat - spos)))
                if abs(svals_stat[idx] - spos) <= tolerance:
                    opal_data["emit_x"][idx] = ex
                    opal_data["emit_y"][idx] = ey
        dispersion_columns = ("Dx", "Dxp", "Dy", "Dyp")
        for name in dispersion_columns:
            opal_data[name] = np.zeros(len(svals_stat))
        for spos, values in dispersions(sources).items():
            idx = int(np.argmin(np.abs(svals_stat - spos)))
            if abs(svals_stat[idx] - spos) <= tolerance:
                for name, value in zip(dispersion_columns, values):
                    opal_data[name][idx] = value
        opal_data["s"] += self.entrance_s
        with h5py.File(f"{self.global_parameters['master_subdir']}/{self.objectname}.opal_twiss.h5", "w") as f:
            for k, v in opal_data.items():
                with contextlib.suppress(TypeError):
                    f.create_dataset(k, data=np.array(v))

    @property
    def _start_time_file(self) -> str:
        """Where :meth:`hdf5_to_opal` keeps :attr:`start_time`, for a :meth:`postProcess` run on its own."""
        return f'{self.global_parameters["master_subdir"]}/{self.objectname}.start_time'

    def hdf5_to_opal(self):
        emitted = self.emitted
        beam, start = self.global_parameters["beam"], self.local_z(self.start_object.physical.start)
        # each t is when the particle crosses the start, z where it is at one moment: OPAL's time 0. OPAL
        # restarted every line at 0 (0.11 us off by the end of JFEL's linac)
        self.start_time = 0.0 if emitted else float(
            np.mean(beam.t.val - (start - beam.z.val) / (beam.bz.val * speed_of_light))
        )
        save_file(self._start_time_file, repr(self.start_time))
        rbf.opal.write_opal_beam_file(
            self.global_parameters["beam"],
            self.global_parameters["master_subdir"] + "/" + os.path.basename(self.particle_definition) + '.opal',
            subz=start,
            emitted=emitted,
        )

    def run(self):
        """Run OPAL on ``<objectname>.in``, locally or remotely."""
        if self.remote_setup:
            self.run_remote()
        else:
            workdir = os.path.abspath(self.global_parameters["master_subdir"])
            command_list = self.executables.build_command(
                self.executables[self.code] + [self.objectname + ".in"], workdir
            )
            command = "bash -c '" + " ".join(command_list) + "'"
            with open(
                os.path.abspath(
                    self.global_parameters["master_subdir"]
                    + "/"
                    + self.objectname
                    + ".log"
                ),
                "w",
            ) as f:
                subprocess.call(
                    command,
                    stdout=f,
                    cwd=self.global_parameters["master_subdir"],
                    env={**os.environ},
                    shell=True
                )


__getattr__ = deprecated_aliases(
    __name__,
    globals(),
    {
        "frameworkLattice": "FrameworkLattice",
        "getGrids": "GetGrids",
        "opalLattice": "OpalLattice",
        "saveFile": "save_file",
    },
)
