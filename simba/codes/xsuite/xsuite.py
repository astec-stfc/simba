"""
SIMBA Xsuite module: builds and tracks an Xsuite line. See `Xsuite github`_.

    .. _Xsuite github: https://github.com/xsuite
"""
from simba._compat import deprecated_aliases
try:
    import cupy as cp
    has_cupy = True
except ImportError:
    has_cupy = False

from ... import exceptions
from ...framework_objects import FrameworkLattice, GetGrids
from ...framework_helper_functions import reference_clock
from ...modules import beams as rbf
from ...modules.constants import speed_of_light
from copy import deepcopy
import numpy as np
import os

from typing import Dict, List, Any, ClassVar, Literal
import warnings
from warnings import warn


def _to_cpu(obj):
    """An xobject (particles, monitor) on the CPU, for numpy: copied there from a GPU context."""
    import xobjects as xo

    return obj if isinstance(obj._context, xo.ContextCpu) else obj.copy(_context=xo.ContextCpu())


def _select_turn(data: Dict, turn: int) -> Dict:
    """One turn's rows out of a ``ParticlesMonitor``'s flattened dump.

    Anything not the same length as ``at_turn`` (scalars, metadata) is passed
    through untouched.
    """
    at_turn = np.asarray(data.get("at_turn", []))
    if not at_turn.size:
        return data
    mask = at_turn == turn
    selected = {}
    for key, value in data.items():
        array = np.asarray(value) if hasattr(value, "__len__") else None
        if array is not None and array.ndim == 1 and array.size == at_turn.size:
            selected[key] = array[mask]
        else:
            selected[key] = value
    return selected


class _Wake:
    """
    An xwakes wake from a LAURA wake field map, sliced across the bunch the
    first time the bunch reaches it.
    """

    iscollective = True
    isthick = False
    length = 0.0
    _kinds = {"Wz": "longitudinal", "Wx": "dipolar_x", "Wy": "dipolar_y"}

    def __init__(self, field, factor: float, num_slices: int):
        import xwakes as xw

        s = np.abs(np.asarray(field.z_values, dtype=float))
        order = np.argsort(s)
        table = {"time": s[order] / speed_of_light}
        for key, kind in self._kinds.items():
            component = getattr(field, key)
            if component is not None and component.value is not None:
                table[kind] = factor * np.asarray(component.value.val, dtype=float)[order]
        self.wake = xw.WakeFromTable(table)
        self.num_slices = num_slices
        self.configured = False

    def track(self, particles) -> None:
        if not self.configured:
            to_numpy = particles._context.nparray_from_context_array
            zeta = to_numpy(particles.zeta)[to_numpy(particles.state) > 0]
            if not zeta.size:
                return
            pad = 0.01 * np.ptp(zeta) + 1e-9
            self.wake.configure_for_tracking(
                zeta_range=(zeta.min() - pad, zeta.max() + pad),
                num_slices=self.num_slices,
                _context=particles._context,
            )
            self.configured = True
        self.wake.track(particles)


class XsuiteLattice(FrameworkLattice):
    """A :class:`~simba.framework_objects.FrameworkLattice` built and tracked as an Xsuite line."""
    _DEPRECATED_METHOD_ALIASES = {
        "postProcess": "post_process",
        "preProcess": "pre_process",
        "trackBeam": "track_beam",
        "writeElements": "write_elements",
    }

    code: str = "xsuite"
    """String indicating the lattice object type"""

    supports_turns: ClassVar[bool] = True
    """``line.track(num_turns=...)``."""

    tracks_multiple_species: ClassVar[bool] = True
    """Per-particle ``charge_ratio`` and ``mass_ratio`` to the line's reference particle."""

    native_time: ClassVar[tuple[str, str]] = ("zeta", "m")
    """``zeta = s - beta0 c t``, measured from the reference."""

    supports_radiation: ClassVar[bool] = True
    """``line.configure_radiation(model=...)``."""

    supports_dynamic_aperture: ClassVar[bool] = True
    """A grid of single particles tracked for `turns`; `state` says who was
    lost and `at_turn` says when."""

    supports_frequency_map: ClassVar[bool] = True
    """The same grid with a `ParticlesMonitor`, then the shared tune
    extractor."""

    supports_periodic: ClassVar[bool] = True
    """``line.twiss()`` with no initial conditions."""

    supports_nsuperperiods: ClassVar[bool] = True
    """As N passes per turn: Xtrack has no notion of a sector."""

    supports_programs: ClassVar[bool] = True
    """Natively: attributes bound to a ``FunctionPieceWiseLinear`` of ``t_turn_s``."""

    supports_ramp: ClassVar[bool] = True
    """Natively, by ``xt.EnergyProgram``; see :meth:`bind_ramp`."""

    native_rf: ClassVar[str] = "synchronous"
    """Cavities are re-phased to the reference every pass; moved by :meth:`bind_rf_phases`."""

    rf_phase_sign: ClassVar[float] = 1.0
    """``phase`` moved by this times a phase the reference sees."""

    rf_phase_per_radian: ClassVar[float] = 1.0
    """Cavity ``phase`` is in radians (the degree-valued ``lag`` is deprecated)."""

    otm_convention: ClassVar[str] = "x, px, y, py, zeta, delta"
    """One-turn-map convention"""

    otm_longitudinal_sign: ClassVar[int] = 1
    """One-turn-map longitudinal sign (R56)"""

    otm_longitudinal_scale: ClassVar[int | None] = 0
    """Canonical by definition: this is the convention the others convert to."""

    track_beam: bool = True
    """Track the beam; if False, run single-particle and generate output beams from Gaussians."""

    names: List = None
    """Names of elements in the lattice"""

    particle_definition: str = None
    """Initial particle distribution as a string"""

    final_screen: Any = None
    """Final screen object"""

    env: Any = None
    """Xsuite environment object"""

    line: Any = None
    """Xsuite line object"""

    pin: Any | None = None
    """Xsuite input particle distribution"""

    pout: Any | None = None
    """Xsuite output particle distribution"""

    tws: Any | None = None
    """Xsuite Twiss Table output"""

    reference_at_start: Any | None = None
    """The line's reference particle before tracking: a ramp moves it"""

    linac_clock: tuple | None = None
    zeta_lag: dict = {}
    """{element: the bunch's mean lag behind the reference (s) that centring zeta, one element at a time, took out}"""
    """(s, t) of the reference along a line whose reference energy changes; see :meth:`set_linac_clock`"""

    end_monitor: Any | None = None
    """The beam at the end of each pass but the last of a multi-pass run; the
    last is :attr:`pout`"""

    touschek: Any = None
    """Last :meth:`run_touschek_lifetime` result."""

    _closed_orbit: Any = None
    """The run's ``find_closed_orbit()``, found once by whichever of
    :meth:`read_one_turn_map` and :meth:`read_closed_orbit` asks first"""

    matrices: Dict | None = None
    """Dictionary of R-matrices produced by tracking"""

    context: Any | None = None
    """Xsuite context object"""

    beam_data: Dict = {}
    """Data containing beam statistics at each element"""

    grids: GetGrids = None
    """Class for calculating the required number of space charge grids"""

    pic_solver: Literal["FFTSolver3D", "FFTSolver2p5D", "FFTSolver2p5DAveraged"] = "FFTSolver3D"
    """xfields' Poisson solver for space charge."""

    space_charge_step: float = 0.1
    """Metres between space-charge kicks, as Ocelot's ``unit_step``"""

    space_charge_sigmas: ClassVar[tuple] = (8.0, 8.0, 5.0)
    """Half-width of each space-charge grid in x, y and zeta, in rms beam
    sizes beyond the beam's centre"""

    wake_slices: int = 1000
    """Slices across the bunch for each wake, as Ocelot's ``wake_sampling``"""

    program_attributes: ClassVar[dict] = {
        "Magnet": ("knl[0]", "ksl[0]"),
        "Multipole": ("knl[0]", "ksl[0]"),
        "ACDipole": ("volt", "volt"),
    }
    """``(horizontal, vertical)`` attribute an unqualified program sets, per
    Xtrack class."""

    program_signs: ClassVar[dict] = {
        "knl[0]": -1.0,
        "ksl[0]": 1.0,
    }
    """What a lattice deflection angle becomes in that attribute."""

    def model_post_init(self, __context):
        super().model_post_init(__context)
        import xobjects as xo
        self.particle_definition = self.input_particle_definition
        if self.use_gpu():
            self.context = xo.ContextCupy()
        else:
            self.context = xo.ContextCpu()
            self.context.allow_kernel_compilation = True
        self.grids = GetGrids()

    def use_gpu(self) -> bool:
        """
        Whether to build the tracker on the GPU.

        ``tracking: {context: auto | cpu | gpu}``, else the environment variable
        ``SIMBA_XSUITE_CONTEXT``, else ``auto``: the GPU if ``cupy`` imports. A GPU
        context compiles a CUDA kernel for the whole line, which for a ring of
        a few hundred elements can take minutes and many GB of memory, so a CPU
        run can be asked for.

        Returns
        -------
        bool
        """
        tracking = (self.file_block or {}).get("tracking") or {}
        choice = str(tracking.get("context", os.environ.get("SIMBA_XSUITE_CONTEXT", "auto"))).lower()
        if choice not in ("auto", "cpu", "gpu"):
            warn(f"Xsuite context '{choice}' is not one of auto, cpu, gpu; using auto.")
            choice = "auto"
        if choice == "gpu" and not has_cupy:
            warn("Xsuite was asked for the GPU but cupy is not installed; using the CPU.")
        return has_cupy and choice != "cpu"

    @classmethod
    def native_time_scale(cls, beta0: float) -> float:
        """``zeta = -beta0 c (t - reference_time)``."""
        return -beta0 * speed_of_light


    def write_elements(self) -> None:
        """Build :attr:`line` from the section, install monitors and set :attr:`names`."""
        import xtrack as xt
        self.env = xt.Environment()
        particle_ref = xt.Particles(
            p0c=[self.reference_p0c],
            mass0=self.rest_energy,
            q0=self.reference_charge,
            zeta=0.0,
        )
        beam_length = len(self.global_parameters["beam"].x.val)
        with warnings.catch_warnings():
            # LAURA writes no wakes to Xsuite, but install_wakes adds them (and warns for any it can't)
            warnings.filterwarnings("ignore", message="Xsuite is written without structure wakefields")
            self.line = self.section.to_xsuite(
                beam_length,
                env=self.env,
                particle_ref=particle_ref,
                save=True,
                turns=self.turns,
                # only when asked: LAURA 1.1.9 and before have no field_maps here
                **({"field_maps": True} if self.field_maps else {}),
            )
        self.install_monitors(beam_length)
        self.names = self.line.element_names

    def install_monitors(self, num_particles: int) -> None:
        """
        Add a ``ParticlesMonitor`` at every screen and marker that :meth:`writes_output`, recording every pass.

        Parameters
        ----------
        num_particles: int
            Particles in the beam
        """
        import xtrack as xt
        for elem in self.screens_and_markers_and_bpms:
            if elem.name in self.line.element_dict and self.writes_output(elem.name):
                self.line.element_dict[elem.name] = xt.ParticlesMonitor(
                    num_particles=num_particles,
                    start_at_turn=0,
                    stop_at_turn=self.turns * self.passes_per_turn,
                )

    @property
    def space_charge(self) -> bool:
        """
        Whether the beam is tracked with space charge: ``3d``, as Ocelot reads it::

            files:
              LINE:
                code: xsuite
                charge: {space_charge_mode: 3d}

        Any other mode but off is warned about in :meth:`preProcess`.
        """
        return self.space_charge_mode == "3d" and self.track_beam

    @property
    def space_charge_resize(self) -> bool:
        """
        ``charge: space_charge_resize``: re-size every space-charge grid from a
        pass *with* space charge, before tracking::

            charge: {space_charge_mode: 3d, space_charge_resize: true}

        The grids are otherwise sized from a pass without it
        (:class:`~simba.exceptions.SpaceChargeOffGridWarning`). Off by default.
        """
        charge = self.file_block.get("charge") or {}
        value = charge.get("space_charge_resize", False)
        if isinstance(value, str):
            return value.strip().lower() in ("true", "yes", "on", "1")
        return bool(value)

    @property
    def ibs(self) -> str | None:
        """
        ``charge: ibs``: an intrabeam-scattering kick once a pass, for a periodic line
        tracked over turns (:meth:`install_ibs`): ``kinetic``, or the analytical kick
        from ``nagaitsev`` or ``bjorken-mtingwa`` growth rates (above transition only)::

            charge: {ibs: kinetic, ibs_update_every: 10, ibs_slices: 50}

        Its rates are recomputed from the beam every ``ibs_update_every`` passes (1 by
        default), with the line density in ``ibs_slices`` bins (50). Off by default.
        """
        model = ((self.file_block or {}).get("charge") or {}).get("ibs")
        model = str(model).strip().lower() if model else ""
        return model if model not in ("", "off", "none", "false") else None

    def install_ibs(self) -> None:
        """Put the :attr:`ibs` kick at the start of :attr:`line`, configured from its 4D twiss."""
        import xfields as xf

        if not self.periodic or self.turns * self.passes_per_turn < 2:
            warn(f"Line '{self.objectname}': Xsuite's IBS kick needs a periodic line tracked over turns; it is not applied.")
            return
        charge = self.file_block.get("charge") or {}
        slices = int(charge.get("ibs_slices", 50))
        model = self.ibs
        if model not in ("kinetic", "nagaitsev", "bjorken-mtingwa", "b&m"):
            warn(f"Line '{self.objectname}': IBS model '{model}' is not one of kinetic, nagaitsev, bjorken-mtingwa; it is not applied.")
            return
        if model != "kinetic" and self.line.twiss(method="4d").slip_factor < 0:
            warn(f"Line '{self.objectname}': the {model} IBS kick holds only above transition, which this ring is below; the kinetic kick is used instead.")
            model = "kinetic"
        if model == "kinetic":
            kick = xf.IBSKineticKick(num_slices=slices)
        else:
            kick = xf.IBSAnalyticalKick(formalism=model, num_slices=slices)
        # the line method is a deprecated alias of this from xtrack 0.111.2
        self.line.xfields.ibs_configure(
            element=kick, name="simba_ibs", at=0.0, update_every=int(charge.get("ibs_update_every", 1)),
        )
        self.names = self.line.element_names

    @property
    def single_particle_line(self):
        """:attr:`line` without collective elements, for single-particle tracking (orbit, DA, FMA)."""
        if self.line.iscollective:
            return self.line._get_non_collective_line()
        return self.line

    def install_wakes(self) -> None:
        """
        Put an xwakes wake at the exit of each element with an active wake,
        scaled by :func:`~laura.translator.converters.base.wake_weight`.
        """
        import xtrack as xt

        if not any(
            getattr(e.simulation, "wakefield_enable", True) and e.name in self.line.element_dict
            for e in self.wakefields_and_cavity_wakefields
        ):
            return
        try:
            import xwakes  # noqa: F401
        except ImportError:
            warn(f"Line '{self.objectname}': Xsuite wakes need xwakes (pip install xwakes); they are dropped.")
            return
        placed = {}
        table = self.line.get_table()
        for name, (field, weight) in self.wake_tables("Xsuite").items():
            if name not in self.line.element_dict:
                continue
            exit_s = float(table["s_end", name])
            placed[f"{name}_wake"] = (exit_s, _Wake(field, weight, self.wake_slices))
        env = self.line.env
        for name in placed:
            env.new(name, xt.Marker)
        self.line.insert([env.place(name, at=s) for name, (s, _) in placed.items()])
        for name, (_, wake) in placed.items():
            self.line.element_dict[name] = wake
        self.names = self.line.element_names

    def install_space_charge(self) -> None:
        """
        Put a space-charge kick every :attr:`space_charge_step` metres of :attr:`line`.

        Grids are sized from one pass of a beam sample without space charge
        (again with it, if :attr:`space_charge_resize`).
        """
        import xtrack as xt

        length = self.line.get_length()
        count = max(1, int(np.ceil(length / self.space_charge_step - 1e-9)))
        step = length / count
        names = [f"simba_space_charge_{i}" for i in range(count)]
        env = self.line.env
        for name in names:
            env.new(name, xt.Marker)
        self.line.insert(
            [env.place(name, at=(i + 0.5) * step) for i, name in enumerate(names)]
        )
        self.names = self.line.element_names
        half_widths = self.space_charge_half_widths(set(names))
        self.line.build_tracker(_context=self.context, compile=False)
        buffer = self.line._buffer
        self.line.discard_tracker()
        self._install_space_charge_grids(half_widths, step, buffer)
        if self.space_charge_resize:
            half_widths = self.space_charge_half_widths(
                set(names), with_space_charge=True
            )
            self._install_space_charge_grids(half_widths, step, buffer)

    def _install_space_charge_grids(
        self, half_widths: dict, step: float, buffer: Any
    ) -> None:
        """
        Put a ``SpaceCharge3D`` at every kick in ``half_widths``, replacing whatever is there.

        Parameters
        ----------
        half_widths: dict
            ``{kick: (x, y, zeta)}``, from :meth:`space_charge_half_widths`
        step: float
            Length each kick stands for, in m
        buffer: xobjects buffer
            The line's buffer
        """
        import xfields as xf
        import xobjects as xo

        n = self.grids.get_grid_sizes(len(self.pin.x))
        hz = max((width[2] for width in half_widths.values()), default=0.0)
        ladder = 1.25
        buckets = {}
        for name, (hx, hy, _) in half_widths.items():
            # widths rounded up a rung of the ladder, so neighbours share a grid
            key = tuple(
                int(np.ceil(np.log(max(h, 1e-9)) / np.log(ladder))) for h in (hx, hy)
            )
            buckets.setdefault(key, []).append(name)
        for (kx, ky), members in buckets.items():
            hx, hy = ladder**kx, ladder**ky
            pic = xf.SpaceCharge3D(
                _buffer=buffer,
                length=step,
                update_on_track=True,
                apply_z_kick=self.pic_solver == "FFTSolver3D",
                x_range=(-hx, hx),
                y_range=(-hy, hy),
                z_range=(-max(hz, 1e-9), max(hz, 1e-9)),
                nx=n,
                ny=n,
                nz=n,
                solver=self.pic_solver,
                gamma0=float(self.line.particle_ref.gamma0[0]),
                fftplan=self._space_charge_fftplan(n) if isinstance(self.context, xo.ContextCpu) else None,
            )
            # the copies go in the same buffer, which cannot move once used
            pic._buffer.grow(10 * 1024**2)
            for name in members:
                self.line.element_dict[name] = pic.copy(_buffer=buffer)

    def _space_charge_fftplan(self, n: int):
        """A numpy FFT plan for :attr:`pic_solver` on a grid of ``n`` cells a side."""
        from xobjects.context_cpu import FFTCpu

        shape, axes = {
            "FFTSolver3D": ((2 * n, 2 * n, 2 * n), (0, 1, 2)),
            "FFTSolver2p5D": ((2 * n, 2 * n, n), (0, 1)),
            "FFTSolver2p5DAveraged": ((2 * n, 2 * n), (0, 1)),
        }[self.pic_solver]
        return FFTCpu(np.zeros(shape, dtype=complex, order="F"), axes=axes, threads=0)

    def space_charge_half_widths(
        self, kicks: set, sample: int = 10000, with_space_charge: bool = False
    ) -> dict:
        """
        Beam half-widths at each space-charge kick, from one pass of a sample of :attr:`pin`.

        Parameters
        ----------
        kicks: set
            Names of the kicks
        sample: int
            Most particles to walk
        with_space_charge: bool
            Apply the installed kicks, with weights scaled up to the whole beam's charge

        Returns
        -------
        dict
            ``{kick: (x, y, zeta)}``: :attr:`space_charge_sigmas` rms sizes
            beyond the beam's centre, from zero. Kicks no live particle reaches are absent.
        """
        import xtrack as xt

        stride = max(1, int(np.ceil(len(self.pin.x) / sample)))
        keep = np.zeros(len(self.pin.x), dtype=bool)
        keep[::stride] = True
        particles = self.pin.filter(keep)
        if with_space_charge:
            particles.weight *= float(np.sum(self.pin.weight)) / float(
                np.sum(particles.weight)
            )
        recentre = self.turns * self.passes_per_turn == 1
        self.line.build_tracker(_context=self.context)
        widths = {}
        try:
            for element, name in zip(self.line.elements, self.line.element_names):
                if recentre:
                    # as run() does, one pass at a time
                    particles.zeta -= particles.zeta.mean()
                if name in kicks:
                    here = _to_cpu(particles)
                    alive = np.asarray(here.state) > 0
                    if alive.any():
                        widths[name] = tuple(
                            abs(np.mean(values)) + sigmas * np.std(values)
                            for values, sigmas in zip(
                                (np.asarray(getattr(here, coord))[alive]
                                 for coord in ("x", "y", "zeta")),
                                self.space_charge_sigmas,
                            )
                        )
                    if with_space_charge:
                        self._track_element(element, particles)
                elif not isinstance(element, xt.ParticlesMonitor):
                    element.track(particles, increment_at_element=True)
        finally:
            self.line.discard_tracker()
        return widths

    def check_space_charge_grids(self, particles, tolerance: float = 1e-3) -> None:
        """
        Warn if more than ``tolerance`` of the beam leaving the line is outside
        the last space-charge grid.

        Parameters
        ----------
        particles: xtrack.Particles
            The beam at the end of the line
        tolerance: float
            Fraction of the beam allowed off the grid
        """
        import xfields as xf

        kicks = [e for e in self.line.elements if isinstance(e, xf.SpaceCharge3D)]
        alive = np.asarray(particles.state) > 0
        if not kicks or not alive.any():
            return
        fieldmap = kicks[-1].fieldmap
        outside = np.zeros(int(alive.sum()), dtype=bool)
        for coord, grid in (("x", fieldmap.x_grid), ("y", fieldmap.y_grid), ("zeta", fieldmap.z_grid)):
            values = np.asarray(getattr(particles, coord))[alive]
            outside |= (values < grid[0]) | (values > grid[-1])
        fraction = float(np.mean(outside))
        if fraction > tolerance:
            warn(exceptions.SpaceChargeOffGridWarning(self.objectname, fraction))

    def write(self) -> None:
        """Build the line via :meth:`writeElements`."""
        self.write_elements()

    def pre_process(self) -> None:
        """Load the input beam, convert it to Xsuite and check the space-charge mode."""
        super().pre_process()
        prefix = self.get_prefix()
        prefix = prefix if self.track_beam else prefix + self.particle_definition
        self.load_input_beam(prefix, self.particle_definition)
        self.reference_start = (self.reference_t0, self.entrance_s, self.reference_p0c)
        self.hdf5_to_json(prefix)
        mode = self.space_charge_mode
        if mode not in self.space_charge_modes_off + ("3d",):
            warn(exceptions.SpaceChargeModeWarning(self.objectname, "Xsuite", mode, "'3d'"))

    def hdf5_to_json(self, prefix: str = "", write: bool = True) -> None:
        """
        Convert the input beam to Xsuite and set :attr:`pin`.

        Parameters
        ----------
        prefix: str
            Unused
        write: bool
            Also save it as ``<particle_definition>.xsuite.json``
        """
        xsuitebeamfilename = os.path.join(
            self.global_parameters["master_subdir"],
            f"{os.path.basename(self.particle_definition)}.xsuite.json",
        )
        self.pin = rbf.Beam.write_xsuite_beam_file(
            self.global_parameters["beam"],
            xsuitebeamfilename,
            write=write,
            s_start=self.entrance_s,
            p0c=self.reference_p0c,
            t0=self.reference_t0,
            context=self.context,
        )

    def insert_reference_energy_increases(self) -> None:
        """Insert an ``xtrack.ReferenceEnergyIncrease`` ahead of every cavity in :attr:`line`."""
        import xtrack as xt
        from xtrack import Cavity, ReferenceEnergyIncrease

        if any(isinstance(e, ReferenceEnergyIncrease) for e in self.line.elements):
            return
        new_elements, new_names = [], []
        mass0 = float(self.line.particle_ref.mass0)
        p0c = float(self.line.particle_ref.p0c[0])
        for el, name in zip(self.line.elements, self.line.element_names):
            if isinstance(el, Cavity):
                on_crest_phase = el.phase + el.lag * np.pi / 180
                energy = np.hypot(p0c, mass0) + el.voltage * np.sin(on_crest_phase)
                p0c_after = np.sqrt(energy**2 - mass0**2)
                new_elements.append(
                    xt.ReferenceEnergyIncrease(Delta_p0c=p0c_after - p0c)
                )
                p0c = p0c_after
                new_names.append(f"{name}_p0c")
            new_elements.append(el)
            new_names.append(name)
        particle_ref = self.line.particle_ref
        self.line = xt.Line(elements=new_elements, element_names=new_names)
        self.line.particle_ref = particle_ref
        self.names = self.line.element_names

    def set_linac_clock(self) -> None:
        """
        :attr:`linac_clock`: the reference's time of flight, element by element. Each
        ``ReferenceEnergyIncrease`` step is gained along its nearest cavity, linearly: LAURA's line
        crosses a cavity at a mean momentum between two steps, then its ``ZetaShift`` puts the bunch
        back on that ramp.
        """
        from xtrack import Cavity, ReferenceEnergyIncrease

        mass = float(self.line.particle_ref.mass0)
        s = np.asarray(self.line.get_table().s)  # every element's entrance, then the line's end
        steps = [e.Delta_p0c if isinstance(e, ReferenceEnergyIncrease) else 0.0 for e in self.line.elements]
        gains = np.diff(np.hypot(self.reference_start[2] + np.cumsum([0.0, *steps]), mass))
        cavities = [i for i, e in enumerate(self.line.elements) if isinstance(e, Cavity)]
        # nearest by index; a cavity sliced into thin kicks would gain at one of them
        for i in np.flatnonzero(gains) if cavities else []:
            gain, gains[i] = gains[i], 0.0
            gains[min(cavities, key=lambda j: abs(j - i))] += gain
        self.linac_clock = reference_clock(np.diff(s), gains, mass, self.reference_start)

    @property
    def revolution_period(self) -> float:
        """
        Seconds per turn: ``passes_per_turn * line_length / (beta0 * clight)``.

        ``t_turn_s`` advances by one *pass* per Xsuite turn, hence the superperiod factor.
        """
        from ...modules.constants import speed_of_light

        beta0 = float(np.atleast_1d(self.line.particle_ref.beta0)[0])
        pass_time = self.line.get_length() / (beta0 * speed_of_light)
        return self.passes_per_turn * pass_time

    def bind_programs(self) -> None:
        """Bind each programmed element's attribute to a function of ``t_turn_s``, once before tracking."""
        import xtrack as xt

        if not self.programs:
            return
        period = self.revolution_period
        clock = self.ramp_clock(self.line.get_length())
        bound = False
        for program in self.programs:
            element = self.line.element_dict.get(program.element)
            attribute = self.program_attribute(
                program, None if element is None else type(element).__name__
            )
            if attribute is None:
                continue
            sign = self.program_signs.get(attribute, 1.0) if not program.parameter else 1.0
            *path, last = attribute.replace("]", "").split("[")
            target = self.line.element_refs[program.element]
            lattice = element
            for piece in path:
                target = target[int(piece)] if piece.isdigit() else getattr(target, piece)
                lattice = lattice[int(piece)] if piece.isdigit() else getattr(lattice, piece)
            lattice = lattice[int(last)] if last.isdigit() else getattr(lattice, last)
            times, values = program.time_knots(
                period, clock=clock, before=sign * float(lattice)
            )
            name = f"{program.element}_simba_program"
            self.line.functions[name] = xt.FunctionPieceWiseLinear(
                x=times, y=[sign * value for value in values]
            )
            expression = self.line.functions[name](self.line.vars["t_turn_s"])
            if last.isdigit():
                target[int(last)] = expression
            else:
                setattr(target, last, expression)
            bound = True
        if bound:
            self.line.enable_time_dependent_vars = True

    def native_rf_slip(self, frequency, s, pass_length, beta0) -> np.ndarray:
        """
        Re-phased every pass, but newer Xtrack times a ramped reference by the
        ``EnergyProgram`` clock, not its own speed: it reaches each pass late by
        ``tau``, and the cavity sees ``-2 pi f tau``.
        """
        from ...modules.energy_ramp import wrap_phase

        slip = super().native_rf_slip(frequency, s, pass_length, beta0)
        try:
            from xtrack.track_flags import flag_mapping
        except ImportError:
            return slip
        clock = self.ramp_clock(pass_length)
        if clock is None or "XS_FLAG_USE_TIME_BASED_ZETA_UPDATE" not in flag_mapping:
            return slip
        beta0 = np.asarray(beta0, dtype=float)
        late = np.diff(clock.times)[: len(beta0) - 1] - pass_length / (
            beta0[:-1] * speed_of_light
        )
        tau = np.concatenate(([0.0], np.cumsum(late)))
        return wrap_phase(slip - 2 * np.pi * frequency * tau)

    def bind_rf_phases(self) -> None:
        """
        Add a per-pass staircase in ``t_turn_s`` to each cavity's ``phase``.

        Xsuite re-phases cavities to the reference every pass; the staircase makes them run
        as :attr:`rf_mode` asks (see
        :meth:`~simba.framework_objects.FrameworkLattice.rf_phase_corrections`).
        """
        import xtrack as xt

        corrections = self.rf_phase_corrections()
        if not corrections:
            return
        passes = self.turns * self.passes_per_turn
        clock = self.ramp_clock(self.line.get_length())
        if clock is not None:
            starts = np.asarray(clock.times[:passes], dtype=float)
        else:
            starts = np.arange(passes) * self.revolution_period / self.passes_per_turn
        for name, correction in corrections.items():
            if name not in self.line.element_dict:
                warn(
                    f"Line '{self.objectname}' moves the RF phase of '{name}', "
                    "which is not in the Xsuite line. It runs as given."
                )
                continue
            times, shifts = self.pass_staircase(starts, self.rf_phase_shifts(correction))
            function = f"{name}_simba_rf_phase"
            self.line.functions[function] = xt.FunctionPieceWiseLinear(
                x=times, y=shifts
            )
            phase = self.line.element_refs[name].phase
            base = phase._expr if phase._expr is not None else float(self.line[name].phase)
            self.line.element_refs[name].phase = base + self.line.functions[function](
                self.line.vars["t_turn_s"]
            )
        self.line.enable_time_dependent_vars = True

    def bind_ramp(self) -> None:
        """
        Give the line an ``xt.EnergyProgram`` holding :attr:`ramp`, one knot per pass.

        Knot times come from :meth:`~simba.framework_objects.FrameworkLattice.ramp_clock`.
        """
        import xtrack as xt

        if not self.ramped:
            return
        clock = self.ramp_clock(self.line.get_length())
        self.line.energy_program = xt.EnergyProgram(
            t_s=np.asarray(clock.times),
            p0c=self.ramp.p0c_per_pass(
                self.turns, self.rest_energy, self.passes_per_turn
            ),
        )

    def run(self) -> None:
        """Track the beam and set :attr:`tws` and :attr:`pout`."""
        if not self.fixed_reference:
            self.insert_reference_energy_increases()
        self.bind_ramp()
        if self.space_charge:
            self.install_space_charge()
        if self.wakefield_enable and self.track_beam:
            self.install_wakes()
        self.line.build_tracker(_context=self.context)
        if not self.fixed_reference:
            self.set_linac_clock()
        if self.ibs and self.track_beam:
            self.install_ibs()  # before radiation, as it twisses the line
        if self.radiation not in (None, "off"):
            self.line.configure_radiation(model=self.radiation)
        self.line.freeze_energy(state=False, force=True)
        self.line.config["FREEZE_VAR_zeta"] = False
        self.bind_programs()
        self.bind_rf_phases()
        if self.line.energy_program is not None:
            self.line.enable_time_dependent_vars = True
        self.reference_at_start = self.line.particle_ref.copy()
        self.zeta_lag = {}
        self._closed_orbit = None
        # Particles.copy(), not deepcopy: deepcopy also copies a GPU context, which the
        # line's elements then refuse ("Incompatible context for argument `particles`")
        pin = self.pin.copy()

        passes = self.turns * self.passes_per_turn
        if passes > 1:
            import xtrack as xt
            self.end_monitor = xt.ParticlesMonitor(
                _context=self.context, num_particles=len(pin.x), start_at_turn=0, stop_at_turn=passes
            )
            self.line.track(pin, num_turns=passes, turn_by_turn_monitor=self.end_monitor)
            self.end_monitor = _to_cpu(self.end_monitor)
            self.pout = _to_cpu(pin)
            self.check_space_charge_grids(self.pout)
            self.collect_beam_data(pin.copy())  # tracks, so on the line's context
            self.tws = self._twiss()
            return

        lag = 0.0
        for el, name in zip(self.line.elements, self.line.element_names):
            shift = float(pin.zeta.mean())
            pin.zeta -= shift  # Center zeta (numpy or cupy)
            lag -= shift / (float(pin.beta0[0]) * speed_of_light)
            self.zeta_lag[name] = lag
            self._track_element(el, pin)  # Track in-place
            self.beam_data.update({name: self.bunch_statistics(pin)})
        self.zeta_lag[self.end_name] = lag
        self.beam_data.update({"_end_point": self.bunch_statistics(pin)})
        self.pout = _to_cpu(pin)
        self.check_space_charge_grids(self.pout)
        self.tws = self._twiss()

    @staticmethod
    def _track_element(element, particles) -> None:
        """Track ``particles`` through one element, in place. A collective
        element (space charge) takes no ``increment_at_element``."""
        if getattr(element, "iscollective", False):
            element.track(particles)
        else:
            element.track(particles, increment_at_element=True)

    def bunch_statistics(self, particles) -> dict:
        """Tracked (not ``line.twiss()``) bunch statistics at one point, for the twiss file.

        Parameters
        ----------
        particles: xtrack.Particles
            Distribution at one point in the line

        Returns
        -------
        dict
            One row of :attr:`beam_data`
        """
        particles = _to_cpu(particles)
        # lost particles keep the coordinates where they were lost
        if np.any(np.asarray(particles.state) <= 0):
            particles = particles.filter(particles.state > 0)
        return {
            'mean_x': np.mean(particles.x),
            'mean_y': np.mean(particles.y),
            'sigma_x': np.std(particles.x),
            'sigma_px': np.std(particles.px),
            'sigma_y': np.std(particles.y),
            'sigma_py': np.std(particles.py),
            'sigma_zeta': np.std(particles.zeta),
            'sigma_delta': np.std(particles.delta),
            'momentum': np.mean(particles.energy) - particles.mass0,
            'emit_xn': np.mean(
                self.compute_norm_emit(particles.x, particles.px, particles)
            ),
            'emit_yn': np.mean(
                self.compute_norm_emit(particles.y, particles.py, particles)
            ),
            'emit_xn_corrected': np.mean(
                self.compute_norm_emit_corrected(
                    particles.x, particles.px, particles
                )
            ),
            'emit_yn_corrected': np.mean(
                self.compute_norm_emit_corrected(
                    particles.y, particles.py, particles
                )
            ),
        }

    def collect_beam_data(self, particles) -> None:
        """Fill :attr:`beam_data` by walking ``particles`` down the line.

        Parameters
        ----------
        particles: xtrack.Particles
            A copy of the beam entering the pass
        """
        stats = None
        for el, name in zip(self.line.elements, self.line.element_names):
            self._track_element(el, particles)
            stats = self.bunch_statistics(particles)
            self.beam_data.update({name: stats})
        if stats is not None:
            self.beam_data.update({"_end_point": stats})

    def _twiss(self):
        """
        Twiss the line as at turn 1: periodic if :attr:`periodic`, else from the beam's twiss.

        Returns
        -------
        xtrack.TwissTable
        """
        model = self.line._radiation_model
        if model in ("quantum", "quantum-kick"):
            self.line.configure_radiation(model="mean")
            try:
                return self._twiss()
            finally:
                self.line.configure_radiation(model=model)
        dependent = self.line.enable_time_dependent_vars
        if not dependent:
            return self._twiss_now()
        self.line.enable_time_dependent_vars = False
        self.line.vars["t_turn_s"] = 0.0
        if self.reference_at_start is not None:
            self.line.particle_ref = self.reference_at_start.copy()
        try:
            return self._twiss_now()
        finally:
            self.line.enable_time_dependent_vars = dependent

    def _twiss_now(self):
        """:meth:`_twiss`, on the line as it stands."""
        kwargs = {
            "compute_R_element_by_element": False,
            "method": "6d",
            "freeze_energy": False,
        }
        if self.periodic:
            if not self.rf_voltage:
                kwargs.update(method="4d")
                kwargs.pop("freeze_energy")
                return self.line.twiss(**kwargs)
            try:
                return self.line.twiss(**kwargs)
            except Exception as error:
                # a cavity at an unstable phase (the wrong side of transition, say)
                # has no 6D periodic solution; the transverse optics still exist
                warn(
                    f"Line '{self.objectname}': Xsuite found no 6D periodic solution "
                    f"({error}); the RF is probably not longitudinally stable, so "
                    "check the cavity phase against transition. Falling back to the "
                    "4D solution: no longitudinal quantities."
                )
                kwargs.update(method="4d")
                kwargs.pop("freeze_energy")
                return self.line.twiss(**kwargs)
        return self.line.twiss(
            betx=self.global_parameters["beam"].twiss.beta_x.val,
            alfx=self.global_parameters["beam"].twiss.alpha_x.val,
            bety=self.global_parameters["beam"].twiss.beta_y.val,
            alfy=self.global_parameters["beam"].twiss.alpha_y.val,
            **kwargs,
        )

    def track_reference_particle(self) -> dict:
        """
        Track one particle launched just off the closed orbit, sampled after each turn.

        Returns
        -------
        dict
            ``x``/``px``/``y``/``py``, each of length :attr:`turns`.
        """
        import xtrack as xt

        orbit = self.read_closed_orbit()
        if orbit is None:
            orbit = np.zeros(6)
        nudge = float((self.da_settings or {}).get("x_max", 1e-3)) / 100.0
        particles = self.line.build_particles(
            x=np.array([orbit[0] + nudge]),
            px=np.array([orbit[1]]),
            y=np.array([orbit[2] + nudge]),
            py=np.array([orbit[3]]),
        )
        passes = self.turns * self.passes_per_turn
        monitor = xt.ParticlesMonitor(
            _context=self.context,
            start_at_turn=0,
            stop_at_turn=passes,
            num_particles=1,
        )
        self.single_particle_line.track(
            particles, num_turns=passes, turn_by_turn_monitor=monitor
        )
        stride = self.passes_per_turn
        return {
            name: np.append(
                np.asarray(getattr(monitor, name))[0][stride::stride],
                float(np.atleast_1d(getattr(particles, name))[0]),
            )
            for name in ("x", "px", "y", "py")
        }

    def _da_particles(self, points=None):
        """One particle per ``(x, y)`` start; the :meth:`da_grid` by default."""
        if points is None:
            xs, ys = self.da_grid()
            points = [(x, y) for y in ys for x in xs]
        grid_x, grid_y = (np.array(v, dtype=float) for v in zip(*points))
        return grid_x, grid_y, self.line.build_particles(x=grid_x, y=grid_y)

    def run_dynamic_aperture(self) -> list:
        """
        Track one particle per point of :meth:`da_rays` in a single call and record survival.

        Returns
        -------
        list
            ``(x, y, turns_survived)`` per start.
        """
        grid_x, grid_y, particles = self._da_particles(self.da_rays())
        self.single_particle_line.track(
            particles, num_turns=self.turns * self.passes_per_turn
        )
        order = np.argsort(particles.particle_id)
        turns = np.asarray(particles.at_turn)[order] // self.passes_per_turn
        self.dynamic_aperture = [
            (float(x), float(y), int(turn))
            for x, y, turn in zip(grid_x, grid_y, turns)
        ]
        return self.dynamic_aperture

    def run_frequency_map(self) -> list:
        """
        Tune footprint over the aperture grid, from turn-by-turn monitor data.

        Returns
        -------
        list
            ``(x, y, tune_x, tune_y, diffusion)`` per surviving grid point.
        """
        import xtrack as xt

        grid_x, grid_y, particles = self._da_particles()
        passes = self.turns * self.passes_per_turn
        monitor = xt.ParticlesMonitor(
            _context=self.context,
            start_at_turn=0,
            stop_at_turn=passes,
            num_particles=len(grid_x),
        )
        self.single_particle_line.track(
            particles, num_turns=passes, turn_by_turn_monitor=monitor
        )
        stride = self.passes_per_turn
        coords = [np.asarray(getattr(monitor, k))[:, ::stride] for k in ("x", "px", "y", "py")]
        # tracking moves lost particles to the end; the monitor is by id
        state = np.asarray(particles.state)[np.argsort(particles.particle_id)]
        return self._footprint(
            (grid_x[i], grid_y[i], *(c[i] for c in coords))
            for i in range(len(grid_x))
            if int(state[i]) > 0
        )

    def run_touschek_lifetime(
        self, markers: int = 20, events: int = 10000, acceptance_turns: int = 512,
        delta_limit: float = 0.1, delta_step: float = 0.002, seed: int | None = None,
    ):
        """
        Touschek lifetime of the input bunch, by xfields' Monte Carlo (Xiao and Borland,
        as elegant's ``touschekScatter``), on a copy of :attr:`single_particle_line`.

        ``markers`` Touschek markers sit evenly round the ring; the local momentum acceptance
        at each is found by ``acceptance_turns`` turns of tracking over ``±delta_limit`` in steps
        of ``delta_step``; ``events`` scattered particles from each are tracked :attr:`turns`
        turns. The emittances (dispersion removed), bunch length, energy spread and population
        are the input beam's. CPU-only. Needs RF, and apertures to bound the acceptance.

        Returns
        -------
        xfields.TouschekResult | None
            ``lifetime_tracking`` [s], from the particles lost, and ``lifetime_scattering``,
            the lower limit from the scattering rate alone. Also kept as :attr:`touschek`.
        """
        if not self.rf_voltage:
            warn(f"Line '{self.objectname}': a Touschek lifetime needs RF (a 6D closed orbit); none is run.")
            return None
        import xobjects as xo
        from xfields.line_tools import XfieldsLineAPI

        if not hasattr(XfieldsLineAPI, "touschek"):
            warn(f"Line '{self.objectname}': a Touschek lifetime needs xsuite >= 0.66.1 (xfields >= 0.27.5); none is run.")
            return None

        # on the CPU: xfields' Touschek kernels do not compile for CUDA (stdint.h)
        line = self.single_particle_line.copy(_context=xo.ContextCpu())
        line.build_tracker(_context=xo.ContextCpu())
        line.enable_time_dependent_vars = False
        line.vars["t_turn_s"] = 0.0
        if self.reference_at_start is not None:
            line.particle_ref = self.reference_at_start.copy()
        length = line.get_length()
        touschek = line.xfields.touschek
        names = touschek.install_markers(at=[(i + 1) * length / markers for i in range(markers)])
        try:
            twiss = line.twiss(method="6d")
        except Exception as error:
            warn(
                f"Line '{self.objectname}': a Touschek lifetime needs stable longitudinal motion, "
                f"and Xsuite found no 6D periodic solution ({error}); check the cavity phase "
                "against transition. None is run."
            )
            return None
        beam = _to_cpu(self.pin)
        beam = beam.filter(beam.state > 0)
        nemitt_x = float(np.mean(self.compute_norm_emit_corrected(beam.x, beam.px, beam)))
        nemitt_y = float(np.mean(self.compute_norm_emit_corrected(beam.y, beam.py, beam)))
        acceptance = line.get_local_momentum_acceptance(
            elements=names, twiss=twiss, n_turns=acceptance_turns, nemitt_x=nemitt_x, nemitt_y=nemitt_y,
            delta_negative_limit=-delta_limit, delta_positive_limit=delta_limit, delta_step_size=delta_step,
        )
        widest = np.maximum(-np.asarray(acceptance.delta_neg), np.asarray(acceptance.delta_pos))
        if np.any(widest >= delta_limit - delta_step / 2):
            warn(
                f"Line '{self.objectname}': the momentum acceptance reaches the ±{delta_limit} scanned "
                "at some markers, so the ring's apertures do not bound it; no Touschek lifetime is run."
            )
            return None
        touschek.configure(
            local_momentum_acceptance=acceptance, nemitt_x=nemitt_x, nemitt_y=nemitt_y,
            sigma_z=float(np.std(beam.zeta)), sigma_delta=float(np.std(beam.delta)),
            bunch_intensity=float(np.sum(beam.weight)), n_scattering_events=events,
            seed=seed, twiss=twiss, verbose=False,
        )
        # xfields draws pairs until enough scatter out of the acceptance, never giving up: leave
        # out markers where no pair in its sampled box can, as they lose nothing
        gamma0 = float(line.particle_ref.gamma0[0])
        reachable = []
        for name in names:
            m = line.element_dict[name]
            spread = m.nz * m.sigma_delta
            px = m.nx * np.sqrt(m.gemitt_x * (1 + m.alfx**2) / m.betx) + abs(m.dpx) * spread
            py = m.ny * np.sqrt(m.gemitt_y * (1 + m.alfy**2) / m.bety) + abs(m.dpy) * spread
            reach = 2 * (gamma0 * np.hypot(np.hypot(px, py), spread / gamma0) + spread)
            if min(-m.delta_neg, m.delta_pos) < reach:
                reachable.append(name)
        if not reachable:
            warn(
                f"Line '{self.objectname}': the bunch is too cold for a Touschek scattering to throw a "
                "particle out of the momentum acceptance anywhere; its Touschek lifetime is unbounded. "
                "None is run."
            )
            return None
        self.touschek = touschek.run(n_turns=self.turns * self.passes_per_turn, at=reachable)
        return self.touschek

    def find_closed_orbit(self):
        """
        ``line.find_closed_orbit()``, once a run. Without RF there is no
        longitudinal closed orbit: the 6D search fails or settles on a
        spurious ``delta``, so the orbit comes from the 4D twiss.
        """
        if self._closed_orbit is None:
            if self.rf_voltage:
                self._closed_orbit = self.line.find_closed_orbit()
            else:
                self._closed_orbit = self.line.twiss(method="4d").particle_on_co.copy(
                    _context=self.context
                )
        return self._closed_orbit

    def read_closed_orbit(self):
        """:meth:`find_closed_orbit`, already called for the one-turn map."""
        try:
            orbit = _to_cpu(self.find_closed_orbit())
        except Exception as error:
            warn(f"Xsuite found no closed orbit for {self.objectname}: {error}")
            return None
        return np.array(
            [
                float(np.atleast_1d(getattr(orbit, name))[0])
                for name in ("x", "px", "y", "py", "zeta", "delta")
            ]
        )

    def read_optics_summary(self) -> dict:
        """Xsuite reports all four off the periodic twiss directly."""
        if self.tws is None:
            return {}
        keys = {
            "tune_x_total": "qx",
            "tune_y_total": "qy",
            "chromaticity_x": "dqx",
            "chromaticity_y": "dqy",
        }
        summary = {}
        for name, attribute in keys.items():
            value = getattr(self.tws, attribute, None)
            if value is not None:
                summary[name] = float(value)
        return summary

    def read_one_turn_map(self):
        """
        ``line.get_R_matrix()``, which finite-differences about the
        closed orbit.

        Returns
        -------
        numpy.ndarray | None
            The 6x6 map, or None if Xsuite could not find a closed orbit.
        """
        try:
            closed_orbit = self.find_closed_orbit()
            result = self.line.get_R_matrix(particle_on_co=closed_orbit)
            return np.asarray(result["R_matrix"], dtype=float)
        except Exception as error:
            warn(
                f"Line '{self.objectname}': Xsuite could not compute a "
                f"one-turn matrix ({error}). An unstable or unclosed lattice "
                "has no one-turn map."
            )
            return None

    def compute_norm_emit(self, coord, mom, particles):
        cov = np.cov(coord, mom)
        emit = np.sqrt(cov[0, 0] * cov[1, 1] - cov[0, 1] ** 2)
        gamma = particles.energy / particles.mass0
        beta = particles.beta0 * (1 + particles.delta.mean()) / (1 + particles.delta.mean() * particles.beta0 ** 2)
        return gamma * beta * emit

    def compute_norm_emit_corrected(self, coord, mom, particles):
        """
        Normalised emittance with the linear correlation to ``delta`` removed.

        Parameters
        ----------
        coord: np.ndarray
            x or y
        mom: np.ndarray
            px or py
        particles: xtrack.Particles
            Source of ``delta`` and the normalisation

        Returns
        -------
        float
        """
        delta = np.asarray(particles.delta)
        var_delta = np.var(delta)
        if var_delta > 0:
            coord = np.asarray(coord) - (np.cov(coord, delta)[0, 1] / var_delta) * delta
            mom = np.asarray(mom) - (np.cov(mom, delta)[0, 1] / var_delta) * delta
        return self.compute_norm_emit(coord, mom, particles)

    def post_process(self) -> None:
        """
        Write beams at every monitor and the line end, for each of :meth:`output_turns`, and the twiss CSV.
        """
        super().post_process()
        svals = {
            name: value + self.entrance_s
            for name, value in self.get_s_values(as_dict=True).items()
        }
        ends = self.end_monitor.data.to_dict() if self.end_monitor is not None else None
        for data_turn, name_turn in self.output_turns():
            turn = self.beam_turn(data_turn)
            if turn == self.turns or ends is None:
                payload = self.pout.to_dict()
            else:
                # the end of turn k is the start of the pass after it
                payload = _select_turn(ends, turn * self.passes_per_turn)
            self._write_xsuite_beam(
                payload, self.end_name, name_turn, turn,
                self.end_object.physical.middle.z, svals[self.end_name],
            )
        monitors = [
            (elem, self.line[elem.name].data.to_dict())
            for elem in self.screens_and_markers_and_bpms
            if elem.name != self.end_name
            and elem.name in self.line.element_dict
            and self.writes_output(elem.name)
        ]

        def convert(item):
            elem, data = item
            for data_turn, name_turn in self.output_turns():
                turn = self.beam_turn(data_turn)
                self._write_xsuite_beam(
                    _select_turn(data, turn * self.passes_per_turn - 1),
                    elem.name, name_turn, turn,
                    elem.physical.middle.z, svals[elem.name],
                )

        self.convert_outputs(convert, monitors)
        self._write_twiss_csv()

    def _write_xsuite_beam(
        self, payload: dict, name: str, name_turn: int | None, turn: int,
        zstart: float, s: float,
    ) -> None:
        """
        Write one beam via :meth:`write_beam_file`; the last turn's also as ``.xsuite.json``.

        Parameters
        ----------
        payload: dict
            ``Particles.to_dict()``, or one turn of a monitor's
        name: str
            Element the beam is at
        name_turn: int | None
            Turn as :meth:`output_turns` names it
        turn: int
            Turn the beam is from
        zstart: float
            z of the element
        s: float
            s of the element, in the machine
        """
        import xobjects as xo
        if turn == self.turns:
            stem = self.output_basename(name)
            rbf.xsuite.write_xsuite_json(payload, f"{self.global_parameters['master_subdir']}/{stem}.xsuite.json")
        t_reference = None
        if self.uses_reference_clock:
            t_reference = self.reference_time(s - self.entrance_s, self.last_pass(turn))
        elif self.linac_clock is not None:
            t_reference = float(np.interp(s, *self.linac_clock)) + self.zeta_lag.get(name, 0.0)
        beam = deepcopy(self.global_parameters["beam"])
        beam.read_xsuite_beam_file(
            payload, zstart=zstart, s=s, ref_index=self.ref_idx,
            t_reference=t_reference, context=xo.ContextCpu(),  # read with numpy
        )
        beam.turn = turn
        self.write_beam_file(beam, name, name_turn)

    def _write_twiss_csv(self) -> None:
        """The twiss table, with the tracked beam statistics beside it."""
        df = self.tws.to_pandas()
        # Anchor s to the lattice entrance (not the incoming beam's accumulated s),
        # as every code does.
        df["s"] += self.entrance_s
        df["z"] = self.get_z_at_s(df["s"])
        if self.beam_data:
            for k in next(iter(self.beam_data.values())):
                df[k] = [x[k] for x in self.beam_data.values()]
        df.to_csv(f'{self.global_parameters["master_subdir"]}/{self.objectname}_twiss.csv')


__getattr__ = deprecated_aliases(
    __name__,
    globals(),
    {
        "frameworkLattice": "FrameworkLattice",
        "getGrids": "GetGrids",
        "xsuiteLattice": "XsuiteLattice",
    },
)
