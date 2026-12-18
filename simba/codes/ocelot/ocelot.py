"""`Ocelot`_ backend.

.. _Ocelot: https://github.com/ocelot-collab/ocelot
"""
from simba._compat import deprecated_aliases

from ... import exceptions
from ...framework_objects import FrameworkLattice, GetGrids, wake_weight
from ...framework_helper_functions import reference_clock
from laura.translator.utils.fields import FieldMap
from ...modules.twiss.ocelot import save_ocelot_twiss_hdf
from ...modules.constants import speed_of_light
from ...modules.rf_focusing import tw1_focusing_matrix
from .bendmaps import transport_bend_maps
from .cavitymaps import stable_cavity_maps, track_turn_with_cavity_drifts
from .latticefile import fast_lattice_files
from ..madx.madx import STEP_BACK_GAP
from copy import deepcopy
from inspect import signature
import numpy as np
from numpy import array, linspace, save, interp, searchsorted, clip, pi, sqrt
import os
from yaml import safe_load

with open(
    os.path.dirname(os.path.abspath(__file__)) + "/ocelot_defaults.yaml",
) as infile:
    oceglobal = safe_load(infile)
from typing import Dict, List, Any, ClassVar, TYPE_CHECKING
from warnings import warn

if TYPE_CHECKING:
    from ocelot.cpbd.beam import Twiss
    from ocelot.cpbd.navi import Navigator
    from ocelot.cpbd.physics_proc import BeamTransform
    from ocelot.cpbd.sc import LSC, SpaceCharge


def ocelot_wake_file(subdir: str, loc: str) -> str:
    """
    The wake table LAURA wrote for Ocelot in `subdir`: ``<name>.ocelot`` (Ocelot's variant of the ASTRA table, which
    starts with ``1 0``), or ``<name>.astra`` from a LAURA that writes one table for both codes.

    Parameters
    ----------
    subdir: str
        The directory the tables are written to
    loc: str
        The field map's file, or the table that was written for it

    Returns
    -------
    str
        The table that exists; ``<name>.astra`` if neither does
    """
    stem = os.path.join(subdir, os.path.splitext(os.path.basename(loc))[0])
    for extension in (".ocelot", ".astra"):
        if os.path.exists(stem + extension):
            return stem + extension
    return stem + ".astra"


def _sw_focusing_matrix(
    volt: float, phi: float, length: float, energy: float, m0: float
) -> np.ndarray:
    """
    Reproduce Ocelot's own ``CavityAtom`` standing-wave (``eta = 1``)
    Rosenzweig-Serafini transverse matrix exactly (see ``cavity_R_z`` in
    ocelot's ``cpbd/elements/cavity_atom.py``), so that
    :meth:`~ocelotLattice.add_tw1_focusing` can compute a corrective matrix
    that cancels it out. ``phi`` uses the same convention as
    :func:`~simba.modules.rf_focusing.tw1_focusing_matrix`
    (``de = volt * sin(phi)``).
    """
    cos_phi = np.sin(phi)  # RS-native phase = pi/2 - phi (see rs_matrix_cavity)
    de = volt * np.sin(phi)
    Ei = energy / m0
    Ef = (energy + de) / m0
    Ep = (Ef - Ei) / length if length else 0.0
    alpha = np.sqrt(1.0 / 8.0) / cos_phi * np.log(Ef / Ei)
    sin_a, cos_a = np.sin(alpha), np.cos(alpha)
    r11 = cos_a - np.sqrt(2.0) * cos_phi * sin_a
    r12 = np.sqrt(8.0) * Ei / Ep * cos_phi * sin_a if abs(Ep) > 1e-10 else length
    r21 = -Ep / Ef * (cos_phi / np.sqrt(2.0) + np.sqrt(1.0 / 8.0) / cos_phi) * sin_a
    r22 = Ei / Ef * (cos_a + np.sqrt(2.0) * cos_phi * sin_a)
    return np.array([[r11, r12], [r21, r22]])


def _closed_orbit(lattice, energy: float, delta: float) -> tuple:
    """
    ``(transverse closed orbit at delta, one-turn map linearised about it)``, by Newton's
    method on :func:`~.cavitymaps.track_turn_with_cavity_drifts`; ``(None, None)`` if it
    does not converge, as when the ring has no closed orbit.
    """
    X = np.zeros(6)
    X[5] = delta
    for _ in range(20):
        Y, J = track_turn_with_cavity_drifts(lattice, energy, X)
        try:
            step = np.linalg.solve(J[:4, :4] - np.eye(4), (Y - X)[:4])
        except np.linalg.LinAlgError:
            return None, None
        X[:4] -= step
        if np.abs(step).max() < 1e-14:
            Y, J = track_turn_with_cavity_drifts(lattice, energy, X)
            return X, J
    return None, None


class OcelotLattice(FrameworkLattice):
    """
    A line converted to an Ocelot ``MagneticLattice`` and tracked through it.
    """
    _DEPRECATED_METHOD_ALIASES = {
        "postProcess": "post_process",
        "preProcess": "pre_process",
        "trackBeam": "track_beam",
        "writeElements": "write_elements",
    }

    code: str = "ocelot"
    """The lattice object type."""

    supports_csr: ClassVar[bool] = True
    supports_laser_modulation: ClassVar[bool] = True
    supports_lsc: ClassVar[bool] = True

    electrons_only: ClassVar[bool] = True
    """Ocelot's physics processes, and simba's beam conversion, assume electrons."""

    supports_turns: ClassVar[bool] = True
    """By looping ``cpbd.track.track`` and feeding the bunch back in.

    Not ``track_nturns``, which takes single particles rather than a ``ParticleArray``.
    """

    native_time: ClassVar[tuple[str, str]] = ("tau", "m")
    """``tau = c t``, measured from the reference: positive behind it."""

    supports_frequency_map: ClassVar[bool] = True
    """``cpbd.track.freq_analysis`` over the same tracked grid."""

    supports_dynamic_aperture: ClassVar[bool] = True
    """Using ``cpbd.track.track_nturns``."""

    supports_nsuperperiods: ClassVar[bool] = True
    """``track_nturns`` takes ``nsuperperiods`` directly, and the bunch loop
    in :meth:`run` repeats the sector itself."""

    supports_radiation: ClassVar[bool] = True
    """SIMBA's own ``DipoleRadiation`` process, one per bend; see
    :meth:`physproc_radiation`."""

    supports_periodic: ClassVar[bool] = True
    """``cpbd.optics.twiss`` with ``tws0=None``, which defers to
    ``lattice.periodic_twiss``."""

    supports_programs: ClassVar[bool] = True
    """By setting the attribute on the sequence element between turns."""

    supports_ramp: ClassVar[bool] = True
    """By re-referencing the particle array between turns; see
    :meth:`apply_ramp`."""

    native_rf: ClassVar[str] = "synchronous"
    """The cavity map's phase is ``phi - k tau``, with ``tau`` measured from
    the reference, so the reference sees ``phi`` every pass. Moved by
    :meth:`apply_rf_phases`."""

    rf_phase_sign: ClassVar[float] = -1.0
    """``phi`` (degrees) moved by this times a phase the reference sees."""

    otm_convention: ClassVar[str] = "x, xp, y, yp, tau, p"
    """One-turn map convention."""

    otm_longitudinal_sign: ClassVar[int] = -1
    """``tau`` runs the other way."""

    otm_longitudinal_scale: ClassVar[int | None] = 2
    """Magnitude follows MAD-X (scales with beta**2)."""

    track_beam: bool = True
    """Whether to track the beam."""

    lat_obj: Any = None
    """The Ocelot ``MagneticLattice``."""

    pin: Any = None
    """Initial Ocelot ``ParticleArray``."""

    pout: Any = None
    """Final Ocelot ``ParticleArray``."""

    tws: List = None
    """Ocelot ``Twiss`` objects."""

    names: List = None
    """Names of elements in the lattice."""

    grids: GetGrids = None
    """Calculator for the number of space-charge grids."""

    oceglobal: Dict = {}
    """Global Ocelot settings, from ``settings["global"]["OCELOTsettings"]`` or
    ``ocelot_defaults.yaml``."""

    unit_step: float = 0.01
    """Step for Ocelot ``PhysProc`` objects [m]."""

    smooth_param: float = 0.01
    """LSC smoothing parameter."""

    lsc_bounds: List[float] | None = None
    """The central slice LSC takes the beam size from, in bunch lengths;
    None leaves Ocelot's ``[-0.4, 0.4]``."""

    lsc_step_profile: bool = False
    """LSC for a uniform transverse profile, rather than a Gaussian."""

    lsc: bool = True
    """Enable LSC."""

    random_mesh: bool = True
    """Random meshing for space charge."""

    sc_step: int = 1
    """3D space-charge kick every this many :attr:`unit_step`."""

    sc_grid: int | None = None
    """3D space-charge mesh points per axis; None picks them from the number of particles."""

    nbin_csr: int | None = None
    """Number of longitudinal bins for CSR; None takes the line's :attr:`csr_bins`, as the other codes do."""

    mbin_csr: int = 5
    """Number of macroparticle bins for CSR."""

    wake_factor: float = 1.0
    """Multiplication factor for wakefields."""

    sigmamin_csr: float = 1e-5
    """Minimum size for CSR."""

    csr_traj_step: float = 0.0002
    """Step of CSR's reference trajectory [m] (Ocelot's default)."""

    csr_apply_step: float = 0.0005
    """Step of CSR's kick calculation [m] (Ocelot's default)."""

    wake_sampling: int = 1000
    """Number of samples for wakes."""

    wake_filter: int = 10
    """Filter order for wakes."""

    particle_definition: str = None
    """Name of the initial particle distribution."""

    final_screen: Any = None
    """Final screen object."""

    mbi_navi: Any | None = None
    """Microbunching-gain physics process."""

    mbi: Dict = {}
    """Microbunching-gain settings."""

    _s_values: Dict | None = None
    """Cached ``section.get_s_values``, both ends, for :attr:`_s_values_section`."""

    _s_values_section: Any = None
    """The section :attr:`_s_values` was computed for."""

    _periodic: Any = None
    """The run's periodic Twiss (``[]`` if there is none), solved once by
    :meth:`_periodic_twiss` for the closed orbit and optics summary too."""

    def model_post_init(self, __context):
        super().model_post_init(__context)
        self.oceglobal = (
            self.settings["global"]["OCELOTsettings"]
            if "OCELOTsettings" in list(self.settings["global"].keys())
            else oceglobal
        )
        # the settings key trackBeam sets the field track_beam
        fields = {f: f for f in type(self).model_fields} | {"trackBeam": "track_beam"}
        for f, attr in fields.items():
            if f in self.oceglobal:
                setattr(self, attr, self.oceglobal[f])
            elif f in self.file_block:
                setattr(self, attr, self.file_block[f])
            elif f in oceglobal:
                setattr(self, attr, oceglobal[f])
        self.particle_definition = self.input_particle_definition
        self.grids = GetGrids()

    @classmethod
    def native_time_scale(cls, beta0: float) -> float:
        """``tau = c (t - reference_time)``."""
        return speed_of_light

    def section_s_values(self, at_entrance: bool) -> Dict:
        """
        ``section.get_s_values``, cached per section object, since :meth:`navi_setup`
        asks every pass.

        Parameters
        ----------
        at_entrance: bool
            Measure each element at its entrance, else its exit.

        Returns
        -------
        Dict
            Element name to s position.
        """
        section = self.section
        if self._s_values_section is not section:
            self._s_values_section = section
            self._s_values = {
                end: section.get_s_values(as_dict=True, at_entrance=end)
                for end in (True, False)
            }
        return self._s_values[at_entrance]

    def write_elements(self) -> None:
        """
        Build the Ocelot lattice and set :attr:`lat_obj` and :attr:`names`.
        """
        stable_cavity_maps()
        transport_bend_maps()
        fast_lattice_files()
        with exceptions.one_edge_order_warning(self.objectname):
            self.lat_obj = self.section.to_ocelot(
                save=True,
                Brho=self.rigidity(self.reference_p0c),
                # only when asked: LAURA 1.1.9 and before have no field_maps here
                **({"field_maps": True} if self.field_maps else {}),
            )
        self.replace_negative_drifts()
        if self.tw_focusing:
            self.add_tw1_focusing()
        self._periodic = None
        self.names = [str(x) for x in array([lat.id for lat in self.lat_obj.sequence])]

    def replace_negative_drifts(self) -> None:
        """
        Ocelot's ``Navigator`` places physics processes (and saved beams) at the running sum
        of element lengths, which steps back over a negative (overlap) drift. Replace each
        with a short gap plus a zero-length inverse-drift ``Matrix`` of the same name.
        """
        from ocelot.cpbd.elements import Cavity, Drift, Matrix
        from ocelot.cpbd.magnetic_lattice import MagneticLattice

        if not any(isinstance(e, Drift) and e.l < 0 for e in self.lat_obj.sequence):
            return
        m0 = self.rest_energy
        design_energy = float(self.pin.E) * 1e9  # GeV -> eV
        new_sequence = []
        for elem in self.lat_obj.sequence:
            if isinstance(elem, Drift) and elem.l < 0:
                L = elem.l - STEP_BACK_GAP
                bg2 = (design_energy / m0) ** 2 - 1
                new_sequence.append(Drift(l=STEP_BACK_GAP, eid=f"{elem.id}_gap"))
                elem = Matrix(
                    l=0.0, eid=elem.id,
                    r11=1.0, r12=L, r22=1.0, r33=1.0, r34=L, r44=1.0,
                    r55=1.0, r56=-L / bg2 if bg2 > 0 else 0.0, r66=1.0,
                )
            elif isinstance(elem, Cavity):
                design_energy += elem.v * 1e9 * np.cos(elem.phi * np.pi / 180.0)
            new_sequence.append(elem)
        self.lat_obj = MagneticLattice(new_sequence, method=self.lat_obj.method)

    def add_tw1_focusing(self) -> None:
        """
        Ocelot's own ``Cavity``/``CavityAtom`` only implements the
        Rosenzweig-Serafini standing-wave matrix, which
        over-predicts the real (much weaker) travelling-wave RF focusing;
        see :func:`~simba.modules.rf_focusing.tw1_focusing_matrix`.

        For every TravellingWave cavity, insert a thin corrective
        ``Matrix`` element immediately after it that cancels the
        standing-wave matrix Ocelot will apply at
        that cavity and replace it with the travelling-wave model.
        """
        from ocelot.cpbd.elements import Cavity, Matrix
        from ocelot.cpbd.magnetic_lattice import MagneticLattice

        m0 = self.rest_energy
        design_energy = float(self.pin.E) * 1e9  # GeV -> eV
        elements = self.elements

        new_sequence = []
        for elem in self.lat_obj.sequence:
            new_sequence.append(elem)
            if not isinstance(elem, Cavity) or elem.v == 0:
                continue
            volt = elem.v * 1e9  # GV -> eV
            phi_ocelot = elem.phi * np.pi / 180.0  # Ocelot's own phi, in rad
            de = volt * np.cos(phi_ocelot)
            source = elements.get(elem.id)
            is_tw = (
                source is not None
                and getattr(source, "hardware_type", "").lower() == "rfcavity"
                and str(getattr(getattr(source, "cavity", None), "structure_type", ""))
                .replace("_", "").lower() in ("travellingwave", "travelingwave")
            )
            if is_tw and elem.l > 0:
                # Ocelot's own phi convention (de = volt*cos(phi_ocelot)) maps
                # onto tw1_focusing_matrix's (de = volt*sin(phi)) convention
                # via phi = pi/2 - phi_ocelot.
                phi = np.pi / 2.0 - phi_ocelot
                sw = _sw_focusing_matrix(volt, phi, elem.l, design_energy, m0)
                sim = getattr(source, "simulation", None)
                m11, m12, m21, m22, _ = tw1_focusing_matrix(
                    volt, elem.freq, phi, elem.l, design_energy, m0,
                    canonical_rescale=False,
                    end1_focus=bool(getattr(sim, "end1_focus", True)),
                    end2_focus=bool(getattr(sim, "end2_focus", True)),
                )
                tw = np.array([[m11, m12], [m21, m22]])
                correction = tw @ np.linalg.inv(sw)
                new_sequence.append(
                    Matrix(
                        l=0.0,
                        eid=f"{elem.id}_TW1",
                        r11=correction[0, 0], r12=correction[0, 1],
                        r21=correction[1, 0], r22=correction[1, 1],
                        r33=correction[0, 0], r34=correction[0, 1],
                        r43=correction[1, 0], r44=correction[1, 1],
                        r55=1.0, r66=1.0,
                    )
                )
            design_energy += de

        self.lat_obj = MagneticLattice(new_sequence, method=self.lat_obj.method)

    def write(self) -> None:
        """
        Build the lattice via :meth:`writeElements`.
        """
        self.write_elements()

    def pre_process(self) -> None:
        """
        Load the input beam and convert it to :attr:`pin`.
        """
        super().pre_process()
        prefix = self.get_prefix()
        prefix = prefix if self.track_beam else prefix + self.particle_definition
        self.load_input_beam(prefix, self.particle_definition)
        self.reference_start = (self.reference_t0, self.entrance_s, self.reference_p0c)
        self.hdf5_to_npz(prefix)

    def hdf5_to_npz(self, prefix: str="", write: bool=True) -> None:
        """
        Convert the input beam to an Ocelot ``ParticleArray`` in :attr:`pin`.

        Parameters
        ----------
        prefix: str
            Unused
        write: bool
            Unused
        """
        from ...modules.beams import ocelot as rbf_ocelot
        self.pin = rbf_ocelot.particle_group_to_parray(
            self.global_parameters["beam"],
            s_start=self.entrance_s,
            energy=self.reference_energy,
            t0=self.reference_t0,
        )

    def apply_programs(self, turn: int) -> None:
        """
        Set each programmed element's attribute (``program.parameter``, default
        ``angle``) for `turn`.

        Parameters
        ----------
        turn: int
            Turn number, 1-based
        """
        for program in self.programs:
            matches = [e for e in self.lat_obj.sequence if str(e.id) == program.element]
            if not matches:
                self.program_attribute(program, None)
                continue
            for element in matches:
                attribute = program.parameter or "angle"
                if attribute not in ("dx", "dy", "tilt") and (
                    attribute not in signature(type(element).__init__).parameters
                ):
                    warn(
                        f"Line '{self.objectname}' programs '{program.element}', "
                        f"an Ocelot {type(element).__name__}, which has no "
                        f"'{attribute}' to set. Name the attribute with "
                        "'parameter:' in the program."
                    )
                    continue
                lattice = element.__dict__.setdefault(
                    f"_simba_lattice_{attribute}", getattr(element, attribute)
                )
                setattr(element, attribute, program.value_at(turn, lattice))

    def _cavities(self, name: str) -> list:
        return [e for e in self.lat_obj.sequence if str(e.id) == name]

    def cavity_phase(self, name: str) -> float | None:
        """A cavity's ``phi``, in degrees; see
        :meth:`~simba.framework_objects.FrameworkLattice.apply_rf_phases`."""
        cavities = self._cavities(name)
        return float(cavities[0].phi) if cavities else None

    def set_cavity_phase(self, name: str, phase: float) -> None:
        """
        Set a cavity's ``phi``, in degrees; the next pass sees it.
        """
        for element in self._cavities(name):
            element.phi = phase

    def apply_ramp(self, particles: Any, turn: int) -> Any:
        """
        Re-reference `particles` to the ramp's momentum for `turn`; see
        :func:`~simba.codes.ocelot.fixedreference.rereference`.

        Parameters
        ----------
        particles: ParticleArray
            The beam entering `turn`; changed in place
        turn: int
            Turn number, 1-based

        Returns
        -------
        ParticleArray
            `particles`
        """
        from .fixedreference import rereference
        p0c_new = self.ramp_p0c(turn)
        if p0c_new is None:
            return particles
        return rereference(particles, p0c_new, self.rest_energy)

    def run(self) -> None:
        """
        Track every turn, setting :attr:`tws` and :attr:`pout`.
        """
        from ocelot.cpbd.track import track
        from .navigator import lattice_pass
        self.pout = deepcopy(self.pin)

        def start_turn(turn):
            self.pout = self.apply_ramp(self.pout, turn)

        from .savebeamopenpmd import PendingBeams
        pending = PendingBeams() if self.global_parameters.get("conversion_workers", 1) > 1 else None

        def track_pass(turn, pass_index, name_turn, record):
            navi = self.navi_setup(
                turn=name_turn,
                write_beams=record,
                beam_turn=turn,
                reference_energy=self.pout.E if self.fixed_reference else None,
                pass_index=pass_index if self.uses_reference_clock else None,
                pending=pending,
            )
            navi.go_to_start()
            with lattice_pass(self.lat_obj):
                self.tws, self.pout = track(
                    self.lat_obj,
                    self.pout,
                    navi=navi,
                    calc_tws=True,
                    twiss_disp_correction=False,
                    print_progress=False,
                )
            for process in list(navi.process_table.kick_proc_list):
                process.z0 = navi.z0
                process.apply(self.pout, 0)
            if pending:  # after the end-of-line writes above, which queue here too
                beam = self.global_parameters["beam"]
                self.convert_outputs(lambda item: item[0].write(item[1], deepcopy(beam)), pending)
                pending.clear()
            if self.mbi_navi is not None:
                self.mbi_navi = next(p for p in navi.process_table.proc_list if isinstance(p, type(self.mbi_navi)))

        self._periodic = None
        self.run_turns(track_pass, start_turn)
        if self.periodic:
            self.tws = self._periodic_twiss()

    def _periodic_twiss(self) -> List:
        """
        The lattice's periodic Twiss, to replace the tracked beam's.

        Returns
        -------
        List
            The periodic Twiss, or the tracked Twiss (with a warning) if there is none.
        """
        periodic = self._ocelot_periodic()
        if not periodic:
            warn(
                f"Line '{self.objectname}' asks for the periodic solution, but "
                "Ocelot found none: the one-turn map is unstable, so the ring "
                "has no matched optics. Falling back to the tracked beam's "
                "Twiss, which is not the ring's."
            )
            return self.tws
        return periodic

    def _ocelot_periodic(self) -> List:
        """
        ``optics.twiss`` for the periodic solution, cached per run.

        Seeded from the one-turn map with ``R66`` set to 1: Ocelot reads
        ``R66 != 1`` as an energy gain and rescales the transverse map, but in a
        ring it is the RF's synchrotron coupling.

        Returns
        -------
        List
            The periodic Twiss, empty if there is none
        """
        if self._periodic is not None:
            return self._periodic
        stable_cavity_maps()
        from ocelot.cpbd.beam import Twiss
        from ocelot.cpbd.optics import periodic_twiss, twiss as ocelot_twiss

        from ocelot.cpbd.optics import lattice_transfer_map

        tws0 = Twiss()
        tws0.E = self.reference_energy / 1e9
        R = array(lattice_transfer_map(self.lat_obj, tws0.E), dtype=float)
        R[5, 5] = 1.0
        tws0 = periodic_twiss(tws0, R)
        self._periodic = (ocelot_twiss(self.lat_obj, tws0=tws0) or []) if tws0 is not None else []
        return self._periodic

    def _track_nturns(self, track_list, save_track: bool):
        """
        Ocelot's ``track_nturns``, with its aperture limits taken from
        :meth:`_ocelot_periodic`, inside
        :func:`~simba.codes.ocelot.navigator.lattice_pass`.
        """
        import ocelot.cpbd.track as octrack

        stable_cavity_maps()

        def aperture_limit(lat, xlim=1, ylim=1):
            tws = self._ocelot_periodic()
            bxmax = max(t.beta_x for t in tws)
            bymax = max(t.beta_y for t in tws)
            bx0, by0 = tws[0].beta_x, tws[0].beta_y
            return (
                float(xlim) * sqrt(bx0 / bxmax),
                float(ylim) * sqrt(by0 / bymax),
                float(xlim) / sqrt(bxmax * bx0),
                float(ylim) / sqrt(bymax * by0),
            )

        from .navigator import lattice_pass

        original = octrack.aperture_limit
        octrack.aperture_limit = aperture_limit
        try:
            with lattice_pass(self.lat_obj):
                return octrack.track_nturns(
                    self.lat_obj,
                    self.turns,
                    track_list,
                    nsuperperiods=self.nsuperperiods,
                    save_track=save_track,
                    print_progress=False,
                )
        finally:
            octrack.aperture_limit = original

    def read_closed_orbit(self):
        """
        The transverse fixed point of the second-order one-turn map, on momentum.

        Not Ocelot's periodic Twiss: that is linear about the axis, so ignores misalignments.
        """
        orbit, _ = self._closed_orbit_and_map()
        if orbit is None:
            warn(f"Ocelot found no closed orbit for {self.objectname}")
        return orbit

    def _closed_orbit_and_map(self) -> tuple:
        """
        ``(closed orbit, one-turn map linearised about it)``, so off-axis sextupoles
        reach the tune; ``(None, the map about the axis)`` if there is no closed orbit.
        """
        energy = self.reference_energy / 1e9
        orbit, matrix = _closed_orbit(self.lat_obj, energy, 0.0)
        if orbit is None:
            return None, track_turn_with_cavity_drifts(self.lat_obj, energy, np.zeros(6))[1]
        return orbit, matrix

    def read_optics_summary(self) -> dict:
        """
        Ocelot keeps the phase advance on the Twiss objects; chromaticity comes
        from :meth:`chromaticity`. The phase advance is about the axis, so gives
        integer tune; fractional tune is the one-turn map's, about the closed orbit.
        """
        from ...modules.matrices import fractional_tune

        periodic = self._ocelot_periodic()
        if not periodic:
            return {}
        matrix = self.read_one_turn_map()
        summary = {}
        for plane in "xy":
            axis = float(getattr(periodic[-1], f"mu{plane}")) / (2 * pi)
            shift = (fractional_tune(matrix, plane) - axis + 0.5) % 1 - 0.5
            summary[f"tune_{plane}_total"] = axis + shift
        try:
            summary["chromaticity_x"], summary["chromaticity_y"] = self.chromaticity()
        except Exception as error:
            warn(f"Ocelot chromaticity unavailable for {self.objectname}: {error}")
        return summary

    def chromaticity(self, step: float = 1e-4) -> tuple:
        """
        ``(xi_x, xi_y)`` per unit ``dp/p``, by central difference of the tunes at
        ``p = +-step``, each from the one-turn map linearised about its closed
        orbit there.
        """
        from ...modules.matrices import fractional_tune

        tunes = []
        for p in (step, -step):
            X, J = _closed_orbit(self.lat_obj, self.reference_energy / 1e9, p)
            if X is None:
                raise ValueError(f"no closed orbit at dp/p = {p}")
            tunes.append([fractional_tune(J, plane) for plane in "xy"])
        beta0 = self.reference_p0c / self.reference_energy
        return tuple(
            float(beta0 * ((up - down + 0.5) % 1 - 0.5) / (2 * step))
            for up, down in zip(*tunes)
        )

    def read_one_turn_map(self):
        """
        One-turn map, linearised about the closed orbit through each element's second-order map.

        Returns
        -------
        numpy.ndarray
            The 6x6 map.
        """
        return array(self._closed_orbit_and_map()[1], dtype=float)

    def post_process(self) -> None:
        """
        Save the Twiss (and any MBI bunching factors) to `master_subdir`.
        """
        super().post_process()
        twsdat = {e: [] for e in self.tws[0].__dict__}
        for t in self.tws:
            for k, v in t.__dict__.items():
                if k == "s":
                    v += self.entrance_s
                twsdat[k].append(v)
        # Ocelot's unset attributes (_pending_emit_x) are None, which HDF5 cannot store
        twsdat = {k: v for k, v in twsdat.items() if any(x is not None for x in v)}
        elements = list(self.create_drifts().values())
        shift = np.cumsum([STEP_BACK_GAP - e.physical.length if e.physical.length < 0 else 0.0 for e in elements])
        # Ocelot tracks a step back as a short forward drift, so its s runs ahead by shift
        svals = array(self.get_s_values(at_entrance=False)) + shift + twsdat["s"][0]
        zvals = [e.physical.end.z for e in elements]
        twsdat['z'] = interp(twsdat["s"], svals, zvals)
        elem_names = array([e.name for e in elements], dtype="U")
        if len(elem_names):
            idx = clip(
                searchsorted(svals, twsdat["s"], side="left"),
                0,
                len(elem_names) - 1,
            )
            twsdat["s"] = list(array(twsdat["s"]) - shift[idx])
            # encode to bytes: h5py's create_dataset rejects numpy '<U' (and str) arrays
            twsdat['id'] = [str(n).encode("utf-8") for n in elem_names[idx]]
        save_ocelot_twiss_hdf(
            self,
            filename=f'{self.global_parameters["master_subdir"]}/{self.objectname}_twiss.oh5',
            twiss=twsdat,
        )
        if self.mbi_navi is not None:
            save(
                f'{self.global_parameters["master_subdir"]}/{self.objectname}_mbi.dat',
                self.mbi_navi.bf,
            )

    def run_frequency_map(self) -> list:
        """
        Tune footprint over the aperture grid, with tunes from
        :func:`~simba.modules.matrices.tune_from_trajectory` rather than ``freq_analysis``.

        Returns
        -------
        list
            ``(x, y, tune_x, tune_y)`` per surviving grid point.
        """
        from ocelot.cpbd.track import create_track_list

        xs, ys = self.da_grid()
        energy_gev = self.reference_energy / 1e9
        track_list = create_track_list(xs, ys, [0.0], energy=energy_gev)
        track_list = self._track_nturns(track_list, save_track=True)
        return self._footprint(
            (particle.x, particle.y, *([p[k] for p in particle.p_list] for k in range(4)))
            for particle in track_list
            if particle.turn >= self.turns - 1
        )

    def run_dynamic_aperture(self) -> list:
        """
        Dynamic aperture via ``track_nturns``, one particle per point of
        :meth:`da_rays`. With no ``Aperture`` elements the aperture limit is
        Ocelot's default of +/- 1 m.

        Returns
        -------
        list
            ``(x, y, turns_survived)`` per start.
        """
        from ocelot.cpbd.beam import Particle
        from ocelot.cpbd.track import Track_info

        energy_gev = self.reference_energy / 1e9
        track_list = [
            Track_info(Particle(x=x, y=y, p=0.0, E=energy_gev), x, y)
            for x, y in self.da_rays()
        ]
        track_list = self._track_nturns(track_list, save_track=False)
        self.dynamic_aperture = [
            (float(p.x), float(p.y), int(p.turn)) for p in track_list
        ]
        return self.dynamic_aperture

    def track_reference_particle(self) -> dict:
        """
        One particle, recorded every turn, via ``track_nturns``. Launched slightly off
        the closed orbit, since on it there is no oscillation to show.
        """
        from ocelot.cpbd.track import create_track_list

        orbit = self.read_closed_orbit()
        if orbit is None:
            orbit = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        nudge = float((self.da_settings or {}).get("x_max", 1e-3)) / 100.0
        energy_gev = self.reference_energy / 1e9
        track_list = create_track_list(
            [orbit[0] + nudge], [orbit[2] + nudge], [0.0], energy=energy_gev
        )
        track_list = self._track_nturns(track_list, save_track=True)
        if not len(track_list) or len(track_list[0].p_list) < 2:
            warn(
                f"Line '{self.objectname}': the reference particle did not "
                "survive, so there is no trajectory."
            )
            return {}
        record = track_list[0].p_list[1:]
        return {
            name: array([step[index] for step in record])
            for index, name in enumerate(("x", "px", "y", "py"))
        }

    def physproc_radiation(self) -> list:
        """
        One :class:`~simba.codes.ocelot.radiation.DipoleRadiation` per dipole, for
        :meth:`navi_setup`.

        ``mean`` gives only energy loss (damping); ``quantum`` adds the excitation an
        equilibrium emittance needs.

        Returns
        -------
        list
            ``(process, start, end, radius)``: each process runs from its dipole's
            entrance to the next element's. Empty when :attr:`radiation` is off.
        """
        model = self.radiation
        if model in (None, "off"):
            return []
        from .radiation import DipoleRadiation

        out = []
        for name in self.names:
            element = self.element_objects.get(name)
            magnetic = getattr(element, "magnetic", None)
            if magnetic is None:
                continue
            try:
                angle = float(magnetic.KnL(0))
                length = float(element.physical.length or 0.0)
            except (TypeError, ValueError, AttributeError, KeyError):
                continue
            if not angle or not length:
                continue
            sequence = self.lat_obj.sequence
            index = self.names.index(name)
            if index + 1 == len(sequence):
                warn(f"Ocelot cannot radiate in {name}: nothing follows it to end the process at")
                continue
            bend = sequence[index]  # its own angle, so (1 + h x) is in Ocelot's frame
            proc = DipoleRadiation(bend.angle / bend.l, quantum=model == "quantum")
            out.append((proc, bend, sequence[index + 1], abs(length / angle)))
        return out

    def navi_setup(
        self,
        turn: int | None = None,
        write_beams: bool = True,
        beam_turn: int | None = None,
        reference_energy: float | None = None,
        pass_index: int | None = None,
        pending: list | None = None,
    ) -> "Navigator":
        """
        A ``Navigator`` with this pass's physics processes (space charge, CSR, wakes,
        radiation, beam writers).

        Parameters
        ----------
        turn: int, optional
            Turn to write into bundled multi-turn beam files; unused otherwise
        write_beams: bool, optional
            Whether to write beam files
        beam_turn: int, optional
            The turn the beam is on
        reference_energy: float, optional
            Reference energy to restore after every cavity [GeV]; see
            :class:`~simba.codes.ocelot.fixedreference.FixedReference`
        pass_index: int, optional
            0-based pass, for the written beams' ``t`` (see :meth:`reference_time`);
            None keeps Ocelot's own clock, as in a linac
        pending: list, optional
            Collects the screens' beams for converting after the pass, instead of
            during it; see :class:`~simba.codes.ocelot.savebeamopenpmd.SaveBeamOpenPMD`

        Returns
        -------
        Navigator
            The Ocelot ``Navigator``
        """
        from ocelot import Twiss
        from .navigator import PassNavigator
        from ocelot.cpbd.physics_proc import PhysProc
        from .savebeamopenpmd import SaveBeamOpenPMD
        from .mbi import MBI
        navi_processes = []
        navi_locations_start = []
        navi_locations_end = []
        navi = PassNavigator(self.lat_obj, unit_step=self.unit_step)
        if reference_energy is not None:
            # first, so anything else at a cavity's exit sees the line's reference
            for proc, loc in self.physproc_fixed_reference(reference_energy):
                navi_processes += [proc]
                navi_locations_start += [loc]
                navi_locations_end += [loc]
        space_charge_3d = self.space_charge_mode == "3d"
        if self.lsc and self.lsc_enable and not space_charge_3d:
            lsc = self.physproc_lsc()
            navi_processes += [lsc]
            navi_locations_start += [self.lat_obj.sequence[0]]
            navi_locations_end += [self.lat_obj.sequence[-1]]
        space_charge_set = False
        csr_set = False
        if space_charge_3d:
            g1 = self.sc_grid or self.grids.get_grid_sizes(len(self.global_parameters["beam"].x))
            grids = [g1 for _ in range(3)]
            sc = self.physproc_sc(grids)
            navi_processes += [sc]
            navi_locations_start += [self.lat_obj.sequence[0]]
            navi_locations_end += [self.lat_obj.sequence[-1]]
            space_charge_set = True
        if self.csr_enable and self.dipoles:
            csr, start, end = self.physproc_csr()
            for i in range(len(csr)):
                navi_processes += [csr[i]]
                navi_locations_start += [start[i]]
                navi_locations_end += [end[i]]
            csr_set = len(csr) > 0
        if self.mbi["set_mbi"]:
            self.mbi_navi = MBI(
                lattice=self.lat_obj,
                lamb_range=list(
                    linspace(
                        float(self.mbi["min"]),
                        float(self.mbi["max"]),
                        int(self.mbi["nstep"]),
                    )
                ),
                lsc=space_charge_set,
                csr=csr_set,
                slices=self.mbi["slices"],
            )
            self.mbi_navi.navi = deepcopy(navi)
            self.mbi_navi.lattice = deepcopy(self.lat_obj)
            self.mbi_navi.lsc = True
            navi.add_physics_proc(
                self.mbi_navi, self.lat_obj.sequence[0], self.lat_obj.sequence[-1]
            )
        for name, obj in self.elements.items():
            field = getattr(getattr(obj, "simulation", None), "wakefield_definition", None)
            if (
                any(kind in obj.hardware_type.lower() for kind in ("cavity", "wake"))
                and self.wakefield_enable
                and getattr(obj.simulation, "wakefield_enable", True)
                and field is not None
            ):
                wake, w_ind = self.physproc_wake(name, field, wake_weight(obj, self._wake_map(obj, field)))
                navi_processes += [wake]
                navi_locations_start += [self.lat_obj.sequence[w_ind]]
                navi_locations_end += [self.lat_obj.sequence[w_ind + 1]]
            if obj.hardware_type.lower() == "twissmatch":
                twsobj = Twiss(
                    beta_x=obj.simulation.beta_x,
                    beta_y=obj.simulation.beta_y,
                    alpha_x=obj.simulation.alpha_x,
                    alpha_y=obj.simulation.alpha_y,
                    Dx=obj.simulation.eta_x,
                    Dy=obj.simulation.eta_y,
                    Dxp=obj.simulation.eta_xp,
                    Dyp=obj.simulation.eta_yp,
                    )
                navi_processes += [self.physproc_beamtransform(tws=twsobj)]
                navi_locations_start += [self.lat_obj.sequence[self.names.index(name)]]
                navi_locations_end += [self.lat_obj.sequence[self.names.index(name)]]
            if (
                obj.hardware_type.lower() == "wiggler"
                and getattr(obj, "laser", None) is not None
                and obj.laser.peak_power
            ):
                from .laserheater import WigglerLaserModulator

                i = self.names.index(name)
                navi_processes += [WigglerLaserModulator(obj)]
                navi_locations_start += [self.lat_obj.sequence[i]]
                navi_locations_end += [self.lat_obj.sequence[i + 1]]
        sval_in = self.section_s_values(at_entrance=True)
        sval_out = self.section_s_values(at_entrance=False)
        for bend, start, end, _ in self.physproc_radiation():
            navi_processes += [bend]
            navi_locations_start += [start]
            navi_locations_end += [end]
        if pass_index is None and write_beams:  # a linac: the reference's time of flight, element by element, as Ocelot gains energy
            sequence = self.lat_obj.sequence
            clock = reference_clock(
                [e.l for e in sequence], [1e9 * e.element.create_delta_e(e.l) for e in sequence],
                self.rest_energy, self.reference_start,
            )

        def t_reference(s):
            if pass_index is None:
                return float(np.interp(self.entrance_s + s, *clock))
            return self.reference_time(s, pass_index)

        file_turn = turn if self.bundles_turns else None
        apertures = self.apertures
        for w in self.screens_and_markers_and_bpms + apertures if write_beams else []:
            if w.name in (self.names[-1], self.start):
                continue
            loc = self.lat_obj.sequence[self.names.index(w.name)]
            navi_locations_start += [loc]
            navi_locations_end += [loc]
            if w in apertures or not self.writes_output(w.name):
                navi_processes += [PhysProc()]
                continue
            navi_processes += [
                SaveBeamOpenPMD(
                    filename=self.output_beam_file(w.name),
                    global_parameters=self.global_parameters,
                    zstart=w.physical.start.z,
                    sstart=self.entrance_s + sval_in[w.name],
                    ref_idx=self.ref_idx,
                    beam_turn=beam_turn,
                    t_reference=t_reference(sval_in[w.name]),
                    file_turn=file_turn,
                    pending=pending,
                )
            ]
        if write_beams:
            loc = self.lat_obj.sequence[-1]
            navi_processes += [
                SaveBeamOpenPMD(
                    filename=self.output_beam_file(self.names[-1]),
                    global_parameters=self.global_parameters,
                    zstart=self.end_object.physical.end.z,
                    sstart=self.entrance_s + sval_out[self.end_name],
                    ref_idx=self.ref_idx,
                    beam_turn=beam_turn,
                    t_reference=t_reference(sval_out[self.end_name]),
                    file_turn=file_turn,
                )
            ]
            navi_locations_start += [loc]
            navi_locations_end += [loc]
        navi.activate_apertures()
        navi.add_physics_processes(
            navi_processes, navi_locations_start, navi_locations_end
        )
        return navi

    def physproc_fixed_reference(self, reference_energy: float) -> List:
        """
        A :class:`~simba.codes.ocelot.fixedreference.FixedReference` at the exit
        of every cavity that changes the energy.

        Parameters
        ----------
        reference_energy: float
            Reference total energy to restore [GeV]

        Returns
        -------
        List
            ``(process, element)`` pairs; a cavity that ends the line is skipped
            with a warning
        """
        from ocelot.cpbd.elements import Cavity, TWCavity
        from .fixedreference import FixedReference
        sequence = self.lat_obj.sequence
        processes = []
        for index, element in enumerate(sequence):
            if not isinstance(element, (Cavity, TWCavity)):
                continue
            if index + 1 == len(sequence):
                warn(
                    f"Line '{self.objectname}' ends on cavity '{element.id}', so "
                    "Ocelot's move of the reference energy there cannot be undone "
                    "until the next pass. End the line on a marker."
                )
                continue
            processes.append(
                (FixedReference(reference_energy, self.rest_energy), sequence[index + 1])
            )
        return processes

    def physproc_lsc(self) -> "LSC":
        """
        An Ocelot ``LSC`` physics process.

        Returns
        -------
        LSC
        """
        from ocelot.cpbd.sc import LSC
        lsc = LSC()
        lsc.smooth_param = self.smooth_param
        lsc.step_profile = self.lsc_step_profile
        if self.lsc_bounds is not None:
            lsc.bounds = list(self.lsc_bounds)
        return lsc

    def physproc_sc(self, grids: List[int]) -> "SpaceCharge":
        """
        An Ocelot ``SpaceCharge`` physics process.

        Parameters
        ----------
        grids: List[int]
            Number of mesh points in x, y, z

        Returns
        -------
        SpaceCharge
        """
        from ocelot.cpbd.sc import SpaceCharge
        sc = SpaceCharge(step=self.sc_step)
        sc.nmesh_xyz = grids
        sc.random_mesh = self.random_mesh
        return sc

    def physproc_csr(self) -> tuple:
        """
        Ocelot ``CSR`` physics processes between the ``csr`` block's ``start`` and
        ``end`` elements, or else over each group of bends (:meth:`csr_regions`).

        Returns
        -------
        tuple
            Lists of the processes, their start elements and their end elements
        """
        from ocelot.cpbd.csr import CSR
        from ocelot.cpbd.elements import Cavity
        block = self.file_block.get("csr") or {}
        if "start" in block and "end" in block:
            st = [block["start"]] if isinstance(block["start"], str) else block["start"]
            en = [block["end"]] if isinstance(block["end"], str) else block["end"]
            sequence = self.lat_obj.sequence
            regions = [
                (sequence[self.names.index(s)], sequence[self.names.index(e)])
                for s, e in zip(st, en)
            ]
        else:
            regions = self.csr_regions()
        csrlist = []
        sequence = self.lat_obj.sequence
        for start, _ in regions:
            csr = CSR()
            csr.n_bin = self.nbin_csr or self.csr_bins
            csr.m_bin = self.mbin_csr
            csr.sigma_min = self.sigmamin_csr
            csr.traj_step = self.csr_traj_step
            csr.apply_step = self.csr_apply_step
            csr.energy = float(self.pin.E) + sum(
                e.v * np.cos(e.phi * np.pi / 180.0)
                for e in sequence[: sequence.index(start)] if isinstance(e, Cavity)
            )
            csrlist.append(csr)
        return csrlist, [r[0] for r in regions], [r[1] for r in regions]

    def csr_regions(self) -> list:
        """
        ``(start, end)`` elements of each run of bends: from the element after the
        cavity before it (or the start) to the element before the next cavity (or the
        end), so the CSR in the drifts after a chicane is kept, and Ocelot sees the
        straight approach, without which the entrance transient is low. An undulator
        stays in: Ocelot's CSR tracks through it given the energy (:meth:`physproc_csr`).
        """
        from ocelot.cpbd.elements import Bend, Cavity, RBend, SBend, TDCavity, TWCavity
        regions, start, after_cavity = [], None, 0
        sequence = self.lat_obj.sequence
        for i, element in enumerate(sequence):
            if isinstance(element, (Cavity, TWCavity, TDCavity)):
                if start is not None:
                    regions.append((sequence[start], sequence[i - 1]))
                start, after_cavity = None, i + 1
            elif start is None and isinstance(element, (Bend, SBend, RBend)) and element.angle:
                start = after_cavity
        if start is not None:
            regions.append((sequence[start], sequence[-1]))
        return regions

    def _wake_map(self, element, field: FieldMap | str) -> FieldMap | str:
        """
        The wake as a FieldMap, read from its file if need be, for its
        ``reference_length``; a file that can't be read has none, so it stays a path.
        """
        if not isinstance(field, str):
            return field
        from laura.translator.utils.functions import expand_substitution

        filename = expand_substitution(element, field, self.global_parameters["master_lattice"])
        try:
            return FieldMap(filename=filename)
        except Exception as exc:
            warn(exceptions.UnreadableWakeWarning(
                self.objectname, element.name, filename, exc, "Ocelot",
                outcome="reads it itself, once per cell whatever its reference_length",
            ))
            return field

    def physproc_wake(
            self,
            name: str,
            loc: FieldMap | str,
            weight: float,
    ) -> tuple:
        """
        An Ocelot ``Wake`` physics process for an element's wakefield.

        Parameters
        ----------
        name: str
            Name of the element with the wake
        loc: :class:`~laura.translator.utils.fields.FieldMap` or str
            The wake, or its file; a FieldMap is written as an Ocelot wake table first
        weight: float
            Number of wake tables the element adds up to (see
            :func:`~simba.framework_objects.wake_weight`); multiplies the wake

        Returns
        -------
        tuple
            The process, and the element's index in the lattice
        """
        from ocelot.cpbd.wake3D import Wake, WakeTable
        if isinstance(loc, FieldMap):
            loc = loc.write_field_file(code="ocelot")
        fname = ocelot_wake_file(self.global_parameters["master_subdir"], loc)
        wake = Wake(
            step=1,
            w_sampling=self.wake_sampling,
            filter_order=self.wake_filter,
        )
        wake.factor = weight * self.wake_factor
        wake.wake_table = WakeTable(fname)
        w_ind = self.names.index(name)
        return wake, w_ind

    def physproc_beamtransform(
            self,
            tws: "Twiss",
    ) -> "BeamTransform":
        """
        An Ocelot ``BeamTransform`` physics process that matches the beam to `tws`.

        Parameters
        ----------
        tws: Twiss
            Target Ocelot Twiss parameters

        Returns
        -------
        BeamTransform
        """
        from ocelot.cpbd.physics_proc import BeamTransform
        return BeamTransform(tws=tws)


__getattr__ = deprecated_aliases(
    __name__,
    globals(),
    {
        "frameworkLattice": "FrameworkLattice",
        "getGrids": "GetGrids",
        "ocelotLattice": "OcelotLattice",
    },
)
