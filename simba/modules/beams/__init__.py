"""
Particle beams (:class:`beam`) and groups of beams (:class:`beamGroup`), with readers and
writers for each supported code's distribution format.
"""
from simba._compat import DeprecatedMethodAliases, deprecated_aliases, deprecated_kwargs
import os
from pydantic import (
    BaseModel,
    ConfigDict,
)
from typing import Dict, Any, List
import numpy as np
from warnings import warn
import re
import copy
import glob
import h5py
from ..units import UnitValue
from .. import constants
from .particles import Particles
from . import astra
from . import sdds
from . import gdf
from . import hdf5
from . import mad8
from . import madx
from . import openpmd
from . import xsuite
from . import opal
from . import genesis
from . import bdsim
from . import ptarmigan

try:
    from . import plot

    use_matplotlib = True
except ImportError as e:
    print("Import error - plotting disabled. Missing package:", e)
    use_matplotlib = False

from .particles.emittance import Emittance
from .particles.twiss import Twiss
from .particles.slice import Slice
from .particles.sigmas import Sigmas
from .particles.centroids import Centroids
from .particles.kde import Kde

try:
    from .particles.mve import MVE

    imported_mve = True
except ImportError:
    imported_mve = False

SPECIES = {
    "electron": (constants.m_e, -1),
    "positron": (constants.m_e, 1),
    "proton": (constants.m_p, 1),
    "antiproton": (constants.m_p, -1),
    "photon": (0.0, 0),
}
"""Mass [kg] and charge sign of each species :meth:`beam.set_species` accepts."""

SPECIES_ALIASES = {f"{name}s": name for name in SPECIES} | {"hydrogen": "proton"}


def species_names(mass, charge) -> np.ndarray | None:
    """
    The :data:`SPECIES` name of each particle, from its mass [kg] (to 10%) and the sign of its charge.

    Returns None if any particle matches no species.
    """
    mass = np.asarray(mass, dtype=float)
    sign = np.sign(np.asarray(charge, dtype=float))
    mass, sign = np.broadcast_arrays(mass, sign)
    names = np.full(mass.shape, None, dtype=object)
    for name, (m, s) in SPECIES.items():
        close = (mass == 0) if m == 0 else np.isclose(mass, m, rtol=0.1, atol=0)
        names[close & (sign == s)] = name
    return None if any(n is None for n in names) else names


def get_properties(obj):
    props = [f for f in dir(obj) if type(getattr(obj, f)) is property and f != "__fields_set__"]
    if hasattr(obj, "model_fields"):
        props += list(obj.model_fields.keys())
    return props


parameters = {
    "data": get_properties(Particles),
    "emittance": get_properties(Emittance),
    "twiss": get_properties(Twiss),
    "slice": get_properties(Slice),
    "sigmas": get_properties(Sigmas),
    "centroids": get_properties(Centroids),
    "kde": get_properties(Kde),
    "mve": get_properties(MVE) if imported_mve else [],
}


class ParticlesGroup(BaseModel):
    """The same analysis object (e.g. ``emittance``) from each beam in a :class:`beamGroup`."""
    particles: List = None
    """:class:`~simba.modules.beams.particles.Particles` or analysis objects, one per beam"""


class StatsGroup:
    """Applies a numpy reduction (e.g. ``np.mean``) to a parameter of each beam in a :class:`beamGroup`."""

    def __init__(self, beam, function):
        self._beam = beam
        self._func = function

    def __getattr__(self, key):
        var = self._beam.__getitem__(key)
        return UnitValue([self._func(v) for v in var], units="m")


class BeamGroup(DeprecatedMethodAliases, BaseModel):
    """
    A set of :class:`beam` objects, e.g. from :func:`load_directory`; analysis properties
    return a :class:`particlesGroup`.
    """
    _DEPRECATED_METHOD_ALIASES = {
        "getScreen": "get_screen",
        "getScreens": "get_screens",
    }

    sddsindex: int = 0
    """Index for SDDS files"""

    beams: Dict = {}
    """:class:`beam` objects keyed by filename"""

    def __repr__(self):
        return repr(list(self.beams.keys()))

    def __len__(self):
        return len(list(self.beams.keys()))

    def __getitem__(self, key):
        if isinstance(key, int):
            return list(self.beams.values())[key]
        elif isinstance(key, slice):
            return BeamGroup(beams=list(self.beams.items())[key])
        elif hasattr(np, key):
            return StatsGroup(self, getattr(np, key))
        for p in parameters:
            if key in parameters[p]:
                return getattr(self, key)
        else:
            return getattr(self, key)

    def __init__(self, filenames=[], beams=[], *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sddsindex = 0
        self.beams = {}
        self._parameters = parameters
        for k, v in beams:
            self.beams[k] = v
        if isinstance(filenames, str):
            filenames = [filenames]
        for f in filenames:
            self.add(f)

    @property
    def data(self):
        return ParticlesGroup(particles=[b._beam for b in self.beams.values()])

    @property
    def sigmas(self):
        return ParticlesGroup(particles=[b._beam.sigmas for b in self.beams.values()])

    @property
    def centroids(self):
        return ParticlesGroup(particles=[b._beam.centroids for b in self.beams.values()])

    @property
    def twiss(self):
        return ParticlesGroup(particles=[b._beam.twiss for b in self.beams.values()])

    @property
    def slice(self):
        return ParticlesGroup(particles=[b._beam.slice for b in self.beams.values()])

    @property
    def emittance(self):
        return ParticlesGroup(particles=[b._beam.emittance for b in self.beams.values()])

    @property
    def kde(self):
        return ParticlesGroup(particles=[b._beam.kde for b in self.beams.values()])

    @property
    def mve(self):
        return ParticlesGroup(particles=[b._beam.mve for b in self.beams.values()])

    def sort(self, key="z", function="mean", *args, **kwargs):
        if isinstance(function, str) and hasattr(np, function):
            func = getattr(np, function)
        else:
            func = function
        self.beams = dict(
            sorted(
                self.beams.items(), key=lambda item: func(getattr(item[1], key)), *args, **kwargs
            )
        )
        return self

    def add(self, filename):
        if isinstance(filename, str):
            filename = [filename]
        for file in filename:
            if os.path.isdir(file):
                self.add(glob.glob(os.path.join(file, "*.hdf5")))
            elif os.path.isfile(file):
                file = file.replace("\\", "/")
                try:
                    self.beams[file] = Beam(filename=file)
                except Exception:
                    if file in self.beams:
                        del self.beams[file]

    def param(self, param):
        return [getattr(b._beam, param) for b in self.beams.values()]

    def get_screen(self, screen):
        for b in self.beams:
            if screen == os.path.splitext(os.path.basename(b))[0]:
                return self.beams[b]
        return None

    def get_screens(self):
        return {os.path.splitext(os.path.basename(b))[0]: b for b in self.beams}


class Beam(DeprecatedMethodAliases, BaseModel):
    """
    A particle distribution (:class:`~simba.modules.beams.particles.Particles`, via
    :attr:`Particles`) plus its analysis objects and per-code read/write methods.
    """
    _DEPRECATED_METHOD_ALIASES = {
        "Particles": "particles",
        "plotScreenImage": "plot_screen_image",
        "read_HDF5_beam_file": "read_hdf5_beam_file",
        "read_SDDS_beam_file": "read_sdds_beam_file",
        "rotate_beamXZ": "rotate_beam_xz",
        "unrotate_beamXZ": "unrotate_beam_xz",
        "write_HDF5_beam_file": "write_hdf5_beam_file",
        "write_SDDS_beam_file": "write_sdds_beam_file",
    }
    q_over_c: UnitValue = UnitValue(constants.elementary_charge / constants.speed_of_light, "C/c")
    """Elementary charge divided by speed of light"""

    speed_of_light: UnitValue = UnitValue(constants.speed_of_light, "m/s")
    """Speed of light"""

    filename: str | None = None
    """Beam distribution file; loaded on instantiation if given"""

    sddsindex: int = 0
    """Index for SDDS files"""

    code: str | None = None
    """Code from which the beam distribution was generated"""

    turn: int | None = None
    """Turn of a multi-turn run this distribution was recorded on (1-based; 1 for single-pass lines)"""

    reference_particle: np.ndarray | None  = None
    """Reference particle for ASTRA-type distributions"""

    reference_particle_index: int | None  = None
    """Reference particle index for ASTRA-type distributions"""

    longitudinal_reference: np.ndarray | str | None = None
    """Longitudinal reference position for ASTRA-type distributions"""

    starting_position: list | np.ndarray = [0, 0, 0]
    """Beam starting position [x,y,z]"""

    theta: float = 0
    """Horizontal angle of beam distribution"""

    offset: list | np.ndarray = [0, 0, 0]
    """Beam offset from nominal axis [x,y,z]"""

    particle_mass: np.ndarray | None = None
    """Particle mass in kg"""

    species: str = "electron"

    model_config = ConfigDict(
        extra="allow",
        arbitrary_types_allowed=True,
    )

    reference_particle_coords: list = [
        "x",
        "y",
        "z",
        "cpx",
        "cpy",
        "cpz",
        "t",
        "charge",
        "status",
    ]

    def __init__(self, filename=None, step=0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._beam = Particles()
        self._parameters = parameters
        self._others = {}
        self.filename = filename
        self.code = None
        if self.filename is not None:
            self.read_beam_file(self.filename, step=step)

    def model_dump(self, *args, **kwargs) -> Dict:
        full_dump = super().model_dump(*args, **kwargs)
        full_dump.update({"Particles": self._beam.model_dump()})
        return full_dump

    def set_species(self, value):
        value = str(value)  # not a numpy string, which h5py cannot store as an attribute
        name = SPECIES_ALIASES.get(value, value)
        if name not in SPECIES:
            raise ValueError(
                f"Species must be one of: {', '.join(SPECIES)} (plural or 'hydrogen' also accepted)"
            )
        mass, sign = SPECIES[name]
        self.species = name
        self.set_particle_mass(mass)
        self._beam.particle_charge = UnitValue(np.full(len(self.x), sign * constants.elementary_charge), units="C")
        if sign == 0:
            # neutral: the macroparticle size lives in nmacro, not charge
            self._beam.charge = UnitValue(np.zeros(len(self.x)), units="C")
            self._beam.total_charge = UnitValue(0.0, units="C")
        else:
            # unary minus, not sign * ...: UnitValue.__rmul__ drops the units
            self._beam.charge = abs(self._beam.charge) if sign > 0 else -abs(self._beam.charge)
            self._beam.total_charge = abs(self._beam.total_charge) if sign > 0 else -abs(self._beam.total_charge)
        self._beam.particle_rest_energy = UnitValue(mass * constants.speed_of_light**2, units="J")
        self._beam.particle_rest_energy_eV = UnitValue(mass * constants.speed_of_light**2 / constants.elementary_charge, units="eV/c")

    @property
    def others(self) -> Dict[str, "Beam"]:
        """
        The other species that travel with this beam, keyed by species name.

        Read from, and written to, the same openPMD file as this beam, but not
        tracked: a code that knows nothing about them carries them through
        unchanged (see :meth:`~simba.framework_objects.FrameworkLattice.carry_other_species`).
        """
        return self._others

    @property
    def particle_species(self) -> np.ndarray | None:
        """
        Each particle's species name (:func:`species_names`), from its own mass and charge;
        None if the per-particle arrays are missing or do not match a known species.
        """
        if self._beam.x is None:
            return None
        n = len(self._beam.x)
        mass = getattr(self._beam.particle_mass, "val", self._beam.particle_mass)
        charge = self._beam.particle_charge
        if charge is None or np.size(charge) != n:
            charge = self._beam.charge
        charge = getattr(charge, "val", charge)
        if mass is None or charge is None or np.size(mass) not in (1, n) or np.size(charge) not in (1, n):
            return None
        return species_names(np.broadcast_to(mass, (n,)), np.broadcast_to(charge, (n,)))

    @property
    def is_mixed(self) -> bool:
        """Whether this beam's particles are of more than one species (see :meth:`absorb`)."""
        mass, charge = self._beam.particle_mass, self._beam.particle_charge
        if (
            mass is not None and charge is not None
            and np.ptp(np.asarray(mass, dtype=float)) == 0
            and np.ptp(np.sign(np.asarray(charge, dtype=float))) == 0
        ):
            return False  # the common case, without matching every particle to a species
        names = self.particle_species
        return names is not None and len(set(names)) > 1

    def split_species(self) -> Dict[str, "Beam"]:
        """
        This beam's particles grouped by :attr:`particle_species`, one single-species beam each.

        The reference particle stays with its own species. A beam of one species
        (or whose species cannot be told) comes back as ``{self.species: self}``.
        """
        names = self.particle_species
        if names is None or len(set(names)) < 2:
            return {self.species: self}
        others, self._others = self._others, {}
        try:
            groups = {}
            ref = self.reference_particle_index
            for name in dict.fromkeys(names):
                mask = names == name
                sub = copy.deepcopy(self)
                sub._beam.apply_mask(mask)
                sub._beam.total_charge = UnitValue(float(np.sum(sub._beam.charge)), units="C")
                sub.set_species(name)
                if ref is not None and 0 <= ref < len(mask) and mask[ref]:
                    sub.reference_particle_index = int(np.count_nonzero(mask[:ref]))
                else:
                    sub.reference_particle_index = None
                    sub.reference_particle = None
                groups[name] = sub
        finally:
            self._others = others
        return groups

    def absorb(self, others) -> None:
        """
        Append the particles of the beams ``others`` to this one, each keeping its own mass and charge.

        This beam's particles stay first, so its reference particle index still holds
        and its :attr:`species` stays the primary one. :meth:`split_species` undoes it.
        """
        beams = [self, *others]
        n_before = len(self.x)
        defaults = {
            "status": lambda b: np.full(len(b.x), 5),
            "nmacro": lambda b: np.abs(np.asarray(b._beam.charge, dtype=float)) / constants.elementary_charge,
            "particle_rest_energy": lambda b: np.asarray(b._beam.particle_mass, dtype=float) * constants.speed_of_light**2,
            "particle_rest_energy_eV": lambda b: np.asarray(b._beam.particle_mass, dtype=float) * constants.speed_of_light**2 / constants.elementary_charge,
        }
        columns = {
            "x": "m", "y": "m", "z": "m", "t": "s",
            "px": "kg*m/s", "py": "kg*m/s", "pz": "kg*m/s",
            "charge": "C", "particle_mass": "kg", "particle_charge": "C",
            "particle_rest_energy": "J", "particle_rest_energy_eV": "eV/c",
            "status": "", "nmacro": "",
        }

        def column(b, key):
            value = getattr(b._beam, key)
            value = defaults[key](b) if value is None else getattr(value, "val", value)
            return np.broadcast_to(np.asarray(value, dtype=float), (len(b.x),))

        merged = {key: np.concatenate([column(b, key) for b in beams]) for key in columns}
        # any other per-particle array would now be the wrong length
        for key, value in self._beam:
            if key not in columns and isinstance(value, np.ndarray) and value.shape[:1] == (n_before,):
                setattr(self._beam, key, None)
        for key, unit in columns.items():
            setattr(self._beam, key, UnitValue(merged[key], units=unit))
        self._beam.total_charge = UnitValue(float(np.sum(merged["charge"])), units="C")
        self.particle_mass = self._beam.particle_mass

    @property
    def E0_eV(self) -> float:
        """Particle rest mass energy in eV, falling back to the electron's if the mass is unknown."""
        if self._beam.particle_rest_energy_eV is not None:
            return self._beam.particle_rest_energy_eV
        elif self._beam.particle_rest_energy is not None:
            return np.mean(self._beam.particle_rest_energy) / constants.elementary_charge
        else:
            particle_mass = UnitValue(constants.m_e, "kg")
            E0 = UnitValue(particle_mass * constants.speed_of_light ** 2, "J")
            return UnitValue(E0 / constants.elementary_charge, "eV/c")

    @property
    def beam(self) -> Particles:
        """The particle distribution."""
        return self._beam

    @property
    def fullbeam(self):
        return self.beam.fullbeam

    @fullbeam.setter
    def fullbeam(self, beam):
        self.beam.fullbeam = beam

    @property
    def status(self):
        return np.full(len(self.x), 1)

    @property
    def particles(self) -> Particles:
        """The particle distribution."""
        return self._beam

    @property
    def data(self) -> Particles:
        """The particle distribution."""
        return self._beam

    @property
    def sigmas(self) -> Sigmas:
        """Beam sigmas (:class:`~simba.modules.beams.particles.sigmas.Sigmas`)."""
        return self._beam.sigmas

    @property
    def centroids(self) -> Centroids:
        """Beam centroids (:class:`~simba.modules.beams.particles.centroids.Centroids`)."""
        return self._beam.centroids

    @property
    def twiss(self) -> Twiss:
        """Twiss parameters (:class:`~simba.modules.beams.particles.twiss.Twiss`)."""
        return self._beam.twiss

    @property
    def slice(self) -> Slice:
        """Slice properties (:class:`~simba.modules.beams.particles.slice.Slice`)."""
        return self._beam.slice

    @property
    def emittance(self) -> Emittance:
        """Emittances (:class:`~simba.modules.beams.particles.emittance.Emittance`)."""
        return self._beam.emittance

    @property
    def kde(self) -> Kde:
        """Kernel density estimator (:class:`~simba.modules.beams.particles.kde.Kde`)."""
        return self._beam.kde

    @property
    def mve(self) -> Any:
        """Minimum volume ellipse (:class:`~simba.modules.beams.particles.mve.MVE`)."""
        return self._beam.mve

    def rms(self, x, axis: int=None) -> float | np.ndarray   :
        """
        RMS of an array (about zero, not the mean).

        Parameters
        ----------
        x: np.ndarray
            Input array
        axis: int, optional
            Axis along which to reduce

        Returns
        -------
        float or np.ndarray
            RMS of ``x``
        """
        return np.sqrt(np.mean(x**2, axis=axis))

    def __len__(self):
        return len(self._beam.x)

    def __setitem__(self, key, value):
        for p in parameters:
            if key in parameters[p]:
                return setattr(getattr(self, p), key, value)
        if hasattr(self, "_beam") and hasattr(self._beam, key):
            return setattr(self._beam, key, value)
        else:
            try:
                return setattr(self, key, value)
            except KeyError:
                raise AttributeError(key)

    def __getattr__(self, key):
        for p in parameters:
            if key in parameters[p]:
                return getattr(getattr(self, p), key)
        return super().__getattr__(key)

    def __setattr__(self, key, value):
        key = self._renamed(key)
        # write particle data where __getattr__ reads it, not into the pydantic extras
        own = key in type(self).model_fields or isinstance(getattr(type(self), key, None), property)
        if not own and key in parameters["data"]:
            try:
                return setattr(self._beam, key, value)
            except AttributeError:
                return warn(f"beam.{key} is derived from the particle data and cannot be set; ignoring")
        super().__setattr__(key, value)

    def __repr__(self):
        return repr(
            {
                "filename": self.filename,
                "code": self.code,
            }
        )

    def set_particle_mass(self, mass: float=constants.m_e) -> None:
        """
        Set every particle's mass.

        Parameters
        ----------
        mass: float
            Particle mass in kg
        """
        self.particle_mass = UnitValue(np.full(len(self.x), mass), units="kg")
        self._beam.particle_mass = UnitValue(np.full(len(self.x), mass), units="kg")

    def set_mass_and_charge(self, mass, charge, n: int | None = None) -> None:
        """
        Set the per-particle mass and charge, and the rest energies that follow from the mass.

        Parameters
        ----------
        mass: float | np.ndarray
            Particle mass in kg; a scalar applies to every particle
        charge: float | np.ndarray
            Particle charge in C; a scalar applies to every particle
        n: int, optional
            Number of particles; defaults to ``len(self.x)``
        """
        n = len(self.x) if n is None else n
        self._beam.particle_mass = UnitValue(np.full(n, mass), units="kg")
        self._beam.particle_rest_energy = UnitValue(
            self._beam.particle_mass * constants.speed_of_light**2, units="J"
        )
        self._beam.particle_rest_energy_eV = UnitValue(
            self._beam.particle_rest_energy / constants.elementary_charge, units="eV/c"
        )
        self._beam.particle_charge = UnitValue(np.full(n, charge), units="C")

    def set_particle_species(self, names, primary: str) -> None:
        """
        Give each particle its own species, for a code whose output does not say
        (see :meth:`absorb`); the macroparticle charges keep their size and take
        each particle's sign.

        Parameters
        ----------
        names: array of str
            :data:`SPECIES` name of each particle
        primary: str
            The tracked species, which becomes :attr:`species`
        """
        names = np.asarray(names, dtype=object)
        mass = np.zeros(len(names))
        sign = np.zeros(len(names))
        for name in set(names):
            mass[names == name], sign[names == name] = SPECIES[name]
        self.set_mass_and_charge(mass, sign * constants.elementary_charge, len(names))
        self._beam.charge = UnitValue(sign * np.abs(np.asarray(self._beam.charge, dtype=float)), units="C")
        self._beam.total_charge = UnitValue(float(np.sum(self._beam.charge)), units="C")
        self.particle_mass = self._beam.particle_mass
        self.species = primary

    def set_momenta(self, cpx, cpy, cpz) -> None:
        """
        Set px, py and pz from momenta in eV/c.

        Parameters
        ----------
        cpx, cpy, cpz: np.ndarray
            Momentum components in eV/c
        """
        self._beam.px = UnitValue(cpx * self.q_over_c, units="kg*m/s")
        self._beam.py = UnitValue(cpy * self.q_over_c, units="kg*m/s")
        self._beam.pz = UnitValue(cpz * self.q_over_c, units="kg*m/s")

    def set_z_from_t(self, z0: float, ref_index: int | None = None) -> None:
        """
        Set z from t, about the reference particle's t if there is one, else about mean(t),
        and set :attr:`reference_particle` to match.

        Parameters
        ----------
        z0: float
            z at the reference time, in m
        ref_index: int, optional
            Index of the reference particle
        """
        if ref_index is None:
            tref = np.mean(self._beam.t)
        else:
            self.reference_particle_index = int(ref_index)
            tref = self._beam.t[self.reference_particle_index]
        self._beam.z = UnitValue(
            z0 + (-1 * self._beam.bz * constants.speed_of_light) * (self._beam.t - tref),
            units="m",
        )
        self.reference_particle = None if ref_index is None else [
            getattr(self._beam, coord)[self.reference_particle_index]
            for coord in self.reference_particle_coords
        ]

    def normalise_to_ref_particle(self, array, index=0, subtractmean=False) -> np.ndarray:
        """
        Add the reference particle (element 0, as in ASTRA files) to the other elements.

        Parameters
        ----------
        array: np.ndarray
            Values with elements 1: relative to element 0
        index: int
            Unused
        subtractmean: bool
            If true, then subtract the reference particle from the result

        Returns
        -------
        np.ndarray
            A copy of ``array`` with absolute values
        """
        array = copy.copy(array)
        array[1:] = array[0] + array[1:]
        if subtractmean:
            array = array - array[0]
        return array

    def reset_dicts(self) -> None:
        """Replace the particle distribution with an empty one."""
        self._beam = Particles()

    def read_hdf5_beam_file(self, *args, **kwargs):
        """Load an HDF5 beam file; see :func:`~simba.modules.beams.hdf5.read_hdf5_beam_file`."""
        hdf5.read_hdf5_beam_file(self, *args, **kwargs)

    def read_sdds_beam_file(self, *args, **kwargs):
        """Load an SDDS beam file; see :func:`~simba.modules.beams.sdds.read_sdds_beam_file`."""
        sdds.read_sdds_beam_file(self, *args, **kwargs)

    def read_gdf_beam_file(self, *args, **kwargs):
        """Load a GDF beam file; see :func:`~simba.modules.beams.gdf.read_gdf_beam_file`."""
        gdf.read_gdf_beam_file(self, *args, **kwargs)

    def read_astra_beam_file(self, *args, **kwargs):
        """Load an ASTRA beam file; see :func:`~simba.modules.beams.astra.read_astra_beam_file`."""
        astra.read_astra_beam_file(self, *args, **kwargs)

    def read_xsuite_beam_file(self, *args, **kwargs):
        """Load an Xsuite beam file; see :func:`~simba.modules.beams.xsuite.read_xsuite_beam_file`."""
        xsuite.read_xsuite_beam_file(self, *args, **kwargs)

    def read_ocelot_beam_file(self, *args, **kwargs):
        """Load an OCELOT beam file; see :func:`~simba.modules.beams.ocelot.read_ocelot_beam_file`."""
        from . import ocelot

        ocelot.read_ocelot_beam_file(self, *args, **kwargs)

    def read_opal_beam_file(self, *args, **kwargs):
        """Load an OPAL beam file; see :func:`~simba.modules.beams.opal.read_opal_beam_file`."""
        opal.read_opal_beam_file(self, *args, **kwargs)

    def write_openpmd_beam_file(self, *args, **kwargs):
        """Write an openPMD beam file; see :func:`~simba.modules.beams.openpmd.write_openpmd_beam_file`."""
        openpmd.write_openpmd_beam_file(self, *args, **kwargs)

    def write_hdf5_beam_file(self, *args, **kwargs):
        """Write an HDF5 beam file; see :func:`~simba.modules.beams.hdf5.write_hdf5_beam_file`."""
        hdf5.write_hdf5_beam_file(self, *args, **kwargs)

    def write_sdds_beam_file(self, *args, **kwargs):
        """Write an SDDS beam file; see :func:`~simba.modules.beams.sdds.write_sdds_file`."""
        sdds.write_sdds_file(self, *args, **kwargs)

    def write_gdf_beam_file(self, *args, **kwargs):
        """Write a GDF beam file; see :func:`~simba.modules.beams.gdf.write_gdf_beam_file`."""
        gdf.write_gdf_beam_file(self, *args, **kwargs)

    def write_astra_beam_file(self, *args, **kwargs):
        """Write an ASTRA beam file; see :func:`~simba.modules.beams.astra.write_astra_beam_file`."""
        return astra.write_astra_beam_file(self, *args, **kwargs)

    def write_xsuite_beam_file(self, *args, **kwargs):
        """Write an Xsuite beam file; see :func:`~simba.modules.beams.xsuite.write_xsuite_beam_file`."""
        return xsuite.write_xsuite_beam_file(self, *args, **kwargs)

    def write_ocelot_beam_file(self, *args, **kwargs):
        """Write an OCELOT beam file; see :func:`~simba.modules.beams.ocelot.write_ocelot_beam_file`."""
        from . import ocelot

        return ocelot.write_ocelot_beam_file(self, *args, **kwargs)

    def write_opal_beam_file(self, *args, **kwargs):
        """Write an OPAL beam file; see :func:`~simba.modules.beams.opal.write_opal_beam_file`."""
        opal.write_opal_beam_file(self, *args, **kwargs)

    def write_cheetah_beam_file(self, *args, **kwargs):
        from . import cheetah
        return cheetah.write_cheetah_beam_file(self, *args, **kwargs)

    def write_mad8_beam_file(self, *args, **kwargs):
        """Write a MAD8 beam file; see :func:`~simba.modules.beams.mad8.write_mad8_beam_file`."""
        mad8.write_mad8_beam_file(self, *args, **kwargs)

    def read_bdsim_beam_file(self, *args, **kwargs):
        """Read a BDSIM ``userfile`` beam; see :func:`~simba.modules.beams.bdsim.read_bdsim_beam_file`."""
        bdsim.read_bdsim_beam_file(self, *args, **kwargs)

    def write_bdsim_beam_file(self, *args, **kwargs):
        """Write a BDSIM ``userfile`` beam; see :func:`~simba.modules.beams.bdsim.write_bdsim_beam_file`."""
        bdsim.write_bdsim_beam_file(self, *args, **kwargs)

    def beam_to_madx_coords(self, *args, **kwargs):
        """MAD-X canonical coordinates (X, PX, Y, PY, T, PT); see :func:`~simba.modules.beams.madx.beam_to_madx_coords`."""
        return madx.beam_to_madx_coords(self, *args, **kwargs)

    def madx_coords_to_beam(self, *args, **kwargs):
        """New beam from MAD-X coordinates, with this beam's mass/charge/species; see :func:`~simba.modules.beams.madx.madx_coords_to_beam`."""
        return madx.madx_coords_to_beam(self, *args, **kwargs)

    def read_beam_file(self, filename, run_extension="001", step=0, turn=None):
        """
        Load a beam distribution file, picking the reader from the file extension.

        Parameters
        ----------
        filename: str
            File to load
        run_extension: str
            ASTRA run extension
        step: int, optional
            Step number in an OPAL output file
        turn: int, optional
            Turn of a multi-turn openPMD file (default: the last);
            see :func:`~simba.modules.beams.openpmd.openpmd_turns`
        """
        pre, ext = os.path.splitext(os.path.basename(filename))
        if ext.lower()[:4] == ".hdf":
            # cheetah writes plain openPMD, it just doesn't say so in the name
            if "openpmd" in pre.lower() or "cheetah" in pre.lower():
                openpmd.read_openpmd_beam_file(self, filename, turn=turn)
            else:
                hdf5.read_hdf5_beam_file(self, filename)
        elif ext.lower() == ".sdds":
            sdds.read_sdds_beam_file(self, filename)
        elif ext.lower() == ".gdf":
            gdf.read_gdf_beam_file(self, filename)
        elif (ext.lower() == ".npz") and (".ocelot" in filename):
            from . import ocelot

            ocelot.read_ocelot_beam_file(self, filename)
        elif ext.lower() == ".astra":
            astra.read_astra_beam_file(self, filename)
        elif ext.lower() == ".bdsim":
            bdsim.read_bdsim_beam_file(self, filename)
        elif (ext.lower() == ".h5") and ("opal" in pre):
            opal.read_opal_beam_file(self, filename, step=step)
        elif ext.lower() == ".json":
            xsuite.read_xsuite_beam_file(self, filename)
        elif re.match(r".*.\d\d\d\d." + run_extension, filename):
            astra.read_astra_beam_file(self, filename)
        else:
            try:
                with open(filename) as f:
                    firstline = f.readline()
                    if "SDDS" in firstline:
                        sdds.read_sdds_beam_file(self, filename)
            except UnicodeDecodeError:
                if gdf.rgf.is_gdf_file(filename):
                    gdf.read_gdf_beam_file(self, filename)
                else:
                    warn("Could not load file")
        names = self.particle_species
        if names is not None and len(names) > 0:
            if len(set(names)) > 1:
                self.species = names[0]  # mixed: the primary species comes first (see absorb)
            else:
                self.set_species(names[0])
        elif self._beam.x is not None:
            self.set_species(self.species)

    if use_matplotlib:

        def plot(self, **kwargs):
            return plot.plot(self, **kwargs)

        def slice_plot(self, *args, **kwargs):
            return plot.slice_plot(self, *args, **kwargs)

        def plot_screen_image(self, **kwargs):
            return plot.plot_screen_image(self, **kwargs)

    def resample(self, npart, **kwargs) -> beam:
        """
        Resample the beam to ``npart`` particles with the :attr:`kde`.

        Parameters
        ----------
        npart: int
            Number of particles in the new beam

        Returns
        -------
        :class:`~simba.modules.beams.Beam`
            The resampled beam
        """
        postbeam = self.kde.resample(npart, **kwargs)
        newbeam = Beam()
        E0 = UnitValue(self.beam.particle_mass[0] * constants.speed_of_light ** 2, "J")
        newbeam.particles.particle_rest_energy_eV = UnitValue(E0 / constants.elementary_charge, "eV/c")
        newbeam.particles.x = UnitValue(postbeam[0], "m")
        newbeam.particles.y = UnitValue(postbeam[1], "m")
        newbeam.particles.z = UnitValue(postbeam[2], "m")
        newbeam.particles.px = UnitValue(postbeam[3], "kg*m/s")
        newbeam.particles.py = UnitValue(postbeam[4], "kg*m/s")
        newbeam.particles.pz = UnitValue(postbeam[5], "kg*m/s")
        newbeam.particles.total_charge = self.total_charge
        single_charge = newbeam.particles.total_charge / (len(newbeam.x))
        newbeam.particles.charge = UnitValue(np.full(len(newbeam.particles.x), single_charge), "C")
        newbeam.particles.nmacro = UnitValue(np.full(len(newbeam.particles.x), 1), "")
        newbeam.particles.t = UnitValue(newbeam.particles.z / (-1 * newbeam.particles.bz * constants.speed_of_light), "s")
        newbeam.code = "KDE"
        newbeam.longitudinal_reference = "z"

        return newbeam

    @deprecated_kwargs(preOffset="pre_offset", postOffset="post_offset")
    def rotate_beam_xz(self, theta, pre_offset=[0, 0, 0], post_offset=[0, 0, 0]):
        hdf5.rotate_beam_xz(self, theta, pre_offset=pre_offset, post_offset=post_offset)

    def unrotate_beam_xz(self):
        hdf5.unrotate_beam_xz(self)


def load_directory(directory=".", types={"SIMBA": ".hdf5"}, verbose=False) -> BeamGroup:
    """
    Load every beam file in a directory into a :class:`beamGroup`.

    Parameters
    ----------
    directory: str
        Directory to search
    types: Dict
        File suffix to glob for, keyed by code name
    verbose: bool
        If true, print progress

    Returns
    -------
    :class:`~simba.modules.beams.BeamGroup`
        The loaded beams, sorted by mean z
    """
    bg = BeamGroup()
    if verbose:
        print("Directory:", directory)
    for code, string in types.items():
        beam_files = glob.glob(directory + "/*" + string)
        if verbose:
            print(code, [os.path.basename(t) for t in beam_files])
        bg.add(beam_files)
        bg.sort()
    return bg


def load_file(filename, *args, **kwargs) -> Beam:
    """
    Load a beam distribution file into a new :class:`beam`.

    Parameters
    ----------
    filename: str
        File to load

    Returns
    -------
    :class:`~simba.modules.beams.Beam`
        The loaded beam
    """
    b = Beam()
    b.read_beam_file(filename)
    return b


def save_hdf5_summary_file(directory: str = ".", filename: str = "./Beam_Summary.hdf5", screens: list = None, files: list = None) -> None:
    if screens is not None:
        files = []
        for scr in screens:
            if os.path.isfile(bf := os.path.join(directory, scr + '.openpmd.hdf5')):
                files.append(bf)
            else:
                pass
    if files is None:
        beam_files = glob.glob(directory + "/*openpmd.hdf5")
        files = []
        for bf in beam_files:
            with h5py.File(bf, "r") as f:
                if openpmd.is_openpmd_beam_file(f):
                    files.append(bf)
    hdf5.write_hdf5_summary_file(filename, files)


def load_hdf5_summary_file(filename):
    dir = os.path.dirname(filename)
    bg = BeamGroup()
    with h5py.File(filename, "r") as f:
        for screen in list(f.keys()):
            bg.add(os.path.join(dir, screen + ".hdf5"))
    bg.sort()
    return bg


# beam.BetaGamma etc. are forwarded by Beam.__getattr__, so Beam serves the old names of what it forwards too
_forwarded = {"data": Particles, "emittance": Emittance, "twiss": Twiss, "slice": Slice,
              "sigmas": Sigmas, "centroids": Centroids, "kde": Kde}
Beam._DEPRECATED_METHOD_ALIASES = {
    **{old: new for p, cls in _forwarded.items() for old, new in getattr(cls, "_merged_aliases", dict)().items()
       if new in parameters[p]},
    **Beam._DEPRECATED_METHOD_ALIASES,
}


__getattr__ = deprecated_aliases(
    __name__,
    globals(),
    {
        "beam": "Beam",
        "beamGroup": "BeamGroup",
        "load_HDF5_summary_file": "load_hdf5_summary_file",
        "particlesGroup": "ParticlesGroup",
        "save_HDF5_summary_file": "save_hdf5_summary_file",
        "statsGroup": "StatsGroup",
    },
)
