from simba._compat import deprecated_kwargs
import os
import numpy as np
import csv
from .. import constants
from ..units import UnitValue


def read_csv_file(self, filename, delimiter=" "):
    with open(filename) as f:
        return np.array(
            list(
                csv.reader(
                    f,
                    delimiter=delimiter,
                    quoting=csv.QUOTE_NONNUMERIC,
                    skipinitialspace=True,
                )
            )
        )


def write_csv_file(self, filename, data):
    with open(filename, "w", newline="") as f:
        writer = csv.writer(
            f, delimiter=" ", quoting=csv.QUOTE_NONNUMERIC, skipinitialspace=True
        )
        [writer.writerow(line) for line in data]


@deprecated_kwargs(normaliseZ="normalise_z", keepLost="keep_lost")
def read_astra_beam_file(self, filename, normalise_z=False, keep_lost=False, reference_index=0, zplane=None):
    """Read an ASTRA beam file. ``reference_index``: what :func:`write_astra_beam_file` returned
    for the input of the run that wrote the file; the particles are put back in the input's order."""
    self.reset_dicts()
    data = read_csv_file(self, filename)
    self.filename = filename
    interpret_astra_data(
        self, data, normalise_z=normalise_z, keep_lost=keep_lost, reference_index=reference_index, zplane=zplane
    )


@deprecated_kwargs(normaliseZ="normalise_z", keepLost="keep_lost")
def interpret_astra_data(self, data, normalise_z=False, keep_lost=False, reference_index=0, zplane=None):
    """``zplane``: the screen the file is from, in ASTRA's z. ASTRA writes it when the bunch's mean z
    is on it (or at the time step after, inside a field), not its reference particle: the snapshot is
    drifted on to when the reference is on it, so that each t is when that particle crosses it."""
    data = np.array(data, dtype=float)
    ref = data[0].copy()
    """z and pz are relative to the reference (ASTRA's first row); its clock is the time offset."""
    data[1:, [2, 5]] += ref[[2, 5]]
    data[0, 6] = 0
    """Undo the writer's roll: particle i is the input's particle i."""
    data = np.roll(data, reference_index, axis=0)
    if not keep_lost:
        keep = data[:, -1] >= 0
        reference_index = int(np.count_nonzero(keep[:reference_index]))
        data = data[keep]
    x, y, z, cpx, cpy, cpz, clock, charge, index, status = np.transpose(data)
    zref = ref[2]
    # s-position of the beam is the z-position of the reference-particle (!)
    self._beam.s = UnitValue(zref, units="m")
    self.code = "ASTRA"
    self.reference_particle = ref
    self.reference_particle_index = reference_index
    self._beam.toffset = UnitValue(1e-9 * ref[6], units="z")
    self.longitudinal_reference = "z"
    self.set_momenta(cpx, cpy, cpz)
    self._beam.clock = UnitValue(1.0e-9 * clock, units="s")
    self._beam.charge = UnitValue(1.0e-9 * charge, units="C")
    self._beam.status = UnitValue(status)
    self._beam.z = UnitValue(z, units="m")
    self.set_mass_and_charge(
        [self.mass_index[i] for i in index],
        [constants.elementary_charge * self.charge_sign_index[i] for i in index],
        len(index),
    )

    if zplane is not None:
        shift, bz = zplane - zref, np.asarray(self.bz)
        bz_ref = bz[reference_index]
        z = np.where(status == -1, z, z + shift * bz / bz_ref)  # one on the cathode has not left it
        self._beam.z = UnitValue(z, units="m")
        self._beam.toffset = UnitValue(float(self._beam.toffset) + shift / (bz_ref * constants.speed_of_light), units="s")
        zref = zplane
        self._beam.s = UnitValue(zref, units="m")
        self.reference_particle = ref.copy()
        self.reference_particle[[2, 6]] = zref, 1e9 * float(self._beam.toffset)
    beam_clock = np.asarray(self._beam.clock)
    with np.errstate(divide="ignore", invalid="ignore"):
        from_z = (np.asarray(z) - zref) / (-1 * np.asarray(self.bz) * constants.speed_of_light)
    self._beam.t = UnitValue(np.where(np.asarray(status) == -1, beam_clock, from_z), units="s")
    self._beam.x = UnitValue(x, units="m")
    self._beam.y = UnitValue(y, units="m")
    self._beam.total_charge = UnitValue(np.sum(1.0e-9 * charge), units="C")
    self._beam.nmacro = UnitValue(
        np.array(np.array(self._beam.charge) / self._beam.particle_charge)
    )
    if len(set(index)) == 1:
        self.set_species(self._beam.species_name[index[0]])
    else:
        from . import SPECIES_ALIASES

        name = self._beam.species_name[index[0]]
        self.species = SPECIES_ALIASES.get(name, name)


def convert_csrtrackfile_to_astrafile(self, csrtrackfile, astrafile):
    data = read_csv_file(self, csrtrackfile)
    z, x, y, cpz, cpx, cpy, charge = np.transpose(data[1:])
    charge = -charge * 1e9
    clock0 = (data[0, 0] / constants.speed_of_light) * 1e9
    clock = np.full(len(x), 0)
    clock[0] = clock0
    index = np.full(len(x), 1)
    status = np.full(len(x), 5)
    array = np.array([x, y, z, cpx, cpy, cpz, clock, charge, index, status]).transpose()
    write_csv_file(self, astrafile, array)


def cdist(a, b):
    return np.sqrt(np.sum((a - b) ** 2, axis=1))


def find_nearest_vector(self, nodes, node):
    return int(cdist([node], nodes).argmin())


def rms(self, x, axis=None):
    return np.sqrt(np.mean(x**2, axis=axis))


@deprecated_kwargs(normaliseZ="normalise_z")
def write_astra_beam_file(
    self,
    filename: str = None,
    index: int = None,
    status: int = 5,
    normalise_z: bool = False,
    zoffset: float = 0.0,
    zplane: float = None,
):
    """``zplane``: where the beam's t are when each particle crosses, as ASTRA's z, for a beam with no reference
    particle (one that has one is on it). ASTRA starts every particle where its z puts it at the reference's
    clock, so that is when the reference is at its z, not when it crosses."""
    if filename is None:
        fn = os.path.splitext(self.filename)
        filename = fn[0].removesuffix(".ocelot").removesuffix(".openpmd") + ".astra"
    if len(self._beam.charge) == len(self._beam.x):
        chargevector = 1e9 * self._beam.charge
    else:
        chargevector = np.full(
            len(self._beam.x), 1e9 * self._beam.total_charge / len(self._beam.x)
        )
    if index is not None:
        indexvector = np.full(len(self._beam.x), index)
    else:
        indexvector = self._beam.particle_index
    statusvector = (
        self._beam.status
        if hasattr(self._beam, "status") and self._beam.status is not None
        else (
            status
            if isinstance(status, (list, tuple, np.ndarray))
            else np.full(len(self._beam.x), 5)
        )
    )
    """Particles still emitting from the cathode have z = 0 and a finite clock."""
    if self.longitudinal_reference == "t":
        zvector = np.array([
            0 if status == -1 and t == 0 else z
            for status, z, t in zip(statusvector, self._beam.z, self._beam.t)
        ])
    else:
        zvector = self._beam.z
    toffset = 0.0 if self._beam.toffset is None else float(np.asarray(self._beam.toffset))
    clockvector = 1.0e9 * (np.asarray(self._beam.t) + toffset)
    array = np.array(
        [
            self._beam.x,
            self._beam.y,
            zvector,
            self._beam.cpx,
            self._beam.cpy,
            self._beam.cpz,
            clockvector,
            chargevector,
            indexvector,
            statusvector,
        ]
    ).transpose()
    clock_shift = 0.0
    if self.reference_particle is not None:
        nearest_idx = self.reference_particle_index or 0
    else:
        """ Offset the z position to the nominal starting position """
        array[:, 2] += zoffset
        """take the rms - if the rms is 0 set it to 1, so we don't get a divide by error"""
        rms_vector = [a if abs(a) > 0 else 1 for a in rms(self, array, axis=0)]
        """ normalise the array """
        norm_array = array / rms_vector
        """ take the meen of the normalised array """
        mean_vector = np.mean(norm_array, axis=0)
        """ find the index of the vector that is closest to the mean - if you read in an ASTRA file, this should actually return the reference particle! """
        nearest_idx = find_nearest_vector(self, norm_array, mean_vector)
        if getattr(self, "is_mixed", False):
            # the reference (row 0) must be of the tracked species: the reader takes it as the primary one
            primary = np.flatnonzero(self.particle_species == self.species)
            nearest_idx = int(primary[find_nearest_vector(self, norm_array[primary], mean_vector)])
        self.reference_particle = array[nearest_idx].copy()
        self.reference_particle_index = nearest_idx
        gap = 0.0 if zplane is None else zplane + zoffset - array[nearest_idx, 2]
        if gap:  # not 0/0 for a reference on a cathode
            clock_shift = 1e9 * gap / (np.asarray(self.bz)[nearest_idx] * constants.speed_of_light)
    """ASTRA takes its first row as the reference: roll it there (read_astra_beam_file undoes it)."""
    array = np.roll(array, -1 * nearest_idx, axis=0)
    ref_particle = array[0].copy()

    """ASTRA stores z, pz and the clock of non-reference particles relative to the reference particle."""
    array[1:, 2] = array[1:, 2] - ref_particle[2]
    if normalise_z is not False:
        array[0, 2] = 0
    if isinstance(normalise_z, (int, float)):
        array[0, 2] += normalise_z
    array[1:, 5] = array[1:, 5] - ref_particle[5]
    # every clock above already has toffset (a beam read from ASTRA keeps t relative to its reference, the
    # reference's clock in toffset); the reference's stays absolute, moved on to zplane if it had to be
    array[1:, 6] = array[1:, 6] - ref_particle[6]
    array[0, 6] -= clock_shift
    np.savetxt(filename, array, fmt=("%.12e",) * 8 + ("%d", "%d"))
    return nearest_idx
