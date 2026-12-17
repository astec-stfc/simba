import numpy as np
import h5py
try:
    from beamphysics import ParticleGroup
    from beamphysics.interfaces.genesis import (
        genesis4_par_to_data,
        write_genesis4_distribution,
        write_genesis4_beam,
    )
except ImportError:
    from pmd_beamphysics import ParticleGroup
    from pmd_beamphysics.interfaces.genesis import (
        genesis4_par_to_data,
        write_genesis4_distribution,
        write_genesis4_beam,
    )
from .openpmd import read_openpmd_beam_file, write_openpmd_beam_file
from ..units import UnitValue
from .. import constants

def read_genesis_beam_file(
        self,
        filename: str,
        zoffset: float = 0,
        steady_state: bool = False,
        bunch_length: float | None = None,
        n_slices: int | None = None,
        resample: int = None,
):
    if steady_state and bunch_length is None and n_slices is None:
        raise ValueError("bunch_length or n_slices must be provided for steady-state beams.")
    # with &time sample > 1, spread each written slice over the slices it stands for
    data = genesis4_par_to_data(filename, smear=True)
    opmdfn = filename.replace('_BEAM.par.h5', '.openpmd.hdf5')
    if steady_state:
        slice_length = np.ptp(data["z"])
        if bunch_length is None:
            bunch_length = n_slices * slice_length
        if n_slices is None:
            n_slices = max(int(round(bunch_length / slice_length)), 1)
        zvals = np.linspace(-bunch_length / 2, bunch_length / 2, n_slices)
        scale = bunch_length / n_slices / slice_length
        newdata = {
            k: np.concatenate([v] * n_slices)
            for k, v in data.items() if k not in ("species", "z", "t", "weight")
        }
        newdata["species"] = data["species"]
        newdata["t"] = np.concatenate([data["t"]] * n_slices)
        newdata["z"] = np.concatenate([data["z"] + z + zoffset for z in zvals])
        newdata["weight"] = np.concatenate([data["weight"] * scale] * n_slices)
        pg = ParticleGroup(data=newdata)
    else:
        pg = ParticleGroup(data=data)
        pg.z += zoffset
    if np.ptp(pg.z) > 0:
        pg.drift_to_z()
    pg.write(opmdfn)
    read_openpmd_beam_file(self, opmdfn)
    if isinstance(resample, int):
        postbeam = self.Particles.kde.resample(resample)
        self.Particles.x = UnitValue(postbeam[0], "m")
        self.Particles.y = UnitValue(postbeam[1], "m")
        self.Particles.z = UnitValue(postbeam[2], "m")
        self.Particles.px = UnitValue(postbeam[3], "kg*m/s")
        self.Particles.py = UnitValue(postbeam[4], "kg*m/s")
        self.Particles.pz = UnitValue(postbeam[5], "kg*m/s")

def write_genesis_beam_distribution(self, filename: str, pos=[0, 0, 0]):
    pg = write_openpmd_beam_file(self, filename, pos=pos)
    pg.z = np.full(len(pg.z), np.mean(pg.z))
    write_genesis4_distribution(pg, filename.replace('openpmd', 'genesis'))

def write_genesis_beam_file(self, filename: str, n_slice: int = 10):
    pg = write_openpmd_beam_file(self, filename)
    pg.t = np.zeros(len(pg.z))
    pg.z -= np.mean(pg.z)
    with h5py.File(filename.replace("openpmd", "genesis"), "w") as f:
        self.slice.slices = n_slice
        f["betax"] = self.slice.slice_beta_x.val
        f["alphax"] = self.slice.slice_alpha_x.val
        f["betay"] = self.slice.slice_beta_y.val
        f["alphay"] = self.slice.slice_alpha_y.val
        f["gamma"] = self.slice.slice_momentum.val / (
            constants.m_e * constants.speed_of_light**2 / constants.elementary_charge
        )
        f["delgam"] = self.slice.slice_relative_momentum_spread.val
        f["ex"] = self.slice.slice_normalized_horizontal_emittance.val
        f["ey"] = self.slice.slice_normalized_vertical_emittance.val
        f["t"] = self.slice.slice_bins - np.min(self.slice.slice_bins)
    write_genesis4_beam(pg, filename.replace('openpmd', 'genesis'), n_slice=n_slice)
