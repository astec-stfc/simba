from simba._compat import deprecated_aliases, deprecated_kwargs
import os
import easygdf
import numpy as np
from ..gdf_beam import GdfBeam
from .. import constants
from ..units import UnitValue


@deprecated_kwargs(normaliseX="normalise_x", normaliseZ="normalise_z")
def write_gdf_beam_file(
    self,
    filename: str = None,
    normalise_x: bool = False,
    normalise_z: bool = False,
    cathode: bool = False,
    charge: float | None = None,
    mass: float | None = None,
    zoffset: float = 0.0,
):
    if filename is None:
        fn = os.path.splitext(self.filename)
        filename = fn[0].removesuffix(".ocelot").removesuffix(".openpmd") + ".gdf"
    q = self._beam.particle_charge
    m = self._beam.particle_mass

    if len(self._beam.nmacro) == len(self.x):
        nmacro = abs(self._beam.nmacro)
    elif len(self._beam.charge) == len(self.x):
        nmacro = abs(self._beam.charge / q)
    else:
        nmacro = np.full(
            len(self.x),
            abs(self._beam.total_charge / constants.elementary_charge / len(self.x)),
        )
    x = (
        self.x
        if not normalise_x
        else (
            (self.x - normalise_x)
            if isinstance(normalise_x, (int, float))
            else (self.x - np.mean(self.x))
        )
    )
    z = (
        self.z + zoffset
        if not normalise_z
        else (
            (self.z - normalise_z)
            if isinstance(normalise_z, (int, float))
            else (self.z - np.mean(self.z))
        )
    )
    dataarray = {
        "x": x,
        "y": self.y,
        "z": z,
        "q": q,
        "m": m,
        "nmacro": nmacro,
        "GBx": self.gamma * self.bx,
        "GBy": self.gamma * self.by,
        "GBz": self.gamma * self.bz,
        "gamma": self.gamma,
    }
    if cathode:
        dataarray["t"] = self.t
    easygdf.save_initial_distribution(filename, **dataarray)


def read_gdf_beam_file_object(file):
    """
    Open a GPT output file, or pass through an already-opened one.

    Parameters
    ----------
    file: str or gdf_beam
        Path to a GPT ``.gdf`` file, or an existing
        :class:`~simba.modules.gdf_beam.GdfBeam`.

    Returns
    -------
    gdf_beam
        The opened beam file.
    """
    if isinstance(file, str):
        gdfbeam = GdfBeam(file)
    elif isinstance(file, GdfBeam):
        gdfbeam = file
    else:
        raise Exception("file is not str or gdf_beam object!")
    return gdfbeam


def read_gdf_beam_file(
    self,
    filename=None,
    position=None,
    time=None,
    charge=None,
    longitudinal_reference="t",
    gdfbeam=None,
):
    self.reset_dicts()
    if gdfbeam is None and filename is not None:
        gdfbeam = read_gdf_beam_file_object(filename)
    elif gdfbeam is None and filename is None:
        return None

    if position is not None:
        self.longitudinal_reference = "t"
        gdfbeamdata = gdfbeam.get_position(position)
        if gdfbeamdata is None:
            raise ValueError(f"GDF DID NOT find position {position}")
        if not len(getattr(gdfbeamdata, "x", [])):
            raise ValueError(f"GDF has no particles at position {position}")
        time = None
    elif position is None and time is not None:
        self.longitudinal_reference = "z"
        gdfbeamdata = gdfbeam.get_time(time)
        time = None
    elif position is None and time is None:
        try:
            gdfbeamdata = gdfbeam.positions[0]
        except KeyError:
            gdfbeam.single_position_data()
            gdfbeamdata = gdfbeam
    else:
        raise ValueError("Could not load gdfbeamdata; position or time not known!")
    self.filename = filename
    self.code = "GPT"
    if hasattr(gdfbeamdata, "m"):
        self._beam.particle_mass = gdfbeamdata.m
    else:
        self._beam.particle_mass = np.full(len(gdfbeamdata.x), constants.electron_mass)
    self._beam.particle_rest_energy = UnitValue(
        self._beam.particle_mass * constants.speed_of_light**2,
        units="J",
    )
    self._beam.particle_rest_energy_eV = UnitValue(
        self._beam.particle_rest_energy / constants.elementary_charge,
        units="eV/c",
    )
    self._beam.particle_charge = UnitValue(
        gdfbeamdata.q, units="C"
    )

    self._beam.x = UnitValue(gdfbeamdata.x, units="m")
    self._beam.y = UnitValue(gdfbeamdata.y, units="m")

    if hasattr(gdfbeamdata, "Bx"):
        if hasattr(gdfbeamdata, "G"):
            gamma = UnitValue(gdfbeamdata.G)
        else:
            beta = np.sqrt(gdfbeamdata.Bx**2 + gdfbeamdata.By**2 + gdfbeamdata.Bz**2)
            gamma = UnitValue(1.0 / np.sqrt(1 - beta**2))
        self._beam.px = UnitValue(
            (
                gamma
                * gdfbeamdata.Bx
                * self._beam.particle_rest_energy
                / constants.speed_of_light
            ),
            units="kg*m/s",
        )
        self._beam.py = UnitValue(
            (
                gamma
                * gdfbeamdata.By
                * self._beam.particle_rest_energy
                / constants.speed_of_light
            ),
            units="kg*m/s",
        )
        self._beam.pz = UnitValue(
            (
                gamma
                * gdfbeamdata.Bz
                * self._beam.particle_rest_energy
                / constants.speed_of_light
            ),
            units="kg*m/s",
        )
    elif hasattr(gdfbeamdata, "GBx"):
        self._beam.px = UnitValue(
            (
                gdfbeamdata.GBx
                * self._beam.particle_rest_energy
                / constants.speed_of_light
            ),
            units="kg*m/s",
        )
        self._beam.py = UnitValue(
            (
                gdfbeamdata.GBy
                * self._beam.particle_rest_energy
                / constants.speed_of_light
            ),
            units="kg*m/s",
        )
        self._beam.pz = UnitValue(
            (
                gdfbeamdata.GBz
                * self._beam.particle_rest_energy
                / constants.speed_of_light
            ),
            units="kg*m/s",
        )
    else:
        raise Exception("GDF File does not have Bx or GBx!")

    if hasattr(gdfbeamdata, "z") and longitudinal_reference == "z":
        self._beam.z = UnitValue(gdfbeamdata.z, "m")
        self._beam.t = UnitValue(np.full(len(self.z), 0), units="s")
    elif hasattr(gdfbeamdata, "t") and longitudinal_reference == "t":
        self._beam.t = UnitValue(gdfbeamdata.t, units="s")
        self._beam.z = UnitValue(
            (-1 * gdfbeamdata.Bz * constants.speed_of_light)
            * (gdfbeamdata.t - np.mean(gdfbeamdata.t))
            + gdfbeamdata.z,
            units="m",
        )
    else:
        if hasattr(gdfbeamdata, "z"):
            self._beam.z = UnitValue(gdfbeamdata.z, units="m")
            if hasattr(gdfbeamdata, "Bz"):
                bz = gdfbeamdata.Bz
            else:
                bz = gdfbeamdata.GBz / self._beam.gamma
            self._beam.t = UnitValue(
                gdfbeamdata.z / (-1 * bz * constants.speed_of_light),
                units="s",
            )
            self._beam.t[self._beam.t == np.inf] = 0
        elif hasattr(gdfbeamdata, "t"):
            self._beam.t = UnitValue(gdfbeamdata.t, units="s")
            if hasattr(gdfbeamdata, "Bz"):
                bz = gdfbeamdata.Bz
            else:
                bz = gdfbeamdata.GBz / self._beam.gamma
            self._beam.z = UnitValue(
                (-1 * bz * constants.speed_of_light)
                * (gdfbeamdata.t - np.mean(gdfbeamdata.t))
                + gdfbeamdata.z,
                units="m",
            )

    self._beam.nmacro = UnitValue(gdfbeamdata.nmacro)
    # per macroparticle, not set_total_charge(array)
    self._beam.charge = UnitValue(
        np.asarray(gdfbeamdata.nmacro) * np.asarray(self._beam.particle_charge), units="C"
    )
    self._beam.total_charge = UnitValue(float(np.sum(self._beam.charge)), units="C")

    self._beam.status = UnitValue(np.full(len(self.z), 5))

    return gdfbeam


__getattr__ = deprecated_aliases(
    __name__,
    globals(),
    {
        "gdf_beam": "GdfBeam",
    },
)
