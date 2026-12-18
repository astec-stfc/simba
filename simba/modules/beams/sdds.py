from simba._compat import deprecated_aliases, deprecated_kwargs
import os
import numpy as np
from .. import constants
from ..units import UnitValue
from ..sdds_file import SDDSFile, SddsTypes


@deprecated_kwargs(fileName="file_name")
def count_sdds_pages(file_name, ascii=False) -> int:
    """Number of pages in ``fileName``; for a watch point, the number of passes."""
    return SDDSFile(index=0, ascii=ascii).count_pages(file_name)


@deprecated_kwargs(fileName="file_name")
def read_sdds_beam_file(
    self, file_name, charge=None, ascii=False, page=-1, xyzoffset=[0, 0, 0], ref_index=None,
    sdds_file=None,
):
    """Read one page of an SDDS beam file.

    Pass ``sdds_file`` (a :class:`~laura.translator.utils.elegant.sdds_file.SDDSFile`)
    to load a multi-page file once rather than once per page.
    """
    self.reset_dicts()
    if sdds_file is None:
        self.sddsindex += 1
        sdds_file = SDDSFile(index=self.sddsindex, ascii=ascii)
    elegant_object = sdds_file
    elegant_object.read_file(file_name, page=page)
    elegant_data = elegant_object.data
    required_keys = ["x", "y", "t", "xp", "yp", "p"]
    beamprops = {}
    for k, v in elegant_data.items():
        # case handling for multiple ELEGANT runs per file
        # only extract the first run (in ELEGANT this is the fiducial run)
        if isinstance(v, np.ndarray):
            if v.ndim > 1:
                beamprops.update({k: v[0]})
            else:
                try:
                    beamprops.update({k: v})
                except Exception:
                    pass
        else:
            try:
                beamprops.update({k: np.array(v)})
            except Exception:
                pass
    for k in required_keys:
        if k not in beamprops:
            raise ValueError(f"Could not find column {k} in SDDS file")
    self.filename = file_name
    self.set_mass_and_charge(constants.m_e, -constants.elementary_charge, len(beamprops["x"]))

    self.code = "SDDS"
    self._beam.x = UnitValue(beamprops["x"] + xyzoffset[0], units="m")
    self._beam.y = UnitValue(beamprops["y"] + xyzoffset[1], units="m")
    self._beam.t = UnitValue(beamprops["t"], units="s")
    cp = beamprops["p"] * self.particle_rest_energy_eV
    cpz = cp / np.sqrt(beamprops["xp"] ** 2 + beamprops["yp"] ** 2 + 1)
    cpx = beamprops["xp"] * cpz
    cpy = beamprops["yp"] * cpz
    self.set_momenta(cpx, cpy, cpz)
    if "Charge" in elegant_data and len(elegant_data["Charge"]) > 0:
        charge = elegant_data["Charge"][0]
    if charge is None:
        self._beam.set_total_charge(self._beam.total_charge)
    else:
        self._beam.set_total_charge(-abs(charge))
    self._beam.nmacro = UnitValue(
        np.abs(self._beam.charge / self._beam.particle_charge)
    )
    self._beam.status = UnitValue(np.full(len(self._beam.x), 5))
    self.set_z_from_t(xyzoffset[2], ref_index)
    if "s" not in beamprops:
        beamprops["s"] = 0
    self._beam.s = UnitValue(beamprops["s"], units="m")


def write_sdds_file(self, filename: str = None, ascii=False, xyzoffset=[0, 0, 0]):
    """Write the beam to an SDDS file."""
    if filename is None:
        fn = os.path.splitext(self.filename)
        filename = fn[0].removesuffix(".ocelot").removesuffix(".openpmd") + ".sdds"
    xoffset = xyzoffset[0]
    yoffset = xyzoffset[1]
    self.sddsindex += 1
    try:
        x = SDDSFile(index=self.sddsindex, ascii=ascii)
    except ValueError:
        self.sddsindex += 1
        x = SDDSFile(index=self.sddsindex, ascii=ascii)

    c_names = ["x", "xp", "y", "yp", "t", "p"]
    c_types = [
        SddsTypes.SDDS_DOUBLE,
        SddsTypes.SDDS_DOUBLE,
        SddsTypes.SDDS_DOUBLE,
        SddsTypes.SDDS_DOUBLE,
        SddsTypes.SDDS_DOUBLE,
        SddsTypes.SDDS_DOUBLE,
    ]
    c_symbols = ["", "x'", "", "y'", "", ""]
    c_units = ["m", "", "m", "", "s", "m$be$nc"]
    q = np.abs(np.asarray(self._beam.charge, dtype=float))
    idx = slice(None)
    if q.size > 1 and np.ptp(q) > 1e-6 * q.max():
        idx = np.random.default_rng(0).choice(q.size, q.size, p=q / q.sum())
    c_columns = [
        (np.asarray(self.x, dtype=float) - float(xoffset))[idx],
        np.asarray(self.xp, dtype=float)[idx],
        (np.asarray(self.y, dtype=float) - float(yoffset))[idx],
        np.asarray(self.yp, dtype=float)[idx],
        np.asarray(self.t, dtype=float)[idx],
        (np.asarray(self.cp, dtype=float) / self.particle_rest_energy_eV)[idx],
    ]
    x.add_columns(c_names, c_columns, c_types, c_units, c_symbols)

    p_names = ["pCentral", "Charge", "Particles"]
    p_types = [SddsTypes.SDDS_DOUBLE, SddsTypes.SDDS_DOUBLE, SddsTypes.SDDS_DOUBLE]
    p_symbols = ["p$bcen$n", "", ""]
    p_units = ["m$be$nc", "C", ""]
    parameter_data = [
        np.mean(np.asarray(self.beta_gamma, dtype=float)[idx]),
        abs(self._beam.total_charge),
        len(c_columns[0]),
    ]
    x.add_parameters(p_names, parameter_data, p_types, p_units, p_symbols)

    x.write_file(filename)


__getattr__ = deprecated_aliases(
    __name__,
    globals(),
    {
        "SDDS_Types": "SddsTypes",
        "count_SDDS_pages": "count_sdds_pages",
        "read_SDDS_beam_file": "read_sdds_beam_file",
        "write_SDDS_file": "write_sdds_file",
    },
)
