import os
from simba._compat import deprecated_kwargs
from ..sdds_file import SDDSFile
import numpy as np
from .. import constants


def read_elegant_floor_file(
    self, filename, offset=[0, 0, 0], rotation=[0, 0, 0], reset=True
):
    if reset:
        self.reset_dicts()
    elegant_object = SDDSFile(index=(self.sddsindex))
    elegant_object.read_file(filename)
    elegant_data = elegant_object.data
    setattr(
        self,
        "x",
        [np.round(x + offset[0], decimals=6) for x in elegant_data["X"]],
        units="m",
    )
    setattr(
        self,
        "y",
        [np.round(y + offset[1], decimals=6) for y in elegant_data["Y"]],
        units="m",
    )
    setattr(
        self,
        "z",
        [np.round(z + offset[2], decimals=6) for z in elegant_data["Z"]],
        units="m",
    )
    setattr(
        self,
        "theta",
        [np.round(theta + rotation[0], decimals=6) for theta in elegant_data["theta"]],
        units="radians",
    )
    setattr(
        self,
        "phi",
        [np.round(phi + rotation[1], decimals=6) for phi in elegant_data["phi"]],
        units="radians",
    )
    setattr(
        self,
        "psi",
        [np.round(psi + rotation[2], decimals=6) for psi in elegant_data["psi"]],
        units="radians",
    )
    xyz = list(zip(self.x, self.y, self.z))
    thetaphipsi = list(zip(self.phi, self.psi, self.theta))
    return list(zip(elegant_data["ElementName"], xyz[-1:] + xyz[:-1], xyz, thetaphipsi))[
        1:
    ]


@deprecated_kwargs(startS="start_s")
def read_elegant_twiss_files(self, filename, start_s=0, reset=True):
    if reset:
        self.reset_dicts()
    if isinstance(filename, (list, tuple)):
        for f in filename:
            read_elegant_twiss_files(self, f, reset=False)
    elif os.path.isfile(filename):
        pre, ext = os.path.splitext(filename)
        lattice_name = os.path.basename(pre)
        self.sddsindex += 1
        elegant_object = SDDSFile(index=(self.sddsindex))
        elegant_object.read_file(pre + ".flr")
        elegant_object.read_file(pre + ".sig")
        elegant_object.read_file(pre + ".twi")
        elegant_object.read_file(pre + ".cen")
        elegant_data = elegant_object.data
        for k in elegant_data:
            # handling for multiple elegant runs per file (e.g. error simulations)
            # by default extract only the first run (in ELEGANT this is the fiducial)
            if isinstance(elegant_data[k], np.ndarray) and (elegant_data[k].ndim > 1):
                elegant_data[k] = elegant_data[k][0]
            else:
                elegant_data[k] = np.array(elegant_data[k])
        z = elegant_data["Z"]
        cp = elegant_data["pCentral0"] * self.E0
        ke = np.array(
            (np.sqrt(self.E0**2 + cp**2) - self.E0) / constants.elementary_charge
        )
        gamma = 1 + ke / self.E0_eV
        cp = ke / np.sqrt((gamma - 1) / (gamma + 1))
        beta = np.sqrt(1 - (gamma**-2))
        self.append_columns(
            len(z),
            z=z,
            s=elegant_data["s"],
            kinetic_energy=ke,
            cp=cp,
            gamma=gamma,
            p=cp * self.q_over_c,
            enx=elegant_data["enx"],
            ex=elegant_data["ex"],
            eny=elegant_data["eny"],
            ey=elegant_data["ey"],
            beta_x=elegant_data["betax"],
            alpha_x=elegant_data["alphax"],
            beta_y=elegant_data["betay"],
            alpha_y=elegant_data["alphay"],
            sigma_x=elegant_data["Sx"],
            sigma_y=elegant_data["Sy"],
            sigma_xp=elegant_data["Sxp"],
            sigma_yp=elegant_data["Syp"],
            sigma_t=elegant_data["St"],
            mean_x=elegant_data["Cx"],
            mean_y=elegant_data["Cy"],
            eta_x=elegant_data["etax"],
            eta_xp=elegant_data["etaxp"],
            eta_y=elegant_data["etay"],
            eta_yp=elegant_data["etayp"],
            sigma_p=elegant_data["Sdelta"],
            beta_x_beam=elegant_data["betaxBeam"],
            beta_y_beam=elegant_data["betayBeam"],
            alpha_x_beam=elegant_data["alphaxBeam"],
            alpha_y_beam=elegant_data["alphayBeam"],
            ecnx=elegant_data["ecnx"],
            ecny=elegant_data["ecny"],
            gamma_x=(1 + elegant_data["alphax"] ** 2) / elegant_data["betax"],
            gamma_y=(1 + elegant_data["alphay"] ** 2) / elegant_data["betay"],
            enz=0.0, ez=0.0, beta_z=0.0, gamma_z=0.0, alpha_z=0.0,
            t=z / (beta * constants.speed_of_light),
            sigma_z=elegant_data["St"] * (beta * constants.speed_of_light),
            sigma_cp=elegant_data["Sdelta"] * cp,
            mean_cp=cp * (1 + elegant_data["Cdelta"]),
            mux=elegant_data["psix"] / (2 * constants.pi),
            muy=elegant_data["psiy"] / (2 * constants.pi),
            element_name=elegant_data["ElementName"],
            lattice_name=lattice_name,
            # ## BEAM parameters
            eta_x_beam=elegant_data["s16"] / (elegant_data["s6"] ** 2),
            eta_xp_beam=elegant_data["s26"] / (elegant_data["s6"] ** 2),
            eta_y_beam=elegant_data["s36"] / (elegant_data["s6"] ** 2),
            eta_yp_beam=elegant_data["s46"] / (elegant_data["s6"] ** 2),
        )
