"""Cheetah's space charge, against the envelope equation (see test_impactx)."""

import os
import shutil
import warnings

import numpy as np
import pytest

pytest.importorskip("cheetah")

from helpers import fodo_machine, read_beam
from laura.models.element import Marker

import simba.framework as fw
from simba.codes.generators import FrameworkGenerator


def test_space_charge_grows_a_round_bunch_as_the_envelope_equation_says(tmp_path):
    """1 mm, cold, 100 pC at 5 MeV/c over 2 m becomes 1.496 mm; ImpactX gives 1.467, Xsuite 1.439."""
    FrameworkGenerator(
        global_parameters={"master_subdir": str(tmp_path)},
        filename="M1.openpmd.hdf5", initial_momentum=5e6,
        sigma_x=1e-3, sigma_px=1, sigma_y=1e-3, sigma_py=1, sigma_z=1e-3, sigma_pz=1,
        gaussian_cutoff_x=5, gaussian_cutoff_y=5, gaussian_cutoff_z=5,
        gaussian_cutoff_px=5, gaussian_cutoff_py=5, gaussian_cutoff_pz=5,
        charge=100e-12, number_of_particles=20000,
    ).write()
    beam = read_beam(str(tmp_path), "M1")
    drift = [Marker(name="MID", machine_area="FODO", hardware_class="Marker",
                    physical={"middle": {"x": 0.0, "y": 0.0, "z": 2.0}})]
    growth = {}
    for charge in ("3d", "False"):
        directory = tmp_path / charge
        machine, _, section = fodo_machine(directory, middle=list(drift))
        settings = fw.FrameworkSettings()
        settings.files = {"FODO": {
            "code": "cheetah", "charge": {"space_charge_mode": charge}, "input": {},
            "output": {"start_element": "M1", "end_element": "M3"},
            "lsc_enable": False, "csr_enable": False,
        }}
        settings.layout = machine.layout
        settings.section = section
        settings.element_list = f"{directory}/lattice"
        framework = fw.Framework(machine=machine, directory=str(directory), clean=True, verbose=False)
        framework.load_settings(settings=settings)
        shutil.copy(tmp_path / "M1.openpmd.hdf5", os.path.join(framework.subdirectory, "M1.openpmd.hdf5"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            framework.track()
        out = read_beam(framework.subdirectory, "M3")
        growth[charge] = np.std(out.x.val) / np.std(beam.x.val)
    assert growth["3d"] == pytest.approx(1.496, rel=0.03)
    assert growth["False"] == pytest.approx(1, abs=1e-3)
