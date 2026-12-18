import simba.modules.beams as rbf  # noqa E402
from simba.modules.units import UnitValue
import pytest
import numpy as np
from scipy.constants import m_e, c, e, m_p
from typing import Dict
import os

@pytest.fixture
def simple_beam():
    np.random.seed(42)  # keep the randomly-generated beam reproducible across runs
    beam = rbf.Beam()
    particle_mass = UnitValue(m_e, "kg")
    E0 = UnitValue(particle_mass * c ** 2, "J")
    beam.particles.particle_rest_energy_eV = UnitValue(E0 / e, "eV/c")
    q_over_c = UnitValue(e / c, "C/(m/s)")

    beam_length = 1000
    bunch_charge = 100e-12
    beam.particles.x = UnitValue(np.random.normal(0, 1e-2, beam_length), "m")
    beam.particles.y = UnitValue(np.random.normal(0, 1e-2, beam_length), "m")
    beam.particles.z = UnitValue(np.random.normal(0, 1e-3, beam_length), "m")
    beam.particles.t = UnitValue(np.random.normal(0, 1e-3 / c, beam_length), "s")
    beam.particles.px = UnitValue(np.random.normal(0, 1e3 * q_over_c, beam_length), "kg*m/s")
    beam.particles.py = UnitValue(np.random.normal(0, 1e3 * q_over_c, beam_length), "kg*m/s")
    beam.particles.pz = UnitValue(np.random.normal(1e9 * q_over_c, 1e3 * q_over_c, beam_length), "kg*m/s")
    beam.particles.particle_mass = UnitValue(np.full(shape=beam_length, fill_value=m_e, dtype=np.float64), "kg")
    beam.particles.set_total_charge(bunch_charge)
    beam.particles.nmacro = UnitValue(np.full(shape=beam_length, fill_value=1, dtype=np.int64), "")
    beam.code = "simframe"
    beam.filename = "test.hdf5"
    beam.set_species("positron")
    return beam

def test_beam_matching(simple_beam):

    simple_beam.particles.rematch_x_plane(beta=10, alpha=-10, n_emit=1e-6)
    simple_beam.particles.rematch_y_plane(beta=5, alpha=10, n_emit=1e-6)

    assert all(
        np.isclose(
            [
                simple_beam.emittance.normalized_horizontal_emittance.val,
                simple_beam.emittance.normalized_vertical_emittance.val,
                simple_beam.twiss.beta_x,
                simple_beam.twiss.beta_y,
                simple_beam.twiss.alpha_x,
                simple_beam.twiss.alpha_y,
                simple_beam.sigmas.sigma_x,
                simple_beam.sigmas.sigma_y,
            ],
            [
                1e-6,
                1e-6,
                10,
                5,
                -10,
                10,
                np.sqrt(simple_beam.twiss.beta_x * simple_beam.emittance.horizontal_emittance),
                np.sqrt(simple_beam.twiss.beta_y * simple_beam.emittance.vertical_emittance)
            ]
        )
    )

    with pytest.warns(UserWarning, match="Both beta and alpha must be provided to rematch"):
        simple_beam.particles.rematch_x_plane(beta=1)
        simple_beam.particles.rematch_y_plane(beta=1)

    simple_beam.particles.rematch_x_plane_peak_i_slice(beta=10, alpha=-10, n_emit=1e-6)
    simple_beam.particles.rematch_y_plane_peak_i_slice(beta=5, alpha=10, n_emit=1e-6)
    assert all(
        np.isclose(
            [
                simple_beam.slice.slice_enx[simple_beam.slice.slice_max_peak_current_slice].val,
                simple_beam.slice.slice_beta_x[simple_beam.slice.slice_max_peak_current_slice].val,
                simple_beam.slice.slice_alpha_x[simple_beam.slice.slice_max_peak_current_slice].val,
                simple_beam.slice.slice_eny[simple_beam.slice.slice_max_peak_current_slice].val,
                simple_beam.slice.slice_beta_y[simple_beam.slice.slice_max_peak_current_slice].val,
                simple_beam.slice.slice_alpha_y[simple_beam.slice.slice_max_peak_current_slice].val,
            ],
            [
                1e-6,
                10,
                -10,
                1e-6,
                5,
                10,
            ],
            rtol=1e-01,
            atol=1e-02,
        )
    )
    # initial_beam.write_HDF5_beam_file('./fodo/BEGIN.hdf5')
    assert isinstance(simple_beam.mve.slice_6d_volume, np.ndarray)
    assert isinstance(simple_beam.mve.slice_density, np.ndarray)
    assert isinstance(simple_beam.mve.normalized_mve_horizontal_emittance, UnitValue)
    assert isinstance(simple_beam.mve.normalized_mve_vertical_emittance, UnitValue)
    assert isinstance(simple_beam.mve.horizontal_mve_emittance, UnitValue)
    assert isinstance(simple_beam.mve.vertical_mve_emittance, UnitValue)
    assert isinstance(simple_beam.mve.volume, float)

def test_beam_species(simple_beam):

    assert list(set(simple_beam.particles.particle_index)) == [2]
    simple_beam.particles.charge = UnitValue(
        np.full(
            shape=len(simple_beam.x),
            fill_value=-simple_beam.total_charge / len(simple_beam.x),
            dtype=np.float64
        ),
        "C"
    )
    assert list(set(simple_beam.particles.particle_index)) == [1]
    simple_beam.particles.particle_mass = UnitValue(
        np.full(
            shape=len(simple_beam.x),
            fill_value=m_p,
            dtype=np.float64
        ),
        "kg"
    )
    assert list(set(simple_beam.particles.particle_index)) == [4]
    simple_beam.particles.charge = UnitValue(
        np.full(
            shape=len(simple_beam.x),
            fill_value=simple_beam.total_charge / len(simple_beam.x),
            dtype=np.float64
        ),
        "C"
    )
    assert list(set(simple_beam.particles.particle_index)) == [3]
    with pytest.raises(ValueError):
        simple_beam.particles.get_particle_index(1, -1)

def test_model_dump(simple_beam):
    assert isinstance(simple_beam.model_dump(), Dict)

def test_other_derived_properties(simple_beam):
    for prop in [
        "xc",
        "xpc",
        "yc",
        "ypc",
        "deltap",
        "p",
        "brho",
        "E0_eV",
        "beta_gamma",
        "energy_x",
        "energy_y",
        "energy_z",
        "bx",
        "by",
        "kinetic_energy",
        "mean_energy",
    ]:
        assert isinstance(getattr(simple_beam, prop), UnitValue)

def test_rotate(simple_beam):
    vals_to_change = [
        "sigma_x",
        "sigma_z",
        "mean_x",
        "mean_z"
    ]
    vals_to_check = [
        "sigma_y",
        "mean_y",
    ]
    initial_change_vals = [getattr(simple_beam, v) for v in vals_to_change]
    initial_check_vals = [getattr(simple_beam, v) for v in vals_to_check]
    simple_beam.write_astra_beam_file('test.astra')
    simple_beam.read_astra_beam_file('test.astra')
    simple_beam.rotate_beam_xz(1)
    rotate_change_vals = [getattr(simple_beam, v) for v in vals_to_change]
    rotate_check_vals = [getattr(simple_beam, v) for v in vals_to_check]
    assert initial_change_vals != rotate_change_vals
    assert initial_check_vals != rotate_check_vals
    assert simple_beam.theta == 1
    simple_beam.unrotate_beam_xz()
    unrotate_change_vals = [getattr(simple_beam, v) for v in vals_to_change]
    unrotate_check_vals = [getattr(simple_beam, v) for v in vals_to_check]
    assert all(np.isclose(initial_change_vals, unrotate_change_vals))
    assert all(np.isclose(initial_check_vals, unrotate_check_vals))
    assert simple_beam.theta == 0.0
    os.remove('test.astra')

def test_centroids(simple_beam):
    q_over_c = UnitValue(e / c, "C/(m/s)")
    simple_beam.particles.x += 1
    simple_beam.particles.y += 2
    simple_beam.particles.z += 3
    simple_beam.particles.t += 4
    simple_beam.particles.px += 1e6 * q_over_c
    simple_beam.particles.py += 2e6 * q_over_c
    simple_beam.particles.pz += 3e6 * q_over_c

    assert all(
        np.isclose(
            [
                simple_beam.centroids.mean_x.val,
                simple_beam.centroids.mean_y.val,
                simple_beam.centroids.mean_z.val,
                simple_beam.centroids.mean_t.val,
            ],
            [
                1,
                2,
                3,
                4,
            ],
            rtol=1e-01,
            atol=1e-02,
        )
    )
    assert all(
        np.isclose(
            [
                simple_beam.centroids.mean_cpx.val,
                simple_beam.centroids.mean_cpy.val,
                simple_beam.centroids.mean_cpz.val,
            ],
            [
                1e6,
                2e6,
                1.003e9,
            ],
            rtol=1e-2,
            atol=1e-2,
        )
    )

def test_astra_write_leaves_a_serialisable_reference_index(simple_beam, tmp_path):
    import warnings

    simple_beam.write_astra_beam_file(str(tmp_path / "test.astra"))
    assert type(simple_beam.reference_particle_index) is int
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        simple_beam.model_dump()


def test_astra_round_trip_keeps_the_particle_order(simple_beam, tmp_path):
    """The writer rolls the reference to ASTRA's first row; reading with the index it returns
    puts every particle back where it was, also through a second ASTRA section."""
    coords = ("x", "cpx", "z", "cpz")
    original = [np.array(getattr(simple_beam, c).val) for c in coords]
    beam = simple_beam
    for section in range(2):
        filename = str(tmp_path / f"section{section}.astra")
        index = beam.write_astra_beam_file(filename)
        assert index > 0  # the bunch-mean particle is not the first, so the order was rolled
        beam = rbf.Beam()
        rbf.astra.read_astra_beam_file(beam, filename, reference_index=index)
        assert beam.reference_particle_index == index
        for coord, values in zip(coords, original):
            np.testing.assert_allclose(getattr(beam, coord).val, values, rtol=1e-10, atol=1e-15, err_msg=coord)


def test_astra_beam(simple_beam):
    simple_beam.write_astra_beam_file("test.astra")
    astra_beam = rbf.Beam("test.astra")
    assert all(
        np.isclose(
            [
                simple_beam.emittance.normalized_horizontal_emittance.val,
                simple_beam.emittance.normalized_vertical_emittance.val,
                simple_beam.twiss.beta_x,
                simple_beam.twiss.beta_y,
                simple_beam.twiss.alpha_x,
                simple_beam.twiss.alpha_y,
                simple_beam.sigmas.sigma_x,
                simple_beam.sigmas.sigma_y,
                simple_beam.sigmas.linear_chirp_z,
                simple_beam.sigmas.momentum_spread,
            ],
            [
                astra_beam.emittance.normalized_horizontal_emittance.val,
                astra_beam.emittance.normalized_vertical_emittance.val,
                astra_beam.twiss.beta_x,
                astra_beam.twiss.beta_y,
                astra_beam.twiss.alpha_x,
                astra_beam.twiss.alpha_y,
                astra_beam.sigmas.sigma_x,
                astra_beam.sigmas.sigma_y,
                astra_beam.sigmas.linear_chirp_z,
                astra_beam.sigmas.momentum_spread,
            ]
        )
    )
    assert all(
        np.isclose(
            [
                simple_beam.centroids.mean_x.val,
                simple_beam.centroids.mean_y.val,
                simple_beam.centroids.mean_z.val,
                simple_beam.centroids.mean_t.val,
                simple_beam.centroids.mean_cpx.val,
                simple_beam.centroids.mean_cpy.val,
                simple_beam.centroids.mean_cpz.val,
            ],
            [
                astra_beam.centroids.mean_x.val,
                astra_beam.centroids.mean_y.val,
                astra_beam.centroids.mean_z.val,
                astra_beam.centroids.mean_t.val,
                astra_beam.centroids.mean_cpx.val,
                astra_beam.centroids.mean_cpy.val,
                astra_beam.centroids.mean_cpz.val,
            ],
            rtol=1e-01,
            atol=1e-02,
        )
    )
    os.remove("test.astra")

def test_gdf_beam_keeps_its_charge(simple_beam, tmp_path):
    filename = str(tmp_path / "charge.gdf")
    simple_beam.write_gdf_beam_file(filename)
    gdf_beam = rbf.Beam()
    rbf.gdf.read_gdf_beam_file(gdf_beam, filename, position=None)
    assert np.ndim(gdf_beam.particles.total_charge) == 0
    assert np.isclose(float(gdf_beam.particles.total_charge), 100e-12)
    assert np.allclose(gdf_beam.particles.charge.val, simple_beam.particles.charge.val)


def test_gdf_beam(simple_beam):
    simple_beam.write_gdf_beam_file("test.gdf")
    gdf_beam = rbf.Beam("test.gdf")
    assert all(
        np.isclose(
            [
                simple_beam.emittance.normalized_horizontal_emittance.val,
                simple_beam.emittance.normalized_vertical_emittance.val,
                simple_beam.twiss.beta_x,
                simple_beam.twiss.beta_y,
                simple_beam.twiss.alpha_x,
                simple_beam.twiss.alpha_y,
                simple_beam.sigmas.sigma_x,
                simple_beam.sigmas.sigma_y,
                simple_beam.sigmas.linear_chirp_z,
                simple_beam.sigmas.momentum_spread,
            ],
            [
                gdf_beam.emittance.normalized_horizontal_emittance.val,
                gdf_beam.emittance.normalized_vertical_emittance.val,
                gdf_beam.twiss.beta_x,
                gdf_beam.twiss.beta_y,
                gdf_beam.twiss.alpha_x,
                gdf_beam.twiss.alpha_y,
                gdf_beam.sigmas.sigma_x,
                gdf_beam.sigmas.sigma_y,
                gdf_beam.sigmas.linear_chirp_z,
                gdf_beam.sigmas.momentum_spread,
            ]
        )
    )
    assert all(
        np.isclose(
            [
                simple_beam.centroids.mean_x.val,
                simple_beam.centroids.mean_y.val,
                simple_beam.centroids.mean_z.val,
                simple_beam.centroids.mean_t.val,
                simple_beam.centroids.mean_cpx.val,
                simple_beam.centroids.mean_cpy.val,
                simple_beam.centroids.mean_cpz.val,
            ],
            [
                gdf_beam.centroids.mean_x.val,
                gdf_beam.centroids.mean_y.val,
                gdf_beam.centroids.mean_z.val,
                gdf_beam.centroids.mean_t.val,
                gdf_beam.centroids.mean_cpx.val,
                gdf_beam.centroids.mean_cpy.val,
                gdf_beam.centroids.mean_cpz.val,
            ],
            rtol=1e-01,
            atol=1e-02,
        )
    )
    os.remove("test.gdf")

def test_sdds_beam(simple_beam):
    simple_beam.write_sdds_beam_file("test.sdds")
    sdds_beam = rbf.Beam("test.sdds")
    assert all(
        np.isclose(
            [
                simple_beam.emittance.normalized_horizontal_emittance.val,
                simple_beam.emittance.normalized_vertical_emittance.val,
                simple_beam.twiss.beta_x,
                simple_beam.twiss.beta_y,
                simple_beam.twiss.alpha_x,
                simple_beam.twiss.alpha_y,
                simple_beam.sigmas.sigma_x,
                simple_beam.sigmas.sigma_y,
                simple_beam.sigmas.linear_chirp_z,
                simple_beam.sigmas.momentum_spread,
            ],
            [
                sdds_beam.emittance.normalized_horizontal_emittance.val,
                sdds_beam.emittance.normalized_vertical_emittance.val,
                sdds_beam.twiss.beta_x,
                sdds_beam.twiss.beta_y,
                sdds_beam.twiss.alpha_x,
                sdds_beam.twiss.alpha_y,
                sdds_beam.sigmas.sigma_x,
                sdds_beam.sigmas.sigma_y,
                sdds_beam.sigmas.linear_chirp_z,
                sdds_beam.sigmas.momentum_spread,
            ]
        )
    )
    assert all(
        np.isclose(
            [
                simple_beam.centroids.mean_x.val,
                simple_beam.centroids.mean_y.val,
                simple_beam.centroids.mean_z.val,
                simple_beam.centroids.mean_t.val,
                simple_beam.centroids.mean_cpx.val,
                simple_beam.centroids.mean_cpy.val,
                simple_beam.centroids.mean_cpz.val,
            ],
            [
                sdds_beam.centroids.mean_x.val,
                sdds_beam.centroids.mean_y.val,
                sdds_beam.centroids.mean_z.val,
                sdds_beam.centroids.mean_t.val,
                sdds_beam.centroids.mean_cpx.val,
                sdds_beam.centroids.mean_cpy.val,
                sdds_beam.centroids.mean_cpz.val,
            ],
            rtol=1e-01,
            atol=1e-02,
        )
    )
    os.remove("test.sdds")

def test_ocelot_beam(simple_beam):
    simple_beam.write_ocelot_beam_file("test.ocelot.npz")
    ocelot_beam = rbf.Beam("test.ocelot.npz")
    assert all(
        np.isclose(
            [
                simple_beam.emittance.normalized_horizontal_emittance.val,
                simple_beam.emittance.normalized_vertical_emittance.val,
                simple_beam.twiss.beta_x,
                simple_beam.twiss.beta_y,
                simple_beam.twiss.alpha_x,
                simple_beam.twiss.alpha_y,
                simple_beam.sigmas.sigma_x,
                simple_beam.sigmas.sigma_y,
                simple_beam.sigmas.linear_chirp_z,
                simple_beam.sigmas.momentum_spread,
            ],
            [
                ocelot_beam.emittance.normalized_horizontal_emittance.val,
                ocelot_beam.emittance.normalized_vertical_emittance.val,
                ocelot_beam.twiss.beta_x,
                ocelot_beam.twiss.beta_y,
                ocelot_beam.twiss.alpha_x,
                ocelot_beam.twiss.alpha_y,
                ocelot_beam.sigmas.sigma_x,
                ocelot_beam.sigmas.sigma_y,
                ocelot_beam.sigmas.linear_chirp_z,
                ocelot_beam.sigmas.momentum_spread,
            ]
        )
    )
    assert all(
        np.isclose(
            [
                simple_beam.centroids.mean_x.val,
                simple_beam.centroids.mean_y.val,
                simple_beam.centroids.mean_z.val,
                simple_beam.centroids.mean_t.val,
                simple_beam.centroids.mean_cpx.val,
                simple_beam.centroids.mean_cpy.val,
                simple_beam.centroids.mean_cpz.val,
            ],
            [
                ocelot_beam.centroids.mean_x.val,
                ocelot_beam.centroids.mean_y.val,
                ocelot_beam.centroids.mean_z.val,
                ocelot_beam.centroids.mean_t.val,
                ocelot_beam.centroids.mean_cpx.val,
                ocelot_beam.centroids.mean_cpy.val,
                ocelot_beam.centroids.mean_cpz.val,
            ],
            rtol=1e-01,
            atol=1e-02,
        )
    )
    os.remove("test.ocelot.npz")

def test_sfhdf_beam(simple_beam):
    simple_beam.write_hdf5_beam_file("test.hdf5")
    sdhdf_beam = rbf.Beam("test.hdf5")
    assert all(
        np.isclose(
            [
                simple_beam.emittance.normalized_horizontal_emittance.val,
                simple_beam.emittance.normalized_vertical_emittance.val,
                simple_beam.twiss.beta_x,
                simple_beam.twiss.beta_y,
                simple_beam.twiss.alpha_x,
                simple_beam.twiss.alpha_y,
                simple_beam.sigmas.sigma_x,
                simple_beam.sigmas.sigma_y,
                simple_beam.sigmas.linear_chirp_z,
                simple_beam.sigmas.momentum_spread,
            ],
            [
                sdhdf_beam.emittance.normalized_horizontal_emittance.val,
                sdhdf_beam.emittance.normalized_vertical_emittance.val,
                sdhdf_beam.twiss.beta_x,
                sdhdf_beam.twiss.beta_y,
                sdhdf_beam.twiss.alpha_x,
                sdhdf_beam.twiss.alpha_y,
                sdhdf_beam.sigmas.sigma_x,
                sdhdf_beam.sigmas.sigma_y,
                sdhdf_beam.sigmas.linear_chirp_z,
                sdhdf_beam.sigmas.momentum_spread,
            ]
        )
    )
    assert all(
        np.isclose(
            [
                simple_beam.centroids.mean_x.val,
                simple_beam.centroids.mean_y.val,
                simple_beam.centroids.mean_z.val,
                simple_beam.centroids.mean_t.val,
                simple_beam.centroids.mean_cpx.val,
                simple_beam.centroids.mean_cpy.val,
                simple_beam.centroids.mean_cpz.val,
            ],
            [
                sdhdf_beam.centroids.mean_x.val,
                sdhdf_beam.centroids.mean_y.val,
                sdhdf_beam.centroids.mean_z.val,
                sdhdf_beam.centroids.mean_t.val,
                sdhdf_beam.centroids.mean_cpx.val,
                sdhdf_beam.centroids.mean_cpy.val,
                sdhdf_beam.centroids.mean_cpz.val,
            ],
            rtol=1e-01,
            atol=1e-02,
        )
    )
    os.remove("test.hdf5")

def test_cheetah_beam_chirp_sign(simple_beam):
    """A chirped bunch must survive the cheetah round trip with its chirp intact.

    Every RMS moment is even under z -> -z, so a flipped longitudinal axis is
    invisible in the emittances and beam sizes. It only shows up in the sign of
    the chirp here -- and downstream as an RF chirp that subtracts from the
    incoming one instead of adding to it, once a cavity is tracked.
    """
    from simba.modules.beams.cheetah import interpret_cheetah_particle_beam

    # impose a known chirp: the later a particle arrives, the higher its momentum
    t = simple_beam.particles.t.val
    pz = simple_beam.particles.pz.val
    simple_beam.particles.pz = UnitValue(pz * (1 + 10.0 * c * (t - t.mean())), "kg*m/s")

    def chirp(b):
        """d(dp/p)/dt -- signed, and immune to the sign convention used for z."""
        tt = b.particles.t.val - b.particles.t.val.mean()
        cp = b.particles.cp.val
        return np.polyfit(tt, (cp - cp.mean()) / cp.mean(), 1)[0]

    chirp_in = chirp(simple_beam)
    assert chirp_in > 0, "test beam has no chirp to preserve"

    parray = simple_beam.write_cheetah_beam_file("test.cheetah.hdf5")
    roundtripped = rbf.Beam()
    interpret_cheetah_particle_beam(roundtripped, parray)

    assert np.isclose(chirp(roundtripped), chirp_in, rtol=1e-3)

    # and the same again via the file, which is how beam() loads a cheetah dump
    from_file = rbf.Beam("test.cheetah.hdf5")
    assert np.isclose(chirp(from_file), chirp_in, rtol=1e-3)
    os.remove("test.cheetah.hdf5")
    # sigma_z is left out: the fixture sets z and t as independent random arrays,
    # so a z reconstructed from t cannot reproduce it
    for moment in ("sigma_x", "sigma_y", "momentum_spread"):
        assert np.isclose(
            getattr(roundtripped.sigmas, moment), getattr(simple_beam.sigmas, moment), rtol=1e-3
        )


def test_cheetah_lost_particles_are_dropped(simple_beam):
    """Cheetah's Aperture does not remove a lost particle, it sets its survival
    probability to 0, so the beam SIMBA reads back must leave it out."""
    from simba.modules.beams.cheetah import interpret_cheetah_particle_beam

    parray = simple_beam.write_cheetah_beam_file(write=False)
    n = len(simple_beam.x.val)
    lost = n // 4
    parray.survival_probabilities[:lost] = 0

    survivors = rbf.Beam()
    interpret_cheetah_particle_beam(survivors, parray)

    assert len(survivors.x.val) == n - lost
    assert np.allclose(survivors.x.val, simple_beam.x.val[lost:], rtol=0, atol=1e-12)
    assert np.isclose(abs(survivors.q.val), abs(simple_beam.q.val) * (n - lost) / n)


def test_resample(simple_beam):
    newlen = 10000
    newbeam = simple_beam.resample(newlen)
    for param in ["x", "y", "z", "px", "py", "pz"]:
        assert len(getattr(newbeam.particles, param)) == newlen


def test_hdf5_round_trip_keeps_status_and_reference_particle(simple_beam, tmp_path):
    simple_beam.particles.status = np.full(len(simple_beam.x), -1)
    simple_beam.reference_particle = np.arange(10.0)
    simple_beam.write_hdf5_beam_file(str(tmp_path / "b.hdf5"))
    newbeam = rbf.Beam()
    newbeam.read_hdf5_beam_file(str(tmp_path / "b.hdf5"), local=True)
    assert set(np.array(newbeam.particles.status)) == {-1}
    assert np.allclose(newbeam.reference_particle, np.arange(10.0))


def test_hdf5_writes_a_beam_no_code_has_read(simple_beam, tmp_path):
    simple_beam.code = None  # a generated beam, or one read from openPMD
    simple_beam.write_hdf5_beam_file(str(tmp_path / "b.hdf5"))
    newbeam = rbf.Beam(str(tmp_path / "b.hdf5"))
    for key in ["x", "y", "z", "t", "cpx", "cpy", "cpz"]:
        assert np.allclose(getattr(newbeam, key), getattr(simple_beam, key), rtol=1e-12, atol=0)
    assert np.isclose(float(newbeam.q), float(simple_beam.q), rtol=1e-12, atol=0)


@pytest.mark.parametrize("species", ["electron", "positron", "proton", "antiproton"])
def test_hdf5_keeps_the_species(simple_beam, tmp_path, species):
    simple_beam.set_species(species)
    simple_beam.write_hdf5_beam_file(str(tmp_path / "b.hdf5"))
    for back in rbf.load_file(str(tmp_path / "b.hdf5")), rbf.Beam(str(tmp_path / "b.hdf5")):
        assert back.species == species
        assert np.isclose(float(back.q), float(simple_beam.q), rtol=1e-12, atol=0)
        assert np.allclose(back.E0_eV, simple_beam.E0_eV, rtol=1e-12)


@pytest.mark.parametrize("name", ["b.hdf5", "b.astra", "b.gdf"])
def test_reading_a_file_keeps_each_particles_species(simple_beam, tmp_path, name):
    import copy
    electrons = copy.deepcopy(simple_beam)
    electrons.set_species("electron")
    simple_beam.absorb([electrons])  # positrons first, so positron is the primary species
    getattr(simple_beam, {".hdf5": "write_hdf5_beam_file", ".astra": "write_astra_beam_file",
                          ".gdf": "write_gdf_beam_file"}[os.path.splitext(name)[1]])(str(tmp_path / name))
    for back in rbf.load_file(str(tmp_path / name)), rbf.Beam(str(tmp_path / name)):
        assert back.species == "positron"
        # counts, not order: ASTRA moves its reference particle to the first row
        assert sorted(back.particle_species) == sorted(simple_beam.particle_species)
        assert np.isclose(float(np.sum(back.particles.charge)), 0, atol=1e-20)
        assert np.isclose(float(back.particles.total_charge), 0, atol=1e-20)


def test_a_reader_that_does_not_name_the_species_keeps_it(simple_beam, tmp_path):
    # GDF stores nmacro, not charge: make the fixture's nmacro (1) match its charge
    simple_beam.particles.nmacro = UnitValue(np.abs(simple_beam.particles.charge.val) / e, "")
    simple_beam.write_gdf_beam_file(str(tmp_path / "b.gdf"))  # a positron beam; the GDF reader sets no species
    for back in rbf.load_file(str(tmp_path / "b.gdf")), rbf.Beam(str(tmp_path / "b.gdf")):
        assert back.species == "positron"
        assert np.isclose(float(back.q), float(simple_beam.q), rtol=1e-9, atol=0)


def test_hdf5_cathode_flag_sets_status(simple_beam, tmp_path):
    simple_beam.write_hdf5_beam_file(str(tmp_path / "b.hdf5"), cathode=True)
    newbeam = rbf.Beam(str(tmp_path / "b.hdf5"))
    assert set(np.array(newbeam.particles.status)) == {-1}


def test_openpmd_alive_status_becomes_astra_standard_particle(simple_beam, tmp_path):
    """openPMD alive (1) is ASTRA's passive particle; it has to reach ASTRA as 5."""
    simple_beam.particles.status = np.ones(len(simple_beam.x))
    simple_beam.write_openpmd_beam_file(str(tmp_path / "b.openpmd.hdf5"))
    newbeam = rbf.Beam()
    newbeam.read_beam_file(str(tmp_path / "b.openpmd.hdf5"))
    newbeam.write_astra_beam_file(str(tmp_path / "b.astra"))
    assert set(np.loadtxt(tmp_path / "b.astra")[:, -1]) == {5}


def test_astra_file_keeps_the_reference_clock(simple_beam, tmp_path):
    """The reference's clock is its own t and the others' are relative to it. The writer
    doubled the reference's clock of a beam read from openPMD, where t is absolute, so
    each ASTRA line in a chain doubled the bunch's time; one read from ASTRA was right."""
    simple_beam.particles.t = UnitValue(np.array(simple_beam.particles.t.val) + 1e-8, "s")
    simple_beam.particles.status = np.ones(len(simple_beam.x))
    simple_beam.write_openpmd_beam_file(str(tmp_path / "b.openpmd.hdf5"))
    beam = rbf.Beam()
    beam.read_beam_file(str(tmp_path / "b.openpmd.hdf5"))
    t = 1e9 * np.array(beam.particles.t.val)
    beam.write_astra_beam_file(str(tmp_path / "b.astra"))
    data = np.loadtxt(tmp_path / "b.astra")
    t = np.roll(t, -beam.reference_particle_index)
    assert data[0, 6] == pytest.approx(t[0], rel=1e-11)
    np.testing.assert_allclose(data[1:, 6], t[1:] - t[0], atol=1e-9)  # ns, 12 digits
    back = rbf.Beam()
    back.read_astra_beam_file(str(tmp_path / "b.astra"))
    back.write_astra_beam_file(str(tmp_path / "c.astra"))  # from ASTRA, t relative (and from z): the same reference clock
    assert np.loadtxt(tmp_path / "c.astra")[0, 6] == pytest.approx(data[0, 6], rel=1e-11)
    # a reference particle in SI, as the SDDS and openPMD readers give one (ELEGANT's chicane before an ASTRA line), is not ns
    from pmd_beamphysics import ParticleGroup
    from simba.modules.beams.openpmd import read_particle_group
    indexed = rbf.Beam()
    read_particle_group(indexed, ParticleGroup(h5=str(tmp_path / "b.openpmd.hdf5")), reference_particle_index=0)
    indexed.write_astra_beam_file(str(tmp_path / "d.astra"))
    assert np.loadtxt(tmp_path / "d.astra")[0, 6] == pytest.approx(1e9 * indexed.particles.t.val[0], rel=1e-11)



def test_astra_screen_times_are_at_the_screen(tmp_path):
    """ASTRA writes a screen when the bunch's mean z is on it; its reference particle, 76 um behind here,
    is not. Each t is when that particle crosses the screen, not where the reference happens to be: they
    were 0.25 ps early through JFEL (and 67 fs late after the chicane, where the reference was ahead)."""
    from scipy.constants import c, m_e, e as qe
    rng = np.random.default_rng(1)
    n, screen, clock = 1000, 5.0101, 16.755  # m, ns
    dz = rng.normal(76e-6, 50e-6, n)  # from the reference
    dz[0] = 0.0
    pz = 35e6 * (1 + rng.normal(0, 4e-3, n))
    rows = np.zeros((n, 10))
    rows[:, 2] = np.r_[screen - 76e-6, dz[1:]]
    rows[:, 5] = np.r_[pz[0], pz[1:] - pz[0]]
    rows[0, 6] = clock
    rows[:, 7], rows[:, 8], rows[:, 9] = -1e-4, 1, 5
    np.savetxt(tmp_path / "s.astra", rows)
    z = screen - 76e-6 + dz
    beta = pz / np.hypot(pz, m_e * c**2 / qe)
    beam = rbf.Beam()
    beam.read_astra_beam_file(str(tmp_path / "s.astra"), zplane=screen)
    t = float(beam.particles.toffset) + np.array(beam.particles.t.val)
    np.testing.assert_allclose(t, 1e-9 * clock + (screen - z) / (beta * c), rtol=0, atol=1e-18)
    beam.write_astra_beam_file(str(tmp_path / "again.astra"))  # the reference on the screen, at its time there
    again = np.loadtxt(tmp_path / "again.astra")
    assert again[0, 2] == pytest.approx(screen, abs=1e-12)
    assert again[0, 6] == pytest.approx(1e9 * t[0], rel=1e-12)


def test_astra_reference_clock_is_when_it_is_at_its_z(simple_beam, tmp_path):
    """ASTRA starts every particle where its z puts it at the reference's clock; that was the reference's time
    at the plane instead, 0.1 to 0.3 ps out for a 1 mm bunch."""
    from scipy.constants import c
    plane, snapshot = 0.3, 2e-9  # m, s
    z, bz = np.array(simple_beam.z.val), np.array(simple_beam.bz.val)
    simple_beam.particles.t = UnitValue(snapshot + (plane - z) / (bz * c), "s")
    assert simple_beam.reference_particle is None
    simple_beam.write_astra_beam_file(str(tmp_path / "b.astra"), zplane=plane)
    assert np.loadtxt(tmp_path / "b.astra")[0, 6] == pytest.approx(1e9 * snapshot, abs=1e-9)  # 1 fs


def test_openpmd_s_is_the_standard_sposition_record_and_old_files_still_read(
    simple_beam, tmp_path
):
    import h5py

    path = str(tmp_path / "b.openpmd.hdf5")
    simple_beam.particles.status = np.ones(len(simple_beam.x))
    simple_beam.particles.s = UnitValue(2.5, "m")  # how codes set it: 0-d
    simple_beam.write_openpmd_beam_file(path)
    with h5py.File(path, "r") as f:
        record = f.visit(lambda name: name if name.endswith("sPosition") else None)
        assert record and "s" not in f[record].parent
    newbeam = rbf.Beam()
    newbeam.read_beam_file(path)
    assert float(newbeam.particles.s) == 2.5

    with h5py.File(path, "r+") as f:  # the pre-sPosition layout
        group = f[record].parent
        del group["sPosition"]
        group["s"] = 1.5
    oldbeam = rbf.Beam()
    oldbeam.read_beam_file(path)
    assert float(oldbeam.particles.s) == 1.5


def test_astra_clocks_are_relative_to_an_absolute_reference(simple_beam, tmp_path):
    """The reference particle's clock was doubled, putting ASTRA's whole bunch late or early by it."""
    simple_beam.particles.t = UnitValue(np.array(simple_beam.t) + 1e-9, "s")
    simple_beam.write_astra_beam_file(str(tmp_path / "b.astra"))
    clock = np.loadtxt(tmp_path / "b.astra")[:, 6]
    assert clock[0] == pytest.approx(1e9 * simple_beam.t[simple_beam.reference_particle_index])
    assert np.sort(np.r_[clock[0], clock[1:] + clock[0]]) == pytest.approx(np.sort(1e9 * np.array(simple_beam.t)))


def test_astra_clocks_survive_a_given_reference_and_a_round_trip(simple_beam, tmp_path):
    """A reference particle from openPMD has t in s, not ns: the clock was written as ~0.
    A beam read from ASTRA keeps its reference clock in toffset and must write the same file back."""
    simple_beam.particles.t = UnitValue(np.array(simple_beam.t) + 1e-7, "s")
    simple_beam.particles.status = np.full(len(simple_beam.x), 5)
    simple_beam.set_z_from_t(0.0, ref_index=0)
    simple_beam.write_astra_beam_file(str(tmp_path / "a.astra"))
    clock = np.loadtxt(tmp_path / "a.astra")[:, 6]
    assert clock[0] == pytest.approx(1e9 * simple_beam.t[0])
    assert clock[1:] + clock[0] == pytest.approx(1e9 * np.array(simple_beam.t)[1:])
    again = rbf.Beam(str(tmp_path / "a.astra"))
    again.write_astra_beam_file(str(tmp_path / "b.astra"))
    assert np.loadtxt(tmp_path / "b.astra")[:, 6] == pytest.approx(clock)


def test_apply_mask(simple_beam):
    mask = np.array(simple_beam.x) > 0
    simple_beam.particles.apply_mask(mask)
    assert len(simple_beam.x) == len(simple_beam.particles.charge) == mask.sum()
    assert simple_beam.particles.x.units == "m"


def test_energies(simple_beam):
    cp = np.array(simple_beam.particles.cp)
    E0 = np.mean(simple_beam.particles.particle_rest_energy_eV)
    energy = np.sqrt(cp**2 + E0**2)
    assert np.isclose(np.mean(simple_beam.particles.kinetic_energy) / e, np.mean(energy - E0))
    assert np.isclose(simple_beam.centroids.c_en, np.mean(energy))


def test_slice_cpbins_keeps_time_bins(simple_beam):
    current = np.array(simple_beam.slice.slice_current)
    assert len(simple_beam.slice.slice_cpbins) > 0
    assert np.allclose(current, np.array(simple_beam.slice.slice_current))
    assert simple_beam.slice.slice_analysis(density=True)[-1] > 0


def test_unknown_attribute_raises(simple_beam):
    assert not hasattr(simple_beam, "not_a_beam_attribute")
    assert simple_beam.E0_eV is not None


def test_resample_sets_t(simple_beam):
    assert len(simple_beam.resample(100).particles.t) == 100


def test_plot_single_key(simple_beam):
    import matplotlib
    matplotlib.use("Agg")
    from simba.modules.beams import plot
    plot.plot(simple_beam, keys="x")


def _kde_backend(use_scipy):
    import matplotlib
    matplotlib.use("Agg")
    from simba.modules.beams import plot
    if not use_scipy and not plot.fast_kde_installed:
        pytest.skip("fastKDE is not installed")
    return plot


@pytest.mark.parametrize("use_scipy", [True, False])
def test_get_screen_image_is_what_plot_screen_image_draws(simple_beam, use_scipy):
    """plotScreenImage read beam.filename for nothing, so an in-memory beam raised
    TypeError; getScreenImage indexed the beam, which a SIMBA beam does not allow,
    and its SciPy grid was laid out [x, y] where fastKDE's is [y, x]."""
    plot = _kde_backend(use_scipy)
    simple_beam.filename = None
    # skewed in x, so a PDF the wrong way round shows
    simple_beam.particles.x = UnitValue(
        np.random.default_rng(1).exponential(1e-2, len(simple_beam.x)), "m"
    )
    fig, ax = plot.plot_screen_image(simple_beam, keys=["x", "y"], use_scipy=use_scipy)
    v1, v2, pdf, _, labelx, labely = plot.get_screen_image(
        simple_beam, keys=["x", "y"], use_scipy=use_scipy
    )
    assert v1.ndim == v2.ndim == 1 and pdf.shape == (len(v2), len(v1))
    assert np.array_equal(ax.collections[-1].get_array().reshape(pdf.shape), pdf)
    assert (labelx, labely) == (ax.get_xlabel(), ax.get_ylabel())
    x_peak = v1[pdf.sum(axis=0).argmax()]
    y_peak = v2[pdf.sum(axis=1).argmax()]
    assert x_peak < np.median(simple_beam.x) * 1e3  # x in mm, below its median
    assert abs(y_peak) < 5  # y in mm, sigma 10 mm, centred


@pytest.mark.parametrize("use_scipy", [True, False])
@pytest.mark.parametrize("marginals", [False, True])
def test_screen_image_title(simple_beam, marginals, use_scipy):
    """`title` was accepted and ignored, and marginals crashed with SciPy."""
    plot = _kde_backend(use_scipy)
    fig, ax = plot.plot_screen_image(
        simple_beam, keys=["x", "y"], use_scipy=use_scipy, marginals=marginals, title="screen 1"
    )
    assert [a.get_title() for a in fig.axes if a.get_title()] == ["screen 1"]


def test_astra_write_with_index_array(simple_beam, tmp_path):
    simple_beam.filename = str(tmp_path / "run.openpmd.hdf5")
    simple_beam.write_astra_beam_file(index=np.full(len(simple_beam.x), 3))
    assert (tmp_path / "run.astra").exists()


def test_beam_group_add_directory(simple_beam, tmp_path):
    simple_beam.write_hdf5_beam_file(str(tmp_path / "a.hdf5"))
    simple_beam.write_hdf5_beam_file(str(tmp_path / "b.hdf5"))
    assert len(rbf.BeamGroup(filenames=str(tmp_path))) == 2


def test_setting_particle_data_on_the_beam_sticks(simple_beam):
    simple_beam.z = UnitValue(np.zeros(len(simple_beam.x)), units="m")
    assert not np.any(simple_beam.z) and not np.any(simple_beam._beam.z)
    gamma = simple_beam.gamma
    with pytest.warns(UserWarning, match="cannot be set"):
        simple_beam.gamma = 0
    assert np.array_equal(simple_beam.gamma, gamma)


@pytest.mark.parametrize("mass", [m_e, m_p])
def test_opal_reader_detects_the_species(tmp_path, mass):
    import h5py

    n, charge = 4, -1e-12
    filename = str(tmp_path / "run_opal.h5")
    with h5py.File(filename, "w") as f:
        step = f.create_group("Step#0")
        # OPAL's TotalMass is labelled MeV but written in GeV
        step.attrs["TotalMass"] = [mass * c**2 / e * 1e-9 * abs(charge) / e]
        step.attrs["TotalCharge"] = [charge]
        for key in ["x", "y", "px", "py", "time"]:
            step[key] = np.zeros(n)
        step["pz"] = np.full(n, 10.0)
    beam = rbf.Beam()
    rbf.opal.read_opal_beam_file(beam, filename)
    assert beam._beam.particle_mass.val[0] == pytest.approx(mass, rel=1e-6)
