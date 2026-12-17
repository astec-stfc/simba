"""`chicane.set_angle` on a lattice that does not run down the world z axis."""

import types

import numpy as np
import pytest

from laura.models.element import Dipole, Marker
from laura.utils.rotation_matrix import euler_angles_to_rotation_matrix
from simba.framework_objects import Chicane

LZ = 0.2
DIPOLE_Z = (0.1, 1.3, 3.3, 4.5)
MARKER_Z = (2.0, 2.8)
NAMES = [f"D{i}" for i in range(1, 5)] + [f"M{i}" for i in range(1, 3)]


def _build(theta0, tilt=0.0):
    """A four-dipole chicane on the axis `theta0`, straight and on-crest to start with."""
    rotation = euler_angles_to_rotation_matrix(theta0, 0.0, 0.0)
    elements = {}
    for i, _ in enumerate(DIPOLE_Z, start=1):
        d = Dipole(name=f"D{i}", hardware_class="Magnet", machine_area="TEST")
        d.physical.length = LZ
        d.magnetic.length = LZ
        d.magnetic.angle = 0.0
        d.magnetic.tilt = tilt
        elements[d.name] = d
    for i, _ in enumerate(MARKER_Z, start=1):
        m = Marker(name=f"M{i}", hardware_class="Marker", hardware_type="Marker",
                   machine_area="TEST")
        elements[m.name] = m
    for name, z in zip(NAMES, DIPOLE_Z + MARKER_Z):
        p = elements[name].physical
        p.global_rotation.theta = theta0
        x, _, zz = rotation @ np.array([0.0, 0.0, z])
        p.middle = {"x": x, "y": 0.0, "z": zz}
    framework = types.SimpleNamespace(element_objects=elements, group_objects={})
    group = Chicane("bc", framework, "chicane", list(NAMES[:4]))
    return group, elements, rotation


def _layout(elements):
    return {
        name: (
            np.asarray(e.physical.middle.array),
            float(e.physical.global_rotation.theta),
            float(e.physical.length),
        )
        for name, e in elements.items()
    }


@pytest.mark.parametrize("angle", [0.0, 0.1185])
def test_rotated_chicane_is_the_straight_one_turned(angle):
    straight_group, straight, _ = _build(0.0)
    turned_group, turned, rotation = _build(0.61)
    straight_group.set_angle(angle)
    turned_group.set_angle(angle)

    for name, (pos, theta, length) in _layout(straight).items():
        pos_turned, theta_turned, length_turned = _layout(turned)[name]
        assert rotation.T @ pos_turned == pytest.approx(pos, abs=1e-12)
        assert theta_turned == pytest.approx(theta + 0.61, abs=1e-12)
        assert length_turned == pytest.approx(length, abs=1e-12)


def test_zeroing_puts_everything_back_on_the_axis():
    """What `dipoleangle: 0` is for: no bend, and nothing left standing off the line."""
    group, elements, rotation = _build(0.61)
    group.set_angle(0.1185)
    group.set_angle(0.0)
    origin = group._design_axis[1]
    across = rotation.T[0]
    for name, e in elements.items():
        offset = np.dot(np.asarray(e.physical.middle.array) - origin, across)
        assert offset == pytest.approx(0.0, abs=1e-12), name
        assert e.physical.global_rotation.theta == pytest.approx(0.61, abs=1e-12)
    for name in NAMES[:4]:
        assert elements[name].magnetic.angle == pytest.approx(0.0, abs=1e-15)
        assert elements[name].physical.length == pytest.approx(LZ, abs=1e-12)


@pytest.mark.parametrize("angle", [0.095, 0.13])
def test_layout_closes_and_follows_lauras_frame_convention(angle):
    """The layout a geometry-following code (Bmad) needs: closed, with signs as LAURA reads them.

    In LAURA theta > 0 points the beam axis to -x and a positive bend turns it
    to +x, so the frame after a +angle bend has theta = -angle; each bend is
    placed by its entrance frame and has the sign of its own bend.
    """
    group, elements, _ = _build(0.0)
    group.set_angle(angle)
    d1, d2, d3, d4 = (elements[f"D{i}"].physical for i in range(1, 5))
    assert d1.start.x == pytest.approx(0.0, abs=1e-12)
    assert d4.end.x == pytest.approx(0.0, abs=1e-9)
    assert d2.end.x == pytest.approx(d3.start.x, abs=1e-9)
    assert [d.global_rotation.theta for d in (d1, d2, d3, d4)] == pytest.approx([0.0, -angle, 0.0, angle])
    assert [float(d._physical_angle) for d in (d1, d2, d3, d4)] == pytest.approx([angle, -angle, -angle, angle])
    for name in ("M1", "M2"):  # between dipoles 2 and 3: parallel to the axis
        assert elements[name].physical.global_rotation.theta == pytest.approx(0.0, abs=1e-12)
    # the end frame of each bend is the entrance frame of the next straight
    assert np.asarray(d1.end_rotation_matrix) @ [0, 0, 1] == pytest.approx(
        np.asarray(d2.rotation_matrix) @ [0, 0, 1], abs=1e-12)


def test_r56_adds_the_drift_and_two_thirds_of_a_dipole():
    group, elements, _ = _build(0.0)
    group.set_angle(0.1)
    dipole_length = elements["D1"].magnetic.length
    assert group.r56 == pytest.approx(2 * group.angle**2 * (group.drift_d1_to_d2 + 2 * dipole_length / 3))
    assert group.drift_d1_to_d2 > 0.9


def test_set_angle_to_the_angle_a_bent_lattice_has_changes_nothing():
    """#27: a dipole's length is its arc; its z extent is rho * sin(theta), not the length."""
    group, elements, _ = _build(0.0)
    group.set_angle(0.13)
    before = _layout(elements)
    # a fresh group sees the lattice already bent, as when it is loaded
    fresh = Chicane("bc", types.SimpleNamespace(element_objects=elements, group_objects={}),
                    "chicane", list(NAMES[:4]))
    fresh.set_angle(0.13)
    for name, (pos, theta, length) in _layout(elements).items():
        assert pos == pytest.approx(before[name][0], abs=1e-12), name
        assert theta == pytest.approx(before[name][1], abs=1e-12), name
        assert length == pytest.approx(before[name][2], abs=1e-12), name
    fresh.set_angle(0.0)
    assert elements["D1"].physical.length == pytest.approx(LZ, abs=1e-12)


@pytest.mark.parametrize("angle", [0.0, 0.1355])
def test_a_vertical_chicane_is_the_horizontal_one_rolled(angle):
    """Dipoles with tilt pi/2 (EuXFEL's BCs) are laid out in y: a positive bend goes to +y."""
    flat_group, flat, _ = _build(0.0)
    up_group, up, _ = _build(0.0, tilt=np.pi / 2)
    flat_group.set_angle(angle)
    up_group.set_angle(angle)
    roll = euler_angles_to_rotation_matrix(0.0, 0.0, np.pi / 2)
    for name, e in flat.items():
        p, q = e.physical, up[name].physical
        for face in ("middle", "start", "end"):
            assert np.asarray(getattr(q, face).array) == pytest.approx(
                roll @ np.asarray(getattr(p, face).array), abs=1e-12), (name, face)
        assert np.asarray(q.rotation_matrix)[:, 2] == pytest.approx(
            roll @ np.asarray(p.rotation_matrix)[:, 2], abs=1e-12), name
        assert q.length == pytest.approx(p.length, abs=1e-12), name


def test_a_loaded_vertical_chicane_is_left_where_it_is():
    """A lattice read from YAML holds its orientation in `rotation`, not `global_rotation`."""
    group, elements, _ = _build(0.0, tilt=np.pi / 2)
    group.set_angle(0.1355)
    for e in elements.values():
        r, g = e.physical.rotation, e.physical.global_rotation
        r.theta, r.phi, g.theta, g.phi = r.theta + g.theta, r.phi + g.phi, 0.0, 0.0
    before = {n: (np.asarray(e.physical.middle.array), np.asarray(e.physical.rotation_matrix))
              for n, e in elements.items()}
    fresh = Chicane("bc", types.SimpleNamespace(element_objects=elements, group_objects={}),
                    "chicane", list(NAMES[:4]))
    fresh.set_angle(0.1355)
    for name, e in elements.items():
        assert np.asarray(e.physical.middle.array) == pytest.approx(before[name][0], abs=1e-12), name
        assert np.asarray(e.physical.rotation_matrix) == pytest.approx(before[name][1], abs=1e-12), name
