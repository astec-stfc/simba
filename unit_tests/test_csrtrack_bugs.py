from types import SimpleNamespace

from simba.codes.csrtrack.csrtrack import CsrTrackLattice


def test_csr_is_off_unless_asked_for():
    """CSRTrack rejects a type-less forces block; with none it tracks without self force."""
    fake = SimpleNamespace(file_block={}, csrtrack_headers={"forces": object()}, csr_enable=True)
    CsrTrackLattice.set_csr_mode(fake)
    assert "forces" not in fake.csrtrack_headers


def test_csr_mode_sets_the_force_type():
    fake = SimpleNamespace(file_block={"csr": {"csr_mode": "1D"}}, csrtrack_headers={}, csr_enable=True)
    CsrTrackLattice.set_csr_mode(fake)
    assert "type=projected" in fake.csrtrack_headers["forces"].write_csrtrack()


def test_csr_enable_off_turns_csr_mode_off():
    fake = SimpleNamespace(file_block={"csr": {"csr_mode": "1D"}}, csrtrack_headers={}, csr_enable=False)
    CsrTrackLattice.set_csr_mode(fake)
    assert "forces" not in fake.csrtrack_headers
