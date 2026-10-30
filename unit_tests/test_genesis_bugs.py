from types import SimpleNamespace

from simba.codes.genesis.genesis import (
    GenesisAlterBeamCommand,
    GenesisSetupCommand,
    GenesisTrackCommand,
    GenesisLattice,
)


def _el(name, start, end):
    return SimpleNamespace(name=name, physical=SimpleNamespace(start=SimpleNamespace(z=start), end=SimpleNamespace(z=end)), magnetic=SimpleNamespace(length=end - start))


def test_chicane_uses_physical_positions():
    group = SimpleNamespace(element_objects=[_el("D1", 0, 0.2), _el("D2", 1.2, 1.4), _el("D4", 3.0, 3.2)], r56=1e-4)
    fake = SimpleNamespace(
        chicanes="CH", group_objects={"CH": group}, split_element=None,
        section=SimpleNamespace(to_genesis=lambda split_element, chicanes: chicanes),
    )
    ch = GenesisLattice.write_elements(fake)["CH"]
    assert ch["drift_length"] == 1.0 and ch["length"] == 3.2


def test_lambda_is_written():
    assert "lambda = 2e-09" in GenesisAlterBeamCommand(**{"lambda": 2e-9}).write_genesis()


def test_setup_seed_per_instance_and_bunchharm_one():
    kw = {"rootname": "a", "lattice": "b", "beamline": "c", "gamma0": 1, "lambda0": 1, "delz": 1, "npart": 1, "nbins": 1}
    seeds = {GenesisSetupCommand(**kw).seed for _ in range(5)}
    assert len(seeds) > 1
    assert "seed = 7" in GenesisSetupCommand(seed=7, **kw).write_genesis()
    assert GenesisTrackCommand(bunchharm=1).bunchharm == 1
