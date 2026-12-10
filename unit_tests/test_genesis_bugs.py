from types import SimpleNamespace as NS

from simba.Codes.Genesis.Genesis import (
    genesis_alter_beam_command,
    genesis_alter_field_command,
    genesis_lattice_command,
    genesis_profile_file_command,
    genesis_profile_polynom_command,
    genesis_setup_command,
    genesis_sort_command,
    genesis_sponrad_command,
    genesis_track_command,
    genesisLattice,
)


def _el(name, start, end):
    return NS(name=name, physical=NS(start=NS(z=start), end=NS(z=end)), magnetic=NS(length=end - start))


def test_chicane_uses_physical_positions():
    group = NS(elementObjects=[_el("D1", 0, 0.2), _el("D2", 1.2, 1.4), _el("D4", 3.0, 3.2)], r56=1e-4)
    fake = NS(
        chicanes="CH", groupObjects={"CH": group}, split_element=None,
        section=NS(to_genesis=lambda split_element, chicanes: chicanes),
    )
    ch = genesisLattice.writeElements(fake)["CH"]
    assert ch["drift_length"] == 1.0 and ch["length"] == 3.2


def test_lambda_is_written():
    assert "lambda = 2e-09" in genesis_alter_beam_command(**{"lambda": 2e-9}).write_Genesis()


def test_setup_seed_per_instance_and_bunchharm_one():
    kw = {"rootname": "a", "lattice": "b", "beamline": "c", "gamma0": 1, "lambda0": 1, "delz": 1, "npart": 1, "nbins": 1}
    seeds = {genesis_setup_command(**kw).seed for _ in range(5)}
    assert len(seeds) > 1
    assert "seed = 7" in genesis_setup_command(seed=7, **kw).write_Genesis()
    assert genesis_track_command(bunchharm=1).bunchharm == 1


def test_camelcase_and_profile_keywords_are_written():
    out = genesis_sponrad_command(doLoss=True).write_Genesis()
    assert "doLoss = 1" in out and "doSpread = 0" in out
    out = genesis_profile_file_command(label="p", xdata="f/x", ydata="f/y", isTime=True).write_Genesis()
    assert "isTime = 1" in out and "reverse = 0" in out
    assert "c3 = 2.0" in genesis_profile_polynom_command(label="p", c0=1.0, c3=2.0).write_Genesis()
    assert genesis_sort_command().write_Genesis() == "&sort\n&end\n"


def test_newer_genesis_keys_are_written_only_when_set():
    """Older Genesis builds abort on keys they do not know, so defaults write nothing new."""
    default = genesis_track_command().write_Genesis()
    assert "fft_fieldsolver" not in default and "periodic" not in default
    assert "fft_fieldsolver = 1" in genesis_track_command(fft_fieldsolver=True).write_Genesis()
    lattice = genesis_lattice_command(fielderror=1e-3, orbiterror=True, seed=7).write_Genesis()
    assert "fielderror = 0.001" in lattice and "orbiterror = 1" in lattice and "seed = 7" in lattice
    assert "fielderror" not in genesis_lattice_command(zmatch=1.0).write_Genesis()
    assert genesis_alter_field_command(scale_power=2.0).write_Genesis() == (
        "&alter_field\n\tscale_power = 2.0\n&end\n"
    )
