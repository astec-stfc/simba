"""``mr`` runs gpt through cmd without quoting its path, so the crest scan needs one with no spaces."""

import os

import pytest

from simba.Codes.GPT.GPT import _without_spaces


def test_a_path_without_spaces_is_left_alone():
    assert _without_spaces("/opt/gpt/bin/gpt") == "/opt/gpt/bin/gpt"


@pytest.mark.skipif(os.name != "nt", reason="8.3 names are a Windows thing")
def test_a_windows_path_with_spaces_gets_its_short_name(tmp_path):
    folder = tmp_path / "Program Files"
    folder.mkdir()
    (folder / "gpt.exe").write_text("")
    assert " " not in _without_spaces(str(folder / "gpt.exe"))


class _Executables(dict):
    settings = {"docker": {"image": "ghcr.io/astec-stfc/simcodes-docker:test"}}


def _gpt(cmd):
    """A stand-in for gptLattice with the gpt command ``cmd``: just what gpt_tool and gpt_inner use."""
    from types import SimpleNamespace
    from simba.Codes.GPT.GPT import gptLattice
    lattice = SimpleNamespace(code="gpt", executables=_Executables(gpt=cmd))
    lattice._gpt_split = lambda: gptLattice._gpt_split(lattice)
    return (lambda name: gptLattice.gpt_tool(lattice, name)), (lambda: gptLattice.gpt_inner(lattice))


def test_companion_programs_natively():
    tool, inner = _gpt(["/opt/GPT3.3.6/bin/gpt", "-j", "4"])
    assert tool("gdfa") == ["/opt/GPT3.3.6/bin/gdfa"]
    assert inner() == ["/opt/GPT3.3.6/bin/gpt", "-j", "4"]


def test_companion_programs_in_docker():
    """The companion runs in the container gpt runs in (the user's GPT is mounted there), without gpt's arguments."""
    image = _Executables.settings["docker"]["image"]
    tool, inner = _gpt(["docker", "run", "--rm", "-e", "GPTLICENSE", "--entrypoint", "/simba-codes/GPT/bin/gpt",
                        "-v", "/w:/workdir", image, "-j", "4"])
    assert tool("mr") == ["docker", "run", "--rm", "-e", "GPTLICENSE", "--entrypoint", "/simba-codes/GPT/bin/mr",
                          "-v", "/w:/workdir", image]
    assert inner() == ["/simba-codes/GPT/bin/gpt", "-j", "4"]  # as mr, in the container, runs it


def test_companion_programs_in_apptainer():
    tool, inner = _gpt(["apptainer", "exec", "--bind", "/w:/workdir", "/s/simcodes.sif", "/simba-codes/GPT/bin/gpt", "-j", "4"])
    assert tool("gdfa") == ["apptainer", "exec", "--bind", "/w:/workdir", "/s/simcodes.sif", "/simba-codes/GPT/bin/gdfa"]
    assert inner() == ["/simba-codes/GPT/bin/gpt", "-j", "4"]
