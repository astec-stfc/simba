import hashlib
import os
import pytest
from simba.Codes import fetch_codes as fc

GOOD = b"known-good binary"
FILES = {"ASTRA/Astra": ("https://desy.example/Astra", hashlib.sha256(GOOD).hexdigest())}


@pytest.fixture
def served(monkeypatch):
    """What each URL serves (None: unreachable), and the URLs asked for."""
    urls, asked = {}, []
    monkeypatch.setattr(fc, "FILES", FILES)
    monkeypatch.setattr(fc, "_download", lambda url: asked.append(url) or urls.get(url))
    monkeypatch.setattr(fc, "fetch_rftrack", lambda: False)
    monkeypatch.setattr(fc.platform, "system", lambda: "Linux")
    monkeypatch.setattr(fc.platform, "machine", lambda: "x86_64")
    return urls, asked


def test_from_desy(tmp_path, served):
    urls, asked = served
    urls["https://desy.example/Astra"] = GOOD
    assert fc.fetch_codes(str(tmp_path)) == [str(tmp_path / "ASTRA" / "Astra")]
    assert (tmp_path / "ASTRA" / "Astra").read_bytes() == GOOD
    assert os.access(tmp_path / "ASTRA" / "Astra", os.X_OK)
    assert asked == ["https://desy.example/Astra"]


def test_a_new_version_from_desy_is_kept_and_said(tmp_path, served, capsys):
    urls, _ = served
    urls["https://desy.example/Astra"] = b"a new version"
    fc.fetch_codes(str(tmp_path))
    assert (tmp_path / "ASTRA" / "Astra").read_bytes() == b"a new version"
    assert "a new version: sha256" in capsys.readouterr().out


def test_only_from_desy_and_nothing_written_when_it_is_down(tmp_path, served):
    _, asked = served
    with pytest.raises(RuntimeError, match="try again later"):
        fc.fetch_codes(str(tmp_path))
    assert asked == ["https://desy.example/Astra"]  # no copy from anywhere else: DESY's licence does not allow one
    assert not (tmp_path / "ASTRA").exists()


def test_one_file_down_does_not_stop_the_others(tmp_path, served, monkeypatch):
    urls, _ = served
    monkeypatch.setattr(fc, "FILES", {"CSRTrack/csrtrack": ("https://desy.example/csrtrack", "0" * 64), **FILES})
    urls["https://desy.example/Astra"] = GOOD
    with pytest.raises(RuntimeError, match="CSRTrack/csrtrack") as error:
        fc.fetch_codes(str(tmp_path))
    assert "ASTRA" not in str(error.value)
    assert (tmp_path / "ASTRA" / "Astra").read_bytes() == GOOD


def test_a_file_already_there_is_kept(tmp_path, served):
    urls, asked = served
    (tmp_path / "ASTRA").mkdir()
    (tmp_path / "ASTRA" / "Astra").write_bytes(b"my own build")
    assert fc.fetch_codes(str(tmp_path)) == []
    assert (tmp_path / "ASTRA" / "Astra").read_bytes() == b"my own build"
    assert asked == []


def test_desy_terms_are_said_before_downloading(tmp_path, served, capsys):
    served[0]["https://desy.example/Astra"] = GOOD
    fc.fetch_codes(str(tmp_path))
    out = capsys.readouterr().out
    assert out.index("you agree to DESY's terms") < out.index("fetched")


def test_off_linux_they_are_fetched_for_the_container(tmp_path, served, monkeypatch, capsys):
    served[0]["https://desy.example/Astra"] = GOOD
    monkeypatch.setattr(fc.platform, "system", lambda: "Darwin")
    assert fc.fetch_codes(str(tmp_path)) == [str(tmp_path / "ASTRA" / "Astra")]
    assert "container_runtime" in capsys.readouterr().out


def test_only_the_codes_asked_for(tmp_path, served, monkeypatch, capsys):
    installed = []
    monkeypatch.setattr(fc, "fetch_rftrack", lambda: installed.append(True) or True)
    assert fc.fetch_codes(str(tmp_path), codes=["CSRTrack"]) == ["RF-Track"]
    assert installed and served[1] == []
    assert "DESY" not in capsys.readouterr().out
    installed.clear()
    served[0]["https://desy.example/Astra"] = GOOD
    assert fc.fetch_codes(str(tmp_path), rftrack=False, codes=["ASTRA"]) == [str(tmp_path / "ASTRA" / "Astra")]
    assert not installed


@pytest.fixture
def pip(monkeypatch):
    """The commands run, each returning ``pip.returncode``."""
    class Pip(list):
        returncode = 0
    runs = Pip()
    monkeypatch.setattr(fc.subprocess, "run", lambda cmd: runs.append(cmd) or type("R", (), {"returncode": runs.returncode}))
    return runs


def test_rftrack_already_installed_is_not_reinstalled(pip, monkeypatch):
    monkeypatch.setattr(fc.importlib.util, "find_spec", lambda name: object())
    assert fc.fetch_rftrack() is False and pip == []


def test_rftrack_is_pip_installed_into_this_python(pip, monkeypatch):
    monkeypatch.setattr(fc.importlib.util, "find_spec", lambda name: None)
    assert fc.fetch_rftrack() is True
    assert pip == [[fc.sys.executable, "-m", "pip", "install", "RF-Track"]]
    pip.returncode = 1
    with pytest.raises(RuntimeError, match="pip install RF-Track"):
        fc.fetch_rftrack()


def test_cli_codes_picks_which_to_download(monkeypatch):
    from simba.Codes.Executables import main
    calls = []
    monkeypatch.setattr(fc, "fetch_codes", lambda simcodes, rftrack, codes: calls.append(codes))
    main(["fetch", "--codes", "ASTRA"])
    main(["fetch"])
    assert calls == [["ASTRA"], ["ASTRA", "CSRTrack"]]
    with pytest.raises(SystemExit):
        main(["fetch", "--codes", "astra"])
