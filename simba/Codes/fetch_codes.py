"""
Download ASTRA (with its generator) and the serial CSRTrack into a SimCodes directory, and install RF-Track:
``simba-codes fetch``.

ASTRA and CSRTrack come from DESY's user pages, and only from there: DESY allows their free non-commercial use but not
passing them on, so neither SIMBA nor the simcodes images carry copies. DESY's pages are down at times; then fetch
again later, or copy the binaries from elsewhere into the SimCodes directory.

RF-Track is pip-installed from PyPI, where CERN publishes it under its own licence (free use, no redistribution).
"""
import hashlib
import http.client
import importlib.util
import os
import platform
import subprocess
import sys
import urllib.request

FETCHED_SIMCODES = os.path.join(os.path.expanduser("~"), ".local", "share", "simba", "simcodes")
"""Where ``simba-codes fetch`` puts the codes by default, and the last place :mod:`SIMBA` looks for a SimCodes directory."""

DESY_TERMS = (
    "Downloading {codes} from DESY. ASTRA and CSRTrack are DESY's, and by downloading and using them you agree to "
    "DESY's terms: free of charge for non-commercial and non-military use only, and not to be passed on to third "
    "parties (https://mpy.desy.de/astra/, https://www.desy.de/xfel-beam/csrtrack/)."
)
"""Printed before every download from DESY: ``simba-codes fetch``, or ``Framework(fetch_codes=True)``."""

# path under the SimCodes directory (as the posix section of Executables.yaml has it): (DESY URL, sha256 of the version
# SIMBA is tested with)
_ASTRA_LINUX = (  # "ASTRA for 64bit Linux" on https://mpy.desy.de/astra/
    "https://mpy.desy.de/sites/sites_desygroups/sites_extern/site_mpy/content/e329535/e329669/toggle_text329670"
)
FILES = {
    "ASTRA/Astra": (
        f"{_ASTRA_LINUX}/text329671/Astr.Astra",
        "fd88431d8b17918d822df84e63065edaca747d8118fd88201942229d1b3afdb4",
    ),
    "ASTRA/generator": (
        f"{_ASTRA_LINUX}/text329672/generato.generator",
        "c73161f363fc295e3f7d6640261a3d813dd7a7f60a44dda55c57e0cacd30f71d",
    ),
    "CSRTrack/csrtrack_1.204_Linux_x86_64_serial": (
        "https://www.desy.de/xfel-beam/csrtrack/files/csrtrack_1.204_Linux_x86_64_serial",
        "30c79fa664e6c97256052782895aa5d1109dbb64efeebdda18c4602ac8d5d0f6",
    ),
}


def _download(url: str) -> bytes | None:
    """The file at ``url``, or None if it cannot be had."""
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            return response.read()
    except (OSError, http.client.HTTPException):  # URLError, HTTPError, timeouts; a connection dropped half-way
        return None


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch_rftrack() -> bool:
    """
    pip-install RF-Track into the running Python unless it is already importable.

    Returns
    -------
    bool
        True if it was installed.
    """
    if importlib.util.find_spec("RF_Track") is not None:
        print("ok      RF-Track (already installed)")
        return False
    print("installing RF-Track from PyPI; CERN's licence allows free use but not redistribution "
          "(https://gitlab.cern.ch/rf-track)", flush=True)
    if subprocess.run([sys.executable, "-m", "pip", "install", "RF-Track"]).returncode != 0:
        raise RuntimeError(f"Could not pip-install RF-Track into {sys.executable}; install it with `pip install RF-Track`")
    return True


def fetch_codes(simcodes: str = FETCHED_SIMCODES, rftrack: bool = True, codes=("ASTRA", "CSRTrack")) -> list[str]:
    """
    Install RF-Track, and put ASTRA, its generator and the serial CSRTrack under ``simcodes``, where :mod:`SIMBA`
    looks for them: natively, and to mount them into the simcodes image with ``container_runtime``.

    A file that is already there is left alone: kept if it is the version SIMBA is tested with, and kept with a message
    if it is not (it may be a version of your own). A file DESY serves in another version is kept too, with a message.
    A file that cannot be downloaded does not stop the others; they are all named in the error raised at the end.

    Parameters
    ----------
    simcodes : str
        The SimCodes directory.
    rftrack : bool
        Install RF-Track.
    codes : iterable of str
        Which of ASTRA and CSRTrack to download.

    Returns
    -------
    list[str]
        The files written, and "RF-Track" if it was installed.
    """
    written = ["RF-Track"] if rftrack and fetch_rftrack() else []
    files = {rel: source for rel, source in FILES.items() if rel.split("/")[0] in codes}
    if not files:
        return written
    print(DESY_TERMS.format(codes=" and ".join(dict.fromkeys(rel.split("/")[0] for rel in files))), flush=True)
    if platform.system() != "Linux" or platform.machine().lower() not in ("x86_64", "amd64"):
        print("They are Linux x86-64 programs: on this machine they run with container_runtime='docker' or "
              "'apptainer', which mounts them from the SimCodes directory into the simcodes image.", flush=True)
    failed = []
    for rel, (url, sha) in files.items():
        path = os.path.join(simcodes, rel)
        if os.path.exists(path):
            with open(path, "rb") as f:
                same = _sha256(f.read()) == sha
            print(f"{'ok     ' if same else 'kept   '} {path}" + ("" if same else " (not the version SIMBA is tested with; remove it to fetch)"))
            continue
        data = _download(url)
        if data is None:
            print(f"FAILED  {path}: could not download {url}", flush=True)
            failed.append(f"{rel} ({url}): put your own copy at {path}")
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".download", "wb") as f:
            f.write(data)
        os.chmod(path + ".download", 0o755)
        os.replace(path + ".download", path)
        print(f"fetched {path} from DESY" + ("" if _sha256(data) == sha else
              f" (a new version: sha256 {_sha256(data)}, SIMBA is tested with {sha})"))
        written.append(path)
    if failed:
        raise RuntimeError(
            "Could not download from DESY, whose pages are down at times, so try again later:\n  " + "\n  ".join(failed)
        )
    return written
