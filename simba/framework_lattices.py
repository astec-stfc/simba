from simba._compat import deprecated_aliases
from .codes.astra.astra import AstraLattice  # noqa F401
from .codes.gpt.gpt import GptLattice  # noqa F401
from .codes.elegant.elegant import ElegantLattice  # noqa F401
from .codes.ocelot.ocelot import OcelotLattice  # noqa F401
from .codes.csrtrack.csrtrack import CsrTrackLattice  # noqa F401
from .codes.cheetah.cheetah import CheetahLattice    # noqa F401
from .codes.xsuite.xsuite import XsuiteLattice  # noqa F401
from .codes.slipstream.slipstream import SlipstreamLattice  # noqa F401
from .codes.impactx.impactx import ImpactXLattice  # noqa F401
from .codes.wake_t.wake_t import WaketLattice           # noqa F401
from .codes.genesis.genesis import GenesisLattice           # noqa F401
from .codes.opal.opal import OpalLattice                # noqa F401
from .codes.fbpic.fbpic import FbpicLattice                # noqa F401
from .codes.madx.madx import MadxLattice                # noqa F401
from .codes.bmad.bmad import BmadLattice  # noqa F401
from .codes.rftrack.rftrack import RfTrackLattice  # noqa F401
from .codes.bdsim.bdsim import BdsimLattice  # noqa F401
from .codes.ptarmigan.ptarmigan import PtarmiganLattice  # noqa F401

LATTICE_CLASSES = {
    "astra": AstraLattice,
    "bdsim": BdsimLattice,
    "bmad": BmadLattice,
    "cheetah": CheetahLattice,
    "csrtrack": CsrTrackLattice,
    "elegant": ElegantLattice,
    "fbpic": FbpicLattice,
    "genesis": GenesisLattice,
    "gpt": GptLattice,
    "impactx": ImpactXLattice,
    "madx": MadxLattice,
    "ocelot": OcelotLattice,
    "opal": OpalLattice,
    "ptarmigan": PtarmiganLattice,
    "rftrack": RfTrackLattice,
    "slipstream": SlipstreamLattice,
    "waket": WaketLattice,
    "xsuite": XsuiteLattice,
}
"""Lattice class of each code, by the ``code`` a settings file gives."""


__getattr__ = deprecated_aliases(
    __name__,
    globals(),
    {
        "astraLattice": "AstraLattice",
        "bdsimLattice": "BdsimLattice",
        "bmadLattice": "BmadLattice",
        "cheetahLattice": "CheetahLattice",
        "csrtrackLattice": "CsrTrackLattice",
        "elegantLattice": "ElegantLattice",
        "fbpicLattice": "FbpicLattice",
        "genesisLattice": "GenesisLattice",
        "gptLattice": "GptLattice",
        "impactxLattice": "ImpactXLattice",
        "madxLattice": "MadxLattice",
        "ocelotLattice": "OcelotLattice",
        "opalLattice": "OpalLattice",
        "ptarmiganLattice": "PtarmiganLattice",
        "rftrackLattice": "RfTrackLattice",
        "slipstreamLattice": "SlipstreamLattice",
        "waketLattice": "WaketLattice",
        "xsuiteLattice": "XsuiteLattice",
    },
)
