from .codes.astra.astra import AstraLattice  # noqa F401
from .codes.gpt.gpt import GptLattice  # noqa F401
from .codes.elegant.elegant import ElegantLattice  # noqa F401
from .codes.ocelot.ocelot import OcelotLattice  # noqa F401
from .codes.csrtrack.csrtrack import CsrTrackLattice  # noqa F401
from .codes.cheetah.cheetah import CheetahLattice    # noqa F401
from .codes.xsuite.xsuite import XsuiteLattice  # noqa F401
from .codes.wake_t.wake_t import WaketLattice           # noqa F401
from .codes.genesis.genesis import GenesisLattice           # noqa F401
from .codes.opal.opal import OpalLattice                # noqa F401
from .codes.madx.madx import MadxLattice                # noqa F401
from .codes.bmad.bmad import BmadLattice  # noqa F401

LATTICE_CLASSES = {
    "astra": AstraLattice,
    "bmad": BmadLattice,
    "cheetah": CheetahLattice,
    "csrtrack": CsrTrackLattice,
    "elegant": ElegantLattice,
    "genesis": GenesisLattice,
    "gpt": GptLattice,
    "madx": MadxLattice,
    "ocelot": OcelotLattice,
    "opal": OpalLattice,
    "waket": WaketLattice,
    "xsuite": XsuiteLattice,
}
