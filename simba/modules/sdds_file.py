"""SDDS file access, now kept in LAURA. Each :class:`SDDSFile` has its own SDDS slot."""
from simba._compat import deprecated_aliases

from laura.translator.utils.elegant.sdds_file import SDDSFile  # noqa: F401
from laura.translator.utils.sdds_file import (  # noqa: F401
    SDDSArray,
    SDDSColumn,
    SDDSObject,
    SDDSParameter,
    SddsTypes,
    read_sdds_file,
)

SddsTypes = SddsTypes


__getattr__ = deprecated_aliases(
    __name__,
    globals(),
    {
        "SDDS_Types": "SddsTypes",
    },
)
