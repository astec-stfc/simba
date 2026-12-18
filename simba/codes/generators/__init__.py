from simba._compat import deprecated_aliases
from .generators import (
    FrameworkGenerator,
)
from .astra import ASTRAGenerator
from .gpt import GPTGenerator
from .opal import OPALGenerator


__getattr__ = deprecated_aliases(
    __name__,
    globals(),
    {
        "frameworkGenerator": "FrameworkGenerator",
    },
)
