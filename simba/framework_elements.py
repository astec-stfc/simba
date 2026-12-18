from simba._compat import deprecated_aliases
from simba.framework_objects import (
    Chicane,
    SChicane,
    R56Group,
    ElementGroup,
)  # noqa F401

GROUP_CLASSES = {
    "chicane": Chicane,
    "s_chicane": SChicane,
    "r56_group": R56Group,
    "element_group": ElementGroup,
}
"""Group class of each ``type`` a settings file's group gives."""

disallowed_keywords = [
    "allowedkeywords",
    "conversion_rules",
    "objectdefaults",
    "global_parameters",
    "objectname",
    "beam",
]


__getattr__ = deprecated_aliases(
    __name__,
    globals(),
    {
        "chicane": "Chicane",
        "element_group": "ElementGroup",
        "r56_group": "R56Group",
        "s_chicane": "SChicane",
    },
)
