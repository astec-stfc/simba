"""Beam centroids of a particle distribution."""
from simba._compat import DeprecatedMethodAliases
import numpy as np
from pydantic import (
    BaseModel,
    computed_field,
    ConfigDict,
)
from ...units import UnitValue
from typing import Dict

class Centroids(DeprecatedMethodAliases, BaseModel):
    """Centroids (means) of a particle distribution."""


    _DEPRECATED_METHOD_ALIASES = {
        "CEn": "c_en",
        "Ccp": "ccp",
        "Cgamma": "cgamma",
        "Cp": "cp",
        "Cpx": "cpx",
        "Cpy": "cpy",
        "Cpz": "cpz",
        "Ct": "ct",
        "Cx": "cx",
        "Cxp": "cxp",
        "Cy": "cy",
        "Cyp": "cyp",
        "Cz": "cz",
    }

    model_config = ConfigDict(
        extra="allow",
        arbitrary_types_allowed=True,
    )

    def __init__(self, beam, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.beam = beam

    def model_dump(self, *args, **kwargs) -> Dict:
        # Only include computed fields
        computed_keys = set(self.__pydantic_decorators__.computed_fields)
        full_dump = super().model_dump(*args, **kwargs)
        return {k: v for k, v in full_dump.items() if k in computed_keys}

    @computed_field
    @property
    def mean_x(self) -> UnitValue:
        """Mean x in m."""
        return self.cx

    @computed_field
    @property
    def mean_y(self) -> UnitValue:
        """Mean y in m."""
        return self.cy

    @computed_field
    @property
    def mean_t(self) -> UnitValue:
        """Mean t in s."""
        return self.ct

    @computed_field
    @property
    def mean_z(self) -> UnitValue:
        """Mean z in m."""
        return self.cz

    @computed_field
    @property
    def mean_cpx(self) -> UnitValue:
        """Mean horizontal momentum in eV/c."""
        return self.cpx

    @computed_field
    @property
    def mean_cpy(self) -> UnitValue:
        """Mean vertical momentum in eV/c."""
        return self.cpy

    @computed_field
    @property
    def mean_cpz(self) -> UnitValue:
        """Mean longitudinal momentum in eV/c."""
        return self.cpz

    @computed_field
    @property
    def mean_px(self) -> UnitValue:
        """Mean horizontal momentum in kg*m/s."""
        return np.mean(self.beam.px)

    @computed_field
    @property
    def mean_py(self) -> UnitValue:
        """Mean vertical momentum in kg*m/s."""
        return np.mean(self.beam.py)

    @computed_field
    @property
    def mean_pz(self) -> UnitValue:
        """Mean longitudinal momentum in kg*m/s."""
        return np.mean(self.beam.pz)

    @computed_field
    @property
    def mean_energy(self) -> UnitValue:
        """Mean total energy in eV."""
        return self.c_en

    @computed_field
    @property
    def mean_gamma(self) -> UnitValue:
        """Mean Lorentz factor."""
        return self.cgamma

    @computed_field
    @property
    def mean_cp(self) -> UnitValue:
        """Mean total momentum in eV/c."""
        return self.ccp

    @computed_field
    @property
    def cx(self) -> UnitValue:
        """Mean x in m."""
        return np.mean(self.beam.x)

    @computed_field
    @property
    def cy(self) -> UnitValue:
        """Mean y in m."""
        return np.mean(self.beam.y)

    @computed_field
    @property
    def cz(self) -> UnitValue:
        """Mean z in m."""
        return np.mean(self.beam.z)

    @computed_field
    @property
    def ct(self) -> UnitValue:
        """Mean t in s."""
        return np.mean(self.beam.t)

    @computed_field
    @property
    def cp(self) -> UnitValue:
        """Mean total momentum in eV/c."""
        return np.mean(self.beam.cp)

    @computed_field
    @property
    def cpx(self) -> UnitValue:
        """Mean horizontal momentum in eV/c."""
        return np.mean(self.beam.cpx)

    @computed_field
    @property
    def cpy(self) -> UnitValue:
        """Mean vertical momentum in eV/c."""
        return np.mean(self.beam.cpy)

    @computed_field
    @property
    def cpz(self) -> UnitValue:
        """Mean longitudinal momentum in eV/c."""
        return np.mean(self.beam.cpz)

    @computed_field
    @property
    def cxp(self) -> UnitValue:
        """Mean horizontal angle in rad."""
        return np.mean(self.beam.xp)

    @computed_field
    @property
    def cyp(self) -> UnitValue:
        """Mean vertical angle in rad."""
        return np.mean(self.beam.yp)

    @computed_field
    @property
    def cgamma(self) -> UnitValue:
        """Mean Lorentz factor."""
        return np.mean(self.beam.gamma)

    @computed_field
    @property
    def ccp(self) -> UnitValue:
        """Mean total momentum in eV/c."""
        return np.mean(self.beam.cp)

    @computed_field
    @property
    def c_en(self) -> UnitValue:
        """Mean total energy in eV."""
        return UnitValue(np.mean(np.sqrt(self.beam.cp**2 + self.beam.particle_rest_energy_eV**2)), "eV")


from simba._compat import deprecated_aliases  # noqa: E402

__getattr__ = deprecated_aliases(
    __name__,
    globals(),
    {
        "centroids": "Centroids",
    },
)
