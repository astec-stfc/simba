"""
Legacy module path aliasing for previous non-PEP8-compliant code.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
import types
import warnings

__all__ = ["LEGACY_MODULES", "install"]

LEGACY_MODULES: dict[str, str] = {
    "simba.Codes": "simba.codes",
    "simba.Codes.ASTRA": "simba.codes.astra",
    "simba.Codes.ASTRA.ASTRA": "simba.codes.astra.astra",
    "simba.Codes.ASTRA.ASTRARules": "simba.codes.astra.astra_rules",
    "simba.Codes.BDSIM": "simba.codes.bdsim",
    "simba.Codes.BDSIM.BDSIM": "simba.codes.bdsim.bdsim",
    "simba.Codes.Bmad": "simba.codes.bmad",
    "simba.Codes.Bmad.Bmad": "simba.codes.bmad.bmad",
    "simba.Codes.CSRTrack": "simba.codes.csrtrack",
    "simba.Codes.CSRTrack.CSRTrack": "simba.codes.csrtrack.csrtrack",
    "simba.Codes.Cheetah": "simba.codes.cheetah",
    "simba.Codes.Cheetah.Cheetah": "simba.codes.cheetah.cheetah",
    "simba.Codes.Elegant": "simba.codes.elegant",
    "simba.Codes.Elegant.Elegant": "simba.codes.elegant.elegant",
    "simba.Codes.Executables": "simba.codes.executables",
    "simba.Codes.FBPIC": "simba.codes.fbpic",
    "simba.Codes.FBPIC.FBPIC": "simba.codes.fbpic.fbpic",
    "simba.Codes.GPT": "simba.codes.gpt",
    "simba.Codes.GPT.GPT": "simba.codes.gpt.gpt",
    "simba.Codes.Generators": "simba.codes.generators",
    "simba.Codes.Generators.Generators": "simba.codes.generators.generators",
    "simba.Codes.Generators.astra": "simba.codes.generators.astra",
    "simba.Codes.Generators.gpt": "simba.codes.generators.gpt",
    "simba.Codes.Generators.opal": "simba.codes.generators.opal",
    "simba.Codes.Genesis": "simba.codes.genesis",
    "simba.Codes.Genesis.Genesis": "simba.codes.genesis.genesis",
    "simba.Codes.ImpactX": "simba.codes.impactx",
    "simba.Codes.ImpactX.ImpactX": "simba.codes.impactx.impactx",
    "simba.Codes.MADX": "simba.codes.madx",
    "simba.Codes.MADX.MADX": "simba.codes.madx.madx",
    "simba.Codes.OPAL": "simba.codes.opal",
    "simba.Codes.OPAL.OPAL": "simba.codes.opal.opal",
    "simba.Codes.Ocelot": "simba.codes.ocelot",
    "simba.Codes.Ocelot.Ocelot": "simba.codes.ocelot.ocelot",
    "simba.Codes.Ocelot.bendmaps": "simba.codes.ocelot.bendmaps",
    "simba.Codes.Ocelot.cavitymaps": "simba.codes.ocelot.cavitymaps",
    "simba.Codes.Ocelot.fixedreference": "simba.codes.ocelot.fixedreference",
    "simba.Codes.Ocelot.laserheater": "simba.codes.ocelot.laserheater",
    "simba.Codes.Ocelot.latticefile": "simba.codes.ocelot.latticefile",
    "simba.Codes.Ocelot.mbi": "simba.codes.ocelot.mbi",
    "simba.Codes.Ocelot.navigator": "simba.codes.ocelot.navigator",
    "simba.Codes.Ocelot.radiation": "simba.codes.ocelot.radiation",
    "simba.Codes.Ocelot.savebeamopenpmd": "simba.codes.ocelot.savebeamopenpmd",
    "simba.Codes.Ptarmigan": "simba.codes.ptarmigan",
    "simba.Codes.Ptarmigan.Ptarmigan": "simba.codes.ptarmigan.ptarmigan",
    "simba.Codes.RFTrack": "simba.codes.rftrack",
    "simba.Codes.RFTrack.RFTrack": "simba.codes.rftrack.rftrack",
    "simba.Codes.Slipstream": "simba.codes.slipstream",
    "simba.Codes.Slipstream.Slipstream": "simba.codes.slipstream.slipstream",
    "simba.Codes.Wake_T": "simba.codes.wake_t",
    "simba.Codes.Wake_T.Wake_T": "simba.codes.wake_t.wake_t",
    "simba.Codes.Xsuite": "simba.codes.xsuite",
    "simba.Codes.Xsuite.Xsuite": "simba.codes.xsuite.xsuite",
    "simba.Codes.fetch_codes": "simba.codes.fetch_codes",
    "simba.Framework": "simba.framework",
    "simba.FrameworkHelperFunctions": "simba.framework_helper_functions",
    "simba.Framework_Settings": "simba.framework_settings",
    "simba.Framework_elements": "simba.framework_elements",
    "simba.Framework_lattices": "simba.framework_lattices",
    "simba.Framework_objects": "simba.framework_objects",
    "simba.Modules": "simba.modules",
    "simba.Modules.Beams": "simba.modules.beams",
    "simba.Modules.Beams.Particles": "simba.modules.beams.particles",
    "simba.Modules.Beams.Particles.centroids": "simba.modules.beams.particles.centroids",
    "simba.Modules.Beams.Particles.emittance": "simba.modules.beams.particles.emittance",
    "simba.Modules.Beams.Particles.kde": "simba.modules.beams.particles.kde",
    "simba.Modules.Beams.Particles.minimumVolumeEllipse": "simba.modules.beams.particles.minimum_volume_ellipse",
    "simba.Modules.Beams.Particles.mve": "simba.modules.beams.particles.mve",
    "simba.Modules.Beams.Particles.sigmas": "simba.modules.beams.particles.sigmas",
    "simba.Modules.Beams.Particles.slice": "simba.modules.beams.particles.slice",
    "simba.Modules.Beams.Particles.twiss": "simba.modules.beams.particles.twiss",
    "simba.Modules.Beams.astra": "simba.modules.beams.astra",
    "simba.Modules.Beams.bdsim": "simba.modules.beams.bdsim",
    "simba.Modules.Beams.cheetah": "simba.modules.beams.cheetah",
    "simba.Modules.Beams.fbpic": "simba.modules.beams.fbpic",
    "simba.Modules.Beams.gdf": "simba.modules.beams.gdf",
    "simba.Modules.Beams.genesis": "simba.modules.beams.genesis",
    "simba.Modules.Beams.hdf5": "simba.modules.beams.hdf5",
    "simba.Modules.Beams.impactx": "simba.modules.beams.impactx",
    "simba.Modules.Beams.mad8": "simba.modules.beams.mad8",
    "simba.Modules.Beams.madx": "simba.modules.beams.madx",
    "simba.Modules.Beams.ocelot": "simba.modules.beams.ocelot",
    "simba.Modules.Beams.opal": "simba.modules.beams.opal",
    "simba.Modules.Beams.openpmd": "simba.modules.beams.openpmd",
    "simba.Modules.Beams.plot": "simba.modules.beams.plot",
    "simba.Modules.Beams.ptarmigan": "simba.modules.beams.ptarmigan",
    "simba.Modules.Beams.rftrack": "simba.modules.beams.rftrack",
    "simba.Modules.Beams.sdds": "simba.modules.beams.sdds",
    "simba.Modules.Beams.wake_t": "simba.modules.beams.wake_t",
    "simba.Modules.Beams.xsuite": "simba.modules.beams.xsuite",
    "simba.Modules.DeviceProgram": "simba.modules.device_program",
    "simba.Modules.EnergyRamp": "simba.modules.energy_ramp",
    "simba.Modules.MathParser": "simba.modules.math_parser",
    "simba.Modules.Matrices": "simba.modules.matrices",
    "simba.Modules.Matrices.elegant": "simba.modules.matrices.elegant",
    "simba.Modules.SDDSFile": "simba.modules.sdds_file",
    "simba.Modules.Twiss": "simba.modules.twiss",
    "simba.Modules.Twiss.astra": "simba.modules.twiss.astra",
    "simba.Modules.Twiss.bmad": "simba.modules.twiss.bmad",
    "simba.Modules.Twiss.cheetah": "simba.modules.twiss.cheetah",
    "simba.Modules.Twiss.elegant": "simba.modules.twiss.elegant",
    "simba.Modules.Twiss.genesis": "simba.modules.twiss.genesis",
    "simba.Modules.Twiss.gpt": "simba.modules.twiss.gpt",
    "simba.Modules.Twiss.hdf5": "simba.modules.twiss.hdf5",
    "simba.Modules.Twiss.madx": "simba.modules.twiss.madx",
    "simba.Modules.Twiss.ocelot": "simba.modules.twiss.ocelot",
    "simba.Modules.Twiss.opal": "simba.modules.twiss.opal",
    "simba.Modules.Twiss.plot": "simba.modules.twiss.plot",
    "simba.Modules.Twiss.xsuite": "simba.modules.twiss.xsuite",
    "simba.Modules.Wavefronts": "simba.modules.wavefronts",
    "simba.Modules.constants": "simba.modules.constants",
    "simba.Modules.gdf_beam": "simba.modules.gdf_beam",
    "simba.Modules.gdf_emit": "simba.modules.gdf_emit",
    "simba.Modules.gradients": "simba.modules.gradients",
    "simba.Modules.plotting": "simba.modules.plotting",
    "simba.Modules.plotting.plotting": "simba.modules.plotting.plotting",
    "simba.Modules.plotting.ring": "simba.modules.plotting.ring",
    "simba.Modules.rf_focusing": "simba.modules.rf_focusing",
    "simba.Modules.units": "simba.modules.units",
    "simba.Support_Files": "simba.support_files",
    "simba.Support_Files.gdf_to_sdds": "simba.support_files.gdf_to_sdds",
}


class _GuardedModule(types.ModuleType):
    """
    Package that won't let a submodule replace a same-named non-module
    attribute, e.g. the legacy ``Particles`` subpackage clobbering the
    ``Particles`` class in ``simba.modules.beams``.
    """

    def __setattr__(self, name, value):
        existing = self.__dict__.get(name)
        if isinstance(value, types.ModuleType) and not isinstance(
            existing, (types.ModuleType, type(None))
        ):
            return
        super().__setattr__(name, value)


class _LegacyLoader(importlib.abc.Loader):
    """Loader that returns the renamed module in place of the legacy one."""

    def __init__(self, legacy: str, current: str) -> None:
        self.legacy = legacy
        self.current = current

    def create_module(self, spec):
        # The import system will setattr this module on its (shared) parent.
        parent = sys.modules.get(self.legacy.rpartition(".")[0])
        if type(parent) is types.ModuleType:
            parent.__class__ = _GuardedModule
        warnings.warn(
            f"{self.legacy} was renamed to {self.current} for PEP 8 compliance. "
            f"The old import path still works but will be removed in a future "
            f"release; import from {self.current} instead.",
            FutureWarning,
            stacklevel=2,
        )
        module = importlib.import_module(self.current)
        # the import system overwrites __spec__ with the legacy one; reload() would then no-op
        self._real_spec = module.__spec__
        return module

    def exec_module(self, module) -> None:
        """The module was already executed under its real name; only undo the spec swap."""
        module.__spec__ = self._real_spec


# `from simba.Modules import Beams` imports simba.modules.Beams, because the parent is already
# the renamed module; so serve each legacy leaf under its parent's new name too
_UNDER_NEW_PARENT = {
    key: current
    for legacy, current in LEGACY_MODULES.items()
    for parent, _, leaf in [legacy.rpartition(".")]
    for key in [f"{LEGACY_MODULES.get(parent, parent)}.{leaf}"]
    if key not in (legacy, current)
}


class _LegacyFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path=None, target=None):
        current = LEGACY_MODULES.get(fullname) or _UNDER_NEW_PARENT.get(fullname)
        if current is None:
            return None
        return importlib.util.spec_from_loader(
            fullname, _LegacyLoader(fullname, current)
        )


def _check_table() -> None:
    """A self-mapping entry would make the loader import itself forever."""
    for legacy, current in LEGACY_MODULES.items():
        if legacy == current:
            raise RuntimeError(
                f"LEGACY_MODULES maps {legacy!r} to itself, which would recurse."
            )


def install() -> None:
    """Register the finder. Idempotent."""
    _check_table()
    if not any(isinstance(f, _LegacyFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _LegacyFinder())
