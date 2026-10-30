"""
Backwards-compatibility guards for the PEP 8 naming migration.

Every class/function/global renamed for PEP 8 compliance keeps working under
its old spelling: module-level names via ``simba._compat.deprecated_aliases``
(a module ``__getattr__``), instance methods and pydantic fields via the
``DeprecatedMethodAliases`` mixin, and renamed module/package paths via the
meta-path finder in ``simba._legacy``. These tests pin that surface so a
future edit can't quietly drop an alias.

Warnings are FutureWarning rather than DeprecationWarning: Python only
displays a DeprecationWarning raised from ``__main__``, so a downstream
script calling a legacy name from its own top-level code would otherwise see
nothing.
"""

import importlib
import sys
import warnings

import pytest

from simba._compat import SIMBA_RENAMES
from simba._legacy import LEGACY_MODULES

ALIAS_REGISTERING_MODULES = [
    "simba.codes.astra.astra",
    "simba.codes.cheetah.cheetah",
    "simba.codes.csrtrack.csrtrack",
    "simba.codes.elegant.elegant",
    "simba.codes.executables",
    "simba.codes.generators.generators",
    "simba.codes.genesis.genesis",
    "simba.codes.gpt.gpt",
    "simba.codes.madx.madx",
    "simba.codes.ocelot.ocelot",
    "simba.codes.opal.opal",
    "simba.codes.wake_t.wake_t",
    "simba.codes.xsuite.xsuite",
    "simba.framework",
    "simba.framework_helper_functions",
    "simba.framework_objects",
    "simba.modules.beams",
    "simba.modules.beams.cheetah",
    "simba.modules.beams.hdf5",
    "simba.modules.beams.particles.centroids",
    "simba.modules.beams.particles.emittance",
    "simba.modules.beams.particles.kde",
    "simba.modules.beams.particles.minimum_volume_ellipse",
    "simba.modules.beams.particles.sigmas",
    "simba.modules.beams.particles.slice",
    "simba.modules.beams.particles.twiss",
    "simba.modules.beams.plot",
    "simba.modules.beams.sdds",
    "simba.modules.gdf_beam",
    "simba.modules.gdf_emit",
    "simba.modules.matrices",
    "simba.modules.plotting.plotting",
    "simba.modules.sdds_file",
    "simba.modules.twiss",
    "simba.modules.twiss.hdf5",
    "simba.modules.wavefronts",
]


def _import_optional(mod):
    try:
        return importlib.import_module(mod)
    except ModuleNotFoundError as e:
        if e.name != "zmq":
            raise


def _import_all():
    for mod in ALIAS_REGISTERING_MODULES:
        _import_optional(mod)


class TestModuleLevelAliases:
    """Renamed classes, functions and module globals -- served by __getattr__."""

    def test_every_registered_alias_resolves(self):
        _import_all()
        assert SIMBA_RENAMES, "no modules registered aliases"

        checked = 0
        for module_name, aliases in SIMBA_RENAMES.items():
            module = importlib.import_module(module_name)
            for legacy, current in aliases.items():
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    obj = getattr(module, legacy)
                assert obj is getattr(module, current), (
                    f"{module_name}.{legacy} does not resolve to {current}"
                )
                assert any(
                    issubclass(c.category, FutureWarning) for c in caught
                ), f"{module_name}.{legacy} resolved without a FutureWarning"
                checked += 1
        assert checked >= 107, f"expected the full alias surface, checked {checked}"

    def test_unknown_attribute_still_raises(self):
        from simba.codes.astra import astra

        with pytest.raises(AttributeError):
            astra.definitely_not_a_real_name


class TestLegacyModulePaths:
    """
    Module and package paths to lower_snake_case
    (``simba.codes.astra`` -> ``simba.codes.astra``, ...), using a
    metapath finder instead of shim files -- see simba/_legacy.py.
    """

    _UNIMPORTABLE = {
        "simba.support_files.gdf_to_sdds",
    }

    def test_every_legacy_path_resolves_to_the_same_object(self):
        assert LEGACY_MODULES, "no legacy module paths registered"
        for old, new in LEGACY_MODULES.items():
            if new in self._UNIMPORTABLE:
                continue
            sys.modules.pop(old, None)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                old_module = _import_optional(old)
            if old_module is None:
                continue
            new_module = importlib.import_module(new)
            assert old_module is new_module, f"{old} does not resolve to {new}"
            assert any(
                issubclass(c.category, FutureWarning) for c in caught
            ), f"import {old} did not warn"

    def test_unknown_legacy_path_is_not_registered(self):
        assert "simba.codes.NotARealCode" not in LEGACY_MODULES

    def test_legacy_subpackage_does_not_shadow_same_named_class(self):
        import simba.modules.beams as beams
        from simba.modules.beams.particles import Particles

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            importlib.import_module("simba.modules.beams.particles")
        assert beams.Particles is Particles


class TestInstanceMethodAndFieldAliases:
    """
    Renamed instance methods and pydantic fields, served by the
    DeprecatedMethodAliases mixin (attribute *reads* only, matching laura's
    own limitation for the same mechanism).
    """

    def test_renamed_method_still_reachable(self):
        from simba.framework_objects import RunSetup

        rs = RunSetup()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rs.setNRuns(5)
        assert rs.nruns == 5
        assert any(issubclass(c.category, FutureWarning) for c in caught)

    def test_renamed_field_still_readable(self):
        from simba.framework_objects import FrameworkLattice

        aliases = FrameworkLattice._DEPRECATED_METHOD_ALIASES
        assert aliases["elementObjects"] == "element_objects"
        assert aliases["groupObjects"] == "group_objects"

    def test_subclass_overriding_a_legacy_name_is_warned_about(self):
        """
        An alias can't save a downstream override: simba calls the new name,
        so a subclass still defining the old one is silently skipped. The
        base class warns instead.
        """
        from simba.framework_objects import FrameworkLattice

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            class LegacyOverride(FrameworkLattice):
                # Deliberately the OLD name -- this is the trap being detected.
                def preProcess(self, *args, **kwargs):
                    return "never called"

        messages = [
            str(w.message) for w in caught if issubclass(w.category, FutureWarning)
        ]
        assert any("preProcess" in m for m in messages), messages

    def test_compliant_subclass_is_not_warned_about(self):
        from simba.framework_objects import FrameworkLattice

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            class ModernOverride(FrameworkLattice):
                def pre_process(self, *args, **kwargs):
                    return "called fine"

        assert not [
            w for w in caught
            if issubclass(w.category, FutureWarning) and "renamed" in str(w.message)
        ]


class TestKeywordAliases:
    """Renamed keyword arguments, served by deprecated_kwargs."""

    def test_old_keyword_still_works_and_warns(self):
        from simba._compat import deprecated_kwargs

        @deprecated_kwargs(oldName="new_name")
        def f(new_name=None):
            return new_name

        assert f(new_name=1) == 1
        with pytest.warns(FutureWarning, match="oldName"):
            assert f(oldName=2) == 2
        with pytest.raises(TypeError):
            f(oldName=1, new_name=2)

    def test_released_functions_accept_old_keywords(self):
        from simba.framework import Framework
        from simba.modules.beams.particles import Particles

        assert hasattr(Particles.rematch_x_plane, "__wrapped__")
        assert hasattr(Framework.modify_element, "__wrapped__")


class TestWireValuesWereNotRenamed:
    """
    A handful of strings are wire values -- written into lattice YAML, or
    matched against simulation-code file formats -- not Python identifiers,
    and renaming them would silently break existing data even though nothing
    would raise. Pin them here.
    """

    def test_lattice_code_lookup_keys_are_unchanged(self):
        """
        The ``code`` field of a lattice YAML block (e.g. ``code: ocelot``)
        selects the backend via this dict; those keys are user-facing wire
        values, independent of the (now CapWords) class names they map to.
        """
        from simba import framework_lattices

        assert set(framework_lattices.LATTICE_CLASSES) == {
            "astra", "bmad", "cheetah", "csrtrack", "elegant", "genesis",
            "gpt", "madx", "ocelot", "opal", "waket", "xsuite",
        }

    def test_group_type_lookup_keys_are_unchanged(self):
        """Same idea for a group's ``type:`` value in lattice YAML."""
        from simba import framework_elements

        assert set(framework_elements.GROUP_CLASSES) == {
            "chicane", "s_chicane", "r56_group", "element_group",
        }
