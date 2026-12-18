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
import pathlib
import sys
import types
import warnings

import pytest

import simba

from simba._compat import SIMBA_RENAMES
from simba._legacy import LEGACY_MODULES

_SIMBA_DIR = pathlib.Path(simba.__file__).parent
# every module with a deprecated_aliases table, found rather than listed, so a new one is not missed
ALIAS_REGISTERING_MODULES = sorted(
    "simba." + str(p.relative_to(_SIMBA_DIR).with_suffix("")).replace("/", ".").removesuffix(".__init__")
    for p in _SIMBA_DIR.rglob("*.py")
    if p.name != "_compat.py" and "deprecated_aliases(" in p.read_text(encoding="utf-8")
)


def _import_optional(mod):
    try:
        return importlib.import_module(mod)
    except ModuleNotFoundError as e:
        if (e.name or "").startswith("simba"):  # an optional code's package may be missing; simba's may not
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
        assert checked >= 140, f"expected the full alias surface, checked {checked}"

    def test_unknown_attribute_still_raises(self):
        from simba.codes.astra import astra

        with pytest.raises(AttributeError):
            astra.definitely_not_a_real_name


class TestLegacyModulePaths:
    """
    Module and package paths to lower_snake_case
    (``simba.Codes.ASTRA`` -> ``simba.codes.astra``, ...), using a
    metapath finder instead of shim files -- see simba/_legacy.py.
    """

    _UNIMPORTABLE = {
        "simba.modules.symmlinks",
        "simba.support_files.check_yaml_with_center_datums",
        "simba.support_files.convert_yaml_to_db",
        "simba.support_files.convert_txt_to_hdf5_field",
        "simba.support_files.elegant_to_yaml",
        "simba.support_files.gdf_to_hdf5",
        "simba.support_files.gdf_to_sdds",
        "simba.support_files.sdds_to_gdf",
        "simba.support_files.sdds_to_hdf5",
        "simba.support_files.update_yaml_to_center_datums",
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
        assert "simba.Codes.NotARealCode" not in LEGACY_MODULES

    def test_legacy_subpackage_does_not_shadow_same_named_class(self):
        import simba.modules.beams as beams
        from simba.modules.beams.particles import Particles

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            importlib.import_module("simba.Modules.Beams.Particles")
        assert beams.Particles is Particles

    def test_from_legacy_package_import_legacy_submodule(self):
        """`from simba.Modules import Beams` imports simba.modules.Beams: the parent is already the renamed module."""
        checked = 0
        for old, new in LEGACY_MODULES.items():
            parent, _, leaf = old.rpartition(".")
            if parent not in LEGACY_MODULES or f"{LEGACY_MODULES[parent]}.{leaf}" == new:
                continue  # an unchanged leaf is found natively
            if new in self._UNIMPORTABLE or _import_optional(new) is None:
                continue
            package = importlib.import_module(LEGACY_MODULES[parent])
            if not isinstance(getattr(package, leaf, None), (types.ModuleType, type(None))):
                continue  # a same-named class wins, see the test above
            # an earlier legacy import leaves the leaf on the package, and from-import would just read it
            package.__dict__.pop(leaf, None)
            sys.modules.pop(f"{package.__name__}.{leaf}", None)
            namespace = {}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                exec(f"from {parent} import {leaf}", namespace)
            assert namespace[leaf] is importlib.import_module(new), old
            checked += 1
        assert checked > 20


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
            "astra", "bdsim", "bmad", "cheetah", "csrtrack", "elegant", "fbpic", "genesis",
            "gpt", "impactx", "madx", "ocelot", "opal", "ptarmigan", "rftrack", "slipstream",
            "waket", "xsuite",
        }

    def test_group_type_lookup_keys_are_unchanged(self):
        """Same idea for a group's ``type:`` value in lattice YAML."""
        from simba import framework_elements

        assert set(framework_elements.GROUP_CLASSES) == {
            "chicane", "s_chicane", "r56_group", "element_group",
        }



def test_setting_a_legacy_name_sets_the_renamed_attribute():
    from pydantic import BaseModel, ConfigDict

    from simba._compat import DeprecatedMethodAliases

    class Model(DeprecatedMethodAliases, BaseModel):
        model_config = ConfigDict(extra="allow")  # as Framework: a missed rename would land here
        _DEPRECATED_METHOD_ALIASES = {"trackBeam": "track_beam"}
        track_beam: bool = True

    model = Model()
    with pytest.warns(FutureWarning, match="trackBeam was renamed to track_beam"):
        model.trackBeam = False
    assert model.track_beam is False
    assert not model.model_extra


def test_a_beam_serves_the_old_names_of_what_it_forwards():
    """beam.BetaGamma is Particles.BetaGamma forwarded; Beam.__getattr__ shadows the mixin's, so it is its own case."""
    import numpy as np

    from simba.modules.beams import Beam
    from simba.modules.units import UnitValue

    beam = Beam()
    beam.particles.particle_rest_energy_eV = UnitValue(np.full(3, 511e3), "eV/c")
    for axis in "xyz":
        setattr(beam.particles, axis, UnitValue(np.zeros(3), "m"))
        setattr(beam.particles, f"p{axis}", UnitValue(np.full(3, 1e-21 if axis == "z" else 0.0), "kg*m/s"))
    for old, new in [("BetaGamma", "beta_gamma"), ("Brho", "brho")]:
        with pytest.warns(FutureWarning, match=f"{old} was renamed to {new}"):
            value = getattr(beam, old)
        np.testing.assert_array_equal(value, getattr(beam, new))
    # a renamed particle quantity must not shadow an analysis one of the same new name
    assert beam.ex == beam.emittance.ex
    with pytest.warns(FutureWarning):
        assert np.ndim(beam.Cpx) == 0 and beam.Cpx == beam.centroids.mean_cpx


def test_forwarded_aliases_resolve_to_their_own_object():
    """Beam.__getattr__ takes the first group with the name, so a new name in an earlier group hijacks the alias."""
    from simba._compat import _merged_aliases
    from simba.modules import beams

    order = list(beams.parameters)
    for group, cls in beams._forwarded.items():
        for old, new in _merged_aliases(cls).items():
            owners = [g for g in order if new in beams.parameters[g]]
            assert not owners or owners[0] == group, f"beam.{old} -> {new} is served by {owners[0]}, not {group}"


def test_constructor_accepts_legacy_field_names():
    from pydantic import BaseModel, ConfigDict

    from simba._compat import DeprecatedMethodAliases

    class Model(DeprecatedMethodAliases, BaseModel):
        model_config = ConfigDict(extra="allow")  # without the rename the old name lands in the extras
        _DEPRECATED_METHOD_ALIASES = {"trackBeam": "track_beam"}
        track_beam: bool = True

    with pytest.warns(FutureWarning, match=r"Model\(trackBeam=...\) was renamed to track_beam"):
        model = Model(trackBeam=False)
    assert model.track_beam is False
    assert not model.model_extra
    with pytest.raises(TypeError):
        Model(trackBeam=False, track_beam=True)


def test_legacy_import_keeps_the_real_spec():
    """The import system stamps the legacy spec on the module; reload() would then run the no-op loader."""
    import simba.framework

    sys.modules.pop("simba.Framework", None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        importlib.import_module("simba.Framework")
    assert simba.framework.__spec__.name == "simba.framework"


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
