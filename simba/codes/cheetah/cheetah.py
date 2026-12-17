"""
SIMBA Cheetah module: builds and tracks a Cheetah segment. See `Cheetah github`_.

    .. _Cheetah github: https://github.com/desy-ml/cheetah
"""
from simba._compat import deprecated_aliases
from ...framework_objects import FrameworkLattice, GetGrids
from ...framework_helper_functions import set_deep_attr
from ...modules import beams as rbf
from ...modules.gradients import lab_array, lab_coordinates, write_gradients
from ... import exceptions

import os
import numpy as np
from yaml import safe_load
from copy import deepcopy
from functools import reduce
from warnings import warn
from typing import Dict, Any, ClassVar
import h5py
try:
    from laura.translator.converters.codes.cheetah import choose_cheetah_tracking_method
except ImportError:  # a LAURA before the tracking-method option: Cheetah tracks linearly, as it did
    choose_cheetah_tracking_method = None


with open(
    os.path.dirname(os.path.abspath(__file__)) + "/cheetah_defaults.yaml",
) as infile:
    cheetahglobal = safe_load(infile)

twiss_keys = (
    "beta_x",
    "beta_y",
    "alpha_x",
    "alpha_y",
    "s",
    "energy",
    "emittance_x",
    "emittance_y",
    "projected_emittance_x",
    "projected_emittance_y",
    "sigma_x",
    "sigma_y",
    "sigma_px",
    "sigma_py",
    "mu_x",
    "mu_y",
    "sigma_tau",
    "sigma_p",
)

class CheetahLattice(FrameworkLattice):
    """A :class:`~simba.framework_objects.FrameworkLattice` built and tracked as a Cheetah segment."""
    _DEPRECATED_METHOD_ALIASES = {
        "postProcess": "post_process",
        "preProcess": "pre_process",
        "trackBeam": "track_beam",
        "writeElements": "write_elements",
    }

    code: str = "cheetah"
    """String indicating the lattice object type"""

    electrons_only: ClassVar[bool] = True
    """simba's Cheetah beam conversion assumes electrons."""

    supports_gradients: ClassVar[bool] = True
    """Cheetah tracks in torch, so :meth:`run` can differentiate it."""

    track_beam: bool = True
    """Flag to indicate whether to track the beam"""

    space_charge_step: float = 0.1
    """Metres between space-charge kicks (``charge: space_charge_mode: 3d``), as for Xsuite"""

    segment: Any | None = None
    """The lattice as a Cheetah `Segment`_

    .. _Segment: https://github.com/desy-ml/cheetah/blob/master/cheetah/accelerator/segment.py
    """

    pin: Any | None = None
    """Initial particle distribution as a Cheetah `ParticleBeam`_

    .. _ParticleBeam: https://github.com/desy-ml/cheetah/blob/master/cheetah/particles/particle_beam.py"""

    pout: Any | None = None
    """Final particle distribution as a Cheetah `ParticleBeam`_"""

    tws: Any | None = None
    """Twiss tensors along the segment (``Any`` so importing simba does not import torch)"""

    tangents: Dict | None = None
    """Derivatives from :meth:`track_tangents`, if :attr:`gradient_parameters`"""

    cheetahglobal: Dict = {}
    """``cheetah_defaults.yaml``, overridden by ``settings["global"]["CHEETAHsettings"]``"""

    particle_definition: str = None
    """Initial particle distribution as a string"""

    def model_post_init(self, __context):
        super().model_post_init(__context)
        self.cheetahglobal = deepcopy(cheetahglobal)
        if "CHEETAHsettings" in list(self.settings["global"].keys()):
            for k, v in self.settings["global"]["CHEETAHsettings"].items():
                if isinstance(v, Dict):
                    for k1, v1 in v.items():
                        self.cheetahglobal[k].update({k1: v1})
                else:
                    self.cheetahglobal.update({k: v})
        self.particle_definition = self.input_particle_definition


    def write_elements(self) -> bool:
        """
        Build :attr:`segment` from the section.

        Returns
        -------
        bool
            Always True
        """
        if choose_cheetah_tracking_method:
            self.section.cheetah_tracking_method = self.cheetahglobal["cheetah_tracking_method"]
        if "cheetah_patches" in type(self.section).model_fields:  # a LAURA with layout patches for Cheetah
            self.section.cheetah_patches = bool(self.cheetahglobal["cheetah_patches"])
        self.segment = self.build_segment()
        return True

    def build_segment(self) -> Any:
        """The section as a Cheetah segment, with :meth:`with_space_charge` if the line asks for ``3d``."""
        segment = self.section.to_cheetah(Brho=self.rigidity(self.reference_p0c))
        if self.space_charge_mode == "3d" and self.track_beam:
            segment = self.with_space_charge(segment)
        return segment

    def with_space_charge(self, segment: Any) -> Any:
        """
        ``segment`` with a Cheetah ``SpaceChargeKick`` at the middle of each slice, slices no
        longer than :attr:`space_charge_step`. An element Cheetah cannot split (a dipole, a
        cavity) takes half its kick either side. Grids are sized for the beam in :meth:`run`.
        """
        from cheetah import Segment, SpaceChargeKick
        from torch import float64, tensor

        def kick(length):
            return SpaceChargeKick(effect_length=tensor(length, dtype=float64), dtype=float64)

        elements = []
        for e in segment.elements:
            length = float(e.length)
            if length <= 0:  # markers, screens, and the negative drifts of overlaps
                elements.append(e)
                continue
            n = int(np.ceil(length / self.space_charge_step - 1e-9))
            halves = [] if isinstance(e, Segment) else e.split(
                tensor(length / (2 * n) * (1 + 1e-9), dtype=float64)
            )
            if len(halves) == 2 * n:
                for first, second in zip(halves[::2], halves[1::2]):
                    elements += [first, kick(2 * float(first.length)), second]
            else:
                elements += [kick(length / 2), e, kick(length / 2)]
        return Segment(elements=elements, name=segment.name)

    def write(self) -> None:
        """Build :attr:`segment` and save it as JSON to `master_subdir`."""
        success = self.write_elements()
        if success:
            self.segment.to_lattice_json(
                filepath=f'{self.global_parameters["master_subdir"]}/{self.objectname}.json'
            )

    def pre_process(self) -> None:
        """Load the input beam and convert it via :meth:`hdf5_to_openpmd`."""
        super().pre_process()
        prefix = self.get_prefix()
        prefix = prefix if self.track_beam else prefix + self.particle_definition
        self.load_input_beam(prefix, self.particle_definition)
        self.hdf5_to_openpmd()
        self.reference_start = (self.reference_t0, float(self.pin.s), self.reference_p0c)
        mode = self.space_charge_mode
        if mode not in self.space_charge_modes_off + ("3d",):
            warn(exceptions.SpaceChargeModeWarning(self.objectname, "Cheetah", mode, "'3d'"))

    def hdf5_to_openpmd(self, prefix="", write=True) -> None:
        """
        Rematch the input beam to the initial twiss, convert it to a Cheetah beam and set :attr:`pin`.

        Parameters
        ----------
        prefix: str
            Unused
        write: bool
            Also save it as ``<particle_definition>.cheetah.hdf5``
        """
        cheetahbeamfilename = os.path.join(
            self.global_parameters["master_subdir"],
            f"{os.path.basename(self.particle_definition)}.cheetah.hdf5",
        )
        self.global_parameters["beam"].beam.rematch_x_plane(**self.initial_twiss["horizontal"])
        self.global_parameters["beam"].beam.rematch_y_plane(**self.initial_twiss["vertical"])

        self.pin = rbf.Beam.write_cheetah_beam_file(
            self.global_parameters["beam"],
            cheetahbeamfilename,
            write=write,
            energy=self.reference_energy,
            t0=self.reference_t0,
        )

    def run(self) -> None:
        """Track :attr:`pin` and set :attr:`pout` (and :attr:`tws` if ``save_twiss``, :attr:`tangents` if there are any gradients)."""
        from cheetah import SpaceChargeKick

        pin = deepcopy(self.pin)
        grid = GetGrids().get_grid_sizes(len(pin.particles))
        for element in self.segment.flattened().elements:
            if isinstance(element, SpaceChargeKick):
                element.grid_shape = (grid, grid, grid)
        if choose_cheetah_tracking_method and self.cheetahglobal["cheetah_tracking_method"] == "auto":
            choose_cheetah_tracking_method(self.segment, pin)
        self.pout = self.segment.track(pin)
        if self.cheetahglobal["save_twiss"]:
            self.tws = self.segment.get_beam_attrs_along_segment(twiss_keys, pin)
        self.tangents = (
            self.track_tangents() if self.gradient_parameters or self.incoming_tangents else None
        )

    def cheetah_derivatives(self, parameter: str) -> Dict[str, Any]:
        """
        How :attr:`segment`'s buffers move with a parameter, found by rebuilding the
        segment either side of its value; this covers the name, the units and a keyword
        that sets several buffers.

        Parameters
        ----------
        parameter: str
            ``ELEMENT:keyword``; the keyword may be dotted, e.g. ``magnetic.k1l``

        Returns
        -------
        Dict[str, torch.Tensor]
            d buffer / d parameter, by the buffer's path in :attr:`segment`
        """
        from torch import equal
        name, key = parameter.split(":")
        element = self.elements[name]
        value = reduce(getattr, key.split("."), element)
        step = 1e-6 * max(abs(value), 1.0)
        buffers = []
        try:
            for v in (value + step, value - step):
                set_deep_attr(element, key, v)
                segment = self.build_segment()  # the same structure as self.segment, so the same paths
                buffers.append(dict(segment.named_buffers()))
        finally:
            set_deep_attr(element, key, value)
        up, down = buffers
        derivatives = {k: (up[k] - down[k]) / (2 * step) for k in up if not equal(up[k], down[k])}
        if not derivatives:
            warn(exceptions.SettingWarning(
                f"{exceptions._line(self.objectname)}: gradient parameter {parameter} does not change the "
                "Cheetah lattice, so its derivatives are zero."
            ))
        return derivatives

    def reference_from(self, lab) -> tuple:
        """
        :attr:`reference_p0c` and :attr:`reference_t0` as torch functions of the incoming
        particles, so tangents see an upstream change move this line's reference as the
        forward run does.

        Parameters
        ----------
        lab: torch.Tensor
            (n, 6) incoming :data:`~simba.modules.gradients.lab_coordinates`

        Returns
        -------
        tuple
            ``(p0c, t0)`` in eV and s
        """
        from torch import as_tensor, float64
        p0c = (
            lab[:, [1, 3, 5]].norm(dim=-1).mean() if self.design_p0c is None
            else as_tensor(self.design_p0c, dtype=float64)
        )
        t0 = lab[:, 4].mean() if not self.fixed_reference else as_tensor(self.reference_t0, dtype=float64)
        return p0c, t0

    def track_tangents(self) -> Dict:
        """
        Forward-mode derivatives (``torch.func.jvp``) of the twiss along :attr:`segment` and of
        the beam at each screen and the line end. One pass per column: first the parameters
        whose :attr:`incoming_tangents` an upstream line left, then this line's
        :attr:`gradient_parameters`.

        Returns
        -------
        Dict
            ``parameters`` and their ``values``; ``twiss``: key -> (n_s, P) array, with the
            ``s`` -> (n_s,) it is sampled at; ``beams``: element name -> (n, 6, P) array of
            :data:`~simba.modules.gradients.lab_coordinates`
        """
        from torch import as_tensor, eye, float64, sqrt, stack, zeros, zeros_like
        from torch.func import jvp
        from cheetah.accelerator import Screen
        from ...modules.beams.cheetah import cheetah_lab_coordinates, cheetah_particles

        E0 = self.rest_energy
        end_is_screen = isinstance(self.segment.elements[-1], Screen)
        local = [self.cheetah_derivatives(p) for p in self.gradient_parameters]
        lab = as_tensor(lab_array(self.global_parameters["beam"]), dtype=float64)

        def track(t, lab):
            segment = deepcopy(self.segment)
            for tp, derivatives in zip(t, local):
                for path, derivative in derivatives.items():
                    module, _, leaf = path.rpartition(".")
                    sub = segment.get_submodule(module)
                    setattr(sub, leaf, getattr(sub, leaf) + tp * derivative)
            p0c, t0 = self.reference_from(lab)
            pin = deepcopy(self.pin)
            pin.particles = cheetah_particles(lab, E0, p0c, t0)
            pin.energy = sqrt(p0c**2 + E0**2)
            clock = None if self.reference_start is None else self.reference_clock(segment, (t0, self.reference_start[1], p0c))
            twiss = {k: [] for k in twiss_keys}
            for beam in segment.beam_along_segment_generator(pin):
                for k in twiss_keys:
                    twiss[k].append(getattr(beam, k))
            beams = {
                self.laura_name(e): cheetah_lab_coordinates(e.get_read_beam(), E0, clock)
                for e in segment.elements if isinstance(e, Screen)
            }
            if not end_is_screen:
                beams[self.end] = cheetah_lab_coordinates(beam, E0, clock)
            return {k: stack(v) for k, v in twiss.items()}, beams

        incoming = self.incoming_tangents or {"parameters": [], "values": [], "tangent": np.zeros((len(lab), 6, 0))}
        upstream = as_tensor(incoming["tangent"], dtype=float64)
        none = zeros(len(local), dtype=float64)
        columns = [(none, upstream[..., j]) for j in range(upstream.shape[-1])]
        columns += [(eye(len(local), dtype=float64)[p], zeros_like(lab)) for p in range(len(local))]
        tangents = []
        for column in columns:
            (twiss, _), tangent = jvp(track, (none, lab), column)
            tangents.append(tangent)
        return {
            "parameters": incoming["parameters"] + self.gradient_parameters,
            "values": incoming["values"] + [
                reduce(getattr, p.split(":")[1].split("."), self.elements[p.split(":")[0]])
                for p in self.gradient_parameters
            ],
            "twiss": {
                "s": twiss["s"].numpy(),
                **{k: stack([t[0][k] for t in tangents], -1).numpy() for k in twiss_keys if k != "s"},
            },
            "beams": {n: stack([t[1][n] for t in tangents], -1).numpy() for n in tangents[0][1]},
        }

    def reference_clock(self, segment, start: tuple) -> tuple:
        """
        The reference's time of flight through ``segment``, element by element, as Cheetah gains energy:
        a :func:`~simba.modules.beams.cheetah.reference_clock` from ``start = (t0, s0, p0)``.
        """
        from cheetah.accelerator import Cavity
        from torch import cos, deg2rad
        from ...modules.beams.cheetah import reference_clock

        elements = segment.flattened().elements
        charge = -float(self.pin.species.num_elementary_charges)
        return reference_clock(
            [e.length for e in elements],
            [charge * e.voltage * cos(deg2rad(e.phase)) if isinstance(e, Cavity) else 0.0 for e in elements],
            self.rest_energy, start,
        )

    def s_and_z(self, s: np.ndarray) -> tuple:
        """Cheetah's ``s`` along :attr:`segment` as the lattice's ``(s, z)``."""
        svals = s - s[0]
        return svals + self.entrance_s, self.get_z_at_s(svals)

    def write_screen_beam(self, name: str, scr: Any, t_reference: float) -> rbf.Beam:
        """
        Write the Cheetah beam at element ``name`` as openPMD.

        Parameters
        ----------
        name: str
            Element name
        scr: cheetah.ParticleBeam
            Beam read at the screen
        t_reference: float
            When the reference reaches it [s]

        Returns
        -------
        :class:`~simba.modules.beams.Beam`
            The beam written
        """
        from ...modules.beams import cheetah as rbf_cheetah
        beam = rbf.Beam()
        if name == self.end:
            zstart = self.end_object.physical.end.z
        else:
            zstart = self.element_objects[name].physical.start.z
        rbf_cheetah.interpret_cheetah_particle_beam(
            beam,
            scr,
            zstart=zstart,
            s=scr.s.numpy(),
            ref_index=self.ref_idx,
            t_reference=t_reference,
        )
        rbf.openpmd.write_openpmd_beam_file(
            beam,
            f'{self.global_parameters["master_subdir"]}/{self.output_basename(name)}.openpmd.hdf5',
        )
        return beam

    def laura_name(self, element: Any) -> str:
        """
        A Cheetah element's LAURA name: the ``metadata["laura_name"]`` LAURA writes, else its
        sanitised name matched back against :attr:`elementObjects`.
        """
        name = (getattr(element, "metadata", None) or {}).get("laura_name")
        if name:
            return name

        # ponytail: a LAURA (or Cheetah < 0.8.3) without that metadata; drop with that pin
        def sanitized(n: str) -> str:
            s = "".join(c if c.isalnum() or c == "_" else "_" for c in n)
            return "_" + s if s[0].isdigit() else s

        return {sanitized(n): n for n in self.element_objects}.get(element.name, element.name)

    def post_process(self) -> None:
        """Write the screen and end beams as openPMD, and the twiss HDF5 if ``save_twiss``."""
        from cheetah.accelerator import Screen
        from ...modules.beams.cheetah import clock_time

        screens = {}
        for element in self.segment.elements:
            if isinstance(element, Screen):
                screens.update({self.laura_name(element): element.get_read_beam()})
        if not isinstance(self.segment.elements[-1], Screen):
            screens.update({self.end: self.pout})
        clock = self.reference_clock(self.segment, self.reference_start)  # as the gradients' (track_tangents)
        end = screens.pop(self.end, None)
        written = [
            (name, scr, float(clock_time(scr.s, clock)))
            for name, scr in screens.items() if self.writes_output(name)
        ]
        self.convert_outputs(lambda item: self.write_screen_beam(*item), written)
        if end is not None:
            self.global_parameters["beam"] = self.write_screen_beam(self.end, end, float(clock_time(end.s, clock)))
        beam_tangents = {}
        if self.tangents is not None:
            for name in [item[0] for item in written] + ([self.end] if end is not None else []):
                basename = self.output_basename(name)
                outname = f'{self.global_parameters["master_subdir"]}/{basename}.openpmd.hdf5'
                beam_tangents[basename] = self.tangents["beams"][name]
                # for the line that reads this file next; see check_incoming_tangents
                self.global_parameters.get("tangents", {})[os.path.abspath(outname)] = {
                    "parameters": self.tangents["parameters"],
                    "values": self.tangents["values"],
                    "tangent": beam_tangents[basename],
                }
        if self.cheetahglobal["save_twiss"] and self.tws is not None:
            twsname = f'{self.global_parameters["master_subdir"]}/{self.objectname}_twiss.cheetah.hdf5'
            with h5py.File(twsname, "w") as f:
                twsgrp = f.create_group("Twiss")
                for key, val in zip(twiss_keys, self.tws):
                    data = val.numpy()
                    if key == "s":
                        data, z = self.s_and_z(data)
                    twsgrp.create_dataset(key, data=data)
                twsgrp.create_dataset("z", data=z)
        if self.tangents is not None:
            s, z = self.s_and_z(self.tangents["twiss"]["s"])
            write_gradients(
                f'{self.global_parameters["master_subdir"]}/{self.objectname}_gradients.cheetah.hdf5',
                self.tangents["parameters"],
                self.tangents["values"],
                {**self.tangents["twiss"], "s": s, "z": z},
                beam_tangents,
                code=self.code,
                lattice=self.objectname,
                coordinates=list(lab_coordinates),
            )


__getattr__ = deprecated_aliases(
    __name__,
    globals(),
    {
        "cheetahLattice": "CheetahLattice",
        "frameworkLattice": "FrameworkLattice",
        "getGrids": "GetGrids",
    },
)
