"""
Device programs: an element's strength as a function of turn number.

For kickers and septa. The pulse *shape* is hardware and lives in LAURA
(``ACDipoleSimulationElement.waveform``); *when it fires and how hard* is the
study, and lives in simba's ``tracking:`` block::

    files:
      RING:
        code: elegant
        tracking:
          turns: 10
          programs:
            - element: KICK1
              turns:  [1, 4, 5]
              values: [0.0, 1.0e-3, 0.0]
              interpolation: hold

Turns are 1-based, matching
:meth:`~simba.framework_objects.FrameworkLattice.output_turns` and the
``_turn`` suffixes on the beam files.

``values`` are the element's strength as the lattice states it, not as a code
states it; ``parameter:`` instead sets the named code attribute verbatim.

The default rule is ``hold``, which those devices want and no code offers, so
SIMBA implements it. Before the first knot the element keeps its lattice value,
as elegant's ``FIRE_ON_PASS`` does, and steps to the first knot's value on that
turn. After the last knot the value is held, so a pulse that comes back down
needs a final knot at zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from warnings import warn

import numpy as np

INTERPOLATIONS = ("hold", "linear", "spline")
"""The rules a program may ask for."""

_HOLD_RISER = (0.75, 0.25)
"""Where a ``hold`` step is written, in turns before the knot it steps to.

Codes only draw sloped lines, so a step becomes a riser over the half turn
between two tracked turns, which also tolerates half a turn of error in the
revolution period.
"""


@dataclass
class DeviceProgram:
    """
    One element's strength against turn number; see the module docstring.

    Attributes
    ----------
    element: str
        Element name, as the lattice names it.
    turns: list
        Knot turn numbers, 1-based and ascending.
    values: list
        The attribute's value at each knot, in its own units.
    interpolation: str
        ``hold`` (the default), ``linear`` or ``spline``.
    parameter: str | None
        The code-native attribute to set, or None to let the backend choose.
    """

    element: str
    turns: list = field(default_factory=list)
    values: list = field(default_factory=list)
    interpolation: str = "hold"
    parameter: str | None = None
    _spline_cache: tuple = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.turns = [int(t) for t in self.turns]
        self.values = [float(v) for v in self.values]
        self.interpolation = str(self.interpolation).lower()
        if self.interpolation not in INTERPOLATIONS:
            warn(
                f"Program for '{self.element}' asks for interpolation "
                f"'{self.interpolation}', which is not one of "
                f"{', '.join(INTERPOLATIONS)}. Using 'hold'."
            )
            self.interpolation = "hold"
        if len(self.turns) != len(self.values):
            raise ValueError(
                f"Program for '{self.element}' has {len(self.turns)} turns "
                f"and {len(self.values)} values; they pair up one to one."
            )
        if not self.turns:
            raise ValueError(f"Program for '{self.element}' has no knots.")
        if any(b <= a for a, b in zip(self.turns, self.turns[1:])):
            raise ValueError(
                f"Program for '{self.element}' lists turns {self.turns}, "
                "which are not strictly ascending."
            )
        if self.turns[0] < 1:
            raise ValueError(
                f"Program for '{self.element}' starts at turn "
                f"{self.turns[0]}; turns are numbered from 1."
            )

    @classmethod
    def from_dict(cls, entry: dict) -> DeviceProgram:
        """
        Build one program from a ``tracking: {programs: [...]}`` entry.

        Parameters
        ----------
        entry: dict
            One mapping from the ``programs`` list.

        Returns
        -------
        DeviceProgram

        Raises
        ------
        ValueError
            If the entry names no element, or its knots do not pair up.
        """
        if not isinstance(entry, dict):
            raise ValueError(
                f"Each entry in tracking: {{programs: ...}} is a mapping with "
                f"'element', 'turns' and 'values'; got {entry!r}."
            )
        name = entry.get("element")
        if not name:
            raise ValueError(
                f"A program entry names no element: {entry!r}. "
                "Each one needs 'element'."
            )
        unknown = set(entry) - {
            "element",
            "turns",
            "values",
            "interpolation",
            "parameter",
        }
        if unknown:
            warn(
                f"Program for '{name}' carries settings simba does not read: "
                f"{', '.join(sorted(unknown))}."
            )
        return cls(
            element=str(name),
            turns=entry.get("turns") or [],
            values=entry.get("values") or [],
            interpolation=entry.get("interpolation", "hold"),
            parameter=entry.get("parameter"),
        )

    @property
    def first_turn(self) -> int:
        """The first turn the program says anything about; 1-based."""
        return self.turns[0]

    @property
    def last_turn(self) -> int:
        """The last knot's turn; after it the value is held."""
        return self.turns[-1]

    @property
    def peak(self) -> float:
        """
        The knot value of largest magnitude, keeping its sign.

        The strength given to codes wanting ``strength x factor(t)`` (elegant's
        ``BUMPER``), so every factor lands in ``[-1, 1]``.
        """
        return max(self.values, key=abs)

    def value_at(self, turn: int, before: float | None = None) -> float:
        """
        The programmed value on ``turn``.

        Parameters
        ----------
        turn: int
            Turn number, 1-based.
        before: float | None
            The value before the first knot: the element's lattice value. None
            clamps to the first knot, as an energy ramp wants.

        Returns
        -------
        float
            The value, clamped to the last knot after the programmed range.
        """
        if turn < self.turns[0] and before is not None:
            return before
        if turn <= self.turns[0]:
            return self.values[0]
        if turn >= self.turns[-1]:
            return self.values[-1]
        if self.interpolation == "hold":
            index = int(np.searchsorted(self.turns, turn, side="right")) - 1
            return self.values[index]
        if self.interpolation == "linear":
            return float(np.interp(turn, self.turns, self.values))
        return float(self._spline()(turn))

    def _spline(self):
        """A cubic through the knots, or linear if there are too few for one.

        Built once per set of knots: a ramp asks for every turn of a long run.
        """
        from scipy.interpolate import CubicSpline

        key = (tuple(self.turns), tuple(self.values))
        if self._spline_cache is not None and self._spline_cache[0] == key:
            return self._spline_cache[1]
        spline = self._build_spline(CubicSpline)
        self._spline_cache = (key, spline)
        return spline

    def _build_spline(self, cubic_spline):
        if len(self.turns) < 3:
            warn(
                f"Program for '{self.element}' asks for a spline through "
                f"{len(self.turns)} knots, which do not define one. "
                "Interpolating linearly instead."
            )
            return lambda turn: np.interp(turn, self.turns, self.values)
        return cubic_spline(self.turns, self.values, bc_type="natural")

    def linear_knots(self, before: float | None = None) -> tuple:
        """
        Knots whose *linear* interpolation reproduces this program exactly.

        Codes take programmed attributes as piecewise-linear samples; exact only
        at integer turns, the only place a tracked particle asks.

        Parameters
        ----------
        before: float | None
            As for :meth:`value_at`; stepped up from as a ``hold`` step is.

        Returns
        -------
        tuple
            ``(turns, values)``, both lists of float; ``turns`` need not be
            integers, as a ``hold`` step is a riser between two of them.
        """
        turns, values = self._linear_knots()
        if before is not None and self.turns[0] > 1:
            first = self.turns[0]
            turns = [first - _HOLD_RISER[0], first - _HOLD_RISER[1]] + turns
            values = [before, values[0]] + values
        return (turns, values)

    def _linear_knots(self) -> tuple:
        if self.interpolation == "linear":
            return ([float(t) for t in self.turns], list(self.values))
        if self.interpolation == "spline":
            sampled = list(range(self.turns[0], self.turns[-1] + 1))
            return ([float(t) for t in sampled], [self.value_at(t) for t in sampled])
        before, after = _HOLD_RISER
        turns = [float(self.turns[0])]
        values = [self.values[0]]
        for knot, value in zip(self.turns[1:], self.values[1:]):
            turns += [knot - before, knot - after]
            values += [values[-1], value]
        turns.append(float(self.turns[-1]))
        values.append(self.values[-1])
        return (turns, values)

    def time_knots(
        self, revolution_period: float, origin_turn: int = 1, clock=None,
        before: float | None = None,
    ) -> tuple:
        """
        :meth:`linear_knots` on a time axis, for the codes that have one.

        Parameters
        ----------
        revolution_period: float
            Seconds per turn, ``C / (beta0 * c)``; using c instead of beta0*c
            drifts over many turns.
        origin_turn: int
            The turn at ``t = 0``: 1 for Xsuite (``t_turn_s`` counts from the
            start of the run), the firing pass for elegant's ``WAVEFORM``.
        clock: :class:`~simba.modules.energy_ramp.RampClock` | None
            Seconds at the start of a turn, for a ramped run; replaces
            ``revolution_period`` when given.
        before: float | None
            As for :meth:`linear_knots`.

        Returns
        -------
        tuple
            ``(times, values)``, times in seconds.
        """
        turns, values = self.linear_knots(before)
        if clock is not None:
            origin = clock(origin_turn)
            return ([clock(t) - origin for t in turns], values)
        return ([(t - origin_turn) * revolution_period for t in turns], values)

    def factor_knots(
        self, revolution_period: float, origin_turn: int = 1, clock=None
    ) -> tuple:
        """
        :meth:`time_knots` divided by :attr:`peak`, for codes taking amplitude times a waveform.

        Returns
        -------
        tuple
            ``(times, factors)``, factors in ``[-1, 1]``.
        """
        times, values = self.time_knots(revolution_period, origin_turn, clock)
        peak = self.peak
        if not peak:
            return (times, [0.0 for _ in values])
        return (times, [value / peak for value in values])
