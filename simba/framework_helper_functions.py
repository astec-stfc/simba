from simba._compat import deprecated_aliases
import multiprocessing
import os
import re
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from shutil import copyfile, SameFileError
from warnings import warn
import numpy as np
from .modules.constants import speed_of_light
from deepdiff import DeepDiff

from laura.models.element import Element
from laura.translator.utils.fields import FieldMap

def save_file(filename, lines=[], mode="w"):
    with open(filename, mode) as stream:
        for line in lines:
            stream.write(line)


def reference_time(s, p, mass, start=None):
    """Time the reference particle reaches s with momentum p (eV/c, mass in eV), having
    left start = (t0, s0, p0) and gained energy uniformly in between, as in one cavity
    (for a line, :func:`reference_clock`); without a start it left s=0 at t=0 with p."""
    t0, s0, p0 = start if start is not None else (0.0, 0.0, p)
    energy, energy0 = np.hypot(p, mass), np.hypot(p0, mass)
    inv_beta = (p - p0) / (energy - energy0) if abs(energy - energy0) > 1e-6 * energy else energy / p
    return t0 + (s - s0) * inv_beta / speed_of_light


def reference_clock(lengths, gains, mass, start):
    """(s, t) of the reference at each element's entrance and the last one's exit, having left
    start = (t0, s0, p0); element i, lengths[i] m long, adds gains[i] eV of total energy along it,
    uniformly (0 but in a cavity). Between the knots, np.interp."""
    t, s, p = start
    knots = [(s, t)]
    for length, gain in zip(lengths, gains):
        p1 = float(np.sqrt((np.hypot(p, mass) + gain) ** 2 - mass**2))
        t = reference_time(s + length, p1, mass, (t, s, p))
        s, p = s + length, p1
        knots.append((s, t))
    return tuple(np.array(knots).T)


def isevaluable(self, s):
    try:
        eval(s)
        return True
    except Exception:
        return False


def path_function(a, b):
    return os.path.abspath(a)


def expand_substitution(self, param, subs={}, elements={}, absolute=False):
    if isinstance(param, (str)):
        subs["master_lattice"] = (
            path_function(
                self.global_parameters["master_lattice"],
                self.global_parameters["master_subdir"],
            )
            + "/"
        )
        subs["master_subdir"] = "./"
        regex = re.compile(r"\$(.*)\$")
        s = re.search(regex, param)
        if s:
            if isevaluable(self, s.group(1)) is True:
                replaced_str = str(eval(re.sub(regex, str(eval(s.group(1))), param)))
            else:
                replaced_str = re.sub(regex, s.group(1), param)
            for key in subs:
                replaced_str = replaced_str.replace(key, subs[key])
            if os.path.exists(replaced_str):
                replaced_str = path_function(
                    replaced_str, self.global_parameters["master_subdir"]
                ).replace("\\", "/")
            for e in elements:
                if e in replaced_str:
                    print("Element is in string!", e, replaced_str)
            return replaced_str
        else:
            return param
    else:
        return param


def clean_directory(folder):
    for the_file in os.listdir(folder):
        file_path = os.path.join(folder, the_file)
        try:
            if os.path.isfile(file_path):
                os.unlink(file_path)
        except Exception as e:
            warn(f"clean_directory could not remove {file_path}: {e}")


def copylink(source, destination):
    try:
        copyfile(source, destination)
    except SameFileError:
        pass


def gpt_environment(global_parameters):
    """
    The environment to run GPT in. GPT reads ``GPTLICENSE`` from it.
    """
    if not global_parameters.get("GPTLICENSE"):
        raise RuntimeError("GPT needs a licence: set the GPTLICENSE environment variable")
    return {
        **os.environ,
        "GPTLICENSE": str(global_parameters["GPTLICENSE"]),
        "OMP_WAIT_POLICY": "PASSIVE",
    }


_CONVERSION = None
"""``(convert, items)`` for the forked workers of :func:`convert_outputs`."""


def _convert_one(index):
    """Convert one item, returning its warnings for the parent, which would otherwise never see them."""
    convert, items = _CONVERSION
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")  # the parent's filters decide when it re-raises them
        convert(items[index])
    return [(str(w.message), w.category, w.filename, w.lineno) for w in caught]


def _one_torch_thread():
    """A forked worker's torch runs on one thread: torch's thread pool, started before the fork, is not
    in the child, which waits for it forever. torch's DataLoader does the same for its forked workers."""
    if "torch" in sys.modules:
        sys.modules["torch"].set_num_threads(1)


def convert_outputs(convert, items, workers: int = 1) -> None:
    """
    Call ``convert(item)`` for each item, in ``workers`` forked processes if more than 1.

    The workers inherit ``convert`` and ``items`` through the fork, so neither is pickled,
    but changes they make to Python objects are lost; ``convert`` should only write files.
    Their warnings are raised again here. A worker that dies raises ``BrokenProcessPool``.
    Without ``fork`` (Windows), or inside a daemonic process (a ``multiprocessing.Pool``
    worker), the items are converted one by one.

    Parameters
    ----------
    convert: callable
        Converts one item.
    items: list
        Items to convert.
    workers: int
        Number of processes.
    """
    global _CONVERSION
    items = list(items)
    workers = min(workers, len(items))
    if (workers <= 1 or "fork" not in multiprocessing.get_all_start_methods()
            or multiprocessing.current_process().daemon):
        for item in items:
            convert(item)
        return
    _CONVERSION = (convert, items)
    try:
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("fork"), initializer=_one_torch_thread
        ) as pool:
            chunksize = max(1, len(items) // (4 * workers))
            for caught in pool.map(_convert_one, range(len(items)), chunksize=chunksize):
                for message, category, filename, lineno in caught:
                    warnings.warn_explicit(message, category, filename, lineno)
    finally:
        _CONVERSION = None


def convert_numpy_types(v):
    if isinstance(v, dict):
        return {key: convert_numpy_types(item) for key, item in v.items()}
    elif isinstance(v, (np.ndarray, list, tuple)):
        try:
            return [convert_numpy_types(li) for li in v]
        except TypeError:
            return float(v)
    elif isinstance(v, (np.float64, np.float32, np.float16)):
        return float(v)
    elif isinstance(
        v,
        (
            np.int_,
            np.intc,
            np.intp,
            np.int8,
            np.int16,
            np.int32,
            np.int64,
            np.uint8,
            np.uint16,
            np.uint32,
            np.uint64,
        ),
    ):
        return int(v)
    elif isinstance(v, FieldMap):
        return convert_numpy_types(v.model_dump())
    else:
        return v

def normalize(obj):
    if isinstance(obj, dict):
        return {k: normalize(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [normalize(v) for v in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.generic):  # np.float64, np.int64, etc.
        return obj.item()
    elif isinstance(obj, (int, float)):
        return float(obj)  # Normalize int to float
    else:
        return obj

def deepdiff_to_nested(diff: dict) -> dict:
    """Convert the ``values_changed`` part of a DeepDiff result into nested dicts."""
    nested = {}

    if 'values_changed' not in diff:
        return nested

    for path, change in diff['values_changed'].items():
        # Strip the "root" prefix and split the path into keys
        parts = path.replace("root", "").strip(".")
        keys = []
        current = ""
        in_brackets = False

        # Parse keys like ['a']['b'][0]['c'] → ['a','b',0,'c']
        for char in parts:
            if char == "[":
                in_brackets = True
                current = ""
            elif char == "]":
                in_brackets = False
                key = current.strip("'\"")
                keys.append(int(key) if key.isdigit() else key)
            elif in_brackets:
                current += char

        d = nested
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        d[keys[-1]] = {
            "old": change["old_value"],
            "new": change["new_value"],
        }

    return nested

def compare_multiple_models(model_pairs: list[tuple[Element, Element]]) -> dict:
    """Return a nested dict of changes, by element name, for (old, new) model pairs."""
    all_changes = {}
    for old, new in model_pairs:
        old_dump = normalize(old.model_dump(exclude_computed_fields=True))
        new_dump = normalize(new.model_dump(exclude_computed_fields=True))
        if old_dump == new_dump:
            all_changes[old.name] = {}
            continue

        diff = DeepDiff(old_dump, new_dump, ignore_order=True, significant_digits=10)
        nested_diff = deepdiff_to_nested(diff.to_dict())
        all_changes[old.name] = nested_diff

    return all_changes


def set_deep_attr(obj, dotted_path, value):
    """Set nested attribute using a dotted path like 'a.b.c.d'."""
    attrs = dotted_path.split('.')
    target = obj
    for attr in attrs[:-1]:
        target = getattr(target, attr)
    setattr(target, attrs[-1], value)

def is_computed_field(obj, dotted_path):
    """True if a dotted path like 'a.b.c' names a pydantic computed (read-only) field."""
    *parents, leaf = dotted_path.split('.')
    for attr in parents:
        obj = getattr(obj, attr, None)
    return leaf in getattr(type(obj), "model_computed_fields", {})

def flatten_changes_dict(d, parent_key=""):
    """Flatten nested dict keys into a list of (dotted_path, value)."""
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}.{k}" if parent_key else k
        if isinstance(v, dict) and not ("old" in v and "new" in v):
            items.extend(flatten_changes_dict(v, new_key))
        elif isinstance(v, dict) and "new" in v:
            # This node contains the actual value diff
            items.append((new_key, v["new"]))
        else:
            # Simple leaf
            items.append((new_key, v))
    return items


__getattr__ = deprecated_aliases(
    __name__,
    globals(),
    {
        "saveFile": "save_file",
    },
)
