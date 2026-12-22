"""Run the docstring examples of jax.numpy, jax.lax, jax.random, jax.nn and jax.scipy; print the results as JSON.

Usage: python doctests.py [name prefix ...]

Each public function and class that JAX defines in those modules and their public submodules is one doctest, named
by where it is found first (`jax.numpy.linalg.norm`); an object found under several names counts once. Objects that
jax.numpy re-exports from NumPy or ml_dtypes (`jnp.save`, `jnp.finfo`) are left out, as JAX's CI leaves them out. It passes when all its
examples print what they show. The examples run as JAX's documentation CI runs them (`pytest --doctest-modules` with
JAX's conftest.py and pyproject.toml): in the globals of the module that defines the object, with `jax`, `lax`, `jnp`
and `np` added, and with the options NUMBER and NORMALIZE_WHITESPACE. The standard library's doctest has no NUMBER,
so `NumberChecker` implements it as pytest does: a float in the expected output needs to match only to the precision
written there, that is within 10**-places (the bound included) or a relative 1e-6. Only the standard library is used, so that this also runs in Pyodide.

The last line of stdout is {name: "pass" | "fail: <the first failing example and what it printed>"}.
"""
from __future__ import annotations

import doctest
import importlib
import inspect
import io
import json
import re
import sys
import types
from typing import Any

MODULES = ("jax.numpy", "jax.lax", "jax.random", "jax.nn", "jax.scipy")

# A float as Python and NumPy print it: with a point or an exponent.
_FLOAT = re.compile(r"(?<![\w.])[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|(?<![\w.])[+-]?\d+[eE][+-]?\d+")


def _precision(text: str) -> int:
    """How many decimal places a float is written to: 3.14 has 2, 1.5e-3 has 4, 2e3 has -3."""
    mantissa, _, exponent = text.lower().partition("e")
    places = len(mantissa.partition(".")[2])
    return places - int(exponent or 0)


class NumberChecker(doctest.OutputChecker):
    """doctest's checker with pytest's NUMBER: floats match to the precision of the expected output."""

    def check_output(self, want: str, got: str, optionflags: int) -> bool:
        if super().check_output(want, got, optionflags):
            return True
        wanted, gotten = list(_FLOAT.finditer(want)), list(_FLOAT.finditer(got))
        if not wanted or len(wanted) != len(gotten):
            return False
        pieces, last = [], 0
        for expected, actual in zip(wanted, gotten, strict=True):
            tolerance = max(10.0 ** -_precision(expected.group()), 1e-6 * abs(float(expected.group())))
            same = abs(float(expected.group()) - float(actual.group())) <= tolerance
            pieces.append(got[last:actual.start()] + (expected.group() if same else actual.group()))
            last = actual.end()
        return super().check_output(want, "".join(pieces) + got[last:], optionflags)


def _modules() -> list[types.ModuleType]:
    """The target modules and their public submodules, depth first."""
    found: list[types.ModuleType] = []

    def visit(module: types.ModuleType) -> None:
        if module in found:
            return
        found.append(module)
        for name in sorted(dir(module)):
            value = getattr(module, name, None)
            if (not name.startswith("_") and isinstance(value, types.ModuleType)
                    and value.__name__ == f"{module.__name__}.{name}"):
                visit(value)

    for name in MODULES:
        visit(importlib.import_module(name))
    return found


def doctests() -> list[doctest.DocTest]:
    import jax
    import numpy

    namespace = {"jax": jax, "lax": jax.lax, "jnp": jax.numpy, "np": numpy}
    finder = doctest.DocTestFinder()
    seen: set[int] = set()
    tests = []
    for module in _modules():
        for name in sorted(dir(module)):
            value = getattr(module, name, None)
            if name.startswith("_") or isinstance(value, types.ModuleType) or id(value) in seen:
                continue
            if not (inspect.isroutine(value) or inspect.isclass(value) or callable(value)):
                continue
            seen.add(id(value))
            defining = inspect.getmodule(value)
            if defining is None or defining.__name__.split(".")[0] != "jax":
                continue  # NumPy's and ml_dtypes' own objects that jax.numpy re-exports (jnp.save, jnp.finfo)
            globs = {**vars(defining), **namespace}
            try:
                found = finder.find(value, f"{module.__name__}.{name}", globs=globs)
            except ValueError:  # an object whose source lines cannot be found
                continue
            tests.extend(test for test in found if test.examples)
    return tests


def run(test: doctest.DocTest) -> str:
    output = io.StringIO()
    runner = doctest.DocTestRunner(NumberChecker(), optionflags=doctest.NORMALIZE_WHITESPACE)
    result = runner.run(test, out=output.write, clear_globs=True)
    if result.failed:
        report = output.getvalue()
        return "fail: " + report[report.find("Failed example:"):][:2000]
    return "pass"


def main(prefixes: list[str]) -> dict[str, str]:
    results = {}
    for test in doctests():
        if not prefixes or test.name.startswith(tuple(prefixes)):
            results[test.name] = run(test)
    return results


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1:])))
    sys.stdout.flush()
