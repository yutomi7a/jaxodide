"""Run the target set of ADR 0001 with real JAX or with jaxodide in CPython, and compare the two.

Usage:
  python tests/target/run.py jax|jaxodide    writes tests/target/results/<side>.json
  python tests/target/run.py compare         compares the two files and prints what passes

The target set is the docstring examples of jax.numpy, jax.lax, jax.random, jax.nn and jax.scipy (`doctests.py`) and
the code cells of the tutorial pages in docs/101, docs/201 and docs/notebooks (`pages.py`, after `fetch_docs.sh`),
leaving out the pages about multiple devices, sharding, Pallas and accelerators (`EXCLUDED`) and the sections of
other pages about them (`PARTLY_EXCLUDED`). Each page runs in its
own process, from a temporary directory, with the packages of the `target` extra that the pages import. With jaxodide, jaxlib's own compiled modules stand in for the WebAssembly
build, as in tests/test_jaxodide.py.

A doctest counts when it passes with real JAX here; it passes on jaxodide when it passes there too. A page counts when
it runs with real JAX here: no cell raises unless it is tagged `raises-exception`, and every such cell does raise. It
passes on jaxodide when every cell shows the same as with real JAX, apart from object addresses and the output of the
cells in `KNOWN_DIFFERENCES`. Pages run with NumPy's global generator seeded (`pages.SEED`).
"""
from __future__ import annotations

import dataclasses
import json
import pathlib
import re
import subprocess
import sys
import tempfile
from typing import Any

HERE = pathlib.Path(__file__).parent
DOCS = HERE / "docs"
RESULTS = HERE / "results"
CASES = HERE.parent / "cases"
TIMEOUT_SECONDS = 900

# Pages left out of the target set (ADR 0001, "Target"), with the reason.
EXCLUDED = {
    "201/sharding.md": "sharding over several devices",
    "201/shard-map.md": "several devices",
    "201/placement.md": "eight CPU devices (jax_num_cpu_devices=8)",
    "notebooks/shard_map.md": "several devices",
    "notebooks/colocated-python.md": "several devices and hosts",
    "notebooks/cute_dsl_jax.md": "GPU kernels",
}

@dataclasses.dataclass(frozen=True)
class PartlyExcluded:
    """What a page counts without, and why; `options` are those of pages.py."""

    reason: str
    options: list[str]


# Pages that count without some sections and lines (ADR 0001, "Target"). The same is left out with real JAX and with
# jaxodide.
PARTLY_EXCLUDED = {
    "201/callbacks.md": PartlyExcluded(
        "the section on callbacks and sharding, and the setting of eight CPU devices for it",
        ["--without-section", "jax-201-callbacks-sharding",
         "--without-line", "jax.config.update('jax_num_cpu_devices', 8)  # simulate 8 devices, for the sharding section"]),
}

# Cells whose output is not compared, with the reason (ADR 0001, "Target"): what they print differs from JAX's within
# the documented floating point differences, in more digits than the page prints. Their errors are still compared.
KNOWN_DIFFERENCES: dict[str, dict[int, str]] = {
    "101/pytrees.md": {9: "the loss after 100 steps of training differs in its last printed digits (0.40110114 on JAX, "
                          "0.4011011 on jaxodide): the order of summation in dot_general and reduce_sum"},
}

_JAXODIDE = f"""
import sys
sys.path.insert(0, {str(CASES)!r})
from native_from_jaxlib import native
import jaxodide
jaxodide.install(native)
"""


def pages() -> list[str]:
    """The pages of the target set with code cells, as paths relative to docs/."""
    names = sorted(str(path.relative_to(DOCS)) for path in DOCS.glob("*/*.md") if "```{code-cell}" in path.read_text())
    return [name for name in names if name not in EXCLUDED]


def _run_script(side: str, script: pathlib.Path, arguments: list[str]) -> Any:
    prelude = _JAXODIDE if side == "jaxodide" else "import sys\n"
    code = f"{prelude}\nimport runpy\nsys.argv = {[str(script), *arguments]!r}\nrunpy.run_path({str(script)!r}, run_name='__main__')"
    with tempfile.TemporaryDirectory() as directory:
        try:
            process = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=directory,
                                     timeout=TIMEOUT_SECONDS, check=False)
        except subprocess.TimeoutExpired:
            return {"crash": f"timed out after {TIMEOUT_SECONDS} s"}
    lines = process.stdout.strip().splitlines()
    if process.returncode != 0 or not lines:
        return {"crash": f"exit code {process.returncode}: {process.stderr[-1500:]}"}
    return json.loads(lines[-1])


def run_side(side: str) -> None:
    results: dict[str, Any] = {"doctests": _run_script(side, HERE / "doctests.py", []), "pages": {}}
    for page in pages():
        print(f"{side}: {page}", file=sys.stderr, flush=True)
        options = PARTLY_EXCLUDED[page].options if page in PARTLY_EXCLUDED else []
        results["pages"][page] = _run_script(side, HERE / "pages.py", [str(DOCS / page), *options])
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{side}.json").write_text(json.dumps(results, indent=1))


def page_problem(cells: Any) -> str | None:
    """Why a page does not run with real JAX, or None."""
    if isinstance(cells, dict):
        return cells["crash"]
    for index, cell in enumerate(cells):
        if cell["raises"] and not cell["error"]:
            return f"cell {index} is tagged raises-exception but does not raise"
        if cell["error"] and not cell["raises"]:
            return f"cell {index}: {cell['error'][:300]}"
    return None


def _without_addresses(text: str) -> str:
    """Object addresses (`<object object at 0x7f83d2d24ee0>`) differ from run to run."""
    return re.sub(r" at 0x[0-9a-f]+", " at 0x...", text)


def first_difference(expected: Any, got: Any, known: dict[int, str] | None = None) -> str | None:
    """The first cell that shows something else, apart from addresses and the output of the `known` cells."""
    if isinstance(got, dict):
        return got["crash"][:300]
    for index, (want, have) in enumerate(zip(expected, got, strict=True)):
        for key in ("output", "error"):
            if key == "output" and index in (known or {}):
                continue
            if _without_addresses(want[key]) != _without_addresses(have[key]):
                return f"cell {index} {key}: expected {want[key][:150]!r}, got {have[key][:150]!r}"
    return None


def compare() -> dict[str, Any]:
    jax, jaxodide = (json.loads((RESULTS / f"{side}.json").read_text()) for side in ("jax", "jaxodide"))
    doctests = [name for name, result in jax["doctests"].items() if result == "pass"]
    doctests_passing = [name for name in doctests if jaxodide["doctests"].get(name) == "pass"]
    report: dict[str, Any] = {
        "doctests": {"total": len(jax["doctests"]), "pass with JAX": len(doctests),
                     "pass with jaxodide": len(doctests_passing)},
        "pages": {"excluded": EXCLUDED,
                  "partly excluded": {page: entry.reason for page, entry in PARTLY_EXCLUDED.items()},
                  "known differences": {page: {f"cell {index}": reason for index, reason in cells.items()}
                                        for page, cells in KNOWN_DIFFERENCES.items()},
                  "not runnable with JAX": {}, "pass with jaxodide": [], "fail with jaxodide": {}},
    }
    for page, cells in jax["pages"].items():
        problem = page_problem(cells)
        if problem is not None:
            report["pages"]["not runnable with JAX"][page] = problem
            continue
        difference = first_difference(cells, jaxodide["pages"].get(page, {"crash": "not run"}),
                                      KNOWN_DIFFERENCES.get(page))
        if difference is None:
            report["pages"]["pass with jaxodide"].append(page)
        else:
            report["pages"]["fail with jaxodide"][page] = difference
    return report


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        print(json.dumps(compare(), indent=1))
    else:
        run_side(sys.argv[1])
