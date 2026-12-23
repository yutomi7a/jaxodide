"""Run the code cells of a tutorial page (MyST markdown) and print what each cell shows, as JSON (last line of stdout).

Usage: python pages.py <page.md> [--without-section LABEL] ... [--without-line LINE] ...

`--without-section` leaves out the section that starts at a MyST label (`(LABEL)=` before a heading), up to the next
heading of the same or a higher level; `--without-line` leaves out a line of code, written exactly as in the page
(run.py's `PARTLY_EXCLUDED`).

The cells run in order in one namespace, as in the notebook that the documentation build executes, after importing
JAX (whose import draws from NumPy's global generator) and seeding that generator and Python's `random` (`SEED`). What a cell shows
is what it prints, then the `repr` of its last line if that is an expression whose value is not None (and the line
does not end in `;`), as IPython displays it, or the exception it raised, as `%xmode minimal` shows it. The magics
that the pages use are handled as follows: `%xmode` and shell commands (`!pip install ...`) are ignored, `%time` and `%timeit` run their statement once
(their timings differ from run to run anyway), and `%%time` runs the rest of the cell.
"""
from __future__ import annotations

import ast
import contextlib
import dataclasses
import io
import json
import re
import sys
import traceback
import warnings
from typing import Any

_CELL = re.compile(r"^```\{code-cell\}[^\n]*\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)


@dataclasses.dataclass
class Cell:
    source: str
    tags: list[str]


def _split_options(body: str) -> tuple[dict[str, str], str]:
    """The options of a cell (`:key: value` lines, or a `---` block of `key: value` lines) and its code."""
    lines = body.splitlines(keepends=True)
    options: dict[str, str] = {}
    if lines and lines[0].strip() == "---":
        end = next(index for index in range(1, len(lines)) if lines[index].strip() == "---")
        for line in lines[1:end]:
            key, _, value = line.partition(":")
            options[key.strip()] = value.strip()
        return options, "".join(lines[end + 1:])
    while lines and lines[0].startswith(":"):
        key, _, value = lines.pop(0)[1:].partition(":")
        options[key.strip()] = value.strip()
    return options, "".join(lines)


def cells(text: str) -> list[Cell]:
    found = []
    for match in _CELL.finditer(text):
        options, source = _split_options(match.group(1))
        tags = [tag.strip() for tag in options.get("tags", "").strip("[]").split(",") if tag.strip()]
        found.append(Cell(source, tags))
    return found


def without_section(text: str, label: str) -> str:
    """The page without the section that starts at the MyST label `(label)=`."""
    lines = text.splitlines(keepends=True)
    start = next(index for index, line in enumerate(lines) if line.strip() == f"({label})=")
    heading = next(index for index in range(start + 1, len(lines)) if lines[index].startswith("#"))
    level = len(lines[heading]) - len(lines[heading].lstrip("#"))
    end = len(lines)
    for index in range(heading + 1, len(lines)):
        line = lines[index]
        if line.startswith("#") and len(line) - len(line.lstrip("#")) <= level:
            end = index
            # A label belongs to the heading after it.
            while end - 1 > heading and (lines[end - 1].strip() == "" or lines[end - 1].strip().endswith(")=")):
                end -= 1
            break
    return "".join(lines[:start] + lines[end:])


def without_line(text: str, line: str) -> str:
    """The page without the lines that are `line` (apart from surrounding white space)."""
    kept = [page_line for page_line in text.splitlines(keepends=True) if page_line.strip() != line.strip()]
    if len(kept) == len(text.splitlines()):
        raise ValueError(f"the page has no line {line!r}")
    return "".join(kept)


def _without_magics(source: str) -> str:
    lines = source.splitlines()
    if lines and lines[0].startswith("%%time"):
        lines = lines[1:]
    kept = []
    for line in lines:
        if line.startswith(("%xmode", "!")):  # shell commands (`!pip install`) are not run either
            continue
        magic = re.match(r"%(time|timeit)\s+(?:-[nr]\s*\d+\s+|-[a-z]+\s+)*(.*)$", line)
        kept.append(magic.group(2) if magic else line)
    return "\n".join(kept) + "\n"


def _error_text(error: BaseException) -> str:
    return "".join(traceback.format_exception_only(type(error), error)).strip()


def run_cell(source: str, namespace: dict[str, Any]) -> dict[str, str]:
    """Run one cell; what it shows (`output`), what it wrote to stderr and the error it raised, if any."""
    stdout, stderr = io.StringIO(), io.StringIO()
    error = ""
    code = _without_magics(source)
    with (contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr),
          warnings.catch_warnings(record=True) as caught):
        warnings.simplefilter("always")
        try:
            tree = ast.parse(code)
            last = tree.body[-1] if tree.body else None
            if isinstance(last, ast.Expr) and not code.rstrip().endswith(";"):
                exec(compile(ast.Module(tree.body[:-1], type_ignores=[]), "<cell>", "exec"), namespace)
                value = eval(compile(ast.Expression(last.value), "<cell>", "eval"), namespace)
                if value is not None:
                    print(repr(value))
            else:
                exec(compile(tree, "<cell>", "exec"), namespace)
        except BaseException as raised:  # noqa: BLE001  (the error is what the cell shows)
            if isinstance(raised, KeyboardInterrupt):
                raise
            error = _error_text(raised)
    for warning in caught:
        stderr.write(f"{warning.category.__name__}: {warning.message}\n")
    return {"output": stdout.getvalue(), "stderr": stderr.getvalue(), "error": error}


# The seed of NumPy's global generator and of Python's `random`, set before a page runs: some pages draw data from them
# without a seed (101/pytrees.md trains on `np.random.normal`), and their output would differ from run to run.
SEED = 0


def run_page(text: str) -> list[dict[str, Any]]:
    import random  # noqa: PLC0415

    import jax  # noqa: F401, PLC0415  (importing JAX draws from NumPy's generator; jaxodide.install() imports it)
    import numpy as np  # noqa: PLC0415

    random.seed(SEED)
    np.random.seed(SEED)
    namespace: dict[str, Any] = {"__name__": "__main__"}
    results = []
    for cell in cells(text):
        result = run_cell(cell.source, namespace)
        results.append({**result, "raises": "raises-exception" in cell.tags})
    return results


def _apply_options(text: str, options: list[str]) -> str:
    for flag, value in zip(options[::2], options[1::2], strict=True):
        if flag == "--without-section":
            text = without_section(text, value)
        elif flag == "--without-line":
            text = without_line(text, value)
        else:
            raise ValueError(f"unknown option {flag}")
    return text


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as page:
        print(json.dumps(run_page(_apply_options(page.read(), sys.argv[2:]))))
