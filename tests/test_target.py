"""The harness of the target set (tests/target/): how it reads pages, runs cells and compares doctest output."""
import doctest
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent / "target"))
import doctests  # noqa: E402
import pages  # noqa: E402
import run  # noqa: E402


@pytest.mark.parametrize(("want", "got", "passes"), [
    ("3.14\n", "3.14159\n", True),  # matches to the two places written
    ("3.14\n", "3.15\n", True),  # within 10**-2, the bound included, as in pytest
    ("3.14\n", "3.16\n", False),
    ("Array(-0.5, dtype=float32)\n", "Array(-0.49999997, dtype=float32)\n", True),
    # NumPy pads an array's elements to the widest, so the spaces differ too: as in pytest, no match.
    ("Array([ 0.  ,  1.25, -0.5 ], dtype=float32)\n", "Array([ 0.  ,  1.25, -0.49999997], dtype=float32)\n", False),
    ("1.5e-3\n", "0.0015001\n", True),
    ("[1. 2.]\n", "[1. 2. 3.]\n", False),  # a different count of numbers
    ("x1.5\n", "x1.6\n", False),  # a digit inside a name is no number
    ("Array(1, dtype=int32)\n", "Array(2, dtype=int32)\n", False),  # integers compare exactly
])
def test_number_checker_matches_floats_to_the_written_precision(want, got, passes):
    assert doctests.NumberChecker().check_output(want, got, doctest.NORMALIZE_WHITESPACE) is passes


def test_cells_read_both_forms_of_options():
    text = ("text\n```{code-cell}\n:tags: [raises-exception, hide-output]\n\n1 / 0\n```\n"
            "```{code-cell} ipython3\n---\nid: abc\ntags: [remove-cell]\n---\nx = 1\n```\n"
            "```python\nnot_a_cell()\n```\n")
    cells = pages.cells(text)
    assert [(cell.source.strip(), cell.tags) for cell in cells] == [
        ("1 / 0", ["raises-exception", "hide-output"]), ("x = 1", ["remove-cell"])]


def test_magics_and_shell_commands():
    assert pages._without_magics("%xmode minimal\n!pip install torch\n%time y = f(x)\n%timeit -n 3 f(x)\n") == \
        "y = f(x)\nf(x)\n"
    assert pages._without_magics("%%time\nz = 2\n") == "z = 2\n"


def test_a_cell_shows_its_output_its_last_value_or_its_error():
    namespace: dict = {}
    assert pages.run_cell("print('a')\n[1, 2]", namespace)["output"] == "a\n[1, 2]\n"
    assert pages.run_cell("x = 3\nx;", namespace)["output"] == ""
    assert pages.run_cell("None", namespace)["output"] == ""
    assert pages.run_cell("x + 1", namespace)["output"] == "4\n"  # the namespace is kept between cells
    assert pages.run_cell("1 / 0", namespace)["error"] == "ZeroDivisionError: division by zero"
    warned = pages.run_cell("import warnings\nwarnings.warn('careful')", namespace)
    assert (warned["output"], warned["stderr"]) == ("", "UserWarning: careful\n")


def test_pages_compare_apart_from_object_addresses():
    cell = {"output": "<object object at 0x7f83d2d24ee0>\n", "error": "", "raises": False}
    assert run.first_difference([cell], [{**cell, "output": "<object object at 0x7fae6f324ee0>\n"}]) is None
    assert run.first_difference([cell], [{**cell, "output": "other\n"}]) is not None


def test_doctests_are_those_jax_defines():
    names = {test.name for test in doctests.doctests()}
    assert "jax.numpy.ndarray.at" in names  # a property of jax.Array
    assert "jax.numpy.linalg.norm" in names
    assert not {"jax.numpy.save", "jax.numpy.finfo", "jax.numpy.dtype"} & names  # NumPy's and ml_dtypes' own
