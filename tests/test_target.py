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


def test_known_differences_compare_errors_but_not_output():
    cell = {"output": "0.40110114\n", "error": "", "raises": False}
    other = {**cell, "output": "0.40110111\n"}
    assert run.first_difference([cell, cell], [cell, other], {1: "reason"}) is None
    assert run.first_difference([cell, cell], [other, cell], {1: "reason"}) is not None  # only the listed cell
    assert run.first_difference([cell], [{**other, "error": "ValueError: x"}], {0: "reason"}) is not None


def test_pages_run_seeded():
    text = "```{code-cell}\nimport random\nimport numpy as np\nprint(np.random.normal(), random.random())\n```\n"
    first = pages.run_page(text)
    import numpy as np  # noqa: PLC0415

    np.random.normal()  # whatever ran before, the page starts from the seed
    assert pages.run_page(text) == first


def test_doctests_are_those_jax_defines():
    names = {test.name for test in doctests.doctests()}
    assert "jax.numpy.ndarray.at" in names  # a property of jax.Array
    assert "jax.numpy.linalg.norm" in names
    assert not {"jax.numpy.save", "jax.numpy.finfo", "jax.numpy.dtype"} & names  # NumPy's and ml_dtypes' own


def test_a_section_is_left_out_up_to_the_next_heading_of_its_level():
    text = ("(intro)=\n# Title\n```{code-cell}\na = 1\n```\n(devices)=\n## Devices\n```{code-cell}\nb = 2\n```\n"
            "### Within\n```{code-cell}\nc = 3\n```\n(next)=\n## Next\n```{code-cell}\nd = 4\n```\n")
    kept = pages.without_section(text, "devices")
    assert [cell.source.strip() for cell in pages.cells(kept)] == ["a = 1", "d = 4"]
    assert "(next)=\n## Next" in kept  # the label of the next section stays with it
    last = pages.without_section(text, "next")  # the last section runs to the end of the page
    assert [cell.source.strip() for cell in pages.cells(last)] == ["a = 1", "b = 2", "c = 3"]


def test_a_line_is_left_out_and_must_exist():
    text = "```{code-cell}\nimport jax\njax.config.update('n', 8)  # note\n```\n"
    assert pages.cells(pages.without_line(text, "jax.config.update('n', 8)  # note"))[0].source == "import jax\n"
    with pytest.raises(ValueError, match="has no line"):
        pages.without_line(text, "missing()")


def test_callbacks_page_counts_without_its_sharding_section():
    # ADR 0001, "Target" (decided on 2026-12-23). Needs the pages (fetch_docs.sh).
    page = run.DOCS / "201" / "callbacks.md"
    if not page.exists():
        pytest.skip("the documentation is not fetched (tests/target/fetch_docs.sh)")
    text = page.read_text()
    kept = pages._apply_options(text, run.PARTLY_EXCLUDED["201/callbacks.md"].options)
    sources = "".join(cell.source for cell in pages.cells(kept))
    assert "jax_num_cpu_devices" not in sources and "shard_map" not in sources
    assert "custom_jvp" in sources and "io_callback" in sources  # the sections around it stay
    assert len(pages.cells(text)) - len(pages.cells(kept)) == 2  # the two cells of the sharding section
