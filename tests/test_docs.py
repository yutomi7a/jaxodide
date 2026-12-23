"""The site's pages in docs/: their examples print the same on jaxodide as on real JAX, the outputs they show are
JAX's, their links resolve, every page is in the site's navigation (mkdocs.yml), and the Primitives page is current.

The Python blocks of a page run in order in one namespace, in a new process: once on real JAX, without the lines
that import and install jaxodide, and once on jaxodide, installed with jaxlib's own compiled modules (as in
tests/test_jaxodide.py), so that the page's own `jaxodide.install()` finds it installed. A plain block right after a
Python block is the output it shows. A comment on the line before a block changes that: `<!-- jaxodide only -->`
skips it on JAX, `<!-- not run -->` skips it altogether (code for Pyodide only, such as micropip).
"""
import dataclasses
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
from test_jaxodide import _INSTALL

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
PAGES = sorted(DOCS.rglob("*.md"))
_BLOCK = re.compile(r"(?:<!-- (jaxodide only|not run) -->\n)?^```python\n(.*?)^```\n(?:\n?^```\n(.*?)^```$)?",
                    re.MULTILINE | re.DOTALL)
_IMPORT = re.compile(r"^import jaxodide\n", re.MULTILINE)
_INSTALL_CALL = re.compile(r"\bjaxodide\.install\([^)]*\)")

# Runs the blocks given as JSON in argv[1] in one namespace and prints what each printed, or the error it raised.
_RUNNER = """
import contextlib, io, json, sys, traceback
namespace = {"__name__": "__main__"}
shown = []
for path, line, code in json.loads(sys.argv[1]):
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        try:
            exec(compile("\\n" * line + code, path, "exec"), namespace)
        except Exception as error:
            print("".join(traceback.format_exception_only(type(error), error)).strip())
    shown.append(output.getvalue())
print(json.dumps(shown))
"""


@dataclasses.dataclass(frozen=True)
class Block:
    marker: str | None
    code: str
    line: int
    shown: str | None  # the output the page shows after it


def _page_id(page: Path) -> str:
    return page.relative_to(DOCS).as_posix()


def blocks(page: Path) -> list[Block]:
    text = page.read_text()
    return [Block(match.group(1), match.group(2), text[:match.start(2)].count("\n"), match.group(3))
            for match in _BLOCK.finditer(text)]


def without_jaxodide(code: str) -> str:
    """The code as it runs on real JAX: no import of jaxodide, and `jaxodide.install()` gives the `jax` module."""
    return _INSTALL_CALL.sub('__import__("jax")', _IMPORT.sub("", code))


def run_blocks(page: Path, on_jax: bool) -> list[str]:
    """What each block that runs on this side prints."""
    chosen = [block for block in blocks(page)
              if block.marker != "not run" and not (on_jax and block.marker == "jaxodide only")]
    arguments = json.dumps([(str(page), block.line, without_jaxodide(block.code) if on_jax else block.code)
                            for block in chosen])
    prelude = "import sys\n" if on_jax else _INSTALL
    process = subprocess.run([sys.executable, "-c", prelude + _RUNNER, arguments], capture_output=True, text=True,
                             timeout=600, check=False, cwd=ROOT)
    assert process.returncode == 0, process.stderr[-3000:]
    return json.loads(process.stdout.strip().splitlines()[-1])


_PAGES_WITH_CODE = [page for page in PAGES if blocks(page)]


def test_blocks_are_found():
    found = blocks(DOCS / "index.md")
    assert found and found[0].code.startswith("import jaxodide\n") and found[0].shown is not None


def test_jaxodide_lines_are_left_out_on_jax():
    assert without_jaxodide("import jaxodide\njax = jaxodide.install()\nx = 1\n") == 'jax = __import__("jax")\nx = 1\n'


@pytest.mark.parametrize("page", _PAGES_WITH_CODE, ids=_page_id)
def test_examples_print_what_jax_prints(page):
    """Each block prints the same on jaxodide as on JAX, and a block's shown output is what it prints (on JAX, or
    for a block that runs on jaxodide only, on jaxodide)."""
    run = [block for block in blocks(page) if block.marker != "not run"]
    printed_on_jaxodide = dict(zip(run, run_blocks(page, on_jax=False), strict=True))
    on_jax = [block for block in run if block.marker is None]
    printed_on_jax = dict(zip(on_jax, run_blocks(page, on_jax=True), strict=True))
    for block in run:
        expected = printed_on_jax.get(block, printed_on_jaxodide[block])
        if block.shown is not None:
            assert expected == block.shown, f"line {block.line}: the page shows something else"
        assert printed_on_jaxodide[block] == expected, f"line {block.line}: jaxodide prints something else"


def _anchors(page: Path) -> set[str]:
    """GitHub's anchors of the page's headings."""
    text = re.sub(r"^```.*?^```$", "", page.read_text(), flags=re.MULTILINE | re.DOTALL)
    return {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")
            for heading in re.findall(r"^#+ (.+)$", text, flags=re.MULTILINE)}


@pytest.mark.parametrize("page", [*PAGES, ROOT / "README.md"], ids=lambda page: page.relative_to(ROOT).as_posix())
def test_relative_links_resolve(page):
    for link in re.findall(r"\]\((?!https?:)([^)\s]+)\)", page.read_text()):
        path, _, anchor = link.partition("#")
        target = (page.parent / path).resolve() if path else page
        assert target.is_file(), link
        if anchor:
            assert anchor in _anchors(target), link


def test_every_page_is_in_the_site_navigation():
    listed = set(re.findall(r"[\w/.-]+\.md", (ROOT / "mkdocs.yml").read_text()))
    assert listed == {_page_id(page) for page in PAGES}


def test_primitives_page_is_current():
    # In a new process: the generator imports JAX's modules, which must not be jaxodide's here.
    process = subprocess.run([sys.executable, str(ROOT / "scripts" / "gen_primitives.py"), "--print"],
                             capture_output=True, text=True, timeout=600, check=False, cwd=ROOT)
    assert process.returncode == 0, process.stderr[-3000:]
    page = DOCS / "reference" / "primitives.md"
    assert process.stdout == page.read_text(), "run: uv run --extra test python scripts/gen_primitives.py"
