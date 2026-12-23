"""jaxodide in Pyodide 314 with its WebAssembly extension, compared with JAX 0.12.2 on jaxlib in CPython.

Needs Node.js 22 or newer, `pnpm install` in tests/web, the extension built by native/build.sh (it goes into
src/jaxodide/, so the wheel built here contains it) and the ml_dtypes wheel built by native/build_ml_dtypes.sh.
Skipped otherwise; set JAXODIDE_REQUIRE_PYODIDE=1 to make that an error. Pyodide installs JAX from PyPI.
"""
import json
import os
import pathlib
import re
import shutil
import subprocess

import pytest
from test_jaxodide import ARRAY_ERROR, ARRAY_NEEDS_COMPUTING, NEEDS_COMPUTING, _run
from test_compute import REDUCTION_ERROR_FACTOR, check_contractions_match_jax, check_matches_jax
from test_lowering import check_kernels
from test_runtime import check_round_trips

TESTS = pathlib.Path(__file__).parent
WEB = TESTS / "web"
ROOT = TESTS.parent
NATIVE = list((ROOT / "src" / "jaxodide").glob("_native.*wasm32-emscripten.so"))
ML_DTYPES = list((ROOT / "native" / "dist").glob("ml_dtypes-*.whl"))
_MISSING = (shutil.which("node") is None or shutil.which("uv") is None
            or not (WEB / "node_modules" / "pyodide").exists() or not (WEB / "node_modules" / "onnxruntime-web").exists()
            or not NATIVE or not ML_DTYPES)
if _MISSING and os.environ.get("JAXODIDE_REQUIRE_PYODIDE"):  # set in CI, where a skip would hide a broken setup
    raise RuntimeError("Node.js, uv, tests/web/node_modules, the WebAssembly extension or the ml_dtypes wheel is "
                       "missing")
pytestmark = pytest.mark.skipif(
    _MISSING, reason="Node.js, uv, tests/web/node_modules, the WebAssembly extension (native/build.sh) or the "
                     "ml_dtypes wheel (native/build_ml_dtypes.sh) is missing",
)


def _jspi_flags() -> list[str]:
    """Node.js 22 needs a flag to enable JSPI; newer versions reject it as an unknown option."""
    flag = "--experimental-wasm-jspi"
    accepted = subprocess.run(["node", flag, "-e", ""], capture_output=True, check=False).returncode == 0
    return [flag] if accepted else []


@pytest.fixture(scope="module")
def wheels(tmp_path_factory: pytest.TempPathFactory) -> tuple[pathlib.Path, pathlib.Path]:
    output = tmp_path_factory.mktemp("wheels")
    subprocess.run(["uv", "build", "-q", "--wheel", "-o", str(output), str(ROOT)], check=True)
    return ML_DTYPES[0], next(output.glob("jaxodide-*.whl"))


def _run_web(wheels: tuple[pathlib.Path, pathlib.Path], script: str) -> tuple[dict, str]:
    """Run a script of tests/cases in Pyodide; return its JSON result and the runner's stderr."""
    process = subprocess.run(  # noqa: PLW1510  (returncode is asserted below)
        ["node", *_jspi_flags(), str(WEB / "run.mjs"), *map(str, wheels), str(TESTS / "cases" / script)],
        capture_output=True, text=True, timeout=900,
    )
    assert process.returncode == 0, process.stderr[-3000:]
    assert "jaxlib is StubModule" in process.stderr
    return json.loads(process.stdout.strip().splitlines()[-1]), process.stderr


def platform_neutral(jaxpr_text: str) -> str:
    """The jaxpr text with NumPy's integer scalars of either width written alike.

    Pyodide is a 32-bit platform, where NumPy's default integer is int32. JAX's own code computes some parameters
    with NumPy (vmap's axes, through np.arange and np.delete), so in Pyodide they print as `np.int32(1)` where 64-bit
    CPython prints `np.int64(1)`. The jaxprs mean the same; everything else must be equal.
    """
    return re.sub(r"np\.int(?:32|64)\(", "np.int(", jaxpr_text)


@pytest.fixture(scope="module")
def traced_in_pyodide(wheels: tuple[pathlib.Path, pathlib.Path]) -> tuple[dict, str]:
    return _run_web(wheels, "trace_cases.py")


# The start-up budget of ADR 0001: jaxodide.install(), which imports JAX, may take this long in Pyodide on Node.js.
# Measured on 2026-12-22 (AMD Ryzen 5 7640U): 3.88 to 3.93 s in five runs.
START_UP_BUDGET_SECONDS = 5.0


def install_seconds(runner_stderr: str) -> float:
    """How long jaxodide.install() took, as run.mjs reports it."""
    match = re.search(r"jaxodide\.install\(\) took ([0-9.]+) s", runner_stderr)
    assert match is not None, runner_stderr[-2000:]
    return float(match.group(1))


def check_start_up(seconds: float, report_only: bool) -> str:
    """Fail when install() went over the budget, unless report_only; return the line to report.

    The budget holds for the development machine. CI sets JAXODIDE_START_UP_REPORT_ONLY=1, because its runners are
    slower and vary from run to run (5.21 s on GitHub's ubuntu-latest on 2026-12-22, against 3.9 s here); there the
    time is only reported. The line is a GitHub Actions notice, which shows on the run's summary page.
    """
    within = seconds < START_UP_BUDGET_SECONDS
    assert within or report_only, f"jaxodide.install() took {seconds} s, over the budget of {START_UP_BUDGET_SECONDS} s"
    verdict = "within" if within else "over"
    return (f"::notice title=Start-up time::jaxodide.install() took {seconds} s in Pyodide, {verdict} the budget of "
            f"{START_UP_BUDGET_SECONDS} s (not checked here)")


def test_install_within_start_up_budget(
    traced_in_pyodide: tuple[dict, str], capsys: pytest.CaptureFixture[str],
) -> None:
    _, runner_stderr = traced_in_pyodide
    report_only = bool(os.environ.get("JAXODIDE_START_UP_REPORT_ONLY"))
    report = check_start_up(install_seconds(runner_stderr), report_only)
    if report_only:
        with capsys.disabled():  # into the job's log, past pytest's capture
            print(f"\n{report}")


def test_check_start_up_fails_over_the_budget_unless_report_only() -> None:
    with pytest.raises(AssertionError, match="over the budget"):
        check_start_up(5.21, report_only=False)
    assert "5.21 s in Pyodide, over the budget" in check_start_up(5.21, report_only=True)
    assert "within the budget" in check_start_up(3.9, report_only=False)


# Cases where jaxodide raises JAX's exception type with a message of its own (see test_jaxodide.py).
_OWN_MESSAGES = ("static_traced", "static_unhashable")


def test_jaxprs_match_jax(traced_in_pyodide: tuple[dict, str]) -> None:
    got, _ = traced_in_pyodide
    expected = _run("trace_cases.py", stand_in=False)
    assert got.keys() == expected.keys()
    for name in expected.keys() - set(_OWN_MESSAGES):
        assert platform_neutral(got[name]) == platform_neutral(expected[name]), name
    for name in _OWN_MESSAGES:
        assert expected[name].startswith("ValueError: ")
        assert got[name].startswith("ValueError: ") and "hashable" in got[name], got[name]


def test_platform_neutral_keeps_other_differences() -> None:
    assert platform_neutral("axes=(np.int32(1),)") == platform_neutral("axes=(np.int64(1),)")
    assert platform_neutral("axes=(np.int32(1),)") != platform_neutral("axes=(np.int64(2),)")
    assert platform_neutral("a:i32[]") != platform_neutral("a:i64[]")  # dtypes of values are not affected


def test_devices_match_jax(wheels: tuple[pathlib.Path, pathlib.Path]) -> None:
    got, _ = _run_web(wheels, "device_cases.py")
    expected = _run("device_cases.py", stand_in=False)
    assert got.keys() == expected.keys()
    for name in expected.keys() - set(NEEDS_COMPUTING):
        assert got[name] == expected[name], name
    for name in NEEDS_COMPUTING:
        assert got[name].startswith("builtins.NotImplementedError: "), got[name]


def test_arrays_match_jax(wheels: tuple[pathlib.Path, pathlib.Path]) -> None:
    got, _ = _run_web(wheels, "array_cases.py")
    expected = _run("array_cases.py", stand_in=False)
    assert got.keys() == expected.keys()
    for name in expected.keys() - set(ARRAY_NEEDS_COMPUTING):
        assert platform_neutral(got[name]) == platform_neutral(expected[name]), name
    assert [got[name] for name in ARRAY_NEEDS_COMPUTING] == [ARRAY_ERROR]


def test_every_dtype_round_trips_on_onnxruntime_web(wheels: tuple[pathlib.Path, pathlib.Path]) -> None:
    got, _ = _run_web(wheels, "runtime_cases.py")
    check_round_trips(got)
    assert got == _run("runtime_cases.py", stand_in=True)  # the same bytes as onnxruntime gives


def test_kernels_are_those_of_onnxruntime_web(wheels: tuple[pathlib.Path, pathlib.Path]) -> None:
    got, _ = _run_web(wheels, "kernel_cases.py")
    check_kernels(got, int64_maxima_are_right=True)


def test_elementwise_primitives_match_jax(wheels: tuple[pathlib.Path, pathlib.Path]) -> None:
    got, _ = _run_web(wheels, "elementwise_cases.py")
    check_matches_jax(_run("elementwise_cases.py", stand_in=False), got)


def test_eager_cases_match_jax(wheels: tuple[pathlib.Path, pathlib.Path]) -> None:
    got, _ = _run_web(wheels, "eager_cases.py")
    assert got == _run("eager_cases.py", stand_in=False)


def test_data_movement_matches_jax(wheels: tuple[pathlib.Path, pathlib.Path]) -> None:
    got, _ = _run_web(wheels, "movement_cases.py")
    expected = _run("movement_cases.py", stand_in=False)
    assert {case: results for case, results in got.items() if results != expected[case]} == {}


def test_dot_general_matches_jax(wheels: tuple[pathlib.Path, pathlib.Path]) -> None:
    got, _ = _run_web(wheels, "dot_cases.py")
    check_contractions_match_jax(_run("dot_cases.py", stand_in=False), got)


def test_reductions_match_jax(wheels: tuple[pathlib.Path, pathlib.Path]) -> None:
    got, _ = _run_web(wheels, "reduction_cases.py")
    check_contractions_match_jax(_run("reduction_cases.py", stand_in=False), got, REDUCTION_ERROR_FACTOR)
