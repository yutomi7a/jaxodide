"""jaxodide: real JAX on a stand-in jaxlib, compared with real JAX on real jaxlib.

Each side runs in its own process, because the stand-in must be installed before anything imports `jax`. On CPython
the compiled parts come from the installed jaxlib (tests/cases/native_from_jaxlib.py), so these tests check the
Python side of jaxodide; tests/test_pyodide.py checks the WebAssembly build.
"""
import json
import pathlib
import subprocess
import sys

import numpy
import pytest

HERE = pathlib.Path(__file__).parent / "cases"
# The cases of tests/cases/device_cases.py and array_cases.py that give results with jaxlib and raise with jaxodide:
# lowering to StableHLO, and a primitive jaxodide does not lower to ONNX yet (device_put to host memory).
NEEDS_COMPUTING = ("lower",)
ARRAY_NEEDS_COMPUTING = ("memory_kind",)
ARRAY_ERROR = "jaxodide._lowering.LoweringError: jaxodide cannot lower the primitive device_put to ONNX yet"

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.skipif(jax.__version__ != "0.12.2", reason="jaxodide follows jax 0.12.2 only")

# Prepended to a script to run it on jaxodide instead of real jaxlib.
_INSTALL = f"""
import runpy, sys
sys.path.insert(0, {str(HERE)!r})
from native_from_jaxlib import native
import jaxodide
jaxodide.install(native)
assert type(sys.modules["jaxlib"]).__name__ == "StubModule"
"""


def _run(script: str, *, stand_in: bool) -> dict:
    code = (_INSTALL if stand_in else "import runpy\n") + f"runpy.run_path({str(HERE / script)!r})"
    process = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600, check=False)
    assert process.returncode == 0, process.stderr[-3000:]
    return json.loads(process.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def traced():
    return _run("trace_cases.py", stand_in=False), _run("trace_cases.py", stand_in=True)


@pytest.mark.parametrize("case", ["grad", "vmap_grad", "categorical", "split_uniform", "scan", "control_flow",
                                  "jit_kwargs", "static_argnums", "static_argnames",
                                  "x64", "python_scalars", "grad_reused", "floor_divide"])
def test_jaxpr_matches_jax(traced, case):
    expected, got = traced
    assert got[case] == expected[case]


@pytest.mark.parametrize("case", ["static_traced", "static_unhashable"])
def test_unhashable_static_argument_raises_like_jax(traced, case):
    # The same exception type; the message is jaxodide's own.
    for results in traced:
        assert results[case].startswith("ValueError: ")
        assert "hashable" in results[case]


@pytest.fixture(scope="module")
def device_answers():
    return _run("device_cases.py", stand_in=False), _run("device_cases.py", stand_in=True)


def test_devices_match_jax(device_answers):
    expected, got = device_answers
    assert got.keys() == expected.keys()
    for name in expected.keys() - set(NEEDS_COMPUTING):
        assert got[name] == expected[name], name
    assert expected["devices"] == "[CpuDevice(id=0)]"
    assert expected["single_device_sharding"] == "SingleDeviceSharding(device=CpuDevice(id=0), memory_kind=device)"


def test_lowering_raises(device_answers):
    expected, got = device_answers
    assert expected["lower"].startswith("'module @jit__lambda")
    assert got["lower"].startswith("builtins.NotImplementedError: Lowering to StableHLO is not available in jaxodide")
    assert got["device_put"] == expected["device_put"] == "Array(1., dtype=float32, weak_type=True)"


@pytest.fixture(scope="module")
def array_answers():
    return _run("array_cases.py", stand_in=False), _run("array_cases.py", stand_in=True)


def test_arrays_match_jax(array_answers):
    expected, got = array_answers
    assert got.keys() == expected.keys()
    for name in expected.keys() - set(ARRAY_NEEDS_COMPUTING):
        assert got[name] == expected[name], name
    assert expected["repr"] == "Array([0., 1., 2.], dtype=float32)"
    assert expected["sharding"] == "SingleDeviceSharding(device=CpuDevice(id=0), memory_kind=device)"


def test_device_put_copies_even_an_aligned_input():
    # jaxlib would take a 64-byte aligned input's memory as the array's buffer (see jaxodide/_array.py).
    from jaxodide import _array

    storage = numpy.ones(64, numpy.float32)
    offset = (-storage.ctypes.data % 64) // 4
    aligned = storage[offset:offset + 16]
    assert aligned.ctypes.data % 64 == 0
    buffer = _array._host_buffer(aligned, enable_x64=False)
    assert not numpy.shares_memory(buffer, aligned)
    assert not buffer.flags.writeable


def test_jitted_call_computes(array_answers):
    expected, got = array_answers
    assert got["jit_call"] == expected["jit_call"] == "Array([0., 2., 4.], dtype=float32)"


def test_arrays_that_need_more_primitives_raise(array_answers):
    _, got = array_answers
    assert [got[name] for name in ARRAY_NEEDS_COMPUTING] == [ARRAY_ERROR]


def test_more_than_one_cpu_device_raises():
    code = (_INSTALL + "import jax\njax.config.update('jax_num_cpu_devices', 2)\n"
            "try:\n    jax.devices()\nexcept RuntimeError as e:\n    print(e)")
    process = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "jaxodide presents one host CPU device; jax_num_cpu_devices=2 is not supported" in process.stdout


def test_tiled_hlo_shardings_raise():
    # Tiles need more than one device; the protobuf messages need XLA. jaxlib gives results for these.
    code = _INSTALL + """
import jax
from jax._src.lib import xla_client as xc
from jax._src.sharding_impls import GSPMDSharding
for make in (lambda: xc.HloSharding.iota_tile(dims=[2]), lambda: xc.OpSharding(),
             lambda: xc.HloSharding.replicate().to_proto(),
             lambda: GSPMDSharding(xc.DeviceList(()), xc.HloSharding.replicate())):
    try:
        print(make())
    except (NotImplementedError, ValueError) as error:
        print(type(error).__name__, error)
"""
    process = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert process.stdout.splitlines() == [
        "NotImplementedError jaxlib.xla_client.HloSharding.iota_tile is not available in jaxodide: it is part of "
        "jaxlib that needs XLA",
        "NotImplementedError jaxlib.xla_client.OpSharding is not available in jaxodide: it is part of jaxlib that "
        "needs XLA",
        "NotImplementedError jaxlib.xla_client.HloSharding.to_proto is not available in jaxodide: it is part of "
        "jaxlib that needs XLA",
        "ValueError Devices given to GSPMDSharding must not be empty",
    ]


class _Incomparable:
    def __hash__(self):
        return 0

    def __eq__(self, other):
        raise RuntimeError("no equality")


@pytest.mark.parametrize(("first", "second"), [
    (1, 1), (1, 2), (1, 1.0), (1, True), (0.0, -0.0), (numpy.nan, numpy.nan), ("a", "a"), ((1, 2), (1, 2)),
    ((1,), (1.0,)), (None, None), (numpy.float32(1), 1.0), (_Incomparable(), _Incomparable()),
], ids=str)
def test_static_arguments_compare_like_jaxlib(first, second):
    from jaxlib import _jax

    from jaxodide import _jaxlib

    def compare(parse_arguments, *, keyword):
        def signature(value):
            args, kwargs, names = ([2.0], [value], ("n",)) if keyword else ([2.0, value], [], ())
            return parse_arguments(args, kwargs, names, () if keyword else (1,), ("n",) if keyword else (),
                                   jax.tree_util.default_registry)[0]

        left, right = signature(first), signature(second)
        try:
            equal = left == right
        except ValueError:
            return "ValueError"
        if equal:
            assert hash(left) == hash(right)
        return equal

    for keyword in (False, True):
        assert compare(_jaxlib.parse_arguments, keyword=keyword) == compare(_jax.jax_jit.parse_arguments,
                                                                            keyword=keyword)


def test_install_after_jax_import_raises():
    code = "import jax, jaxodide\ntry:\n    jaxodide.install(object())\nexcept RuntimeError as e:\n    print(e)"
    process = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "must run before" in process.stdout


def test_native_without_canonicalize_raises():
    code = ("import types, jaxodide\ntry:\n    jaxodide.install(types.SimpleNamespace(pytree=1))\n"
            "except ImportError as e:\n    print(e)")
    process = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "lacks the submodules" in process.stdout




def test_jax_internals_fit_jax():
    from jaxodide import _jax_internals

    assert _jax_internals.problems() == []


def test_jax_internals_report_every_misfit(monkeypatch):
    from jaxodide import _jax_internals
    from jaxodide._jax_internals import Internal

    misfits = {
        "no_module": Internal("jax._src.no_such_module", "f", "function", "a test needs it"),
        "no_attribute": Internal("jax._src.named_sharding", "no_such_function", "function", "a test needs it"),
        "not_a_dict": Internal("jax._src.named_sharding", "check_pspec", "dict", "a test needs it"),
        "not_a_class": Internal("jax._src.named_sharding", "check_pspec", "class", "a test needs it"),
    }
    for name, internal in misfits.items():
        monkeypatch.setitem(_jax_internals.INTERNALS, name, internal)
    with pytest.raises(ImportError) as raised:
        _jax_internals.check("0.12.2")
    assert str(raised.value).splitlines() == [
        "jaxodide does not fit the internals of jax 0.12.2; these are missing or changed:",
        "- jax._src.no_such_module.f: module jax._src.no_such_module cannot be imported (No module named "
        "'jax._src.no_such_module') (used because a test needs it)",
        "- jax._src.named_sharding.no_such_function: missing (used because a test needs it)",
        "- jax._src.named_sharding.check_pspec: expected a dict, got StrongLRUCache (used because a test needs it)",
        "- jax._src.named_sharding.check_pspec: expected a class, got StrongLRUCache (used because a test needs it)",
    ]
    with pytest.raises(ImportError, match="no_such_function: missing"):
        _jax_internals.get("no_attribute")


def test_jax_internals_are_reached_in_one_place():
    package = pathlib.Path(__file__).parent.parent / "src" / "jaxodide"
    others = [path.name for path in package.glob("*.py")
              if path.name != "_jax_internals.py" and "jax._src" in path.read_text()]
    assert others == []


def test_install_raises_when_an_internal_does_not_fit():
    code = _INSTALL.replace("jaxodide.install(native)", """from jaxodide import _jax_internals
_jax_internals.INTERNALS["gone"] = _jax_internals.Internal("jax._src.core", "no_such_name", "class", "a test")
try:
    jaxodide.install(native)
except ImportError as error:
    print(error)
    raise SystemExit""")
    process = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "- jax._src.core.no_such_name: missing (used because a test)" in process.stdout


@pytest.mark.parametrize("flags", [[], ["-X", "no_debug_ranges"]])
def test_code_locations_are_jaxlib_s(flags):
    # JAX unpacks them as (line, column, end line, end column), with jax_explain_cache_misses for instance.
    process = subprocess.run([sys.executable, *flags, str(HERE / "traceback_cases.py")], capture_output=True,
                             text=True, timeout=600, check=False)
    assert process.returncode == 0, process.stderr[-3000:]
    assert json.loads(process.stdout.strip().splitlines()[-1]) == []
