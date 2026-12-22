"""Ask JAX about concrete arrays that need no computing and print the answers as JSON (last line of stdout).

Run with real JAX, or after `jaxodide.install()`: the outputs must be identical, apart from the cases listed in
ARRAY_DIFFERENCES in tests/test_jaxodide.py (what needs XLA or computing).
"""
import json
import pickle

import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from jax._src.lib import xla_client as xc
from jaxlib import _jax


def put(value=None, *args, **kwargs):
    return jax.device_put(np.arange(3.0, dtype=np.float32) if value is None else value, *args, **kwargs)


def numpy_view():
    array = put()
    view = np.asarray(array)
    return view, view.dtype, view.flags.writeable, np.shares_memory(view, np.asarray(array))


def copies_its_input():
    # jaxlib aliases an input whose buffer is 64-byte aligned and copies any other; this source is 4 bytes past an
    # aligned address, so both copy it (jaxodide always does: tests/test_jaxodide.py).
    storage = np.ones(32, np.float32)
    offset = (-storage.ctypes.data % 64) // 4 + 1
    source = storage[offset:offset + 3]
    array = put(source)
    source[0] = 5
    return array


def deleted(method):
    array = put()
    array.delete()
    return getattr(array, method)()


def shared(first, second):
    return first.unsafe_buffer_pointer() == second.unsafe_buffer_pointer()


def copied(semantics):
    source = put()
    (result,) = xc.batched_copy_array_to_devices_with_sharding(
        [source], [source.sharding._internal_device_list], [source.sharding], [semantics])
    return result, result is source, shared(result, source), result.committed, source.is_deleted()


def shards():
    array = put()
    return [(shard.sharding, shard.committed, shard is array, shared(shard, array)) for shard in array._arrays]


def replicated_shard():
    array = put()
    shard = array._fully_replicated_shard()
    return shard, shard.sharding, shard.committed, shared(shard, array)


def clone():
    array = put(np.ones(2), jax.devices()[0])
    copy = array.clone()
    return copy, copy is array, shared(copy, array), copy.committed


def rewrap():
    array = put()
    weak_aval = jax.core.ShapedArray((3,), np.float32, weak_type=True)
    result = array._rewrap_with_aval_and_sharding(weak_aval, array.sharding)
    return result, result.committed, shared(result, array)


def result_handler():
    array = put()
    handler = xc.array_result_handler(array.aval, array.sharding, committed=True)
    wrapped = handler.wrap(lambda result: ("after", result)).pre_wrap(lambda result: ("before", result))
    return handler(array), handler([array]).committed, shared(handler(array), array), wrapped(array)


def result_handler_error():
    array = put()
    return xc.array_result_handler(array.aval, array.sharding, committed=True)(3)


def device_put_raw(value, aval=None, **kwargs):
    array = put()
    return xc.batched_device_put(aval or array.aval, array.sharding, [value], [jax.devices()[0]], **kwargs)


def device_put_dtypes():
    # NumPy's default integer is int32 in Pyodide (32-bit), so the dtype is given.
    values = (np.arange(3.0), np.arange(3, dtype=np.int64), np.uint64(3), 2, 2.5, True, 1j, np.float16(1))
    narrowed = [device_put_raw(value)._value.dtype for value in values]
    wide = [device_put_raw(value, enable_x64=True)._value.dtype for value in values]
    with jax.enable_x64(True):
        in_context = [device_put_raw(value)._value.dtype for value in values]
    return narrowed, wide, in_context


def x64():
    with jax.enable_x64(True):
        array = put(np.arange(3.0))
        return array, array.dtype


def lifetime():
    array = put()
    before = array.is_deleted()
    array.delete()
    try:
        repr(array)
        after = "repr worked"
    except Exception as error:  # noqa: BLE001
        after = f"{type(error).__name__}: {error}"
    return before, array.is_deleted(), after, array._arrays, array._npy_value


CASES = {
    "repr": lambda: put(), "str": lambda: str(put()), "scalar": lambda: put(2.5), "int32": lambda: put(np.int32(7)),
    "bool": lambda: put(np.array([True, False])), "float64_input": lambda: put(np.arange(3.0)),
    "python_float": lambda: put(1.0), "python_int": lambda: put(3), "python_complex": lambda: put(1 - 2j),
    "empty": lambda: put(np.zeros((0, 2), np.float32)),
    "matrix": lambda: put(np.arange(6, dtype=np.int32).reshape(2, 3)),
    "special_floats": lambda: put(np.array([-0.0, np.inf, -np.inf, np.nan, 1e-45], np.float32)),
    "int_extremes": lambda: put(np.array([np.iinfo(np.int32).min, np.iinfo(np.int32).max], np.int32)),
    "uint8": lambda: put(np.array([0, 255], np.uint8)), "bfloat16": lambda: put(np.ones(2, jnp.bfloat16)),
    "float16": lambda: put(np.array([0.5, 65504], np.float16)), "x64": x64,
    "large": lambda: put(np.arange(2000, dtype=np.float32)),
    "attributes": lambda: (put().shape, put().dtype, put().ndim, put().size, put().weak_type, put(1.0).weak_type,
                           put().committed, put(1.0, jax.devices()[0]).committed, put().nbytes, put().itemsize),
    "sharding": lambda: put().sharding, "devices": lambda: put().devices(), "device": lambda: put().device,
    "types": lambda: (isinstance(put(), jax.Array), type(put()).__name__, type(put()).__module__,
                      isinstance(put(), _jax.ArrayImpl)),
    "numpy_view": numpy_view, "copies_its_input": copies_its_input, "tolist": lambda: put().tolist(),
    "float": lambda: float(put(2.5)), "int": lambda: int(put(np.int32(7))), "complex": lambda: complex(put(1j)),
    "bool_of_scalar": lambda: bool(put(np.float32(0))), "bool_of_vector": lambda: bool(put()),
    "index": lambda: [0, 1, 2][put(np.int32(1))], "len": lambda: len(put()), "len_of_scalar": lambda: len(put(2.5)),
    "iterate_scalar": lambda: list(put(2.5)), "format": lambda: f"{put(2.5):.3f}", "format_vector": lambda: f"{put()}",
    "tobytes": lambda: put().tobytes(), "array_protocol": lambda: np.array(put(), dtype=np.float64),
    "block_until_ready": lambda: put().block_until_ready(), "is_ready": lambda: put().is_ready(),
    "platform": lambda: put().platform(), "on_device_size": lambda: put().on_device_size_in_bytes(),
    "traceback": lambda: type(put().traceback).__name__,
    "cuda_array_interface": lambda: put().__cuda_array_interface__,
    "lifetime": lifetime,
    **{f"deleted_{method}": (lambda method=method: deleted(method)) for method in (
        "block_until_ready", "is_ready", "platform", "on_device_size_in_bytes", "unsafe_buffer_pointer", "clone",
        "_single_device_array_to_np_array_did_copy", "_to_np_array_did_copy", "_fully_replicated_shard")},
    "addressable_shards": lambda: [(shard.device, shard.index, shard.data) for shard in put().addressable_shards],
    "addressable_data": lambda: put().addressable_data(0), "global_shards": lambda: len(put().global_shards),
    "shards": shards, "replicated_shard": replicated_shard, "clone": clone, "rewrap": rewrap,
    **{f"copy_{name}": (lambda name=name: copied(getattr(xc.ArrayCopySemantics, name)))
       for name in ("ALWAYS_COPY", "REUSE_INPUT", "DONATE_INPUT")},
    "copy_semantics": lambda: ({name: int(member) for name, member in xc.ArrayCopySemantics.__members__.items()},
                               repr(xc.ArrayCopySemantics.REUSE_INPUT)),
    "reorder_shards": lambda: (lambda array: (lambda result: (result, result is array, result.committed))(
        xc.reorder_shards(array, array.sharding, xc.ArrayCopySemantics.REUSE_INPUT)))(put()),
    "batched_block": lambda: xc.batched_block_until_ready([put(), put()]),
    "block_until_ready_api": lambda: jax.block_until_ready((put(), [put(1.0)])),
    "copy_to_host_async": lambda: put().copy_to_host_async(),
    "result_handler": result_handler, "result_handler_error": result_handler_error,
    "device_put_list": lambda: device_put_raw([1.0, 2.0, 3.0]), "device_put_string": lambda: device_put_raw("abc"),
    "device_put_converts": lambda: device_put_raw(np.arange(3)), "device_put_dtypes": device_put_dtypes,
    "device_put_force_copy": lambda: (lambda array: shared(device_put_raw(array, force_copy=True), array))(put()),
    "device_put_scalar": lambda: device_put_raw(2.5, jax.core.ShapedArray((), np.float32, weak_type=True)),
    "device_put_array": lambda: (lambda array: shared(device_put_raw(array), array))(put()),
    "device_put_again": lambda: (lambda array: jax.device_put(array) is array)(put()),
    "device_put_no_alias": lambda: (lambda array: (lambda copy: (copy is array, shared(copy, array)))(
        jax.device_put(array, may_alias=False)))(put()),
    "device_put_donate": lambda: (lambda array: (lambda result: (result, array.is_deleted()))(
        jax.device_put(array, donate=True)))(put()),
    "device_put_to_device": lambda: put(put(), jax.devices()[0]).committed,
    "device_put_tree": lambda: jax.device_put({"a": np.ones(2), "b": (1.0, np.int32(2))}),
    "device_get": lambda: jax.device_get(put()),
    "device_get_tree": lambda: jax.device_get({"a": put(), "b": [put(2.5)]}),
    "pickle": lambda: pickle.loads(pickle.dumps(put())),
    "memory_kind": lambda: put(np.ones(2), jax.memory.Space.Host if hasattr(jax, "memory") else None).sharding,
    "jit_call": lambda: jax.jit(lambda value: value * 2)(put()),
    "format_layout": lambda: put().format,
    "layouts": lambda: [(put(value).format.layout, put(value)._pjrt_layout._xla_layout().to_string()) for value in (
        np.float32(1), np.zeros((2, 3, 4), np.int8), np.zeros((2, 0)), np.zeros(4, jnp.int4), np.zeros(2, jnp.uint2))],
    "layout_class": lambda: (xc.Layout([1, 0]).to_string(), xc.Layout([1, 0], [(8, 128)], 4).to_string(),
                             xc.Layout([1, 0]) == put(np.zeros((2, 2)))._pjrt_layout._xla_layout()),
    "deleted_format": lambda: (lambda array: (array.delete(), array.format)[1])(put()),
}
results = {}
for name, case in CASES.items():
    try:
        results[name] = repr(case())
    except Exception as error:  # noqa: BLE001  (the error itself is the result to compare)
        results[name] = f"{type(error).__module__}.{type(error).__name__}: {error}"
print(json.dumps(results))
