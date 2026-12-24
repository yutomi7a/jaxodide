"""Move data with JAX's data movement primitives in every dtype, jitted and eager, and print the results as JSON (last
line of stdout).

Run with real JAX, or after `jaxodide.install()`: tests/test_compute.py compares the bytes, which must be equal (data
movement keeps the bits of -0.0 and NaN). The cases include empty arrays, start indices that XLA clamps (negative
and too large), negative and interior padding, gathers and scatters in each of JAX's modes, with batching
dimensions, repeated indices and indices of several dtypes, and sorts and top k with ties. Scatter-add is arithmetic,
but on values that 16-bit floats hold exactly.
"""
import json

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
from jax import lax

DTYPES_32 = ["float32", "bfloat16", "float16", "bool", "int8", "int16", "uint16", "int32", "uint32"]
DTYPES_64 = ["float64", "int64", "uint64"]


def dtype_of(name: str) -> np.dtype:
    return np.dtype(ml_dtypes.bfloat16) if name == "bfloat16" else np.dtype(name)


def values(name: str, shape: tuple[int, ...]) -> np.ndarray:
    """Distinct values, with -0.0 and NaN among the floats."""
    dtype = dtype_of(name)
    count = int(np.prod(shape))
    if dtype == np.bool_:
        return (np.arange(count) % 3 == 0).reshape(shape)
    result = (np.arange(count) + 1).astype(dtype)
    if dtype.kind in "fV" and count > 2:
        result[1], result[2] = -0.0, np.nan
    return result.reshape(shape)


def sort_values(name: str) -> np.ndarray:
    """12 values with ties: both zeros and NaNs of both signs among the floats, the extremes among the integers (for
    uint64, on both sides of 2**63)."""
    dtype = dtype_of(name)
    if dtype == np.bool_:
        return np.array([1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0], bool)
    if dtype.kind in "fV":
        return np.array([3, -0.0, np.nan, -np.inf, 0.0, -np.nan, 1, np.inf, -2, 3, 0.0, 1.5], np.float32).astype(dtype)
    info = np.iinfo(dtype)
    if info.min == 0:
        return np.array([3, 0, info.max, 1, info.max // 2 + 1, info.max // 2, 3, 2, 0, info.max, 7, 1], dtype)
    return np.array([3, 0, info.min, -1, info.max, 3, -2, 1, 0, info.min, 7, -1], dtype)


def encode(value: object) -> object:
    if isinstance(value, (list, tuple)):
        return [encode(item) for item in value]
    array = np.asarray(value)
    return [str(array.dtype), list(array.shape), array.tobytes().hex()]


def run(function, *args) -> dict:
    results = {}
    for mode, callable_ in (("jit", jax.jit(function)), ("eager", function)):
        try:
            results[mode] = encode(callable_(*args))
        except Exception as error:  # noqa: BLE001  (the error is the result)
            results[mode] = f"{type(error).__name__}: {str(error).splitlines()[0][:200]}"
    return results


def cases(dtype_names: list[str]) -> dict:
    results = {}
    for name in dtype_names:
        dtype = dtype_of(name)
        cube, empty, column = (jax.device_put(values(name, shape)) for shape in ((2, 3, 4), (0, 3), (3, 1)))
        vector, single = jax.device_put(values(name, (3,))), jax.device_put(values(name, (1, 3, 1)))
        pad_value = jax.device_put(np.array(values(name, (5,))[-1]))
        update = jax.device_put(values(name, (1, 2, 2))[::-1].copy())
        index = jax.device_put(np.int32(1))
        add = results.__setitem__
        if name != "bool":  # JAX rejects iota of bool
            add(f"iota {name}", run(lambda: lax.iota(dtype, 5)))
            add(f"broadcasted_iota {name}", run(lambda: lax.broadcasted_iota(dtype, (2, 3), 0)))
            add(f"broadcasted_iota 1 {name}", run(lambda: lax.broadcasted_iota(dtype, (2, 3), 1)))
        add(f"broadcast_in_dim {name}", run(lambda x: lax.broadcast_in_dim(x, (2, 3), (1,)), vector))
        add(f"broadcast_in_dim column {name}", run(lambda x: lax.broadcast_in_dim(x, (3, 4), (0, 1)), column))
        add(f"broadcast_in_dim scalar {name}", run(lambda x: lax.broadcast_in_dim(x, (2, 2), ()), pad_value))
        add(f"reshape {name}", run(lambda x: lax.reshape(x, (4, 6)), cube))
        add(f"reshape flat {name}", run(lambda x: lax.reshape(x, (24,)), cube))
        add(f"reshape empty {name}", run(lambda x: lax.reshape(x, (3, 0)), empty))
        add(f"squeeze {name}", run(lambda x: lax.squeeze(x, (0, 2)), single))
        add(f"transpose {name}", run(lambda x: lax.transpose(x, (2, 0, 1)), cube))
        add(f"transpose empty {name}", run(lambda x: lax.transpose(x, (1, 0)), empty))
        add(f"concatenate {name}", run(lambda x: lax.concatenate([x, x[::-1]], 1), cube))
        add(f"concatenate empty {name}", run(lambda x, y: lax.concatenate([x, y, x], 0), empty,
                                             jax.device_put(values(name, (2, 3)))))
        add(f"slice {name}", run(lambda x: lax.slice(x, (0, 1, 0), (2, 3, 4), (1, 1, 3)), cube))
        add(f"index {name}", run(lambda x: x[1, :, 2], cube))
        add(f"reversed index {name}", run(lambda x: x[:, ::-1], cube))
        add(f"rev {name}", run(lambda x: lax.rev(x, (0, 2)), cube))
        add(f"split {name}", run(lambda x: lax.split(x, (1, 0, 3), 2), cube))
        add(f"unstack {name}", run(lambda x: lax.unstack(x, 1), cube))
        add(f"unstack empty {name}", run(lambda x: lax.unstack(x, 1), empty))
        add(f"pad {name}", run(lambda x, v: lax.pad(x, v, [(1, 2, 0), (0, 0, 1), (-1, 1, 2)]), cube, pad_value))
        add(f"pad crop {name}", run(lambda x, v: lax.pad(x, v, [(-1, 0, 0), (-1, -1, 0), (0, -3, 0)]), cube,
                                    pad_value))
        add(f"pad empty {name}", run(lambda x, v: lax.pad(x, v, [(1, 1, 2), (0, 1, 1)]), empty, pad_value))
        for start in (1, -1, 5):
            add(f"dynamic_slice {start} {name}",
                run(lambda x, s=start: lax.dynamic_slice(x, (s, 0, 2), (1, 2, 2)), cube))
            add(f"dynamic_update_slice {start} {name}",
                run(lambda x, u, s=start: lax.dynamic_update_slice(x, u, (s, 1, s)), cube, update))
        add(f"dynamic_slice traced index {name}",
            run(lambda x, i: lax.dynamic_slice(x, (i, i, i), (1, 2, 3)), cube, index))
        add(f"dynamic_index {name}", run(lambda x, i: x[i], cube, index))
        rows = jax.device_put(np.array([1, 0, 5, -1, -3], np.int32))  # 5 and -3 are out of bounds
        add(f"gather rows {name}", run(lambda x, i: x[i], cube, rows))
        add(f"gather points {name}", run(lambda x, i, j: x[i, :, j], cube, rows, rows[::-1]))
        add(f"gather table {name}", run(lambda x, i, j: x[i[:, None], j[None, :]], cube[0], rows[:3], rows))
        for mode in ("clip", "fill", "promise_in_bounds"):
            add(f"gather {mode} {name}", run(lambda x, i, m=mode: x.at[:, :, i].get(mode=m), cube, rows))
        add(f"gather batched {name}",
            run(jax.vmap(lambda x, i: x[i]), cube, jax.device_put(np.array([[2, 0], [7, 1]], np.int32))))
        # Rows 1 and -1 are the same row: the last update wins (set), or both are added (add).
        updates = jax.device_put(values(name, (5, 3, 4))[::-1].copy())
        add(f"scatter set {name}", run(lambda x, i, u: x.at[i].set(u), cube, rows, updates))
        if name != "bool":  # JAX's scatter-add rejects bool
            add(f"scatter add {name}", run(lambda x, i, u: x.at[i].add(u), cube, rows, updates))
        # Along axis 2, rows 1 and -3 are the same index, with different updates.
        window_updates = jax.device_put(values(name, (2, 3, 5))[..., ::-1].copy())
        for mode in ("clip", "fill", "promise_in_bounds"):
            add(f"scatter {mode} {name}",
                run(lambda x, i, u, m=mode: x.at[:, :, i].set(u, mode=m), cube, rows, window_updates))
        add(f"scatter batched {name}", run(jax.vmap(lambda x, i, u: x.at[i].set(u)), cube,
                                           jax.device_put(np.array([[2, 0], [7, 1]], np.int32)), updates[:2, :2]))
        # Equal keys keep their order: -0.0 and +0.0, and NaNs of either sign, are equal.
        keys = jax.device_put(sort_values(name))
        add(f"sort {name}", run(lambda x: lax.sort(x), keys))
        add(f"sort unstable {name}", run(lambda x: lax.sort(x, is_stable=False), keys))
        add(f"sort dimension 0 {name}", run(lambda x: lax.sort(x.reshape(4, 3), dimension=0), keys))
        add(f"sort dimension 1 {name}", run(lambda x: lax.sort(x.reshape(4, 3), dimension=1), keys))
        add(f"sort pair {name}", run(lambda x: lax.sort((x, x[::-1]), num_keys=1), keys))
        add(f"sort two keys {name}", run(lambda x: lax.sort((x, x[::-1], jnp.arange(12)), num_keys=2), keys))
        add(f"argsort {name}", run(jnp.argsort, keys))
        add(f"sort empty {name}", run(lambda x: lax.sort(x, dimension=0), empty))
        add(f"sort empty rows {name}", run(lambda x: lax.sort(x, dimension=1), empty))
        # top_k orders floats in totalOrder: -0.0 below +0.0, -NaN lowest.
        add(f"top_k {name}", run(lambda x: lax.top_k(x, 5), keys))
        add(f"top_k all {name}", run(lambda x: lax.top_k(x, 12), keys))
        add(f"top_k unstable {name}", run(lambda x: lax.top_k(x, 12, is_stable=False), keys))
        add(f"top_k rows {name}", run(lambda x: lax.top_k(x.reshape(3, 4), 3), keys))
        add(f"top_k axis 0 {name}", run(lambda x: lax.top_k(x.reshape(4, 3), 2, axis=0), keys))
        add(f"top_k none {name}", run(lambda x: lax.top_k(x, 0), keys))
        add(f"top_k empty {name}", run(lambda x: lax.top_k(x, 2, axis=1), empty))
    return results


def gather_cases() -> dict:
    """Gathers whose structure does not depend on the dtype, on float32."""
    matrix = jax.device_put(values("float32", (3, 4)))
    numbers = lax.GatherDimensionNumbers
    results = {
        "gather no indices": run(lambda x: x[jnp.zeros((0,), np.int32)], matrix),
        "gather no index vector": run(lambda x: lax.gather(
            x, jnp.zeros((2, 0), np.int32), numbers(offset_dims=(1, 2), collapsed_slice_dims=(), start_index_map=()),
            (2, 3)), matrix),
        "gather scalar operand": run(lambda x: lax.gather(
            x, jnp.zeros((2, 0), np.int32), numbers(offset_dims=(), collapsed_slice_dims=(), start_index_map=()), ()),
            jax.device_put(np.float32(3.5))),
        "gather window": run(lambda x, i: lax.gather(
            x, i, numbers(offset_dims=(1,), collapsed_slice_dims=(0,), start_index_map=(0, 1)), (1, 3),
            mode=lax.GatherScatterMode.CLIP), matrix, jax.device_put(np.array([[0, 0], [2, 3], [-1, 1]], np.int32))),
    }
    for index_dtype in ("uint8", "int8", "int16", "uint16", "uint32"):
        index = jax.device_put(np.array([2, 0, 200], index_dtype) if index_dtype.startswith("u")
                               else np.array([2, -1, 100], index_dtype))
        results[f"gather {index_dtype} indices"] = run(lambda x, i: x[:, i], matrix, index)
        results[f"scatter {index_dtype} indices"] = run(lambda x, i: x.at[:, i].set(-1.0), matrix, index)
    scatter_numbers = lax.ScatterDimensionNumbers
    window = scatter_numbers(update_window_dims=(1,), inserted_window_dims=(), scatter_dims_to_operand_dims=(0,))
    vector = jax.device_put(np.zeros(5, np.float32))
    for mode in (lax.GatherScatterMode.FILL_OR_DROP, lax.GatherScatterMode.PROMISE_IN_BOUNDS,
                 lax.GatherScatterMode.CLIP):
        # Windows of 2 from 3, 4 (which does not fit), -1 and 7.
        results[f"scatter window {mode.name}"] = run(lambda x, i, m=mode: lax.scatter_add(
            x, i, jnp.array([[1.0, 2.0]] * 4), window, mode=m), vector,
            jax.device_put(np.array([[3], [4], [-1], [7]], np.int32)))
    results.update({
        "scatter no updates": run(lambda x: x.at[jnp.zeros((0,), np.int32)].set(1.0), matrix),
        "scatter scalar operand": run(lambda x: lax.scatter(
            x, jnp.zeros((2, 0), np.int32), jnp.array([1.0, 2.0], np.float32),
            scatter_numbers(update_window_dims=(), inserted_window_dims=(), scatter_dims_to_operand_dims=())),
            jax.device_put(np.float32(3.5))),
        # In order, 1e8 + 1 rounds to 1e8, and the sum is 0.
        "scatter add order": run(lambda x: x.at[jnp.zeros(3, np.int32)].add(jnp.array([1e8, 1.0, -1e8])),
                                 jax.device_put(np.zeros(2, np.float32))),
        "scatter set many repeats": run(lambda x: x.at[jnp.full(100_000, 1, np.int32)].set(
            jnp.arange(100_000, dtype=np.float32)), jax.device_put(np.zeros(3, np.float32))),
        # Long enough that an unstable sort would reorder the ties.
        "sort many ties": run(lambda x: lax.sort((x, jnp.arange(100_000)), num_keys=1),
                              jax.device_put(np.arange(100_000, dtype=np.float32) * 7 % 10)),
        "sort three keys": run(lambda x: lax.sort((x % 2, x % 3, x, -x), num_keys=3),
                               jax.device_put(np.arange(12, dtype=np.float32)[::-1].copy())),
        "sort batched": run(jax.vmap(lambda x, y: lax.sort((x, y), num_keys=1)), jax.device_put(
            sort_values("float32").reshape(3, 4)), jax.device_put(np.arange(12, dtype=np.int32).reshape(3, 4))),
        "top_k many ties": run(lambda x: lax.top_k(x, 50_000), jax.device_put(
            np.arange(100_000, dtype=np.float32) * 7 % 10)),
        "top_k NaN payloads": run(lambda x: lax.top_k(x, 7), jax.device_put(np.array(
            [0x7FC00000, 0x7FC00001, 0x7F800001, 0xFFC00000, 0xFFC00005, 0x7F800000, 0x7FC00001], np.uint32)
            .view(np.float32))),
        "top_k batched": run(jax.vmap(lambda x: lax.top_k(x, 2)), jax.device_put(sort_values("float32")
                                                                                  .reshape(3, 4))),
        "scatter add int32 wraps": run(lambda x: x.at[jnp.array([0, 0], np.int32)].add(
            jnp.array([2**31 - 1, 5], np.int32)), jax.device_put(np.array([2**31 - 1], np.int32))),
    })
    return results


def gather_x64_cases() -> dict:
    matrix = jax.device_put(values("float64", (3, 4)))
    numbers = lax.GatherDimensionNumbers(offset_dims=(), collapsed_slice_dims=(0, 1), start_index_map=(0, 1))
    huge = jax.device_put(np.array([[2**63 + 5, 1], [1, 2**64 - 1], [0, 3]], np.uint64))
    return {
        "x64 gather int64 indices": run(lambda x, i: x[i], matrix, jax.device_put(np.array([2, -1, 9], np.int64))),
        "x64 gather huge uint64 indices": run(lambda x, i: lax.gather(
            x, i, numbers, (1, 1), mode=lax.GatherScatterMode.CLIP), matrix, huge),
        "x64 scatter int64 indices": run(lambda x, i: x.at[i].add(1.5), matrix,
                                         jax.device_put(np.array([2, -1, 9], np.int64))),
        **{f"x64 scatter huge uint64 indices {mode.name}": run(lambda x, i, m=mode: lax.scatter(
            x, i, jnp.array([7.0, 8.0, 9.0]), lax.ScatterDimensionNumbers(
                update_window_dims=(), inserted_window_dims=(0, 1), scatter_dims_to_operand_dims=(0, 1)), mode=m),
            matrix, huge) for mode in (lax.GatherScatterMode.FILL_OR_DROP, lax.GatherScatterMode.CLIP)},
    }


results = cases(DTYPES_32)
results.update(gather_cases())
jax.config.update("jax_enable_x64", True)
results.update({f"x64 {name}": value for name, value in cases(DTYPES_64).items()})
results["x64 dynamic_slice int64 index"] = run(
    lambda x, i: lax.dynamic_slice(x, (i,), (2,)), jax.device_put(np.arange(5.0)), jax.device_put(np.int64(4)))
results.update(gather_x64_cases())
print(json.dumps(results))
