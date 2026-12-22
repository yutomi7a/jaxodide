"""Stand-in for jaxlib's ArrayImpl over a NumPy array, ported from `jaxlib/py_array.cc` of jax-v0.12.2 (ADR 0001).

JAX defines `ArrayImpl` in Python and, with `util.use_cpp_class`, moves its methods (printing, `sharding`,
`devices()`, indexing, `__array__` ...) onto jaxlib's C++ class, except those marked `use_cpp_method`. `ArrayImpl`
here is that class: it provides what the C++ does, holding the values of the array on jaxodide's one CPU device as a
read-only NumPy array (its buffer). The functions below are the jaxlib functions that make and copy arrays. What
`repr`, error messages and the copy semantics give follows jaxlib 0.12.2 on CPU: `np.asarray(x)` is a read-only view
of the buffer, and `_arrays`, `clone()` and `REUSE_INPUT` copies share it. One difference: `device_put` of a NumPy
array always copies it, where jaxlib takes a 64-byte aligned array's memory as the buffer (XLA's "immutable zero
copy", which assumes the caller does not change it) and copies any other, so that changing the input afterwards
changes jaxlib's array or not depending on where NumPy happened to allocate it.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, NoReturn, cast

import numpy as np

from . import _jax_internals
from ._client import JaxRuntimeError, NanobindEnum, needs_xla
from ._jaxlib import Array, Traceback
from ._sharding import SingleDeviceSharding


class ArrayCopySemantics(NanobindEnum):
    """`xla_client.ArrayCopySemantics`."""

    ALWAYS_COPY = 0
    REUSE_INPUT = 1
    DONATE_INPUT = 2


def _deleted(what: str) -> NoReturn:
    raise JaxRuntimeError(f"INVALID_ARGUMENT: {what}")


class Layout:
    """`xla_client.Layout` (XLA's): the order of the dimensions in memory, tiles and the size of sub-byte elements."""

    __slots__ = ("_element_size_in_bits", "_minor_to_major", "_tiling")

    def __init__(self, minor_to_major: Sequence[int], tiling: Sequence[Sequence[int]] = (),
                 element_size_in_bits: int = 0, /) -> None:
        self._minor_to_major = tuple(minor_to_major)
        self._tiling = [tuple(tile) for tile in tiling]
        self._element_size_in_bits = element_size_in_bits

    def minor_to_major(self) -> tuple[int, ...]:
        return self._minor_to_major

    def tiling(self) -> list[tuple[int, ...]]:
        return list(self._tiling)

    def element_size_in_bits(self) -> int:
        return self._element_size_in_bits

    def to_string(self) -> str:
        extras = "".join(f"T({','.join(map(str, tile))})" for tile in self._tiling)
        if self._element_size_in_bits:
            extras += f"E({self._element_size_in_bits})"
        return "{" + ",".join(map(str, self._minor_to_major)) + (f":{extras}" if extras else "") + "}"

    __str__ = to_string

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Layout) and self.to_string() == other.to_string()

    def __hash__(self) -> int:
        return hash(self.to_string())


class PjRtLayout:
    """`_jax.PjRtLayout`: the layout of an array's buffer; NumPy's buffers are row-major, without tiles."""

    __slots__ = ("_layout",)

    def __init__(self, layout: Layout) -> None:
        self._layout = layout

    def _xla_layout(self) -> Layout:
        return self._layout

    def __eq__(self, other: object) -> bool:
        return isinstance(other, PjRtLayout) and self._layout == other._layout

    def __hash__(self) -> int:
        return hash(self._layout)


# The dtypes whose elements XLA packs into fewer than 8 bits, with their size.
_SUB_BYTE_BITS = {"int2": 2, "uint2": 2, "int4": 4, "uint4": 4, "float4_e2m1fn": 4}


def _row_major(buffer: np.ndarray) -> PjRtLayout:
    minor_to_major = tuple(reversed(range(buffer.ndim)))
    return PjRtLayout(Layout(minor_to_major, (), _SUB_BYTE_BITS.get(buffer.dtype.name, 0)))


class ArrayImpl(Array):
    """`_jax.ArrayImpl`: the members that jaxlib's C++ gives the class; JAX adds the rest.

    No `__slots__`: as in jaxlib, JAX sets attributes of its own on arrays.
    """

    def __init__(self, aval: Any, sharding: Any, arrays: Sequence[ArrayImpl], committed: bool,
                 _skip_checks: bool = False) -> None:
        if not _skip_checks:
            # JAX's own check, which jaxlib calls too; JAX adds it to this class, so ty cannot know it.
            arrays = cast(Any, type(self))._check_and_rearrange(arrays, sharding, aval)
        (single,) = arrays  # one device, so one per-device array
        self._set(aval, sharding, single._live_buffer("Array has been deleted."), committed)

    def _set(self, aval: Any, sharding: Any, buffer: np.ndarray, committed: bool) -> None:
        self.__aval = aval
        self.__sharding = sharding
        self.__buffer: np.ndarray | None = buffer
        self.__committed = committed
        self.__traceback = Traceback.get_traceback()
        self._npy_value = None

    @classmethod
    def _over(cls, aval: Any, sharding: Any, buffer: np.ndarray, committed: bool) -> ArrayImpl:
        """A new array over `buffer`, which it shares."""
        array = cls.__new__(cls)
        array._set(aval, sharding, buffer, committed)
        return array

    def _live_buffer(self, message: str) -> np.ndarray:
        if self.__buffer is None:
            _deleted(message)
        return self.__buffer

    def _single_device(self, buffer: np.ndarray) -> ArrayImpl:
        """The array of one device over `buffer`, as jaxlib gives it for a shard: not committed."""
        device = self.__sharding._internal_device_list[0]
        return ArrayImpl._over(self.__aval, SingleDeviceSharding(device), buffer, False)

    @property
    def aval(self) -> Any:
        return self.__aval

    @property
    def _sharding(self) -> Any:
        return self.__sharding

    @property
    def _committed(self) -> bool:
        return self.__committed

    @property
    def traceback(self) -> Traceback:
        return self.__traceback

    @property
    def _arrays(self) -> list[ArrayImpl] | None:
        return None if self.__buffer is None else [self._single_device(self.__buffer)]

    def _fully_replicated_shard(self) -> ArrayImpl:
        return self._single_device(self._live_buffer("FullyReplicatedShard() called on deleted or donated buffer"))

    def _single_device_array_to_np_array_did_copy(self) -> tuple[np.ndarray, bool]:
        return self._live_buffer("FullyReplicatedShard() called on deleted or donated buffer"), False

    def _to_np_array_did_copy(self) -> tuple[np.ndarray, bool]:
        return self._live_buffer("Array has been deleted."), False

    def _copy_single_device_array_to_host_async(self) -> None:
        pass  # the values are on the host already

    def _rewrap_with_aval_and_sharding(self, aval: Any, sharding: Any) -> ArrayImpl:
        buffer = self._live_buffer("_rewrap_with_aval_and_sharding() called on deleted or donated buffer")
        return ArrayImpl._over(aval, sharding, buffer, True)  # committed, as in jaxlib

    def _replace_with(self, other: ArrayImpl) -> None:
        self.__buffer = other._live_buffer("Array has been deleted.")
        self._npy_value = None

    def clone(self) -> ArrayImpl:
        buffer = self._live_buffer("Clone() called on deleted or donated buffer")
        return ArrayImpl._over(self.__aval, self.__sharding, buffer, self.__committed)

    def delete(self) -> None:
        self.__buffer = None
        self._npy_value = None

    def is_deleted(self) -> bool:
        return self.__buffer is None

    def block_until_ready(self) -> ArrayImpl:
        self._live_buffer("BlockHostUntilReady() called on deleted or donated buffer")
        return self  # computing is synchronous

    def is_ready(self) -> bool:
        self._live_buffer("Array has been deleted.")
        return True

    def platform(self) -> str:
        self._live_buffer("platform() called on deleted or donated buffer")
        return "cpu"

    def on_device_size_in_bytes(self) -> int:
        return self._live_buffer("GetOnDeviceSizeInBytes() called on deleted or donated buffer").nbytes

    def unsafe_buffer_pointer(self) -> int:
        return self._live_buffer("UnsafeBufferPointer called on deleted or donated buffer").ctypes.data

    @property
    def __cuda_array_interface__(self) -> NoReturn:
        raise AttributeError("__cuda_array_interface__ is only defined for GPU buffers.")

    unsafe_raw_buffer = needs_xla("jaxlib._jax.ArrayImpl.unsafe_raw_buffer")

    @property
    def _pjrt_layout(self) -> PjRtLayout:
        return _row_major(self._live_buffer("Array has been deleted."))


ArrayImpl.__module__ = "jaxlib._jax"

# Python scalars become these dtypes, and without x64 the 64-bit dtypes become 32-bit ones, as in jaxlib's DevicePut.
_SCALAR_DTYPES = {bool: np.dtype(np.bool_), int: np.dtype(np.int64), float: np.dtype(np.float64),
                  complex: np.dtype(np.complex128)}
_NARROWED = {np.dtype(wide): np.dtype(narrow) for wide, narrow in (
    (np.int64, np.int32), (np.uint64, np.uint32), (np.float64, np.float32), (np.complex128, np.complex64))}


def _read_only_copy(value: Any, dtype: np.dtype) -> np.ndarray:
    buffer = np.array(value, dtype=dtype)
    buffer.flags.writeable = False
    return buffer


def _host_buffer(value: Any, enable_x64: bool | None) -> np.ndarray:
    """A read-only copy of a host value, in its own dtype narrowed as jaxlib's DevicePut narrows it."""
    if type(value) in _SCALAR_DTYPES:
        dtype = _SCALAR_DTYPES[type(value)]
    elif isinstance(value, (np.ndarray, np.generic)):
        dtype = value.dtype
    else:
        raise JaxRuntimeError("INVALID_ARGUMENT: Not supported: The C++ jax jit execution path, only accepts "
                              "DeviceArray, Numpy arrays scalars of supported types (see implementation), or Python "
                              f"scalars. Got type {type(value)}")
    if enable_x64 is None:
        enable_x64 = bool(_jax_internals.get("enable_x64").value)
    if not enable_x64:
        dtype = _NARROWED.get(dtype, dtype)
    return _read_only_copy(value, dtype)


def batched_device_put(aval: Any, sharding: Any, xs: Sequence[Any], devices: Sequence[Any], committed: bool = True,
                       force_copy: bool = False, host_buffer_semantics: Any = None, enable_x64: bool | None = None,
                       layout: Any = None) -> ArrayImpl:
    """`batched_device_put`: an array of `xs`, one value per device (here one). Host values are copied."""
    (value,) = xs
    if isinstance(value, ArrayImpl):
        buffer = value._live_buffer("Array has been deleted.")
        if force_copy:
            buffer = _read_only_copy(buffer, buffer.dtype)
    else:
        buffer = _host_buffer(value, enable_x64)
    return ArrayImpl._over(aval, sharding, buffer, committed)


def _copy(array: ArrayImpl, sharding: Any, semantics: ArrayCopySemantics, committed: bool) -> ArrayImpl:
    buffer = array._live_buffer("Array has been deleted.")
    if semantics == ArrayCopySemantics.ALWAYS_COPY:
        buffer = _read_only_copy(buffer, buffer.dtype)
    return ArrayImpl._over(array.aval, sharding, buffer, committed)


def batched_copy_array_to_devices_with_sharding(arrays: Sequence[ArrayImpl], dst_device_lists: Sequence[Any],
                                                shardings: Sequence[Any],
                                                array_copy_semantics: Sequence[ArrayCopySemantics]
                                                ) -> list[ArrayImpl]:
    """Each array on its sharding's devices: the array itself for REUSE_INPUT onto its own sharding, else a copy
    (ALWAYS_COPY) or a new array over the same buffer."""
    results = []
    for array, sharding, semantics in zip(arrays, shardings, array_copy_semantics, strict=True):
        if semantics == ArrayCopySemantics.REUSE_INPUT and sharding == array._sharding:
            results.append(array)
        else:
            results.append(_copy(array, sharding, semantics, array._committed))
    return results


def reorder_shards(x: ArrayImpl, dst_sharding: Any, array_copy_semantics: ArrayCopySemantics) -> ArrayImpl:
    return _copy(x, dst_sharding, array_copy_semantics, True)


def batched_block_until_ready(xs: Sequence[Any]) -> None:
    for value in xs:
        value.block_until_ready()


def batched_copy_to_host_async(arrays: Sequence[ArrayImpl]) -> None:
    pass  # the values are on the host already


def shard_args(shardings: Sequence[Any], layouts: Sequence[Any], copy_semantics: Sequence[Any], args: Sequence[Any],
               fallback: Callable[..., Sequence[Any]] | None = None) -> list[Any]:
    """`_jax.shard_args`. jaxlib puts NumPy arguments on the devices itself and passes the others to `fallback`; JAX's
    fallback (`pxla._batched_device_put_fallback`) puts NumPy arguments the same way, so all of them go to it."""
    if not len(shardings) == len(layouts) == len(copy_semantics) == len(args):
        raise ValueError("shard_args arguments must have the same length.")
    if fallback is None:
        raise NotImplementedError("jaxodide's shard_args needs JAX's fallback")
    return list(fallback(shardings, layouts, copy_semantics, args))


class ResultHandler:
    """`_jax.ResultHandler`: makes an array with a fixed aval, sharding and commitment from per-device arrays."""

    def __init__(self, aval: Any, sharding: Any, committed: bool,
                 wrappers: Sequence[Callable[[Any], Any]] = ()) -> None:
        self._aval, self._sharding, self._committed, self._wrappers = aval, sharding, committed, tuple(wrappers)

    def __call__(self, arg: ArrayImpl | Sequence[ArrayImpl], /) -> Any:
        if isinstance(arg, ArrayImpl):
            arrays = [arg]
        elif isinstance(arg, Sequence) and all(isinstance(item, ArrayImpl) for item in arg):
            arrays = list(arg)
        else:
            raise TypeError(f"Expected a single PyArray or a sequence of PyArrays, got {type(arg)}")
        (single,) = arrays  # one device
        result: Any = ArrayImpl._over(self._aval, self._sharding, single._live_buffer("Array has been deleted."),
                                      self._committed)
        for wrapper in self._wrappers:
            result = wrapper(result)
        return result

    def wrap(self, wrapper: Callable[[Any], Any]) -> ResultHandler:
        return ResultHandler(self._aval, self._sharding, self._committed, (*self._wrappers, wrapper))

    def pre_wrap(self, wrapper: Callable[[Any], Any]) -> ResultHandler:
        return ResultHandler(self._aval, self._sharding, self._committed, (wrapper, *self._wrappers))


ResultHandler.__module__ = "jaxlib._jax"


def array_result_handler(aval: Any, sharding: Any, committed: bool) -> ResultHandler:
    return ResultHandler(aval, sharding, committed)


def replacements() -> dict[tuple[str, str], Any]:
    """The jaxlib names this module stands in for."""
    result: dict[tuple[str, str], Any] = {}
    for module_name in ("jaxlib._jax", "jaxlib.xla_client"):
        for name in ("ArrayImpl", "ArrayCopySemantics", "ResultHandler", "array_result_handler", "batched_device_put",
                     "batched_copy_array_to_devices_with_sharding", "reorder_shards", "batched_block_until_ready",
                     "PjRtLayout", "Layout"):
            result[(module_name, name)] = globals()[name]
    result[("jaxlib._hlo", "Layout")] = Layout
    for name in ("shard_args", "batched_copy_to_host_async"):
        result[("jaxlib._jax", name)] = globals()[name]
    return result
