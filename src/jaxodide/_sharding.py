"""Stand-ins for jaxlib's sharding classes, ported from `jaxlib/sharding.cc` of jax-v0.12.2.

JAX defines `Sharding`, `SingleDeviceSharding` and `NamedSharding` in Python and, with `util.use_cpp_class`, moves
their methods onto jaxlib's C++ classes, except the methods marked `use_cpp_method` (the constructors, and
`NamedSharding`'s `__eq__` and `__hash__`). These classes provide what the C++ does: they hold their attributes as
read-only properties, give a sharding its devices' default memory kind when none is given (so a sharding on the CPU
device has `memory_kind=device`, as with jaxlib), check a given memory kind, and give the device list
(`_internal_device_list`). `GSPMDSharding` is built on XLA's `HloSharding` and stays JAX's Python class.
"""
from __future__ import annotations

from typing import Any

from ._client import DeviceList, JaxRuntimeError

# The memory kinds a NamedSharding on an abstract mesh, which has no devices to ask, may name.
_VALID_MEMORY_KINDS = ("device", "pinned_host", "unpinned_host")


def check_and_canonicalize_memory_kind(memory_kind: str | None, device_list: DeviceList) -> str | None:
    """`CheckAndCanonicalizeMemoryKind`: the devices' default memory kind for None; else check that they have it."""
    if memory_kind is None:
        try:
            return device_list.default_memory_kind
        except Exception:  # noqa: BLE001  (as in jaxlib, devices that cannot tell give no memory kind)
            return None
    try:
        supported: tuple[str, ...] = device_list.memory_kinds
    except Exception:  # noqa: BLE001
        supported = ()
    if memory_kind in supported:
        return memory_kind
    addressable = device_list.addressable_device_list
    if len(addressable) == 0:
        return memory_kind  # devices of other processes: it cannot be checked here
    device_kind = addressable[0].device_kind
    raise ValueError(f"Could not find memory addressable by device {device_kind}. Device {device_kind} can address "
                     f"the following memory kinds: {', '.join(supported)}. Got memory kind: {memory_kind}")


class Sharding:
    """`_jax.Sharding`: the base class; JAX's `jax.sharding.Sharding` puts its methods here."""


class SingleDeviceSharding(Sharding):
    """`_jax.SingleDeviceSharding`."""

    def __init__(self, device: Any, memory_kind: str | None = None) -> None:
        self.__device = device
        self.__internal_device_list = DeviceList((device,))
        self.__memory_kind = check_and_canonicalize_memory_kind(memory_kind, self.__internal_device_list)

    @property
    def _device(self) -> Any:
        return self.__device

    @property
    def _memory_kind(self) -> str | None:
        return self.__memory_kind

    @property
    def _internal_device_list(self) -> DeviceList:
        return self.__internal_device_list


class NamedSharding(Sharding):
    """`_jax.NamedSharding`: a mesh and a partition spec, checked with JAX's own `check_pspec` as jaxlib does."""

    def __init__(self, mesh: Any, spec: Any, memory_kind: str | None = None,
                 _logical_device_ids: tuple[int, ...] | None = None) -> None:
        self.__mesh = mesh
        self.__spec = spec
        self.__logical_device_ids = _logical_device_ids
        self.__internal_device_list: DeviceList | None = mesh._internal_device_list  # None for an AbstractMesh
        if self.__internal_device_list is not None:
            memory_kind = check_and_canonicalize_memory_kind(memory_kind, self.__internal_device_list)
        elif memory_kind is not None and memory_kind not in _VALID_MEMORY_KINDS:
            raise ValueError(f"Got invalid memory kind: {memory_kind}. Valid memory kinds are: "
                             f"{', '.join(_VALID_MEMORY_KINDS)}")
        self.__memory_kind = memory_kind
        from jax._src.named_sharding import check_pspec  # noqa: PLC0415  (jax imports this module's classes)

        check_pspec(mesh, spec)

    @property
    def mesh(self) -> Any:
        return self.__mesh

    @property
    def spec(self) -> Any:
        return self.__spec

    @property
    def _memory_kind(self) -> str | None:
        return self.__memory_kind

    @property
    def _logical_device_ids(self) -> tuple[int, ...] | None:
        return self.__logical_device_ids

    @property
    def _internal_device_list(self) -> DeviceList:
        if self.__internal_device_list is None:
            raise JaxRuntimeError("INVALID_ARGUMENT: internal_device_list is not implemented for "
                                  "`jax.sharding.AbstractMesh`")
        return self.__internal_device_list

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NamedSharding):
            return False
        return self is other or (self.mesh == other.mesh and self.spec == other.spec
                                 and self._memory_kind == other._memory_kind
                                 and self._logical_device_ids == other._logical_device_ids)

    def __hash__(self) -> int:
        return hash((self.mesh, self.spec, self._memory_kind, self._logical_device_ids))


# jaxlib's module, where JAX finds these classes and which their `repr` and pickling name.
for _class in (Sharding, SingleDeviceSharding, NamedSharding):
    _class.__module__ = "jaxlib._jax"
del _class
