"""Stand-ins for jaxlib's sharding classes, ported from `jaxlib/sharding.cc` of jax-v0.12.2, and for XLA's.

JAX defines `Sharding`, `SingleDeviceSharding`, `NamedSharding` and `GSPMDSharding` in Python and, with
`util.use_cpp_class`, moves their methods onto jaxlib's C++ classes, except the methods marked `use_cpp_method` (the
constructors, and `NamedSharding`'s `__eq__` and `__hash__`). These classes provide what the C++ does: they hold their
attributes as read-only properties, give a sharding its devices' default memory kind when none is given (so a
sharding on the CPU device has `memory_kind=device`, as with jaxlib), check a given memory kind, and give the device
list (`_internal_device_list`).

`HloSharding` (XLA's description of how an array is split over devices) is limited to the shardings that need no
tiles: replicated, manual, unknown and unreduced. With one device these are all JAX makes, since JAX leaves out mesh
axes of size 1 before it tiles; the constructors of tiled shardings raise. `OpSharding` is XLA's protobuf message, of
which only the enums are here.
"""
from __future__ import annotations

import enum
from collections.abc import Sequence
from typing import Any, NoReturn

from ._client import DeviceList, JaxRuntimeError, needs_xla


class _NanobindEnum(enum.IntEnum):
    """An enum that prints as nanobind's do: `repr`, `str` and `format` all give `OpSharding_Type.MANUAL`."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}.{self.name}"

    __str__ = __repr__

    def __format__(self, format_spec: str) -> str:
        return format(repr(self), format_spec)


class OpSharding:
    """`xla_client.OpSharding`, XLA's protobuf message: only its enums; creating one raises."""

    class Type(_NanobindEnum):  # in jaxlib's order
        REPLICATED = 0
        MAXIMAL = 1
        MANUAL = 4
        UNREDUCED = 6
        TUPLE = 2
        OTHER = 3
        UNKNOWN = 5

    class ShardGroupType(_NanobindEnum):
        AS = 0
        LIKE = 1

    def __new__(cls, *args: Any, **kwargs: Any) -> NoReturn:
        needs_xla("jaxlib.xla_client.OpSharding")()


OpSharding.Type.__name__ = OpSharding.Type.__qualname__ = "OpSharding_Type"
OpSharding.ShardGroupType.__name__ = OpSharding.ShardGroupType.__qualname__ = "OpSharding_ShardGroupType"

# The kinds of sharding without tiles that HloSharding can be, and what its predicates answer for them.
_UNTILED = ("replicated", "manual", "unknown", "unreduced")


class HloSharding:
    """`xla_client.HloSharding`, for the shardings without tiles; what it answers follows jaxlib 0.12.2."""

    __slots__ = ("_kind", "_reduction_op")

    def __init__(self, kind: str) -> None:
        if kind not in _UNTILED:
            raise ValueError(f"jaxodide's HloSharding has no tiles; {kind!r} is not one of {_UNTILED}")
        self._kind = kind
        self._reduction_op = 0

    @staticmethod
    def replicate() -> HloSharding:
        return HloSharding("replicated")

    @staticmethod
    def manual() -> HloSharding:
        return HloSharding("manual")

    @staticmethod
    def unknown() -> HloSharding:
        return HloSharding("unknown")

    @staticmethod
    def unreduced() -> HloSharding:
        return HloSharding("unreduced")

    def is_replicated(self) -> bool:
        return self._kind == "replicated"

    def is_maximal(self) -> bool:
        return self._kind == "replicated"  # as in XLA: a replicated sharding counts as maximal

    def is_manual(self) -> bool:
        return self._kind == "manual"

    def is_unknown(self) -> bool:
        return self._kind == "unknown"

    def is_unreduced(self) -> bool:
        return self._kind == "unreduced"

    def is_tiled(self) -> bool:
        return False

    def is_tile_assignment_iota(self) -> bool:
        return False

    def replicate_on_last_tile_dim(self) -> bool:
        return False

    def num_devices(self) -> int:
        return 0

    def num_dimensions(self) -> int:
        return 1

    def subgroup_types(self) -> list[OpSharding.Type]:
        return []

    def tile_assignment_devices(self) -> list[int]:
        return []

    def tile_assignment_dimensions(self) -> list[int]:
        return [0]

    def tuple_elements(self) -> list[HloSharding]:
        return []

    def reduction_op(self) -> int:
        return self._reduction_op

    def set_reduction_op(self, op: int, /) -> None:
        self._reduction_op = op

    def v3_to_v2_sharding(self) -> HloSharding:
        return self

    @staticmethod
    def from_proto(op_sharding: OpSharding, /) -> NoReturn:
        needs_xla("jaxlib.xla_client.HloSharding.from_proto")()

    def to_string(self) -> str:
        return f"{{{self._kind}}}"

    def __repr__(self) -> str:
        return self.to_string()

    def __eq__(self, other: object) -> bool:
        return (isinstance(other, HloSharding) and self._kind == other._kind
                and self._reduction_op == other._reduction_op)

    def __hash__(self) -> int:
        return hash((self._kind, self._reduction_op))


# What needs tiles or XLA's protobuf messages and shapes. (`get_axis_sizes` aborts the process in jaxlib.)
for _name in ("iota_tile", "subgroup_with_device_ordering", "from_string", "tuple_sharding"):
    setattr(HloSharding, _name, staticmethod(needs_xla(f"jaxlib.xla_client.HloSharding.{_name}")))
for _name in ("tile", "to_proto", "get_axis_sizes"):
    setattr(HloSharding, _name, needs_xla(f"jaxlib.xla_client.HloSharding.{_name}"))
del _name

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


class GSPMDSharding(Sharding):
    """`_jax.GSPMDSharding`: devices and an HloSharding."""

    def __init__(self, devices: DeviceList | Sequence[Any], op_sharding: OpSharding | HloSharding,
                 memory_kind: str | None = None) -> None:
        self.__devices = devices if isinstance(devices, DeviceList) else DeviceList(tuple(devices))
        if isinstance(op_sharding, OpSharding):
            op_sharding = HloSharding.from_proto(op_sharding)
        self.__hlo_sharding = op_sharding.v3_to_v2_sharding()
        if len(self.__devices) == 0:
            raise ValueError("Devices given to GSPMDSharding must not be empty")  # a failed CHECK in jaxlib
        self.__memory_kind = check_and_canonicalize_memory_kind(memory_kind, self.__devices)

    @property
    def _devices(self) -> DeviceList:
        return self.__devices

    @property
    def _hlo_sharding(self) -> HloSharding:
        return self.__hlo_sharding

    @property
    def _memory_kind(self) -> str | None:
        return self.__memory_kind

    @property
    def _internal_device_list(self) -> DeviceList:
        return self.__devices


# jaxlib's modules, where JAX finds these classes and which their `repr` and pickling name.
for _class in (Sharding, SingleDeviceSharding, NamedSharding, GSPMDSharding):
    _class.__module__ = "jaxlib._jax"
for _class in (OpSharding, HloSharding, OpSharding.Type, OpSharding.ShardGroupType):
    _class.__module__ = "jaxlib._hlo"
del _class
