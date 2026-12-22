"""Stand-ins for jaxlib's XLA client: one host CPU device, as JAX has on a CPU (ADR 0001, decision 1).

`jax.devices()`, `jax.default_backend()`, a device's memories and the device lists of shardings give what they give
with jaxlib's CPU client. What only a real XLA client can do (compiling, serializing executables, layouts) raises.
The names, the values and the text of `repr` and `str` follow jaxlib 0.12.2's CPU client.
"""
from __future__ import annotations

import enum
from collections.abc import Callable, Iterator
from typing import Any, NoReturn, overload


class JaxRuntimeError(RuntimeError):
    """`_jax.JaxRuntimeError`, which JAX also exports as `jax.errors.JaxRuntimeError`: an error status from XLA."""


JaxRuntimeError.__module__ = "jax.errors"


def needs_xla(name: str) -> Callable[..., NoReturn]:
    """A stand-in for the jaxlib function or method `name` that raises: it needs XLA."""

    def raise_needs_xla(*args: Any, **kwargs: Any) -> NoReturn:
        raise NotImplementedError(f"{name} is not available in jaxodide: it is part of jaxlib that needs XLA")

    raise_needs_xla.__qualname__ = raise_needs_xla.__name__ = name.rpartition(".")[2]
    return raise_needs_xla


class NanobindEnum(enum.IntEnum):
    """An enum that prints as jaxlib's (nanobind's) do: `repr`, `str` and `format` all give `OpSharding_Type.MANUAL`."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}.{self.name}"

    __str__ = __repr__

    def __format__(self, format_spec: str) -> str:
        return format(repr(self), format_spec)


class MlirContext:
    """`jaxlib.mlir.ir.Context`, which JAX subclasses at import: creating one raises, since there is no MLIR.

    Lowering to StableHLO starts by creating a context, so `jit(...).lower` and every computation that goes through
    XLA stop here with one clear error.
    """

    def __new__(cls, *args: Any, **kwargs: Any) -> NoReturn:
        raise NotImplementedError("Lowering to StableHLO is not available in jaxodide: it needs jaxlib's MLIR, which "
                                  "is part of XLA")


# The memory spaces of jaxlib's CPU device: (kind, the class name in `str`, the prefix of `repr`).
_MEMORY_SPACES = (("device", "CpuDeviceMemory", "CPU_DEVICE"), ("pinned_host", "PinnedHostMemory", "PINNED_HOST"),
                  ("unpinned_host", "UnpinnedHostMemorySpace", "UNPINNED_HOST"), ("swap", "SwapMemorySpace", "SWAP"))


class Memory:
    """`_jax.Memory`: a memory space that a device can address."""

    __slots__ = ("_device", "_id", "_kind", "_name")

    def __init__(self, device: Device, memory_id: int, kind: str, name: str) -> None:
        self._device, self._id, self._kind, self._name = device, memory_id, kind, name

    @property
    def kind(self) -> str:
        return self._kind

    @property
    def platform(self) -> str:
        return self._device.platform

    @property
    def process_index(self) -> int:
        return self._device.process_index

    def addressable_by_devices(self) -> list[Device]:
        return [self._device]

    def __str__(self) -> str:
        return f"{self._name}(id={self._id}, process_index={self.process_index}, client={self.platform})"

    def __repr__(self) -> str:
        prefix = next(prefix for kind, _, prefix in _MEMORY_SPACES if kind == self._kind)
        return f"{prefix}_{self._id}"


class Device:
    """`_jax.Device`: the one host CPU device of the client. Devices compare by identity, as in jaxlib."""

    __slots__ = ("__weakref__", "_client", "_memories")

    def __init__(self, client: Client) -> None:
        self._client = client
        self._memories = tuple(Memory(self, memory_id, kind, name)
                               for memory_id, (kind, name, _) in enumerate(_MEMORY_SPACES))

    id = 0
    platform = "cpu"
    device_kind = "cpu"
    process_index = 0
    host_id = 0
    task_id = 0
    local_hardware_id = 0

    @property
    def client(self) -> Client:
        return self._client

    def default_memory(self) -> Memory:
        return self._memories[0]

    def addressable_memories(self) -> list[Memory]:
        return list(self._memories)

    def memory(self, kind: str) -> Memory:
        for memory in self._memories:
            if memory.kind == kind:
                return memory
        kinds = ", ".join(memory.kind for memory in self._memories)
        raise JaxRuntimeError(f"INVALID_ARGUMENT: Could not find memory addressable by device cpu. Device cpu can "
                              f"address the following memory kinds: {kinds}. Got memory kind: {kind}")

    def memory_stats(self) -> None:
        return None

    def live_buffers(self) -> list[Any]:
        return []

    def __reduce__(self) -> NoReturn:
        raise TypeError("cannot pickle 'jaxlib._jax.Device' object")

    def __str__(self) -> str:
        return f"{self.platform}:{self.id}"

    def __repr__(self) -> str:
        return f"CpuDevice(id={self.id})"


class DeviceList:
    """`_jax.DeviceList`: the immutable tuple of devices that a sharding is placed on.

    As in jaxlib, any tuple is accepted (JAX's empty mesh holds `(None,)`); the properties need devices.
    """

    __slots__ = ("_devices",)

    def __init__(self, devices: tuple[Device, ...], /) -> None:
        if not isinstance(devices, tuple):
            raise TypeError("__init__(): incompatible function arguments. The following argument types are "
                            "supported:\n    1. __init__(self, arg: tuple[jaxlib._jax.Device, ...], /) -> None\n\n"
                            f"Invoked with types: jaxlib._jax.DeviceList, {type(devices).__name__}")
        self._devices = devices

    def __len__(self) -> int:
        return len(self._devices)

    @overload
    def __getitem__(self, index: int) -> Device: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[Device, ...]: ...

    def __getitem__(self, index: int | slice) -> Device | tuple[Device, ...]:
        return self._devices[index]

    def __iter__(self) -> Iterator[Device]:
        return iter(self._devices)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, DeviceList) and self._devices == other._devices

    def __hash__(self) -> int:
        return hash(self._devices)

    def __repr__(self) -> str:
        return repr(self._devices)

    @property
    def device_kind(self) -> str:
        if not all(isinstance(device, Device) for device in self._devices):
            raise ValueError("INVALID_ARGUMENT: DeviceList contains non-IFRT devices")
        return self._devices[0].device_kind

    @property
    def is_fully_addressable(self) -> bool:
        return all(device.process_index == 0 for device in self._devices)  # jaxodide runs in one process

    @property
    def addressable_device_list(self) -> DeviceList:
        return DeviceList(tuple(device for device in self._devices if device.process_index == 0))

    @property
    def default_memory_kind(self) -> str:
        return self._devices[0].default_memory().kind

    @property
    def memory_kinds(self) -> tuple[str, ...]:
        return tuple(memory.kind for memory in self._devices[0].addressable_memories())

    @property
    def process_indices(self) -> set[int]:
        return {device.process_index for device in self._devices}


class Client:
    """`_jax.Client` for the CPU platform, with one device."""

    __slots__ = ("__weakref__", "_device")

    def __init__(self) -> None:
        self._device = Device(self)

    platform = "cpu"
    _raw_platform = "cpu"
    platform_version = "cpu"
    runtime_type = "pjrt_ifrt"
    is_c_api = False

    def devices(self) -> list[Device]:
        return [self._device]

    def local_devices(self) -> list[Device]:
        return [self._device]

    def _get_all_devices(self) -> list[Device]:
        return [self._device]

    def device_count(self) -> int:
        return 1

    def local_device_count(self) -> int:
        return 1

    def process_index(self) -> int:
        return 0

    def host_id(self) -> int:
        return 0

    def task_id(self) -> int:
        return 0

    def live_arrays(self) -> list[Any]:
        return []

    def live_buffers(self) -> list[Any]:
        return []

    def live_executables(self) -> list[Any]:
        return []


# The client's methods that need XLA.
for _name in ("compile", "compile_and_load", "compile_and_load_ifrt_program", "compile_ifrt_program",
              "compile_to_relocatable", "link_relocatables", "deserialize_executable", "serialize_executable",
              "get_default_layout", "create_hlo_output_callback", "make_python_callback_from_host_send_and_recv",
              "heap_profile", "defragment", "dma_map", "dma_unmap", "unsafe_client_pointer",
              "device_from_local_hardware_id"):
    setattr(Client, _name, needs_xla(f"Client.{_name}"))
del _name


# jaxlib's module, where JAX finds these classes and which their `repr` and pickling name.
for _class in (Memory, Device, DeviceList, Client):
    _class.__module__ = "jaxlib._jax"
del _class


def make_cpu_client(*, num_devices: int | None = None, **options: Any) -> Client:
    """`xla_client.make_cpu_client`: the client with jaxodide's one host CPU device.

    JAX passes `num_devices` from `jax_num_cpu_devices`; more than one device is not supported. The other options
    (asynchronous dispatch, distributed and collectives settings) have no effect with one device in one process.
    """
    if num_devices not in (None, 1):
        raise NotImplementedError(f"jaxodide presents one host CPU device; jax_num_cpu_devices={num_devices} is not "
                                  "supported")
    return Client()
