"""Ask JAX about its devices and print the answers as JSON (last line of stdout).

Run with real JAX on a CPU, or after `jaxodide.install()`: the two outputs must be identical, since jaxodide presents
one host CPU device as jaxlib's CPU client does; only "lower" differs, since jaxodide cannot lower to StableHLO. Arrays
(`x.devices()`, `x.sharding`) need computing, which is not implemented yet.
"""
import json
import pickle

import jax
import jax.extend
from jaxlib import _jax


def first_device():
    return jax.devices()[0]


def memories():
    device = first_device()
    return [(repr(memory), str(memory), memory.kind, memory.platform, memory.process_index,
             memory.addressable_by_devices()) for memory in device.addressable_memories()]


def device_list():
    device_list = _jax.DeviceList((first_device(),))
    return (device_list, len(device_list), list(device_list), device_list[0:1], device_list[-1],
            device_list.device_kind, device_list.is_fully_addressable, device_list.addressable_device_list,
            device_list.default_memory_kind, device_list.memory_kinds, device_list.process_indices,
            device_list == _jax.DeviceList((first_device(),)),
            hash(device_list) == hash(_jax.DeviceList((first_device(),))), device_list == (first_device(),))


def lower():
    """StableHLO text with jaxlib; jaxodide cannot lower to StableHLO and must raise."""
    return jax.jit(lambda value: value + 1).lower(1.0).as_text()[:40]


def mesh():
    return jax.make_mesh((1,), ("x",))


CASES = {
    "devices": lambda: jax.devices(),
    "devices_cpu": lambda: jax.devices("cpu"),
    "local_devices": lambda: jax.local_devices(),
    "counts": lambda: (jax.device_count(), jax.local_device_count(), jax.process_index(), jax.process_count()),
    "default_backend": lambda: jax.default_backend(),
    "device_str": lambda: str(first_device()),
    "device_attributes": lambda: tuple(getattr(first_device(), name) for name in (
        "id", "platform", "device_kind", "process_index", "host_id", "task_id", "local_hardware_id")),
    "same_device": lambda: (jax.devices()[0] is jax.devices("cpu")[0],
                            first_device().client is jax.extend.backend.get_backend()),
    "default_memory": lambda: (first_device().default_memory(),
                               first_device().memory("device") is first_device().default_memory()),
    "memories": memories,
    "memory_unknown_kind": lambda: first_device().memory("bogus"),
    "memory_stats": lambda: (first_device().memory_stats(), first_device().live_buffers()),
    "pickle_device": lambda: pickle.dumps(first_device()),
    "backend": lambda: tuple(getattr(jax.extend.backend.get_backend(), name) for name in (
        "platform", "platform_version", "runtime_type", "is_c_api")),
    "backend_methods": lambda: tuple(getattr(jax.extend.backend.get_backend(), name)() for name in (
        "devices", "local_devices", "device_count", "local_device_count", "process_index", "host_id", "task_id",
        "live_arrays", "live_executables")),
    "device_list": device_list,
    "device_list_from_list": lambda: _jax.DeviceList([first_device()]),
    "device_list_empty": lambda: (_jax.DeviceList(()), len(_jax.DeviceList(()))),
    "device_list_of_none": lambda: _jax.DeviceList((None,)),
    "unknown_platform": lambda: jax.devices("gpu"),
    "mesh": mesh,
    "default_device": lambda: jax.config.jax_default_device,
    "lower": lower,
}
results = {}
for name, case in CASES.items():
    try:
        results[name] = repr(case())
    except Exception as error:  # noqa: BLE001  (the error itself is the result to compare)
        results[name] = f"{type(error).__module__}.{type(error).__name__}: {error}"
print(json.dumps(results))
