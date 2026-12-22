"""Ask JAX about its devices and print the answers as JSON (last line of stdout).

Run with real JAX on a CPU, or after `jaxodide.install()`: the two outputs must be identical, since jaxodide presents
one host CPU device as jaxlib's CPU client does. Only "lower" and "device_put" differ (`NEEDS_COMPUTING` in
tests/test_jaxodide.py): jaxodide cannot lower to StableHLO and does not compute yet, so they raise. Arrays
(`x.devices()`, `x.sharding`) need computing too.
"""
import json
import pickle

import jax
import jax.extend
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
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


def single_device_sharding(**kwargs):
    return jax.sharding.make_single_device_sharding(first_device(), **kwargs)


def named_sharding(**kwargs):
    return NamedSharding(mesh(), P("x"), **kwargs)


def sharding_properties(sharding):
    return (sharding.memory_kind, sharding.device_set, sharding.num_devices, sharding.is_fully_addressable,
            sharding.is_fully_replicated, sharding.addressable_devices, sharding._internal_device_list,
            sharding.with_memory_kind("pinned_host"), sharding._to_xla_hlo_sharding(2),
            sharding.devices_indices_map((4, 2)), sharding.addressable_devices_indices_map((4, 2)),
            sharding.shard_shape((4, 2)), sharding.shard_shape(()))


def hlo_shardings():
    from jax._src.lib import xla_client as xc

    answers = {}
    for kind in ("replicate", "manual", "unknown", "unreduced"):
        hlo_sharding = getattr(xc.HloSharding, kind)()
        answers[kind] = (hlo_sharding, [getattr(hlo_sharding, name)() for name in (
            "is_manual", "is_maximal", "is_replicated", "is_tile_assignment_iota", "is_tiled", "is_unknown",
            "is_unreduced", "num_devices", "num_dimensions", "reduction_op", "replicate_on_last_tile_dim",
            "subgroup_types", "tile_assignment_devices", "tile_assignment_dimensions", "to_string",
            "tuple_elements")], hlo_sharding.v3_to_v2_sharding() == hlo_sharding,
                         hlo_sharding == xc.HloSharding.replicate(),
                         hash(hlo_sharding) == hash(getattr(xc.HloSharding, kind)()))
    reduced = xc.HloSharding.replicate()
    reduced.set_reduction_op(1)
    answers["reduced"] = (reduced, reduced.reduction_op(), reduced == xc.HloSharding.replicate())
    answers["types"] = ({name: member.value for name, member in xc.OpSharding.Type.__members__.items()},
                        {name: member.value for name, member in xc.OpSharding.ShardGroupType.__members__.items()},
                        repr(xc.OpSharding.Type.MANUAL), str(xc.OpSharding.Type.MANUAL),
                        f"{xc.OpSharding.ShardGroupType.AS}", xc.OpSharding.Type(4), str(xc.HloSharding))
    return answers


def gspmd_sharding():
    from jax._src.sharding_impls import GSPMDSharding

    sharding = GSPMDSharding.get_replicated((first_device(),))
    return (sharding, sharding.memory_kind, sharding._internal_device_list, sharding.is_fully_replicated,
            sharding.devices_indices_map((4, 2)), sharding == GSPMDSharding.get_replicated((first_device(),)),
            sharding.is_equivalent_to(single_device_sharding(), 2))


def sharding_equality():
    return (single_device_sharding() == single_device_sharding(),
            hash(single_device_sharding()) == hash(single_device_sharding()),
            single_device_sharding() == single_device_sharding(memory_kind="device"),
            single_device_sharding() == single_device_sharding(memory_kind="pinned_host"),
            named_sharding() == named_sharding(), hash(named_sharding()) == hash(named_sharding()),
            named_sharding() == NamedSharding(mesh(), P()), named_sharding() == single_device_sharding(),
            named_sharding().is_equivalent_to(single_device_sharding(), 2),
            single_device_sharding().is_equivalent_to(named_sharding(), 2))


def abstract_named_sharding():
    abstract_mesh = jax.sharding.AbstractMesh((1,), ("x",))
    sharding = NamedSharding(abstract_mesh, P("x"))
    return sharding, sharding.memory_kind, NamedSharding(abstract_mesh, P("x"), memory_kind="pinned_host")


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
    "single_device_sharding": single_device_sharding,
    "single_device_sharding_pinned": lambda: single_device_sharding(memory_kind="pinned_host"),
    "single_device_sharding_bogus": lambda: single_device_sharding(memory_kind="bogus"),
    "single_device_sharding_properties": lambda: sharding_properties(single_device_sharding()),
    "mesh": mesh,
    "named_sharding": named_sharding,
    "named_sharding_unpinned": lambda: named_sharding(memory_kind="unpinned_host"),
    "named_sharding_bogus": lambda: named_sharding(memory_kind="bogus"),
    "named_sharding_bad_spec": lambda: NamedSharding(mesh(), P("y")),
    "named_sharding_properties": lambda: sharding_properties(named_sharding()),
    "sharding_equality": sharding_equality,
    "hlo_shardings": hlo_shardings,
    "gspmd_sharding": gspmd_sharding,
    "sharding_pickle": lambda: [pickle.loads(pickle.dumps(sharding)) == sharding
                                for sharding in (single_device_sharding(), named_sharding())],
    "abstract_named_sharding": abstract_named_sharding,
    "abstract_named_sharding_bogus": lambda: NamedSharding(jax.sharding.AbstractMesh((1,), ("x",)), P("x"),
                                                           memory_kind="swap"),
    "abstract_device_list": lambda: NamedSharding(jax.sharding.AbstractMesh((1,), ("x",)), P())._internal_device_list,
    "sharding_types": lambda: (isinstance(named_sharding(), jax.sharding.Sharding),
                               type(single_device_sharding()).__name__, type(named_sharding()).__module__),
    "device_put": lambda: jax.device_put(1.0),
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
