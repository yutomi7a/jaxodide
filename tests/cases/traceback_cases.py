"""Compare `Traceback.code_addr2location` of jaxodide's stand-in with jaxlib's, for every byte offset of some code
objects and offsets before and after them; print the offsets where they differ as JSON (last line of stdout).

Needs jaxlib (CPython). Run it also with `python -X no_debug_ranges`, where Python records no columns.
"""
import json
import types

from jaxlib import xla_client

from jaxodide import _jaxlib

CODES = [json.dumps.__code__, json.JSONEncoder.encode.__code__, compile("x = 1\ny = [x,\n  2]\n", "<cell>", "exec")]
CODES += [const for const in json.JSONEncoder.encode.__code__.co_consts if isinstance(const, types.CodeType)]

differences = []
for code in CODES:
    for offset in range(-2, 2 * len(list(code.co_positions())) + 4):
        expected = xla_client.Traceback.code_addr2location(code, offset)
        got = _jaxlib.Traceback.code_addr2location(code, offset)
        if got != expected:
            differences.append([code.co_name, offset, expected, got])
print(json.dumps(differences))
