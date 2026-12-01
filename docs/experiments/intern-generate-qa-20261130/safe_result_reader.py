"""Read saved experiment results as pickle *data*, without executing pickle calls.

The benchmark serializes trajectory objects alongside the scalar fields needed
for EAC rescoring. Object construction opcodes are represented by inert values;
only the named scalar fields are returned.
"""

from __future__ import annotations

import pickletools
from pathlib import Path


_MARK = object()
_OPAQUE = object()
_FIELDS = (
    "question_ind",
    "question",
    "answer",
    "gen_answer",
    "cnt_step",
    "EAC",
    "path_len",
    "geodesic_distance",
    "goal_dis",
)


def read_rows(path: Path) -> list[dict]:
    """Extract the EAC input and metric fields from a protocol-4 pickle.

    No pickle callable, class constructor, or ``BUILD`` state is executed.
    Reject unknown opcodes instead of trying to interpret them.
    """

    stack: list = []
    memo: dict[int, object] = {}
    stopped = False

    def marked() -> list:
        offset = len(stack) - 1 - stack[::-1].index(_MARK)
        values = stack[offset + 1 :]
        del stack[offset:]
        return values

    for op, arg, _ in pickletools.genops(path.read_bytes()):
        name = op.name
        if name in {"PROTO", "FRAME"}:
            continue
        if name in {"NONE", "NEWTRUE", "NEWFALSE"}:
            stack.append({"NONE": None, "NEWTRUE": True, "NEWFALSE": False}[name])
        elif name in {"BININT", "BININT1", "BININT2", "BINFLOAT", "SHORT_BINUNICODE", "BINUNICODE", "SHORT_BINBYTES"}:
            stack.append(arg)
        elif name == "MARK":
            stack.append(_MARK)
        elif name == "EMPTY_LIST":
            stack.append([])
        elif name == "EMPTY_DICT":
            stack.append({})
        elif name == "EMPTY_TUPLE":
            stack.append(())
        elif name == "TUPLE":
            stack.append(tuple(marked()))
        elif name == "TUPLE1":
            stack.append((stack.pop(),))
        elif name == "TUPLE3":
            stack[-3:] = [tuple(stack[-3:])]
        elif name == "APPEND":
            value = stack.pop()
            stack[-1].append(value)
        elif name == "APPENDS":
            values = marked()
            stack[-1].extend(values)
        elif name == "SETITEM":
            value = stack.pop()
            key = stack.pop()
            stack[-1][key] = value
        elif name == "SETITEMS":
            values = marked()
            if len(values) % 2:
                raise ValueError("Odd number of SETITEMS values")
            stack[-1].update(zip(values[::2], values[1::2]))
        elif name == "MEMOIZE":
            memo[len(memo)] = stack[-1]
        elif name in {"BINGET", "LONG_BINGET"}:
            stack.append(memo[arg])
        elif name == "STACK_GLOBAL":
            stack.pop()
            stack.pop()
            stack.append(_OPAQUE)
        elif name in {"REDUCE", "NEWOBJ"}:
            stack.pop()
            stack.pop()
            stack.append(_OPAQUE)
        elif name == "BUILD":
            stack.pop()
        elif name == "STOP":
            stopped = True
            break
        else:
            raise ValueError(f"Unsupported pickle opcode: {name}")

    if not stopped or len(stack) != 1 or not isinstance(stack[0], list):
        raise ValueError("Unexpected result pickle structure")
    rows = []
    for number, row in enumerate(stack[0]):
        if not isinstance(row, dict) or any(field not in row for field in _FIELDS):
            raise ValueError(f"Missing scalar fields in result {number}")
        projected = {field: row[field] for field in _FIELDS}
        if not isinstance(projected["question_ind"], int) or not isinstance(projected["cnt_step"], int):
            raise ValueError(f"Invalid index or step in result {number}")
        if any(not isinstance(projected[field], str) for field in ("question", "answer", "gen_answer", "EAC")):
            raise ValueError(f"Invalid text field in result {number}")
        if any(not isinstance(projected[field], (int, float)) for field in ("path_len", "geodesic_distance", "goal_dis")):
            raise ValueError(f"Invalid metric field in result {number}")
        rows.append(projected)
    return rows
