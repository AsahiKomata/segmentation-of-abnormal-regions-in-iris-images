"""Read Caffe network definitions and weights without installing Caffe.

- ``parse_prototxt``: protobuf *text format* -> nested dicts (repeated keys -> lists).
- ``read_caffemodel``: binary ``.caffemodel`` -> ``{layer_name: [np.ndarray, ...]}``.

Only the fields needed to rebuild a network are decoded (layer name/type/blobs).
The decoder is a minimal protobuf wire-format reader, so it works for custom Caffe
forks (unknown fields are skipped).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# prototxt (text format)
# --------------------------------------------------------------------------

_TOKEN = re.compile(
    r'\s*(?:(#[^\n]*)|("(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\')|([{}:])|([^\s{}:"\'#]+))'
)


def _tokenize(text: str):
    pos = 0
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m or m.end() == pos:
            if text[pos:].strip() == "":
                break
            raise ValueError(f"cannot tokenize near: {text[pos:pos + 40]!r}")
        pos = m.end()
        comment, string, punct, word = m.groups()
        if comment:
            continue
        if string is not None:
            yield ("str", string[1:-1])
        elif punct is not None:
            yield (punct, punct)
        elif word is not None:
            yield ("word", word)


def _convert_scalar(kind: str, value: str):
    if kind == "str":
        return value
    if value in ("true", "false"):
        return value == "true"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value  # enum such as MAX / AVE / PROD


def parse_prototxt(path_or_text: str | Path) -> dict:
    """Parse a protobuf text-format file into nested dicts.

    Every key maps to a *list* of values, because any field may be repeated.
    """
    p = Path(path_or_text)
    text = p.read_text() if p.exists() else str(path_or_text)
    tokens = list(_tokenize(text))
    pos = 0

    def parse_message(end_token: str | None) -> dict:
        nonlocal pos
        msg: dict = {}
        while pos < len(tokens):
            kind, val = tokens[pos]
            if kind == end_token:
                pos += 1
                return msg
            if kind != "word":
                raise ValueError(f"unexpected token {val!r} at {pos}")
            key = val
            pos += 1
            if tokens[pos][0] == ":":
                pos += 1
            kind, val = tokens[pos]
            if kind == "{":
                pos += 1
                value = parse_message("}")
            else:
                pos += 1
                value = _convert_scalar(kind, val)
            msg.setdefault(key, []).append(value)
        if end_token is not None:
            raise ValueError("unbalanced braces in prototxt")
        return msg

    return parse_message(None)


def first(msg: dict, key: str, default=None):
    """First value of a (repeated) field, or ``default``."""
    vals = msg.get(key)
    return vals[0] if vals else default


# --------------------------------------------------------------------------
# caffemodel (binary wire format)
# --------------------------------------------------------------------------


def _read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, pos
        shift += 7


def _iter_fields(buf: memoryview):
    """Yield ``(field_number, wire_type, value)``; length-delimited values are memoryviews."""
    pos, end = 0, len(buf)
    while pos < end:
        key, pos = _read_varint(buf, pos)
        field, wire = key >> 3, key & 7
        if wire == 0:
            val, pos = _read_varint(buf, pos)
        elif wire == 1:
            val, pos = buf[pos:pos + 8], pos + 8
        elif wire == 2:
            n, pos = _read_varint(buf, pos)
            val, pos = buf[pos:pos + n], pos + n
        elif wire == 5:
            val, pos = buf[pos:pos + 4], pos + 4
        else:
            raise ValueError(f"unsupported wire type {wire}")
        yield field, wire, val


def _parse_blob(buf: memoryview) -> np.ndarray:
    legacy = {1: 1, 2: 1, 3: 1, 4: 1}
    has_legacy = False
    shape: list[int] | None = None
    data: list[np.ndarray] = []
    for field, wire, val in _iter_fields(buf):
        if field in legacy and wire == 0:
            legacy[field] = val
            has_legacy = True
        elif field == 5:  # data (float)
            if wire == 2:
                data.append(np.frombuffer(bytes(val), dtype="<f4"))
            else:
                data.append(np.frombuffer(bytes(val), dtype="<f4"))
        elif field == 8 and wire == 2:  # double_data
            data.append(np.frombuffer(bytes(val), dtype="<f8").astype(np.float32))
        elif field == 7 and wire == 2:  # BlobShape
            dims: list[int] = []
            for f2, w2, v2 in _iter_fields(val):
                if f2 == 1 and w2 == 2:  # packed int64
                    p = 0
                    while p < len(v2):
                        d, p = _read_varint(v2, p)
                        dims.append(d)
                elif f2 == 1 and w2 == 0:
                    dims.append(v2)
            shape = dims
    arr = np.concatenate(data) if data else np.zeros(0, np.float32)
    if shape is None:
        shape = [legacy[1], legacy[2], legacy[3], legacy[4]] if has_legacy else [arr.size]
    return arr.reshape(shape).copy()


def read_caffemodel(path: str | Path) -> dict[str, list[np.ndarray]]:
    """Return ``{layer_name: [blob0, blob1, ...]}`` for every layer that has blobs."""
    buf = memoryview(Path(path).read_bytes())
    out: dict[str, list[np.ndarray]] = {}
    for field, wire, val in _iter_fields(buf):
        if wire != 2 or field not in (100, 2):  # 100: layer, 2: V1 layers
            continue
        name_field, blob_field = (1, 7) if field == 100 else (4, 6)
        name, blobs = None, []
        for f2, w2, v2 in _iter_fields(val):
            if f2 == name_field and w2 == 2:
                name = bytes(v2).decode()
            elif f2 == blob_field and w2 == 2:
                blobs.append(_parse_blob(v2))
        if name is not None and blobs:
            out[name] = blobs
    return out
