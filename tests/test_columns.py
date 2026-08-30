from __future__ import annotations

import json
import math
from array import array

import pytest

import parquet_engine as pe


def f8(values: list[float]) -> tuple[str, bytes]:
    return ("f8", array("d", values).tobytes())


def i8(values: list[int]) -> tuple[str, bytes]:
    return ("i8", array("q", values).tobytes())


def floats(raw: bytes) -> list[float]:
    out = array("d")
    out.frombytes(raw)
    return list(out)


def ints(raw: bytes) -> list[int]:
    out = array("q")
    out.frombytes(raw)
    return list(out)


def _sample(n: int = 1000) -> tuple[list[float], list[int]]:
    import random

    rng = random.Random(0)
    return [rng.gauss(0, 1) for _ in range(n)], [i % 7 for i in range(n)]


def test_round_trip_is_bit_exact() -> None:
    values, tags = _sample()
    blob = pe.encode_columns({"x": f8(values), "g": i8(tags)})
    out = pe.decode_columns(blob)

    assert list(out) == ["x", "g"]
    assert out["x"][0] == "f8"
    assert out["g"][0] == "i8"
    # Bit exact, not merely close: the values never became text.
    assert floats(out["x"][1]) == values
    assert ints(out["g"][1]) == tags


def test_non_finite_values_survive() -> None:
    values = [0.0, math.inf, -math.inf, 1.5, -0.0]
    out = pe.decode_columns(pe.encode_columns({"x": f8(values)}))
    got = floats(out["x"][1])
    assert got[:4] == values[:4]
    assert math.copysign(1.0, got[4]) == -1.0

    nan = pe.decode_columns(pe.encode_columns({"x": f8([math.nan])}))
    assert math.isnan(floats(nan["x"][1])[0])


def test_column_order_and_bytes_are_stable() -> None:
    values, tags = _sample(64)
    first = pe.encode_columns({"b": f8(values), "a": i8(tags)})
    again = pe.encode_columns({"b": f8(values), "a": i8(tags)})
    assert first == again
    assert list(pe.decode_columns(first)) == ["b", "a"]

    swapped = pe.encode_columns({"a": i8(tags), "b": f8(values)})
    assert list(pe.decode_columns(swapped)) == ["a", "b"]


def test_empty_block_round_trips_with_its_schema() -> None:
    out = pe.decode_columns(pe.encode_columns({"x": f8([]), "g": i8([])}))
    assert list(out) == ["x", "g"]
    assert out["x"] == ("f8", b"")
    assert out["g"] == ("i8", b"")


def test_chunk_boundary_is_not_a_seam() -> None:
    # Two full batches plus a remainder, so the row count crosses CHUNK_ROWS.
    values = [float(i) * 0.5 for i in range(65_536 * 2 + 17)]
    out = pe.decode_columns(pe.encode_columns({"x": f8(values)}))
    assert floats(out["x"][1]) == values


def test_encodings_and_compression_level_apply() -> None:
    values, _ = _sample()
    column = {"x": f8(values)}
    assert len(pe.encode_columns(column, {"x": "bss"})) == len(pe.encode_columns(column))
    assert len(pe.encode_columns(column, {"x": "dictionary"})) > len(
        pe.encode_columns(column, {"x": "bss"})
    )
    assert len(pe.encode_columns(column, None, 19)) > 0


def test_json_written_columns_decode_raw() -> None:
    # The two gateways write the same file format, so a member written through
    # NDJSON reads back through the binary path.
    rows = [{"x": 0.5, "g": 1}, {"x": -2.25, "g": 4}]
    ndjson = ("\n".join(json.dumps(r) for r in rows) + "\n").encode()
    out = pe.decode_columns(pe.encode(ndjson))
    assert floats(out["x"][1]) == [0.5, -2.25]
    assert ints(out["g"][1]) == [1, 4]


def test_json_nulls_read_back_as_nan() -> None:
    ndjson = b'{"x": 1.0}\n{"x": null}\n'
    got = floats(pe.decode_columns(pe.encode(ndjson))["x"][1])
    assert got[0] == 1.0
    assert math.isnan(got[1])


def test_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="share length"):
        pe.encode_columns({"x": f8([1.0, 2.0]), "y": f8([1.0])})


def test_rejects_unknown_dtype() -> None:
    with pytest.raises(ValueError, match="expected"):
        pe.encode_columns({"x": ("f4", b"\x00\x00\x00\x00")})


def test_rejects_ragged_byte_length() -> None:
    with pytest.raises(ValueError, match="8-byte values"):
        pe.encode_columns({"x": ("f8", b"\x00" * 12)})


def test_rejects_non_pair_value() -> None:
    with pytest.raises(ValueError, match="pair"):
        pe.encode_columns({"x": b"\x00" * 8})


def test_rejects_empty_mapping() -> None:
    with pytest.raises(ValueError, match="at least one column"):
        pe.encode_columns({})


def test_rejects_non_numeric_column_on_decode() -> None:
    ndjson = b'{"label": "a"}\n{"label": "b"}\n'
    with pytest.raises(ValueError, match="use decode"):
        pe.decode_columns(pe.encode(ndjson))
