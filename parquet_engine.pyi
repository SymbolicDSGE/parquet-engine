"""JSON <-> Parquet encode/decode engine (Arrow + Parquet, in Rust)."""

from collections.abc import Mapping

def encode(
    data: bytes,
    encodings: Mapping[str, str] | None = ...,
    compression_level: int = ...,
) -> bytes:
    """Encode newline-delimited JSON (one object per line) into Parquet bytes.

    Args:
        data: NDJSON payload (UTF-8 bytes), one JSON object per line.
        encodings: Optional per-column Parquet encoding overrides, mapping a
            column name to ``"bss"``/``"byte_stream_split"``, ``"dict"``/
            ``"dictionary"``, or ``"plain"``. Columns left unspecified are
            inferred (float columns -> BYTE_STREAM_SPLIT, others -> dictionary).
        compression_level: ZSTD compression level (default ``3``).

    Returns:
        The encoded Parquet file as bytes.

    Raises:
        ValueError: If schema inference, encoding resolution, or Parquet
            writing fails.
    """
    ...

def decode(data: bytes) -> str:
    """Decode Parquet bytes into newline-delimited JSON.

    Args:
        data: A Parquet file as bytes.

    Returns:
        Newline-delimited JSON (one object per line) as a UTF-8 string.

    Raises:
        ValueError: If the Parquet input cannot be read or decoded.
    """
    ...

def encode_columns(
    columns: Mapping[str, tuple[str, bytes]],
    encodings: Mapping[str, str] | None = ...,
    compression_level: int = ...,
) -> bytes:
    """Encode raw numeric columns into Parquet bytes, without going through JSON.

    The binary counterpart to :func:`encode`, for column blocks that are wholly
    numeric. Values are read straight from their buffers, so non-finite floats
    are stored as themselves rather than as nulls.

    Args:
        columns: Mapping of column name to a ``(dtype, data)`` pair, where
            ``dtype`` is ``"f8"`` (float64) or ``"i8"`` (int64) and ``data`` is
            that column's raw native-endian bytes (e.g.
            ``numpy_array.tobytes()``). Columns are written in iteration order
            and must all hold the same number of values.
        encodings: Per-column Parquet encoding overrides, as in :func:`encode`.
        compression_level: ZSTD compression level (default ``3``).

    Returns:
        The encoded Parquet file as bytes.

    Raises:
        ValueError: If the mapping is empty, a value is not a ``(dtype, data)``
            pair, a dtype is unrecognized, a column's byte length is not a
            multiple of 8, the columns disagree on length, or Parquet writing
            fails.
    """
    ...

def decode_columns(data: bytes) -> dict[str, tuple[str, bytes]]:
    """Decode Parquet bytes into raw per-column buffers.

    The inverse of :func:`encode_columns`, and readable on anything
    :func:`encode` wrote whose columns are all numeric. Each value is a
    ``(dtype, data)`` pair in the same form :func:`encode_columns` accepts, so
    a decode feeds straight back into an encode. Reconstruct with
    ``numpy.frombuffer(data, dtype=dtype)``.

    A null in a float column reads back as NaN, which is what the JSON gateway
    wrote it as: :func:`encode` stores every non-finite float as null.

    Args:
        data: A Parquet file as bytes.

    Returns:
        Mapping of column name to its ``(dtype, raw native-endian bytes)``
        pair, in the file's column order.

    Raises:
        ValueError: If the Parquet input cannot be read, a column is neither
            float64 nor int64, or an integer column contains nulls (which have
            no raw representation). Use :func:`decode` for those files.
    """
    ...
