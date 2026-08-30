//! JSON <-> Parquet encode/decode engine.
//!
//! Exposes a text gateway, for mixed-type tabular data:
//!   - `encode(data, encodings=None, compression_level=3) -> bytes`
//!         newline-delimited JSON (one object per line) -> Parquet bytes
//!   - `decode(data) -> str`
//!         Parquet bytes -> newline-delimited JSON
//!
//! and a binary gateway, for numeric column blocks, which skips JSON entirely:
//!   - `encode_columns(columns, encodings=None, compression_level=3) -> bytes`
//!         `{name: (dtype, bytes)}` -> Parquet bytes
//!   - `decode_columns(data) -> {name: (dtype, bytes)}`
//!         Parquet bytes -> raw native-endian column buffers
//!
//! Per-column Parquet encoding is either inferred (float columns ->
//! BYTE_STREAM_SPLIT, everything else -> dictionary) or set explicitly via the
//! `encodings` map (`{column: "bss" | "dictionary" | "plain"}`).

use std::collections::HashMap;
use std::io::{BufReader, Cursor, Seek};
use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use arrow::array::{Array, ArrayRef, Float64Array, Int64Array, RecordBatch, RecordBatchReader};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::json::reader::{ReaderBuilder, infer_json_schema_from_seekable};
use arrow::json::writer::LineDelimitedWriter;

use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::{Compression, Encoding, ZstdLevel};
use parquet::file::properties::WriterProperties;
use parquet::schema::types::ColumnPath;

enum ColumnEncoding {
    Dictionary,
    ByteStreamSplit,
    Plain,
}

/// Resolve a column's Parquet encoding: explicit override first, else inferred
/// (float -> BYTE_STREAM_SPLIT, otherwise dictionary).
fn resolve_encoding(
    field: &Field,
    encodings: Option<&HashMap<String, String>>,
) -> Result<ColumnEncoding, String> {
    if let Some(spec) = encodings.and_then(|m| m.get(field.name())) {
        return match spec.to_ascii_lowercase().as_str() {
            "bss" | "byte_stream_split" => Ok(ColumnEncoding::ByteStreamSplit),
            "dict" | "dictionary" => Ok(ColumnEncoding::Dictionary),
            "plain" => Ok(ColumnEncoding::Plain),
            other => Err(format!(
                "unknown encoding {other:?} for column {:?} (expected \
                 'bss'/'byte_stream_split', 'dictionary', or 'plain')",
                field.name()
            )),
        };
    }
    Ok(match field.data_type() {
        DataType::Float16 | DataType::Float32 | DataType::Float64 => {
            ColumnEncoding::ByteStreamSplit
        }
        _ => ColumnEncoding::Dictionary,
    })
}

/// Build the writer properties for a schema: ZSTD at `compression_level`, and
/// each column's encoding resolved through [`resolve_encoding`].
fn build_writer_properties(
    schema: &Schema,
    encodings: Option<&HashMap<String, String>>,
    compression_level: i32,
) -> Result<WriterProperties, String> {
    let zstd = ZstdLevel::try_new(compression_level)
        .map_err(|e| format!("invalid zstd level {compression_level}: {e}"))?;
    let mut builder = WriterProperties::builder().set_compression(Compression::ZSTD(zstd));
    for field in schema.fields() {
        let path = ColumnPath::new(vec![field.name().clone()]);
        match resolve_encoding(field, encodings)? {
            ColumnEncoding::Dictionary => {
                builder = builder.set_column_dictionary_enabled(path, true);
            }
            ColumnEncoding::ByteStreamSplit => {
                builder = builder
                    .set_column_dictionary_enabled(path.clone(), false)
                    .set_column_encoding(path, Encoding::BYTE_STREAM_SPLIT);
            }
            ColumnEncoding::Plain => {
                builder = builder
                    .set_column_dictionary_enabled(path.clone(), false)
                    .set_column_encoding(path, Encoding::PLAIN);
            }
        }
    }
    Ok(builder.build())
}

fn encode_impl(
    data: &[u8],
    encodings: Option<&HashMap<String, String>>,
    compression_level: i32,
) -> Result<Vec<u8>, String> {
    let mut reader = BufReader::new(Cursor::new(data));
    let (schema, _) = infer_json_schema_from_seekable(&mut reader, None)
        .map_err(|e| format!("schema inference failed: {e}"))?;
    reader.rewind().map_err(|e| format!("rewind failed: {e}"))?;

    let schema = Arc::new(schema);
    let json_reader = ReaderBuilder::new(schema.clone())
        .build(reader)
        .map_err(|e| format!("json reader build failed: {e}"))?;
    let batches: Vec<RecordBatch> = json_reader
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("json read failed: {e}"))?;

    let props = build_writer_properties(&schema, encodings, compression_level)?;

    let mut buf: Vec<u8> = Vec::new();
    {
        let mut writer = ArrowWriter::try_new(&mut buf, schema, Some(props))
            .map_err(|e| format!("parquet writer init failed: {e}"))?;
        for batch in &batches {
            writer
                .write(batch)
                .map_err(|e| format!("parquet write failed: {e}"))?;
        }
        writer
            .close()
            .map_err(|e| format!("parquet close failed: {e}"))?;
    }
    Ok(buf)
}

fn decode_impl(data: &[u8]) -> Result<String, String> {
    let bytes = bytes::Bytes::copy_from_slice(data);
    let reader = ParquetRecordBatchReaderBuilder::try_new(bytes)
        .map_err(|e| format!("parquet reader init failed: {e}"))?
        .build()
        .map_err(|e| format!("parquet reader build failed: {e}"))?;
    let batches: Vec<RecordBatch> = reader
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("parquet read failed: {e}"))?;

    let mut out: Vec<u8> = Vec::new();
    {
        let mut writer = LineDelimitedWriter::new(&mut out);
        for batch in &batches {
            writer
                .write(batch)
                .map_err(|e| format!("json write failed: {e}"))?;
        }
        writer
            .finish()
            .map_err(|e| format!("json finish failed: {e}"))?;
    }
    String::from_utf8(out).map_err(|e| format!("utf-8 decode failed: {e}"))
}

/// Rows per record batch when writing a column block. Bounds the writer's
/// working set so a member's peak memory does not track its total size.
const CHUNK_ROWS: usize = 65_536;

/// One numeric input column, copied out of its Python buffer.
enum ColumnData {
    F64(Vec<f64>),
    I64(Vec<i64>),
}

impl ColumnData {
    fn len(&self) -> usize {
        match self {
            ColumnData::F64(values) => values.len(),
            ColumnData::I64(values) => values.len(),
        }
    }

    fn data_type(&self) -> DataType {
        match self {
            ColumnData::F64(_) => DataType::Float64,
            ColumnData::I64(_) => DataType::Int64,
        }
    }

    /// The `[start, end)` row range as an Arrow array. No nulls: a numeric
    /// buffer has a value in every slot, NaN included.
    fn slice(&self, start: usize, end: usize) -> ArrayRef {
        match self {
            ColumnData::F64(values) => Arc::new(Float64Array::from(values[start..end].to_vec())),
            ColumnData::I64(values) => Arc::new(Int64Array::from(values[start..end].to_vec())),
        }
    }
}

/// Read one column from its `(dtype, bytes)` pair.
///
/// Raw bytes rather than the buffer protocol: `pyo3::buffer` is compiled out
/// under `abi3-py310`, and the copy this costs is a memcpy, next to nothing
/// beside the per-element work it exists to avoid.
fn column_from_raw(name: &str, dtype: &str, data: &[u8]) -> Result<ColumnData, String> {
    // Dtype before length: a wrong dtype is the reason the length looks wrong.
    if dtype != "f8" && dtype != "i8" {
        return Err(format!(
            "column {name:?} has dtype {dtype:?} (expected \"f8\" or \"i8\")"
        ));
    }
    if !data.len().is_multiple_of(8) {
        return Err(format!(
            "column {name:?} has {} bytes, which is not a whole number of \
             8-byte values",
            data.len()
        ));
    }
    let chunks = data.chunks_exact(8);
    Ok(match dtype {
        "f8" => ColumnData::F64(
            chunks
                .map(|chunk| f64::from_ne_bytes(chunk.try_into().unwrap()))
                .collect(),
        ),
        _ => ColumnData::I64(
            chunks
                .map(|chunk| i64::from_ne_bytes(chunk.try_into().unwrap()))
                .collect(),
        ),
    })
}

fn encode_columns_impl(
    columns: Vec<(String, ColumnData)>,
    encodings: Option<&HashMap<String, String>>,
    compression_level: i32,
) -> Result<Vec<u8>, String> {
    if columns.is_empty() {
        return Err("encode_columns requires at least one column".to_string());
    }
    let n_rows = columns[0].1.len();
    for (name, data) in &columns {
        if data.len() != n_rows {
            return Err(format!(
                "columns must share length; {name:?} has {}, expected {n_rows}",
                data.len()
            ));
        }
    }

    let schema = Arc::new(Schema::new(
        columns
            .iter()
            .map(|(name, data)| Field::new(name, data.data_type(), false))
            .collect::<Vec<_>>(),
    ));
    let props = build_writer_properties(&schema, encodings, compression_level)?;

    let mut buf: Vec<u8> = Vec::new();
    {
        let mut writer = ArrowWriter::try_new(&mut buf, schema.clone(), Some(props))
            .map_err(|e| format!("parquet writer init failed: {e}"))?;
        // A zero-row block still writes one batch, so the file carries its
        // schema and decodes back to the same empty columns.
        let mut start = 0usize;
        loop {
            let end = (start + CHUNK_ROWS).min(n_rows);
            let arrays: Vec<ArrayRef> = columns
                .iter()
                .map(|(_, data)| data.slice(start, end))
                .collect();
            let batch = RecordBatch::try_new(schema.clone(), arrays)
                .map_err(|e| format!("record batch build failed: {e}"))?;
            writer
                .write(&batch)
                .map_err(|e| format!("parquet write failed: {e}"))?;
            start = end;
            if start >= n_rows {
                break;
            }
        }
        writer
            .close()
            .map_err(|e| format!("parquet close failed: {e}"))?;
    }
    Ok(buf)
}

/// A decoded column: its numpy dtype string and its raw native-endian bytes.
struct RawColumn {
    dtype: &'static str,
    bytes: Vec<u8>,
}

fn decode_columns_impl(data: &[u8]) -> Result<Vec<(String, RawColumn)>, String> {
    let bytes = bytes::Bytes::copy_from_slice(data);
    let reader = ParquetRecordBatchReaderBuilder::try_new(bytes)
        .map_err(|e| format!("parquet reader init failed: {e}"))?
        .build()
        .map_err(|e| format!("parquet reader build failed: {e}"))?;
    let schema = reader.schema();
    let batches: Vec<RecordBatch> = reader
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("parquet read failed: {e}"))?;

    let mut out: Vec<(String, RawColumn)> = schema
        .fields()
        .iter()
        .map(|field| {
            let dtype = match field.data_type() {
                DataType::Float64 => Ok("f8"),
                DataType::Int64 => Ok("i8"),
                other => Err(format!(
                    "column {:?} has type {other}, which decode_columns does not read \
                     (expected float64 or int64); use decode() instead",
                    field.name()
                )),
            }?;
            Ok((
                field.name().clone(),
                RawColumn {
                    dtype,
                    bytes: Vec::new(),
                },
            ))
        })
        .collect::<Result<Vec<_>, String>>()?;

    for batch in &batches {
        for (index, (name, column)) in out.iter_mut().enumerate() {
            let array = batch.column(index);
            if column.dtype == "f8" {
                let values = array
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| format!("column {name:?} is not a float64 array"))?;
                column.bytes.reserve(values.len() * 8);
                // A null reads back as NaN, which is what the JSON gateway
                // wrote it as: that path nulls every non-finite float.
                for row in 0..values.len() {
                    let value = if values.is_null(row) {
                        f64::NAN
                    } else {
                        values.value(row)
                    };
                    column.bytes.extend_from_slice(&value.to_ne_bytes());
                }
            } else {
                let values = array
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or_else(|| format!("column {name:?} is not an int64 array"))?;
                if values.null_count() > 0 {
                    return Err(format!(
                        "column {name:?} is int64 with nulls, which has no raw \
                         representation; use decode() instead"
                    ));
                }
                column.bytes.reserve(values.len() * 8);
                for value in values.values() {
                    column.bytes.extend_from_slice(&value.to_ne_bytes());
                }
            }
        }
    }
    Ok(out)
}

/// Encode newline-delimited JSON into Parquet bytes.
#[pyfunction]
#[pyo3(signature = (data, encodings=None, compression_level=3))]
fn encode<'py>(
    py: Python<'py>,
    data: &[u8],
    encodings: Option<HashMap<String, String>>,
    compression_level: i32,
) -> PyResult<Bound<'py, PyBytes>> {
    let parquet =
        encode_impl(data, encodings.as_ref(), compression_level).map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &parquet))
}

/// Decode Parquet bytes into newline-delimited JSON.
#[pyfunction]
fn decode(data: &[u8]) -> PyResult<String> {
    decode_impl(data).map_err(PyValueError::new_err)
}

/// Encode a mapping of raw numeric columns into Parquet bytes.
#[pyfunction]
#[pyo3(signature = (columns, encodings=None, compression_level=3))]
fn encode_columns<'py>(
    py: Python<'py>,
    columns: &Bound<'py, PyDict>,
    encodings: Option<HashMap<String, String>>,
    compression_level: i32,
) -> PyResult<Bound<'py, PyBytes>> {
    // Iterated in insertion order, so the written column order is the caller's
    // and one input always encodes to the same bytes.
    let mut resolved: Vec<(String, ColumnData)> = Vec::with_capacity(columns.len());
    for (key, value) in columns.iter() {
        let name: String = key.extract()?;
        let (dtype, data): (String, Vec<u8>) = value.extract().map_err(|_| {
            PyValueError::new_err(format!("column {name:?} must be a (dtype, bytes) pair"))
        })?;
        resolved.push((
            name.clone(),
            column_from_raw(&name, &dtype, &data).map_err(PyValueError::new_err)?,
        ));
    }
    let parquet = encode_columns_impl(resolved, encodings.as_ref(), compression_level)
        .map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &parquet))
}

/// Decode Parquet bytes into raw per-column buffers.
#[pyfunction]
fn decode_columns<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyDict>> {
    let columns = decode_columns_impl(data).map_err(PyValueError::new_err)?;
    let out = PyDict::new(py);
    for (name, column) in columns {
        out.set_item(name, (column.dtype, PyBytes::new(py, &column.bytes)))?;
    }
    Ok(out)
}

#[pymodule]
fn parquet_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(encode, m)?)?;
    m.add_function(wrap_pyfunction!(decode, m)?)?;
    m.add_function(wrap_pyfunction!(encode_columns, m)?)?;
    m.add_function(wrap_pyfunction!(decode_columns, m)?)?;
    Ok(())
}
