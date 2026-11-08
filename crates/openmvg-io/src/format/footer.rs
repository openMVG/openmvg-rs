// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Reading a Parquet footer and page headers, and bounding their counts before the Parquet
//! decoder sees them.
//!
//! ```text
//! last 8 bytes ──> footer length ≤ file length − 12, magic PAR1
//!   │
//!   v
//! footer bytes ──> walk the Thrift compact encoding ──> every list count ≤ bytes left
//!                                                    └> every num_children ≤ schema length
//!   │
//!   v
//! each column chunk ──> inside the file, before the footer
//!   │
//!   v
//! each page header ──> page inside its chunk ──> dictionary values × value bits ≤ 8 × page bytes
//! ```
//!
//! The decoder reserves memory from these counts before it reads the elements, so a few
//! bytes could claim billions of row groups. Every element takes at least one byte, so a count
//! larger than the bytes left is malformed, and rejecting it bounds the count by the file size.
//!
//! Page headers sit inside the column chunks, where the footer walk does not reach. The
//! decoder sizes a dictionary from the value count its page header claims, before it decodes
//! a value, so 8 bytes claiming 2^31 − 1 values would zero-fill 16 GiB. A plain dictionary
//! value takes at least one bit for a `BOOLEAN`, its 4-byte length prefix for a `BYTE_ARRAY`,
//! and its width otherwise; a dictionary page whose bytes cannot hold the values it claims is
//! malformed. A dictionary page can follow data pages, so every page of a chunk is checked.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

use parquet::basic::{Compression, Type as PhysicalType};
use parquet::file::metadata::ParquetMetaData;
use parquet::schema::types::ColumnDescriptor;

/// How deeply structs and lists may nest; Parquet metadata nests a few levels.
const MAX_DEPTH: usize = 64;

// Thrift compact type codes.
const BOOL_TRUE: u8 = 1;
const BOOL_FALSE: u8 = 2;
const I8: u8 = 3;
const I16: u8 = 4;
const I32: u8 = 5;
const I64: u8 = 6;
const DOUBLE: u8 = 7;
const BINARY: u8 = 8;
const LIST: u8 = 9;
const SET: u8 = 10;
const MAP: u8 = 11;
const STRUCT: u8 = 12;
const UUID: u8 = 13;

/// A cursor over Thrift compact bytes.
struct Compact<'a> {
    bytes: &'a [u8],
    at: usize,
    /// What the bytes are, to begin error messages: "the footer" or "a page header".
    what: &'static str,
}

impl Compact<'_> {
    fn left(&self) -> u64 {
        u64::try_from(self.bytes.len() - self.at).unwrap_or(u64::MAX)
    }

    fn byte(&mut self) -> Result<u8, String> {
        let byte = *self
            .bytes
            .get(self.at)
            .ok_or_else(|| format!("{} ends inside a value", self.what))?;
        self.at += 1;
        Ok(byte)
    }

    fn skip(&mut self, n: u64) -> Result<(), String> {
        if n > self.left() {
            return Err(format!("{} ends inside a value", self.what));
        }
        self.at += usize::try_from(n).map_err(|e| e.to_string())?;
        Ok(())
    }

    fn varint(&mut self) -> Result<u64, String> {
        let mut value = 0u64;
        for shift in (0..64).step_by(7) {
            let byte = self.byte()?;
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
        }
        Err(format!("{} holds a varint longer than 10 bytes", self.what))
    }

    fn zigzag(&mut self) -> Result<i64, String> {
        let v = self.varint()?;
        Ok(((v >> 1) as i64) ^ -((v & 1) as i64))
    }

    /// Reject a count of elements that the bytes left cannot hold.
    fn bound(&self, count: u64) -> Result<(), String> {
        if count > self.left() {
            return Err(format!(
                "{} claims {count} elements in {} bytes",
                self.what,
                self.left()
            ));
        }
        Ok(())
    }

    /// A list or set header: the element type and the bounded count.
    fn list(&mut self) -> Result<(u8, u64), String> {
        let header = self.byte()?;
        let count = match header >> 4 {
            15 => self.varint()?,
            short => u64::from(short),
        };
        self.bound(count)?;
        Ok((header & 0x0f, count))
    }

    /// Skip one value of type `ty`; a boolean field carries its value in the field header.
    fn value(&mut self, ty: u8, depth: usize, in_field: bool) -> Result<(), String> {
        if depth > MAX_DEPTH {
            return Err(format!(
                "{} nests deeper than {MAX_DEPTH} levels",
                self.what
            ));
        }
        match ty {
            BOOL_TRUE | BOOL_FALSE if in_field => Ok(()),
            BOOL_TRUE | BOOL_FALSE | I8 => self.skip(1),
            I16 | I32 | I64 => self.varint().map(drop),
            DOUBLE => self.skip(8),
            UUID => self.skip(16),
            BINARY => {
                let len = self.varint()?;
                self.skip(len)
            }
            LIST | SET => {
                let (element, count) = self.list()?;
                for _ in 0..count {
                    self.value(element, depth + 1, false)?;
                }
                Ok(())
            }
            MAP => {
                let count = self.varint()?;
                if count == 0 {
                    return Ok(());
                }
                let types = self.byte()?;
                self.bound(count.saturating_mul(2))?;
                for _ in 0..count {
                    self.value(types >> 4, depth + 1, false)?;
                    self.value(types & 0x0f, depth + 1, false)?;
                }
                Ok(())
            }
            STRUCT => self.fields(depth + 1, |_, _, _| Ok(false)),
            _ => Err(format!("{} holds the unknown Thrift type {ty}", self.what)),
        }
    }

    /// Walk the fields of a struct. `visit` sees each field id and type and returns whether it
    /// read the value; the walker skips the values it did not.
    fn fields(
        &mut self,
        depth: usize,
        mut visit: impl FnMut(&mut Self, i16, u8) -> Result<bool, String>,
    ) -> Result<(), String> {
        if depth > MAX_DEPTH {
            return Err(format!(
                "{} nests deeper than {MAX_DEPTH} levels",
                self.what
            ));
        }
        let mut id = 0i16;
        loop {
            let header = self.byte()?;
            if header == 0 {
                return Ok(());
            }
            let ty = header & 0x0f;
            id = match header >> 4 {
                0 => i16::try_from(self.zigzag()?).map_err(|e| e.to_string())?,
                delta => id.wrapping_add(i16::from(delta)),
            };
            if !visit(self, id, ty)? {
                self.value(ty, depth, true)?;
            }
        }
    }
}

/// Bound every count of a `FileMetaData` footer: each list by the bytes left, and each schema
/// element's `num_children` (field 5 of field 2) by the number of schema elements.
fn check(footer: &[u8]) -> Result<(), String> {
    let mut walker = Compact {
        bytes: footer,
        at: 0,
        what: "the footer",
    };
    walker.fields(0, |walker, id, ty| {
        if (id, ty) != (2, LIST) {
            return Ok(false);
        }
        let (element, elements) = walker.list()?;
        for _ in 0..elements {
            if element != STRUCT {
                walker.value(element, 1, false)?;
                continue;
            }
            walker.fields(2, |walker, id, ty| {
                if (id, ty) != (5, I32) {
                    return Ok(false);
                }
                let children = walker.zigzag()?;
                if !u64::try_from(children).is_ok_and(|c| c <= elements) {
                    return Err(format!(
                        "a schema element claims {children} children of {elements} elements"
                    ));
                }
                Ok(true)
            })?;
        }
        Ok(true)
    })
}

/// The footer of a Parquet file, after the length, magic, and count checks.
pub(crate) fn read(mut file: &File) -> Result<Vec<u8>, String> {
    let len = file.metadata().map_err(|e| e.to_string())?.len();
    if len < 12 {
        return Err(format!("{len} bytes are too few for a Parquet file"));
    }
    let mut tail = [0u8; 8];
    file.seek(SeekFrom::End(-8)).map_err(|e| e.to_string())?;
    file.read_exact(&mut tail).map_err(|e| e.to_string())?;
    let [l0, l1, l2, l3, m0, m1, m2, m3] = tail;
    if [m0, m1, m2, m3] != *b"PAR1" {
        return Err("the file does not end with the Parquet magic PAR1".to_owned());
    }
    let footer_len = u32::from_le_bytes([l0, l1, l2, l3]);
    if u64::from(footer_len) > len - 12 {
        return Err(format!(
            "the footer claims {footer_len} bytes of a {len}-byte file"
        ));
    }
    let mut footer = vec![0u8; usize::try_from(footer_len).map_err(|e| e.to_string())?];
    file.seek(SeekFrom::End(-8 - i64::from(footer_len)))
        .map_err(|e| e.to_string())?;
    file.read_exact(&mut footer).map_err(|e| e.to_string())?;
    check(&footer)?;
    Ok(footer)
}

/// The Parquet page type of a dictionary page.
const DICTIONARY_PAGE: i64 = 2;

/// How many bytes of a page header the first read takes; a longer header is read again whole.
const HEADER_READ: u64 = 256;

/// The fields of a page header that the bound needs.
struct PageHeader {
    /// The length of the header itself, in bytes.
    len: u64,
    kind: i64,
    uncompressed: i64,
    compressed: i64,
    /// The value count of a dictionary page header.
    dictionary_values: Option<i64>,
}

/// Parse the page header at the start of `bytes`.
fn page_header(bytes: &[u8]) -> Result<PageHeader, String> {
    let mut walker = Compact {
        bytes,
        at: 0,
        what: "a page header",
    };
    let mut header = PageHeader {
        len: 0,
        kind: -1,
        uncompressed: -1,
        compressed: -1,
        dictionary_values: None,
    };
    walker.fields(0, |walker, id, ty| {
        match (id, ty) {
            (1, I32) => header.kind = walker.zigzag()?,
            (2, I32) => header.uncompressed = walker.zigzag()?,
            (3, I32) => header.compressed = walker.zigzag()?,
            (7, STRUCT) => walker.fields(1, |walker, id, ty| {
                if (id, ty) != (1, I32) {
                    return Ok(false);
                }
                header.dictionary_values = Some(walker.zigzag()?);
                Ok(true)
            })?,
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    header.len = u64::try_from(walker.at).map_err(|e| e.to_string())?;
    Ok(header)
}

/// Read and parse the page header at byte `at`, which has at most `max` bytes to itself.
fn read_page_header(mut file: &File, at: u64, max: u64) -> Result<PageHeader, String> {
    let mut size = max.min(HEADER_READ);
    loop {
        let mut bytes = vec![0u8; usize::try_from(size).map_err(|e| e.to_string())?];
        file.seek(SeekFrom::Start(at)).map_err(|e| e.to_string())?;
        file.read_exact(&mut bytes).map_err(|e| e.to_string())?;
        match page_header(&bytes) {
            Ok(header) => return Ok(header),
            // The header may run past the bytes read.
            Err(_) if size < max => size = max.min(size.saturating_mul(2)),
            Err(error) => return Err(error),
        }
    }
}

/// The fewest bits one plain-encoded value of `column` takes.
fn value_bits(column: &ColumnDescriptor) -> u64 {
    match column.physical_type() {
        PhysicalType::BOOLEAN => 1,
        PhysicalType::INT32 | PhysicalType::FLOAT | PhysicalType::BYTE_ARRAY => 32,
        PhysicalType::INT64 | PhysicalType::DOUBLE => 64,
        PhysicalType::INT96 => 96,
        PhysicalType::FIXED_LEN_BYTE_ARRAY => 8 * u64::try_from(column.type_length()).unwrap_or(0),
    }
}

/// Walk the pages of every column chunk of a file whose footer is `footer_len` bytes long:
/// each chunk must lie before the footer, each page inside its chunk, and each dictionary
/// page must hold the values it claims.
pub(crate) fn check_pages(
    file: &File,
    metadata: &ParquetMetaData,
    footer_len: usize,
) -> Result<(), String> {
    let len = file.metadata().map_err(|e| e.to_string())?.len();
    let end = u64::try_from(footer_len)
        .ok()
        .and_then(|footer| len.checked_sub(footer + 8))
        .ok_or("the footer is longer than the file")?;
    for group in metadata.row_groups() {
        for chunk in group.columns() {
            let path = chunk.column_path().string();
            let start = chunk
                .dictionary_page_offset()
                .unwrap_or(chunk.data_page_offset());
            let stop = u64::try_from(start)
                .ok()
                .zip(u64::try_from(chunk.compressed_size()).ok())
                .and_then(|(start, size)| start.checked_add(size))
                .filter(|&stop| stop <= end)
                .ok_or_else(|| format!("the column chunk of {path:?} lies outside the pages"))?;
            let mut at = u64::try_from(start).unwrap_or(stop);
            let bits = value_bits(chunk.column_descr());
            while at < stop {
                let header = read_page_header(file, at, stop - at)
                    .map_err(|e| format!("column {path:?} at byte {at}: {e}"))?;
                let page_end = u64::try_from(header.compressed)
                    .ok()
                    .and_then(|size| (at + header.len).checked_add(size))
                    .filter(|&page_end| page_end <= stop)
                    .ok_or_else(|| {
                        format!("column {path:?} at byte {at}: the page runs past its chunk")
                    })?;
                if header.kind == DICTIONARY_PAGE
                    && let Some(values) = header.dictionary_values
                {
                    // Parquet checks a decompressed page against its uncompressed size, but
                    // hands an uncompressed page over at its stored size.
                    let size = if chunk.compression() == Compression::UNCOMPRESSED {
                        header.compressed
                    } else {
                        header.uncompressed
                    };
                    let bytes = u64::try_from(size).unwrap_or(0);
                    if !u64::try_from(values)
                        .is_ok_and(|values| values.saturating_mul(bits) <= bytes.saturating_mul(8))
                    {
                        return Err(format!(
                            "column {path:?} at byte {at}: a dictionary page claims {values} \
                             values in {bytes} bytes"
                        ));
                    }
                }
                at = page_end;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn container_nesting_obeys_the_footer_depth_limit() {
        // An unknown field holding nested singleton lists ends in one byte, not a struct.
        // Struct-only depth checks therefore cannot bound this valid compact envelope.
        let nested_lists = |depth| {
            let mut footer = vec![0x19];
            footer.extend(std::iter::repeat_n(0x19, depth));
            footer.extend([0x13, 0x00, 0x00]);
            footer
        };
        assert!(check(&nested_lists(MAX_DEPTH - 1)).is_ok());
        assert!(
            check(&nested_lists(MAX_DEPTH))
                .unwrap_err()
                .contains("nests deeper")
        );
    }

    #[test]
    fn a_schema_element_cannot_claim_more_children_than_the_schema_holds() {
        // Field 2 (schema), one struct whose field 5 (num_children) is 1000.
        let footer = [0x29, 0x1c, 0x55, 0xd0, 0x0f, 0x00, 0x00];
        assert!(check(&footer).unwrap_err().contains("1000 children"));
    }
}
