// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Hand-built Parquet files, and a guard that runs a test in a child process under limits.
//!
//! ```text
//! Thrift values ──> schema, page headers, footer ──> PAR1 | pages | footer | length | PAR1
//!
//! test ──> child process (ulimit -v, ulimit -t, wall deadline) ──> same test, body only
//! ```
//!
//! A crafted file carries exactly the claim a test needs, such as a row count or a dictionary
//! page header, with no data behind it. A reader that trusts the claim would reserve memory
//! or spin, so each such test runs its body in a child process: a regressed reader then fails
//! the test instead of exhausting the machine.

use std::path::Path;
#[cfg(unix)]
use std::process::{Command, Stdio};
#[cfg(unix)]
use std::time::{Duration, Instant};

/// A Thrift value in the compact protocol.
pub(crate) enum T {
    I32(i32),
    I64(i64),
    Bin(Vec<u8>),
    /// A list: the element type code and the elements.
    List(u8, Vec<T>),
    /// A struct: field ids, increasing, and their values.
    Struct(Vec<(i16, T)>),
}

const I32: u8 = 5;
const I64: u8 = 6;
const BINARY: u8 = 8;
const LIST: u8 = 9;
pub(crate) const STRUCT: u8 = 12;

fn varint(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        out.push((value as u8 & 0x7f) | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

fn zigzag(value: i64) -> u64 {
    ((value << 1) ^ (value >> 63)) as u64
}

impl T {
    fn code(&self) -> u8 {
        match self {
            T::I32(_) => I32,
            T::I64(_) => I64,
            T::Bin(_) => BINARY,
            T::List(..) => LIST,
            T::Struct(_) => STRUCT,
        }
    }

    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        match self {
            T::I32(v) => varint(out, zigzag(i64::from(*v))),
            T::I64(v) => varint(out, zigzag(*v)),
            T::Bin(bytes) => {
                varint(out, bytes.len() as u64);
                out.extend_from_slice(bytes);
            }
            T::List(element, items) => {
                if items.len() < 15 {
                    out.push(((items.len() as u8) << 4) | element);
                } else {
                    out.push(0xf0 | element);
                    varint(out, items.len() as u64);
                }
                for item in items {
                    item.encode(out);
                }
            }
            T::Struct(fields) => {
                let mut last = 0i16;
                for (id, value) in fields {
                    match id - last {
                        delta @ 1..=15 => out.push(((delta as u8) << 4) | value.code()),
                        _ => {
                            out.push(value.code());
                            varint(out, zigzag(i64::from(*id)));
                        }
                    }
                    value.encode(out);
                    last = *id;
                }
                out.push(0);
            }
        }
    }

    pub(crate) fn bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.encode(&mut out);
        out
    }
}

// Parquet enum values.
pub(crate) const INT32: i32 = 1;
#[cfg(unix)]
pub(crate) const INT64: i32 = 2;
const REQUIRED: i32 = 0;
const OPTIONAL: i32 = 1;
const REPEATED: i32 = 2;
#[cfg(unix)]
const DATA_PAGE: i32 = 0;
#[cfg(unix)]
const DICTIONARY_PAGE: i32 = 2;
const PLAIN: i32 = 0;
#[cfg(unix)]
const RLE: i32 = 3;
/// The converted types `MAP` and `LIST`.
pub(crate) const CONVERTED_MAP: i32 = 1;
pub(crate) const CONVERTED_LIST: i32 = 3;

/// The schema root with `children` top-level fields.
pub(crate) fn root(children: usize) -> T {
    T::Struct(vec![
        (4, T::Bin(b"schema".to_vec())),
        (5, T::I32(children as i32)),
    ])
}

/// A required top-level primitive column.
#[cfg(unix)]
pub(crate) fn required(name: &str, physical: i32) -> T {
    T::Struct(vec![
        (1, T::I32(physical)),
        (3, T::I32(REQUIRED)),
        (4, T::Bin(name.as_bytes().to_vec())),
    ])
}

/// A three-level group `name` of one required `physical` leaf, annotated with the converted
/// type `converted`, as three schema elements.
pub(crate) fn nested(name: &str, converted: i32, physical: i32) -> [T; 3] {
    [
        T::Struct(vec![
            (3, T::I32(OPTIONAL)),
            (4, T::Bin(name.as_bytes().to_vec())),
            (5, T::I32(1)),
            (6, T::I32(converted)),
        ]),
        T::Struct(vec![
            (3, T::I32(REPEATED)),
            (4, T::Bin(b"list".to_vec())),
            (5, T::I32(1)),
        ]),
        T::Struct(vec![
            (1, T::I32(physical)),
            (3, T::I32(REQUIRED)),
            (4, T::Bin(b"element".to_vec())),
        ]),
    ]
}

/// A page header followed by its data, the page sizes being the data's length.
#[cfg(unix)]
fn page(kind: i32, header_field: i16, header: T, data: &[u8]) -> Vec<u8> {
    let size = data.len() as i32;
    let mut out = T::Struct(vec![
        (1, T::I32(kind)),
        (2, T::I32(size)),
        (3, T::I32(size)),
        (header_field, header),
    ])
    .bytes();
    out.extend_from_slice(data);
    out
}

/// A plain dictionary page that claims `num_values` values over `data`.
#[cfg(unix)]
pub(crate) fn dictionary_page(num_values: i32, data: &[u8]) -> Vec<u8> {
    let header = T::Struct(vec![(1, T::I32(num_values)), (2, T::I32(PLAIN))]);
    page(DICTIONARY_PAGE, 7, header, data)
}

/// A plain version 1 data page of a required column, holding `num_values` values in `data`.
#[cfg(unix)]
pub(crate) fn data_page(num_values: i32, data: &[u8]) -> Vec<u8> {
    let header = T::Struct(vec![
        (1, T::I32(num_values)),
        (2, T::I32(PLAIN)),
        (3, T::I32(RLE)),
        (4, T::I32(RLE)),
    ]);
    page(DATA_PAGE, 5, header, data)
}

/// The column chunk of one leaf in one row group.
pub(crate) struct Chunk {
    pub(crate) physical: i32,
    /// The leaf path in the schema.
    pub(crate) path: Vec<String>,
    /// The page headers and data, in file order.
    pub(crate) pages: Vec<u8>,
    /// Whether the chunk starts with a dictionary page.
    pub(crate) dictionary: bool,
}

impl Chunk {
    /// A chunk of the top-level column `name` holding `pages`.
    #[cfg(unix)]
    pub(crate) fn of(name: &str, physical: i32, pages: Vec<u8>) -> Chunk {
        Chunk {
            physical,
            path: vec![name.to_owned()],
            pages,
            dictionary: false,
        }
    }
}

/// A Parquet file of the schema elements `schema` (root first), whose footer claims `rows`
/// rows, and whose row groups each claim a row count and hold one chunk per leaf.
pub(crate) fn file(schema: Vec<T>, rows: i64, groups: Vec<(i64, Vec<Chunk>)>) -> Vec<u8> {
    let mut out = b"PAR1".to_vec();
    let mut row_groups = Vec::with_capacity(groups.len());
    for (group_rows, chunks) in groups {
        let mut columns = Vec::with_capacity(chunks.len());
        let mut total = 0i64;
        for chunk in chunks {
            let offset = out.len() as i64;
            let len = chunk.pages.len() as i64;
            total += len;
            out.extend_from_slice(&chunk.pages);
            let mut meta = vec![
                (1, T::I32(chunk.physical)),
                (2, T::List(I32, vec![T::I32(PLAIN)])),
                (
                    3,
                    T::List(
                        BINARY,
                        chunk
                            .path
                            .iter()
                            .map(|p| T::Bin(p.clone().into_bytes()))
                            .collect(),
                    ),
                ),
                (4, T::I32(0)),
                (5, T::I64(group_rows)),
                (6, T::I64(len)),
                (7, T::I64(len)),
                (9, T::I64(offset)),
            ];
            if chunk.dictionary {
                meta.push((11, T::I64(offset)));
            }
            columns.push(T::Struct(vec![(2, T::I64(offset)), (3, T::Struct(meta))]));
        }
        row_groups.push(T::Struct(vec![
            (1, T::List(STRUCT, columns)),
            (2, T::I64(total)),
            (3, T::I64(group_rows)),
        ]));
    }
    let footer = T::Struct(vec![
        (1, T::I32(1)),
        (2, T::List(STRUCT, schema)),
        (3, T::I64(rows)),
        (4, T::List(STRUCT, row_groups)),
    ])
    .bytes();
    out.extend_from_slice(&footer);
    out.extend_from_slice(&(footer.len() as u32).to_le_bytes());
    out.extend_from_slice(b"PAR1");
    out
}

/// Limits of a guarded test's child process.
#[cfg(unix)]
pub(crate) struct Limits {
    /// Address space, in GiB.
    pub(crate) memory_gib: u64,
    /// CPU time, in seconds.
    pub(crate) cpu_seconds: u64,
    /// Wall-clock time, in seconds, which also catches a child blocked without using the CPU.
    pub(crate) wall_seconds: u64,
}

/// The environment variable that tells a child process which guarded test to run in place.
#[cfg(unix)]
const GUARDED: &str = "OPENMVG_IO_GUARDED_TEST";

/// Run `body` as the test `test` of `module` (pass `module_path!()`) in a child process of
/// this test binary under `limits`, and fail unless the child passes. The child runs the same
/// test, which then calls `body` directly, with its temporary files in a directory this
/// process removes. Skipped, with a note, where `sh` is unavailable.
#[cfg(unix)]
pub(crate) fn guarded(module: &str, test: &str, limits: Limits, body: impl FnOnce()) {
    let module = module.split_once("::").map_or(module, |(_, rest)| rest);
    let name = format!("{module}::{test}");
    if std::env::var(GUARDED).is_ok_and(|running| running == name) {
        body();
        return;
    }
    let exe = std::env::current_exe().unwrap();
    let scratch = tempfile::tempdir().unwrap();
    let log = scratch.path().join("child.log");
    let output = std::fs::File::create(&log).unwrap();
    let spawned = Command::new("sh")
        .arg("-c")
        .arg(r#"ulimit -c 0 && ulimit -v "$1" && ulimit -t "$2" && shift 2 && exec "$@""#)
        .arg("sh")
        .arg((limits.memory_gib << 20).to_string())
        .arg(limits.cpu_seconds.to_string())
        .arg(exe)
        .args([name.as_str(), "--exact", "--nocapture", "--test-threads=1"])
        .env(GUARDED, &name)
        // The child's temporary files go in this directory, which is removed even when the
        // child is killed or aborts.
        .env("TMPDIR", scratch.path())
        .stdin(Stdio::null())
        .stdout(output.try_clone().unwrap())
        .stderr(output)
        .spawn();
    let mut child = match spawned {
        Ok(child) => child,
        Err(error) => {
            eprintln!("skipped {name}: cannot run sh: {error}");
            return;
        }
    };
    let deadline = Instant::now() + Duration::from_secs(limits.wall_seconds);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break Some(status);
        }
        if Instant::now() > deadline {
            child.kill().unwrap();
            child.wait().unwrap();
            break None;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let log = std::fs::read_to_string(&log).unwrap_or_default();
    match status {
        None => panic!(
            "{name} did not finish within {} s:\n{log}",
            limits.wall_seconds
        ),
        Some(status) => assert!(
            status.success() && log.contains("test result: ok. 1 passed"),
            "{name} failed in its child process ({status}) under {} GiB and {} s of CPU:\n{log}",
            limits.memory_gib,
            limits.cpu_seconds
        ),
    }
}

/// Write `bytes` to `<root>/<name>.parquet`.
pub(crate) fn put(root: &Path, name: &str, bytes: &[u8]) {
    std::fs::write(root.join(format!("{name}.parquet")), bytes).unwrap();
}

/// Make a FIFO at `path` with the `mkfifo` program; false where it is unavailable.
#[cfg(unix)]
pub(crate) fn mkfifo(path: &Path) -> bool {
    Command::new("mkfifo")
        .arg(path)
        .status()
        .is_ok_and(|status| status.success())
}
