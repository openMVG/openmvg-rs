// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The versions this crate reads (§3.1): the current one, and every earlier one, which is
//! checked under its own rules and then upgraded in memory.
//!
//! ```text
//! "0.2"        table ───────────────────────────────────────────────────┐
//!                                                                        v
//! "0.1-draft"  table ──> 0.1-draft columns ──> hash as stored ──> upgrade ──> §4–§6 rules
//!                        (cameras.calibrated)                    (cameras.intrinsics_source)
//! ```
//!
//! Readers read the current version and every earlier one; writers write only the current one.
//! A read never rewrites a file. `0.1-draft` differs from `0.2` only in the `cameras` column
//! `calibrated`, a nullable BOOLEAN, which the upgrade turns into `intrinsics_source`:
//!
//! ```text
//! calibrated true   ->  calibration
//! calibrated false  ->  metadata
//! calibrated null   ->  null
//! SPHERICAL camera  ->  null, whatever calibrated says
//! ```
//!
//! A `0.1-draft` `cameras` table may already hold an extra column named `intrinsics_source`.
//! It is checked and hashed as an extra column, then replaced by the upgraded column.

use arrow_array::{Array, BinaryArray};

use super::FORMAT_VERSION;
use super::schema::{self, CAMERAS_0_1_DRAFT, LType, TableSpec};
use super::table::{Column, Table, Values};

/// A version of the specification that this crate reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Version {
    /// `0.1-draft`, whose cameras record `calibrated`.
    Draft01,
    /// `0.2`, the version this crate writes.
    V02,
}

impl Version {
    /// The version writers write.
    pub(crate) const CURRENT: Self = Self::V02;

    /// Every version this crate reads, the current one first.
    pub(crate) const READ: [Self; 2] = [Self::V02, Self::Draft01];

    /// The version named `name` in a manifest's `omvg` member.
    pub(crate) fn parse(name: &str) -> Option<Self> {
        Self::READ
            .into_iter()
            .find(|version| version.name() == name)
    }

    /// The name of this version in a manifest's `omvg` member.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Draft01 => "0.1-draft",
            Self::V02 => FORMAT_VERSION,
        }
    }

    /// The schema that a stored table `name` of this version follows.
    pub(crate) fn table_spec(self, name: &str) -> &'static TableSpec {
        match self {
            Self::Draft01 if name == "cameras" => &CAMERAS_0_1_DRAFT,
            Self::Draft01 | Self::V02 => schema::table_spec(name),
        }
    }

    /// The stored `table` of this version as the current version holds it. The table has
    /// passed the structural checks and its hash has been compared with the manifest.
    pub(crate) fn upgrade(self, table: Table) -> Table {
        match self {
            Self::Draft01 if table.name() == "cameras" => upgrade_cameras_0_1_draft(table),
            Self::Draft01 | Self::V02 => table,
        }
    }
}

/// Replace `calibrated` with `intrinsics_source`, in the same place among the columns. An extra
/// column named `intrinsics_source` gives way to the upgraded one, whatever it holds.
fn upgrade_cameras_0_1_draft(mut table: Table) -> Table {
    let models = table.values("model");
    let calibrated = table.values("calibrated");
    let sources: Vec<Option<&str>> = (0..table.rows)
        .map(|row| match calibrated {
            _ if models.and_then(|m| m.str(row)) == Some("SPHERICAL") => None,
            Some(Values::Boolean(flags)) if flags.is_valid(row) && flags.value(row) => {
                Some("calibration")
            }
            Some(Values::Boolean(flags)) if flags.is_valid(row) => Some("metadata"),
            _ => None,
        })
        .collect();
    let spec = schema::table_spec("cameras");
    let upgraded = Column {
        name: "intrinsics_source".to_owned(),
        ltype: LType::String,
        spec: spec.column("intrinsics_source"),
        values: Values::Bytes(
            sources
                .into_iter()
                .map(|source| source.map(str::as_bytes))
                .collect::<BinaryArray>(),
        ),
    };
    table.columns.retain(|c| c.name != "intrinsics_source");
    // A canonical table holds every column of its schema, `calibrated` included.
    if let Some(column) = table.columns.iter_mut().find(|c| c.name == "calibrated") {
        *column = upgraded;
    }
    table.spec = spec;
    table
}
