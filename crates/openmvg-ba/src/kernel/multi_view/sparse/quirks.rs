// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Where calibrated and self-calibrating sparse solves differ numerically.
//!
//! Calibrated bundle adjustment is self-calibration with no intrinsic block, and one driver runs
//! both kinds. Each field here is a numerical difference between the kinds; the workspace gives
//! the driver its kind's set.
//!
//! The other differences live with what the workspace was built from:
//!
//! - one constructor body builds both kinds, each with its own layout (self-calibration fixes
//!   camera 0 implicitly), execution estimates and rank certificate: a direct calibrated
//!   workspace of at most 2048 coordinates certifies its rank on the dense spectrum, every other
//!   workspace by sparse LLT, and a self-calibrating one reserves the certificate's values at
//!   construction;
//! - the shards balance different point work: calibrated retained shards the observations and
//!   direct ones the unique cameras of each point, self-calibrating retained shards the cross
//!   rows and direct ones the observations; calibrated calls with fixed points, priors or a
//!   prior scale assemble serially;
//! - a self-calibrating solve checks its fixed-block masks against its lens groups before the
//!   rest of its topology, which a calibrated workspace checks at construction.

/// The numerical differences of one kind of sparse solve.
#[derive(Clone, Copy)]
pub(super) struct DriverQuirks {
    /// How a retained workspace forms its direct system, for an exact fallback step or the exact
    /// final assembly.
    pub(super) retained_direct: RetainedDirect,
}

impl DriverQuirks {
    pub(super) const CALIBRATED: Self = Self {
        retained_direct: RetainedDirect::ColumnOwned,
    };
    pub(super) const SELF_CALIBRATING: Self = Self {
        retained_direct: RetainedDirect::RetainedState,
    };
}

/// How a retained workspace forms its direct system.
#[derive(Clone, Copy)]
pub(super) enum RetainedDirect {
    /// With a pool and cached rows, column-owned: the fallback from the retained rows, the final
    /// system by the column-owned assembly; otherwise the fallback from the cached rows or, for
    /// recomputed rows, by a fresh serial assembly: calibrated.
    ColumnOwned,
    /// Serially: the fallback from the retained state, cached or recomputed rows, and the final
    /// system by scatter: self-calibrating.
    RetainedState,
}
