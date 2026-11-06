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
//!   rest of its topology, which a calibrated workspace checks at construction;
//! - the conditioning length follows explicit pose masks, not the kind: a solve with masks
//!   scales by the observed scene, every other solve by the whole scene.

use crate::kernel::multi_view::optimizer::limit_camera_step;
use crate::kernel::multi_view::sparse::workspace::SparseWorkspaceCore;

/// The numerical differences of one kind of sparse solve.
#[derive(Clone, Copy)]
pub(super) struct DriverQuirks {
    /// The damped model reduction of a camera step.
    pub(super) prediction: PredictionArm,
    /// The points the RMS of the point step averages over, for the step stop test.
    pub(super) point_rms: PointRms,
    /// The bound on the camera step before it is retracted.
    pub(super) step_bound: StepBound,
    /// How a retained workspace forms its direct system, for an exact fallback step or the exact
    /// final assembly.
    pub(super) retained_direct: RetainedDirect,
}

impl DriverQuirks {
    pub(super) const CALIBRATED: Self = Self {
        prediction: PredictionArm::QuadraticForm,
        point_rms: PointRms::FreePoints,
        step_bound: StepBound::CameraBlocks,
        retained_direct: RetainedDirect::ColumnOwned,
    };
    pub(super) const SELF_CALIBRATING: Self = Self {
        prediction: PredictionArm::HalfGradient,
        point_rms: PointRms::AllPoints,
        step_bound: StepBound::Unbounded,
        retained_direct: RetainedDirect::RetainedState,
    };
}

/// How a driver forms the damped model reduction `c_p - q(s)` of a camera step `s`.
#[derive(Clone, Copy)]
pub(super) enum PredictionArm {
    /// `c_p - g^T s - 1/2 s^T S s`, with the quadratic form of the materialized system for a
    /// direct step, and the retained operator applied to `s` again for an iterative one, whose
    /// cached rows also give `c_p`: calibrated.
    QuadraticForm,
    /// `c_p - 1/2 g^T s` for a direct step, exact when `S s = -g`, and the product `S s` that
    /// PCG leaves for an iterative one: self-calibrating.
    HalfGradient,
}

/// The points the point-step RMS averages over.
#[derive(Clone, Copy)]
pub(super) enum PointRms {
    /// The free points, counted as at least one: calibrated.
    FreePoints,
    /// Every point, fixed ones included: self-calibrating.
    AllPoints,
}

impl PointRms {
    /// The RMS denominator for `point_count` points, `fixed_points` marking the fixed ones.
    pub(super) fn denominator(self, fixed_points: &[bool], point_count: usize) -> f64 {
        match self {
            Self::FreePoints => {
                let fixed = fixed_points.iter().filter(|&&fixed| fixed).count();
                point_count.saturating_sub(fixed).max(1) as f64
            }
            Self::AllPoints => point_count as f64,
        }
    }
}

/// How a driver bounds its camera step before it retracts it.
#[derive(Clone, Copy)]
pub(super) enum StepBound {
    /// Shrink the whole step so that no camera block exceeds norm 0.5 ([`limit_camera_step`]):
    /// calibrated.
    CameraBlocks,
    /// No bound beyond the gain ratio: self-calibrating.
    Unbounded,
}

impl StepBound {
    /// Bound `core.step`, the step of `camera_count` cameras.
    pub(super) fn apply(self, core: &mut SparseWorkspaceCore, camera_count: usize) {
        match self {
            Self::CameraBlocks => limit_camera_step(
                &mut core.step,
                core.layout.camera_offsets(),
                core.layout.camera_dimensions(),
                camera_count,
            ),
            Self::Unbounded => {}
        }
    }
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
