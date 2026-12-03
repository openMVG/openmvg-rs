// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Sparse Schur Levenberg-Marquardt for multi-view bundle adjustment, with an exact `faer` LLT
//! or a matrix-free PCG camera solve.
//!
//! ```text
//! Input: a SparseTopology (cameras, tracks, gauge, fixed blocks, pose charts, intrinsic
//! groups), SparseWorkspaceOptions; then per solve the poses, points, lenses, priors, noise
//!   │
//!   ▼
//! Step 1: Build the workspace once (SparseWorkspace::try_new)
//!   layout of the reduced camera system, its pattern and symbolic factor;
//!   Auto picks direct LLT, cached or recomputed retained PCG from a memory budget
//!   │
//!   ▼
//! Step 2: Check the input in a fixed order; an error changes nothing
//!   │
//!   ▼
//! Step 3: For each LM iteration of each loss stage (Cauchy: L2 first)
//!   assemble    linearize every track, eliminate its point: S = U − Σ W V̂⁻¹ Wᵀ, ĝ
//!   stop?       gradient test, or a cost at the rounding floor (final stage only)
//!   solve       S δc = −ĝ by sparse LLT, or by PCG with an LLT fallback
//!   candidate   bound and retract the cameras; each free point takes its
//!               conditional step δp = −V̂⁻¹ (g + Wᵀ δc) or stays where it is
//!   gain ratio  ρ = actual / model reduction: accept and lower λ, or reject and raise it
//!   stop?       step or cost test on the step (final stage only)
//!   blocked?    a weak point that vetoes or holds back the step leaves the
//!               objective, and the iteration re-linearizes (opt-in)
//!   │
//!   ▼
//! Step 4: Return the end, unless it costs more in the final loss than the input
//!   (with deactivation, than the iterate before the first point left)
//!   │
//!   ▼
//! Step 5: Undamped f64 reassembly: point conditioning and camera rank certificate
//! Output: poses, points and lenses in place, SparseBundleAdjustmentReport
//! ```
//!
//! The method, the damping rule and the residual models are those of the
//! [multi-view kernel](super); this module holds the sparse implementation. Eliminating every point
//! block `Vᵢ` (3×3) leaves the reduced camera system `S`, one block per camera pose, intrinsic
//! group and free sensor, coupled wherever a point sees two of them. `S` is small next to the
//! full system and as sparse as the covisibility of the cameras, so it is factored, or applied,
//! once per iteration; the points come back by back-substitution.
//!
//! # Workspace and camera solvers
//!
//! A [`SparseWorkspace`] belongs to one topology and is reused across solves: a solve with
//! another topology returns [`SparseBundleAdjustmentError::TopologyMismatch`]. Construction
//! allocates the selected solver's storage; [`SparseWorkspace`] lists what stays lazy. Its
//! options select how `S δc = −ĝ` is solved:
//!
//! - direct: `S` is materialized and factored by sparse LLT with AMD ordering, exact at every
//!   step, at the memory cost of the factor's fill;
//! - retained (iterative): PCG applies `S` point by point from cached `V̂⁻¹ Wᵀ` rows, `f64` or
//!   `f32`, or from rows recomputed per product, and stops at a relative residual
//!   ([`IterativeSchurOptions`]); a failed solve falls back to LLT at the same damping, or
//!   rejects the step;
//! - Auto ([`SparseWorkspaceOptions::Auto`]) picks once at construction: LLT when its estimate
//!   fits four fifths of the budget, retained PCG when it does not, or when one factorization
//!   costs more multiply-adds per cross-row column than a fixed frontier, measured on paired
//!   timings of both solvers (`execution_policy`). [`SparseExecutionDecision`] records the
//!   choice, which reads the topology alone and so is the same on every host.
//!
//! For a given configuration, parallel phases split the work by topology and reduce in a fixed
//! order, so the result does not depend on the thread count.
//!
//! # Stopping
//!
//! The stop tests do not depend on coordinate units, residual scale or gauge: the largest
//! column-scaled gradient entry against `√(2F)`, with `F` the cost (under L2, the largest cosine
//! between a Jacobian column and the residual), the step's Gauss-Newton energy against the cost,
//! and the cost reduction against the cost. A cost floor, the cost of residuals at the rounding
//! level of the measurements, keeps them meaningful on exact data (`stop`). A step that met the
//! step or cost test with a loose PCG residual is confirmed by a tighter solve first.
//!
//! # Point deactivation
//!
//! A point whose block is nearly singular can veto every camera step (its conditional step is
//! inadmissible) or hold it back. With [`SparseWorkspace::with_point_deactivation`], such a
//! point leaves the objective instead of raising the damping, and the caller reads it from
//! [`SparseWorkspace::deactivated_points`] to quarantine it (`deactivation`).

#![cfg_attr(not(test), deny(clippy::expect_used, clippy::unwrap_used))]

mod api;
mod assembly;
mod calibrated;
mod camera_step;
mod candidate;
mod covariance;
mod deactivation;
mod direct;
mod direct_assembly;
mod direct_assembly_policy;
mod direct_materialization;
mod driver;
mod execution_policy;
mod parallel;
mod pcg;
mod prediction;
mod retained;
mod self_calibration;
mod stop;
#[cfg(test)]
mod tests;
mod workspace;

#[cfg(any(test, feature = "unstable-internals", feature = "parallel"))]
pub use api::RetainedSchurMatvec;
#[cfg(feature = "unstable-internals")]
pub use api::SparseCameraSolver;
pub use api::{
    DirectSchurAssembly, IterativeSchurOptions, SparseBundleAdjustmentError,
    SparseBundleAdjustmentReport, SparseCameraRankAssessment, SparseExecutionBackend,
    SparseExecutionDecision, SparsePointBackSubstitution, SparseWorkspaceMemoryBudget,
    SparseWorkspaceOptions,
};
#[cfg(feature = "unstable-internals")]
pub use api::{
    RetainedCrossPrecision, SparseBundleAdjustmentDiagnostics, SparseCameraSolveQuality,
    SparseExecutionReason,
};
#[cfg(any(test, feature = "unstable-internals"))]
pub use calibrated::refine_ba_multi_view_sparse;
pub use calibrated::refine_ba_multi_view_sparse_with_factors;
pub use covariance::SparseBundleAdjustmentCovarianceError;
pub(crate) use covariance::SparseIntrinsicMarginalCovariance;
pub(crate) use covariance::intrinsic_marginal_covariances_self_calibrating_grouped_sparse;
#[cfg(feature = "unstable-internals")]
pub use covariance::{
    SparseBundleAdjustmentMarginalCovariances, SparseCameraMarginalCovariance,
    SparsePointMarginalCovariance,
};
#[cfg(any(test, feature = "unstable-internals"))]
pub use covariance::{
    selected_marginal_covariances_ba_multi_view_sparse,
    selected_marginal_covariances_ba_multi_view_sparse_with_factors,
};
pub use self_calibration::refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors;
pub use workspace::{SparseTopology, SparseWorkspace};

#[cfg(any(test, feature = "unstable-internals"))]
pub use super::super::RelativePose;
#[cfg(any(test, feature = "unstable-internals"))]
pub use super::{BundleAdjustmentPriors, FixedVariableBlocks, MultiViewMeasurements, ScaleGauge};
#[cfg(feature = "unstable-internals")]
pub use super::{CalibratedBundleAdjustmentProblem, MultiViewBundleAdjustmentError};

#[cfg(test)]
use super::{model::ObservationModel, optimizer, schur::GaugeState};
#[cfg(test)]
use crate::numerics::refine::{Loss, NoiseModel, Options};
#[cfg(test)]
use assembly::assemble_sparse;
#[cfg(test)]
use camera_step::materialize_retained_schur;
#[cfg(test)]
use direct::certify_camera_rank;
#[cfg(test)]
use retained::RecomputedSchurContext;
