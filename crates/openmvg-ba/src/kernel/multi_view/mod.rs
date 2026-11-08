// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Multi-view bundle adjustment for two or more views.
//!
//! ```text
//! ┌──────────────────────────────────────────────────────────────────────┐
//! │                 Multi-view bundle adjustment kernel                  │
//! └──────────────────────────────────────────────────────────────────────┘
//! Input: poses (R, t) per camera with X_camera = R X + t; points Xᵢ ∈ ℝ³;
//! point-major tracks; one 2-D residual per observation (rad or px); loss;
//! noise σ; scale gauge; the held coordinates (camera 0 under the uniform
//! charts, explicit per-camera masks otherwise); optional fixed blocks, priors
//!   │
//!   ▼
//! ┌──────────────────────────────────────────────────────────────────────┐
//! │ Step 1: Check the input                                              │
//! └──────────────────────────────────────────────────────────────────────┘
//! Finite poses with R ∈ SO(3), an identity anchor under the uniform charts,
//! 2 or more observations per free point under them, projectable points.
//! Failure: a typed error before any update.
//!   │
//!   ▼
//! ┌──────────────────────────────────────────────────────────────────────┐
//! │ Step 2: Linearize every track                                        │
//! └──────────────────────────────────────────────────────────────────────┘
//! Residual rᵢₖ ∈ ℝ², Jacobians J_p (2×3) and J_c (2×6 pose, +3 intrinsics),
//! √w = √(IRLS weight of ‖r‖/σ) / σ. Accumulate Vᵢ (3×3), gᵢ, Wᵢ, U, g_c.
//!   │
//!   ▼
//! ┌──────────────────────────────────────────────────────────────────────┐
//! │ Step 3: Eliminate the points (Schur complement)                      │
//! └──────────────────────────────────────────────────────────────────────┘
//! V̂ᵢ = Vᵢ + λ diag(Vᵢ),  S = U + λ diag(U) − Σᵢ Wᵢ V̂ᵢ⁻¹ Wᵢᵀ,
//! ĝ = g_c − Σᵢ Wᵢ V̂ᵢ⁻¹ gᵢ. S is D×D: D = 6(V−1) for V cameras with a free
//! scale gauge, 5 + 6(V−2) with a baseline gauge (no fixed blocks).
//!   │
//!   ▼
//! ┌──────────────────────────────────────────────────────────────────────┐
//! │ Step 4: Solve S δc = −ĝ                                              │
//! └──────────────────────────────────────────────────────────────────────┘
//! Exact sparse LLT with AMD ordering, or block-Jacobi PCG on S without
//! forming it, with an optional LLT fallback.
//!   │
//!   ▼
//! ┌──────────────────────────────────────────────────────────────────────┐
//! │ Step 5: Recover the points and retract                               │
//! └──────────────────────────────────────────────────────────────────────┘
//! The camera step shrinks so that no camera turns by more than 0.5 rad: its
//! rotation, its angle on the baseline sphere, or ‖δt‖ over its depth (the
//! geometric-mean distance to the points it observes).
//! δpᵢ = −V̂ᵢ⁻¹ (gᵢ + Wᵢᵀ δc). R ← exp(ω) R, t ← t + δt (S² chart for a
//! baseline camera), X ← X + δp, in world units: no step depends on a scene
//! scale. A point whose step is unusable keeps its position.
//!   │
//!   ▼
//! ┌──────────────────────────────────────────────────────────────────────┐
//! │ Step 6: Accept or reject (Nielsen gain ratio)                        │
//! └──────────────────────────────────────────────────────────────────────┘
//! ρ = actual / predicted cost reduction, the prediction counting the steps of
//! the points kept in place. ρ > 0 accepts and lowers λ, else λ grows. Stops
//! on gradient, step, relative cost, or the iteration budget; a step that kept
//! points in place giving up more than the cost tolerance stops nothing.
//! Otherwise the next iteration starts again at Step 2.
//!   │
//!   ▼
//! ┌──────────────────────────────────────────────────────────────────────┐
//! │ Step 7: Certify the final information                                │
//! └──────────────────────────────────────────────────────────────────────┘
//! Undamped reassembly: point-block conditioning, camera rank vs the gauge
//! nullity. Output: poses and points updated in place, plus a report with
//! status (Converged, MaxIterations, Stalled, Degenerate), costs, diagnostics.
//! ```
//!
//! # Problem and method
//!
//! The kernel minimizes `Σ ℓ(‖rᵢₖ‖/σᵢₖ)` over observations k of points i, plus
//! Gaussian prior terms `½‖L r‖²`, by Levenberg-Marquardt (LM) over poses and
//! points. `ℓ` is L2, Huber, or Cauchy; Cauchy starts with
//! `min(max_iterations/4, 5)` L2 iterations. `MultiViewMeasurements` picks the
//! residual: `Angular` and `AngularViews` (S² logarithm, radians),
//! `FixedPerspective` and `FixedPerspectiveViews` (fixed Core cameras, pixels);
//! each second variant is for views that share camera poses, optionally through
//! fixed sensors. `ScaleGauge::Free` leaves one null direction
//! in `S`, which the final check expects unless a fixed pose, a fixed point, or
//! a prior constrains scale; `FixedBaseline` puts one camera on SO(3) × S².
//!
//! The damping `λ` scales the pre-elimination diagonals of `U` and `Vᵢ`,
//! floored at `64 ε` times the maximum of each block of one unit: a camera's
//! rotation, its translation, an intrinsic group, a point. The predicted
//! reduction is that of the undamped model at the applied step, including the
//! constant that point elimination removes; the sparse path reads `S δc` from
//! one product, the materialized system for a direct step or the product PCG
//! leaves for an iterative one, so a truncated step is predicted exactly too. A
//! step with `ρ > 0` is accepted and sets `λ ← λ·max(1/3,
//! 1−(2ρ−1)³)`; a rejection multiplies `λ` by `ν`, which doubles per
//! consecutive rejection. `λ` starts at 1e-4 on both camera solvers. The stop
//! tests read the `gradient`, `step` and `relative_cost` tolerances of the
//! solve's `ConvergenceCriteria` in a scale-free form: the largest gradient
//! entry, divided by the square root of its diagonal curvature, at most
//! `gradient` times `√(2F)`, with `F` the cost (under L2, the largest cosine
//! between a Jacobian column and the residual at most `gradient`); the step's
//! Gauss-Newton energy `ΔᵀHΔ` at most `step²` times twice the cost; a reduction
//! at most `relative_cost` times the cost, or a cost at the rounding level of
//! the measurements.
//!
//! The sparse path runs one loop for calibrated and self-calibrating problems:
//! a calibrated problem is a self-calibrating one with no intrinsic block. They
//! differ in their variable layout, their execution estimates and the point work
//! their shards balance. Both certify the final rank by one test: the undamped
//! reduced system, scaled to a unit diagonal, must factor after a shift of
//! `64 ε D λmax`. `λmax` is an estimate, not a bound: a Lanczos iteration from a
//! fixed pseudo-random start approaches it from below, and falls more than 13%
//! short only for a start that a random draw picks with probability below 10⁻⁶.
//!
//! The retained solver applies `S x = U x − Σᵢ Wᵢ V̂ᵢ⁻¹ Wᵢᵀ x` point by point,
//! from cached `V̂ᵢ⁻¹ Wᵢᵀ` rows (`f64` or `f32`) or rows recomputed per
//! application, and preconditions with the block diagonal `B` of `S`. For
//! calibrated cameras it adds a coarse correction `N (NᵀSN)⁻¹ Nᵀ` on the seven
//! similarity motions `N` of the scene at the current poses, the slowest modes
//! of block Jacobi. A solve is accepted when the recomputed residual
//! `r = b−S x` is at most the tolerance (default 1e-2) relative to `b`: in the
//! block-Jacobi norm, `√(rᵀB⁻¹r / bᵀB⁻¹b)`, for calibrated cameras, which does
//! not depend on the camera units, and as `‖r‖/‖b‖` with intrinsic groups, each
//! translation entry times its camera's depth so that world units drop out.
//! Ordinary steps run at most `min(maximum_iterations, D)` iterations (default
//! 600). A rejected solve falls back to LLT when `direct_fallback` is set
//! (default). A step or cost stop with a residual above
//! `min(√relative_cost, 1e-6)` is confirmed by a tighter re-solve first.
//!
//! Covariance (`unstable-internals`) inverts the undamped information and sets
//! `Cov(Xᵢ) = Vᵢ⁻¹ + Vᵢ⁻¹ Wᵢᵀ S⁻¹ Wᵢ Vᵢ⁻¹`.
//!
//! # Failure modes
//!
//! Invalid input returns `MultiViewBundleAdjustmentError` before any update.
//! Inside the loop, a non-finite assembly, an unfactorable point block, a
//! Cholesky pivot at most `64 ε` times the largest diagonal, or a non-positive
//! PCG curvature rejects the iteration and raises `λ`. A point whose step would
//! put it on a camera center or outside a projection domain, or leave its block
//! with an eigenvalue ratio below that of a 1e-3 degree parallax, keeps its
//! previous position; the iteration is rejected only when the camera step
//! collapses a camera onto that position or leaves it unprojectable. A
//! sparse workspace may let weak blocking points leave instead: a point that
//! vetoes the step, or that a rejected step holds, and whose block's eigenvalue
//! ratio is at most 1e-5 leaves the objective, and the iteration re-linearizes
//! at the same state and `λ`. No accepted step in the final loss stage gives
//! `Stalled`. `Degenerate` means the final undamped system has a point block with
//! reciprocal condition number at most `3·64 ε`, or a camera rank other than
//! `D` minus the expected gauge nullity. With exact rank diagnostics off the
//! camera rank is unassessed (`NotAssessed` in the sparse report) and
//! `is_well_constrained` does not fail on it. Covariance returns
//! `FreeScaleGauge`, `CameraRankDeficient`, or `PointRankDeficient` instead of
//! a matrix.
//!
//! # Alternatives
//!
//! Two-view problems, such as an initial pair, use this kernel too: the gauge
//! holds the anchor and the baseline length, which leaves five camera unknowns.
//! Translation-only problems, distorted cameras included, use this kernel with
//! `CameraPoseVariables::TranslationOnly`, and
//! `probe_fixed_rotation_observability` checks their observability before the
//! solve. `self_calibration` adds focal length and radial coefficients as
//! variables. The native adjuster uses
//! the sparse path, where `LinearSolver::Auto` picks LLT when its memory
//! estimate fits four fifths of the budget (1 GiB default), cached retained PCG
//! first when it fits too and one factorization would cost more than 2 000
//! multiply-adds per cross-row column (8 000 with intrinsic groups), and
//! retained PCG when LLT does not fit. `Direct` forces LLT; `Iterative` forces
//! PCG with no LLT fallback, at tolerance 1e-2 for calibrated cameras and 1e-1
//! with intrinsic groups.

mod api;
#[cfg(any(test, feature = "unstable-internals"))]
mod covariance;
#[cfg(any(test, feature = "unstable-internals"))]
pub mod dense;
#[cfg(feature = "unstable-internals")]
mod evaluation;
mod factors;
mod model;
mod optimizer;
mod schur;
pub mod self_calibration;
#[cfg(feature = "faer")]
pub mod sparse;
#[cfg(feature = "unstable-internals")]
mod triangulation;
mod validation;

#[cfg(any(test, feature = "unstable-internals"))]
pub use api::MultiViewBundleAdjustmentDiagnostics;
pub use api::{
    AngularObservation, BundleAdjustmentBlock, CameraPoseVariables, MultiViewBundleAdjustmentError,
    MultiViewMeasurements, PixelObservation, ScaleGauge,
};
#[cfg(feature = "unstable-internals")]
pub use api::{
    CalibratedBundleAdjustmentProblem, MultiViewBundleAdjustmentEvaluation,
    MultiViewObservationResidual, MultiViewTrackClassification, MultiViewTrackDiagnostics,
    MultiViewTrackLifecycleEvaluation, MultiViewTrackLifecycleSummary,
    MultiViewTriangulationReport,
};
#[cfg(any(test, feature = "unstable-internals"))]
pub use factors::PosePrior;
#[cfg(feature = "unstable-internals")]
pub use factors::RadialIntrinsicPrior;
pub use factors::{BundleAdjustmentPriors, FixedVariableBlocks, PointPrior};
#[cfg(feature = "unstable-internals")]
pub use self_calibration::SelfCalibratingBundleAdjustmentProblem;
