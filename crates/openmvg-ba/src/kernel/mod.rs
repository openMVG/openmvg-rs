// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Structure-exploiting bundle adjustment kernels.
//!
//! Bundle adjustment (BA) refines camera poses, 3D points and, optionally, intrinsics so that
//! every point reprojects close to its observations. These kernels solve that problem with
//! Levenberg-Marquardt on the reduced camera system; the native adjuster lowers a
//! `BundleProblem` onto them.
//!
//! # Observation model
//!
//! A pose maps a world point to the camera frame, `X_camera = R X_world + t`. Each observation
//! then gives one 2D residual, in one of two spaces:
//!
//! - Angular: the observed bearing `b` and the predicted direction `X_camera / ‖X_camera‖` are
//!   unit vectors, and the residual is the logarithm of the prediction on the sphere at `b`,
//!   written in a tangent basis of `b`. Its norm is the angle between the two rays, in radians.
//! - Pixel: the camera point goes through a lens to a pixel, and the residual is
//!   `predicted − observed` in pixels. A fixed lens is an `openmvg-core` camera (pinhole,
//!   Brown-Conrady, fisheye or spherical) and projects in its own domain; a spherical residual
//!   takes the shorter way around the image, because longitude is periodic. A self-calibrating
//!   lens is the centered radial model `u = f (1 + k1 r² + k2 r⁴) (X/Z, Y/Z)`, refined in
//!   `(log f, k1, k2)`.
//!
//! # Schur complement
//!
//! The Gauss-Newton normal equations couple cameras and points, but no point couples to another
//! point, so the point block `V` is block diagonal with one 3×3 block per point:
//!
//! ```text
//!            cameras    points
//!          ┌─────────┬─────────────┐ ┌────┐     ┌─────┐
//! cameras  │    U    │      W      │ │ δc │     │ g_c │
//!          ├─────────┼─────────────┤ ├────┤ = − ├─────┤
//! points   │   Wᵀ    │ diag(V₁…Vₙ) │ │ δp │     │ g_p │
//!          └─────────┴─────────────┘ └────┘     └─────┘
//!
//! Step 1: invert each damped 3×3 Vᵢ                   (n small inverses)
//! Step 2: S = U − W V⁻¹ Wᵀ,  ĝ = g_c − W V⁻¹ g_p        (reduced camera system)
//! Step 3: solve S δc = −ĝ                             (Cholesky or PCG)
//! Step 4: δpᵢ = −Vᵢ⁻¹ (g_pᵢ + Wᵢᵀ δc)                  (back-substitution per point)
//! ```
//!
//! `S` has one row per free camera coordinate, far fewer than the points', and its sparsity is
//! the covisibility of the cameras. A point whose block is singular or badly conditioned cannot
//! be eliminated: it sits on a camera center or is seen without parallax, and the kernels hold it
//! in place, take it out of the objective, or report it as weak. `multi_view` documents the full
//! loop.
//!
//! The solvers are compiled only for the native adjuster (`faer`) or the validation surface
//! (`unstable-internals`). Without either feature only the projection and point-block helpers
//! used by [`crate::Solution::weak_points`] remain.

#[cfg(any(feature = "faer", feature = "unstable-internals"))]
mod camera;
#[cfg(feature = "faer")]
mod fixed_rotation;
#[cfg(any(feature = "faer", feature = "unstable-internals"))]
pub mod multi_view;
mod point_block;
mod point_geometry;
mod projection;

#[cfg(any(feature = "faer", feature = "unstable-internals"))]
pub use camera::RelativePose;
#[cfg(all(feature = "faer", feature = "unstable-internals"))]
pub use fixed_rotation::FixedRotationError;
#[cfg(feature = "faer")]
pub use fixed_rotation::{
    FixedRotationGauge, FixedRotationIntrinsics, FixedRotationObservabilityProbe,
    FixedRotationObservabilityProbeOptions, FixedRotationObservation, FixedRotationProbeReason,
    FixedRotationProbeStatus, FixedRotationProblem, probe_fixed_rotation_observability,
};
pub(crate) use point_block::{POINT_BLOCK_QUARANTINE_RCOND, point_block_eigenvalue_ratio};
pub(crate) use point_geometry::{TrackGeometry, scene_length};
pub(crate) use projection::{angular_projection, pixel_residual};
