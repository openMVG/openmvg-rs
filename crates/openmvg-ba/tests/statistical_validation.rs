// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Reproducible statistical acceptance tests: the linearized covariance of self-calibrating BA,
//! from a test-local oracle, must match the empirical error distribution of repeated noisy
//! refinements.

#[path = "statistical_validation/ba_common.rs"]
mod ba_common;
#[path = "statistical_validation/ba_self_calibration.rs"]
mod ba_self_calibration;
#[path = "statistical_validation/common.rs"]
mod common;
#[path = "support/covariance_oracle.rs"]
mod covariance_oracle;
