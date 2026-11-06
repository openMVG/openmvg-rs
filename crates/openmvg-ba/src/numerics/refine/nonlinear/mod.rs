// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The Levenberg-Marquardt loop, its damping controller, loss schedule and progress records.

mod continuation;
mod controller;
mod levenberg_marquardt;
mod progress;
#[cfg(feature = "faer")]
mod run_state;

#[cfg(feature = "faer")]
pub(crate) use continuation::Stage;
pub(crate) use continuation::{final_stage_index, stages};
#[cfg(feature = "faer")]
pub use controller::DEFAULT_INITIAL_DAMPING;
pub use controller::NielsenController;
pub use levenberg_marquardt::{LmProblem, LmSolution, minimize};
pub use progress::{RefinementProgress, StepRejection, StepRejections};
#[cfg(feature = "faer")]
pub use run_state::LmRunState;
