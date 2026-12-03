// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A solve on noisy data stops once its reductions fall below the cost's sensitivity to the
//! rounding of the measurements.
//!
//! With a cost tolerance below the rounding of the cost, the gain test at the minimum rejects the
//! steps whose reductions rounding makes negative. Without a reduction floor, such a solve runs on
//! until a run of rejections damps its step to nothing, and a solve restarted at its minimum
//! stalls on rejected steps until its iteration budget runs out.

use super::super::*;
use super::fixture::{Fixture, fixture};
use crate::numerics::refine::{ConvergenceCriteria, ConvergenceCriterion, Loss, RefinementStatus};

/// The fixture with 0.08 px of deterministic noise on every observation but camera 0's.
fn noisy_fixture() -> Fixture {
    let mut fixture = fixture(16, 128, 6);
    for (index, observation) in fixture.observations.iter_mut().enumerate() {
        if observation.camera != 0 {
            observation.point[0] += 0.08 * (0.17 * index as f64).sin();
            observation.point[1] += 0.08 * (0.23 * index as f64).cos();
        }
    }
    fixture
}

#[test]
fn a_solve_below_the_rounding_of_its_cost_stops_at_the_reduction_floor() {
    let fixture = noisy_fixture();
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    // A relative cost tolerance of 1e-15 is below the rounding of a cost summed over 768
    // observations.
    let options = Options {
        max_iterations: 60,
        loss: Loss::L2,
        convergence: ConvergenceCriteria::new(1e-10, 1e-8, 1e-15),
    };
    let mut minima = Vec::new();
    for workspace_options in [
        SparseWorkspaceOptions::direct_with_assembly(
            SparsePointBackSubstitution::Cached,
            DirectSchurAssembly::Serial,
        ),
        SparseWorkspaceOptions::iterative_schur(IterativeSchurOptions::new()),
    ] {
        let mut workspace = SparseWorkspace::try_new(
            SparseTopology::calibrated(fixture.poses.len(), measurements, gauge),
            workspace_options,
        )
        .expect("fixture topology is valid");
        let (mut poses, mut points) = (fixture.poses.clone(), fixture.points.clone());
        let mut solve = || {
            refine_ba_multi_view_sparse(
                &mut poses,
                &mut points,
                measurements,
                gauge,
                &mut workspace,
                options,
                NoiseModel::Unit,
            )
            .expect("the fixture solves")
        };
        let report = solve();
        assert_eq!(
            report.status,
            RefinementStatus::Converged(ConvergenceCriterion::Cost),
            "{report:#?}"
        );
        assert!(report.iteration_count <= 16, "{report:#?}");
        // Restarted at its minimum, the solve stops within two steps.
        let minimum = report.final_cost;
        let report = solve();
        assert_eq!(
            report.status,
            RefinementStatus::Converged(ConvergenceCriterion::Cost),
            "{report:#?}"
        );
        assert!(report.iteration_count <= 2, "{report:#?}");
        assert!(report.final_cost <= minimum, "{report:#?}");
        minima.push(minimum);
    }
    // Both solvers stop at the same minimum, to 1e-12 of it.
    assert!(
        (minima[0] - minima[1]).abs() <= 1e-12 * minima[0],
        "{minima:?}"
    );
}
