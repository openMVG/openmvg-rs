// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Retained Schur representation regression tests.

use super::super::*;
use super::fixture::fixture;
#[cfg(feature = "parallel")]
use crate::kernel::multi_view::{PointPrior, PosePrior};

/// A direct step of a retained workspace solves the system its retained state gives: cached rows,
/// serially or column-owned on a pool, and rows recomputed at the state, serially or with shards,
/// all give the fresh direct system at the same state and damping.
#[test]
fn retained_materialization_matches_direct_schur() {
    let fixture = fixture(8, 96, 5);
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let model = ObservationModel::from(measurements);
    let matvecs = [
        RetainedSchurMatvec::Fused,
        RetainedSchurMatvec::Recomputed,
        #[cfg(feature = "parallel")]
        RetainedSchurMatvec::PointMajorParallel { threads: 2 },
        #[cfg(feature = "parallel")]
        RetainedSchurMatvec::RecomputedParallel { threads: 2 },
    ];
    for (matvec, damping) in matvecs
        .into_iter()
        .flat_map(|matvec| [0.0, 1e-4, 0.3].map(|damping| (matvec, damping)))
    {
        let mut direct = SparseWorkspace::try_new(
            SparseTopology::calibrated(fixture.poses.len(), measurements, gauge),
            SparseWorkspaceOptions::default(),
        )
        .expect("direct topology is valid");
        let mut retained = SparseWorkspace::try_new(
            SparseTopology::calibrated(fixture.poses.len(), measurements, gauge),
            SparseWorkspaceOptions::iterative_schur(
                IterativeSchurOptions::new().with_matvec(matvec),
            ),
        )
        .expect("retained topology is valid");
        let gauge_state = GaugeState::new(gauge, &fixture.poses);
        let direct_assembly = assemble_sparse(
            model,
            &fixture.poses,
            &fixture.points,
            gauge_state,
            Loss::L2,
            NoiseModel::Unit,
            damping,
            false,
            FixedVariableBlocks::NONE,
            BundleAdjustmentPriors::NONE,
            &mut direct,
        );
        let retained_assembly = assemble_sparse(
            model,
            &fixture.poses,
            &fixture.points,
            gauge_state,
            Loss::L2,
            NoiseModel::Unit,
            damping,
            true,
            FixedVariableBlocks::NONE,
            BundleAdjustmentPriors::NONE,
            &mut retained,
        );
        assert!(direct_assembly.valid && retained_assembly.valid);
        let context = RecomputedSchurContext {
            model,
            poses: &fixture.poses,
            points: &fixture.points,
            gauge: gauge_state,
            loss: Loss::L2,
            noise: NoiseModel::Unit,
            inactive_points: &[],
        };
        assert!(
            materialize_retained_schur(context, &mut retained)
                .expect("direct fallback storage is available")
        );

        let matrix_scale = maximum_absolute_value(&direct.core.values);
        let matrix_error = maximum_absolute_difference(&direct.core.values, &retained.core.values)
            / matrix_scale.max(f64::MIN_POSITIVE);
        let gradient_scale = maximum_absolute_value(&direct.core.gradient);
        let gradient_error =
            maximum_absolute_difference(&direct.core.gradient, &retained.core.gradient)
                / gradient_scale.max(f64::MIN_POSITIVE);
        assert!(
            matrix_error < 1e-12,
            "{matvec:?} damping={damping} error={matrix_error:e}"
        );
        assert!(
            gradient_error < 2e-14,
            "{matvec:?} damping={damping} error={gradient_error:e}"
        );
    }
}

/// At the damping of a failed retained attempt, a retained workspace retries with a direct step
/// from its retained state: the step of a direct workspace at the same state and damping.
#[test]
fn a_retained_retry_takes_the_direct_step_of_its_retained_state() {
    use super::super::camera_step::{
        CameraStep, CameraStepOutcome, solve_camera_step, solve_direct_camera_step,
    };
    let fixture = fixture(8, 96, 5);
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let model = ObservationModel::from(measurements);
    let gauge_state = GaugeState::new(gauge, &fixture.poses);
    let damping = 1e-3;
    let assemble = |options, retain_schur| {
        let mut workspace = SparseWorkspace::try_new(
            SparseTopology::calibrated(fixture.poses.len(), measurements, gauge),
            options,
        )
        .expect("fixture topology is valid");
        let assembly = assemble_sparse(
            model,
            &fixture.poses,
            &fixture.points,
            gauge_state,
            Loss::L2,
            NoiseModel::Unit,
            damping,
            retain_schur,
            FixedVariableBlocks::NONE,
            BundleAdjustmentPriors::NONE,
            &mut workspace,
        );
        assert!(assembly.valid);
        workspace
    };
    let mut direct = assemble(SparseWorkspaceOptions::default(), false);
    assert!(solve_direct_camera_step(&mut direct.core));
    let matvecs = [
        RetainedSchurMatvec::Fused,
        RetainedSchurMatvec::Recomputed,
        #[cfg(feature = "parallel")]
        RetainedSchurMatvec::PointMajorParallel { threads: 2 },
        #[cfg(feature = "parallel")]
        RetainedSchurMatvec::RecomputedParallel { threads: 2 },
    ];
    for matvec in matvecs {
        let mut retained = assemble(
            SparseWorkspaceOptions::iterative_schur(
                IterativeSchurOptions::new().with_matvec(matvec),
            ),
            true,
        );
        let context = RecomputedSchurContext {
            model,
            poses: &fixture.poses,
            points: &fixture.points,
            gauge: gauge_state,
            loss: Loss::L2,
            noise: NoiseModel::Unit,
            inactive_points: &[],
        };
        let outcome = solve_camera_step(context, &mut retained, false, None);
        assert!(
            matches!(outcome, CameraStepOutcome::Step(CameraStep::Direct)),
            "{matvec:?}"
        );
        let error = super::fixture::relative_norm_error(&retained.core.step, &direct.core.step);
        assert!(error < 1e-10, "{matvec:?} step error {error:e}");
    }
}

/// A single-use workspace frees its retained rows after the final assembly and reserves its factor
/// at the rank certificate, yet solves with the bits of a reusable workspace, twice: the second
/// solve allocates the rows again.
#[test]
fn a_single_use_workspace_solves_with_the_bits_of_a_reusable_one() {
    let mut fixture = fixture(16, 128, 6);
    for (index, observation) in fixture.observations.iter_mut().enumerate() {
        if observation.camera != 0 {
            observation.point[0] += 0.08 * (0.17 * index as f64).sin();
            observation.point[1] += 0.08 * (0.23 * index as f64).cos();
        }
    }
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let solve = |single_use: bool| {
        let mut workspace = SparseWorkspace::try_new(
            SparseTopology::calibrated(fixture.poses.len(), measurements, gauge),
            SparseWorkspaceOptions::iterative_schur(IterativeSchurOptions::new()),
        )
        .expect("fixture topology is valid");
        if single_use {
            workspace = workspace.single_use();
        }
        let runs: Vec<_> = (0..2)
            .map(|_| {
                let (mut poses, mut points) = (fixture.poses.clone(), fixture.points.clone());
                let report = refine_ba_multi_view_sparse(
                    &mut poses,
                    &mut points,
                    measurements,
                    gauge,
                    &mut workspace,
                    Options::default(),
                    NoiseModel::Unit,
                )
                .expect("the fixture solves");
                let bits: Vec<u64> = poses
                    .iter()
                    .flat_map(|pose| pose.rotation.iter().flatten().chain(&pose.translation))
                    .chain(points.iter().flatten())
                    .chain([&report.final_cost])
                    .map(|value| value.to_bits())
                    .collect();
                (bits, report.iteration_count, report.diagnostics.pose_rank)
            })
            .collect();
        let rows = workspace.core.point_inverse_cross_values.capacity_bytes();
        (runs, rows)
    };
    let (reusable, reusable_rows) = solve(false);
    let (single, single_rows) = solve(true);
    assert!(reusable_rows > 0);
    assert_eq!(
        single_rows, 0,
        "the rows are freed after the final assembly"
    );
    assert_ne!(single[0].2, SparseCameraRankAssessment::NotAssessed);
    assert_eq!(single, reusable);
}

/// The packed retained storage stays below an unpacked layout of 632 bytes per camera, 72 per
/// point and 48 per reduced dimension, plus the preconditioner's coarse space.
#[test]
fn packed_retained_storage_stays_below_the_unpacked_layout() {
    let camera_count = 32;
    let point_count = 128;
    let fixture = fixture(camera_count, point_count, 5);
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated(
            camera_count,
            measurements,
            ScaleGauge::FixedBaseline { camera: 1 },
        ),
        SparseWorkspaceOptions::iterative_schur(IterativeSchurOptions::new()),
    )
    .expect("retained topology is valid");
    let dimension = workspace.reduced_dimension();
    let unpacked_bytes = 632 * camera_count + 72 * point_count + 48 * dimension;
    // The coarse space holds the seven generators and their products with S.
    let coarse_bytes = 2 * 7 * std::mem::size_of::<f64>() * dimension;
    assert!(workspace.retained_schur_bytes() < unpacked_bytes + coarse_bytes);
}

/// A PCG step that misses its tolerance falls back to a direct step from the retained state. A
/// recomputed workspace retains no Schur rows, so its fallback recomputes them at the current
/// state, serially: the column-owned materializer reads cached rows and would reject every
/// fallback step. Neither the problem size nor the thread count matters.
#[cfg(feature = "parallel")]
#[test]
fn recomputed_parallel_schur_takes_its_direct_fallback() {
    let fixture = fixture(8, 96, 5);
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let (mut poses, mut points) = (fixture.poses.clone(), fixture.points.clone());
    let mut workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated(poses.len(), measurements, gauge),
        SparseWorkspaceOptions::iterative_schur(
            IterativeSchurOptions::new()
                .with_matvec(RetainedSchurMatvec::RecomputedParallel { threads: 2 })
                .with_maximum_iterations(1)
                .with_relative_tolerance(1e-14)
                .with_exact_camera_rank_diagnostics(false),
        ),
    )
    .expect("fixture topology is valid");

    let report = refine_ba_multi_view_sparse(
        &mut poses,
        &mut points,
        measurements,
        gauge,
        &mut workspace,
        Options::l2(1),
        NoiseModel::Unit,
    )
    .expect("a rejected fallback is not an error");

    assert!(report.direct_fallback_steps > 0, "{report:#?}");
    assert_eq!(report.unavailable_direct_fallback_steps, 0, "{report:#?}");
}

/// A self-calibrating workspace with a pool falls back from a rejected PCG step to the system its
/// cached rows give, column-owned on the pool, with the same bits on 2 and 4 threads.
#[cfg(feature = "parallel")]
#[test]
fn self_calibrating_pool_takes_its_column_owned_fallback() {
    use crate::kernel::multi_view::self_calibration::{RadialCamera, SelfCalibratingMeasurements};
    use crate::kernel::multi_view::sparse::api::RetainedCrossPrecision;
    let fixture = fixture(8, 96, 5);
    let measurements = SelfCalibratingMeasurements::new(&fixture.observations, &fixture.offsets);
    let camera_to_group = [0, 0, 1, 1, 0, 1, 0, 1];
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let solve = |precision, threads| {
        let (mut poses, mut points) = (fixture.poses.clone(), fixture.points.clone());
        let mut groups = [
            RadialCamera::new(500.0, 0.01, -0.001),
            RadialCamera::new(510.0, -0.01, 0.001),
        ];
        let mut workspace = SparseWorkspace::try_new(
            SparseTopology::grouped(
                poses.len(),
                groups.len(),
                &camera_to_group,
                measurements,
                gauge,
            ),
            SparseWorkspaceOptions::iterative_schur(
                IterativeSchurOptions::new()
                    .with_matvec(RetainedSchurMatvec::PointMajorParallel { threads })
                    .with_cross_precision(precision)
                    .with_maximum_iterations(1)
                    .with_relative_tolerance(1e-14)
                    .with_exact_camera_rank_diagnostics(false),
            ),
        )
        .expect("grouped fixture topology is valid");
        let operator_bytes = workspace.retained_schur_bytes();
        let report = refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors(
            &mut poses,
            &mut points,
            &mut [],
            &mut groups,
            &camera_to_group,
            measurements,
            gauge,
            FixedVariableBlocks::NONE,
            BundleAdjustmentPriors::NONE,
            &mut workspace,
            Options::l2(3),
            NoiseModel::Unit,
        )
        .expect("a forced fallback is not an error");
        assert!(report.direct_fallback_steps > 0, "{report:#?}");
        assert_eq!(report.unavailable_direct_fallback_steps, 0, "{report:#?}");
        // Without the exact rank assessment, only the fallback builds the materializer.
        assert!(workspace.retained_schur_bytes() > operator_bytes);
        let bits: Vec<u64> = poses
            .iter()
            .flat_map(|pose| pose.rotation.into_iter().flatten().chain(pose.translation))
            .chain(points.into_iter().flatten())
            .chain(
                groups
                    .iter()
                    .flat_map(|group| [group.focal, group.k1, group.k2]),
            )
            .map(f64::to_bits)
            .collect();
        (
            bits,
            report.final_cost.to_bits(),
            report.accepted_step_count,
            report.direct_fallback_steps,
            report.diagnostics,
        )
    };
    for precision in [RetainedCrossPrecision::F64, RetainedCrossPrecision::F32] {
        assert_eq!(solve(precision, 2), solve(precision, 4), "{precision:?}");
    }
}

/// A retained operator with cached rows on a pool reaches its exact systems through the
/// column-owned materializer, and the workspace budget counts it: construction builds it when the
/// rank certificate reads `f64` rows through it, and the budget counts it unallocated when only a
/// fallback step builds it, from `f32` rows. A solve then holds no more than the budget, with or
/// without forced fallbacks.
#[cfg(feature = "parallel")]
#[test]
fn a_solve_holds_no_more_than_the_budget_of_its_materializer() {
    use crate::kernel::multi_view::self_calibration::{RadialCamera, SelfCalibratingMeasurements};
    use crate::kernel::multi_view::sparse::api::RetainedCrossPrecision;
    let fixture = fixture(8, 96, 5);
    let measurements = SelfCalibratingMeasurements::new(&fixture.observations, &fixture.offsets);
    let camera_to_group = [0, 0, 1, 1, 0, 1, 0, 1];
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    for (precision, forced_fallback) in [
        (RetainedCrossPrecision::F64, true),
        (RetainedCrossPrecision::F64, false),
        (RetainedCrossPrecision::F32, true),
    ] {
        let options = IterativeSchurOptions::new()
            .with_matvec(RetainedSchurMatvec::PointMajorParallel { threads: 2 })
            .with_cross_precision(precision);
        let options = if forced_fallback {
            options
                .with_maximum_iterations(1)
                .with_relative_tolerance(1e-14)
        } else {
            options
        };
        let (mut poses, mut points) = (fixture.poses.clone(), fixture.points.clone());
        let mut groups = [
            RadialCamera::new(500.0, 0.01, -0.001),
            RadialCamera::new(510.0, -0.01, 0.001),
        ];
        let mut workspace = SparseWorkspace::try_new(
            SparseTopology::grouped(
                poses.len(),
                groups.len(),
                &camera_to_group,
                measurements,
                gauge,
            ),
            SparseWorkspaceOptions::iterative_schur(options),
        )
        .expect("grouped fixture topology is valid");
        let constructed_bytes = workspace.retained_schur_bytes();
        let report = refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors(
            &mut poses,
            &mut points,
            &mut [],
            &mut groups,
            &camera_to_group,
            measurements,
            gauge,
            FixedVariableBlocks::NONE,
            BundleAdjustmentPriors::NONE,
            &mut workspace,
            Options::l2(3),
            NoiseModel::Unit,
        )
        .expect("the grouped fixture solves");
        let case = format!("{precision:?}, forced fallback {forced_fallback}");
        assert_eq!(report.direct_fallback_steps > 0, forced_fallback, "{case}");
        assert!(
            report.solver_working_set_bytes <= report.execution_decision.budgeted_workspace_bytes(),
            "{case}: {} bytes held, {} budgeted",
            report.solver_working_set_bytes,
            report.execution_decision.budgeted_workspace_bytes()
        );
        // The f64 rows' final exact system and fallbacks read the materializer construction
        // built; f32 rows build it at their first fallback.
        assert_eq!(
            workspace.retained_schur_bytes() == constructed_bytes,
            precision == RetainedCrossPrecision::F64,
            "{case}"
        );
    }
}

/// The budget counts the direct storage a workspace allocates after construction, to the byte. A
/// direct workspace reserves it at construction. A calibrated retained workspace with the rank
/// certificate reserves its reduced values and factor at the first solve; one without the
/// certificate, calibrated or self-calibrating, builds the whole direct system at its first exact
/// step. Every solve, with exact steps forced or not, and with the point deactivation of native
/// calibrated solves, holds no more than its budget.
#[test]
fn a_solve_holds_no_more_than_the_budget_of_its_direct_storage() {
    use crate::kernel::multi_view::self_calibration::{RadialCamera, SelfCalibratingMeasurements};
    let fixture = fixture(8, 96, 5);
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let grouped = SelfCalibratingMeasurements::new(&fixture.observations, &fixture.offsets);
    let camera_to_group = [0, 0, 1, 1, 0, 1, 0, 1];
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let forced = |options: IterativeSchurOptions| {
        options
            .with_maximum_iterations(1)
            .with_relative_tolerance(1e-14)
    };
    let certified = IterativeSchurOptions::new();
    let fallback_only = certified.with_exact_camera_rank_diagnostics(false);
    let iterative = SparseWorkspaceOptions::iterative_schur;
    for (case, options, forced_fallback, self_calibrating) in [
        ("direct", SparseWorkspaceOptions::direct(), false, false),
        (
            "direct, deactivating",
            SparseWorkspaceOptions::direct(),
            false,
            false,
        ),
        ("certified", iterative(certified), false, false),
        (
            "certified, deactivating",
            iterative(certified),
            false,
            false,
        ),
        (
            "certified, forced",
            iterative(forced(certified)),
            true,
            false,
        ),
        ("fallback-only", iterative(fallback_only), false, false),
        (
            "fallback-only, forced",
            iterative(forced(fallback_only)),
            true,
            false,
        ),
        (
            "self-calibrating fallback-only",
            iterative(fallback_only),
            false,
            true,
        ),
        (
            "self-calibrating fallback-only, forced",
            iterative(forced(fallback_only)),
            true,
            true,
        ),
    ] {
        let (mut poses, mut points) = (fixture.poses.clone(), fixture.points.clone());
        let mut groups = [
            RadialCamera::new(500.0, 0.01, -0.001),
            RadialCamera::new(510.0, -0.01, 0.001),
        ];
        let topology = if self_calibrating {
            SparseTopology::grouped(poses.len(), groups.len(), &camera_to_group, grouped, gauge)
        } else {
            SparseTopology::calibrated(poses.len(), measurements, gauge)
        };
        let mut workspace =
            SparseWorkspace::try_new(topology, options).expect("the fixture topology is valid");
        if case.ends_with("deactivating") {
            workspace = workspace.with_point_reactivation();
        }
        let decision = workspace.execution_decision();
        let report = if self_calibrating {
            refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors(
                &mut poses,
                &mut points,
                &mut [],
                &mut groups,
                &camera_to_group,
                grouped,
                gauge,
                FixedVariableBlocks::NONE,
                BundleAdjustmentPriors::NONE,
                &mut workspace,
                Options::l2(3),
                NoiseModel::Unit,
            )
        } else {
            refine_ba_multi_view_sparse(
                &mut poses,
                &mut points,
                measurements,
                gauge,
                &mut workspace,
                Options::l2(3),
                NoiseModel::Unit,
            )
        }
        .expect("the fixture solves");
        assert_eq!(report.direct_fallback_steps > 0, forced_fallback, "{case}");
        let budgeted = decision.budgeted_workspace_bytes();
        assert!(
            report.solver_working_set_bytes <= budgeted,
            "{case}: {} bytes held, {budgeted} budgeted",
            report.solver_working_set_bytes,
        );
        // The storage a workspace reserves after construction is counted to the byte.
        if !case.starts_with("direct") {
            assert!(decision.selected_workspace_bytes() < budgeted, "{case}");
        }
        if !case.contains("fallback-only") || forced_fallback {
            assert_eq!(report.solver_working_set_bytes, budgeted, "{case}");
        }
    }
}

/// An explicit budget that the direct estimate does not fit refuses the direct storage to the
/// exact fallback steps, and keeps it only for the rank certificate, beside rows that fit with
/// it. One byte below the 64-bit rows with that storage, where they still fit without it, Auto
/// takes the 32-bit rows, which keep the certificate, and the solve holds no more than its budget.
#[test]
fn a_budget_that_refuses_the_exact_systems_keeps_the_certificate_beside_smaller_rows() {
    use super::super::api::{RetainedCrossPrecision, SparseExecutionReason};
    use super::super::execution_policy::{direct_fits_budget, estimated_direct_bytes};
    let fixture = fixture(8, 96, 5);
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let workspace_with = |options| {
        SparseWorkspace::try_new(
            SparseTopology::calibrated(fixture.poses.len(), measurements, gauge),
            options,
        )
        .expect("the fixture topology is valid")
    };
    let auto = |budget| {
        workspace_with(
            SparseWorkspaceOptions::auto_with_iterative_relative_tolerance(
                budget,
                IterativeSchurOptions::DEFAULT_RELATIVE_TOLERANCE,
            ),
        )
    };
    let unbounded = auto(SparseWorkspaceMemoryBudget::Unbounded);
    let decision = unbounded.execution_decision();
    let direct = decision
        .estimated_direct_bytes
        .expect("Auto estimates the direct backend");
    // Without a refusing budget the 64-bit rows' estimate counts their exact systems.
    let with_exact_systems = decision
        .estimated_cached_retained_bytes
        .expect("Auto estimates the cached rows");
    let exact_systems = estimated_direct_bytes(unbounded.reduced_nonzero_count(), 0, 0);
    let budget = with_exact_systems - 1;
    assert!(!direct_fits_budget(direct, budget), "{direct} vs {budget}");
    assert!(with_exact_systems - exact_systems <= budget);

    let mut workspace = auto(SparseWorkspaceMemoryBudget::Bytes(budget));

    let decision = workspace.execution_decision();
    assert_eq!(
        decision.selected_backend(),
        SparseExecutionBackend::CachedIterativeSchur
    );
    assert_eq!(
        decision.reason,
        SparseExecutionReason::CompressedCachedRetainedFitsBudget
    );
    assert!(workspace.core.exact_camera_rank_diagnostics);
    let f32_rows = workspace_with(SparseWorkspaceOptions::iterative_schur(
        IterativeSchurOptions::new().with_cross_precision(RetainedCrossPrecision::F32),
    ));
    assert_eq!(
        workspace.retained_cross_row_bytes(),
        f32_rows.retained_cross_row_bytes()
    );
    let budgeted = decision.budgeted_workspace_bytes();
    assert!(budgeted <= budget, "{budgeted} budgeted, {budget} allowed");
    let (mut poses, mut points) = (fixture.poses.clone(), fixture.points.clone());
    let report = refine_ba_multi_view_sparse(
        &mut poses,
        &mut points,
        measurements,
        gauge,
        &mut workspace,
        Options::l2(3),
        NoiseModel::Unit,
    )
    .expect("the fixture solves");
    assert!(report.solver_working_set_bytes <= budgeted);
}

/// Fixed cameras live in the pose masks, and fixed points, camera and point priors and their
/// scale reach the shards, so a workspace with a fixed anchor and mixed masks, like the ones
/// native builds, assembles on its shards and agrees with the serial assembly, with or without
/// fixed points, priors and a prior scale. Point priors sit on both sides of every shard
/// boundary, where a prior attributed to the wrong shard would be counted twice or not at all.
#[cfg(feature = "parallel")]
#[test]
fn sharded_retained_assembly_with_fixed_blocks_and_priors_matches_serial() {
    // 36,864 observations make five shards.
    let fixture = fixture(24, 4_096, 9);
    let camera_count = fixture.poses.len();
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let model = ObservationModel::from(measurements);
    let gauge = ScaleGauge::Free;
    // Cameras 0 and 5 fixed, the others rotation-only, translation-only or free in turn.
    let fixed_cameras: Vec<_> = (0..camera_count)
        .map(|camera| camera == 0 || camera == 5)
        .collect();
    let fixed_points: Vec<_> = (0..fixture.points.len())
        .map(|point| point % 7 == 0)
        .collect();
    let masks: Vec<_> = (0..camera_count)
        .map(|camera| match camera % 3 {
            1 => crate::PoseVariables::FIXED.with_rotation(true),
            2 => crate::PoseVariables::FIXED.with_translation(true),
            _ => crate::PoseVariables::FREE,
        })
        .collect();
    let gauge_state = GaugeState::new(gauge, &fixture.poses);
    let (loss, damping) = (Loss::Cauchy { scale: 2.0 }, 1e-3);
    let assemble = |matvec, fixed: FixedVariableBlocks<'_>, priors, prior_sqrt_scale| {
        let mut workspace = SparseWorkspace::try_new(
            SparseTopology::calibrated_with_pose_masks(camera_count, measurements, gauge, &masks)
                .with_fixed_blocks(fixed),
            SparseWorkspaceOptions::iterative_schur(
                IterativeSchurOptions::new().with_matvec(matvec),
            ),
        )
        .expect("fixture topology is valid");
        let assembly = assembly::assemble_sparse_with_prior_scale(
            model,
            &fixture.poses,
            &fixture.points,
            gauge_state,
            loss,
            NoiseModel::Unit,
            damping,
            true,
            fixed.canonical_with_camera_zero(),
            priors,
            prior_sqrt_scale,
            &[],
            &mut workspace,
        );
        assert!(assembly.valid);
        (assembly, workspace)
    };
    let fixed = FixedVariableBlocks {
        camera_poses: &fixed_cameras,
        ..FixedVariableBlocks::NONE
    };
    let (serial_assembly, serial) = assemble(
        RetainedSchurMatvec::Fused,
        fixed,
        BundleAdjustmentPriors::NONE,
        1.0,
    );
    let (parallel_assembly, parallel) = assemble(
        RetainedSchurMatvec::PointMajorParallel { threads: 4 },
        fixed,
        BundleAdjustmentPriors::NONE,
        1.0,
    );

    // The point-major operator assembled on its shards: assembling directly on them again gives
    // the same bits.
    let assert_sharded = |(assembly, assembled): &Assembled,
                          fixed: FixedVariableBlocks<'_>,
                          priors,
                          prior_sqrt_scale| {
        let mut workspace = SparseWorkspace::try_new(
            SparseTopology::calibrated_with_pose_masks(camera_count, measurements, gauge, &masks)
                .with_fixed_blocks(fixed),
            SparseWorkspaceOptions::iterative_schur(
                IterativeSchurOptions::new()
                    .with_matvec(RetainedSchurMatvec::PointMajorParallel { threads: 4 }),
            ),
        )
        .expect("fixture topology is valid");
        let SparseWorkspace { core, backend, .. } = &mut workspace;
        let workspace::SparseBackend::Retained(retained) = backend else {
            panic!("the iterative workspace keeps a retained backend");
        };
        let direct = retained
            .assemble_on_shards(
                crate::kernel::multi_view::schur::BaProblemView {
                    model,
                    poses: &fixture.poses,
                    points: &fixture.points,
                    fixed: fixed.canonical_with_camera_zero(),
                    priors,
                    inactive_points: &[],
                },
                crate::kernel::multi_view::schur::LinearizationPolicy {
                    gauge: gauge_state,
                    loss,
                    noise: NoiseModel::Unit,
                    damping,
                    prior_sqrt_scale,
                },
                core,
            )
            .expect("the point-major operator assembles on its shards");
        assert_eq!(direct.cost.to_bits(), assembly.cost.to_bits());
        assert_eq!(core.gradient, assembled.core.gradient);
    };
    type Assembled = (crate::kernel::multi_view::schur::Assembly, SparseWorkspace);
    let workspace::SparseBackend::Retained(retained) = &parallel.backend else {
        panic!("the iterative workspace keeps a retained backend");
    };
    let shard_ranges = retained
        .shard_point_ranges()
        .expect("the point-major operator has shards")
        .to_vec();
    assert_eq!(shard_ranges.len(), 6, "five shards: {shard_ranges:?}");
    let parallel = (parallel_assembly, parallel);
    assert_sharded(&parallel, fixed, BundleAdjustmentPriors::NONE, 1.0);
    let (parallel_assembly, parallel) = parallel;

    let relative = |actual: &[f64], expected: &[f64]| {
        maximum_absolute_difference(actual, expected)
            / maximum_absolute_value(expected).max(f64::MIN_POSITIVE)
    };
    let assert_agree = |(serial_assembly, mut serial): Assembled,
                        (parallel_assembly, mut parallel): Assembled| {
        assert!(relative(&parallel.core.gradient, &serial.core.gradient) < 1e-12);
        assert!(relative(&parallel.core.full_gradient, &serial.core.full_gradient) < 1e-12);
        assert!(relative(&parallel.core.diagonal, &serial.core.diagonal) < 1e-12);
        for (actual, expected) in [
            (parallel_assembly.cost, serial_assembly.cost),
            (
                parallel_assembly.point_model_reduction,
                serial_assembly.point_model_reduction,
            ),
        ] {
            assert!((actual - expected).abs() <= 1e-12 * expected.abs());
        }
        let context = RecomputedSchurContext {
            model,
            poses: &fixture.poses,
            points: &fixture.points,
            gauge: gauge_state,
            loss,
            noise: NoiseModel::Unit,
            inactive_points: &[],
        };
        for workspace in [&mut serial, &mut parallel] {
            assert!(
                materialize_retained_schur(context, workspace)
                    .expect("direct fallback storage is available")
            );
        }
        assert!(relative(&parallel.core.values, &serial.core.values) < 1e-12);
    };
    assert_agree((serial_assembly, serial), (parallel_assembly, parallel));

    // Cameras 3 and 12 are free; every mean sits off the fixture, so the priors add cost and
    // gradient, which the scale 0.7 weights. Camera 12's square-root information couples its
    // rotation and translation.
    let pose_prior = |camera: usize, offset: f64, coupling: f64| {
        let mut mean = fixture.poses[camera];
        mean.translation[0] += offset;
        PosePrior {
            camera,
            mean,
            sqrt_information: std::array::from_fn(|row| {
                std::array::from_fn(|column| match (row, column) {
                    _ if row == column => 0.5,
                    (0, 4) | (2, 3) => coupling,
                    _ => 0.0,
                })
            }),
        }
    };
    let pose_priors = [pose_prior(3, 0.01, 0.0), pose_prior(12, -0.02, 0.15)];
    // The free points on both sides of every shard boundary, and every 13th free point.
    let free = |point: usize| !fixed_points[point];
    let mut prior_points: Vec<_> = (0..fixture.points.len())
        .filter(|&point| point % 13 == 0 && free(point))
        .collect();
    for &boundary in &shard_ranges[1..shard_ranges.len() - 1] {
        let before = (0..boundary).rev().find(|&point| free(point));
        let after = (boundary..fixture.points.len()).find(|&point| free(point));
        prior_points.extend(before.into_iter().chain(after));
    }
    prior_points.sort_unstable();
    prior_points.dedup();
    let point_priors: Vec<_> = prior_points
        .iter()
        .map(|&point| {
            let mut mean = fixture.points[point];
            mean[2] += 0.03 * (0.37 * point as f64).cos();
            PointPrior {
                point,
                mean,
                sqrt_information: std::array::from_fn(|row| {
                    std::array::from_fn(|column| if row == column { 0.75 } else { 0.0 })
                }),
            }
        })
        .collect();
    let priors = BundleAdjustmentPriors {
        poses: &pose_priors,
        points: &point_priors,
        intrinsics: &[],
    };
    let fixed = FixedVariableBlocks {
        camera_poses: &fixed_cameras,
        points: &fixed_points,
        ..FixedVariableBlocks::NONE
    };
    for prior_sqrt_scale in [1.0, 0.7] {
        let sharded = assemble(
            RetainedSchurMatvec::PointMajorParallel { threads: 4 },
            fixed,
            priors,
            prior_sqrt_scale,
        );
        assert_sharded(&sharded, fixed, priors, prior_sqrt_scale);
        // The shards follow the topology, so any requested width gives the same bits.
        for threads in [1, 7] {
            let (assembly, workspace) = assemble(
                RetainedSchurMatvec::PointMajorParallel { threads },
                fixed,
                priors,
                prior_sqrt_scale,
            );
            assert_eq!(assembly.cost.to_bits(), sharded.0.cost.to_bits());
            assert_eq!(workspace.core.gradient, sharded.1.core.gradient);
        }
        assert_agree(
            assemble(RetainedSchurMatvec::Fused, fixed, priors, prior_sqrt_scale),
            sharded,
        );
    }
}

fn maximum_absolute_value(values: &[f64]) -> f64 {
    values.iter().map(|value| value.abs()).fold(0.0, f64::max)
}

fn maximum_absolute_difference(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0, f64::max)
}
