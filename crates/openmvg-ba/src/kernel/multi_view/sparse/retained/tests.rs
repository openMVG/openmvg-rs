// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::super::tests::fixture::{Fixture, fixture, relative_norm_error};
use super::operator::*;
#[cfg(feature = "parallel")]
use super::point_major::ShardRows;
use super::point_major::{ShardWorkspace, shard_bytes};
use super::*;
use crate::kernel::multi_view::schur::GaugeState;
#[cfg(feature = "parallel")]
use crate::kernel::multi_view::sparse::api::RetainedCrossPrecision;
#[cfg(feature = "parallel")]
use crate::kernel::multi_view::sparse::refine_ba_multi_view_sparse;
use crate::kernel::multi_view::sparse::workspace::SparseWorkspace;
use crate::kernel::multi_view::sparse::{SparseTopology, SparseWorkspaceOptions};
use crate::kernel::multi_view::{MultiViewMeasurements, ScaleGauge};
#[cfg(feature = "parallel")]
use crate::numerics::refine::Options;
use crate::numerics::refine::{Loss, NoiseModel};

fn retained_fixture(
    fixture: &Fixture,
    damping: f64,
) -> (
    ObservationModel<'_>,
    SparseWorkspace,
    RetainedSchurWorkspace,
) {
    retained_fixture_with_gauge(fixture, damping, ScaleGauge::FixedBaseline { camera: 1 })
}

fn retained_fixture_with_gauge(
    fixture: &Fixture,
    damping: f64,
    gauge: ScaleGauge,
) -> (
    ObservationModel<'_>,
    SparseWorkspace,
    RetainedSchurWorkspace,
) {
    retained_fixture_with_options(fixture, damping, gauge, IterativeSchurOptions::new())
}

fn retained_fixture_with_options(
    fixture: &Fixture,
    damping: f64,
    gauge: ScaleGauge,
    options: IterativeSchurOptions,
) -> (
    ObservationModel<'_>,
    SparseWorkspace,
    RetainedSchurWorkspace,
) {
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let model = ObservationModel::from(measurements);
    let mut workspace = SparseWorkspace::try_new(
        SparseTopology::calibrated(fixture.poses.len(), measurements, gauge),
        SparseWorkspaceOptions::iterative_schur(options),
    )
    .expect("retained fixture topology is valid");
    let assembly = super::super::assemble_sparse(
        model,
        &fixture.poses,
        &fixture.points,
        GaugeState::new(gauge, &fixture.poses),
        Loss::L2,
        NoiseModel::Unit,
        damping,
        true,
        super::super::FixedVariableBlocks::NONE,
        super::super::BundleAdjustmentPriors::NONE,
        &mut workspace,
    );
    assert!(assembly.valid);
    let retained = workspace
        .take_retained_for_test()
        .expect("retained Schur workspace is present");
    (model, workspace, retained)
}

/// The state the fixture's retained operator was assembled at, with the default gauge.
fn context<'a>(fixture: &'a Fixture, model: ObservationModel<'a>) -> RecomputedSchurContext<'a> {
    context_with_gauge(fixture, model, ScaleGauge::FixedBaseline { camera: 1 })
}

fn context_with_gauge<'a>(
    fixture: &'a Fixture,
    model: ObservationModel<'a>,
    gauge: ScaleGauge,
) -> RecomputedSchurContext<'a> {
    RecomputedSchurContext {
        model,
        poses: &fixture.poses,
        points: &fixture.points,
        gauge: GaugeState::new(gauge, &fixture.poses),
        loss: Loss::L2,
        noise: NoiseModel::Unit,
        inactive_points: &[],
    }
}

/// Add `scale` times each camera block's product with `input` to `output`.
fn accumulate_camera_blocks(
    blocks: &[PackedBlock],
    sparse: &SparseWorkspaceCore,
    input: &[f64],
    output: &mut [f64],
    scale: f64,
) {
    for (camera, block) in blocks
        .iter()
        .enumerate()
        .take(sparse.signature.camera_count())
    {
        let dimension = sparse.layout.camera_dimensions()[camera];
        let offset = sparse.layout.camera_offsets()[camera];
        block.multiply_add_scaled(
            &input[offset..offset + dimension],
            &mut output[offset..offset + dimension],
            dimension,
            scale,
        );
    }
}

const TEST_CAMERA_BLOCK_DIMENSION: usize = 9;
const TEST_CAMERA_BLOCK_STORAGE: usize = 45;
type TestCameraBlock =
    PackedSymmetricCameraBlock<TEST_CAMERA_BLOCK_DIMENSION, TEST_CAMERA_BLOCK_STORAGE>;
type TestCameraBlockFactor =
    PackedCameraBlockFactor<TEST_CAMERA_BLOCK_DIMENSION, TEST_CAMERA_BLOCK_STORAGE>;

fn packed_spd_block(dimension: usize) -> (TestCameraBlock, Vec<Vec<f64>>) {
    let mut lower = vec![vec![0.0; dimension]; dimension];
    for (row, values) in lower.iter_mut().enumerate() {
        for (column, value) in values.iter_mut().enumerate().take(row + 1) {
            *value = if row == column {
                1.25 + 0.125 * row as f64
            } else {
                0.025 * (1 + row + 2 * column) as f64
            };
        }
    }
    let dense: Vec<Vec<f64>> = (0..dimension)
        .map(|row| {
            (0..dimension)
                .map(|column| {
                    (0..dimension.min(row + 1).min(column + 1))
                        .map(|inner| lower[row][inner] * lower[column][inner])
                        .sum()
                })
                .collect()
        })
        .collect();
    let mut packed = TestCameraBlock::default();
    for (row, values) in dense.iter().enumerate() {
        for (column, &value) in values.iter().enumerate().take(row + 1) {
            packed.add(row, column, value);
        }
    }
    (packed, dense)
}

#[test]
fn packed_camera_block_matvec_supports_dimensions_through_nine() {
    assert_eq!(TEST_CAMERA_BLOCK_STORAGE, 45);
    for dimension in [3, 5, 6, 8, 9] {
        let (packed, dense) = packed_spd_block(dimension);
        let input: Vec<_> = (0..dimension)
            .map(|index| 0.25 - 0.075 * index as f64)
            .collect();
        let expected: Vec<_> = dense
            .iter()
            .map(|row| {
                row.iter()
                    .zip(&input)
                    .map(|(left, right)| left * right)
                    .sum::<f64>()
            })
            .collect();
        let mut actual = vec![0.0; dimension];
        packed.multiply_add(&input, &mut actual, dimension);
        for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            let tolerance = 64.0 * f64::EPSILON * expected.abs().max(1.0);
            assert!(
                (actual - expected).abs() <= tolerance,
                "dimension {dimension}, row {index}: {actual:e} != {expected:e}"
            );
        }
    }
}

#[test]
fn camera_block_factor_solves_dimensions_through_nine() {
    for dimension in [3, 5, 6, 8, 9] {
        let (packed, dense) = packed_spd_block(dimension);
        let right: Vec<_> = (0..dimension)
            .map(|index| 0.5 + 0.125 * index as f64)
            .collect();
        let mut factor = TestCameraBlockFactor::default();
        let curvature: Vec<_> = (0..dimension).map(|index| dense[index][index]).collect();
        assert!(
            factor.factor(&packed, dimension, &curvature),
            "dimension {dimension}"
        );
        let mut solution = vec![0.0; dimension];
        factor.solve(&right, &mut solution, dimension);
        let residual_squared: f64 = dense
            .iter()
            .zip(&right)
            .map(|(row, right)| {
                let product: f64 = row
                    .iter()
                    .zip(&solution)
                    .map(|(left, right)| left * right)
                    .sum();
                (product - right).powi(2)
            })
            .sum();
        let right_squared: f64 = right.iter().map(|value| value * value).sum();
        let relative_residual = (residual_squared / right_squared).sqrt();
        assert!(
            relative_residual <= 1e-12,
            "dimension {dimension}: relative residual {relative_residual:e}"
        );
    }
}

#[test]
fn anchored_six_point_coupling_matches_the_general_operator() {
    let fixture = fixture(12, 192, 7);
    let (_, mut workspace, retained) =
        retained_fixture_with_gauge(&fixture, 1e-4, ScaleGauge::Free);
    assert!(workspace.core.anchored_six_camera_layout);
    let input: Vec<_> = (0..workspace.core.layout.dimension())
        .map(|index| (0.017 * index as f64).sin())
        .collect();
    let mut specialized = vec![0.0; workspace.core.layout.dimension()];
    let mut general = vec![0.0; workspace.core.layout.dimension()];
    apply_point_coupling(
        &workspace.core,
        &retained.point_hessians,
        &input,
        &mut specialized,
    );
    workspace.core.anchored_six_camera_layout = false;
    apply_point_coupling(
        &workspace.core,
        &retained.point_hessians,
        &input,
        &mut general,
    );
    let scale = general.iter().map(|value| value.abs()).fold(0.0, f64::max);
    let error = specialized
        .iter()
        .zip(&general)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0, f64::max);
    assert!(error <= 64.0 * f64::EPSILON * scale.max(1.0));
}

#[test]
fn unscaled_point_coupling_is_bitwise_identical_to_unit_scaling() {
    let fixture = fixture(12, 192, 7);
    let (_model, mut workspace, retained) =
        retained_fixture_with_gauge(&fixture, 1e-4, ScaleGauge::Free);
    let input: Vec<_> = (0..workspace.core.layout.dimension())
        .map(|index| (0.017 * index as f64).sin())
        .collect();
    for anchored_six_camera_layout in [true, false] {
        workspace.core.anchored_six_camera_layout = anchored_six_camera_layout;
        let mut scaled = vec![0.0; workspace.core.layout.dimension()];
        let mut unscaled = vec![0.0; workspace.core.layout.dimension()];
        accumulate_point_coupling_range::<false>(
            &workspace.core,
            &retained.point_hessians,
            &input,
            &mut scaled,
            0,
            workspace.core.signature.point_count(),
            1.0,
        );
        accumulate_point_coupling_range::<true>(
            &workspace.core,
            &retained.point_hessians,
            &input,
            &mut unscaled,
            0,
            workspace.core.signature.point_count(),
            1.0,
        );
        assert_eq!(scaled, unscaled);
    }
}

#[test]
fn point_major_operator_matches_fused_operator() {
    let fixture = fixture(12, 192, 7);
    let (model, workspace, retained) = retained_fixture(&fixture, 1e-4);
    #[cfg(feature = "parallel")]
    let mut retained = retained;
    let input: Vec<_> = (0..workspace.core.layout.dimension())
        .map(|index| (0.013 * index as f64).sin())
        .collect();
    let mut fused = vec![0.0; workspace.core.layout.dimension()];
    let mut point_major = vec![0.0; workspace.core.layout.dimension()];

    apply_reduced_system(
        &workspace.core,
        retained.reduced_blocks(),
        &retained.point_hessians,
        &input,
        &mut fused,
    );
    let mut point_major_workspace = ShardWorkspace::try_new(
        3,
        3,
        workspace.core.signature.camera_count(),
        (&[], &[]),
        workspace.core.layout.dimension(),
        model.offsets(),
    )
    .expect("point-major worker workspace is valid");
    point_major_workspace.apply(
        &workspace.core,
        retained.reduced_blocks(),
        &retained.point_hessians,
        &input,
        &mut point_major,
    );
    let scale = fused.iter().map(|value| value.abs()).fold(0.0, f64::max);
    let error = fused
        .iter()
        .zip(&point_major)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0, f64::max);
    assert!(
        error <= 64.0 * f64::EPSILON * scale.max(1.0),
        "point-major operator error {error:e} at scale {scale:e}"
    );

    #[cfg(feature = "parallel")]
    {
        assert!(retained.build_diagonal_point_coupling(context(&fixture, model), &workspace.core));
        let serial_blocks = retained.preconditioner.smoother().coupling.clone();
        let mut parallel_blocks =
            vec![PackedBlock::default(); workspace.core.signature.camera_count()];
        assert!(point_major_workspace.build_diagonal_coupling(
            &workspace.core,
            &retained.point_hessians,
            ShardRows::Cached(workspace.core.point_inverse_cross_values.as_f64()),
            &mut parallel_blocks,
        ));
        let scale = serial_blocks
            .iter()
            .flat_map(|block| block.values)
            .map(f64::abs)
            .fold(0.0, f64::max);
        let error = serial_blocks
            .iter()
            .zip(&parallel_blocks)
            .flat_map(|(left, right)| left.values.iter().zip(right.values))
            .map(|(left, right)| (left - right).abs())
            .fold(0.0, f64::max);
        assert!(error <= 1e-11 * scale.max(1.0));
    }
}

/// Cameras sharing four radial groups, so the cross rows of most points run over several pose
/// blocks with a group block after the first camera of each group.
const CAMERA_GROUPS: [usize; 12] = [0, 1, 0, 2, 1, 3, 0, 2, 3, 1, 2, 3];

/// A grouped retained workspace assembled at the fixture with `options`, its model and state.
fn grouped_fixture<'a>(
    fixture: &'a Fixture,
    lenses: &'a [crate::kernel::multi_view::self_calibration::RadialCamera],
    options: IterativeSchurOptions,
) -> (
    RecomputedSchurContext<'a>,
    SparseWorkspace,
    RetainedSchurWorkspace,
) {
    use crate::kernel::multi_view::self_calibration::{SelfCalibratingMeasurements, radial_model};
    let measurements = SelfCalibratingMeasurements::new(&fixture.observations, &fixture.offsets);
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let mut workspace = SparseWorkspace::try_new(
        SparseTopology::grouped(
            fixture.poses.len(),
            lenses.len(),
            &CAMERA_GROUPS,
            measurements,
            gauge,
        ),
        SparseWorkspaceOptions::iterative_schur(options),
    )
    .expect("grouped fixture topology is valid");
    let model = radial_model(measurements, lenses, Some(&CAMERA_GROUPS));
    let context = context_with_gauge(fixture, model, gauge);
    let assembly = super::super::assemble_sparse(
        model,
        &fixture.poses,
        &fixture.points,
        context.gauge,
        Loss::L2,
        NoiseModel::Unit,
        1e-2,
        true,
        super::super::FixedVariableBlocks::NONE,
        super::super::BundleAdjustmentPriors::NONE,
        &mut workspace,
    );
    assert!(assembly.valid);
    let retained = workspace
        .take_retained_for_test()
        .expect("retained Schur workspace is present");
    (context, workspace, retained)
}

#[test]
fn grouped_operators_agree_on_the_block_runs_of_shared_groups() {
    use crate::kernel::multi_view::self_calibration::RadialCamera;
    let fixture = fixture(12, 192, 7);
    let lenses = [
        RadialCamera::new(500.0, 0.01, -0.001),
        RadialCamera::new(510.0, -0.01, 0.001),
        RadialCamera::new(495.0, 0.02, 0.0),
        RadialCamera::new(505.0, 0.0, 0.002),
    ];
    let apply = |options: IterativeSchurOptions| {
        let (context, workspace, mut retained) = grouped_fixture(&fixture, &lenses, options);
        assert!(!retained.edges.is_empty());
        let input: Vec<_> = (0..workspace.core.layout.dimension())
            .map(|index| (0.023 * index as f64).sin())
            .collect();
        let mut output = vec![0.0; input.len()];
        retained.apply_reduced_system(context, &workspace.core, &input, &mut output);
        output
    };
    let fused = apply(IterativeSchurOptions::new());
    // The recomputed rows follow the parameters each point's linearization touches, not the
    // block runs, so agreement checks the runs.
    let recomputed =
        apply(IterativeSchurOptions::new().with_matvec(RetainedSchurMatvec::Recomputed));
    let error = relative_norm_error(&recomputed, &fused);
    assert!(
        error <= 2e-12,
        "recomputed grouped operator error {error:e}"
    );
    let point_major = |threads| {
        apply(
            IterativeSchurOptions::new()
                .with_matvec(RetainedSchurMatvec::PointMajorParallel { threads }),
        )
    };
    let sharded = point_major(1);
    let error = relative_norm_error(&sharded, &fused);
    assert!(
        error <= 64.0 * f64::EPSILON,
        "point-major grouped operator error {error:e}"
    );
    for threads in [2, 7] {
        assert_eq!(
            point_major(threads),
            sharded,
            "{threads} requested threads drifted"
        );
    }
}

#[test]
fn recomputed_operator_matches_retained_f64_operator_without_cross_cache() {
    let fixture = fixture(12, 192, 7);
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let damping = 1e-4;
    let (model, retained_workspace, mut retained_state) =
        retained_fixture_with_options(&fixture, damping, gauge, IterativeSchurOptions::new());
    let (_, recomputed_workspace, mut recomputed_state) = retained_fixture_with_options(
        &fixture,
        damping,
        gauge,
        IterativeSchurOptions::new().with_matvec(RetainedSchurMatvec::Recomputed),
    );
    let (_, parallel_workspace, mut parallel_recomputed) = retained_fixture_with_options(
        &fixture,
        damping,
        gauge,
        IterativeSchurOptions::new()
            .with_matvec(RetainedSchurMatvec::RecomputedParallel { threads: 4 }),
    );
    assert!(retained_workspace.retains_cross_rows());
    assert!(!recomputed_workspace.retains_cross_rows());
    assert!(!parallel_workspace.retains_cross_rows());
    assert_eq!(recomputed_workspace.retained_cross_row_bytes(), 0);
    assert_eq!(parallel_workspace.retained_cross_row_bytes(), 0);
    assert_eq!(parallel_recomputed.parallel_threads(), Some(4));

    let input: Vec<_> = (0..retained_workspace.core.layout.dimension())
        .map(|index| (0.019 * index as f64).cos())
        .collect();
    let mut retained_output = vec![0.0; retained_workspace.core.layout.dimension()];
    let mut recomputed_output = vec![0.0; retained_workspace.core.layout.dimension()];
    let mut parallel_output = vec![0.0; retained_workspace.core.layout.dimension()];
    let state = context_with_gauge(&fixture, model, gauge);
    retained_state.apply_reduced_system(
        state,
        &retained_workspace.core,
        &input,
        &mut retained_output,
    );
    recomputed_state.apply_reduced_system(
        state,
        &recomputed_workspace.core,
        &input,
        &mut recomputed_output,
    );
    parallel_recomputed.apply_reduced_system(
        state,
        &parallel_workspace.core,
        &input,
        &mut parallel_output,
    );
    let error = relative_norm_error(&recomputed_output, &retained_output);
    assert!(error <= 2e-12, "recomputed operator error {error:e}");
    let parallel_error = relative_norm_error(&parallel_output, &retained_output);
    assert!(
        parallel_error <= 2e-12,
        "parallel recomputed operator error {parallel_error:e}"
    );
}

#[test]
fn f32_retained_rows_match_across_fused_and_point_major_operators() {
    let fixture = fixture(12, 192, 7);
    let options = IterativeSchurOptions::new()
        .with_cross_precision(super::super::api::RetainedCrossPrecision::F32);
    let (model, workspace, retained) = retained_fixture_with_options(
        &fixture,
        1e-4,
        ScaleGauge::FixedBaseline { camera: 1 },
        options,
    );
    let mut point_major = ShardWorkspace::try_new(
        3,
        3,
        workspace.core.signature.camera_count(),
        (&[], &[]),
        workspace.core.layout.dimension(),
        model.offsets(),
    )
    .expect("point-major worker workspace is valid");
    let input: Vec<_> = (0..workspace.core.layout.dimension())
        .map(|index| (0.017 * index as f64).sin())
        .collect();
    let mut fused = vec![0.0; workspace.core.layout.dimension()];
    let mut parallel = vec![0.0; workspace.core.layout.dimension()];
    apply_reduced_system(
        &workspace.core,
        retained.reduced_blocks(),
        &retained.point_hessians,
        &input,
        &mut fused,
    );
    point_major.apply(
        &workspace.core,
        retained.reduced_blocks(),
        &retained.point_hessians,
        &input,
        &mut parallel,
    );
    let scale = fused.iter().map(|value| value.abs()).fold(0.0, f64::max);
    let error = fused
        .iter()
        .zip(&parallel)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0, f64::max);
    assert!(error <= 128.0 * f64::EPSILON * scale.max(1.0));
}

#[test]
fn schur_jacobi_split_reconstructs_the_retained_operator() {
    let fixture = fixture(12, 192, 7);
    let (model, workspace, mut retained) = retained_fixture(&fixture, 1e-4);
    assert!(retained.factor_preconditioner(context(&fixture, model), &workspace.core));
    let input: Vec<_> = (0..workspace.core.layout.dimension())
        .map(|index| (0.031 * index as f64).cos())
        .collect();
    let mut exact = vec![0.0; workspace.core.layout.dimension()];
    let mut preconditioner = vec![0.0; workspace.core.layout.dimension()];
    let mut remainder = vec![0.0; workspace.core.layout.dimension()];

    apply_reduced_system(
        &workspace.core,
        retained.reduced_blocks(),
        &retained.point_hessians,
        &input,
        &mut exact,
    );
    accumulate_camera_blocks(
        &retained.blocks,
        &workspace.core,
        &input,
        &mut preconditioner,
        1.0,
    );
    accumulate_camera_blocks(
        &retained.preconditioner.smoother().coupling,
        &workspace.core,
        &input,
        &mut preconditioner,
        -1.0,
    );
    apply_point_coupling(
        &workspace.core,
        &retained.point_hessians,
        &input,
        &mut remainder,
    );
    accumulate_camera_blocks(
        &retained.preconditioner.smoother().coupling,
        &workspace.core,
        &input,
        &mut remainder,
        -1.0,
    );
    for (value, remainder) in preconditioner.iter_mut().zip(remainder) {
        *value -= remainder;
    }

    let scale = exact.iter().map(|value| value.abs()).fold(0.0, f64::max);
    let error = exact
        .iter()
        .zip(&preconditioner)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0, f64::max);
    assert!(
        error <= 128.0 * f64::EPSILON * scale.max(1.0),
        "Schur-Jacobi split error {error:e} at scale {scale:e}"
    );
}

/// The step prediction reads `sᵀ S s` of an iterative step from the product its PCG solve
/// leaves, scaled with the step when the step bound shrinks it.
#[test]
fn the_pcg_product_is_the_reduced_system_times_its_solution() {
    let fixture = fixture(12, 192, 7);
    let (model, mut workspace, mut retained) = retained_fixture(&fixture, 1e-2);
    let SchurAttempt::Accepted(_) = retained.solve(context(&fixture, model), &workspace.core, None)
    else {
        panic!("retained PCG rejected a well-posed fixture");
    };
    let mut step = vec![0.0; workspace.core.step.len()];
    retained.copy_step_to(&mut step);
    workspace
        .ensure_direct_storage()
        .expect("direct oracle storage is available");
    assert!(retained.materialize_schur(context(&fixture, model), &mut workspace.core));
    for scale in [1.0, 0.37] {
        let scaled: Vec<_> = step.iter().map(|value| scale * value).collect();
        let from_product = scale * dot(&scaled, retained.solve_product());
        let explicit = super::super::direct::hessian_quadratic_form(&workspace.core, &scaled);
        assert!(
            (from_product - explicit).abs() <= 1e-12 * explicit.abs(),
            "scale {scale}: {from_product:e} vs {explicit:e}"
        );
    }
}

/// On a pool, the column-owned materialization of cached rows, calibrated or with shared lens
/// groups, matches the serial one, and every call gives the same bits in the storage reserved
/// once.
#[cfg(feature = "parallel")]
#[test]
fn column_owned_fallback_materialization_matches_serial_for_f64_and_f32() {
    use crate::kernel::multi_view::self_calibration::RadialCamera;
    let calibrated = fixture(24, 768, 9);
    let grouped = fixture(12, 768, 7);
    let lenses = [
        RadialCamera::new(500.0, 0.01, -0.001),
        RadialCamera::new(510.0, -0.01, 0.001),
        RadialCamera::new(495.0, 0.02, 0.0),
        RadialCamera::new(505.0, 0.0, 0.002),
    ];
    for precision in [RetainedCrossPrecision::F64, RetainedCrossPrecision::F32] {
        let options = IterativeSchurOptions::new()
            .with_matvec(RetainedSchurMatvec::PointMajorParallel { threads: 4 })
            .with_cross_precision(precision);
        let (model, workspace, retained) = retained_fixture_with_options(
            &calibrated,
            1e-2,
            ScaleGauge::FixedBaseline { camera: 1 },
            options,
        );
        assert_column_owned_materialization_matches_serial(
            context(&calibrated, model),
            workspace,
            retained,
            precision,
        );
        let (context, workspace, retained) = grouped_fixture(&grouped, &lenses, options);
        assert!(!retained.edges.is_empty());
        assert_column_owned_materialization_matches_serial(context, workspace, retained, precision);
    }
}

/// When the column-owned materializer of `f64` rows cannot be built, as when its allocation
/// fails, the exact information is assembled by scatter, with the serial workspace's bits, and
/// not left invalid, which the final diagnostics would read as a rank deficiency.
#[cfg(feature = "parallel")]
#[test]
fn exact_information_without_its_materializer_is_scattered() {
    use crate::kernel::multi_view::sparse::workspace::SparseBackend;
    let fixture = fixture(24, 768, 9);
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let pixel = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let assemble = |matvec, fail_materializer| {
        // Without the rank certificate, construction leaves the materializer to the assembly.
        let mut workspace = SparseWorkspace::try_new(
            SparseTopology::calibrated(fixture.poses.len(), pixel, gauge),
            SparseWorkspaceOptions::iterative_schur(
                IterativeSchurOptions::new()
                    .with_matvec(matvec)
                    .with_exact_camera_rank_diagnostics(false),
            ),
        )
        .expect("retained workspace is valid");
        if let SparseBackend::Retained(retained) = &mut workspace.backend {
            retained.fail_next_materializer_for_test = fail_materializer;
        }
        let operator_bytes = workspace.retained_schur_bytes();
        let assembly = super::super::assemble_sparse(
            ObservationModel::from(pixel),
            &fixture.poses,
            &fixture.points,
            GaugeState::new(gauge, &fixture.poses),
            Loss::Cauchy { scale: 2.0 },
            NoiseModel::Unit,
            0.0,
            false,
            super::super::FixedVariableBlocks::NONE,
            super::super::BundleAdjustmentPriors::NONE,
            &mut workspace,
        );
        assert!(assembly.valid, "{matvec:?}");
        assert_eq!(
            workspace.retained_schur_bytes(),
            operator_bytes,
            "{matvec:?}"
        );
        (
            assembly.cost.to_bits(),
            workspace.core.values,
            workspace.core.gradient,
            workspace.core.diagonal,
        )
    };
    assert_eq!(
        assemble(RetainedSchurMatvec::PointMajorParallel { threads: 4 }, true),
        assemble(RetainedSchurMatvec::Fused, false)
    );
}

#[cfg(feature = "parallel")]
fn assert_column_owned_materialization_matches_serial(
    context: RecomputedSchurContext<'_>,
    mut workspace: SparseWorkspace,
    mut retained: RetainedSchurWorkspace,
    precision: RetainedCrossPrecision,
) {
    workspace
        .ensure_direct_storage()
        .expect("parallel direct oracle storage is available");
    retained
        .ensure_fallback_materializer(&workspace.core)
        .expect("column-owned fallback storage is reservable");
    let reserved_bytes = retained.retained_bytes();
    assert!(retained.materialize_schur_serial_for_test(&mut workspace.core));
    let expected = workspace.core.values.clone();

    assert!(retained.materialize_schur(context, &mut workspace.core));
    assert_materialization_close(&workspace.core.values, &expected, precision);
    let first_parallel = workspace.core.values.clone();

    workspace.core.values.fill(f64::NAN);
    assert!(retained.materialize_schur(context, &mut workspace.core));
    assert_materialization_close(&workspace.core.values, &expected, precision);
    assert_eq!(workspace.core.values, first_parallel);
    assert_eq!(retained.retained_bytes(), reserved_bytes);
}

#[cfg(feature = "parallel")]
fn assert_materialization_close(
    actual: &[f64],
    expected: &[f64],
    precision: RetainedCrossPrecision,
) {
    let scale = expected.iter().map(|value| value.abs()).fold(0.0, f64::max);
    let error = actual
        .iter()
        .zip(expected)
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0, f64::max);
    let tolerance = match precision {
        RetainedCrossPrecision::F64 => 256.0 * f64::EPSILON * scale.max(1.0),
        RetainedCrossPrecision::F32 => 2.0e-6 * scale.max(1.0),
    };
    assert!(
        error <= tolerance,
        "column-owned materialization error {error:e} exceeds {tolerance:e} at scale {scale:e}"
    );
}

/// Exact information is a fresh `f64` linearization, at zero damping and above, for calibrated
/// cameras and shared lens groups alike: on a pool, column-owned when the cached rows are `f64`,
/// and by scatter, bit for bit the serial workspace's, when they are `f32`.
#[cfg(feature = "parallel")]
#[test]
fn retained_direct_relinearization_matches_serial_for_f64_and_f32() {
    use crate::kernel::multi_view::self_calibration::{
        RadialCamera, SelfCalibratingMeasurements, radial_model,
    };
    let calibrated = fixture(24, 768, 9);
    let grouped = fixture(12, 768, 7);
    let lenses = [
        RadialCamera::new(500.0, 0.01, -0.001),
        RadialCamera::new(510.0, -0.01, 0.001),
        RadialCamera::new(495.0, 0.02, 0.0),
        RadialCamera::new(505.0, 0.0, 0.002),
    ];
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };
    let pixel = MultiViewMeasurements::FixedPerspective {
        observations: &calibrated.observations,
        point_offsets: &calibrated.offsets,
        cameras: &calibrated.cameras,
    };
    let radial = SelfCalibratingMeasurements::new(&grouped.observations, &grouped.offsets);
    let kinds = [
        (
            &calibrated,
            ObservationModel::from(pixel),
            SparseTopology::calibrated(calibrated.poses.len(), pixel, gauge),
        ),
        (
            &grouped,
            radial_model(radial, &lenses, Some(&CAMERA_GROUPS)),
            SparseTopology::grouped(
                grouped.poses.len(),
                lenses.len(),
                &CAMERA_GROUPS,
                radial,
                gauge,
            ),
        ),
    ];
    for ((fixture, model, topology), precision, damping) in kinds.into_iter().flat_map(|kind| {
        [RetainedCrossPrecision::F64, RetainedCrossPrecision::F32]
            .into_iter()
            .flat_map(move |precision| [0.0, 1e-3].map(|damping| (kind, precision, damping)))
    }) {
        // Without the rank certificate, construction leaves the materializer to the first
        // assembly that needs it.
        let assemble = |matvec| {
            let mut workspace = SparseWorkspace::try_new(
                topology,
                SparseWorkspaceOptions::iterative_schur(
                    IterativeSchurOptions::new()
                        .with_matvec(matvec)
                        .with_cross_precision(precision)
                        .with_exact_camera_rank_diagnostics(false),
                ),
            )
            .expect("retained workspace is valid");
            let operator_bytes = workspace.retained_schur_bytes();
            let assembly = super::super::assemble_sparse(
                model,
                &fixture.poses,
                &fixture.points,
                GaugeState::new(gauge, &fixture.poses),
                Loss::Cauchy { scale: 2.0 },
                NoiseModel::Unit,
                damping,
                false,
                super::super::FixedVariableBlocks::NONE,
                super::super::BundleAdjustmentPriors::NONE,
                &mut workspace,
            );
            assert!(assembly.valid);
            // Only the column-owned assembly builds the materializer.
            let column_owned = workspace.retained_schur_bytes() > operator_bytes;
            (assembly, workspace, column_owned)
        };
        let (serial_assembly, serial, serial_column_owned) = assemble(RetainedSchurMatvec::Fused);
        let (parallel_assembly, parallel, parallel_column_owned) =
            assemble(RetainedSchurMatvec::PointMajorParallel { threads: 4 });
        assert!(!serial_column_owned);
        assert_eq!(
            parallel_column_owned,
            precision == RetainedCrossPrecision::F64
        );

        if precision == RetainedCrossPrecision::F32 {
            assert_eq!(parallel.core.values, serial.core.values);
            assert_eq!(parallel.core.gradient, serial.core.gradient);
            assert_eq!(parallel.core.full_gradient, serial.core.full_gradient);
            assert_eq!(parallel.core.diagonal, serial.core.diagonal);
            assert_eq!(parallel_assembly.cost, serial_assembly.cost);
            assert_eq!(
                parallel_assembly.point_model_reduction,
                serial_assembly.point_model_reduction
            );
        } else {
            assert_materialization_close(&parallel.core.values, &serial.core.values, precision);
            assert_materialization_close(&parallel.core.gradient, &serial.core.gradient, precision);
            assert_materialization_close(
                &parallel.core.full_gradient,
                &serial.core.full_gradient,
                precision,
            );
            assert_materialization_close(&parallel.core.diagonal, &serial.core.diagonal, precision);
            for (actual, expected) in [
                (parallel_assembly.cost, serial_assembly.cost),
                (
                    parallel_assembly.squared_residual,
                    serial_assembly.squared_residual,
                ),
                (
                    parallel_assembly.point_model_reduction,
                    serial_assembly.point_model_reduction,
                ),
            ] {
                assert!(
                    (actual - expected).abs() <= 512.0 * f64::EPSILON * expected.abs().max(1.0)
                );
            }
        }
        assert_eq!(
            parallel_assembly.weak_point_count,
            serial_assembly.weak_point_count
        );
    }
}

#[test]
fn retained_pcg_meets_the_true_residual_guard() {
    let fixture = fixture(32, 512, 8);
    for damping in [1e-1, 1e-4] {
        let (model, workspace, mut retained) = retained_fixture(&fixture, damping);
        let attempt = retained.solve(context(&fixture, model), &workspace.core, None);
        let SchurAttempt::Accepted(evidence) = attempt else {
            panic!("retained PCG rejected a well-posed fixture at damping {damping:e}");
        };
        let oracle = retained.true_residual_ratio(context(&fixture, model), &workspace.core);
        assert!(evidence.terms <= IterativeSchurOptions::DEFAULT_MAXIMUM_ITERATIONS);
        assert!(oracle <= IterativeSchurOptions::DEFAULT_RELATIVE_TOLERANCE);
        assert!((oracle - evidence.relative_residual).abs() <= 1e-12 * oracle.max(1.0));
    }
}

#[test]
fn the_coarse_correction_solves_the_system_on_the_similarity_motions() {
    use crate::kernel::multi_view::schur::{SIMILARITY_GENERATORS, camera_generators};
    let fixture = fixture(32, 512, 8);
    let (model, workspace, mut retained) = retained_fixture(&fixture, 1e-4);
    let context = context(&fixture, model);
    assert!(retained.factor_preconditioner(context, &workspace.core));
    let CameraPreconditioner::TwoLevel { coarse, .. } = &mut retained.preconditioner else {
        panic!("a calibrated retained solve has a coarse space");
    };
    let mut matvec_retained = retained_fixture(&fixture, 1e-4).2;
    let core = &workspace.core;
    coarse.prepare(
        core.layout.variable_layout(&core.signature),
        context.gauge,
        context.poses,
        &[],
        |input, output| matvec_retained.apply_reduced_system(context, core, input, output),
    );
    let dimension = core.layout.dimension();
    let right: Vec<_> = (0..dimension)
        .map(|index| (0.29 * index as f64).sin())
        .collect();
    let (mut two_level, mut block_jacobi) = (vec![0.0; dimension], vec![0.0; dimension]);
    let operator = retained.reduced_blocks();
    let energy = retained
        .preconditioner
        .solve(operator, &right, &mut two_level, usize::MAX)
        .expect("the two-level preconditioner reports the block-Jacobi energy");
    retained
        .preconditioner
        .smoother()
        .solve(operator, &right, &mut block_jacobi, usize::MAX);
    assert_eq!(energy, dot(&right, &block_jacobi));
    // The coarse term z_c = M⁻¹ r − B⁻¹ r solves Nᵀ S z_c = Nᵀ r: it alone is the Galerkin
    // solution on N, which the complete M⁻¹ r, adding B⁻¹ r, is not.
    let correction: Vec<_> = two_level
        .iter()
        .zip(&block_jacobi)
        .map(|(two_level, block_jacobi)| two_level - block_jacobi)
        .collect();
    let mut product = vec![0.0; dimension];
    retained.apply_reduced_system(context, core, &correction, &mut product);
    let mut generators = vec![0.0; SIMILARITY_GENERATORS * dimension];
    camera_generators(
        core.layout.variable_layout(&core.signature),
        context.gauge,
        context.poses,
        &[],
        &mut generators,
    );
    for generator in generators.chunks_exact(dimension) {
        let (projected, expected) = (dot(generator, &product), dot(generator, &right));
        let scale = generator
            .iter()
            .zip(&right)
            .map(|(generator, right)| (generator * right).abs())
            .sum::<f64>();
        assert!(
            (projected - expected).abs() <= 1e-9 * scale,
            "{projected:e} != {expected:e}"
        );
    }
}

#[test]
fn auto_policy_uses_the_measured_observation_gate() {
    assert_eq!(auto_parallel_threads(32_767, 1), None);
    #[cfg(feature = "parallel")]
    {
        let expected = auto_available_threads().min(4);
        assert_eq!(auto_parallel_threads(32_768, 1), Some(expected.max(1)));
        let expected_cap = auto_available_threads().min(AUTO_MAXIMUM_THREADS);
        assert_eq!(
            auto_parallel_threads(usize::MAX, 1),
            Some(expected_cap.max(1))
        );
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("one-thread test pool is constructible");
        let three = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .expect("three-thread test pool is constructible");
        assert_eq!(
            one.install(|| auto_parallel_threads(usize::MAX, 1)),
            Some(1)
        );
        assert_eq!(
            three.install(|| auto_parallel_threads(usize::MAX, 1)),
            Some(3)
        );
        assert_eq!(
            three.install(|| {
                auto_parallel_threads(usize::MAX, AUTO_MAXIMUM_PARALLEL_AUXILIARY_BYTES / 2 + 1)
            }),
            None
        );
    }
    #[cfg(not(feature = "parallel"))]
    {
        assert_eq!(auto_parallel_threads(32_768, 1), None);
        assert_eq!(auto_parallel_threads(usize::MAX, 1), None);
    }

    let fixture = fixture(64, 4_096, 8);
    let (model, workspace, _retained) = retained_fixture(&fixture, 1e-4);
    let resolved = SchurMatvecWorkspace::try_new(
        RetainedSchurMatvec::Auto,
        model.observation_count(),
        workspace.core.signature.camera_count(),
        (&[], &[]),
        workspace.core.layout.dimension(),
        model.offsets(),
    )
    .expect("automatic retained operator is constructible");
    let worker_bytes = shard_bytes(
        workspace.core.signature.camera_count(),
        0,
        workspace.core.layout.dimension(),
    );
    if auto_parallel_threads(model.observation_count(), worker_bytes).is_some() {
        assert!(matches!(
            resolved,
            SchurMatvecWorkspace::PointMajorParallel(_)
        ));
        assert!(matches!(
            automatic_recomputed_matvec(
                workspace.core.signature.camera_count(),
                0,
                workspace.core.layout.dimension(),
                model.observation_count(),
            ),
            RetainedSchurMatvec::RecomputedParallel { .. }
        ));
    } else {
        assert!(matches!(resolved, SchurMatvecWorkspace::Fused));
        assert_eq!(
            automatic_recomputed_matvec(
                workspace.core.signature.camera_count(),
                0,
                workspace.core.layout.dimension(),
                model.observation_count(),
            ),
            RetainedSchurMatvec::Recomputed
        );
    }
}

#[cfg(feature = "parallel")]
#[test]
fn calibrated_auto_matvec_is_bitwise_stable_across_executor_widths() {
    let fixture = fixture(64, 4_096, 8);
    let (model, workspace, retained) = retained_fixture(&fixture, 1e-4);
    let dimension = workspace.core.layout.dimension();
    let input: Vec<_> = (0..dimension)
        .map(|index| (0.013 * index as f64).sin())
        .collect();
    let worker_bytes = shard_bytes(workspace.core.signature.camera_count(), 0, dimension);
    let logical_shards = deterministic_point_major_shards(model.observation_count(), worker_bytes)
        .expect("eligible fixture has a topology-defined shard count");

    let apply = |threads| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("test pool is constructible");
        pool.install(|| {
            let mut operator = SchurMatvecWorkspace::try_new(
                RetainedSchurMatvec::Auto,
                model.observation_count(),
                workspace.core.signature.camera_count(),
                (&[], &[]),
                dimension,
                model.offsets(),
            )
            .expect("automatic calibrated operator is constructible");
            assert_eq!(
                operator.parallel_threads(),
                Some(threads.min(logical_shards))
            );
            let SchurMatvecWorkspace::PointMajorParallel(point_major) = &operator else {
                panic!("eligible calibrated Auto must use point-major")
            };
            assert_eq!(point_major.point_ranges.len() - 1, logical_shards);

            let mut output = vec![0.0; dimension];
            operator.apply_reduced_system(
                context(&fixture, model),
                &workspace.core,
                retained.reduced_blocks(),
                &retained.point_hessians,
                &input,
                &mut output,
            );
            output.into_iter().map(f64::to_bits).collect::<Vec<_>>()
        })
    };

    let expected = apply(1);
    for threads in [2, 4, 8] {
        assert_eq!(apply(threads), expected, "{threads}-thread output drifted");
    }
}

#[test]
fn an_explicit_point_major_matvec_runs_the_topology_shards_at_any_requested_width() {
    let fixture = fixture(64, 4_096, 8);
    let (model, workspace, retained) = retained_fixture(&fixture, 1e-4);
    let dimension = workspace.core.layout.dimension();
    let input: Vec<_> = (0..dimension)
        .map(|index| (0.013 * index as f64).sin())
        .collect();
    let worker_bytes = shard_bytes(workspace.core.signature.camera_count(), 0, dimension);
    let logical_shards = deterministic_point_major_shards(model.observation_count(), worker_bytes)
        .expect("the fixture has a topology-defined shard count");
    let apply = |threads| {
        let mut operator = SchurMatvecWorkspace::try_new(
            RetainedSchurMatvec::PointMajorParallel { threads },
            model.observation_count(),
            workspace.core.signature.camera_count(),
            (&[], &[]),
            dimension,
            model.offsets(),
        )
        .expect("explicit point-major operator is constructible");
        let SchurMatvecWorkspace::PointMajorParallel(point_major) = &operator else {
            panic!("an explicit point-major policy must build the point-major operator")
        };
        assert_eq!(point_major.point_ranges.len() - 1, logical_shards);
        let mut output = vec![0.0; dimension];
        operator.apply_reduced_system(
            context(&fixture, model),
            &workspace.core,
            retained.reduced_blocks(),
            &retained.point_hessians,
            &input,
            &mut output,
        );
        output.into_iter().map(f64::to_bits).collect::<Vec<_>>()
    };
    let expected = apply(1);
    for threads in [2, 7] {
        assert_eq!(
            apply(threads),
            expected,
            "{threads} requested threads drifted"
        );
    }
}

#[cfg(feature = "parallel")]
#[test]
fn calibrated_auto_solve_is_bitwise_stable_across_executor_widths() {
    let fixture = fixture(16, 4_096, 8);
    let measurements = MultiViewMeasurements::FixedPerspective {
        observations: &fixture.observations,
        point_offsets: &fixture.offsets,
        cameras: &fixture.cameras,
    };
    let gauge = ScaleGauge::FixedBaseline { camera: 1 };

    let solve = |threads| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("test pool is constructible");
        pool.install(|| {
            let mut poses = fixture.poses.clone();
            let mut points = fixture.points.clone();
            let iterative = IterativeSchurOptions::new()
                .with_matvec(RetainedSchurMatvec::Auto)
                .with_direct_fallback(false);
            let mut workspace = SparseWorkspace::try_new(
                SparseTopology::calibrated(poses.len(), measurements, gauge),
                SparseWorkspaceOptions::iterative_schur(iterative),
            )
            .expect("automatic calibrated workspace is constructible");
            let mut report = refine_ba_multi_view_sparse(
                &mut poses,
                &mut points,
                measurements,
                gauge,
                &mut workspace,
                Options::l2(3),
                NoiseModel::Unit,
            )
            .expect("calibrated fixture solves");
            assert!(report.execution_decision.retained_threads().is_some());
            // The executor width and the bytes reserved for it, including the column-owned
            // materializer sized for the pool's workers, may differ; the budgeted bytes and every
            // numerical result must not. Clear only those fields, then compare the rest exactly.
            report.execution_decision.retained_threads = None;
            report.execution_decision.selected_workspace_bytes = 0;
            report.solver_working_set_bytes = 0;
            (poses, points, report)
        })
    };

    let expected = solve(1);
    for threads in [2, 4, 8] {
        let actual = solve(threads);
        assert_eq!(actual.0, expected.0, "{threads}-thread poses drifted");
        assert_eq!(actual.1, expected.1, "{threads}-thread points drifted");
        assert_eq!(actual.2, expected.2, "{threads}-thread report drifted");
    }
}

/// Auto's two shard estimates equal the bytes a built workspace allocates for its shards and its
/// candidate metrics, at two problem sizes and shard counts.
#[cfg(feature = "parallel")]
#[test]
fn the_shard_estimates_match_the_shards_a_workspace_allocates() {
    use crate::kernel::multi_view::self_calibration::SelfCalibratingMeasurements;
    for (cameras, points, track_length, expected_shards) in [(24, 4_096, 9, 5), (40, 6_000, 12, 9)]
    {
        let fixture = fixture(cameras, points, track_length);
        let observations = fixture.observations.len();
        let gauge = ScaleGauge::FixedBaseline { camera: 1 };
        let calibrated = MultiViewMeasurements::FixedPerspective {
            observations: &fixture.observations,
            point_offsets: &fixture.offsets,
            cameras: &fixture.cameras,
        };
        let grouped = SelfCalibratingMeasurements::new(&fixture.observations, &fixture.offsets);
        let camera_to_group: Vec<usize> = (0..cameras).map(|camera| camera % 2).collect();
        // The shard bytes of a built workspace and its reduced dimension.
        let built = |topology| {
            let matvec = RetainedSchurMatvec::PointMajorParallel { threads: 2 };
            let options = IterativeSchurOptions::new().with_matvec(matvec);
            let mut workspace = SparseWorkspace::try_new(
                topology,
                SparseWorkspaceOptions::iterative_schur(options),
            )
            .expect("the fixture topology is valid");
            let metric_bytes = workspace.core.candidate_point_metric_bytes();
            let dimension = workspace.reduced_dimension();
            let retained = workspace.take_retained_for_test().expect("retained");
            let shards = retained
                .matvec
                .shards()
                .map_or(0, |shards| shards.point_ranges.len() - 1);
            assert_eq!(shards, expected_shards);
            let bytes = retained.matvec.retained_bytes() + metric_bytes;
            (dimension, bytes, retained)
        };

        let (dimension, bytes, _) = built(SparseTopology::calibrated(cameras, calibrated, gauge));
        // Below the parallel minimum the estimate has no shard term.
        let estimate = |observations| {
            estimated_calibrated_retained_bytes(
                cameras,
                0,
                points,
                dimension,
                observations,
                0,
                false,
                |_| 0,
            )
        };
        assert_eq!(estimate(observations) - estimate(0), bytes);

        let topology = SparseTopology::grouped(cameras, 2, &camera_to_group, grouped, gauge);
        let (dimension, bytes, retained) = built(topology);
        let (blocks, edges) = (retained.blocks.len(), retained.edges.len());
        assert_eq!(
            auto_point_major_bytes(blocks, edges, 0, points, dimension, observations, |_| 0),
            bytes
        );
    }
}

/// Return the blocks, edges, offsets and dimensions of a self-calibrating reduced system: pose
/// blocks of zero, gauge (5) and full dimension, then intrinsic groups of three, zero and two
/// coordinates; pose `p` sees group `p mod 3`, with an edge when both are free. Each block is
/// positive definite.
fn split_test_blocks() -> (
    Vec<PackedBlock>,
    Vec<PoseIntrinsicEdge>,
    Vec<usize>,
    Vec<usize>,
) {
    let pose_dimensions = [0, 6, 5, 6, 6, 0, 6, 6, 6];
    let group_dimensions = [3, 0, 2];
    let dimensions: Vec<usize> = pose_dimensions
        .into_iter()
        .chain(group_dimensions)
        .collect();
    let offsets: Vec<usize> = dimensions
        .iter()
        .scan(0, |offset, &dimension| {
            let start = *offset;
            *offset += dimension;
            Some(start)
        })
        .collect();
    let value = |seed: usize| (0.37 * seed as f64).sin();
    let blocks = dimensions
        .iter()
        .enumerate()
        .map(|(block, &dimension)| {
            let mut packed = PackedBlock::default();
            for row in 0..dimension {
                for column in 0..row {
                    packed.add(row, column, 0.1 * value(31 * block + 7 * row + column));
                }
                packed.add(row, row, 2.0 + value(block + row).abs());
            }
            packed
        })
        .collect();
    let mut edges = Vec::new();
    for (pose, &pose_dimension) in pose_dimensions.iter().enumerate() {
        let group = pose % group_dimensions.len();
        if pose_dimension > 0 && group_dimensions[group] > 0 {
            let mut edge = PoseIntrinsicEdge::new(pose, pose_dimensions.len() + group);
            for (index, value_slot) in edge.values.iter_mut().enumerate() {
                *value_slot = value(101 * pose + index);
            }
            edges.push(edge);
        }
    }
    (blocks, edges, offsets, dimensions)
}

#[test]
fn split_reduction_and_block_solves_reproduce_the_whole_product_bitwise() {
    let (blocks, edges, offsets, dimensions) = split_test_blocks();
    let reduced = ReducedBlocks {
        blocks: &blocks,
        edges: &edges,
        sensor_edges: &[],
        offsets: &offsets,
        dimensions: &dimensions,
    };
    let dimension = offsets.last().unwrap() + dimensions.last().unwrap();
    let input: Vec<_> = (0..dimension)
        .map(|index| (0.11 * index as f64).cos())
        .collect();
    const SHARDS: usize = 5;
    let partials: Vec<_> = (0..SHARDS * dimension)
        .map(|index| (0.07 * index as f64).sin() * 1e3)
        .collect();
    // The serial reduction: the blocks, then the edges in order, then the partials of every
    // coordinate in shard order.
    let mut expected = vec![0.0; dimension];
    for (block, (&offset, &block_dimension)) in blocks.iter().zip(offsets.iter().zip(&dimensions)) {
        block.multiply_add(
            &input[offset..offset + block_dimension],
            &mut expected[offset..offset + block_dimension],
            block_dimension,
        );
    }
    for edge in &edges {
        let pose_offset = offsets[edge.row_block];
        let intrinsic_offset = offsets[edge.column_block];
        for pose_local in 0..dimensions[edge.row_block] {
            for intrinsic_local in 0..dimensions[edge.column_block] {
                let value = edge.values[pose_local * 3 + intrinsic_local];
                expected[pose_offset + pose_local] +=
                    value * input[intrinsic_offset + intrinsic_local];
                expected[intrinsic_offset + intrinsic_local] +=
                    value * input[pose_offset + pose_local];
            }
        }
    }
    let coupling_scale = -1.0;
    for (parameter, target) in expected.iter_mut().enumerate() {
        let coupling: f64 = partials
            .chunks(dimension)
            .map(|partial| partial[parameter])
            .sum();
        *target += coupling_scale * coupling;
    }
    let expected: Vec<_> = expected.into_iter().map(f64::to_bits).collect();

    let factors: Vec<BlockFactor> = blocks
        .iter()
        .zip(&dimensions)
        .map(|(block, &block_dimension)| {
            let mut factor = BlockFactor::default();
            let curvature: Vec<_> = (0..block_dimension)
                .map(|index| block.get(index, index))
                .collect();
            assert!(block_dimension == 0 || factor.factor(block, block_dimension, &curvature));
            factor
        })
        .collect();
    let mut whole_solution = vec![f64::NAN; dimension];
    solve_blocks(
        &factors,
        &offsets,
        &dimensions,
        &input,
        &mut whole_solution,
        usize::MAX,
    );
    let whole_solution: Vec<_> = whole_solution.into_iter().map(f64::to_bits).collect();

    let check = || {
        for leaf_blocks in [1, 2, 3, 5, 8, usize::MAX] {
            let mut output = vec![f64::NAN; dimension];
            reduce_point_major_outputs(
                reduced,
                &partials,
                dimension,
                &input,
                &mut output,
                coupling_scale,
                leaf_blocks,
            );
            let output: Vec<_> = output.into_iter().map(f64::to_bits).collect();
            assert_eq!(
                output, expected,
                "reduction, leaves of {leaf_blocks} blocks"
            );
            let mut solution = vec![f64::NAN; dimension];
            solve_blocks(
                &factors,
                &offsets,
                &dimensions,
                &input,
                &mut solution,
                leaf_blocks,
            );
            let solution: Vec<_> = solution.into_iter().map(f64::to_bits).collect();
            assert_eq!(
                solution, whole_solution,
                "block Jacobi, leaves of {leaf_blocks} blocks"
            );
        }
    };
    #[cfg(feature = "parallel")]
    rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .expect("test pool is constructible")
        .install(check);
    #[cfg(not(feature = "parallel"))]
    check();
}

#[test]
fn pcg_iteration_limit_uses_dimension_then_finite_guard() {
    assert_eq!(pcg_iteration_limit(89, 200), 89);
    assert_eq!(pcg_iteration_limit(257, 200), 200);
    assert_eq!(pcg_iteration_limit(usize::MAX, 400), 400);
}
