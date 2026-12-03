// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Sparse-workspace construction for both kinds of solve.
//!
//! ```text
//! topology + validated policy
//!   |  per kind: checks, observation model; per pose chart: canonical fixed blocks;
//!   |  signature with every camera's chart, one layout from it
//!   v
//! cross-row offsets and group runs, block columns, nonzero count
//!   |  per kind: execution estimates; Auto: symbolic factor when the direct estimate fits,
//!   |  one selection for both kinds (memory, then factor work per cross-row column)
//!   v
//! policy applied  ->  pattern and symbolic factor, direct executor, retained operator,
//!                     point-step caches, core, backend, decision receipt
//! ```
//!
//! A calibrated topology is a self-calibrating one with no intrinsic group, and both kinds take
//! the uniform charts, camera 0 fixed, or explicit per-camera masks; they still differ in their
//! checks and in what the driver docs list.
//!
//! The budget counts the numeric storage allocated after construction as if it were already
//! there, to the byte; the index structures of the exact system stay out (see
//! `budgeted_workspace_bytes`). A retained operator with cached rows on a pool materializes its
//! exact systems
//! column-owned: with the rank certificate and `f64` rows, construction builds that
//! materializer; otherwise an exact step builds it later. The direct storage of a retained
//! workspace's exact systems is counted the same way. Auto's retained estimates include the
//! topology estimate of that direct storage wherever it would exist: always, except under an
//! explicit budget that refuses it to the exact fallback steps, where it exists only with a rank
//! certificate that fits beside it.

use super::pattern::{
    analyze_reduced_pattern, pattern_groups, point_cross_offsets, reduced_block_columns,
    reduced_nonzero_count, rig_block_columns, view_block_edges,
};
use super::topology::{ReducedLayout, SelfCalibrationSignature, SparseProblemSignature};
use super::{
    CandidateLenses, DirectAssemblyState, PointCrossCache, PoseCharts, RigBuffers, SparseBackend,
    SparseScatter, SparseWorkspace, SparseWorkspaceCore, TopologyKind, WorkspacePolicy, block_runs,
    rank_certificate_len, reduced_pattern_size, reserve_direct_numeric,
};
use crate::kernel::RelativePose;
use crate::kernel::multi_view::model::ObservationModel;
use crate::kernel::multi_view::self_calibration::RadialCamera;
use crate::kernel::multi_view::sparse::api::{
    DirectSchurAssembly, RetainedCrossPrecision, RetainedSchurMatvec, SparseBundleAdjustmentError,
    SparseCameraSolver, SparseExecutionBackend, SparsePointBackSubstitution,
};
use crate::kernel::multi_view::sparse::direct_assembly::{
    DirectSchurAssemblyWorkspace, auto_direct_assembly_threads, cap_to_pool_width,
    estimated_direct_assembly_bytes,
};
use crate::kernel::multi_view::sparse::execution_policy::{
    AutomaticExecutionPlan, ExecutionEstimates, SpeedWorkload, estimated_direct_bytes,
    estimated_point_cache_bytes, explicit_decision, finish_automatic_decision, select,
    speed_frontier_applies,
};
use crate::kernel::multi_view::sparse::retained::{
    GroupRuns, RetainedSchurWorkspace, automatic_recomputed_matvec,
    estimated_calibrated_retained_bytes, estimated_self_calibrating_retained_bytes,
};
use crate::kernel::multi_view::{
    BundleAdjustmentBlock, CameraPoseVariables, FixedVariableBlocks,
    MultiViewBundleAdjustmentError, ScaleGauge, validation,
};
use crate::kernel::point_block::PackedPointBlock;
use crate::numerics::sparse::SparseCholesky;

impl SparseWorkspace {
    /// Analyze the topology of `kind` under a validated policy and allocate its storage.
    pub(super) fn build(
        camera_count: usize,
        gauge: ScaleGauge,
        fixed: FixedVariableBlocks<'_>,
        kind: TopologyKind<'_>,
        free_sensors: &[bool],
        policy: WorkspacePolicy,
    ) -> Result<Self, SparseBundleAdjustmentError> {
        // The lenses a self-calibrating model reads until a solve gives it the caller's.
        let mut candidate_lenses = Vec::new();
        let grouping = match kind {
            TopologyKind::Calibrated { .. } => None,
            TopologyKind::Grouped {
                intrinsic_group_count,
                camera_to_group,
                measurements,
                ..
            } => {
                let signature = SelfCalibrationSignature::try_new(
                    camera_count,
                    intrinsic_group_count,
                    camera_to_group,
                    measurements.observations(),
                    measurements.view_poses(),
                    fixed,
                )?;
                candidate_lenses = vec![RadialCamera::new(1.0, 0.0, 0.0); intrinsic_group_count];
                Some(signature)
            }
        };
        let (model, pose_charts) = match kind {
            TopologyKind::Calibrated {
                measurements,
                pose_charts,
            } => (ObservationModel::from(measurements), pose_charts),
            TopologyKind::Grouped {
                camera_to_group,
                measurements,
                pose_charts,
                ..
            } => (
                ObservationModel::radial_grouped(
                    measurements.observations(),
                    measurements.point_offsets(),
                    &candidate_lenses,
                    camera_to_group,
                )
                .with_view_poses(measurements.view_poses())
                .with_view_sensors(measurements.view_sensors()),
                pose_charts,
            ),
        };
        let (pose_variables, pose_masks) = match pose_charts {
            PoseCharts::Uniform(pose_variables) => (pose_variables, None),
            PoseCharts::Masks(masks) => (
                if masks.iter().all(|mask| !mask.rotation()) {
                    CameraPoseVariables::TranslationOnly
                } else {
                    CameraPoseVariables::RotationAndTranslation
                },
                Some(masks),
            ),
        };
        let point_count = model.offsets().len().saturating_sub(1);
        let intrinsic_group_count = candidate_lenses.len();
        // The sensor table holds every sensor the views name, or one per free flag.
        let rig = model.has_sensors().then(|| {
            let view_sensors = model.view_sensor_map();
            let named = view_sensors.iter().max().map_or(0, |&sensor| sensor + 1);
            RigBuffers::new(view_sensors.len(), named.max(free_sensors.len()))
        });
        match (&grouping, pose_masks) {
            (Some(_), None) => validation::topology(camera_count, point_count, model, gauge)?,
            _ => validation::topology_with_fixed_points(
                camera_count,
                point_count,
                model,
                gauge,
                fixed.points,
                pose_masks.is_none(),
            )?,
        }
        validation::fixed_topology(
            camera_count,
            point_count,
            intrinsic_group_count,
            gauge,
            fixed,
        )?;
        if let Some(masks) = pose_masks
            && masks.len() != camera_count
        {
            return Err(MultiViewBundleAdjustmentError::FixedBlockCountMismatch {
                block: BundleAdjustmentBlock::WorldToCameraPose,
                expected: camera_count,
                actual: masks.len(),
            }
            .into());
        }
        let fixed = if pose_masks.is_some() {
            fixed.canonical_with_camera_zero()
        } else {
            fixed.canonical()
        };
        // The signature holds every camera's chart: the explicit masks, or the uniform charts'
        // fixed camera 0 and one chart for the others. The layout gives each its coordinates.
        let signature = SparseProblemSignature::try_new(
            camera_count,
            model.offsets(),
            (0..model.observation_count()).map(|observation| model.camera(observation)),
            gauge,
            pose_variables,
            fixed,
        )?;
        let signature = match pose_masks {
            Some(masks) => signature.with_pose_masks(masks, fixed),
            None => signature,
        };
        // Free sensors name every sensor of the views' sensor map.
        if !free_sensors.is_empty()
            && let Some(view) = model
                .view_sensor_map()
                .iter()
                .position(|&sensor| sensor >= free_sensors.len())
                .or_else(|| (!model.has_sensors()).then_some(0))
        {
            return Err(MultiViewBundleAdjustmentError::InvalidViewSensor { view }.into());
        }
        let signature = signature.with_sensors(model.view_sensor_map(), free_sensors);
        let layout = ReducedLayout::try_new(
            signature.pose_masks(),
            gauge,
            intrinsic_group_count,
            fixed,
            free_sensors,
        )?;
        let camera_dimensions = layout.camera_dimensions();
        let intrinsic_dimensions = layout.intrinsic_dimensions();
        let sensor_dimensions = layout.sensor_dimensions();
        let free_sensor_blocks = layout.has_free_sensors();
        let depth_sensor_count = if free_sensor_blocks {
            free_sensors.len()
        } else {
            0
        };
        let dimension = layout.dimension();
        let cross_len = dimension
            .checked_mul(3)
            .ok_or(MultiViewBundleAdjustmentError::CameraCapacityOverflow)?;
        let signature = if grouping.is_none() {
            signature.with_model_identity(model.identity())
        } else {
            signature
        };

        // The cross rows serve the cached point steps, the retained operator, the direct
        // executor and Auto's estimates.
        let cross_rows_requested = policy.point_back_substitution
            == SparsePointBackSubstitution::Cached
            || policy.auto_memory_budget.is_some()
            || policy.camera_solver == SparseCameraSolver::IterativeSchur;
        let (point_cross_offsets, active_block_references) = if cross_rows_requested {
            point_cross_offsets(
                model,
                point_count,
                camera_dimensions,
                intrinsic_dimensions,
                sensor_dimensions,
                fixed.points,
            )?
        } else {
            (Vec::new(), 0)
        };
        // A rig with free sensors reads its global blocks for its pattern too.
        let group_runs = match &grouping {
            Some(grouping) if !point_cross_offsets.is_empty() || free_sensor_blocks => {
                GroupRuns::try_new(
                    model,
                    Some(grouping.row_groups()),
                    signature.point_pose_offsets(),
                    intrinsic_dimensions,
                    sensor_dimensions,
                    fixed.points,
                )?
            }
            None if free_sensor_blocks => GroupRuns::try_new(
                model,
                None,
                signature.point_pose_offsets(),
                intrinsic_dimensions,
                sensor_dimensions,
                fixed.points,
            )?,
            _ => GroupRuns::default(),
        };
        let block_offsets = layout.block_offsets();
        let block_dimensions = layout.block_dimensions();
        // The block pairs one observation of a rig with free sensors couples.
        let view_edges = if free_sensor_blocks {
            view_block_edges(
                model,
                camera_count,
                intrinsic_group_count,
                &block_dimensions,
            )
        } else {
            Vec::new()
        };
        let point_cross_count = point_cross_offsets.last().copied().unwrap_or(0);
        // A retained-only self-calibrating solve without a direct fallback never consumes the
        // explicit reduced graph: skip its potentially quadratic-in-track-length construction.
        // With a fallback, the budget counts its entries here, and the first exact step builds
        // it again.
        let block_columns = (grouping.is_none()
            || policy.auto_memory_budget.is_some()
            || policy.camera_solver == SparseCameraSolver::DirectLlt
            || policy.exact_camera_rank_diagnostics
            || policy.iterative_direct_fallback)
            .then(|| {
                if free_sensor_blocks {
                    let (global_offsets, globals) = group_runs.global_blocks();
                    return rig_block_columns(
                        signature.point_pose_offsets(),
                        signature.point_poses(),
                        global_offsets,
                        globals,
                        camera_count,
                        &block_dimensions,
                        &view_edges,
                        fixed.points,
                    );
                }
                let (camera_to_group, view_rows) =
                    pattern_groups(grouping.as_ref(), signature.point_offsets());
                reduced_block_columns(
                    signature.point_pose_offsets(),
                    signature.point_poses(),
                    camera_to_group,
                    view_rows,
                    camera_dimensions,
                    intrinsic_dimensions,
                    fixed.points,
                )
            });
        // Each free camera with each free group it is seen through.
        let pose_group_edges = grouping.as_ref().map_or(Vec::new(), |grouping| {
            grouping
                .camera_group_pairs()
                .iter()
                .copied()
                .filter(|&(camera, group)| {
                    camera_dimensions[camera] > 0 && intrinsic_dimensions[group] > 0
                })
                .collect::<Vec<_>>()
        });
        let base_block_edges = if free_sensor_blocks {
            view_edges
        } else {
            pose_group_edges
                .iter()
                .map(|&(camera, group)| (camera_count + group, camera))
                .collect::<Vec<_>>()
        };
        let rig_block_edges = if free_sensor_blocks {
            base_block_edges.clone()
        } else {
            Vec::new()
        };
        let first_sensor_block = camera_count + intrinsic_group_count;
        let sensor_edge_count = base_block_edges
            .iter()
            .filter(|&&(block, _)| block >= first_sensor_block)
            .count();
        let reduced_nonzero_count = block_columns.as_ref().map_or(0, |block_columns| {
            reduced_nonzero_count(block_columns, &block_dimensions)
        });
        // The direct storage of a retained operator's exact systems, the final rank certificate
        // and the fallback steps, estimated from the reduced pattern alone: no symbolic factor is
        // analyzed before the budget admits the direct storage. Auto counts it only where it
        // would exist, and the budget then counts the exact storage.
        let exact_system_bytes = estimated_direct_bytes(reduced_nonzero_count, 0, 0);
        // A calibrated direct assembly counts the unique point-pose incidence: a repeated
        // observation adds no cross block, so it adds no work.
        let direct_point_observations = match grouping {
            None => signature.point_pose_offsets().last().copied().unwrap_or(0),
            Some(_) => model.observation_count(),
        };
        let direct_assembly_plan = |direct_assembly, point_back_substitution, camera_solver| {
            resolve_direct_assembly_plan(
                direct_assembly,
                point_back_substitution,
                camera_solver,
                &point_cross_offsets,
                DirectAssemblyTopologySize {
                    point_observations: direct_point_observations,
                    active_block_references,
                    block_count: block_dimensions.len(),
                    base_edge_count: base_block_edges.len(),
                    dimension,
                },
            )
        };
        let estimated_direct_assembly = direct_assembly_plan(
            DirectSchurAssembly::Auto,
            SparsePointBackSubstitution::Cached,
            SparseCameraSolver::DirectLlt,
        );
        // The column-owned materializer of a retained operator's cached rows on its pool: the
        // direct executor over the unique point-pose incidence, which reads the point blocks from
        // the operator.
        let materializer_bytes = {
            let point_count = point_cross_offsets.len().saturating_sub(1);
            let point_observations = signature.point_pose_offsets().last().copied().unwrap_or(0);
            let (block_count, base_edge_count) = (block_dimensions.len(), base_block_edges.len());
            move |threads| {
                estimated_direct_assembly_bytes(
                    threads,
                    point_count,
                    point_observations,
                    active_block_references,
                    block_count,
                    base_edge_count,
                    dimension,
                )
                .saturating_sub(point_count.saturating_mul(std::mem::size_of::<PackedPointBlock>()))
            }
        };
        let execution_estimates = match &grouping {
            None => {
                let cached_point_bytes = estimated_point_cache_bytes(
                    point_count,
                    point_cross_count,
                    true,
                    Some(RetainedCrossPrecision::F64),
                );
                let cached_point_bytes_f32 = estimated_point_cache_bytes(
                    point_count,
                    point_cross_count,
                    true,
                    Some(RetainedCrossPrecision::F32),
                );
                let recomputed_point_bytes =
                    estimated_point_cache_bytes(point_count, point_cross_count, false, None);
                let retained = |point_cache_bytes, recomputed| {
                    estimated_calibrated_retained_bytes(
                        block_dimensions.len(),
                        sensor_edge_count,
                        point_count,
                        dimension,
                        model.observation_count(),
                        point_cache_bytes,
                        recomputed,
                        materializer_bytes,
                    )
                };
                ExecutionEstimates {
                    direct: estimated_direct_bytes(
                        reduced_nonzero_count,
                        cached_point_bytes,
                        estimated_direct_assembly.estimated_bytes,
                    ),
                    cached_retained: retained(cached_point_bytes, false),
                    cached_retained_f32: Some(retained(cached_point_bytes_f32, false)),
                    recomputed_retained: Some(retained(recomputed_point_bytes, true)),
                    exact_systems: exact_system_bytes,
                }
            }
            Some(_) => ExecutionEstimates {
                direct: estimated_direct_bytes(
                    reduced_nonzero_count,
                    estimated_point_cache_bytes(
                        point_count,
                        point_cross_count,
                        true,
                        Some(RetainedCrossPrecision::F64),
                    ),
                    estimated_direct_assembly.estimated_bytes,
                ),
                cached_retained: estimated_self_calibrating_retained_bytes(
                    block_dimensions.len(),
                    pose_group_edges.len(),
                    sensor_edge_count,
                    point_count,
                    point_cross_count,
                    dimension,
                    model.observation_count(),
                    estimated_point_cache_bytes(
                        point_count,
                        point_cross_count,
                        true,
                        Some(RetainedCrossPrecision::F64),
                    ),
                    materializer_bytes,
                ),
                cached_retained_f32: None,
                recomputed_retained: None,
                exact_systems: exact_system_bytes,
            },
        };
        // Auto's speed frontier reads the work of one factorization from the symbolic analysis
        // of the reduced pattern, which the selected backend then reuses for its direct steps,
        // its rank certificate or the count of its lazy direct storage. Where the direct estimate
        // does not fit the budget, memory alone decides and nothing is analyzed here.
        let mut auto_analysis = match policy.auto_memory_budget {
            Some(budget) if speed_frontier_applies(budget, execution_estimates.direct) => {
                let block_columns = block_columns
                    .as_ref()
                    .ok_or(SparseBundleAdjustmentError::SymbolicFactorization)?;
                Some(analyze_reduced_pattern(
                    dimension,
                    block_columns,
                    &block_offsets,
                    &block_dimensions,
                )?)
            }
            _ => None,
        };
        let speed_workload = auto_analysis.as_ref().map(|(cholesky, _)| SpeedWorkload {
            factor_work: cholesky.factorization_work(),
            cross_columns: point_cross_count,
            self_calibrating: intrinsic_dimensions.iter().any(|&dimension| dimension > 0),
        });
        let automatic_plan: Option<AutomaticExecutionPlan> = policy
            .auto_memory_budget
            .map(|budget| select(budget, execution_estimates, speed_workload))
            .transpose()?;
        // Auto estimates no recomputed operator for intrinsic groups, so it never selects one.
        let recomputed_matvec = grouping.is_none().then(|| {
            automatic_recomputed_matvec(
                block_dimensions.len(),
                sensor_edge_count,
                dimension,
                model.observation_count(),
            )
        });
        let policy = policy.select(automatic_plan, recomputed_matvec)?;
        let WorkspacePolicy {
            point_back_substitution,
            camera_solver,
            retained_matvec,
            retained_cross_precision,
            iterative_maximum_iterations,
            iterative_relative_tolerance,
            iterative_direct_fallback,
            exact_camera_rank_diagnostics,
            direct_assembly,
            ..
        } = policy;
        let recomputed_crosses = matches!(
            retained_matvec,
            RetainedSchurMatvec::Recomputed | RetainedSchurMatvec::RecomputedParallel { .. }
        );
        if grouping.is_some()
            && camera_solver == SparseCameraSolver::IterativeSchur
            && matches!(
                retained_matvec,
                RetainedSchurMatvec::RecomputedParallel { .. }
            )
        {
            return Err(SparseBundleAdjustmentError::RecomputedSchurUnsupportedForSelfCalibration);
        }

        let direct_pattern_ready =
            camera_solver == SparseCameraSolver::DirectLlt || exact_camera_rank_diagnostics;
        let analyze = || {
            let block_columns = block_columns
                .as_ref()
                .ok_or(SparseBundleAdjustmentError::SymbolicFactorization)?;
            analyze_reduced_pattern(dimension, block_columns, &block_offsets, &block_dimensions)
        };
        let (mut cholesky, scatter) = if direct_pattern_ready {
            let (cholesky, scatter) = match auto_analysis.take() {
                Some(analysis) => analysis,
                None => analyze()?,
            };
            (Some(cholesky), scatter)
        } else {
            (None, SparseScatter::empty())
        };
        let (reduced_dimension, reduced_value_count) = reduced_pattern_size(cholesky.as_ref());
        let DirectAssemblyPlan {
            threads: direct_assembly_threads,
            unallocated_bytes: unallocated_worker_bytes,
            ..
        } = direct_assembly_plan(direct_assembly, point_back_substitution, camera_solver);
        // Each kind's direct shards balance the point work of its estimate.
        let direct_point_work = match grouping {
            None => signature.point_pose_offsets(),
            Some(_) => model.offsets(),
        };
        let direct_assembly_workspace = direct_assembly_threads
            .map(|threads| {
                DirectSchurAssemblyWorkspace::try_new(
                    threads,
                    direct_point_work,
                    &point_cross_offsets,
                    block_runs(&signature, &layout, &group_runs),
                    &block_dimensions,
                    &base_block_edges,
                    reduced_dimension,
                    reduced_value_count,
                    &scatter,
                    None,
                )
            })
            .transpose()?;
        let direct_point_hessians = if direct_assembly_workspace.is_some() {
            vec![Default::default(); point_count]
        } else {
            Vec::new()
        };
        let reserve_values = camera_solver == SparseCameraSolver::DirectLlt
            || (grouping.is_some() && exact_camera_rank_diagnostics);
        let values = if reserve_values {
            vec![0.0; reserve_direct_numeric(&mut cholesky)?]
        } else {
            Vec::new()
        };
        // The direct storage the budget counts before a solve allocates it, to the byte: the
        // reduced values, the factor and its scratch. With the rank certificate, the first solve
        // reserves them on the pattern analyzed above. Without it, the first exact step analyzes
        // the pattern and reserves them, unless an explicit budget excluded them, which makes
        // that step refuse them; construction analyzes the pattern too, only to count them, and
        // drops it, so the storage stays lazy.
        let direct_numeric_bytes = |cholesky: &SparseCholesky| {
            cholesky
                .pattern()
                .value_count()
                .saturating_mul(std::mem::size_of::<f64>())
                .saturating_add(cholesky.bytes_to_reserve(1))
        };
        let unallocated_direct_bytes = match &cholesky {
            _ if reserve_values => 0,
            Some(cholesky) => direct_numeric_bytes(cholesky),
            None if camera_solver == SparseCameraSolver::IterativeSchur
                && iterative_direct_fallback
                && !automatic_plan
                    .as_ref()
                    .is_some_and(AutomaticExecutionPlan::excludes_lazy_direct_storage) =>
            {
                let (cholesky, _) = match auto_analysis.take() {
                    Some(analysis) => analysis,
                    None => analyze()?,
                };
                direct_numeric_bytes(&cholesky)
            }
            None => 0,
        };
        let retained = if camera_solver == SparseCameraSolver::IterativeSchur {
            // Calibrated shards balance their observations, self-calibrating ones their rows.
            let retained_point_work = match grouping {
                None => model.offsets(),
                Some(_) => &point_cross_offsets,
            };
            // The base edges of a rig with free sensors list each sensor's blocks after the
            // pose-to-group pairs, ordered by sensor.
            let sensor_block_edges: Vec<_> = if free_sensor_blocks {
                base_block_edges
                    .iter()
                    .copied()
                    .filter(|&(sensor_block, _)| sensor_block >= first_sensor_block)
                    .collect()
            } else {
                Vec::new()
            };
            Some(RetainedSchurWorkspace::try_new(
                layout.camera_offsets(),
                camera_dimensions,
                layout.global_offsets(),
                layout.global_dimensions(),
                intrinsic_group_count,
                grouping.is_some(),
                &pose_group_edges,
                &sensor_block_edges,
                point_count,
                model.observation_count(),
                retained_point_work,
                retained_matvec,
                iterative_maximum_iterations,
                iterative_relative_tolerance,
            )?)
        } else {
            None
        };
        let retained_parallel = retained
            .as_ref()
            .and_then(RetainedSchurWorkspace::parallel_threads)
            .is_some();
        // Point steps come from the cached rows, which a recomputing operator does not keep.
        let point_back_substitution = if recomputed_crosses {
            SparsePointBackSubstitution::Recompute
        } else {
            point_back_substitution
        };
        let point_step_cache_count =
            if point_back_substitution == SparsePointBackSubstitution::Cached {
                point_count
            } else {
                0
            };
        // Candidate points run in parallel, then sum in point order from this buffer, on the
        // pool of the column-owned direct assembly or of a parallel retained operator.
        let parallel_candidates = cfg!(feature = "parallel")
            && (direct_assembly_workspace.is_some() || retained_parallel);
        let candidate_point_metrics = if parallel_candidates {
            vec![[0.0; 2]; point_count]
        } else {
            Vec::new()
        };
        let anchored_six_camera_layout = !free_sensor_blocks
            && intrinsic_dimensions.iter().all(|&dimension| dimension == 0)
            && camera_dimensions.first() == Some(&0)
            && camera_dimensions[1..]
                .iter()
                .all(|&camera_dimension| camera_dimension == 6);
        // Like the other camera vectors, the rank certificate's scratch grows with the dimension
        // alone.
        let rank_certificate = if exact_camera_rank_diagnostics {
            vec![0.0; rank_certificate_len(dimension)]
        } else {
            Vec::new()
        };
        let sensor_covariances = if exact_camera_rank_diagnostics {
            let free_sensors = layout.sensor_dimensions().iter().filter(|&&size| size > 0);
            Vec::with_capacity(free_sensors.count())
        } else {
            Vec::new()
        };
        let placeholder_decision = explicit_decision(
            if recomputed_crosses {
                SparseExecutionBackend::RecomputedIterativeSchur
            } else if camera_solver.uses_retained_schur() {
                SparseExecutionBackend::CachedIterativeSchur
            } else {
                SparseExecutionBackend::DirectLlt
            },
            0,
            0,
            direct_assembly_threads,
            retained
                .as_ref()
                .and_then(RetainedSchurWorkspace::parallel_threads),
        );
        let identity = RelativePose::new(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [0.0; 3],
        );
        let core = SparseWorkspaceCore {
            execution_decision: placeholder_decision,
            signature,
            point_back_substitution,
            layout,
            anchored_six_camera_layout,
            candidate_poses: vec![identity; camera_count],
            // A free sensor's depth follows the cameras'.
            camera_depths: vec![0.0; camera_count + depth_sensor_count],
            camera_depth_counts: vec![0; camera_count + depth_sensor_count],
            candidate_points: vec![[0.0; 3]; point_count],
            candidate_point_metrics,
            deactivation: None,
            input: None,
            cholesky,
            reduced_nonzero_count,
            values,
            scatter,
            exact_camera_rank_diagnostics,
            iterative_direct_fallback,
            initial_damping: camera_solver.default_initial_damping(),
            single_use: false,
            resumes: false,
            rank_certificate,
            rank_deficient_cameras: Vec::new(),
            rank_deficient_sensors: Vec::new(),
            sensor_covariances,
            #[cfg(test)]
            fail_next_direct_storage_for_test: false,
            #[cfg(test)]
            speed_workload_for_test: speed_workload,
            gradient: vec![0.0; dimension],
            full_gradient: vec![0.0; dimension],
            step: vec![0.0; dimension],
            diagonal: vec![0.0; dimension],
            cross: vec![0.0; cross_len],
            active_parameters: vec![0; dimension],
            parameter_marks: vec![false; dimension],
            point_cache_valid: vec![false; point_step_cache_count],
            point_inverse_gradients: vec![[0.0; 3]; point_step_cache_count],
            point_damping_diagonals: vec![[0.0; 3]; point_step_cache_count],
            point_cross_offsets,
            group_runs,
            rig_block_edges,
            point_inverse_cross_values: PointCrossCache::new(
                point_cross_count,
                retained_cross_precision,
                !recomputed_crosses,
            ),
        };
        let backend = match retained {
            Some(retained) => SparseBackend::Retained(Box::new(retained)),
            None => SparseBackend::Direct(DirectAssemblyState::new(
                direct_assembly_workspace,
                direct_point_hessians,
            )),
        };
        // A solve, and its factorizations, run on any worker of the backend's pool, so every
        // worker gets faer's packing buffer now rather than in a later solve.
        #[cfg(feature = "parallel")]
        if let Some(pool) = backend.thread_pool() {
            pool.install(crate::numerics::sparse::warm_up_workers);
        }
        let mut workspace = Self {
            core,
            backend,
            lenses: grouping.map(|signature| CandidateLenses {
                signature,
                candidates: candidate_lenses,
            }),
            rig,
        };
        // Bytes the budget counts that construction does not allocate: Auto's direct workers
        // beyond the pool width, those of the materializer, and the direct storage.
        let unallocated_bytes = unallocated_worker_bytes
            .saturating_add(workspace.reserve_materializer(materializer_bytes)?)
            .saturating_add(unallocated_direct_bytes);
        workspace.core.execution_decision = match automatic_plan {
            Some(plan) => finish_automatic_decision(
                plan,
                workspace.solver_specific_working_set_bytes(),
                unallocated_bytes,
                workspace.direct_schur_parallel_threads(),
                workspace.retained_schur_parallel_threads(),
            ),
            None => explicit_decision(
                placeholder_decision.selected_backend(),
                workspace.solver_specific_working_set_bytes(),
                unallocated_bytes,
                workspace.direct_schur_parallel_threads(),
                workspace.retained_schur_parallel_threads(),
            ),
        };
        Ok(workspace)
    }

    /// Build the column-owned materializer of a retained operator's cached rows on its pool when
    /// the exact rank certificate reads `f64` rows through it: the final exact system builds it
    /// anyway, and construction may allocate. Returns the materializer bytes the budget counts
    /// beyond what this allocated, `materializer_bytes` at the budgeted workers: the workers a
    /// narrower pool leaves out, or every one when only an exact step can build it, later.
    #[cfg(feature = "parallel")]
    fn reserve_materializer(
        &mut self,
        materializer_bytes: impl Fn(usize) -> usize,
    ) -> Result<usize, SparseBundleAdjustmentError> {
        let Self { core, backend, .. } = self;
        let SparseBackend::Retained(retained) = backend else {
            return Ok(0);
        };
        let Some((threads, budgeted_threads)) = retained.materializer_threads() else {
            return Ok(0);
        };
        let f64_rows = core.point_inverse_cross_values.f64_rows().is_some();
        if core.exact_camera_rank_diagnostics && f64_rows {
            retained.ensure_fallback_materializer(core)?;
            Ok(materializer_bytes(budgeted_threads).saturating_sub(materializer_bytes(threads)))
        } else if core.iterative_direct_fallback || f64_rows {
            // An exact step, or the exact system of a covariance or certification, builds it.
            Ok(materializer_bytes(budgeted_threads))
        } else {
            Ok(0)
        }
    }

    /// Without the `parallel` feature no operator has a pool, so none has a materializer.
    #[cfg(not(feature = "parallel"))]
    fn reserve_materializer(
        &mut self,
        _materializer_bytes: impl Fn(usize) -> usize,
    ) -> Result<usize, SparseBundleAdjustmentError> {
        Ok(0)
    }
}

#[derive(Clone, Copy)]
struct DirectAssemblyTopologySize {
    point_observations: usize,
    active_block_references: usize,
    block_count: usize,
    base_edge_count: usize,
    dimension: usize,
}

#[derive(Clone, Copy)]
struct DirectAssemblyPlan {
    /// Column-owned workers to allocate, at most the pool width under `Auto`.
    threads: Option<usize>,
    /// Auxiliary bytes of the workers the topology admits, which the budget decisions read.
    estimated_bytes: usize,
    /// The part of `estimated_bytes` that a pool narrower than the topology leaves unallocated.
    unallocated_bytes: usize,
}

/// The column-owned direct-assembly workers of `policy` and their scratch; none for a retained
/// solver, and none under `Auto` for point steps recomputed rather than cached from the rows the
/// executor writes.
fn resolve_direct_assembly_plan(
    policy: DirectSchurAssembly,
    point_back_substitution: SparsePointBackSubstitution,
    camera_solver: SparseCameraSolver,
    point_cross_offsets: &[usize],
    topology: DirectAssemblyTopologySize,
) -> DirectAssemblyPlan {
    const SERIAL: DirectAssemblyPlan = DirectAssemblyPlan {
        threads: None,
        estimated_bytes: 0,
        unallocated_bytes: 0,
    };
    if camera_solver != SparseCameraSolver::DirectLlt {
        return SERIAL;
    }
    let estimate = |threads| {
        estimated_direct_assembly_bytes(
            threads,
            point_cross_offsets.len().saturating_sub(1),
            topology.point_observations,
            topology.active_block_references,
            topology.block_count,
            topology.base_edge_count,
            topology.dimension,
        )
    };
    match policy {
        DirectSchurAssembly::Serial => SERIAL,
        DirectSchurAssembly::Parallel { threads } => DirectAssemblyPlan {
            threads: Some(threads),
            estimated_bytes: estimate(threads),
            unallocated_bytes: 0,
        },
        DirectSchurAssembly::Auto => {
            if point_back_substitution != SparsePointBackSubstitution::Cached {
                return SERIAL;
            }
            let coupling_terms = point_cross_offsets
                .windows(2)
                .map(|range| {
                    let dimension = range[1].saturating_sub(range[0]);
                    dimension.saturating_mul(dimension.saturating_add(1)) / 2
                })
                .fold(0usize, usize::saturating_add);
            let threads =
                auto_direct_assembly_threads(coupling_terms, topology.point_observations, estimate);
            let allocated = threads.map(cap_to_pool_width);
            let estimated_bytes = threads.map_or(0, estimate);
            DirectAssemblyPlan {
                threads: allocated,
                estimated_bytes,
                unallocated_bytes: estimated_bytes.saturating_sub(allocated.map_or(0, estimate)),
            }
        }
    }
}
