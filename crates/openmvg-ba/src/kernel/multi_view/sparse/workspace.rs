// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Topology-specific sparse storage and symbolic analysis.

mod construction;
mod pattern;
#[cfg(test)]
mod tests;
mod topology;

pub(super) use topology::RowGroups;
use topology::{ReducedLayout, SelfCalibrationSignature, SparseProblemSignature};

use super::super::super::RelativePose;
use super::super::super::point_block::PackedPointBlock;
use super::super::schur::PointCrossCacheMut;
use super::super::self_calibration::RadialCamera;
use super::api::{
    DirectSchurAssembly, IterativeSchurOptions, RetainedCrossPrecision, RetainedSchurMatvec,
    SparseBundleAdjustmentError, SparseCameraSolver, SparseExecutionBackend,
    SparseExecutionDecision, SparsePointBackSubstitution, SparseWorkspaceMemoryBudget,
    SparseWorkspaceOptions,
};
use super::candidate::PointMetrics;
use super::deactivation::{PointDeactivation, SolveState};
use super::direct_assembly::DirectSchurAssemblyWorkspace;
use super::driver::runs_warm_up;
use super::execution_policy::{AutomaticExecutionPlan, lazy_direct_storage_excluded};
use super::retained::{BlockRuns, GroupRuns, RetainedSchurWorkspace};
use crate::kernel::multi_view::model::ObservationModel;
use crate::kernel::multi_view::self_calibration::SelfCalibratingMeasurements;
use crate::kernel::multi_view::{
    CameraPoseVariables, FixedVariableBlocks, MultiViewMeasurements, ScaleGauge,
};
use crate::numerics::refine::Options;
use crate::numerics::sparse::SparseCholesky;

/// How a direct workspace assembles its reduced system: serially, or column-owned with the point
/// blocks the executor reads.
pub(super) enum DirectAssemblyState {
    Serial,
    ColumnOwned {
        executor: Box<DirectSchurAssemblyWorkspace>,
        point_hessians: Vec<PackedPointBlock>,
    },
}

impl DirectAssemblyState {
    fn new(
        executor: Option<DirectSchurAssemblyWorkspace>,
        point_hessians: Vec<PackedPointBlock>,
    ) -> Self {
        match executor {
            Some(executor) => Self::ColumnOwned {
                executor: Box::new(executor),
                point_hessians,
            },
            None => Self::Serial,
        }
    }

    fn parallel_threads(&self) -> Option<usize> {
        match self {
            Self::Serial => None,
            Self::ColumnOwned { executor, .. } => executor.parallel_threads(),
        }
    }

    #[cfg(feature = "parallel")]
    pub(super) fn thread_pool(&self) -> Option<&std::sync::Arc<rayon::ThreadPool>> {
        match self {
            Self::Serial => None,
            Self::ColumnOwned { executor, .. } => Some(executor.thread_pool()),
        }
    }

    fn auxiliary_bytes(&self) -> usize {
        match self {
            Self::Serial => 0,
            Self::ColumnOwned {
                executor,
                point_hessians,
            } => {
                executor.auxiliary_bytes()
                    + point_hessians.capacity() * std::mem::size_of::<PackedPointBlock>()
            }
        }
    }
}

/// The camera solver of a workspace and its storage.
pub(super) enum SparseBackend {
    /// Exact LLT of the materialized reduced system.
    Direct(DirectAssemblyState),
    /// Retained Schur-PCG over the pose blocks and, for self-calibration, the intrinsic-group
    /// blocks.
    Retained(Box<RetainedSchurWorkspace>),
}

impl SparseBackend {
    const fn camera_solver(&self) -> SparseCameraSolver {
        match self {
            Self::Direct(_) => SparseCameraSolver::DirectLlt,
            Self::Retained(retained) => retained.camera_solver(),
        }
    }

    /// Run `operation` on the backend's worker pool, or return `None` when it has none.
    #[cfg(feature = "parallel")]
    pub(super) fn install_parallel<R: Send>(
        &self,
        operation: impl FnOnce() -> R + Send,
    ) -> Option<R> {
        self.thread_pool().map(|pool| pool.install(operation))
    }

    #[cfg(feature = "parallel")]
    fn thread_pool(&self) -> Option<&std::sync::Arc<rayon::ThreadPool>> {
        match self {
            Self::Direct(state) => state.thread_pool(),
            Self::Retained(retained) => retained.thread_pool(),
        }
    }
}

/// The backend controls of a sparse workspace, resolved from [`SparseWorkspaceOptions`]; Auto
/// replaces most of them once it has selected a backend.
#[derive(Clone, Copy)]
struct WorkspacePolicy {
    auto_memory_budget: Option<SparseWorkspaceMemoryBudget>,
    point_back_substitution: SparsePointBackSubstitution,
    camera_solver: SparseCameraSolver,
    retained_matvec: RetainedSchurMatvec,
    retained_cross_precision: RetainedCrossPrecision,
    iterative_maximum_iterations: usize,
    iterative_relative_tolerance: f64,
    iterative_direct_fallback: bool,
    exact_camera_rank_diagnostics: bool,
    direct_assembly: DirectSchurAssembly,
}

impl WorkspacePolicy {
    /// The policy of `options`, or why it is invalid.
    fn try_from_options(
        options: SparseWorkspaceOptions,
    ) -> Result<Self, SparseBundleAdjustmentError> {
        let mut policy = Self {
            auto_memory_budget: None,
            point_back_substitution: SparsePointBackSubstitution::Cached,
            camera_solver: SparseCameraSolver::DirectLlt,
            retained_matvec: RetainedSchurMatvec::Fused,
            retained_cross_precision: RetainedCrossPrecision::F64,
            iterative_maximum_iterations: IterativeSchurOptions::DEFAULT_MAXIMUM_ITERATIONS,
            iterative_relative_tolerance: IterativeSchurOptions::DEFAULT_RELATIVE_TOLERANCE,
            iterative_direct_fallback: true,
            exact_camera_rank_diagnostics: true,
            direct_assembly: DirectSchurAssembly::Serial,
        };
        match options {
            SparseWorkspaceOptions::Auto {
                memory_budget,
                iterative_relative_tolerance_bits,
            } => {
                policy.auto_memory_budget = Some(memory_budget);
                policy.iterative_relative_tolerance =
                    f64::from_bits(iterative_relative_tolerance_bits);
                policy.direct_assembly = DirectSchurAssembly::Auto;
            }
            SparseWorkspaceOptions::Direct {
                point_back_substitution,
            } => policy.point_back_substitution = point_back_substitution,
            SparseWorkspaceOptions::DirectWithAssembly {
                point_back_substitution,
                assembly,
            } => {
                policy.point_back_substitution = point_back_substitution;
                policy.direct_assembly = assembly;
            }
            SparseWorkspaceOptions::IterativeSchur(iterative) => {
                policy.camera_solver = SparseCameraSolver::IterativeSchur;
                policy.retained_matvec = iterative.matvec();
                policy.retained_cross_precision = iterative.cross_precision();
                policy.iterative_maximum_iterations = iterative.maximum_iterations();
                policy.iterative_relative_tolerance = iterative.relative_tolerance();
                policy.iterative_direct_fallback = iterative.direct_fallback();
                policy.exact_camera_rank_diagnostics = iterative.exact_camera_rank_diagnostics();
            }
        }
        if matches!(
            policy.direct_assembly,
            DirectSchurAssembly::Parallel { threads: 0 }
        ) {
            return Err(SparseBundleAdjustmentError::DirectSchurThreadsMustBePositive);
        }
        if matches!(policy.direct_assembly, DirectSchurAssembly::Parallel { .. })
            && policy.point_back_substitution != SparsePointBackSubstitution::Cached
        {
            return Err(SparseBundleAdjustmentError::DirectSchurParallelRequiresCachedPoints);
        }
        let iterative = policy.camera_solver == SparseCameraSolver::IterativeSchur;
        if iterative && policy.iterative_maximum_iterations == 0 {
            return Err(SparseBundleAdjustmentError::IterativeSchurIterationsMustBePositive);
        }
        // Auto may select retained Schur once it has seen the topology: its tolerance is checked
        // here, whatever backend it then selects.
        if (iterative || policy.auto_memory_budget.is_some())
            && !(policy.iterative_relative_tolerance.is_finite()
                && policy.iterative_relative_tolerance > 0.0
                && policy.iterative_relative_tolerance < 1.0)
        {
            return Err(SparseBundleAdjustmentError::IterativeSchurToleranceInvalid);
        }
        Ok(policy)
    }

    /// The policy of the backend Auto selected in `plan`, if any.
    ///
    /// A retained backend keeps the exact rank certificate only when its estimate fits with it
    /// ([`AutomaticExecutionPlan::rank_certificate_fits`]); a recomputed one runs
    /// `recomputed_matvec`, which only calibrated cameras have.
    fn select(
        mut self,
        plan: Option<AutomaticExecutionPlan>,
        recomputed_matvec: Option<RetainedSchurMatvec>,
    ) -> Result<Self, SparseBundleAdjustmentError> {
        let Some(plan) = plan else {
            return Ok(self);
        };
        self.retained_cross_precision = plan.retained_cross_precision;
        match plan.selected {
            SparseExecutionBackend::DirectLlt => {
                self.point_back_substitution = SparsePointBackSubstitution::Cached;
                self.camera_solver = SparseCameraSolver::DirectLlt;
                self.direct_assembly = DirectSchurAssembly::Auto;
                self.retained_matvec = RetainedSchurMatvec::Fused;
                self.exact_camera_rank_diagnostics = true;
            }
            SparseExecutionBackend::CachedIterativeSchur => {
                self.point_back_substitution = SparsePointBackSubstitution::Cached;
                self.camera_solver = SparseCameraSolver::IterativeSchur;
                self.direct_assembly = DirectSchurAssembly::Serial;
                self.retained_matvec = RetainedSchurMatvec::Auto;
                // Speed selects the iterative steps; a commit gate still needs the rank
                // certificate, so keep its one final factorization whenever it fits.
                self.exact_camera_rank_diagnostics &= plan.rank_certificate_fits();
            }
            SparseExecutionBackend::RecomputedIterativeSchur => {
                self.point_back_substitution = SparsePointBackSubstitution::Recompute;
                self.camera_solver = SparseCameraSolver::IterativeSchur;
                self.direct_assembly = DirectSchurAssembly::Serial;
                self.retained_matvec = recomputed_matvec.ok_or(
                    SparseBundleAdjustmentError::RecomputedSchurUnsupportedForSelfCalibration,
                )?;
                self.exact_camera_rank_diagnostics &= plan.rank_certificate_fits();
            }
        }
        Ok(self)
    }
}

/// The topology a sparse workspace is built for: the cameras and the observation tracks, the
/// gauge, the fixed blocks, the pose charts, and the intrinsic grouping of self-calibration.
///
/// All of it is part of the workspace: a solve with another topology is refused.
#[derive(Clone, Copy)]
pub struct SparseTopology<'a> {
    camera_count: usize,
    gauge: ScaleGauge,
    fixed: FixedVariableBlocks<'a>,
    kind: TopologyKind<'a>,
    free_sensors: &'a [bool],
}

#[derive(Clone, Copy)]
enum TopologyKind<'a> {
    Calibrated {
        measurements: MultiViewMeasurements<'a>,
        pose_charts: PoseCharts<'a>,
    },
    Grouped {
        intrinsic_group_count: usize,
        camera_to_group: &'a [usize],
        measurements: SelfCalibratingMeasurements<'a>,
        pose_charts: PoseCharts<'a>,
    },
}

/// The pose blocks of the cameras.
#[derive(Clone, Copy)]
enum PoseCharts<'a> {
    /// Camera 0 fixed and one chart for every other camera.
    #[cfg_attr(
        not(any(test, feature = "unstable-internals")),
        allow(dead_code, reason = "the native adjuster builds explicit masks")
    )]
    Uniform(CameraPoseVariables),
    /// One exact rotation/center mask per camera.
    Masks(&'a [crate::PoseVariables]),
}

impl<'a> SparseTopology<'a> {
    /// Calibrated cameras observing `measurements`; camera 0 is fixed and every other camera
    /// refines its rotation and translation.
    #[cfg(any(test, feature = "unstable-internals"))]
    pub const fn calibrated(
        camera_count: usize,
        measurements: MultiViewMeasurements<'a>,
        gauge: ScaleGauge,
    ) -> Self {
        Self::calibrated_with_pose_variables(
            camera_count,
            measurements,
            gauge,
            CameraPoseVariables::RotationAndTranslation,
        )
    }

    /// Calibrated cameras observing `measurements`; camera 0 is fixed and every other camera
    /// refines `pose_variables`.
    #[cfg(any(test, feature = "unstable-internals"))]
    pub const fn calibrated_with_pose_variables(
        camera_count: usize,
        measurements: MultiViewMeasurements<'a>,
        gauge: ScaleGauge,
        pose_variables: CameraPoseVariables,
    ) -> Self {
        Self {
            camera_count,
            gauge,
            fixed: FixedVariableBlocks::NONE,
            free_sensors: &[],
            kind: TopologyKind::Calibrated {
                measurements,
                pose_charts: PoseCharts::Uniform(pose_variables),
            },
        }
    }

    /// Calibrated cameras observing `measurements`, with the exact rotation/center mask of each
    /// camera in `pose_masks`.
    ///
    /// At least one camera and one point are required; track information and final rank decide
    /// whether the requested coordinates are observable. Unlike the uniform charts, no camera is
    /// fixed implicitly, and whole poses held by the fixed blocks are held whatever their mask. A
    /// baseline chart requires a center-zero reference frame; its observability is still
    /// assessed on the requested active coordinates. Cartesian projection-translation gauges are
    /// rejected for rotation-only poses; their fixed-center chart preserves translation norm,
    /// not components. Selected covariance queries return the six-coordinate marginal of a
    /// camera whose mask frees its whole pose, and of any point.
    pub const fn calibrated_with_pose_masks(
        camera_count: usize,
        measurements: MultiViewMeasurements<'a>,
        gauge: ScaleGauge,
        pose_masks: &'a [crate::PoseVariables],
    ) -> Self {
        Self {
            camera_count,
            gauge,
            fixed: FixedVariableBlocks::NONE,
            free_sensors: &[],
            kind: TopologyKind::Calibrated {
                measurements,
                pose_charts: PoseCharts::Masks(pose_masks),
            },
        }
    }

    /// Radial intrinsic groups refined with the poses and points of the cameras observing
    /// `measurements`; camera 0 is fixed and every other camera refines its rotation and
    /// translation. Every group must be referenced by a camera.
    #[cfg(any(test, feature = "unstable-internals"))]
    pub const fn grouped(
        camera_count: usize,
        intrinsic_group_count: usize,
        camera_to_group: &'a [usize],
        measurements: SelfCalibratingMeasurements<'a>,
        gauge: ScaleGauge,
    ) -> Self {
        Self {
            camera_count,
            gauge,
            fixed: FixedVariableBlocks::NONE,
            free_sensors: &[],
            kind: TopologyKind::Grouped {
                intrinsic_group_count,
                camera_to_group,
                measurements,
                pose_charts: PoseCharts::Uniform(CameraPoseVariables::RotationAndTranslation),
            },
        }
    }

    /// Radial intrinsic groups refined with the poses and points of the cameras observing
    /// `measurements`, with the exact rotation/center mask of each camera in `pose_masks`. Every
    /// group must be referenced by a camera.
    ///
    /// The pose charts are those of [`Self::calibrated_with_pose_masks`]: no camera is fixed
    /// implicitly, so the masks and the fixed blocks hold the reference frame, and the expected
    /// gauge nullity of the final rank certificate is zero.
    pub const fn grouped_with_pose_masks(
        camera_count: usize,
        intrinsic_group_count: usize,
        camera_to_group: &'a [usize],
        measurements: SelfCalibratingMeasurements<'a>,
        gauge: ScaleGauge,
        pose_masks: &'a [crate::PoseVariables],
    ) -> Self {
        Self {
            camera_count,
            gauge,
            fixed: FixedVariableBlocks::NONE,
            free_sensors: &[],
            kind: TopologyKind::Grouped {
                intrinsic_group_count,
                camera_to_group,
                measurements,
                pose_charts: PoseCharts::Masks(pose_masks),
            },
        }
    }

    /// The same topology with the blocks `fixed` marks held exactly. A calibrated topology must
    /// mark no intrinsic block.
    pub const fn with_fixed_blocks(mut self, fixed: FixedVariableBlocks<'a>) -> Self {
        self.fixed = fixed;
        self
    }

    /// The same topology with the sensors `free_sensors` marks refined, rotation and
    /// translation, as blocks of the reduced system next to the cameras and the intrinsic groups;
    /// one entry per sensor of the views' sensor map, on every camera solver. Without it every
    /// sensor is held.
    pub const fn with_free_sensors(mut self, free_sensors: &'a [bool]) -> Self {
        self.free_sensors = free_sensors;
        self
    }
}

/// Rank-certificate scratch for a reduced system of `dimension` coordinates: its saved diagonal,
/// its Jacobi scaling, and two vectors that hold the Lanczos vectors of the largest-eigenvalue
/// estimate, then the iterate and the block energies of the near-null search.
pub(super) const fn rank_certificate_len(dimension: usize) -> usize {
    dimension.saturating_mul(4)
}

/// The storage of a sparse workspace that every camera solver shares.
///
/// Direct workspaces, and retained ones with the rank certificate, build the reduced pattern and
/// faer's symbolic AMD/LLT analysis at construction. Retained workspaces without the certificate
/// build the pattern, the symbolic factor and the numerical storage at their first exact step,
/// unless [`SparseWorkspace::try_reserve_direct_storage`] reserved them.
pub(super) struct SparseWorkspaceCore {
    pub(super) execution_decision: SparseExecutionDecision,
    pub(super) signature: SparseProblemSignature,
    pub(super) point_back_substitution: SparsePointBackSubstitution,
    pub(super) layout: ReducedLayout,
    pub(super) anchored_six_camera_layout: bool,
    pub(super) candidate_poses: Vec<RelativePose>,
    /// Each camera's depth at the start of a solve, which bounds its translation steps, and the
    /// observation counts that average it.
    pub(super) camera_depths: Vec<f64>,
    pub(super) camera_depth_counts: Vec<usize>,
    pub(super) candidate_points: Vec<[f64; 3]>,
    pub(super) candidate_point_metrics: Vec<PointMetrics>,
    /// In-solve deactivation of weak blocking points; `None` when the workspace does not enable
    /// it.
    pub(super) deactivation: Option<PointDeactivation>,
    /// A copy of the input of the current solve, which its end must cost no more than and which
    /// it returns otherwise; reserved with point deactivation, or by the first solve whose loss
    /// schedule runs a warm-up.
    pub(super) input: Option<SolveState>,
    /// The reduced camera pattern and its symbolic Cholesky analysis, present once the direct
    /// pattern is built; `values` follows its entries.
    pub(super) cholesky: Option<SparseCholesky>,
    reduced_nonzero_count: usize,
    pub(super) values: Vec<f64>,
    pub(super) scatter: SparseScatter,
    pub(super) exact_camera_rank_diagnostics: bool,
    pub(super) iterative_direct_fallback: bool,
    pub(super) initial_damping: f64,
    /// Whether the owner solves once and drops the workspace ([`SparseWorkspace::single_use`]).
    pub(super) single_use: bool,
    /// Whether each solve resumes the final stage of a solve before it
    /// ([`SparseWorkspace::resuming`]).
    pub(super) resumes: bool,
    /// Scratch of the final rank certificate, reserved at construction when it runs.
    pub(super) rank_certificate: Vec<f64>,
    /// The cameras that span the near-null direction of the last failed rank certificate, in
    /// workspace order; empty after a certificate that passed.
    pub(super) rank_deficient_cameras: Vec<usize>,
    /// The free sensors that span it with them, in sensor order.
    pub(super) rank_deficient_sensors: Vec<usize>,
    /// The marginal covariance of each free sensor after the last solve's certificate passed with
    /// no expected null, in sensor order ([`super::direct::sensor_marginals`]); empty otherwise.
    /// Reserved at construction.
    pub(super) sensor_covariances: Vec<[f64; 36]>,
    #[cfg(test)]
    pub(super) fail_next_direct_storage_for_test: bool,
    /// What Auto's speed frontier read at construction; `None` where it did not apply.
    #[cfg(test)]
    pub(super) speed_workload_for_test: Option<super::execution_policy::SpeedWorkload>,
    pub(super) gradient: Vec<f64>,
    pub(super) full_gradient: Vec<f64>,
    pub(super) step: Vec<f64>,
    pub(super) diagonal: Vec<f64>,
    pub(super) cross: Vec<f64>,
    pub(super) active_parameters: Vec<usize>,
    pub(super) parameter_marks: Vec<bool>,
    pub(super) point_cache_valid: Vec<bool>,
    pub(super) point_inverse_gradients: Vec<[f64; 3]>,
    pub(super) point_damping_diagonals: Vec<[f64; 3]>,
    pub(super) point_cross_offsets: Vec<usize>,
    /// The intrinsic-group runs of each point's cross rows; empty for calibrated cameras.
    pub(super) group_runs: GroupRuns,
    /// The block pairs one observation of a rig with free sensors couples, which a direct
    /// pattern built after construction reads; empty without free sensors.
    pub(super) rig_block_edges: Vec<(usize, usize)>,
    pub(super) point_inverse_cross_values: PointCrossCache,
}

impl SparseWorkspaceCore {
    pub(super) const fn dimension(&self) -> usize {
        self.layout.dimension()
    }

    pub(super) fn point_linearization_cache_bytes(&self) -> usize {
        self.point_cache_valid.capacity() * std::mem::size_of::<bool>()
            + self.point_inverse_gradients.capacity() * std::mem::size_of::<[f64; 3]>()
            + self.point_damping_diagonals.capacity() * std::mem::size_of::<[f64; 3]>()
            + self.point_cross_offsets.capacity() * std::mem::size_of::<usize>()
            + self.group_runs.capacity_bytes()
            + self.point_inverse_cross_values.capacity_bytes()
    }

    /// The block runs of every point's cross rows.
    pub(super) fn block_runs(&self) -> BlockRuns<'_> {
        block_runs(&self.signature, &self.layout, &self.group_runs)
    }

    /// The Euclidean norm of a gradient-like camera vector, such as a residual of the camera
    /// system, with each camera's translation entries multiplied by its depth: the norm over
    /// coordinates in which every camera motion is an angle (a rotation, an angle on the baseline
    /// sphere, or a translation over the depth), so it does not depend on world units. A camera
    /// without depth keeps its translation entries as they are.
    pub(super) fn camera_angle_norm(&self, vector: &[f64]) -> f64 {
        let layout = self.layout.variable_layout(&self.signature);
        let squared = |values: &[f64]| values.iter().map(|value| value * value).sum::<f64>();
        let mut sum = 0.0;
        let mut covered = 0;
        for (camera, (&offset, &dimension)) in layout
            .offsets
            .iter()
            .zip(layout.pose_dimensions)
            .enumerate()
        {
            let rotation = if layout.pose_mask(camera).rotation() {
                dimension.min(3)
            } else {
                0
            };
            let (rotation, translation) = vector[offset..offset + dimension].split_at(rotation);
            let depth = self.camera_depths[camera];
            // Two translation coordinates are a baseline camera's angles on its sphere.
            let weight = if translation.len() == 3 && depth > 0.0 {
                depth
            } else {
                1.0
            };
            sum += squared(rotation) + weight * weight * squared(translation);
            covered += dimension;
        }
        for (&offset, &dimension) in layout
            .intrinsic_offsets
            .iter()
            .zip(layout.intrinsic_dimensions)
        {
            sum += squared(&vector[offset..offset + dimension]);
            covered += dimension;
        }
        // A free sensor's translation over its depth, which follows the cameras' depths.
        let camera_count = layout.offsets.len();
        for (sensor, (&offset, &dimension)) in layout
            .sensor_offsets
            .iter()
            .zip(layout.sensor_dimensions)
            .enumerate()
        {
            let (rotation, translation) =
                vector[offset..offset + dimension].split_at(dimension.min(3));
            let depth = self
                .camera_depths
                .get(camera_count + sensor)
                .copied()
                .unwrap_or(0.0);
            let weight = if depth > 0.0 { depth } else { 1.0 };
            sum += squared(rotation) + weight * weight * squared(translation);
            covered += dimension;
        }
        debug_assert_eq!(covered, vector.len(), "the layout covers the camera vector");
        sum.sqrt()
    }

    /// Bytes of the per-point candidate metrics a parallel executor sums in point order.
    pub(super) fn candidate_point_metric_bytes(&self) -> usize {
        self.candidate_point_metrics.capacity() * std::mem::size_of::<PointMetrics>()
    }

    pub(super) fn direct_numeric_bytes(&self) -> usize {
        self.values.capacity() * std::mem::size_of::<f64>()
            + self
                .cholesky
                .as_ref()
                .map_or(0, SparseCholesky::reserved_bytes)
    }

    #[cfg(feature = "unstable-internals")]
    pub(super) fn direct_pattern_bytes(&self) -> usize {
        self.cholesky.as_ref().map_or(0, |cholesky| {
            std::mem::size_of_val(cholesky.pattern().column_pointers())
                + std::mem::size_of_val(cholesky.pattern().row_indices())
        }) + self.scatter.capacity_bytes()
    }

    /// Refuse to build direct storage the automatic plan excluded under an explicit byte budget.
    ///
    /// Materializing it later for an exact fallback, rank certificate, or covariance would
    /// allocate exactly what that budget ruled out. The automatic budget only guides the choice
    /// of strategy, so it refuses nothing here.
    pub(super) fn check_lazy_direct_storage(&self) -> Result<(), SparseBundleAdjustmentError> {
        let decision = &self.execution_decision;
        if lazy_direct_storage_excluded(
            decision.automatic,
            decision.selected_backend,
            decision.memory_budget,
            decision.estimated_direct_bytes,
        ) {
            return Err(SparseBundleAdjustmentError::DirectStorageExceedsMemoryBudget);
        }
        Ok(())
    }

    /// Reserve the factor and its scratch on the analyzed pattern; nothing to do once they are. A
    /// single-use workspace calls it right before its first factorization, with the errors of
    /// [`Self::ensure_numeric_storage`].
    pub(super) fn ensure_factor_storage(&mut self) -> Result<(), SparseBundleAdjustmentError> {
        reserve_direct_numeric(&mut self.cholesky).map(|_| ())
    }

    /// Reserve the factor, its scratch, and the reduced values of the analyzed pattern. The
    /// factor storage comes first, so a failed allocation leaves the values untouched. A
    /// single-use workspace reserves the values only, and its factor storage with
    /// [`Self::ensure_factor_storage`] right before its first factorization.
    pub(super) fn ensure_numeric_storage(&mut self) -> Result<(), SparseBundleAdjustmentError> {
        let value_count = match &self.cholesky {
            Some(cholesky) if self.single_use => cholesky.pattern().value_count(),
            _ => reserve_direct_numeric(&mut self.cholesky)?,
        };
        if self.values.len() != value_count {
            self.values = vec![0.0; value_count];
        }
        Ok(())
    }
}

/// The block runs of the cross rows of the points of `signature` over `layout`.
pub(super) fn block_runs<'a>(
    signature: &'a SparseProblemSignature,
    layout: &'a ReducedLayout,
    group_runs: &'a GroupRuns,
) -> BlockRuns<'a> {
    group_runs.runs(
        signature.point_pose_offsets(),
        signature.point_poses(),
        layout.camera_offsets(),
        layout.camera_dimensions(),
        layout.global_offsets(),
        layout.global_dimensions(),
    )
}

/// Dimension and entry count of `cholesky`'s pattern, zero without one.
pub(super) fn reduced_pattern_size(cholesky: Option<&SparseCholesky>) -> (usize, usize) {
    cholesky.map_or((0, 0), |cholesky| {
        (
            cholesky.pattern().dimension(),
            cholesky.pattern().value_count(),
        )
    })
}

/// Reserve `cholesky`'s factor and scratch for one right-hand side; returns the entry count of
/// its pattern, the length of the reduced values.
pub(super) fn reserve_direct_numeric(
    cholesky: &mut Option<SparseCholesky>,
) -> Result<usize, SparseBundleAdjustmentError> {
    let cholesky = cholesky
        .as_mut()
        .ok_or(SparseBundleAdjustmentError::SymbolicFactorization)?;
    if !cholesky.reserve(1) {
        return Err(SparseBundleAdjustmentError::NumericalWorkspaceAllocation);
    }
    Ok(cholesky.pattern().value_count())
}

/// The cached rows of `V̂⁻¹ Wᵀ` in `f64` or `f32`, or only their count when the operator
/// recomputes them.
pub(super) enum PointCrossCache {
    F64(Vec<[f64; 3]>),
    F32(Vec<[f32; 3]>),
    Recomputed { len: usize },
}

impl PointCrossCache {
    fn new(count: usize, precision: RetainedCrossPrecision, retain_rows: bool) -> Self {
        if !retain_rows {
            return Self::Recomputed { len: count };
        }
        match precision {
            RetainedCrossPrecision::F64 => Self::F64(vec![[0.0; 3]; count]),
            RetainedCrossPrecision::F32 => Self::F32(vec![[0.0; 3]; count]),
        }
    }

    #[inline(always)]
    pub(super) fn get(&self, index: usize) -> [f64; 3] {
        match self {
            Self::F64(values) => values[index],
            Self::F32(values) => values[index].map(f64::from),
            // Recomputed storage is consumed by a separate analytic operator.
            #[allow(clippy::unreachable)]
            Self::Recomputed { .. } => {
                unreachable!("recomputed Schur does not retain transformed cross rows")
            }
        }
    }

    /// Free the retained rows; [`Self::restore`] allocates them again.
    pub(super) fn release(&mut self) {
        match self {
            Self::F64(values) => *values = Vec::new(),
            Self::F32(values) => *values = Vec::new(),
            Self::Recomputed { .. } => {}
        }
    }

    /// The `count` retained rows again after [`Self::release`]; nothing to do otherwise.
    pub(super) fn restore(&mut self, count: usize) -> Result<(), SparseBundleAdjustmentError> {
        fn rows<T: Copy + Default>(
            values: &mut Vec<T>,
            count: usize,
        ) -> Result<(), SparseBundleAdjustmentError> {
            if values.len() != count {
                values.clear();
                values
                    .try_reserve_exact(count)
                    .map_err(|_| SparseBundleAdjustmentError::NumericalWorkspaceAllocation)?;
                values.resize(count, T::default());
            }
            Ok(())
        }
        match self {
            Self::F64(values) => rows(values, count),
            Self::F32(values) => rows(values, count),
            Self::Recomputed { .. } => Ok(()),
        }
    }

    pub(super) fn capacity_bytes(&self) -> usize {
        match self {
            Self::F64(values) => values.capacity() * std::mem::size_of::<[f64; 3]>(),
            Self::F32(values) => values.capacity() * std::mem::size_of::<[f32; 3]>(),
            Self::Recomputed { .. } => 0,
        }
    }

    pub(super) fn as_mut(&mut self) -> PointCrossCacheMut<'_> {
        match self {
            Self::F64(values) => PointCrossCacheMut::F64(values),
            Self::F32(values) => PointCrossCacheMut::F32(values),
            Self::Recomputed { len } => PointCrossCacheMut::Recomputed { len: *len },
        }
    }

    pub(super) fn f64_rows(&self) -> Option<&[[f64; 3]]> {
        match self {
            Self::F64(values) => Some(values),
            Self::F32(_) | Self::Recomputed { .. } => None,
        }
    }

    #[cfg(all(test, feature = "parallel"))]
    pub(super) fn as_f64(&self) -> &[[f64; 3]] {
        match self {
            Self::F64(values) => values,
            Self::F32(_) => unreachable!("an f64 cache view was requested from f32 storage"),
            Self::Recomputed { .. } => {
                unreachable!("recomputed Schur does not retain transformed cross rows")
            }
        }
    }

    #[cfg(feature = "unstable-internals")]
    fn precision(&self) -> Option<RetainedCrossPrecision> {
        match self {
            Self::F64(values) if !values.is_empty() => Some(RetainedCrossPrecision::F64),
            Self::F32(values) if !values.is_empty() => Some(RetainedCrossPrecision::F32),
            Self::F64(_) | Self::F32(_) | Self::Recomputed { .. } => None,
        }
    }

    #[cfg(any(test, feature = "unstable-internals"))]
    fn retains_rows(&self) -> bool {
        match self {
            Self::F64(values) => !values.is_empty(),
            Self::F32(values) => !values.is_empty(),
            Self::Recomputed { .. } => false,
        }
    }
}

/// Reusable sparse storage for one exact visibility graph, gauge and set of fixed-block masks,
/// and for self-calibration one intrinsic grouping.
///
/// The default camera solve is sparse direct LLT. Opt-in retained Schur-PCG
/// applies the reduced system without forming it, from point-elimination rows
/// it retains or recomputes; for self-calibration it also stores the exact
/// pose-to-intrinsic edges, so shared-intrinsic systems stay matrix-free
/// without changing their model.
///
/// The workspace owns no caller state, but it is specific to the observation
/// camera ordering, point offsets, gauge, fixed-block masks, and intrinsic
/// grouping supplied at construction. Measurement coordinates, parameter
/// values, and prior values may change between solves. Point/operator scratch
/// is allocated eagerly. Exact LLT storage is eager for direct workspaces and
/// self-calibrating ones with exact rank diagnostics; a calibrated retained
/// workspace with them reserves it at its first solve, and one without them at
/// its first exact step. A retained operator with cached rows on a pool reaches
/// the direct system through a column-owned materializer, eager when exact rank
/// diagnostics read `f64` rows through it and otherwise built by the first
/// exact step. The memory budget counts all of them either way. Call
/// `try_reserve_direct_storage` when a lazy direct fallback must remain
/// allocation-free. A warm solve then allocates
/// nothing: it runs as one job on the workspace's worker pool, where its
/// parallel phases run in place, and construction gives every worker of that
/// pool the packing buffer of faer's dense kernels. The pool's job queue
/// allocates a block every 63 jobs, so one solve in 63 can allocate once.
pub struct SparseWorkspace {
    pub(super) core: SparseWorkspaceCore,
    pub(super) backend: SparseBackend,
    /// The intrinsic grouping and candidate lenses of a self-calibrating workspace; `None` for
    /// calibrated cameras, which is how the workspace knows its kind.
    pub(super) lenses: Option<CandidateLenses>,
    /// The view poses and candidate sensors of a workspace whose views are seen through sensors;
    /// `None` without sensors. A solve takes it out for its duration.
    pub(super) rig: Option<RigBuffers>,
}

/// What a workspace whose views are seen through sensors adds: each view's composed pose at the
/// current and at the candidate state, formed once per state, and the sensor transforms a
/// candidate step retracts to.
#[derive(Default)]
pub(super) struct RigBuffers {
    pub(super) view_cameras: Vec<RelativePose>,
    pub(super) candidate_view_cameras: Vec<RelativePose>,
    pub(super) candidate_sensors: Vec<RelativePose>,
}

impl RigBuffers {
    /// Buffers for `view_count` views and `sensor_count` sensors; a larger sensor table grows
    /// them at its first solve.
    pub(super) fn new(view_count: usize, sensor_count: usize) -> Self {
        let identity = RelativePose::new(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [0.0; 3],
        );
        Self {
            view_cameras: vec![identity; view_count],
            candidate_view_cameras: vec![identity; view_count],
            candidate_sensors: vec![identity; sensor_count],
        }
    }
}

/// What a self-calibrating workspace adds: the intrinsic grouping its topology was built for,
/// and the lens values a candidate step retracts to.
pub(super) struct CandidateLenses {
    pub(super) signature: SelfCalibrationSignature,
    pub(super) candidates: Vec<RadialCamera>,
}

impl SparseWorkspace {
    /// Analyze `topology` and allocate the storage `options` selects.
    ///
    /// Direct workspaces and retained ones with exact rank diagnostics build the reduced pattern
    /// and its symbolic factorization here, and the latter, with `f64` rows on a pool, their
    /// column-owned materializer; retained-only workspaces defer them, with the direct numerical
    /// storage, to the first exact fallback.
    pub fn try_new(
        topology: SparseTopology<'_>,
        options: SparseWorkspaceOptions,
    ) -> Result<Self, SparseBundleAdjustmentError> {
        let SparseTopology {
            camera_count,
            gauge,
            fixed,
            kind,
            free_sensors,
        } = topology;
        if let TopologyKind::Calibrated {
            pose_charts: PoseCharts::Masks(masks),
            ..
        }
        | TopologyKind::Grouped {
            pose_charts: PoseCharts::Masks(masks),
            ..
        } = kind
            && !matches!(gauge, ScaleGauge::Free)
            && masks.first().is_some_and(|mask| mask.translation())
            && !fixed.camera_poses.first().copied().unwrap_or(false)
        {
            return Err(SparseBundleAdjustmentError::GaugeReferenceCenterIsFree);
        }
        let policy = WorkspacePolicy::try_from_options(options)?;
        Self::build(camera_count, gauge, fixed, kind, free_sensors, policy)
    }

    /// Run `op` with this workspace on its worker pool, where the parallel phases of the solve it
    /// runs execute in place: the call queues one job on the pool instead of one per phase.
    /// Without a pool, `op` runs on the calling thread.
    ///
    /// The call may land on any worker, and faer's dense kernels allocate a packing buffer on a
    /// thread's first large product, so construction fills that buffer on every worker of the
    /// pool: a solve allocates nothing on whichever worker runs it.
    pub(super) fn install<R: Send>(&mut self, op: impl FnOnce(&mut Self) -> R + Send) -> R {
        #[cfg(feature = "parallel")]
        if let Some(pool) = self.backend.thread_pool().cloned() {
            return pool.install(|| op(self));
        }
        op(self)
    }

    /// Set the initial dimensionless LM damping; a solve rejects a value that is not finite and
    /// positive.
    #[cfg(any(test, feature = "unstable-internals"))]
    pub fn with_initial_damping(mut self, initial_damping: f64) -> Self {
        self.core.initial_damping = initial_damping;
        self
    }

    /// Configured initial dimensionless LM damping value.
    #[cfg(feature = "unstable-internals")]
    pub const fn initial_damping(&self) -> f64 {
        self.core.initial_damping
    }

    /// Declare that the owner solves once with this workspace and then drops it, so the solve
    /// holds each storage only while it can use it: the retained rows until the final assembly,
    /// the last to read them, and the factor storage from the first factorization, which for a
    /// retained solve without exact steps is the rank certificate's. The two are never held
    /// together; a later solve allocates the rows again.
    ///
    /// A reservation that fails during the solve fails it, with the error a reservation before
    /// the solve would return, and the state keeps the steps accepted before it: the owner solves
    /// a copy of its state and discards it on error, as the native adjuster does.
    pub(crate) fn single_use(mut self) -> Self {
        self.core.single_use = true;
        self
    }

    /// Declare, when `resumes`, that each solve starts where a solve in the same loss ended, as
    /// the native adjuster's re-solves do: the solve runs the final stage of its loss schedule
    /// alone, with the whole iteration budget. The L2 warm-up of a Cauchy loss is there to bring
    /// a far start near the Cauchy basin; from the end of a Cauchy solve it would only pull the
    /// cameras towards the outliers again.
    pub(crate) fn resuming(mut self, resumes: bool) -> Self {
        self.core.resumes = resumes;
        self
    }

    /// Let a solve take out of its objective the weak points that block a step.
    ///
    /// A point leaves when it vetoes a candidate, or a rejected candidate holds it, and its
    /// block's eigenvalue ratio is at most 1e-5 at the current iterate; the iteration then
    /// re-linearizes at the same state and damping. After the solve, read the deactivated points
    /// with [`Self::deactivated_points`] and quarantine them: the report's final cost, RMSE and
    /// certificate cover the other points, while its initial cost and RMSE, from the first
    /// linearization, cover every point.
    ///
    /// A solve whose end fits the points still in its objective worse than its input, or than
    /// the iterate before the first deactivation of its final loss stage, returns that iterate,
    /// every point back in but those that left during the warm-up, or its input when that
    /// iterate costs more than the input. The storage, two copies of the poses, points, lens
    /// groups, sensors and view poses included, is allocated here, so solves stay
    /// allocation-free, and added to the selected and budgeted bytes of the execution decision.
    pub fn with_point_deactivation(mut self) -> Self {
        let lens_count = self
            .lenses
            .as_ref()
            .map_or(0, |lenses| lenses.candidates.len());
        let rig = self.rig.as_ref().map_or((0, 0), |rig| {
            (rig.view_cameras.len(), rig.candidate_sensors.len())
        });
        let point_count = self.core.signature.point_count();
        let deactivation = PointDeactivation::new(
            point_count,
            self.core.layout.camera_dimensions(),
            lens_count,
            rig,
        );
        let previous = self
            .core
            .deactivation
            .as_ref()
            .map_or(0, PointDeactivation::bytes);
        let input_bytes = self.reserve_input();
        let decision = &mut self.core.execution_decision;
        for bytes in [
            &mut decision.selected_workspace_bytes,
            &mut decision.budgeted_workspace_bytes,
        ] {
            *bytes = bytes
                .saturating_sub(previous)
                .saturating_add(deactivation.bytes())
                .saturating_add(input_bytes);
        }
        self.core.deactivation = Some(deactivation);
        self
    }

    /// Reserve, when a solve of `options` runs the L2 warm-up of a Cauchy loss, the copy of its
    /// input that the solve returns to when its end costs more than the input in the loss it
    /// minimizes, and add it to the selected and budgeted bytes of the execution decision, so that
    /// a budget checked afterwards covers it. Call it after [`Self::resuming`]: a resumed solve
    /// runs no warm-up. Point deactivation shares the copy.
    pub(crate) fn with_input_copy_for(mut self, options: Options) -> Self {
        if runs_warm_up(options, self.core.resumes) {
            let input_bytes = self.reserve_input();
            let decision = &mut self.core.execution_decision;
            for bytes in [
                &mut decision.selected_workspace_bytes,
                &mut decision.budgeted_workspace_bytes,
            ] {
                *bytes = bytes.saturating_add(input_bytes);
            }
        }
        self
    }

    /// Reserve the copy of a solve's input unless it is reserved, and return the bytes added.
    fn reserve_input(&mut self) -> usize {
        if self.core.input.is_some() {
            return 0;
        }
        let lens_count = self
            .lenses
            .as_ref()
            .map_or(0, |lenses| lenses.candidates.len());
        let rig = self.rig.as_ref().map_or((0, 0), |rig| {
            (rig.view_cameras.len(), rig.candidate_sensors.len())
        });
        let input = SolveState::with_capacity(
            self.core.layout.camera_dimensions().len(),
            self.core.signature.point_count(),
            lens_count,
            rig,
        );
        let bytes = input.bytes();
        self.core.input = Some(input);
        bytes
    }

    /// [`Self::with_point_deactivation`], and at the end of the solve re-triangulate every
    /// deactivated point at the final cameras, with them held, until it reaches its conditional
    /// minimum, within 50 point-only Gauss-Newton steps: the points not weak there come back, and
    /// one warm round of the final stage runs, which takes no point out. A point stays out only
    /// when it is weak at its minimum at the final cameras, or when its re-triangulation reaches
    /// no minimum within 50 steps.
    ///
    /// The warm round runs on the iterations the budget has left, at least 8, so a solve whose
    /// schedule used its whole budget can report up to `max_iterations + 8` iterations, and it
    /// decides the status: a solve whose schedule converged ends with `MaxIterations` when its
    /// warm round does not converge.
    pub(crate) fn with_point_reactivation(self) -> Self {
        let mut workspace = if self.core.deactivation.is_some() {
            self
        } else {
            self.with_point_deactivation()
        };
        if let Some(deactivation) = workspace.core.deactivation.as_mut() {
            deactivation.reactivates = true;
        }
        workspace
    }

    /// Let every solve take `points` out of its objective before its first iteration, as if they
    /// had blocked a step there.
    #[cfg(test)]
    pub(in crate::kernel::multi_view::sparse) fn with_points_deactivated_for_test(
        mut self,
        points: &[usize],
    ) -> Self {
        if let Some(deactivation) = self.core.deactivation.as_mut() {
            deactivation.seeded = points.to_vec();
        }
        self
    }

    /// The points the last solve took out of its objective, in the order they left; empty unless
    /// [`Self::with_point_deactivation`] enabled it.
    #[must_use]
    pub fn deactivated_points(&self) -> &[usize] {
        self.core
            .deactivation
            .as_ref()
            .map_or(&[], PointDeactivation::deactivated)
    }

    /// Whether a point that vetoed a candidate left the objective in the last solve: a veto the
    /// solve absorbed instead of rejecting the step.
    pub(crate) fn deactivated_a_vetoing_point(&self) -> bool {
        self.core
            .deactivation
            .as_ref()
            .is_some_and(|deactivation| deactivation.vetoed)
    }

    /// The cameras, in workspace order and ascending, on which the last solve's camera-rank
    /// certificate found its near-null direction: as many as the direction's participation
    /// ratio, largest share of its energy first. Empty when the certificate passed or did not
    /// run. Only a failed certificate searches for the direction, in the certificate's scratch.
    #[must_use]
    pub(crate) fn rank_deficient_cameras(&self) -> &[usize] {
        &self.core.rank_deficient_cameras
    }

    /// The free sensors, in sensor order and ascending, that the near-null direction of
    /// [`Self::rank_deficient_cameras`] moves: the same participation-ratio selection runs over
    /// the cameras and the free sensors together.
    #[must_use]
    pub(crate) fn rank_deficient_sensors(&self) -> &[usize] {
        &self.core.rank_deficient_sensors
    }

    /// The marginal covariance of each free sensor's rotation and translation, one row-major
    /// 6 × 6 block per free sensor in sensor order, at the last solve's final state: the inverse
    /// of the reduced camera system's information, from the rank certificate's factor. Empty when
    /// the certificate did not run, failed, or expected a null direction.
    #[must_use]
    pub(crate) fn sensor_covariances(&self) -> &[[f64; 36]] {
        &self.core.sensor_covariances
    }

    #[cfg(test)]
    pub(in crate::kernel::multi_view::sparse) fn take_retained_for_test(
        &mut self,
    ) -> Option<RetainedSchurWorkspace> {
        let backend = std::mem::replace(
            &mut self.backend,
            SparseBackend::Direct(DirectAssemblyState::Serial),
        );
        match backend {
            SparseBackend::Retained(retained) => Some(*retained),
            backend => {
                self.backend = backend;
                None
            }
        }
    }

    /// Whether this workspace was built for these calibrated cameras, measurements, gauge and
    /// fixed blocks: the camera of each observation, its view's when observations name views,
    /// decides the topology, not the lens a view sees through.
    pub(in crate::kernel::multi_view::sparse) fn matches_calibrated(
        &self,
        camera_count: usize,
        measurements: MultiViewMeasurements<'_>,
        gauge: ScaleGauge,
        fixed: FixedVariableBlocks<'_>,
    ) -> bool {
        let model = ObservationModel::from(measurements);
        self.lenses.is_none()
            && self.core.signature.matches(
                camera_count,
                measurements.point_offsets(),
                (0..measurements.observation_count()).map(|observation| model.camera(observation)),
                gauge,
                self.core.signature.pose_variables(),
                fixed,
            )
            && self.core.signature.model_identity_matches(model.identity())
            && self.core.signature.sensors_match(model.view_sensor_map())
            && fixed.intrinsics.is_empty()
    }

    /// Whether this workspace was built for these cameras, intrinsic grouping, measurements,
    /// gauge and fixed blocks.
    pub(in crate::kernel::multi_view::sparse) fn matches_self_calibrating(
        &self,
        camera_count: usize,
        intrinsic_group_count: usize,
        camera_to_group: &[usize],
        measurements: SelfCalibratingMeasurements<'_>,
        gauge: ScaleGauge,
        fixed: FixedVariableBlocks<'_>,
    ) -> bool {
        let Some(lenses) = &self.lenses else {
            return false;
        };
        let view_poses = measurements.view_poses();
        // A row that names a view sits on its view's camera; a view outside the table matches
        // no camera.
        let camera = |view: usize| {
            if view_poses.is_empty() {
                view
            } else {
                view_poses.get(view).copied().unwrap_or(usize::MAX)
            }
        };
        self.core.signature.matches(
            camera_count,
            measurements.point_offsets(),
            measurements
                .observations()
                .iter()
                .map(|observation| camera(observation.camera)),
            gauge,
            // The self-calibrating entry points take no pose masks: a solve uses the masks this
            // workspace was built with, so only the rest of the topology is checked here.
            self.core.signature.pose_variables(),
            fixed,
        ) && self
            .core
            .signature
            .sensors_match(measurements.view_sensors())
            && lenses.signature.matches(
                intrinsic_group_count,
                camera_to_group,
                measurements.observations(),
                !view_poses.is_empty(),
                fixed,
            )
    }

    /// Exact camera count accepted by this topology-specific workspace.
    #[cfg(any(test, feature = "unstable-internals"))]
    pub const fn camera_count(&self) -> usize {
        self.core.signature.camera_count()
    }

    /// Exact point count accepted by this topology-specific workspace.
    #[cfg(any(test, feature = "unstable-internals"))]
    pub const fn point_count(&self) -> usize {
        self.core.signature.point_count()
    }

    /// Number of intrinsic groups, held ones included; zero for calibrated cameras.
    #[cfg(feature = "unstable-internals")]
    pub fn intrinsic_group_count(&self) -> usize {
        self.lenses
            .as_ref()
            .map_or(0, |lenses| lenses.signature.intrinsic_group_count())
    }

    /// Dimension of the reduced system: the free pose coordinates, then the free intrinsic and
    /// sensor coordinates.
    #[cfg(any(test, feature = "unstable-internals"))]
    pub const fn reduced_dimension(&self) -> usize {
        self.core.layout.dimension()
    }

    /// Pose variables of the workspace's uniform chart; per-camera masks can hold more
    /// coordinates (`camera_pose_masks`, under `unstable-internals`).
    pub const fn camera_pose_variables(&self) -> CameraPoseVariables {
        self.core.signature.pose_variables()
    }

    /// The rotation and center mask of each camera, held cameras included.
    #[cfg(any(feature = "unstable-internals", all(test, feature = "parallel")))]
    pub fn camera_pose_masks(&self) -> &[crate::PoseVariables] {
        self.core.signature.pose_masks()
    }

    /// Stored lower-triangular scalar entries in the reduced system.
    pub fn reduced_nonzero_count(&self) -> usize {
        self.core.reduced_nonzero_count
    }

    /// Bytes reserved for cached inverse point gradients, inverse cross rows,
    /// damping diagonals, validity bits, point offsets and the parameter index
    /// used by Schur back-substitution and LM gain evaluation.
    pub fn point_linearization_cache_bytes(&self) -> usize {
        self.core.point_linearization_cache_bytes()
    }

    /// Point back-substitution policy selected at construction.
    #[cfg(feature = "unstable-internals")]
    pub const fn point_back_substitution(&self) -> SparsePointBackSubstitution {
        self.core.point_back_substitution
    }

    /// Camera solver selected at construction.
    pub const fn camera_solver(&self) -> SparseCameraSolver {
        self.backend.camera_solver()
    }

    /// Backend, memory and worker decision of the workspace.
    pub const fn execution_decision(
        &self,
    ) -> crate::kernel::multi_view::sparse::SparseExecutionDecision {
        self.core.execution_decision
    }

    /// Resolved direct-Schur assembly worker count.
    ///
    /// `None` means no parallel assembly workers are active.
    pub fn direct_schur_parallel_threads(&self) -> Option<usize> {
        match &self.backend {
            SparseBackend::Direct(assembly) => assembly.parallel_threads(),
            SparseBackend::Retained(_) => None,
        }
    }

    /// Additional bytes reserved for deterministic direct-Schur assembly.
    ///
    /// Cached transformed cross rows are reported separately by
    /// [`Self::point_linearization_cache_bytes`]. Executor-internal storage is
    /// not included.
    pub fn direct_schur_assembly_bytes(&self) -> usize {
        match &self.backend {
            SparseBackend::Direct(assembly) => assembly.auxiliary_bytes(),
            SparseBackend::Retained(_) => 0,
        }
    }

    /// Requested retained Schur matvec policy, or `None` for direct LLT.
    #[cfg(feature = "unstable-internals")]
    pub fn retained_schur_matvec(&self) -> Option<RetainedSchurMatvec> {
        match &self.backend {
            SparseBackend::Direct(_) => None,
            SparseBackend::Retained(retained) => Some(retained.matvec_policy()),
        }
    }

    /// Storage precision of cached retained transformed cross rows.
    ///
    /// Returns `None` when no cross-row cache is allocated, including the
    /// recomputed policy and direct point recomputation.
    #[cfg(feature = "unstable-internals")]
    pub fn retained_cross_precision(&self) -> Option<RetainedCrossPrecision> {
        self.core.point_inverse_cross_values.precision()
    }

    /// Bytes of the cached rows of `V̂⁻¹ Wᵀ` alone.
    #[cfg(any(test, feature = "unstable-internals"))]
    pub fn retained_cross_row_bytes(&self) -> usize {
        self.core.point_inverse_cross_values.capacity_bytes()
    }

    /// Whether transformed point/parameter cross rows are retained for Schur
    /// operator use or point back-substitution.
    #[cfg(any(test, feature = "unstable-internals"))]
    pub fn retains_cross_rows(&self) -> bool {
        self.core.point_inverse_cross_values.retains_rows()
    }

    /// Resolved retained-Schur worker count. `None` means the fused or the
    /// serial recomputed operator is active, including when
    /// [`RetainedSchurMatvec::Auto`] selects the fused one.
    pub fn retained_schur_parallel_threads(&self) -> Option<usize> {
        match &self.backend {
            SparseBackend::Direct(_) => None,
            SparseBackend::Retained(retained) => retained.parallel_threads(),
        }
    }

    /// Configured finite PCG iteration guard, or `None` for a non-iterative
    /// camera solver.
    #[cfg(feature = "unstable-internals")]
    pub fn iterative_schur_maximum_iterations(&self) -> Option<usize> {
        match &self.backend {
            SparseBackend::Direct(_) => None,
            SparseBackend::Retained(retained) => Some(retained.iterative_maximum_iterations()),
        }
    }

    /// Accepted relative PCG residual, or `None` for a non-iterative
    /// camera solver.
    pub fn iterative_schur_relative_tolerance(&self) -> Option<f64> {
        match &self.backend {
            SparseBackend::Direct(_) => None,
            SparseBackend::Retained(retained) => Some(retained.iterative_relative_tolerance()),
        }
    }

    /// Whether the final reduced system receives an exact rank assessment.
    #[cfg(feature = "unstable-internals")]
    pub const fn exact_camera_rank_diagnostics(&self) -> bool {
        self.core.exact_camera_rank_diagnostics
    }

    /// Bytes the retained operator reserves beyond the point caches, its executor's internal
    /// allocations left out.
    pub fn retained_schur_bytes(&self) -> usize {
        match &self.backend {
            SparseBackend::Direct(_) => 0,
            SparseBackend::Retained(retained) => retained.retained_bytes(),
        }
    }

    /// Combined retained-operator auxiliary and point-linearization cache
    /// bytes.
    ///
    /// This is the relevant retained working-set quantity when comparing the
    /// matrix-free Schur path with direct numeric storage. It does not include
    /// common pose/point candidate buffers or symbolic sparsity metadata.
    pub fn retained_working_set_bytes(&self) -> usize {
        self.retained_schur_bytes()
            .saturating_add(self.point_linearization_cache_bytes())
    }

    /// Combined point cache, retained/direct-assembly auxiliary, and direct
    /// numeric bytes currently reserved by the selected solver, with the
    /// per-point candidate metrics a parallel executor sums in point order,
    /// the point deactivation storage and the copy of a solve's input.
    ///
    /// Common pose/point candidate buffers and symbolic sparsity metadata are
    /// excluded. Unlike [`Self::retained_working_set_bytes`], this quantity
    /// grows if lazy LLT fallback or exact rank diagnostics allocate direct
    /// numerical storage.
    pub fn solver_specific_working_set_bytes(&self) -> usize {
        self.retained_working_set_bytes()
            .saturating_add(self.direct_schur_assembly_bytes())
            .saturating_add(self.direct_numeric_bytes())
            .saturating_add(self.core.candidate_point_metric_bytes())
            .saturating_add(
                self.core
                    .deactivation
                    .as_ref()
                    .map_or(0, PointDeactivation::bytes),
            )
            .saturating_add(self.core.input.as_ref().map_or(0, SolveState::bytes))
    }

    /// Bytes currently reserved for explicit Schur values, LLT values, and
    /// faer's numerical scratch buffer.
    pub fn direct_numeric_bytes(&self) -> usize {
        self.core.direct_numeric_bytes()
    }

    /// Bytes retained by the scalar reduced pattern and assembly scatter.
    ///
    /// Retained-only workspaces keep this near zero until exact fallback,
    /// explicit reservation, or rank diagnostics require the direct system.
    /// Faer's opaque symbolic-factor ordering is not included.
    #[cfg(feature = "unstable-internals")]
    pub fn direct_pattern_bytes(&self) -> usize {
        self.core.direct_pattern_bytes()
    }

    /// Reserve exact-LLT and final-rank diagnostic storage, and the column-owned
    /// materializer of a retained operator's cached rows on its pool, before
    /// entering an allocation-free solve region.
    ///
    /// A direct workspace, and a self-calibrating one with the default
    /// exact-rank policy, allocate the direct storage at construction; with
    /// that policy and `f64` rows on a pool, construction builds the
    /// materializer too. Otherwise the first solve (a calibrated retained
    /// workspace with the exact-rank policy), or the first direct step or exact
    /// assembly that needs them, allocates them, unless this reserves them.
    #[cfg(feature = "unstable-internals")]
    pub fn try_reserve_direct_storage(&mut self) -> Result<(), SparseBundleAdjustmentError> {
        self.ensure_direct_step_storage()
    }

    /// The storage a direct step of this workspace reads: the direct storage and, for a retained
    /// operator's cached rows on its pool, the column-owned materializer. Recomputed rows reach
    /// the direct system serially, which needs no materializer.
    pub(in crate::kernel::multi_view::sparse) fn ensure_direct_step_storage(
        &mut self,
    ) -> Result<(), SparseBundleAdjustmentError> {
        self.ensure_direct_storage()?;
        #[cfg(feature = "parallel")]
        if let Self {
            core,
            backend: SparseBackend::Retained(retained),
            ..
        } = self
            && !retained.uses_recomputed_cross_rows()
        {
            retained.ensure_fallback_materializer(core)?;
        }
        Ok(())
    }

    pub(in crate::kernel::multi_view::sparse) fn ensure_direct_storage(
        &mut self,
    ) -> Result<(), SparseBundleAdjustmentError> {
        #[cfg(test)]
        if std::mem::take(&mut self.core.fail_next_direct_storage_for_test) {
            return Err(SparseBundleAdjustmentError::NumericalWorkspaceAllocation);
        }
        if self.core.cholesky.is_none() {
            self.core.check_lazy_direct_storage()?;
            let Self { core, lenses, .. } = self;
            let grouping = lenses.as_ref().map(|lenses| &lenses.signature);
            pattern::analyze_direct_pattern(core, grouping)?;
        }
        self.core.ensure_numeric_storage()
    }
}

/// Block-aware numeric scatter metadata for a scalar CSC pattern.
///
/// One start position is retained per block edge and scalar column. Numeric
/// assembly therefore searches only the much smaller block adjacency list;
/// the row-local position is an addition rather than a second scalar search.
pub(super) use pattern::SparseScatter;
