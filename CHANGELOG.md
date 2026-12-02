# Changelog

This file lists the notable changes to the OpenMVG-rs crates. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The eight publishable crates
(`openmvg-core`, `openmvg-geometry`, `openmvg-features`, `openmvg-ba`, `openmvg-sfm`, `openmvg-io`,
the `openmvg` umbrella and `openmvg-cli`) are released together and share one version. Before 1.0, a minor release can
break the API. [MIGRATION.md](MIGRATION.md) states the compatibility rules.

## [Unreleased]

## [0.2.0] - 2026-12-01

Bundle adjustment changes after 0.1.0: problems gain a view table and camera rigs,
self-calibration accepts more problems, the linear solver choice no longer depends on the thread
count, and multi-view solves no longer depend on the units of the scene. A rank-deficient solve
names the poses its deficiency lies on, and the Global engine removes a few such views and
solves again instead of rejecting its full bundle adjustment.

### Added

#### `openmvg-sfm`

- `DatasetConfig::with_camera_model` and `DatasetConfig::with_share_unknown_cameras`, so
  `Dataset::from_dir_with` can declare the camera model of EXIF groups and give images without
  EXIF camera make and model one shared camera, as `openmvg-sfm --camera-model` and
  `--share-intrinsics` do.

#### Python bindings

- `reconstruct(camera_model=..., share_intrinsics=...)`, with the names of the
  `openmvg-sfm` options: frames extracted from one video can share one estimated camera.

#### `openmvg-features`

- `HnswMatcher::build_borrowed` builds an index over a buffer of descriptors stored back to
  back, which it borrows instead of copying, so an index of 128-byte `u8` descriptors takes half
  the memory; `HnswMatcher::estimate_index_memory_bytes` bounds such an index before it is built.

#### `openmvg-ba`

- Camera rigs: `BundleSensor::new(body_to_sensor, variables)` mounts a camera on a moving body,
  `BundleView::with_sensor` sees a view through it, `BundleProblemBuilder::with_sensors` adds the
  sensors and `BundleProblem::sensors` reads them back, and `Solution::sensors` and
  `Solution::view_poses` return the refined mountings and each view's composed pose.
  `ProblemError::ViewSensorOutOfBounds` and `SolutionError::FixedSensorChanged` report a bad
  sensor index and a moved fixed mounting.
- The native adjuster solves rigs whose mountings are fixed or refined, reports each refined
  mounting's covariance (`SolveReport::sensor_covariance`) and lists the free sensors no view sees
  through (`SolveReport::unconstrained_sensors`); `Gauge` documents how a rig's frame and scale
  are fixed and which holds it refuses.
- `SolveReport::rank_deficient_poses`, with fixed intrinsics, and
  `SolveReport::rank_deficient_sensors` name the poses and refined mountings that the weakest
  direction of a rank-deficient native solve moves. When a list is short, remove those poses
  with the points only they see and solve again.
- Self-calibration accepts any mixture of pose masks, views that share one pose through different
  intrinsic blocks, and fixed lenses of every supported model next to the blocks it refines:
  pinhole, complete Brown-Conrady (unequal focal lengths, `k3`, tangential distortion), fisheye
  and spherical. Such problems returned `SolveError::Unsupported`.
- The native adjuster solves pixel residuals through fixed fisheye and spherical cameras, where
  it returned `SolveError::Unsupported` and asked for angular residuals.

#### `openmvg-sfm`

- `ViewGraph::intrinsic_prior` and `Reconstruction::intrinsic_prior` return the focal-length
  prior of a camera model, as `Dataset::intrinsic_prior` does, and
  `ViewGraphParts::with_intrinsic_priors` and `ReconstructionParts::with_intrinsic_priors` set
  it, so a graph or reconstruction rebuilt from its parts keeps which focal lengths are guesses.
- `Frontend::with_skip_undecodable_images` leaves an image whose pixels cannot be decoded without
  features, instead of failing the build, and `FrontendReport::skipped_images` lists it; its view
  still counts in `FrontendReport::view_count`. It is off by default.
- An Incremental run whose best-ranked initial pair fails tries the next pairs of the ranking,
  each with a view that no failed attempt used, where it failed with that pair's error; it still
  returns that error when no pair seeds it. `IncrementalInitializationReport::rejected_seeds`
  lists the pairs that failed before `seed`, with their errors.

### Changed

#### `openmvg-io`

- The OMVG format is version `0.2`, and `FORMAT_VERSION` says so. The `cameras` column
  `calibrated` is replaced by `intrinsics_source` (`calibration`, `metadata`, `guess`, or null),
  checked by the rule `camera.intrinsics_source`. The writers write only `0.2`; the readers and
  `check` still read `0.1-draft` datasets, whose `calibrated` reads as `calibration` when true
  and `metadata` when false, without rewriting them. A `0.1-draft` extra column named
  `intrinsics_source` is checked and hashed like any extra column, then replaced by the upgraded
  one, whatever it holds.
- `write_view_graph`, `write_reconstruction`, and `write_correspondences` record each camera
  model's focal-length prior as `guess` or `metadata`, and the readers return it, in
  `ViewGraph::intrinsic_prior`, `Reconstruction::intrinsic_prior`, and the new
  `Correspondences::intrinsic_priors`, which `Correspondences::new` leaves empty: every focal
  length trusted. The writers refuse calibrated intrinsics with a guessed focal length. A
  dataset reads as calibrated unless some non-spherical camera is not `calibration`, so a
  dataset of spherical cameras only is calibrated.

#### `openmvg-core`

- `PinholeCamera`, and a `BrownConradyCamera` without distortion, which projects like its pinhole
  camera bit for bit, project without a fused multiply-add: their projections change at rounding
  level, and so does everything built on them, such as SfM, the reprojection gate of track
  triangulation and the errors the COLMAP export writes. The projection derivative is computed
  from the normalized coordinate, so it no longer overflows where the projection succeeds, and
  `CameraModel::project_with_jacobian` states that a returned pixel and derivative are finite.

#### `openmvg-features`

- Breaking: `DescriptorStorage` is sealed and requires `Send`: `F32Descriptor` and `U8Descriptor`
  are its only implementations. ALP `extract_typed` now finalizes each descriptor in the storage
  type while it describes, the path `extract_u8` already took, so `extract_f32` no longer keeps
  a second copy of every descriptor. Features are unchanged.
- Breaking: `HnswMatcher<'a, T, Met>` gains the lifetime of the descriptors `build_borrowed`
  borrows. Write `HnswMatcher<'static, T, Met>` where a signature names an index made by
  `build`, which still copies them.
- `build_tracks`, `build_tracks_scored` and `build_tracks_scored_owned` find each observation
  in their sorted node list instead of building a map of every observation, which lowers their
  peak memory by about 50 bytes per observation. Tracks are unchanged.
- Matching is faster, with the same matches: the 128-byte `u8` distance kernel sums its blocks
  without a loop, and the 128-value `f32` kernel keeps its four partial sums in registers in
  every caller, in the same order, so its distances are bit-identical. In a release build,
  exhaustive matching takes about 15% less time for `u8` and 8% less for `f32`, and HNSW
  queries about 6% less.
- `BruteForceMatcher::match_direct_slices` with `k = 2` keeps the two nearest neighbors with the
  tie rule of `match_exact_u8` instead of a copy of it, which also makes it about 15% faster.
  Its matches are unchanged, except that a custom metric's `-0.0` distance is returned as `0.0`,
  as HNSW returns it. `HnswMatcher::query_single` and `query_stored_with_ef` reuse a search
  workspace kept in the matcher instead of allocating 4 bytes per indexed descriptor on every
  call: single queries on an index of 8,000 descriptors take about 13% less time.
- The matchers share one set of input checks, so an input gives the same error from
  `BruteForceMatcher::match_direct_slices` and from `HnswMatcher::build` followed by
  `query_batch` or `query_single`. Matches are unchanged; the errors change in three edge cases:
  - Breaking: `match_direct_slices` returns `MatcherError::EmptyFeatures` for an empty
    database, as `build` does, where it returned an empty match list per query. It now checks
    the database before it returns an empty result for an empty batch of queries.
  - A query with a wrong length and invalid values is `MatcherError::DimensionMismatch` from
    HNSW too, where HNSW returned `MatcherError::InvalidQuery`: the length is checked before the
    values, because a metric may judge the values by the length.
  - `match_direct_slices` reports an empty query anywhere in the batch as
    `MatcherError::EmptyQuery`, not only the first one, and checks the database rows before the
    queries.

#### `openmvg-ba`

- Breaking: a problem has a table of views. `BundleView::new(pose, intrinsic)` pairs a pose with
  the intrinsic block it is seen through: pass the views to
  `BundleProblem::builder(poses, intrinsics, views, points, observations)`, build observations
  with `BundleObservation::try_new(view, point, pixel)`, and read an observation's pose and
  intrinsic from `problem.views()[observation.view()]`. With one view per pose, view `i` is
  `BundleView::new(i, intrinsic_of(i))` and keeps the pose index as view index;
  `ProblemError::ViewPoseOutOfBounds`, `ViewIntrinsicOutOfBounds`, `ObservationViewOutOfBounds`
  and `EmptyViews` replace `ObservationPoseOutOfBounds` and `IntrinsicIndexOutOfBounds`.
- Breaking: `Solution::try_new(problem, state, report)` and
  `Solution::try_new_with_quarantined_points` take a `BundleState` instead of the pose,
  intrinsic and point vectors. Start it from `BundleProblem::initial_state` and overwrite the
  blocks the adjuster refined.
- Breaking: `Solution::weak_points` returns `Result<Vec<usize>, SolutionError>`, with
  `SolutionError::ShapeMismatch` for a problem of another shape, where it panicked.
- Breaking: `StepRejections` is `#[non_exhaustive]`: read its fields, and build one with
  `Default` and `StepRejections::record` instead of a struct literal.
- Breaking, with `unstable-internals`: `SparseWorkspace::try_new(SparseTopology, options)` builds
  every sparse workspace, and `refine_ba_multi_view_sparse_with_factors`,
  `refine_ba_multi_view_self_calibrating_grouped_sparse_with_factors` and
  `selected_marginal_covariances_ba_multi_view_sparse_with_factors` take a `sensors` slice after
  the points, empty without sensors. `MultiViewMeasurements::FixedPerspectiveViews` and
  `AngularViews` (replacing `FixedPerspectiveIndexed`) and
  `SelfCalibratingMeasurements::with_view_poses` and `with_view_sensors` describe views that
  share poses or see through sensors.
- `Gauge::FixedBaseline` with a free second center returns `SolveError::Unsupported` when
  something else already sets the scale: a held camera center away from the first pose's, an
  observed control point, or fixed rig sensors with different lever arms. Use `Gauge::Free` there.
- A fixed camera center or control point closer to the anchor's center than 2⁻²⁰ times the scene
  depth no longer sets the scale, and a free camera that close no longer holds the baseline.
- `LinearSolver::Auto` chooses between the exact and the iterative camera solver from the
  problem's topology and the workspace budget, and the budget counts every worker thread the
  problem admits and the numeric storage a solve allocates after it starts, so the choice is the
  same at every thread count. A budget that only just fit can now get another solver or refuse
  the solve; raise `SolveConfig::with_workspace_budget_bytes` to keep an earlier choice.
- Large solves take less time: more of them assemble the reduced camera system in parallel, a
  nearly dense one is factored as dense tiles across the threads, and the iterative solver splits
  its products across the pool. Results stay identical at every thread count and change at
  rounding level.
- The iterative camera solver starts from the same damping as the exact solver, measures its
  conjugate-gradient residual in a norm that does not depend on the units of the scene, and adds
  a coarse correction for calibrated problems; their results change.
- The stop tests of a multi-view solve are relative to the cost, so problems whose cost is far
  below one, such as angular residuals, take more iterations and stop closer to their minimum.
  The `SolveConfig` tolerances and `ConvergenceReason` document what each test measures; the
  formulas can change in a later release.
- Multi-view solves step in world units, bound each camera step by the angle it turns the camera
  and floor the damping of rotation and translation apart, so no decision of a solve depends on
  the units of the scene: scaling a scene changes its result at the rounding level only, and a
  power of two repeats it bit for bit unless the camera step bound is active. Results change.
- With fixed intrinsics, a native solve takes a weak point that blocks a step out of its
  objective, instead of raising the damping until the step clears it, and brings it back at the
  end when the final cameras place it, else quarantines it. Such solves take fewer iterations
  and can quarantine a few other points.
- The native repair runs up to six re-solves without weak points instead of four. Self-calibration
  holds an intrinsic block that certification leaves uncertain or invalid until the end, solving
  again from the input with the full budget, and the report counts the work of every pass.
- A native solve with fixed intrinsics projects every camera through the `openmvg-core` camera
  model: solves with pinhole or undistorted Brown-Conrady cameras change at rounding level and
  accept any depth whose reciprocal is finite.
- The native adjuster solves two-view problems, such as the initial pair of an Incremental
  reconstruction, on the multi-view solver, with its stop tests, weak-point handling and rank
  certificate; their results change slightly, and their `SolveDiagnostics::linear_solver` names
  the solver that ran instead of always `Direct`.
- The iterative camera solver assembles a rig with free sensors in time logarithmic, not
  linear, in the number of body poses each sensor is seen at; results are unchanged.
- A native solve with angular residuals no longer holds the iterative solver's retained rows
  and the final rank check's factor at the same time, which lowers its peak memory.

#### `openmvg-sfm`

- `Frontend::build`, `Frontend::build_with_report`, `ViewGraph::build`, and `Frontend::verify`
  return the graph even when no pair passes geometric verification or the verified pairs yield
  no tracks, so it can be saved and inspected; the report gives both counts. The engines refuse
  such a graph with the error the front end gave, and `openmvg-sfm --matches-only` writes its
  match set.
- `openmvg_sfm::ba` re-exports `BundleView` and `BundleState`, which `BundleProblem::builder`
  and `Solution::try_new` take; a reconstruction's bundle adjustment problem has one view per
  registered view.
- A component whose gauge is a fixed baseline, adjusted with held points (fixed points or
  `OptimizationScope::PosesOnly`) or with the held pose of a view other than the baseline's,
  takes its scale from those: the problem holds the baseline's first pose under `Gauge::Free`,
  where `openmvg-ba` now refuses a fixed baseline on top of another scale and such an adjustment
  was not applicable. A held second center keeps the baseline.
- When the Global engine's full bundle adjustment, or a robust round after it, ends rank
  deficient on a few weakly attached views, it removes them with the landmarks only they support
  and solves again, where it rolled the scene back and could fail the whole reconstruction. The
  removed views stay unregistered and are listed in
  `GlobalFinishReport::removed_views_before_full_bundle_adjustment` and
  `GlobalRetriangulationRoundReport::removed_views`.
- The Global engine keeps one copy of the front-end data (keypoints, feature geometry, matches,
  verified models and tracks) where it held one per retained workspace: its pristine input, the
  candidate it tries, and the snapshot of an observed run now share it, which lowers the peak
  memory of large runs. Results are unchanged.
- The Global engine does less repeated work, with identical results: it measures each pair's
  parallax once per run, on every thread, where each graph check of an attempt measured it again
  on one; a two-view route triangulates its tracks once instead of twice; and a recovery attempt
  that would pose exactly the problem of an earlier attempt records that attempt's outcome
  instead of solving it again.
- The Global engine's robust retriangulation rounds, and the retriangulation of its
  self-calibration, no longer revive the landmarks that cleanup rejected: with no new pose they
  have no new evidence, and the next cleanup rejected most of them again, round after round.
  Reconstructions keep slightly fewer points, at a lower reprojection error.
- HNSW matching builds its indexes over the descriptors in the feature store instead of copying
  them, which cuts the memory of its indexes by more than half, and the matching stage takes the
  indexes off the available memory when it sizes its worker pool. Matches are unchanged.

### Removed

#### `openmvg-features`

- Breaking: `AlpExtractor::describe_at_support_scale`, which described caller-supplied positions
  with the ALP descriptor and had no user. Detect and describe with `AlpExtractor::extract_u8` or
  `extract_typed`.
- Breaking: the stored mode of `BruteForceMatcher`, which had no user: `BruteForceMatcher::new`
  and its `FeatureMatcher` implementation (`build`, `query_single`, `query_batch`). It copied the
  database to answer later queries; `BruteForceMatcher::match_direct_slices` gives the same
  matches without the copy. `BruteForceMatcher` loses its type parameters and keeps its two
  associated functions, `match_direct_slices` and `match_exact_u8`.

#### `openmvg-ba`

- Breaking: `ProblemError::InvalidPose`, since every `WorldToCameraPose` constructor and its
  `Deserialize` check the transform. `SolutionError::InvalidPose` reports only a view of
  `Solution::view_poses` whose composed camera center is not finite.
- Breaking, with `unstable-internals`: `kernel::two_view` and `kernel::PinholeCamera` (solve a
  two-view problem with `NativeBundleAdjuster` or the multi-view kernel), the dense drivers
  (`refine_ba_multi_view_dense`, `refine_ba_multi_view_self_calibrating_dense` and
  `refine_ba_multi_view_self_calibrating_grouped_dense`, each with its `_with_factors` form) and
  their `MultiViewBundleAdjustmentReport`, `refine_ba_multi_view_self_calibrating_sparse`, the
  sparse helpers of `CalibratedBundleAdjustmentProblem`, `SparseBundleAdjustmentWorkspace`,
  `SparseSelfCalibrationWorkspace`, `SparseNonlinearDiagnostics`,
  `ScaleGauge::FixedTranslationComponent` with `TranslationComponent`,
  `MultiViewMeasurements::Pixel` (give pinhole cameras as Core cameras in `FixedPerspective`),
  `SelfCalibratingMeasurements::new_signed_depth`, the `normalization_scale` accessors
  (covariances are in world units), and the error variants
  `MultiViewBundleAdjustmentError::InitialDampingInvalid`, `ObservationIntrinsicCountMismatch`,
  `InvalidObservationIntrinsic` and `InvalidGaugeTranslationComponent`. Use the sparse drivers and
  `SparseWorkspace` instead.
- Breaking, with `unstable-internals`: `kernel::FixedRotationError::Numerical`, which the
  observability probe never returned: a point it cannot project makes its track weak.
- Breaking, with `unstable-internals`: the dense covariance, a second implementation of the sparse
  one that the solvers never used: the `kernel::multi_view::dense` module, with
  `covariance_ba_multi_view_dense`, `covariance_ba_multi_view_dense_with_factors`,
  `DenseBundleAdjustmentWorkspace`, `MultiViewBundleAdjustmentCovariance` and
  `MultiViewBundleAdjustmentCovarianceError` (the other items it re-exported stay in
  `kernel::multi_view`), `covariance_ba_multi_view_self_calibrating_dense`,
  `covariance_ba_multi_view_self_calibrating_grouped_dense`, `SelfCalibrationWorkspace` and
  `MultiViewBundleAdjustmentDiagnostics`. Use `selected_marginal_covariances_ba_multi_view_sparse`
  and its `_with_factors` form for camera and point marginals.
- Breaking: the `numerics::refine::RefinementError` variants that no code returned
  (`EmptyResidualBlock`, `ZeroNormBearing`, `UndefinedDistortionProjection`,
  `DegenerateInitialModel`, `UndefinedSampsonResidual` and `MaskCountMismatch`), and the hidden,
  unused `numerics::refine::validate_points`, `validate_matrix` and `validate_observation_count`
  with the variants only they returned (`PointCountMismatch`, `NonFinitePoint`,
  `PointAtInfinity`, `NonFiniteInitialModel` and `InsufficientObservations`). A refiner of your
  own checks its observations itself.
- Breaking: `numerics::manifold::normalize_projective`, which returned the zero matrix for an
  input it could not normalize (use `try_normalize_projective`), and
  `numerics::manifold::essential_from_pose`, which no code used (`openmvg-geometry` builds
  essential matrices). `numerics::manifold::skew` is private to the crate.
- Breaking, with `unstable-internals`: `numerics::refine::UncertaintyModel::ImageNoiseSandwich`,
  which no covariance kernel returned, and `UncertaintyModel::is_fixed_weight_approximation`.
  The hidden `UncertaintyModel` exists only with `unstable-internals`, whose covariance kernels
  report it.

#### `openmvg-sfm`

- Breaking: `SfmError::MissingFeatures`, which no operation returned. A step that runs before
  feature extraction returns `SfmError::MissingPrerequisite`.
- Breaking, with `unstable-internals`: the `PairProposer` stage trait, with
  `SfmWorkspace::propose_pairs`, `SfmWorkspace::propose_pairs_report` and `PairProposalReport`.
  Only a unit-test stub implemented it; the front end matches every image pair.
- Breaking, with `unstable-internals`: `adapters::triangulation::DltTriangulator`, a
  perspective-only triangulator that only tests used. `TrackTriangulatorAdapter::all_observations`
  also fits every observation of a track, through any camera model.
- Breaking, with `unstable-test-support`: the synthetic scene generator of `testing`
  (`SyntheticSceneBuilder`, `SyntheticSceneGenerator`, `SyntheticSceneConfig`, `SyntheticScene`,
  `SceneType` and `CameraArrangement`). Only `testing::oracle::synthetic_oracle_fixture` used it,
  and the fixture does not change.
- Breaking, with `unstable-internals`: `PoseSet` and `LandmarkSet`, with `SfmWorkspace::poses`
  and `SfmWorkspace::landmarks_view`, which no code called. `SfmWorkspace::pose_store` and
  `SfmWorkspace::landmarks` read the same data.
- Breaking, with `unstable-internals`: `reports::QualityReport::validate`, which only its own
  tests called on reports the library builds.
- Breaking, with `unstable-internals`: `SfmWorkspace::reports` with `reports::WorkspaceReports`,
  `reports::StageReport` and `reports::RejectionSummary`. No stage ever wrote them, so the
  accessor always returned empty reports.
- Breaking, with `unstable-internals`: bundle-adjustment outcomes that no backend returned:
  `BaSolveStatus::NumericalFailure`, every `BaUnsupportedCapability` variant but `Other`,
  `BaPreflightDeferralReason::WorkspaceLimit` and `ExactObservabilityRequiresDirect`, and
  `BaPreflightDecision::NotApplicable`. The Global no-reconstruction reason
  `GlobalNoReconstructionReason::FixedRotationPreflight`, which only those two preflight
  decisions produced, goes with them; a deferred fixed-rotation preflight still defers its
  candidate and the cascade moves on.

### Fixed

#### `openmvg-ba`

- A native solve whose end costs more than its input returns its input with
  `SolveStatus::MaxIterations`, which `Solution::audit_for_commit` still refuses, as
  `NoAcceptedProgress` instead of `ObjectiveIncreased`: a Cauchy solve started near its minimum,
  such as a re-solve of the repair, could end above it and return that worse state.
- A two-view solve whose least-squares minimum recedes from the cameras, through a short
  baseline, noise or wrong matches, no longer fails with `SolveError::Numerical`.
- Under an explicit workspace budget, `LinearSolver::Auto` prefers a solver that leaves room for
  the final rank check, so a larger budget never loses the check (`Observability::NotAssessed`,
  which `Solution::audit_for_commit` refuses) that a smaller one keeps.
- Under an explicit workspace budget, `LinearSolver::Auto` counts the multi-threaded iterative
  solver's workspace to the byte. With calibrated cameras it left out 16 bytes per point, so it
  could take that solver under a budget its workspace exceeded.
- Under an explicit workspace budget, a Cauchy solve counts the copy of its input that it
  returns to after its L2 warm-up before the budget check, where it added the copy after the
  check and could hold more than the budget. A budget that only just fit can now refuse the solve.
- Under `Gauge::Free`, a problem whose held camera centers all lie on one line, with no held
  rotation, returns `SolveError::Unsupported` instead of a `Degenerate` solve. Hold a rotation,
  or a center off the line.
- A multi-view solve whose cost reductions are lost in the rounding of the measurements, such as
  one that starts at the minimum of exact data, ends `Converged` instead of `Stalled`, which
  `Solution::audit_for_commit` refused.
- The rank certificate no longer reports full rank on a camera system with an exact null
  direction, such as a camera that sees too few points for its free intrinsics: such
  self-calibrating solves, and calibrated ones with the iterative solver, end `Degenerate` with
  `Observability::RankDeficient`, whatever the units of the scene. The certificate counts an
  eigenvalue of the system scaled to a unit diagonal as zero at or below 64·ε·D·λmax, with λmax
  estimated, not bounded, by a Lanczos iteration from a fixed pseudo-random start: the estimate
  falls more than 13% short only for a start that a random draw picks with probability below
  10⁻⁶.
- Self-calibration certifies every required intrinsic block at the state it returns, with every
  refined camera valid and without the points it quarantines, and a block held in a re-solve
  keeps its input values, as `IntrinsicCertification::Required` documents.
- Self-calibration treats a camera that observes no point, an intrinsic block no observation
  uses, and fixed world points as a solve with fixed intrinsics does, where most such problems
  failed with `SolveError::Numerical`.
- `Solution::weak_points` measures the scene on the points a solution kept, so points
  quarantined far away no longer make a kept point look collapsed onto its cameras.
- `Solution` measures a pixel residual through a spherical camera the shorter way around the
  image, where a prediction and a measurement a pixel apart across its left and right edges
  counted almost a full image width.
- With the iterative operator that recomputes its point terms on several threads, a
  conjugate-gradient step that misses its tolerance falls back to an exact step instead of being
  rejected.
- The iterative camera solver accepts a conjugate-gradient step whose residual is exactly zero,
  which it rejected as a failed step, so a solve such as a translation-only one no longer counts
  needless rejected steps.
- With `unstable-internals`, the selected sparse covariance returns
  `SparseBundleAdjustmentCovarianceError::RankDeficientOrIndefinite` when its information leaves
  a direction free, where it returned huge variances along it.
- With `unstable-internals`, a sparse `Auto` workspace whose recomputed rows exceed its budget
  still takes them and reports `SparseExecutionReason::LowestMemoryBackend` instead of
  `CachedRetainedExceedsBudget`, which says they fit.
- The native preflight probes the problem the solve adjusts, without the free points the solve
  sets aside, so a free point seen once no longer fails the preflight of a problem the solve
  accepts. When the solve would refuse the input, the preflight reports `Proceed` without counts.
- A solve whose post-solve observability probe does not certify its subset takes its
  `ObservabilityDiagnostics` from the final rank check, or reports none, where it gave a pose
  rank of zero, even next to `Observability::FullRank`.
- With `unstable-internals`, a fixed-baseline gauge camera out of range returns
  `MultiViewBundleAdjustmentError::InvalidGaugeCamera` from the fixed-block validation instead of
  panicking.
- With `unstable-internals`, a sparse `Auto` workspace refuses a malformed iterative tolerance
  with `SparseBundleAdjustmentError::IterativeSchurToleranceInvalid` whatever solver it selects.
- With `unstable-internals`, the final cost and RMSE of a sparse solve with point deactivation
  cover the observations of the points still active, where the RMSE divided by every observation.

#### `openmvg-sfm`

- The Global engine's rotation-tail peel removes at most 25% of the cameras over its two rounds
  together, where each round could remove 25% of the cameras the previous one left, up to 44%
  in all.
- A Global run returns the error of a candidate attempt that is not the candidate's own failure
  on its data, such as an internal bundle adjustment failure or a configuration error, where it
  recorded the error as the attempt's failure and could end with `NoReconstruction`. Invalid
  input, a missing prerequisite and the bundle adjustment failures the finish rolls back are
  still recorded, and the next attempt runs.
- With `unstable-internals`, `PairMatcherAdapter` rejects packed binary descriptors with
  `SfmError::UnsupportedBinaryDescriptors`: its brute-force backend matched their 64-bit words as
  floats by L2 distance, and its HNSW backend returned `InvalidInput`. The built-in extractors
  produce `u8` descriptors, which match as before.
- Incremental registration of a view with lens distortion drops an observation whose pixel has
  no bearing, such as a corner past the fold of a strong barrel distortion, and counts it as an
  outlier, where the whole run failed with `InvalidInput`.
- An Incremental registration that estimated a focal length and was then rejected for lack of
  support restores the camera's previous focal length, where the rejected estimate stayed in the
  camera model.
- On 32-bit targets such as `wasm32-unknown-unknown`, the Global engine's track-scale check no
  longer overflows when it samples tracks from a large scene (about 215 000 candidate tracks and
  more), which panicked or picked wrong tracks. Results on 64-bit targets are unchanged.
- Feature extraction and matching size their worker count by the smaller of the system's
  available memory and the headroom under the process's cgroup memory limits (v2 `memory.max`,
  v1 `memory.limit_in_bytes`), where they read only the system's and could start more workers
  than a container holds. Results do not depend on the worker count.
- With `image-io`, an image decodes by the format its bytes declare, as `image_size` reads it, so a
  PNG saved under a `.jpg` name decodes where it passed the size check and then failed to decode.
  The extension decides only when the bytes match no format.
- A `Frontend` or `IncrementalSfmConfig` read from JSON gives each missing field its `default()`
  value. A front-end file without `extraction_method` loaded as SIFT without radial
  pre-calibration, and an Incremental file without `bundle_adjust_initial_pair` or
  `bundle_adjust_growth_ratio` turned off the initial-pair or growth bundle adjustment; an
  Incremental file that omitted any other field failed to load.
- A partial `sift` block of a `Frontend` read from JSON takes its missing fields from the
  `Frontend::default()` block, `High` density on at most 1600 pixels per edge, where it fell back
  to `Normal` density at native resolution, and its `preset` may be left out. With
  `unstable-internals`, `SiftFrontendConfig::default()` is that block.
- With `image-io`, the focal length of an `ImageIntrinsicPolicy::Shared` camera, such as one
  read from a `K.txt`, and of an `ImageProject` group must be a 3 mm to 3000 mm full-frame
  equivalent for the size of each image it applies to, the range the EXIF reader accepts. A focal
  length outside it returns `SfmError::InvalidInput`, naming the image and its size, where it
  started the reconstruction from a camera that could not fit the images.
- With `image-io`, reading the EXIF of a TIFF reads its header, its first and EXIF directories and
  the values of the tags the focal estimate uses, instead of loading the whole file, so a large or
  crafted TIFF no longer fills the memory.
- With `image-io`, the EXIF of a JPEG is read from its APP1 `Exif` segment alone, at most 64 KiB,
  found among the segments before the scan, and that of a PNG from an `eXIf` chunk before the
  image data, when at most 64 KiB; the other segments and chunks are skipped without being read.
  A crafted JPEG or PNG could make the EXIF lookup buffer up to the size of the file. A longer or
  malformed block, an `eXIf` chunk after the image data, or a format other than JPEG, PNG and
  TIFF counts as no EXIF.

#### `openmvg-io`

- `check` and the readers decode a table in batches of at most 2,097,152 values across its
  columns, where a table file of a few hundred bytes claiming 2^40 rows made the decoder reserve
  8 TiB and abort the process, and one claiming 131,072 rows in each of 10,000 columns reserved
  10 GiB.
- `check` and the readers reject, under `parquet.file`, a table file with a dictionary page whose
  bytes cannot hold the values it claims, a page that runs past its column chunk, or a column
  chunk outside the file. A dictionary page of 8 bytes claiming 2^31 − 1 values made the decoder
  zero-fill 16 GiB for its column. The specification states the rule (§8), the reference checker
  `omvg.py` applies it, and the conformance vector `parquet_dictionary_count` breaks it.
- `check` refuses, under `manifest.file` and `parquet.file`, a `manifest.json` or table file that
  is not a regular file, before opening it, where a FIFO in its place blocked `check` forever,
  and refuses a `manifest.json` larger than 4 MiB before reading it, where it read any size into
  memory.
- The column checks of a table file take time linear in its column count, where they compared
  every column name with every other: a table file with 100,000 extra columns took 30 seconds
  to check, and now takes under one.
- `check` refuses a list column whose top-level group is not annotated `LIST`, under
  `parquet.type`, as §8 requires; a `MAP` group of one field passed as a list, because parquet
  decodes it as one. The reference checker `omvg.py` accepted it too and refuses it the same way,
  and the conformance vector `parquet_type_map` breaks the rule.
- The OMVG specification states the checks of a table file's structure that `openmvg-io` and
  `omvg.py` make, so another reader rejects the same files (§8): at least 12 bytes, the magic
  `PAR1`, a footer length within the file, and, in the footer's Thrift encoding, counts bounded
  by the bytes left, at most 64 levels of nesting, known type codes, and `num_children` within
  the schema. `rows` is an integer up to 2^64 − 1 (§3): `omvg.py` reports a larger value under
  `manifest.tables`, as `openmvg-io` does, where it reported `manifest.rows`, and the conformance
  vector `manifest_rows_range` breaks the rule. §5 no longer orders nulls in a key, since no key
  column is nullable.
- `write_colmap`, and with it the Python `write_colmap`, refuses an image name that contains any
  Unicode whitespace character (a space, a tab, a non-breaking space, ...) or a U+001C to U+001F
  separator with `Error::Unsupported` (`ExportError` in Python), naming the image. COLMAP's text
  format splits a line on whitespace, and pycolmap on all of these, so it read `Photo 12.jpg`
  back as `Photo`; the model pointed at a missing or wrong image without any error.
- `write_colmap` refuses, with `Error::Unsupported`, a `sparse/0` that holds `cameras.bin`,
  `images.bin` or `points3D.bin`. COLMAP reads a binary model in preference to a text model, so
  after a model was saved from COLMAP, which writes binary by default, every later export was
  silently ignored.
- `write_colmap` flushes the model directory once, after replacing all three files. A failed
  flush returned `Error::Unsynced` after `cameras.txt` and left the previous `images.txt` and
  `points3D.txt`; it now reports the directory, which holds the whole new model.

#### `openmvg-cli`

- `openmvg-sfm` on a plain folder skips an image whose header reads but whose pixels cannot be
  decoded and lists it in `skipped_images`, where the reconstruction failed; the images a project
  file names must still decode. The summary line counts the registered images out of those that
  decode and the skipped ones apart, such as `3 of 4 decodable images registered, 1 skipped
  (undecodable)`, where it printed `3/5 cameras`.
- `openmvg-sfm` writes `sfm_report.json` and `intrinsic_report.json` to a new file renamed over
  the old one, so a symlink planted at either path is replaced instead of written through, and a
  failed write keeps the previous report.
- `openmvg-sfm` refuses to write into its default output directory, `images/sfm_output`, when it
  is a symbolic link, which sent every output wherever the link pointed; an explicit `--output`
  may still be one.
- `openmvg-sfm` writes `sfm_report.json` and `intrinsic_report.json` when an export fails, such
  as a `--colmap` export that refuses an image name, and reports the failure after them, so a long
  run keeps its reports and the outputs written before the failure.
- `openmvg-sfm` writes a new `reconstruction.omvg` to `reconstruction.omvg.new` and replaces
  the previous dataset only once the write succeeded, where it deleted the previous dataset first:
  a failed write, such as an image name that is not UTF-8, lost both. A `reconstruction.omvg`
  symlink is replaced, not followed. It deletes only a dataset whose manifest names `openmvg-io`
  as its generator, where it deleted any folder at that path holding a `manifest.json`.
- `openmvg-sfm-configure` looks for an embedded EXIF thumbnail in JPEG files only. For a TIFF it
  loaded the whole file into memory to read the EXIF; a TIFF preview now comes from the regular
  decode. It reads only the JPEG's APP1 `Exif` segment, at most 64 KiB, where a crafted JPEG could
  make it buffer up to the size of the file.

## [0.1.0] - 2026-10-24

The first published release: a pure-Rust library for multiple view geometry and Structure from
Motion (SfM), from camera models and minimal solvers to complete Incremental and Global
reconstruction, with Python bindings. Fixed inputs and seeds give the same output at every
supported thread count ([reproducibility contract](docs/REPRODUCIBILITY.md)).

### Added

#### `openmvg-core`

- Camera models with projection, unprojection and checked constructors: pinhole (one or two
  focal lengths), pinhole with one to three radial coefficients, Brown-Conrady, fisheye, and
  spherical.
- Thresholds and residuals typed by their unit: pixels, radians, normalized image coordinates
  and world distance.
- Typed identifiers, world-to-camera poses, relative rotation and translation measurements, and
  graph algorithms (connected components, spanning trees).
- A versioned RNG protocol (`determinism`). Every randomized API takes a seed from the caller.

#### `openmvg-geometry`

- Minimal and linear solvers: fundamental matrix (7-point, 8-point), essential matrix (5-point,
  8-point) with pose decomposition, homography (DLT, ACA), and calibrated absolute pose (seven
  P3P formulations).
- Robust estimation: an `estimate_<model>` entry point per model, plain and guided, built on
  GenRANSAC. There is also a classic RANSAC/MSAC that accepts external solvers through the
  public `robust::Solver` traits.
- Triangulation: DLT, midpoint, L1 and L∞ angular, and inverse-depth-weighted midpoint.
- Rotation averaging (robust IRLS over a sparse or dense solve), L1-IRLS translation averaging,
  global positioning, and view-graph consistency filters.
- Closed-form rigid and similarity alignment (Kabsch, Umeyama).

#### `openmvg-features`

- SIFT and ALP detectors with SIFT descriptors stored as `f32` or `u8`, and RootSIFT. Their
  extraction methods return an error for an invalid configuration and an empty result for an
  image below the detector minimum.
- Brute-force and HNSW matchers over L2 and Hamming distances, with Lowe's ratio
  test and reciprocal matching. The HNSW index is deterministic for a given seed.
- Track building with union-find.

#### `openmvg-ba`

- A checked `BundleProblem` builder with robust losses, gauge choice, and per-pose and
  per-intrinsic variable masks.
- `NativeBundleAdjuster`, a Levenberg-Marquardt solver with a Schur complement over the points,
  which returns a `Solution` the caller can inspect before applying it.

#### `openmvg-sfm`

- `Dataset::from_dir` loads a folder of images. A `K.txt` file gives fixed intrinsics; otherwise
  they are initialized from EXIF and refined during the run. Images are grouped by camera, lens,
  and focal length in millimetres, so a zoom lens at two settings is never one camera. An image
  whose EXIF focal length does not convert to pixels on its own uses the pixels per millimetre of
  the same camera's other images, or else a guess that keeps the zoom ratios. A 35 mm-equivalent
  focal length is converted against the full-frame diagonal for the camera's native 3:2 or 4:3
  format, so 4:3 and cropped images get the right focal; when present, it also overrules a
  focal-plane resolution or known sensor width it contradicts. A focal-plane resolution stays
  valid on pixels rotated after capture, and one that implies no real sensor size is ignored.
- With `image-io`, an `ImageProject` assigns the images of a folder to camera groups, each with a
  camera model and focal length, and excludes the images it does not name. It is a draft JSON file
  (schema version 1); `PreparedImageDataset::to_project` writes the automatic grouping as one,
  and `prepare_image_project` turns one back into the same dataset. `image_size` reads the pixel
  size of an image from the start of its file.
- The `Frontend` detects features, matches pairs, and verifies their geometry, producing an
  immutable `ViewGraph`. It extracts streaming ALP features by default;
  `Frontend::with_extraction_method` selects SIFT. The `ViewGraph` and the front-end
  report record the extraction method.
- The Incremental and Global engines, whose `default()` is the recommended configuration and
  includes bundle adjustment. A `Runner` adds progress reporting, cancellation and observers.
- `Reconstruction` and `RunReport` outputs. `ViewGraph` and `Reconstruction` files are binary,
  versioned and checksummed, with the conventional extension `.omvgrs`. PLY export supports ASCII
  and binary through `PlyFormat`, defaults to binary, and includes camera centers as green points.

#### `openmvg-io`

- Reader, writer and validator for the OMVG community format, `0.1-draft`: a manifest and
  Parquet tables with content hashes and stable validation rule identifiers.
- Read and write `ViewGraph`, correspondences and `Reconstruction`; read ground-truth poses
  with their length unit. The specification, independent Python reference and conformance
  vectors live in [docs/format](docs/format/OMVG_FORMAT_SPEC.md).
- COLMAP text export and the `omvg validate` command.

#### `openmvg`

- The umbrella crate re-exports `core` and `geometry`, plus `features`, `sfm` and `io` through
  their corresponding features. Its `parallel` feature turns on multi-threading in every
  enabled crate, and the `sfm` example reconstructs a folder of images.

#### `openmvg-cli`

- `openmvg-sfm` reconstructs a folder of images with the Incremental or Global engine through
  the stable SfM facade: EXIF camera grouping, a `K.txt` calibration or a project file, SIFT or
  ALP features, HNSW or brute-force matching, self-calibration, and PLY, OMVG and COLMAP output
  with a versioned JSON report. Images of the folder that cannot be read, such as empty or
  truncated files, are skipped with a warning and listed in the report.
- `openmvg-sfm-configure`, behind the `tui` feature, is a terminal app that groups
  the images of a folder into cameras and writes the project file `openmvg-sfm --project` reads.

#### Python bindings

- The `openmvg-rs` package (`import openmvg_rs`, not yet on PyPI), in `bindings/python`.
  `reconstruct(image_dir, engine=...)` runs either engine and returns a `Reconstruction`, which
  writes COLMAP and PLY, saves and loads the binary format, and pickles. Its `points` array and
  its `views` (image, `Pose` and `Camera` of each registered view) give the results to NumPy.
- `estimate_fundamental`, `estimate_homography`, `estimate_essential` and
  `estimate_absolute_pose` take NumPy arrays and return the model and an inlier mask; the pose
  estimators return the same `Pose` type as `Reconstruction.views`.

#### Platforms

- Rust 1.97 or later. The library stack supports serial `wasm32-unknown-unknown` builds with
  native default features disabled. `openmvg-features` also supports `no_std + alloc` through
  `libm`; [the developer guide](DEVELOPER.md#webassembly-profiles) lists the configurations.
