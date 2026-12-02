# OpenMVG-rs 0.2: upgrading from 0.1

0.2 is the second release. Before 1.0 a minor release can break the API, so each break is listed
below with its replacement. The full list of changes is in [CHANGELOG.md](CHANGELOG.md).

## Breaking changes

### OMVG format (`openmvg-io`)

- Writers write format `0.2` only. The `cameras` column `calibrated` is replaced by
  `intrinsics_source` (`calibration`, `metadata`, `guess`, or null).
- Readers still read `0.1-draft` datasets: `calibrated` true reads as `calibration`, false as
  `metadata`. Reading does not rewrite the dataset.
- The writers refuse calibrated intrinsics that carry a guessed focal length; mark such cameras
  as `guess`.

### `openmvg-features`

- `DescriptorStorage` is sealed. `F32Descriptor` and `U8Descriptor` are its only implementations.
- `HnswMatcher<'a, T, Met>` takes a lifetime. Write `HnswMatcher<'static, T, Met>` where a
  signature names an index made by `build`.
- `BruteForceMatcher::match_direct_slices` returns `MatcherError::EmptyFeatures` for an empty
  database.
- `AlpExtractor::describe_at_support_scale` is removed. Use `extract_u8` or `extract_typed`.
- `BruteForceMatcher::new` and its stored-database `FeatureMatcher` implementation are removed.
  Use `BruteForceMatcher::match_direct_slices`.

### `openmvg-ba`

- A problem has a table of views. Pair each pose with its intrinsic block in
  `BundleView::new(pose, intrinsic)`, pass the views to
  `BundleProblem::builder(poses, intrinsics, views, points, observations)`, and build observations
  with `BundleObservation::try_new(view, point, pixel)`.
- `Solution::try_new` takes a `BundleState`, started from `BundleProblem::initial_state`, instead of
  separate pose, intrinsic and point vectors.
- `Solution::weak_points` returns `Result<Vec<usize>, SolutionError>`.
- `StepRejections` is `#[non_exhaustive]`. Build it with `Default` and `StepRejections::record`.
- `Gauge::FixedBaseline` with a free second center returns `SolveError::Unsupported` when
  something else already sets the scale. Use `Gauge::Free` in that case.
- With `unstable-internals`: the dense drivers and the dense covariance are removed. Use the sparse
  drivers and `SparseWorkspace::try_new(SparseTopology, options)`. The `_with_factors` sparse
  drivers take a `sensors` slice. `kernel::two_view`, `kernel::PinholeCamera` and
  `MultiViewMeasurements::Pixel` are removed; give pinhole cameras as Core cameras in
  `FixedPerspective`.

### `openmvg-sfm`

- `SfmError::MissingFeatures` is removed. A step that runs before feature extraction returns
  `SfmError::MissingPrerequisite`.
- With `unstable-internals` and `unstable-test-support`: the pair-proposal stage, the perspective-only
  DLT triangulator, the synthetic scene generator, `PoseSet` and `LandmarkSet`, and the unused
  workspace report types are removed. Read poses and landmarks with `SfmWorkspace::pose_store` and
  `SfmWorkspace::landmarks`.

## Behavior changes

These keep the API, but results can change.

- Projections through pinhole cameras, and through undistorted Brown-Conrady cameras, no longer use
  a fused multiply-add. Results change at rounding level, and so do the reconstructions and the
  COLMAP export built on them.
- `Frontend::build`, `ViewGraph::build` and `Frontend::verify` return the graph even when no pair is
  verified, so it can be saved and inspected. The engines refuse such a graph with the front end's
  error.
- `LinearSolver::Auto` chooses its camera solver from the workspace budget, which now counts every
  worker thread and the storage allocated during the solve. A budget that barely fit may now choose
  another solver or refuse the solve. Raise `SolveConfig::with_workspace_budget_bytes` to keep the
  earlier choice.
- Multi-view solves no longer depend on the units of the scene, so their results change.
- The Global engine removes weakly attached views that leave a bundle adjustment rank deficient, and
  solves again, where it used to fail the reconstruction.

## New in 0.2

- Python: `reconstruct(camera_model=..., share_intrinsics=...)`.
- `openmvg-sfm`: `DatasetConfig::with_camera_model` and `DatasetConfig::with_share_unknown_cameras`.

## Versioning

- The eight publishable crates (`openmvg-core`, `openmvg-geometry`, `openmvg-features`,
  `openmvg-ba`, `openmvg-sfm`, `openmvg-io`, the `openmvg` umbrella and `openmvg-cli`) are released together with one version.
  Their intra-workspace dependencies are pinned exactly, so upgrade them together.
- Before 1.0, a minor release (0.1 → 0.2) can break the API; patch releases do not.
- Removed or renamed items get no deprecated aliases. The compiler points to every site to change,
  and the changelog lists each break.

## What semver covers

Semver covers the supported public API in both default and stable opt-in configurations,
including image decoding, observer events and OMVG interchange. APIs enabled by features
named `unstable-*` have no semver guarantee and can change in any release:

- `openmvg_sfm::unstable` and the unstable members of stable types (feature `unstable-internals`);
- `openmvg_sfm::testing` (feature `unstable-test-support`, which enables `unstable-internals`);
- the `openmvg-ba` oracle kernels (feature `unstable-internals`);

Unpublished applications and visualization adapters, and externally maintained research,
benchmark and validation tools, have no public release compatibility commitment.

The OMVG community format is version `0.2`, a draft until 1.0. Readers also read the earlier
`0.1-draft` datasets, and writers write only `0.2`; the evolution rules are stated in the
[format specification](docs/format/OMVG_FORMAT_SPEC.md). The Rust API and the draft storage
format have separate compatibility rules.

## Conventions you can rely on

- Mathematical meaning is held stricter than syntax: the residual sign and units, the gauge, the
  local chart, noise whitening, the robust loss, the covariance interpretation and the
  transactional behavior of a solve never change silently, even in a minor release.
- Config types have private fields, by-value `with_*` setters and getters named after the field.
  Their serde field names are part of the schema.
- Fallible constructors are named `try_new` or `try_<what>` (`PinholeCamera::try_with_focal`);
  `new` never fails.
- Most public enums and records are `#[non_exhaustive]`: match them with a `_ =>` arm and build
  records through their constructors.
- Each public item has one path per crate. `openmvg-core` also re-exports its vocabulary types
  (cameras, IDs, units, `RunSeed`) at the crate root.
- Randomized APIs take a caller-supplied seed; the same inputs, seed and build give the same output.

## 0.1

0.1 was the first published release, so there was no earlier public API. Its contents are listed in
[CHANGELOG.md](CHANGELOG.md).
