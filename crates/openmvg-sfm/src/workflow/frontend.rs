// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Standard image front end that turns a dataset into a verified view graph.

use super::{Dataset, ExtractionMethod, ViewGraph};
use crate::backends::{FeatureContext, FeatureExtractor, PairContext, PairMatcher};
use crate::model::ImageMeta;
use crate::reports::SkippedImage;
use crate::two_view::PairMatches;
use crate::{FeatureMatch, Keypoint, ViewPair};
use crate::{Result, SfmError, SfmWorkspace};
use openmvg_features::extraction::FeatureBudgetPolicy;
use openmvg_features::model::{DescriptorSet, ExtractedFeatures};
use std::sync::Mutex;

fn is_unlimited_budget(budget: &FeatureBudgetPolicy) -> bool {
    matches!(budget, FeatureBudgetPolicy::Unlimited)
}

/// Standard deterministic feature, matching, verification, and track-building policy.
///
/// The front end matches every image pair and prepares a reusable [`ViewGraph`]; it does not
/// choose an SfM engine or run bundle adjustment. A graph is built even when no pair passes
/// geometric verification or the verified pairs yield no tracks, so it can be saved and
/// inspected; its report gives both counts, and the engines refuse such a graph.
///
/// [`Frontend::default`] is the recommended profile. It detects ALP keypoints (Analytic
/// Laplacian Polynomial, the default detector of `openmvg-features`) at
/// [`DetectorDensity::High`](crate::DetectorDensity::High) on at most 1600 pixels per image edge,
/// describes them with RootSIFT (SIFT descriptors with a square-root normalization, stored as
/// bytes), matches them with [`MatchingMethod::Hnsw`], an approximate nearest-neighbor search,
/// keeps the matches that pass Lowe's ratio test in both directions, and pre-calibrates radial
/// distortion. The `with_*` knobs adjust it, and [`Frontend::with_extraction_method`] selects
/// [`ExtractionMethod::Sift`] at the same density instead.
///
/// In its JSON form, a missing field takes its [`Frontend::default`] value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Frontend {
    pub(super) sift: crate::adapters::features::SiftFrontendConfig,
    pub(super) extraction_method: ExtractionMethod,
    #[serde(skip_serializing_if = "is_unlimited_budget")]
    pub(super) feature_budget: FeatureBudgetPolicy,
    pub(super) matching_method: MatchingMethod,
    pub(super) radial_calibration: bool,
    pub(super) max_pairs_per_view: Option<usize>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(super) skip_undecodable_images: bool,
}

/// How a [`Frontend`] finds descriptor correspondences between two images.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
#[serde(rename_all = "snake_case")]
pub enum MatchingMethod {
    /// Approximate nearest-neighbor search over a graph built once per image (HNSW), keeping
    /// a match when the nearest descriptor is clearly closer than the second (Lowe's ratio test)
    /// in both directions. Deterministic for a given seed, and fast; the default.
    #[default]
    Hnsw,
    /// Exact search over every descriptor pair, with the same acceptance. Choose it to check
    /// the HNSW results, or when matching time does not matter.
    BruteForce,
}

impl Default for Frontend {
    /// ALP keypoints at [`DetectorDensity::High`](crate::DetectorDensity::High), RootSIFT
    /// descriptors stored as bytes, and HNSW matching with Lowe's ratio 0.8 in both directions.
    fn default() -> Self {
        Self {
            sift: crate::adapters::features::SiftFrontendConfig::default(),
            extraction_method: ExtractionMethod::Alp,
            feature_budget: FeatureBudgetPolicy::Unlimited,
            matching_method: MatchingMethod::Hnsw,
            radial_calibration: true,
            max_pairs_per_view: None,
            skip_undecodable_images: false,
        }
    }
}

impl Frontend {
    /// Feature extraction method; both emit the descriptors the profile's matching expects.
    #[must_use]
    pub const fn with_extraction_method(mut self, extraction_method: ExtractionMethod) -> Self {
        self.extraction_method = extraction_method;
        self
    }

    /// The feature extraction method.
    #[must_use]
    pub const fn extraction_method(&self) -> ExtractionMethod {
        self.extraction_method
    }

    /// Limit the number of features per image, before description, with a
    /// [`FeatureBudgetPolicy`](crate::FeatureBudgetPolicy).
    /// [`FeatureBudgetPolicy::strongest`](crate::FeatureBudgetPolicy::strongest) is the
    /// recommended cap; the default keeps every feature.
    ///
    /// ALP ranks keypoints before orientation, and SIFT ranks oriented keypoints. The count is an
    /// upper bound, because a keypoint without a valid descriptor is dropped.
    ///
    /// ```
    /// use openmvg_sfm::{FeatureBudgetPolicy, Frontend};
    ///
    /// let frontend = Frontend::default().with_feature_budget(FeatureBudgetPolicy::strongest(4000));
    /// assert_eq!(frontend.feature_budget(), FeatureBudgetPolicy::strongest(4000));
    /// ```
    #[must_use]
    pub const fn with_feature_budget(mut self, budget: FeatureBudgetPolicy) -> Self {
        self.feature_budget = budget;
        self
    }

    /// Budget applied to either native extraction method.
    #[must_use]
    pub const fn feature_budget(&self) -> FeatureBudgetPolicy {
        self.feature_budget
    }

    /// Descriptor matching method.
    #[must_use]
    pub const fn with_matching_method(mut self, matching_method: MatchingMethod) -> Self {
        self.matching_method = matching_method;
        self
    }

    /// The descriptor matching method.
    #[must_use]
    pub const fn matching_method(&self) -> MatchingMethod {
        self.matching_method
    }

    /// Downscale images so their longest edge is at most `max_dimension` pixels before feature
    /// extraction; `None` keeps native resolution.
    #[must_use]
    pub const fn with_max_dimension(mut self, max_dimension: Option<u32>) -> Self {
        self.sift = self.sift.with_optional_max_dimension(max_dimension);
        self
    }

    /// Detector density for either extraction method: each level selects the SIFT or ALP
    /// preset of the same name. It does not change descriptor encoding or matching.
    /// [`DetectorDensity::Ultra`](crate::DetectorDensity::Ultra) is SIFT only; building an ALP
    /// front end with it fails.
    #[must_use]
    pub const fn with_density(mut self, density: crate::DetectorDensity) -> Self {
        self.sift = self.sift.with_density(density);
        self
    }

    /// The detector density.
    #[must_use]
    pub const fn density(&self) -> crate::DetectorDensity {
        self.sift.density()
    }

    /// Estimate `k1` after verification for camera groups that declare a radial model with
    /// unknown (all-zero) distortion. Pinhole groups, groups with known distortion, and datasets
    /// with [calibrated intrinsics](Dataset::has_calibrated_intrinsics) are never changed.
    #[must_use]
    pub const fn with_radial_calibration(mut self, radial_calibration: bool) -> Self {
        self.radial_calibration = radial_calibration;
        self
    }

    /// Keep, for every image, its `max_pairs_per_view` verified pairs with the most inliers, and
    /// deactivate the other pairs before tracking. A pair stays when it is among the strongest at
    /// either of its two images, so an image with at most that many pairs keeps all of them;
    /// `None` (the default) keeps every verified pair. The budget must be positive; building
    /// fails otherwise.
    ///
    /// Dense captures of repeated structure (two similar facades, for instance) verify many weak
    /// pairs that chain unrelated parts of the scene together; dropping them lets the engines
    /// reconstruct each part in place. Choose a budget near the number of images that truly
    /// overlap each image in the capture.
    ///
    /// It is a trade-off, not a free improvement: on most datasets it changes little, and on
    /// some it costs a few cameras or some accuracy, so it is opt-in.
    #[must_use]
    pub const fn with_max_pairs_per_view(mut self, max_pairs_per_view: Option<usize>) -> Self {
        self.max_pairs_per_view = max_pairs_per_view;
        self
    }

    /// The per-image pair budget of the strongest-pairs filter, when enabled.
    #[must_use]
    pub const fn max_pairs_per_view(&self) -> Option<usize> {
        self.max_pairs_per_view
    }

    /// Leave an image whose pixels cannot be decoded, such as a corrupt file, without features
    /// instead of failing the build. The image keeps its view, so no engine registers it, and
    /// [`FrontendReport::skipped_images`](crate::reports::FrontendReport::skipped_images) lists
    /// it. Building still fails when fewer than two images decode, and on any other extraction
    /// error, such as an image whose decoded size disagrees with the dataset.
    ///
    /// Off by default, so that every image of a curated dataset is accounted for. Turn it on for
    /// a folder that may hold the leftovers of a failed copy or download.
    #[must_use]
    pub const fn with_skip_undecodable_images(mut self, skip: bool) -> Self {
        self.skip_undecodable_images = skip;
        self
    }

    /// Whether an image whose pixels cannot be decoded is left without features.
    #[must_use]
    pub const fn skips_undecodable_images(&self) -> bool {
        self.skip_undecodable_images
    }

    /// SIFT descriptor encoding, detector density and resolution settings.
    ///
    /// The shared budget is available separately through [`Self::feature_budget`].
    #[cfg(feature = "unstable-internals")]
    #[must_use]
    pub const fn sift(&self) -> crate::adapters::features::SiftFrontendConfig {
        self.sift
    }

    /// Prepare an immutable [`ViewGraph`] without changing the input dataset; the same as
    /// [`ViewGraph::build`].
    pub fn build(&self, dataset: &Dataset) -> Result<ViewGraph> {
        self.build_with_report(dataset, &()).map(|(graph, _)| graph)
    }

    /// [`Self::build`], reporting progress for every front-end stage to `progress` and returning
    /// what each stage produced. The progress sink does not change the result.
    pub fn build_with_report(
        &self,
        dataset: &Dataset,
        progress: &dyn crate::progress::SfmProgressSink,
    ) -> Result<(ViewGraph, crate::reports::FrontendReport)> {
        let mut workspace = dataset.workspace.clone();
        // A dataset carries no pairs, so the front end matches every image pair.
        workspace.install_pair_graph_before_matching(
            crate::workspace::pair_graph::PairGraph::exhaustive(workspace.views().len())?,
        )?;
        // A calibrated dataset keeps its distortion, even when it is zero.
        let radial_calibration = self.radial_calibration && !dataset.calibrated_intrinsics;
        let report = self.run_stages(&mut workspace, None, None, radial_calibration, progress)?;
        // Descriptors serve matching only; the graph keeps the keypoints its matches index.
        workspace.release_descriptors()?;
        let graph = ViewGraph::try_from_workspace(workspace)?
            .with_calibrated_intrinsics(dataset.calibrated_intrinsics)
            .with_extraction_method(report.extraction_method);
        Ok((graph, report))
    }

    /// Verify putative matches computed elsewhere, such as by another front end or read from a
    /// dataset, and prepare an immutable [`ViewGraph`] without reading images; `progress` and the
    /// returned report are those of [`Self::build_with_report`].
    ///
    /// `keypoints` holds the keypoints of every view of `dataset`, in view order and in
    /// source-image pixels. `matches` holds the putative matches of each pair at most once, keyed
    /// by its [`ViewPair`], whose first view is the lower one: the first feature of every match
    /// belongs to that view, so reverse the matches of a pair computed in the other order. Only
    /// these pairs are verified. Extraction and matching settings do not apply; verification,
    /// radial calibration, [`Self::with_max_pairs_per_view`], and tracking run as in
    /// [`Self::build`].
    ///
    /// # Errors
    ///
    /// - [`SfmError::InvalidInput`] if `keypoints` does not hold one list per view, a pair
    ///   repeats, or a match names a missing keypoint.
    /// - [`SfmError::InvalidId`] if a pair names a view outside the dataset.
    /// - A feature-data error if a pair's matches are not sorted and unique.
    pub fn verify(
        &self,
        dataset: &Dataset,
        keypoints: Vec<Vec<Keypoint>>,
        matches: Vec<(ViewPair, Vec<FeatureMatch>)>,
        progress: &dyn crate::progress::SfmProgressSink,
    ) -> Result<(ViewGraph, crate::reports::FrontendReport)> {
        let mut workspace = dataset.workspace.clone();
        if keypoints.len() != workspace.views().len() {
            return Err(SfmError::InvalidInput(format!(
                "{} keypoint lists for {} views",
                keypoints.len(),
                workspace.views().len()
            )));
        }
        let pairs = crate::workspace::pair_graph::PairGraph::try_new(
            workspace.views().len(),
            matches.iter().map(|(pair, _)| *pair),
        )?;
        if pairs.len() != matches.len() {
            return Err(SfmError::InvalidInput(
                "a pair appears more than once in the matches".to_owned(),
            ));
        }
        workspace.install_pair_graph_before_matching(pairs)?;
        let extractor =
            StoredKeypoints(keypoints.into_iter().map(|k| Mutex::new(Some(k))).collect());
        let matcher = StoredMatches(Mutex::new(matches.into_iter().collect()));
        let radial_calibration = self.radial_calibration && !dataset.calibrated_intrinsics;
        let report = self.run_stages(
            &mut workspace,
            Some(&extractor),
            Some(&matcher),
            radial_calibration,
            progress,
        )?;
        workspace.release_descriptors()?;
        let graph = ViewGraph::try_from_workspace(workspace)?
            .with_calibrated_intrinsics(dataset.calibrated_intrinsics);
        Ok((graph, report))
    }

    /// Run the front end on a workspace whose pair graph is already installed, completing only
    /// the images and pairs that still lack features, matches, or a verification verdict.
    ///
    /// `extractor` replaces the extractor of [`Self::extraction_method`] and `matcher` the matcher that
    /// [`Self::matching_method`] selects; `None` keeps the profile's own. A replacement extractor must
    /// emit the descriptors the matcher expects, and the report then records no extraction method.
    /// Verification, radial calibration, and the empty-result checks are the same either way.
    #[cfg(feature = "unstable-internals")]
    pub fn stage_with(
        &self,
        workspace: &mut SfmWorkspace,
        extractor: Option<&dyn crate::backends::FeatureExtractor>,
        matcher: Option<&dyn crate::backends::PairMatcher>,
        progress: &dyn crate::progress::SfmProgressSink,
    ) -> Result<crate::reports::FrontendReport> {
        let report = self.run_stages(
            workspace,
            extractor,
            matcher,
            self.radial_calibration,
            progress,
        )?;
        super::engines::require_reconstructable(
            report.verified_pair_count,
            report.track_count,
            workspace.pair_graph().len(),
        )?;
        Ok(report)
    }

    fn run_stages(
        &self,
        workspace: &mut SfmWorkspace,
        extractor: Option<&dyn crate::backends::FeatureExtractor>,
        matcher: Option<&dyn crate::backends::PairMatcher>,
        radial_calibration: bool,
        progress: &dyn crate::progress::SfmProgressSink,
    ) -> Result<crate::reports::FrontendReport> {
        use crate::adapters::features::SiftFrontendPreset;
        use crate::adapters::matching::{MatchAcceptance, MatcherType, PairMatcherAdapter};
        let preset = self.sift.preset();
        let hnsw;
        let matcher: &dyn crate::backends::PairMatcher =
            match (matcher, self.matching_method, preset) {
                (Some(matcher), _, _) => matcher,
                (None, MatchingMethod::BruteForce, _) => &preset,
                (None, MatchingMethod::Hnsw, SiftFrontendPreset::Quality) => {
                    hnsw = PairMatcherAdapter::new(
                        MatcherType::hnsw_default(),
                        preset.ratio(),
                        MatchAcceptance::Reciprocal,
                    );
                    &hnsw
                }
            };
        let (sift, alp);
        let (extractor, extraction_method): (&dyn crate::backends::FeatureExtractor, _) =
            match (extractor, self.extraction_method) {
                (Some(extractor), _) => (extractor, None),
                (None, ExtractionMethod::Sift) => {
                    sift = self
                        .sift
                        .extractor()
                        .with_feature_budget(self.feature_budget);
                    (&sift, Some(ExtractionMethod::Sift))
                }
                (None, ExtractionMethod::Alp) => {
                    let alp_preset = self.sift.density().alp_preset().ok_or_else(|| {
                        crate::SfmError::InvalidConfig(
                            "ALP has no ultra detector density; raise the maximum image \
                             dimension for finer scales"
                                .to_owned(),
                        )
                    })?;
                    alp = crate::adapters::features::alp::AlpFeatureExtractor::new(preset)
                        .with_alp_preset(alp_preset)
                        .with_feature_budget(self.feature_budget)
                        .with_optional_max_dimension(self.sift.max_dimension());
                    (&alp, Some(ExtractionMethod::Alp))
                }
            };
        // Only the built-in extractors, whose featureless images carry RootSIFT bytes, skip.
        let skipping = (self.skip_undecodable_images && extraction_method.is_some())
            .then(|| SkipUndecodable::new(extractor));
        let extractor = skipping
            .as_ref()
            .map_or(extractor, |skipping| skipping as &dyn FeatureExtractor);
        let mut report = crate::ops::frontend::run_frontend(
            workspace,
            extractor,
            matcher,
            &crate::adapters::verification::CalibratedVerifier::default(),
            radial_calibration,
            self.max_pairs_per_view,
            progress,
        )?;
        report.extraction_method = extraction_method;
        if let Some(skipping) = skipping {
            report.skipped_images = skipping.into_skipped()?;
        }
        crate::progress::cancellation_point(progress)?;
        let decoded = report.view_count - report.skipped_images.len();
        if !report.skipped_images.is_empty() && decoded < 2 {
            return Err(SfmError::InvalidInput(format!(
                "SfM requires at least two images; {decoded} could be decoded and {} could not",
                report.skipped_images.len()
            )));
        }
        Ok(report)
    }
}

/// Extractor that hands each view its given keypoints, once, with placeholder descriptors that
/// only [`StoredMatches`] sees. The keypoints move out instead of being copied.
struct StoredKeypoints(Vec<Mutex<Option<Vec<Keypoint>>>>);

impl FeatureExtractor for StoredKeypoints {
    fn extract(&self, ctx: &FeatureContext, _meta: &ImageMeta) -> Result<ExtractedFeatures> {
        let keypoints = self
            .0
            .get(ctx.view.index())
            .ok_or_else(|| {
                SfmError::InvalidInput(format!("no keypoints for view {}", ctx.view.index()))
            })?
            .lock()
            .map_err(|_| SfmError::InvariantViolation("a feature worker panicked".to_owned()))?
            .take()
            .ok_or_else(|| {
                SfmError::InvariantViolation(format!(
                    "the keypoints of view {} were already extracted",
                    ctx.view.index()
                ))
            })?;
        let descriptors = DescriptorSet::try_u8(vec![0; keypoints.len()], 1)?;
        Ok(ExtractedFeatures::try_new(keypoints, descriptors)?)
    }

    fn worker_memory_gib(&self) -> f64 {
        0.0
    }
}

/// Matcher that hands each pair its given putative matches, which move out instead of being
/// copied.
struct StoredMatches(Mutex<std::collections::BTreeMap<ViewPair, Vec<FeatureMatch>>>);

impl PairMatcher for StoredMatches {
    fn match_features(
        &self,
        ctx: &PairContext,
        fi: &ExtractedFeatures,
        fj: &ExtractedFeatures,
    ) -> Result<PairMatches> {
        let matches = self
            .0
            .lock()
            .map_err(|_| SfmError::InvariantViolation("a matching worker panicked".to_owned()))?
            .remove(&ctx.pair)
            .unwrap_or_default();
        if let Some(bad) = matches.iter().find(|m| {
            m.first().index() >= fi.keypoints().len() || m.second().index() >= fj.keypoints().len()
        }) {
            return Err(SfmError::InvalidInput(format!(
                "pair ({}, {}) matches feature {} to feature {}, but the views have {} and {} keypoints",
                ctx.view_i.index(),
                ctx.view_j.index(),
                bad.first().index(),
                bad.second().index(),
                fi.keypoints().len(),
                fj.keypoints().len()
            )));
        }
        PairMatches::try_new(ctx.pair, matches)
    }
}

/// Extractor that leaves an image without features when its pixels cannot be decoded, and
/// records why.
struct SkipUndecodable<'a> {
    extractor: &'a dyn FeatureExtractor,
    skipped: std::sync::Mutex<Vec<SkippedImage>>,
}

impl<'a> SkipUndecodable<'a> {
    fn new(extractor: &'a dyn FeatureExtractor) -> Self {
        Self {
            extractor,
            skipped: std::sync::Mutex::new(Vec::new()),
        }
    }

    /// The skipped images in view order, whatever order the workers recorded them in.
    fn into_skipped(self) -> Result<Vec<SkippedImage>> {
        let mut skipped = self
            .skipped
            .into_inner()
            .map_err(|_| SfmError::InvariantViolation("a feature worker panicked".to_owned()))?;
        skipped.sort_by_key(|image| image.view);
        Ok(skipped)
    }
}

impl FeatureExtractor for SkipUndecodable<'_> {
    fn extract(&self, ctx: &FeatureContext, meta: &ImageMeta) -> Result<ExtractedFeatures> {
        match self.extractor.extract(ctx, meta) {
            Err(error @ (SfmError::Image(_) | SfmError::ImageRead { .. })) => {
                self.skipped
                    .lock()
                    .map_err(|_| {
                        SfmError::InvariantViolation("a feature worker panicked".to_owned())
                    })?
                    .push(SkippedImage {
                        view: ctx.view,
                        reason: error.to_string(),
                    });
                // What the built-in extractors return for an image without keypoints.
                Ok(ExtractedFeatures::try_new(
                    Vec::new(),
                    DescriptorSet::try_u8(Vec::new(), 128)?,
                )?)
            }
            result => result,
        }
    }

    fn worker_memory_gib(&self) -> f64 {
        self.extractor.worker_memory_gib()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::IncrementalSfmConfig;
    use crate::{Camera, FeatureId, Incremental, ViewId};
    use nalgebra::{Point3, Rotation3, Vector3};

    const VIEWS: usize = 6;
    const POINTS: usize = 300;

    type PutativeMatches = Vec<(ViewPair, Vec<FeatureMatch>)>;

    /// Cameras on an arc looking at a cloud of points: every view's projections as keypoints
    /// (feature `i` sees point `i`), and for every pair the true matches plus a few wrong ones.
    fn synthetic_correspondences() -> (Dataset, Vec<Vec<Keypoint>>, PutativeMatches) {
        let (width, height, focal) = (640, 480, 500.0);
        let mut state = 12_345_u64;
        let mut uniform = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let points: Vec<Point3<f64>> = (0..POINTS)
            .map(|_| Point3::new(4.0 * uniform(), 7.0 * uniform(), 2.0 * uniform()))
            .collect();
        let keypoints: Vec<Vec<Keypoint>> = (0..VIEWS)
            .map(|view| {
                let angle = (view as f64 - 2.5) * 0.12;
                let rotation = Rotation3::from_axis_angle(&Vector3::y_axis(), -angle);
                let center = Point3::new(10.0 * angle.sin(), 0.0, -10.0 * angle.cos());
                points
                    .iter()
                    .map(|point| {
                        let x = rotation * (point - center);
                        Keypoint::try_new(
                            (focal * x.x / x.z + 319.5) as f32,
                            (focal * x.y / x.z + 239.5) as f32,
                            1.0,
                            0.0,
                        )
                        .unwrap()
                    })
                    .collect()
            })
            .collect();
        let matches = (0..VIEWS)
            .flat_map(|i| ((i + 1)..VIEWS).map(move |j| (i, j)))
            .map(|(i, j)| {
                // Sorted by first feature, as `PairMatches` stores them.
                let pair: Vec<FeatureMatch> = (0..POINTS)
                    .map(|k| match k % 10 {
                        // Every tenth match is wrong.
                        0 => FeatureMatch::try_new(
                            FeatureId::new(k),
                            FeatureId::new((k + 37) % POINTS),
                            None,
                        ),
                        _ => FeatureMatch::try_new(FeatureId::new(k), FeatureId::new(k), None),
                    })
                    .collect::<std::result::Result<_, _>>()
                    .unwrap();
                (ViewPair::new(ViewId::new(i), ViewId::new(j)), pair)
            })
            .collect();
        let dataset = Dataset::builder()
            .image_meta(
                (0..VIEWS)
                    .map(|view| ImageMeta::external_id(format!("view-{view}"), width, height)),
            )
            .camera_models([Camera::try_pinhole(focal, focal, 319.5, 239.5).unwrap()])
            .calibrated_intrinsics(true)
            .build()
            .unwrap();
        (dataset, keypoints, matches)
    }

    #[test]
    fn verify_flags_wrong_matches_and_feeds_an_engine() {
        let (dataset, keypoints, matches) = synthetic_correspondences();
        let (graph, report) = Frontend::default()
            .verify(&dataset, keypoints, matches, &())
            .unwrap();
        assert!(graph.has_calibrated_intrinsics());
        assert_eq!(report.verified_pair_count, VIEWS * (VIEWS - 1) / 2);
        // A wrong match can fall on its epipolar line by chance, which two views cannot detect.
        let (mut wrong, mut wrong_kept) = (0, 0);
        for pair in graph.pairs() {
            let (_, inliers) = pair.verified().unwrap();
            for (matched, &inlier) in pair.matches().iter().zip(inliers) {
                if matched.first() == matched.second() {
                    assert!(inlier, "{matched:?}");
                } else {
                    wrong += 1;
                    wrong_kept += usize::from(inlier);
                }
            }
        }
        assert!(
            wrong_kept * 10 < wrong,
            "{wrong_kept} of {wrong} wrong matches kept"
        );
        let output = Incremental::new(IncrementalSfmConfig::default())
            .run_prepared(&graph)
            .unwrap();
        assert_eq!(output.reconstruction().registered_view_count(), VIEWS);
    }

    #[test]
    fn verify_rejects_inputs_that_do_not_fit_the_dataset() {
        let (dataset, keypoints, matches) = synthetic_correspondences();
        let frontend = Frontend::default();
        let short = keypoints[1..].to_vec();
        assert!(matches!(
            frontend.verify(&dataset, short, matches.clone(), &()),
            Err(SfmError::InvalidInput(message)) if message.contains("keypoint lists")
        ));
        let mut repeated = matches.clone();
        repeated.push(matches[0].clone());
        assert!(matches!(
            frontend.verify(&dataset, keypoints.clone(), repeated, &()),
            Err(SfmError::InvalidInput(message)) if message.contains("more than once")
        ));
        let mut out_of_range = matches;
        out_of_range[0]
            .1
            .push(FeatureMatch::try_new(FeatureId::new(POINTS), FeatureId::new(0), None).unwrap());
        assert!(matches!(
            frontend.verify(&dataset, keypoints, out_of_range, &()),
            Err(SfmError::InvalidInput(message)) if message.contains("keypoints")
        ));
    }

    #[test]
    fn compact_frontend_is_rejected_and_quality_keeps_its_wire_shape() {
        let wire = serde_json::json!({
            "sift": {"preset": "compact", "max_dimension": 1600},
            "matching_method": "brute_force",
        });
        let error = serde_json::from_value::<Frontend>(wire).unwrap_err();
        assert!(error.to_string().contains("unknown variant `compact`"));

        let standard = Frontend::default();
        let wire = serde_json::to_value(standard).unwrap();
        assert_eq!(
            wire,
            serde_json::json!({
                "sift": {"preset": "quality", "density": "high", "max_dimension": 1600},
                "extraction_method": "alp",
                "matching_method": "hnsw",
                "radial_calibration": true,
                "max_pairs_per_view": null,
            })
        );
        let restored: Frontend = serde_json::from_value(wire).unwrap();
        assert_eq!(restored, standard);
        assert_eq!(restored.density(), crate::DetectorDensity::High);
        assert_eq!(restored.feature_budget(), FeatureBudgetPolicy::Unlimited);
    }

    #[test]
    fn shared_density_and_budget_round_trip_for_both_methods() {
        let budget = FeatureBudgetPolicy::spatial_four_by_four(32);
        let frontend = Frontend::default()
            .with_density(crate::DetectorDensity::Normal)
            .with_feature_budget(budget);
        assert_eq!(frontend.extraction_method(), ExtractionMethod::Alp);
        assert_eq!(frontend.density(), crate::DetectorDensity::Normal);
        assert_eq!(frontend.feature_budget(), budget);
        let wire = serde_json::to_value(frontend).unwrap();
        assert_eq!(wire["sift"]["density"], "normal");
        assert_eq!(
            wire["feature_budget"],
            serde_json::to_value(budget).unwrap()
        );
        assert_eq!(serde_json::from_value::<Frontend>(wire).unwrap(), frontend);
        let sift = frontend.with_extraction_method(ExtractionMethod::Sift);
        assert_eq!(sift.density(), crate::DetectorDensity::Normal);
        assert_eq!(sift.feature_budget(), budget);
        assert_eq!(sift.extraction_method(), ExtractionMethod::Sift);
    }

    /// A front-end file that omits a field gets the field's `Frontend::default` value: ALP
    /// extraction and radial pre-calibration, not SIFT and none.
    #[test]
    fn missing_fields_take_the_default_profile() {
        let mut wire = serde_json::to_value(Frontend::default()).unwrap();
        let fields = wire.as_object_mut().unwrap();
        fields.remove("extraction_method");
        fields.remove("radial_calibration");
        fields.remove("matching_method");
        assert_eq!(
            serde_json::from_value::<Frontend>(wire).unwrap(),
            Frontend::default()
        );

        // A partial `sift` block takes the rest of the default profile's block too.
        for sift in [
            serde_json::json!({ "preset": "quality" }),
            serde_json::json!({}),
        ] {
            let partial = serde_json::json!({ "sift": sift });
            assert_eq!(
                serde_json::from_value::<Frontend>(partial).unwrap(),
                Frontend::default(),
                "{sift}"
            );
        }
        let native = serde_json::json!({ "sift": { "max_dimension": null } });
        assert_eq!(
            serde_json::from_value::<Frontend>(native)
                .unwrap()
                .sift
                .max_dimension(),
            None
        );

        let partial = serde_json::json!({ "matching_method": "brute_force" });
        assert_eq!(
            serde_json::from_value::<Frontend>(partial).unwrap(),
            Frontend::default().with_matching_method(MatchingMethod::BruteForce)
        );
    }
}
