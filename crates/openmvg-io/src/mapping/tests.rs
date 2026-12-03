// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use arrow_array::Array;
use nalgebra::{Matrix3, Point2, Point3};
use openmvg_core::camera::{
    FisheyeCamera, FisheyeDistortion, PinholeCamera, RadialDistortion, SphericalCamera,
    TangentialDistortion,
};
use openmvg_sfm::model::{ImageMeta, IntrinsicPrior, PairGeometry, ViewRecord};
use openmvg_sfm::{
    Camera, FeatureId, FeatureMatch, IntrinsicId, Keypoint, PoseId, Reconstruction, SfmEngine,
    ViewGraph, ViewGraphParts, ViewId, ViewPair, WorldToCameraPose,
};

use super::cameras::{CameraRow, IntrinsicsSource, cameras_table};
use super::*;
use crate::fixtures::*;
use crate::format::load;
use crate::format::table::{Column, Table, Values};
use crate::format::version::Version;
use crate::format::write::ManifestFields;
use crate::{Error, LengthUnit, ReadOptions, WriteOptions, check};
#[cfg(unix)]
use crate::{Rule, Violation};

const POINT_COUNT: usize = 24;

/// A valid conformance vector; `None` when the source tree lacks the vectors.
fn testdata(vector: &str) -> Option<PathBuf> {
    crate::format::conformance::testdata().map(|root| root.join("valid").join(vector))
}

fn cameras() -> Vec<Camera> {
    let pinhole = PinholeCamera::try_new(FOCAL, 505.0, 320.5, 239.5).unwrap();
    vec![
        Camera::Pinhole(pinhole.clone()),
        Camera::try_brown_conrady(
            FOCAL,
            505.0,
            320.5,
            239.5,
            RadialDistortion::K1K2(-0.125, 0.0),
            TangentialDistortion::P1P2(0.0009765625, -0.001953125),
        )
        .unwrap(),
        Camera::Fisheye(
            FisheyeCamera::try_new(
                pinhole,
                FisheyeDistortion::K1K2K3K4(0.0078125, 0.0, -0.001, 0.0002),
            )
            .unwrap(),
        ),
        Camera::Spherical(SphericalCamera::try_new(640).unwrap()),
    ]
}

/// Four views, one per camera model, and one pair per pair kind: essential with a partial
/// inlier mask, fundamental without a pose, homography with one, rotation only, rejected with
/// matches, and rejected without.
fn mixed_graph() -> ViewGraph {
    let views = (0..4)
        .map(|view| {
            let height = if view == 3 { 320 } else { 480 };
            ViewRecord::new(
                ViewId::new(view),
                image(view, 640, height),
                IntrinsicId::new(view),
                PoseId::new(view),
            )
        })
        .collect();
    let mask: Vec<bool> = (0..POINT_COUNT).map(|index| index % 5 != 0).collect();
    let pose = |first, second| relative_pose(first, second);
    let parts = ViewGraphParts::new(
        11,
        cameras(),
        views,
        (0..4).map(|view| keypoints(view, POINT_COUNT)).collect(),
    )
    .with_pair(
        pair(0, 1),
        matches(POINT_COUNT),
        Some((
            PairGeometry::Essential {
                matrix: essential(&pose(0, 1)),
                relative_pose: Some(pose(0, 1)),
            },
            mask.clone(),
        )),
    )
    .with_pair(
        pair(0, 2),
        matches(POINT_COUNT),
        Some((
            PairGeometry::Fundamental {
                matrix: essential(&pose(0, 2)) * 1e-3,
                relative_pose: None,
            },
            vec![true; POINT_COUNT],
        )),
    )
    .with_pair(
        pair(0, 3),
        matches(POINT_COUNT),
        Some((
            PairGeometry::Homography {
                matrix: *pose(0, 3).rotation_source_to_target().matrix(),
                relative_pose: Some(pose(0, 3)),
            },
            mask,
        )),
    )
    .with_pair(
        pair(1, 2),
        matches(POINT_COUNT),
        Some((
            PairGeometry::RotationOnly {
                rotation: *pose(1, 2).rotation_source_to_target(),
            },
            vec![true; POINT_COUNT],
        )),
    )
    .with_pair(pair(1, 3), matches(POINT_COUNT), None)
    .with_pair(pair(2, 3), Vec::new(), None)
    .with_calibrated_intrinsics(true);
    ViewGraph::try_from_parts(parts).unwrap()
}

type StoredPair = (
    ViewPair,
    Vec<FeatureMatch>,
    Option<(PairGeometry, Vec<bool>)>,
);

fn graph_pairs(graph: &ViewGraph) -> Vec<StoredPair> {
    graph
        .pairs()
        .map(|pair| {
            (
                pair.views(),
                pair.matches().to_vec(),
                pair.verified()
                    .map(|(geometry, inliers)| (geometry, inliers.to_vec())),
            )
        })
        .collect()
}

fn all_keypoints(graph: &ViewGraph) -> Vec<Vec<Keypoint>> {
    graph
        .views()
        .iter()
        .map(|view| graph.keypoints(view.id).unwrap().to_vec())
        .collect()
}

fn options() -> (WriteOptions, ReadOptions) {
    (
        WriteOptions::new().with_image_root(IMAGE_ROOT),
        ReadOptions::new()
            .with_image_root(IMAGE_ROOT)
            .with_root_seed(11),
    )
}

#[test]
fn view_graph_round_trips_every_camera_model_and_pair_kind() {
    let scratch = tempfile::tempdir().unwrap();
    let (write_options, read_options) = options();
    let graph = mixed_graph();
    let path = scratch.path().join("mixed.omvg");
    write_view_graph(&graph, &path, &write_options).unwrap();
    assert!(check(&path).is_empty());

    let read = read_view_graph(&path, &read_options).unwrap();
    assert_eq!(read.views(), graph.views());
    assert_eq!(read.camera_models(), graph.camera_models());
    assert_eq!(all_keypoints(&read), all_keypoints(&graph));
    assert_eq!(graph_pairs(&read), graph_pairs(&graph));
    assert_eq!(
        read.has_calibrated_intrinsics(),
        graph.has_calibrated_intrinsics()
    );
    assert_eq!(priors(&read), priors(&graph));
    assert_eq!(read.root_seed(), graph.root_seed());

    // Writing what was read reproduces the dataset, manifest hashes included.
    let again = scratch.path().join("again.omvg");
    write_view_graph(&read, &again, &write_options).unwrap();
    assert_eq!(
        fs::read(again.join("manifest.json")).unwrap(),
        fs::read(path.join("manifest.json")).unwrap()
    );
}

#[test]
fn view_graph_is_written_as_the_specification_lays_it_out() {
    let scratch = tempfile::tempdir().unwrap();
    let path = scratch.path().join("mixed.omvg");
    write_view_graph(&mixed_graph(), &path, &options().0).unwrap();
    let loaded = load(&path);
    let manifest = loaded.manifest.unwrap();
    assert_eq!(manifest.profiles, ["dataset"]);
    assert_eq!(manifest.length_unit, LengthUnit::Unknown);
    let tables = &loaded.tables;
    let cameras = super::columns::Rows::new(&tables["cameras"]);
    let sources: Vec<_> = (0..cameras.len())
        .map(|row| cameras.string("intrinsics_source", row))
        .collect();
    assert_eq!(
        sources,
        [
            Some("calibration"),
            Some("calibration"),
            Some("calibration"),
            None
        ],
        "a calibrated graph's spherical camera records no source"
    );
    let views = super::columns::Rows::new(&tables["views"]);
    assert_eq!(views.string("image", 2), Some("rig/view-2.jpg"));
    let keypoints = super::columns::Rows::new(&tables["keypoints"]);
    assert_eq!(
        keypoints.float("scale", 0),
        None,
        "a zero scale is not recorded"
    );
    assert_eq!(keypoints.float("scale", 1), Some(2.5));
    let pairs = super::columns::Rows::new(&tables["pairs"]);
    let models: Vec<_> = (0..pairs.len())
        .map(|row| pairs.string("model", row))
        .collect();
    assert_eq!(
        models,
        [
            Some("essential"),
            Some("fundamental"),
            Some("homography"),
            Some("rotation"),
            None,
            None
        ]
    );
    let expected = essential(&relative_pose(0, 1));
    assert_eq!(
        pairs.double_list::<9>("matrix", 0).unwrap(),
        std::array::from_fn(|index| expected[(index / 3, index % 3)]),
        "matrices are row-major"
    );
    assert_eq!(pairs.double_list::<9>("matrix", 3), None);
    assert_eq!(pairs.double_list::<3>("translation", 1), None);
    let matches = super::columns::Rows::new(&tables["matches"]);
    let rejected =
        (0..matches.len()).filter(|&row| matches.indices("view_first").unwrap()[row] == 1);
    let rejected: Vec<_> = rejected
        .filter(|&row| matches.indices("view_second").unwrap()[row] == 3)
        .map(|row| matches.boolean("inlier", row))
        .collect();
    assert_eq!(rejected, vec![Some(false); POINT_COUNT]);
}

/// The focal-length prior of each camera model of `graph`.
fn priors(graph: &ViewGraph) -> Vec<Option<IntrinsicPrior>> {
    (0..graph.camera_models().len())
        .map(|intrinsic| graph.intrinsic_prior(IntrinsicId::new(intrinsic)))
        .collect()
}

const GUESSES: [IntrinsicPrior; 4] = [
    IntrinsicPrior::Guess,
    IntrinsicPrior::Trusted,
    IntrinsicPrior::Guess,
    IntrinsicPrior::Trusted,
];

/// `mixed_graph` with cameras, `calibrated` or not, whose focal-length priors are `priors`.
fn graph_with_priors(calibrated: bool, priors: [IntrinsicPrior; 4]) -> ViewGraph {
    let graph = mixed_graph();
    let parts = graph_pairs(&graph).into_iter().fold(
        ViewGraphParts::new(
            graph.root_seed(),
            graph.camera_models().to_vec(),
            graph.views().to_vec(),
            all_keypoints(&graph),
        )
        .with_calibrated_intrinsics(calibrated)
        .with_intrinsic_priors(priors),
        |parts, (views, matches, verified)| parts.with_pair(views, matches, verified),
    );
    ViewGraph::try_from_parts(parts).unwrap()
}

/// `mixed_graph` with uncalibrated cameras whose focal-length priors are `GUESSES`.
fn guessed_graph() -> ViewGraph {
    graph_with_priors(false, GUESSES)
}

/// Assert that the cameras of the dataset at `path` record `expected` as `intrinsics_source`.
fn assert_sources(path: &Path, expected: &[Option<&str>]) {
    let loaded = load(path);
    let cameras = super::columns::Rows::new(&loaded.tables["cameras"]);
    let sources: Vec<_> = (0..cameras.len())
        .map(|row| cameras.string("intrinsics_source", row))
        .collect();
    assert_eq!(sources, expected, "{}", path.display());
}

#[test]
fn uncalibrated_cameras_keep_their_focal_length_priors() {
    let scratch = tempfile::tempdir().unwrap();
    let (write_options, read_options) = options();
    let guesses = GUESSES;
    let graph = guessed_graph();
    let path = scratch.path().join("guesses.omvg");
    write_view_graph(&graph, &path, &write_options).unwrap();
    assert!(check(&path).is_empty());
    assert_sources(
        &path,
        &[Some("guess"), Some("metadata"), Some("guess"), None],
    );

    let read = read_view_graph(&path, &read_options).unwrap();
    assert!(!read.has_calibrated_intrinsics());
    assert_eq!(priors(&read), guesses.map(Some));
    let correspondences = read_correspondences(&path, &read_options).unwrap();
    assert!(!correspondences.calibrated_intrinsics);
    assert_eq!(correspondences.intrinsic_priors, guesses);

    // Correspondences write the same sources, and refuse priors that do not match the cameras.
    let written = scratch.path().join("correspondences.omvg");
    write_correspondences(&correspondences, &written, &write_options).unwrap();
    assert_eq!(
        read_correspondences(&written, &read_options)
            .unwrap()
            .intrinsic_priors,
        guesses
    );
    let short = correspondences.with_intrinsic_priors([IntrinsicPrior::Guess]);
    let error = write_correspondences(&short, scratch.path().join("short.omvg"), &write_options)
        .unwrap_err();
    assert!(
        matches!(&error, Error::Unsupported(message) if message.contains("intrinsic priors")),
        "{error}"
    );
}

#[test]
fn correspondences_without_priors_have_trusted_focal_lengths() {
    let scratch = tempfile::tempdir().unwrap();
    let (write_options, read_options) = options();
    let graph = mixed_graph();
    let mut correspondences =
        Correspondences::new(Vec::new(), graph.views().to_vec(), all_keypoints(&graph));
    assert!(correspondences.intrinsic_priors.is_empty());
    // The fields are public: camera models set after `new` need no priors either.
    correspondences.camera_models = graph.camera_models().to_vec();
    let path = scratch.path().join("trusted.omvg");
    write_correspondences(&correspondences, &path, &write_options).unwrap();
    assert_sources(
        &path,
        &[Some("metadata"), Some("metadata"), Some("metadata"), None],
    );
    let read = read_correspondences(&path, &read_options).unwrap();
    assert!(!read.calibrated_intrinsics);
    assert_eq!(read.intrinsic_priors, [IntrinsicPrior::Trusted; 4]);
}

#[test]
fn a_calibration_with_a_guessed_focal_length_is_refused() {
    let scratch = tempfile::tempdir().unwrap();
    let write_options = options().0;
    let refused = |error: Error| {
        assert!(
            matches!(&error, Error::Unsupported(message) if message.contains("guess")),
            "{error}"
        );
    };
    let path = scratch.path().join("graph.omvg");
    refused(
        write_view_graph(&graph_with_priors(true, GUESSES), &path, &write_options).unwrap_err(),
    );
    let correspondences = putative().with_intrinsic_priors(GUESSES);
    refused(write_correspondences(&correspondences, &path, &write_options).unwrap_err());
    assert!(!path.exists());

    // A spherical camera records no source, so its prior does not matter.
    let mut priors = [IntrinsicPrior::Trusted; 4];
    priors[3] = IntrinsicPrior::Guess;
    write_view_graph(&graph_with_priors(true, priors), &path, &write_options).unwrap();
    assert!(
        read_view_graph(&path, &options().1)
            .unwrap()
            .has_calibrated_intrinsics()
    );
}

/// Two views of one spherical camera, without pairs, whose intrinsics are `calibrated` or not.
fn spherical_graph(calibrated: bool) -> ViewGraph {
    let views = (0..2)
        .map(|view| {
            ViewRecord::new(
                ViewId::new(view),
                image(view, 640, 320),
                IntrinsicId::new(0),
                PoseId::new(view),
            )
        })
        .collect();
    let camera = Camera::Spherical(SphericalCamera::try_new(640).unwrap());
    let keypoints = (0..2).map(|view| keypoints(view, POINT_COUNT)).collect();
    let parts = ViewGraphParts::new(11, vec![camera], views, keypoints)
        .with_calibrated_intrinsics(calibrated);
    ViewGraph::try_from_parts(parts).unwrap()
}

#[test]
fn spherical_cameras_alone_read_as_calibrated() {
    let scratch = tempfile::tempdir().unwrap();
    let (write_options, read_options) = options();
    let calibrated = |path: &Path| {
        let graph = read_view_graph(path, &read_options).unwrap();
        let correspondences = read_correspondences(path, &read_options).unwrap();
        assert_eq!(
            graph.has_calibrated_intrinsics(),
            correspondences.calibrated_intrinsics
        );
        graph.has_calibrated_intrinsics()
    };
    // A spherical camera has nothing to estimate and records no source, so a dataset of
    // spherical cameras alone is calibrated, whatever it was written from.
    for written in [true, false] {
        let path = scratch.path().join(format!("spherical-{written}.omvg"));
        write_view_graph(&spherical_graph(written), &path, &write_options).unwrap();
        assert_sources(&path, &[None]);
        assert!(calibrated(&path), "written calibrated: {written}");
    }
    // So is a 0.1-draft one, whatever calibrated says.
    let new = scratch.path().join("spherical-true.omvg");
    for flag in [Some(true), Some(false), None] {
        let old = scratch.path().join(format!("spherical-{flag:?}-0.1.omvg"));
        as_0_1_draft(&new, &old, flag, false);
        assert!(calibrated(&old), "{flag:?}");
    }
}

#[test]
fn reloaded_graph_reproduces_the_engine_reconstruction() {
    let scratch = tempfile::tempdir().unwrap();
    let (write_options, read_options) = options();
    let graph = engine_graph();
    let path = scratch.path().join("graph.omvg");
    write_view_graph(&graph, &path, &write_options).unwrap();
    let read = read_view_graph(&path, &read_options.with_root_seed(graph.root_seed())).unwrap();

    let engine = "incremental";
    let original = reconstruct(&graph, engine);
    assert_eq!(original.registered_view_count(), ENGINE_VIEWS, "{engine}");
    let written = |reconstruction: &Reconstruction, name: &str| {
        let path = scratch.path().join(format!("{engine}-{name}.omvg"));
        write_reconstruction(reconstruction, &path, &write_options).unwrap();
        assert!(check(&path).is_empty(), "{engine}");
        path
    };
    let original_path = written(&original, "original");
    let reloaded_path = written(&reconstruct(&read, engine), "reloaded");
    assert_eq!(
        fs::read(original_path.join("manifest.json")).unwrap(),
        fs::read(reloaded_path.join("manifest.json")).unwrap(),
        "{engine}: the reloaded graph reconstructs the same scene bit for bit"
    );
}

/// The hash of each table of the dataset at `path`, by table name.
fn table_hashes(path: &Path) -> BTreeMap<String, String> {
    let manifest = load(path).manifest.unwrap();
    manifest
        .tables
        .into_iter()
        .map(|table| (table.name, format!("{:?}", table.hash)))
        .collect()
}

/// A point and its observed `(view, pixel)` measurements.
type ScenePoint = (Point3<f64>, Vec<(ViewId, Point2<f64>)>);

/// Per active landmark: its position and its observed `(view, pixel)` measurements.
fn scene(reconstruction: &Reconstruction) -> Vec<ScenePoint> {
    let mut points: Vec<_> = reconstruction
        .landmarks()
        .iter_active()
        .map(|landmark| (landmark.point, Vec::new()))
        .collect();
    let rows: BTreeMap<_, _> = reconstruction
        .landmarks()
        .iter_active()
        .enumerate()
        .map(|(row, landmark)| (landmark.id, row))
        .collect();
    for observation in reconstruction.observations() {
        points[rows[&observation.landmark]]
            .1
            .push((observation.view, observation.pixel));
    }
    points
}

#[test]
fn reconstruction_round_trips_both_engine_scenes() {
    let scratch = tempfile::tempdir().unwrap();
    let (write_options, read_options) = options();
    let graph = engine_graph();
    for (name, engine) in [
        ("incremental", SfmEngine::Incremental),
        ("global", SfmEngine::Global),
    ] {
        let original = reconstruct(&graph, name);
        let path = scratch.path().join(format!("{name}.omvg"));
        write_reconstruction(&original, &path, &write_options).unwrap();
        let read_options = read_options
            .clone()
            .with_root_seed(original.root_seed())
            .with_engine(engine);
        let read = read_reconstruction(&path, &read_options)
            .unwrap()
            .reconstruction;

        assert_eq!(read.engine(), original.engine(), "{name}");
        assert_eq!(read.root_seed(), original.root_seed(), "{name}");
        assert_eq!(
            read.has_calibrated_intrinsics(),
            original.has_calibrated_intrinsics(),
            "{name}"
        );
        assert_eq!(read.views(), original.views(), "{name}");
        assert_eq!(read.camera_models(), original.camera_models(), "{name}");
        let poses = |reconstruction: &Reconstruction| {
            reconstruction
                .registered_views()
                .map(|(view, record)| (view, record.pose.clone()))
                .collect::<Vec<_>>()
        };
        assert_eq!(poses(&read), poses(&original), "{name}");
        assert_eq!(scene(&read), scene(&original), "{name}");
        // The recomputed error is the `error_px` the writer derived from the same observations.
        let loaded = load(&path);
        let points = super::columns::Rows::new(&loaded.tables["points"]);
        for (row, landmark) in original.landmarks().iter_active().enumerate() {
            let stored = points.double("error_px", row).unwrap();
            assert!((stored - landmark.reprojection_error.value()).abs() <= 1e-9);
        }
        for (row, landmark) in read.landmarks().iter_active().enumerate() {
            let stored = points.double("error_px", row).unwrap();
            let error = landmark.reprojection_error.value();
            assert!(
                (error - stored).abs() <= 1e-12 * stored.max(1.0),
                "{name}: {error} vs {stored}"
            );
        }

        // Only the feature indices are renumbered: every other table is reproduced bit for bit,
        // and a second round trip is the identity.
        let again = scratch.path().join(format!("{name}-again.omvg"));
        write_reconstruction(&read, &again, &write_options).unwrap();
        let mut first = table_hashes(&path);
        let mut second = table_hashes(&again);
        first.remove("observations");
        let renumbered = second.remove("observations");
        assert_eq!(first, second, "{name}");
        let third = scratch.path().join(format!("{name}-third.omvg"));
        let reread = read_reconstruction(&again, &read_options)
            .unwrap()
            .reconstruction;
        write_reconstruction(&reread, &third, &write_options).unwrap();
        assert_eq!(
            table_hashes(&third).remove("observations"),
            renumbered,
            "{name}"
        );
    }
}

#[test]
fn reconstruction_reads_the_conformance_vector_once_uniformly_calibrated() {
    let Some(vector) = testdata("reconstruction") else {
        return;
    };
    // The vector mixes calibrated and uncalibrated cameras, which the SfM types cannot hold.
    let error = read_reconstruction(&vector, &ReadOptions::new()).unwrap_err();
    assert!(
        matches!(&error, Error::Unsupported(message) if message.contains("calibrated")),
        "{error}"
    );

    // With no camera `calibration` it reads: a shared pose, an unregistered view, null
    // features, a non-ASCII path, and the guessed focal length of camera 2.
    let mut tables = load(&vector).tables;
    let rows = {
        let cameras = super::columns::Rows::new(&tables["cameras"]);
        cameras
            .indices("id")
            .unwrap()
            .into_iter()
            .enumerate()
            .map(|(row, id)| {
                let size = |column| cameras.int(column, row).unwrap() as i32;
                let camera = super::cameras::camera_from_row(&cameras, row).unwrap();
                let source = cameras
                    .string("intrinsics_source", row)
                    .and_then(IntrinsicsSource::parse)
                    .filter(|source| *source != IntrinsicsSource::Calibration)
                    .unwrap_or(IntrinsicsSource::Metadata);
                let row = CameraRow::new(&camera, size("width"), size("height"), source).unwrap();
                (id as i64, row)
            })
            .collect::<Vec<_>>()
    };
    tables.insert("cameras".to_owned(), cameras_table(&rows).unwrap());
    let scratch = tempfile::tempdir().unwrap();
    let path = scratch.path().join("uncalibrated.omvg");
    let fields = ManifestFields {
        profiles: vec!["reconstruction".to_owned()],
        length_unit: LengthUnit::Meter,
        generator: None,
        extensions_used: Vec::new(),
    };
    crate::format::write::write(&path, tables.clone(), &fields).unwrap();

    let stored = read_reconstruction(&path, &ReadOptions::new()).unwrap();
    assert_eq!(stored.length_unit, LengthUnit::Meter);
    let read = &stored.reconstruction;
    assert_eq!(read.view_count(), tables["views"].rows);
    assert_eq!(read.registered_view_count(), tables["views"].rows - 1);
    assert_eq!(read.point_count(), tables["points"].rows);
    assert_eq!(read.observations().count(), tables["observations"].rows);
    assert_eq!(read.engine(), SfmEngine::default());
    assert!(!read.has_calibrated_intrinsics());
    let read_priors: Vec<_> = (0..read.camera_models().len())
        .map(|intrinsic| read.intrinsic_prior(IntrinsicId::new(intrinsic)))
        .collect();
    assert_eq!(
        read_priors,
        [
            IntrinsicPrior::Trusted,
            IntrinsicPrior::Trusted,
            IntrinsicPrior::Guess,
            IntrinsicPrior::Trusted
        ]
        .map(Some)
    );

    // A Reconstruction holds no unit: the unit read back is kept only when passed on, and the
    // coordinates are written unchanged either way.
    let kept = scratch.path().join("kept.omvg");
    let relabel = WriteOptions::new().with_length_unit(stored.length_unit);
    write_reconstruction(read, &kept, &relabel).unwrap();
    assert_eq!(
        read_reconstruction(&kept, &ReadOptions::new())
            .unwrap()
            .length_unit,
        LengthUnit::Meter
    );
    let unlabeled = scratch.path().join("unlabeled.omvg");
    write_reconstruction(read, &unlabeled, &WriteOptions::new()).unwrap();
    assert_eq!(
        read_reconstruction(&unlabeled, &ReadOptions::new())
            .unwrap()
            .length_unit,
        LengthUnit::Unknown
    );
    assert_eq!(table_hashes(&kept), table_hashes(&unlabeled));
}

#[test]
fn ground_truth_reads_the_benchmark_poses() {
    let Some(vector) = testdata("full") else {
        return;
    };
    let truth = read_ground_truth(&vector).unwrap();
    let loaded = load(&vector);
    assert_eq!(truth.views.len(), loaded.tables["gt_poses"].rows);
    assert_eq!(loaded.manifest.unwrap().length_unit, truth.length_unit);
    for view in &truth.views {
        let rotation = view.pose.rotation_matrix();
        assert!((rotation.transpose() * rotation - Matrix3::identity()).norm() <= 1e-8);
    }
}

#[test]
fn a_calibration_covers_every_non_spherical_camera_or_none() {
    let scratch = tempfile::tempdir().unwrap();
    let graph = mixed_graph();
    let path = scratch.path().join("graph.omvg");
    write_view_graph(&graph, &path, &WriteOptions::new()).unwrap();
    let mut tables = load(&path).tables;
    // The fourth camera is spherical, which records no source and takes no part.
    let cases = [
        (
            [
                Some("calibration"),
                Some("calibration"),
                Some("calibration"),
                None,
            ],
            Some(true),
        ),
        ([Some("metadata"), Some("guess"), None, None], Some(false)),
        ([Some("calibration"), Some("metadata"), None, None], None),
        ([Some("calibration"), None, Some("calibration"), None], None),
    ];
    for (case, (sources, calibrated)) in cases.into_iter().enumerate() {
        let rows = graph
            .camera_models()
            .iter()
            .zip(graph.views())
            .zip(sources)
            .map(|((camera, view), source)| {
                let size = (view.meta.width as i32, view.meta.height as i32);
                let mut row =
                    CameraRow::new(camera, size.0, size.1, IntrinsicsSource::Metadata).unwrap();
                row.intrinsics_source = source;
                (view.intrinsic_id.index() as i64, row)
            })
            .collect::<Vec<_>>();
        tables.insert("cameras".to_owned(), cameras_table(&rows).unwrap());
        let mixed = scratch.path().join(format!("mixed-{case}.omvg"));
        let fields = ManifestFields {
            profiles: vec!["dataset".to_owned()],
            length_unit: LengthUnit::Unknown,
            generator: None,
            extensions_used: Vec::new(),
        };
        crate::format::write::write(&mixed, tables.clone(), &fields).unwrap();
        match (read_view_graph(&mixed, &ReadOptions::new()), calibrated) {
            (Ok(read), Some(calibrated)) => {
                assert_eq!(read.has_calibrated_intrinsics(), calibrated, "{sources:?}");
            }
            (Err(error), None) => assert!(
                matches!(&error, Error::Unsupported(message) if message.contains("calibrated")),
                "{error}"
            ),
            (read, _) => panic!("{sources:?}: {:?}", read.map(|_| ())),
        }
    }
}

/// `table` with only the rows `keep` selects.
fn keep_rows(table: &Table, keep: impl Fn(usize) -> bool) -> Table {
    let rows = arrow_array::UInt32Array::from_iter_values(
        (0..table.rows)
            .filter(|&row| keep(row))
            .map(|row| row as u32),
    );
    let columns = table
        .columns
        .iter()
        .map(|column| {
            let taken = arrow_select::take::take(column.values.array(), &rows, None).unwrap();
            Column {
                values: Values::from_array(&taken, column.ltype).unwrap(),
                ..column.clone()
            }
        })
        .collect();
    Table {
        rows: rows.len(),
        columns,
        ..table.clone()
    }
}

/// `table` with its `inlier` flags null on the rows `null` selects.
fn null_inliers(table: &Table, null: impl Fn(usize) -> bool) -> Table {
    let Some(Values::Boolean(flags)) = table.values("inlier") else {
        panic!("matches has no inlier column");
    };
    let flags: arrow_array::BooleanArray = (0..table.rows)
        .map(|row| (!null(row) && flags.is_valid(row)).then(|| flags.value(row)))
        .collect();
    let mut table = table.clone();
    for column in &mut table.columns {
        if column.name == "inlier" {
            column.values = Values::Boolean(flags.clone());
        }
    }
    table
}

/// How the reader decides from `pairs.model` and the `matches.inlier` flags whether a pair is
/// verified, rejected, or an error. Each case edits the `pairs` and `matches` tables of
/// `mixed_graph`, in which every pair has a `pairs` row.
#[test]
fn the_pairs_and_inlier_flags_decide_which_pairs_are_verified() {
    let scratch = tempfile::tempdir().unwrap();
    let graph = mixed_graph();
    let path = scratch.path().join("graph.omvg");
    write_view_graph(&graph, &path, &WriteOptions::new()).unwrap();
    let tables = load(&path).tables;
    let of_pair = |table: &Table, (first, second): (i64, i64)| {
        let (firsts, seconds) = (table.ints("view_first"), table.ints("view_second"));
        move |row: usize| (firsts[row], seconds[row]) == (first, second)
    };
    let without_pairs_row = |pair| {
        let pairs = &tables["pairs"];
        let in_pair = of_pair(pairs, pair);
        let kept = keep_rows(pairs, |row| !in_pair(row));
        assert_eq!(kept.rows, pairs.rows - 1);
        ("pairs", kept)
    };
    // The verified state that pair (first, second) reads back with: `Ok(None)` when rejected,
    // `Ok(Some(inlier count))` when verified, or an error naming the reason.
    type Outcome = std::result::Result<Option<usize>, &'static str>;
    // The case, the edited table by name, the pair, and how it reads back.
    type Case = (&'static str, (&'static str, Table), (i64, i64), Outcome);
    let essential = (0, 1);
    let cases: [Case; 4] = [
        (
            "a model with null inlier flags",
            ("matches", {
                let in_pair = of_pair(&tables["matches"], essential);
                null_inliers(&tables["matches"], in_pair)
            }),
            essential,
            Err("has a model but no inlier flags"),
        ),
        (
            "inlier flags but no pairs row, so no model",
            without_pairs_row((0, 2)),
            (0, 2),
            Err("has inliers but no model"),
        ),
        (
            "every flag false and no pairs row",
            without_pairs_row((1, 3)),
            (1, 3),
            Ok(None),
        ),
        (
            "a model and no matches",
            ("matches", {
                let in_pair = of_pair(&tables["matches"], essential);
                let kept = keep_rows(&tables["matches"], |row| !in_pair(row));
                assert_eq!(kept.rows, tables["matches"].rows - POINT_COUNT);
                kept
            }),
            essential,
            Ok(Some(0)),
        ),
    ];
    let fields = ManifestFields {
        profiles: vec!["dataset".to_owned()],
        length_unit: LengthUnit::Unknown,
        generator: None,
        extensions_used: Vec::new(),
    };
    for (index, (case, (name, table), (first, second), expected)) in cases.into_iter().enumerate() {
        let mut edited = tables.clone();
        edited.insert(name.to_owned(), table);
        let path = scratch.path().join(format!("case-{index}.omvg"));
        crate::format::write::write(&path, edited, &fields).unwrap();
        let views = pair(first as usize, second as usize);
        let read = read_view_graph(&path, &ReadOptions::new()).map(|read| {
            let pair = read.pairs().find(|pair| pair.views() == views).unwrap();
            pair.verified().map(|(_, inliers)| inliers.len())
        });
        match (read, expected) {
            (Ok(verified), Ok(expected)) => assert_eq!(verified, expected, "{case}"),
            (Err(Error::Unsupported(message)), Err(reason)) => {
                assert!(message.contains(reason), "{case}: {message}");
            }
            (read, _) => panic!("{case}: read {read:?}"),
        }
    }
}

#[test]
fn images_outside_the_image_root_are_unsupported() {
    let scratch = tempfile::tempdir().unwrap();
    let options = WriteOptions::new().with_image_root("/elsewhere");
    let error =
        write_view_graph(&mixed_graph(), scratch.path().join("g.omvg"), &options).unwrap_err();
    assert!(
        matches!(&error, Error::Unsupported(message) if message.contains("image root")),
        "{error}"
    );
}

#[test]
fn without_an_image_root_the_image_is_its_name() {
    let scratch = tempfile::tempdir().unwrap();
    let path = scratch.path().join("names.omvg");
    write_view_graph(&mixed_graph(), &path, &WriteOptions::new()).unwrap();
    let read = read_view_graph(&path, &ReadOptions::new()).unwrap();
    assert_eq!(
        read.views()[1].meta.file_path(),
        Some(path.join("rig/view-1.jpg").as_path())
    );
}

#[test]
fn images_read_back_named_by_their_dataset_path() {
    let scratch = tempfile::tempdir().unwrap();
    let (write_options, read_options) = options();
    let mut written = putative();
    for (view, folder) in written.views.iter_mut().zip(["a", "b"]) {
        let file = Path::new(IMAGE_ROOT).join(folder).join("frame.jpg");
        view.meta = ImageMeta::path(file, view.meta.width, view.meta.height);
    }
    assert_eq!(written.views[0].meta.name, written.views[1].meta.name);
    let path = scratch.path().join("folders.omvg");
    write_correspondences(&written, &path, &write_options).unwrap();
    let read = read_correspondences(&path, &read_options).unwrap();
    assert_eq!(read.views[0].meta.name, "a/frame.jpg");
    assert_eq!(read.views[1].meta.name, "b/frame.jpg");
    assert_eq!(
        read.views[0].meta.file_path(),
        written.views[0].meta.file_path()
    );

    // Without an image root the name is the image, so the two files stay apart.
    let again = scratch.path().join("again.omvg");
    write_correspondences(&read, &again, &WriteOptions::new()).unwrap();
    assert_eq!(read_correspondences(&again, &read_options).unwrap(), read);
}

#[cfg(unix)]
#[test]
fn an_image_must_resolve_inside_the_image_root() {
    let scratch = tempfile::tempdir().unwrap();
    let path = scratch.path().join("names.omvg");
    write_view_graph(&mixed_graph(), &path, &WriteOptions::new()).unwrap();
    let images = scratch.path().join("images");
    fs::create_dir_all(images.join("rig")).unwrap();
    let read_options = ReadOptions::new().with_image_root(&images);

    // Missing images and files inside the root read.
    read_view_graph(&path, &read_options).unwrap();
    fs::write(images.join("rig/view-0.jpg"), b"inside").unwrap();
    std::os::unix::fs::symlink(images.join("rig/view-0.jpg"), images.join("rig/view-2.jpg"))
        .unwrap();
    read_view_graph(&path, &read_options).unwrap();

    // A symbolic link out of the root does not.
    let outside = scratch.path().join("secret.jpg");
    fs::write(&outside, b"outside").unwrap();
    std::os::unix::fs::symlink(&outside, images.join("rig/view-1.jpg")).unwrap();
    let error = read_view_graph(&path, &read_options).unwrap_err();
    assert!(
        matches!(&error, Error::Invalid(violations)
            if violations.iter().map(Violation::rule).eq([Rule::ViewsImagePath])),
        "{error}"
    );
}

/// The views of `mixed_graph` with putative matches on three pairs, and the priors a read gives;
/// the last keypoint of view 0 records neither a scale nor an orientation.
fn putative() -> Correspondences {
    let graph = mixed_graph();
    let mut keypoints = all_keypoints(&graph);
    keypoints[0].push(Keypoint::try_new(12.5, 7.25, 0.0, 0.0).unwrap());
    let mut extra = matches(POINT_COUNT);
    extra
        .push(FeatureMatch::try_new(FeatureId::new(POINT_COUNT), FeatureId::new(0), None).unwrap());
    Correspondences::new(
        graph.camera_models().to_vec(),
        graph.views().to_vec(),
        keypoints,
    )
    .with_calibrated_intrinsics(true)
    .with_intrinsic_priors([IntrinsicPrior::Trusted; 4])
    .with_pair(pair(0, 1), extra)
    .with_pair(pair(0, 3), matches(POINT_COUNT))
    .with_pair(pair(2, 3), matches(5))
}

fn with_ground_truth(correspondences: Correspondences) -> Correspondences {
    (0..3).fold(correspondences, |correspondences, view| {
        let (rotation, center) = view_pose(view);
        let pose = WorldToCameraPose::from_rotation_center(rotation, Point3::from(center)).unwrap();
        correspondences.with_ground_truth(ViewId::new(view), pose)
    })
}

#[test]
fn correspondences_round_trip_with_null_inlier_flags_and_ground_truth() {
    let scratch = tempfile::tempdir().unwrap();
    let (write_options, read_options) = options();
    let written = with_ground_truth(putative());
    let path = scratch.path().join("putative.omvg");
    write_correspondences(&written, &path, &write_options).unwrap();
    assert!(check(&path).is_empty());

    let loaded = load(&path);
    assert_eq!(loaded.manifest.unwrap().profiles, ["benchmark", "dataset"]);
    assert!(!loaded.tables.contains_key("pairs"));
    let matches = super::columns::Rows::new(&loaded.tables["matches"]);
    assert!((0..matches.len()).all(|row| matches.boolean("inlier", row).is_none()));
    let keypoints = super::columns::Rows::new(&loaded.tables["keypoints"]);
    let last = POINT_COUNT;
    assert_eq!(keypoints.float("scale", last), None);
    assert_eq!(keypoints.float("orientation", last), None);
    assert_eq!(
        keypoints.float("orientation", 0),
        Some(-1.0),
        "an orientation without a scale is recorded"
    );

    assert_eq!(read_correspondences(&path, &read_options).unwrap(), written);
    assert_eq!(read_ground_truth(&path).unwrap().views.len(), 3);
}

#[test]
fn correspondences_keep_their_length_unit_unless_relabeled() {
    let scratch = tempfile::tempdir().unwrap();
    let (write_options, read_options) = options();
    let metric = with_ground_truth(putative()).with_length_unit(LengthUnit::Meter);
    let path = scratch.path().join("metric.omvg");
    write_correspondences(&metric, &path, &write_options).unwrap();
    assert_eq!(load(&path).manifest.unwrap().length_unit, LengthUnit::Meter);
    assert_eq!(read_correspondences(&path, &read_options).unwrap(), metric);
    assert_eq!(
        read_ground_truth(&path).unwrap().length_unit,
        LengthUnit::Meter
    );

    // A relabel changes the label only: the poses are not rescaled.
    let relabeled = scratch.path().join("relabeled.omvg");
    let relabel = write_options.clone().with_length_unit(LengthUnit::Unknown);
    write_correspondences(&metric, &relabeled, &relabel).unwrap();
    let read = read_correspondences(&relabeled, &read_options).unwrap();
    assert_eq!(read.length_unit, LengthUnit::Unknown);
    assert_eq!(read.ground_truth, metric.ground_truth);
}

#[test]
fn correspondences_without_ground_truth_are_a_plain_dataset() {
    let scratch = tempfile::tempdir().unwrap();
    let (write_options, read_options) = options();
    let path = scratch.path().join("putative.omvg");
    write_correspondences(&putative(), &path, &write_options).unwrap();
    assert_eq!(load(&path).manifest.unwrap().profiles, ["dataset"]);
    let read = read_correspondences(&path, &read_options).unwrap();
    assert!(read.ground_truth.is_empty());
    assert_eq!(read, putative());

    // A ViewGraph holds verified pairs only.
    let error = read_view_graph(&path, &read_options).unwrap_err();
    assert!(
        matches!(&error, Error::Unsupported(message) if message.contains("unverified")),
        "{error}"
    );
}

#[test]
fn a_verified_dataset_reads_as_its_putative_matches() {
    let scratch = tempfile::tempdir().unwrap();
    let (write_options, read_options) = options();
    let graph = mixed_graph();
    let path = scratch.path().join("mixed.omvg");
    write_view_graph(&graph, &path, &write_options).unwrap();
    let read = read_correspondences(&path, &read_options).unwrap();
    assert_eq!(read.views, graph.views());
    assert_eq!(read.keypoints, all_keypoints(&graph));
    // Inlier flags, models, and the pair without matches are dropped.
    let expected: Vec<_> = graph
        .pairs()
        .filter(|pair| !pair.matches().is_empty())
        .map(|pair| (pair.views(), pair.matches().to_vec()))
        .collect();
    assert_eq!(read.pairs, expected);
}

#[test]
fn correspondences_need_one_keypoint_list_per_view() {
    let scratch = tempfile::tempdir().unwrap();
    let mut correspondences = putative();
    correspondences.keypoints.pop();
    let error = write_correspondences(
        &correspondences,
        scratch.path().join("short.omvg"),
        &options().0,
    )
    .unwrap_err();
    assert!(
        matches!(&error, Error::Unsupported(message) if message.contains("keypoint lists")),
        "{error}"
    );
}

#[test]
fn typed_readers_require_their_profile_and_valid_tables() {
    let Some(root) = crate::format::conformance::testdata() else {
        return;
    };
    type Reader = fn(&Path) -> crate::Result<()>;
    let cases: [(Reader, &str, Option<&str>); 4] = [
        (
            |path| read_reconstruction(path, &ReadOptions::new()).map(|_| ()),
            "valid/empty",
            Some("reconstruction"),
        ),
        (
            |path| read_ground_truth(path).map(|_| ()),
            "valid/reconstruction",
            Some("benchmark"),
        ),
        (
            |path| read_view_graph(path, &ReadOptions::new()).map(|_| ()),
            "valid/reconstruction",
            Some("dataset"),
        ),
        (
            |path| read_view_graph(path, &ReadOptions::new()).map(|_| ()),
            "invalid/camera_model",
            None,
        ),
    ];
    for (read, vector, profile) in cases {
        let error = read(&root.join(vector)).unwrap_err();
        match profile {
            Some(profile) => assert!(
                matches!(&error, Error::Unsupported(message) if message.contains(profile)),
                "{vector}: {error}"
            ),
            None => assert!(
                matches!(&error, Error::Invalid(violations) if !violations.is_empty()),
                "{vector}: {error}"
            ),
        }
    }
}

mod shared_pose_probes;

mod projection;

/// Rewrite the dataset at `path`, which this crate wrote, as the `0.1-draft` dataset at `old`:
/// every camera records `calibrated` as `flag`, and its `intrinsics_source` only when
/// `keep_sources`, as an extra column of that version.
fn as_0_1_draft(path: &Path, old: &Path, flag: Option<bool>, keep_sources: bool) {
    let loaded = load(path);
    let manifest = loaded.manifest.unwrap();
    let mut tables = loaded.tables;
    let cameras = tables.get_mut("cameras").unwrap();
    let rows = cameras.rows;
    for column in &mut cameras.columns {
        if column.name == "intrinsics_source" && !keep_sources {
            // An all-null column is not written.
            column.values = Values::nulls(column.ltype, rows).unwrap();
        }
    }
    cameras.columns.push(Column {
        name: "calibrated".to_owned(),
        ltype: crate::format::schema::LType::BOOLEAN,
        spec: None,
        values: Values::Boolean(arrow_array::BooleanArray::from(vec![flag; rows])),
    });
    let fields = ManifestFields {
        profiles: manifest.profiles,
        length_unit: manifest.length_unit,
        generator: Some("openmvg-io 0.1.0".to_owned()),
        extensions_used: Vec::new(),
    };
    // Both versions encode and hash tables alike (§7.3), so a dataset written with `calibrated`
    // as an extra column becomes 0.1-draft once its manifest says so, with the content hash
    // that the version gives.
    let written = crate::format::write::write(old, tables, &fields).unwrap();
    let hex = |digest: [u8; 32]| -> String { digest.iter().map(|b| format!("{b:02x}")).collect() };
    let stale = hex(written.content_hash);
    let draft = crate::format::manifest::Manifest {
        version: Version::Draft01,
        ..written
    };
    let text = fs::read_to_string(old.join("manifest.json"))
        .unwrap()
        .replacen("\"omvg\": \"0.2\"", "\"omvg\": \"0.1-draft\"", 1)
        .replacen(&stale, &hex(draft.recomputed_content_hash()), 1);
    fs::write(old.join("manifest.json"), text).unwrap();
    assert!(check(old).is_empty());
    assert_eq!(load(old).manifest.unwrap().version, Version::Draft01);
}

/// Write `read` from `old` and from `new` to `name-old` and `name-new` with `write`; the two
/// datasets must be the same, manifest hashes included.
fn assert_reads_alike<T>(
    scratch: &Path,
    name: &str,
    (old, new): (&Path, &Path),
    read: impl Fn(&Path) -> T,
    write: impl Fn(&T, &Path),
) {
    let [from_old, from_new] = ["old", "new"].map(|from| scratch.join(format!("{name}-{from}")));
    write(&read(old), &from_old);
    write(&read(new), &from_new);
    assert_eq!(
        fs::read(from_old.join("manifest.json")).unwrap(),
        fs::read(from_new.join("manifest.json")).unwrap(),
        "{name}"
    );
}

#[test]
fn a_0_1_draft_view_graph_reads_as_calibrated_or_with_trusted_focal_lengths() {
    let scratch = tempfile::tempdir().unwrap();
    let (write_options, read_options) = options();
    let read_graph = |path: &Path| read_view_graph(path, &read_options).unwrap();
    let write_graph = |graph: &ViewGraph, path: &Path| {
        write_view_graph(graph, path, &write_options).unwrap();
    };

    // calibrated = true on every camera, the spherical one included, reads as calibrated.
    let graph = mixed_graph();
    assert!(graph.has_calibrated_intrinsics());
    let new = scratch.path().join("calibrated.omvg");
    write_view_graph(&graph, &new, &write_options).unwrap();
    let old = scratch.path().join("calibrated-0.1.omvg");
    // Its extra column intrinsics_source is replaced by the upgrade of calibrated.
    as_0_1_draft(&new, &old, Some(true), true);
    let read = read_graph(&old);
    assert!(read.has_calibrated_intrinsics());
    assert_eq!(read.views(), graph.views());
    assert_eq!(read.camera_models(), graph.camera_models());
    assert_eq!(all_keypoints(&read), all_keypoints(&graph));
    assert_eq!(graph_pairs(&read), graph_pairs(&graph));
    assert_reads_alike(
        scratch.path(),
        "calibrated",
        (&old, &new),
        read_graph,
        write_graph,
    );

    // false or null reads as uncalibrated with trusted focal lengths: 0.1-draft could not record
    // a guess, so the guesses of the graph it was made from are lost, even those an extra column
    // intrinsics_source still holds, since 0.1-draft gives that column no meaning.
    let guessed = scratch.path().join("guessed.omvg");
    write_view_graph(&guessed_graph(), &guessed, &write_options).unwrap();
    for flag in [Some(false), None] {
        let old = scratch.path().join(format!("{flag:?}-0.1.omvg"));
        as_0_1_draft(&guessed, &old, flag, true);
        let read = read_graph(&old);
        assert!(!read.has_calibrated_intrinsics(), "{flag:?}");
        assert_eq!(
            priors(&read),
            [Some(IntrinsicPrior::Trusted); 4],
            "{flag:?}"
        );
        let correspondences = read_correspondences(&old, &read_options).unwrap();
        assert!(!correspondences.calibrated_intrinsics, "{flag:?}");
        assert_eq!(
            correspondences.intrinsic_priors,
            [IntrinsicPrior::Trusted; 4],
            "{flag:?}"
        );
    }
}

#[test]
fn a_0_1_draft_reconstruction_reads_as_its_0_2_dataset() {
    let scratch = tempfile::tempdir().unwrap();
    let (write_options, read_options) = options();
    let original = reconstruct(&engine_graph(), "incremental");
    let new = scratch.path().join("reconstruction.omvg");
    write_reconstruction(&original, &new, &write_options).unwrap();
    let old = scratch.path().join("reconstruction-0.1.omvg");
    as_0_1_draft(
        &new,
        &old,
        Some(original.has_calibrated_intrinsics()),
        false,
    );

    let read_options = read_options
        .with_root_seed(original.root_seed())
        .with_engine(SfmEngine::Incremental);
    let read_scene = |path: &Path| {
        read_reconstruction(path, &read_options)
            .unwrap()
            .reconstruction
    };
    let read = read_scene(&old);
    assert_eq!(
        read.has_calibrated_intrinsics(),
        original.has_calibrated_intrinsics()
    );
    assert_eq!(read.camera_models(), original.camera_models());
    assert_eq!(scene(&read), scene(&original));
    assert_reads_alike(
        scratch.path(),
        "reconstruction",
        (&old, &new),
        read_scene,
        |reconstruction, path| {
            write_reconstruction(reconstruction, path, &write_options).unwrap();
        },
    );
}

#[test]
fn a_0_1_draft_benchmark_reads_its_correspondences_and_ground_truth() {
    let scratch = tempfile::tempdir().unwrap();
    let (write_options, read_options) = options();
    let written = with_ground_truth(putative());
    let new = scratch.path().join("benchmark.omvg");
    write_correspondences(&written, &new, &write_options).unwrap();
    let old = scratch.path().join("benchmark-0.1.omvg");
    as_0_1_draft(&new, &old, Some(true), false);

    assert_eq!(read_correspondences(&old, &read_options).unwrap(), written);
    assert_eq!(
        read_ground_truth(&old).unwrap(),
        read_ground_truth(&new).unwrap()
    );
    assert_eq!(read_ground_truth(&old).unwrap().views.len(), 3);
}
