// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `openmvg-sfm`: reconstructs a folder of images with the stable SfM facade.
//!
//! ```text
//! image folder ──► EXIF grouping, K.txt, or --project ──► Dataset
//!                                                            │ Frontend (SIFT or ALP, HNSW)
//!                                                            ▼
//!                                                        ViewGraph
//!                                                            │ Incremental or Global
//!                                                            ▼
//!              reconstruction.ply, reconstruction.omvg ◄── Reconstruction + RunReport
//! ```
//!
//! The front end runs exactly once. Global SfM returns only a reconstruction whose rotations and
//! translations pass its consistency checks; when there is none, the command writes its reports
//! and fails. With `--matches-only`, the command stops after the front end and writes the
//! ViewGraph as `matches.omvg`: keypoints, every putative match, and the verification result.

#![forbid(unsafe_code)]
#![deny(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use clap::{Parser, ValueEnum};
use openmvg_core::camera::CameraModelType;
use openmvg_io::WriteOptions;
use openmvg_sfm::config::{GlobalSfmConfig, IncrementalSfmConfig};
use openmvg_sfm::image::{
    ImageDatasetConfig, ImageIntrinsicPolicy, ImageIntrinsicReport, ImageProject,
    discover_dataset_images, find_calibration_file, image_size, load_pinhole_intrinsics_matrix,
    prepare_image_paths, prepare_image_project,
};
use openmvg_sfm::progress::{ConsoleProgress, SfmProgressSink};
use openmvg_sfm::reports::{FinalRoute, FrontendReport, RunReport};
use openmvg_sfm::{
    Camera, Dataset, DetectorDensity, ExtractionMethod, Frontend, Global, Incremental,
    MatchingMethod, Reconstruction, ViewGraph,
};
use serde::Serialize;

type DynResult<T> = Result<T, Box<dyn std::error::Error>>;

/// Layout version of `sfm_report.json` and `matches_report.json`.
const REPORT_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Parser)]
#[command(
    name = "openmvg-sfm",
    version,
    about = "Reconstruct a folder of images with Incremental or Global SfM"
)]
struct Cli {
    /// Image directory, or a dataset root containing images/. Without --project, an image that
    /// cannot be read or decoded, such as an empty, truncated or corrupt file, is skipped with a
    /// warning.
    images: PathBuf,

    /// Reconstruction strategy. Global returns only a reconstruction that passes its rotation
    /// and translation consistency checks.
    #[arg(long, value_enum, default_value_t = Engine::Incremental)]
    engine: Engine,

    /// Output directory (default: `images/sfm_output`, which must not be a symbolic link).
    #[arg(long)]
    output: Option<PathBuf>,

    /// Explicit K.txt path. By default it is discovered beside the images; EXIF grouping is used
    /// when no calibration file exists.
    #[arg(long)]
    intrinsics: Option<PathBuf>,

    /// Keypoint detector. Both emit RootSIFT descriptors, so matching is the same for both.
    #[arg(long, value_enum, default_value_t = DetectorArg::Alp)]
    detector: DetectorArg,

    /// Descriptor matcher: approximate HNSW search, or exact brute force.
    #[arg(long, value_enum, default_value_t = Matcher::Hnsw)]
    matcher: Matcher,

    /// Keep only each image's strongest verified pairs (by inliers, at either end) and deactivate
    /// the rest before tracking. Removes the weak pairs that chain repeated structures
    /// together; a view with at most this many pairs is untouched. Off by default.
    #[arg(long, value_name = "PAIRS")]
    max_pairs_per_view: Option<usize>,

    /// Detector density for either detector (default: high); `ultra` is SIFT only.
    #[arg(long, value_enum)]
    density: Option<DensityArg>,

    /// Maximum image edge used for feature extraction (default: 1600); zero keeps native
    /// resolution.
    #[arg(long)]
    max_dimension: Option<u32>,

    /// Multiplier applied to EXIF/image-size focal initialization when no K.txt is used.
    #[arg(long, default_value_t = 1.0)]
    focal_scale: f64,

    /// Give images with no camera make and model, and the same dimensions, one shared intrinsic
    /// group: one focal length and distortion are estimated from all of them. Use it when they
    /// come from one camera at one zoom setting.
    #[arg(long)]
    share_intrinsics: bool,

    /// Camera model declared for EXIF camera groups; distortion starts unknown and is estimated.
    /// A K.txt calibration is always a known pinhole camera.
    #[arg(long, value_enum, default_value_t = CameraModel::PinholeRadial1)]
    camera_model: CameraModel,

    /// Image project (JSON) that assigns the images to camera groups and sets each group's model
    /// and focal length: only the images it names are used, and its `self_calibrate` is the
    /// default of `--self-calibrate`. Replaces EXIF grouping, so it excludes `--intrinsics`,
    /// `--share-intrinsics`, `--camera-model`, and `--focal-scale`.
    #[arg(
        long,
        value_name = "FILE",
        conflicts_with_all = ["intrinsics", "share_intrinsics", "camera_model", "focal_scale"]
    )]
    project: Option<PathBuf>,

    /// Deterministic workspace seed.
    #[arg(long, default_value_t = Dataset::DEFAULT_SEED)]
    seed: u64,

    /// Self-calibrate each camera group's declared model (focal, plus distortion for radial
    /// models) in bundle adjustment (`true`), or keep every intrinsic fixed (`false`). Defaults to
    /// self-calibrating EXIF camera groups; a K.txt calibration always stays fixed.
    #[arg(long)]
    self_calibrate: Option<bool>,

    /// Skip radial pre-calibration of EXIF radial camera groups (pinhole and K.txt cameras never
    /// get it).
    #[arg(long)]
    no_radial_calibration: bool,

    /// Also write the reconstruction as a COLMAP text model under `colmap/sparse/0`.
    #[arg(long)]
    colmap: bool,

    /// Stop after the front end: write its keypoints, every putative match, and which matches
    /// verification kept as `matches.omvg` (OMVG `dataset` profile), with `matches_report.json`,
    /// and reconstruct nothing. The match set is written even when no pair passes verification.
    #[arg(long, conflicts_with_all = ["engine", "self_calibrate", "colmap"])]
    matches_only: bool,

    /// Reconstruct from the cameras, keypoints, and putative matches of this OMVG dataset (as
    /// `--matches-only` writes) instead of extracting and matching features: the matches are
    /// verified again with these cameras. `images` is the folder the dataset's image paths are
    /// relative to; the reconstruction keeps the same image paths. No image is read. A calibrated
    /// dataset stays fixed.
    #[arg(
        long,
        value_name = "DATASET",
        conflicts_with_all = [
            "matches_only", "project", "intrinsics", "share_intrinsics", "camera_model",
            "focal_scale", "detector", "matcher", "density", "max_dimension"
        ]
    )]
    matches: Option<PathBuf>,

    /// Hide the front-end progress bars, which are drawn on stderr only when it is a terminal.
    #[arg(long)]
    no_progress: bool,
}

#[derive(Debug, Clone, Copy, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
enum Engine {
    Incremental,
    Global,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CameraModel {
    /// Pinhole camera: focal and principal point, no distortion (COLMAP SIMPLE_PINHOLE).
    Pinhole,
    /// Pinhole camera plus one radial coefficient k1 (COLMAP SIMPLE_RADIAL).
    PinholeRadial1,
    /// Pinhole camera plus radial coefficients k1 and k2 (COLMAP RADIAL).
    PinholeRadial2,
    /// Equirectangular 360-degree images with a 2:1 aspect ratio; no focal length, EXIF ignored.
    Spherical,
}

impl CameraModel {
    const fn model_type(self) -> CameraModelType {
        match self {
            Self::Pinhole => CameraModelType::PinholeSingle,
            Self::PinholeRadial1 => CameraModelType::PinholeRadial1,
            Self::PinholeRadial2 => CameraModelType::PinholeRadial2,
            Self::Spherical => CameraModelType::Spherical,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum DetectorArg {
    /// SIFT at the chosen density.
    Sift,
    /// Streaming ALP: one dominant orientation and canonical-grid descriptors.
    Alp,
}

impl DetectorArg {
    const fn extraction_method(self) -> ExtractionMethod {
        match self {
            Self::Sift => ExtractionMethod::Sift,
            Self::Alp => ExtractionMethod::Alp,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Matcher {
    /// Approximate nearest neighbours on per-image HNSW graphs; the fast default.
    Hnsw,
    /// Brute force over every descriptor pair; the exact reference.
    BruteForce,
}

impl Matcher {
    const fn matching_method(self) -> MatchingMethod {
        match self {
            Self::Hnsw => MatchingMethod::Hnsw,
            Self::BruteForce => MatchingMethod::BruteForce,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum DensityArg {
    /// Standard contrast threshold (SIFT and ALP `Normal`).
    Normal,
    /// Lower contrast threshold for more features (SIFT and ALP `High`).
    High,
    /// SIFT `High` with a doubled first octave; SIFT only.
    Ultra,
}

impl DensityArg {
    const fn density(self) -> DetectorDensity {
        match self {
            Self::Normal => DetectorDensity::Normal,
            Self::High => DetectorDensity::High,
            Self::Ultra => DetectorDensity::Ultra,
        }
    }
}

/// How the images were grouped into cameras.
#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
enum Grouping {
    Exif(ImageDatasetConfig),
    Project(ImageProject),
    /// The cameras of an OMVG dataset given with `--matches`.
    Matches(PathBuf),
}

/// An image of the folder that could not be read or decoded and was left out.
#[derive(Serialize)]
struct SkippedImage {
    path: PathBuf,
    reason: String,
}

/// `sfm_report.json`: what the command ran and what it produced.
#[derive(Serialize)]
struct SfmReport<'a> {
    schema_version: u32,
    engine: Engine,
    seed: u64,
    self_calibrate: bool,
    grouping: &'a Grouping,
    skipped_images: &'a [SkippedImage],
    /// The front end that extracted and matched the features; none for `--matches`, whose
    /// stored matches were only verified again.
    frontend: Option<Frontend>,
    frontend_report: &'a FrontendReport,
    final_route: FinalRoute,
    /// Views of the graph, including those of the images the front end could not decode.
    view_count: usize,
    registered_view_count: usize,
    point_count: usize,
    reconstruction: &'a RunReport,
    frontend_seconds: f64,
    reconstruction_seconds: f64,
    total_seconds: f64,
}

/// `matches_report.json`: what the front end ran and what it matched.
#[derive(Serialize)]
struct MatchesReport<'a> {
    schema_version: u32,
    seed: u64,
    grouping: &'a Grouping,
    skipped_images: &'a [SkippedImage],
    frontend: Frontend,
    frontend_report: &'a FrontendReport,
    view_count: usize,
    pair_count: usize,
    verified_pair_count: usize,
    frontend_seconds: f64,
    total_seconds: f64,
}

impl Cli {
    /// The front end the flags select, on top of the recommended [`Frontend::default`].
    fn frontend(&self) -> DynResult<Frontend> {
        let mut frontend = Frontend::default()
            .with_extraction_method(self.detector.extraction_method())
            .with_matching_method(self.matcher.matching_method())
            .with_radial_calibration(!self.no_radial_calibration)
            .with_max_pairs_per_view(self.max_pairs_per_view);
        if let Some(density) = self.density {
            if matches!(
                (self.detector, density),
                (DetectorArg::Alp, DensityArg::Ultra)
            ) {
                return Err(
                    "--density ultra needs --detector sift; raise --max-dimension for finer ALP \
                     scales"
                        .into(),
                );
            }
            frontend = frontend.with_density(density.density());
        }
        if let Some(max_dimension) = self.max_dimension {
            frontend = frontend.with_max_dimension((max_dimension != 0).then_some(max_dimension));
        }
        Ok(frontend)
    }
}

/// Focal and radial coefficients of a camera, for the per-group log.
fn describe_camera(camera: &Camera) -> String {
    if let Camera::Spherical(camera) = camera {
        return format!("spherical width={}", camera.width());
    }
    let focal = camera.focal_lengths().map_or(f64::NAN, |(focal, _)| focal);
    match camera {
        Camera::BrownConrady(camera) => format!(
            "f={focal:.1} k1={:.5} k2={:.5}",
            camera.radial_distortion().k1(),
            camera.radial_distortion().k2()
        ),
        _ => format!("f={focal:.1}"),
    }
}

/// Write `value` as pretty JSON to a new sibling file and rename it over `path`, as the library's
/// PLY and project writers do. The rename replaces a symlink planted at `path` instead of writing
/// through it, and a failed write leaves the previous report in place.
fn write_json(path: &Path, value: &impl Serialize) -> DynResult<()> {
    let bytes = serde_json::to_vec_pretty(value)?;
    let name = path
        .file_name()
        .ok_or_else(|| format!("{} names no file", path.display()))?;
    let mut temporary_name = std::ffi::OsString::from(".");
    temporary_name.push(name);
    temporary_name.push(format!(".{}.tmp", std::process::id()));
    let temporary = path.with_file_name(temporary_name);
    let result = (|| -> std::io::Result<()> {
        // `create_new` refuses any existing entry, a symlink included.
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)?;
        std::io::Write::write_all(&mut file, &bytes)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&temporary, path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    Ok(result?)
}

/// Outputs a run writes into its output directory; finding any of them means a previous run
/// wrote there.
const RUN_OUTPUTS: [&str; 7] = [
    "sfm_report.json",
    "intrinsic_report.json",
    "reconstruction.ply",
    "reconstruction.omvg",
    "colmap",
    "matches.omvg",
    "matches_report.json",
];

/// Whether `output_dir` already holds the outputs of a previous run.
fn holds_previous_run(output_dir: &Path) -> bool {
    RUN_OUTPUTS
        .iter()
        .any(|name| output_dir.join(name).exists())
}

/// Create the output directory, `output` or else `images/sfm_output`, and return it.
///
/// The default lies inside the image folder, which may come from a download: when it is a
/// symlink, it would send every output wherever it points, so it is refused. An explicit
/// `--output` is the user's own path and may be one.
fn create_output_dir(output: Option<&Path>, images: &Path) -> DynResult<PathBuf> {
    let output_dir = match output {
        Some(output) => output.to_path_buf(),
        None => {
            let default = images.join("sfm_output");
            if std::fs::symlink_metadata(&default).is_ok_and(|meta| meta.file_type().is_symlink()) {
                return Err(format!(
                    "{} is a symbolic link; refusing to write the outputs through it. Remove it, \
                     or choose a directory with --output",
                    default.display()
                )
                .into());
            }
            default
        }
    };
    if holds_previous_run(&output_dir) {
        eprintln!(
            "note: {} holds the outputs of a previous run; this run replaces the files it writes \
             and keeps the others",
            output_dir.display()
        );
    }
    std::fs::create_dir_all(&output_dir)?;
    Ok(output_dir)
}

/// Write `reconstruction` as an OMVG dataset at `path`, replacing the OMVG dataset a previous run
/// left there; any other existing path is refused, a folder holding someone else's
/// `manifest.json` included.
///
/// The dataset is written to the sibling `<path>.new` first, so a failed write keeps the previous
/// dataset. Only then is the previous one removed, and the new one renamed into its place.
/// Removing a symlink removes the link, never what it points to.
fn replace_omvg(reconstruction: &Reconstruction, path: &Path, image_root: &Path) -> DynResult<()> {
    replace_omvg_with(path, |staged| {
        openmvg_io::write_reconstruction(
            reconstruction,
            staged,
            &WriteOptions::new().with_image_root(image_root),
        )
    })
}

/// Publish the OMVG dataset that `write` writes at the path it is given, in place of `path`, as
/// [`replace_omvg`] describes.
fn replace_omvg_with(
    path: &Path,
    write: impl FnOnce(&Path) -> openmvg_io::Result<()>,
) -> DynResult<()> {
    let mut staged_name = path
        .file_name()
        .ok_or_else(|| format!("{} names no directory", path.display()))?
        .to_owned();
    staged_name.push(".new");
    let staged = path.with_file_name(staged_name);
    let replaces = written_by_openmvg_io(path);
    if !replaces && std::fs::symlink_metadata(path).is_ok() {
        return Err(openmvg_io::Error::Exists(path.to_path_buf()).into());
    }
    // A dataset staged by a run that stopped before its rename.
    if written_by_openmvg_io(&staged) {
        std::fs::remove_dir_all(&staged)?;
    }
    write(&staged)?;
    if replaces {
        std::fs::remove_dir_all(path)?;
    }
    std::fs::rename(&staged, path).map_err(|error| {
        format!(
            "cannot move the new OMVG dataset {} to {}: {error}",
            staged.display(),
            path.display()
        )
    })?;
    Ok(())
}

/// Whether `path` is an OMVG dataset whose manifest names `openmvg-io` as its generator, the only
/// kind of folder a run deletes.
fn written_by_openmvg_io(path: &Path) -> bool {
    std::fs::read(path.join("manifest.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
        .and_then(|manifest| manifest.get("generator")?.as_str().map(str::to_owned))
        .is_some_and(|generator| generator.starts_with("openmvg-io "))
}

/// Write the PLY point cloud, the OMVG dataset and, with `colmap`, the COLMAP model of
/// `reconstruction` into `output_dir`, stopping at the first that fails.
fn write_outputs(
    reconstruction: &Reconstruction,
    output_dir: &Path,
    image_root: &Path,
    colmap: bool,
) -> DynResult<()> {
    reconstruction.write_ply(output_dir.join("reconstruction.ply"))?;
    replace_omvg(
        reconstruction,
        &output_dir.join("reconstruction.omvg"),
        image_root,
    )?;
    if colmap {
        openmvg_io::write_colmap(reconstruction, output_dir.join("colmap"))
            .map_err(|error| format!("cannot write the COLMAP model: {error}"))?;
    }
    Ok(())
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

/// Splits `paths` into the images whose header can be read and the others, warning about each
/// image it leaves out.
fn readable_images(paths: Vec<PathBuf>) -> (Vec<PathBuf>, Vec<SkippedImage>) {
    let mut readable = Vec::with_capacity(paths.len());
    let mut skipped = Vec::new();
    for path in paths {
        match image_size(&path) {
            Ok(_) => readable.push(path),
            Err(error) => {
                let reason = error.to_string().trim_end().to_owned();
                eprintln!("warning: skipping an image that cannot be read: {reason}");
                skipped.push(SkippedImage { path, reason });
            }
        }
    }
    (readable, skipped)
}

/// The images the front end could not decode, in view order, warning about each; `image_paths`
/// are the dataset's images in view order.
fn undecodable_images(report: &FrontendReport, image_paths: &[PathBuf]) -> Vec<SkippedImage> {
    report
        .skipped_images
        .iter()
        .filter_map(|image| {
            eprintln!(
                "warning: skipping an image that cannot be decoded: {}",
                image.reason
            );
            let path = image_paths.get(image.view.index())?.clone();
            Some(SkippedImage {
                path,
                reason: image.reason.clone(),
            })
        })
        .collect()
}

/// The registered images out of those that decode, and the skipped images, for the summary line:
/// `view_count` includes the `undecodable` views, which cannot register, and the `unreadable`
/// images never became views.
fn image_summary(
    registered: usize,
    view_count: usize,
    unreadable: usize,
    undecodable: usize,
) -> String {
    let decodable = view_count.saturating_sub(undecodable);
    let skipped = match (unreadable, undecodable) {
        (0, 0) => return format!("{registered} of {decodable} images registered"),
        (_, 0) => "unreadable".to_owned(),
        (0, _) => "undecodable".to_owned(),
        _ => format!("{unreadable} unreadable, {undecodable} undecodable"),
    };
    format!(
        "{registered} of {decodable} decodable images registered, {} skipped ({skipped})",
        unreadable + undecodable
    )
}

/// The verified graph a run reconstructs, and what preparing it recorded.
struct Prepared {
    graph: ViewGraph,
    /// The front end that extracted and matched the features, if one ran.
    frontend: Option<Frontend>,
    frontend_report: FrontendReport,
    frontend_seconds: f64,
    /// Images left out, unreadable ones first counted in `unreadable_count`.
    skipped_images: Vec<SkippedImage>,
    unreadable_count: usize,
    /// Folder the image paths of the outputs are relative to.
    image_root: PathBuf,
    grouping: Grouping,
    intrinsic_report: Vec<ImageIntrinsicReport>,
    self_calibrate: bool,
}

/// Group the images of the folder into cameras and run the front end on them.
fn prepare_from_images(
    cli: &Cli,
    frontend: Frontend,
    progress: &dyn SfmProgressSink,
) -> DynResult<Prepared> {
    let mut image_paths = discover_dataset_images(&cli.images)?;
    let mut skipped_images = Vec::new();
    if cli.project.is_none() {
        (image_paths, skipped_images) = readable_images(image_paths);
    }
    if image_paths.len() < 2 {
        return Err(if skipped_images.is_empty() {
            "SfM requires at least two images".into()
        } else {
            format!(
                "SfM requires at least two images; {} could be read and {} could not",
                image_paths.len(),
                skipped_images.len()
            )
            .into()
        });
    }
    let (prepared_images, default_self_calibrate, grouping) = match &cli.project {
        Some(file) => {
            if !file.is_file() {
                return Err(format!(
                    "the project file {0} does not exist; create it with \
                     `openmvg-sfm-configure <folder> --project {0}`, pressing w to write it",
                    file.display()
                )
                .into());
            }
            let project = ImageProject::load(file)?;
            (
                prepare_image_project(&image_paths, &project)?,
                project.self_calibrate,
                Grouping::Project(project),
            )
        }
        None => {
            let intrinsics_path = cli
                .intrinsics
                .clone()
                .or_else(|| find_calibration_file(&cli.images, &image_paths[0]));
            let dataset_config = ImageDatasetConfig::default()
                .with_intrinsic_policy(match &intrinsics_path {
                    Some(path) => ImageIntrinsicPolicy::Shared {
                        camera: load_pinhole_intrinsics_matrix(path)?,
                    },
                    None => ImageIntrinsicPolicy::ExifGrouped,
                })
                .with_focal_scale(cli.focal_scale)
                .with_share_unknown_cameras(cli.share_intrinsics)
                .with_camera_model(cli.camera_model.model_type());
            (
                prepare_image_paths(&image_paths, &dataset_config)?,
                intrinsics_path.is_none(),
                Grouping::Exif(dataset_config),
            )
        }
    };
    let intrinsic_report = prepared_images.intrinsic_report.clone();
    let dataset = prepared_images.build_dataset(cli.seed)?;
    // An explicit `--self-calibrate` wins. Otherwise EXIF camera groups self-calibrate, a K.txt
    // calibration stays fixed, and a project says which. Groups the images do not constrain stay
    // fixed either way.
    if dataset.has_calibrated_intrinsics() && cli.self_calibrate == Some(true) {
        return Err(
            "a K.txt calibration stays fixed; drop --self-calibrate true, \
                    or group the images by EXIF or with --project to refine them"
                .into(),
        );
    }
    let self_calibrate = cli.self_calibrate.unwrap_or(default_self_calibrate);

    let frontend_started = Instant::now();
    let (graph, frontend_report) = frontend.build_with_report(&dataset, progress)?;
    let frontend_seconds = frontend_started.elapsed().as_secs_f64();
    drop(dataset);
    let unreadable_count = skipped_images.len();
    skipped_images.extend(undecodable_images(&frontend_report, &image_paths));
    // Folder order, which is path order, whichever check left an image out.
    skipped_images.sort_by(|a, b| a.path.cmp(&b.path));
    let image_root = image_paths[0]
        .parent()
        .unwrap_or(cli.images.as_path())
        .to_path_buf();
    Ok(Prepared {
        graph,
        frontend: Some(frontend),
        frontend_report,
        frontend_seconds,
        skipped_images,
        unreadable_count,
        image_root,
        grouping,
        intrinsic_report,
        self_calibrate,
    })
}

/// Read the cameras, views, keypoints, and putative matches of the OMVG dataset `matches` and
/// verify the matches again; no image is read.
fn prepare_from_matches(
    cli: &Cli,
    frontend: Frontend,
    matches: &Path,
    progress: &dyn SfmProgressSink,
) -> DynResult<Prepared> {
    let set = openmvg_io::read_correspondences(
        matches,
        &openmvg_io::ReadOptions::new().with_image_root(&cli.images),
    )?;
    if set.calibrated_intrinsics && cli.self_calibrate == Some(true) {
        return Err("a calibrated dataset stays fixed; drop --self-calibrate true".into());
    }
    let dataset = Dataset::builder()
        .root_seed(cli.seed)
        .image_meta(set.views.iter().map(|view| view.meta.clone()))
        .camera_models(set.camera_models.iter().cloned())
        .view_intrinsics(set.views.iter().map(|view| view.intrinsic_id))
        .view_poses(set.views.iter().map(|view| view.pose_id))
        .intrinsic_priors(set.intrinsic_priors.iter().copied())
        .calibrated_intrinsics(set.calibrated_intrinsics)
        .build()?;
    let frontend_started = Instant::now();
    let (graph, frontend_report) = frontend.verify(&dataset, set.keypoints, set.pairs, progress)?;
    Ok(Prepared {
        graph,
        frontend: None,
        frontend_report,
        frontend_seconds: frontend_started.elapsed().as_secs_f64(),
        skipped_images: Vec::new(),
        unreadable_count: 0,
        image_root: cli.images.clone(),
        grouping: Grouping::Matches(matches.to_path_buf()),
        intrinsic_report: Vec::new(),
        self_calibrate: cli.self_calibrate.unwrap_or(!set.calibrated_intrinsics),
    })
}

fn run(cli: Cli) -> DynResult<()> {
    if !cli.focal_scale.is_finite() || cli.focal_scale <= 0.0 {
        return Err("--focal-scale must be finite and positive".into());
    }
    // A project names its images, and one it names must be readable and decodable; a plain
    // folder leaves out the files a failed copy or download left behind. Headers are checked
    // here, and pixels once, by the front end.
    let frontend = cli
        .frontend()?
        .with_skip_undecodable_images(cli.project.is_none());
    let total_started = Instant::now();
    let console_progress = (!cli.no_progress).then(ConsoleProgress::stderr);
    let progress: &dyn SfmProgressSink = match &console_progress {
        Some(console_progress) => console_progress,
        None => &(),
    };
    let Prepared {
        graph,
        frontend: frontend_ran,
        frontend_report,
        frontend_seconds,
        skipped_images,
        unreadable_count,
        image_root,
        grouping,
        intrinsic_report,
        self_calibrate,
    } = match &cli.matches {
        Some(matches) => prepare_from_matches(&cli, frontend, matches, progress)?,
        None => prepare_from_images(&cli, frontend, progress)?,
    };
    let image_root = image_root.as_path();
    if cli.matches_only {
        let output_dir = create_output_dir(cli.output.as_deref(), &cli.images)?;
        let matches = output_dir.join("matches.omvg");
        replace_omvg_with(&matches, |staged| {
            openmvg_io::write_view_graph(
                &graph,
                staged,
                &WriteOptions::new().with_image_root(image_root),
            )
        })?;
        let report = MatchesReport {
            schema_version: REPORT_SCHEMA_VERSION,
            seed: cli.seed,
            grouping: &grouping,
            skipped_images: &skipped_images,
            frontend,
            frontend_report: &frontend_report,
            view_count: graph.views().len(),
            pair_count: graph.pair_count(),
            verified_pair_count: graph.verified_pair_count(),
            frontend_seconds,
            total_seconds: total_started.elapsed().as_secs_f64(),
        };
        write_json(&output_dir.join("matches_report.json"), &report)?;
        println!(
            "{} views, {} matched pairs, {} verified, {:.2}s frontend",
            report.view_count, report.pair_count, report.verified_pair_count, frontend_seconds
        );
        if report.verified_pair_count == 0 || frontend_report.track_count == 0 {
            eprintln!(
                "warning: no verified pair or no track; no engine can reconstruct from these matches"
            );
        }
        println!(
            "OMVG ({} draft format, may change before 1.0): {}",
            openmvg_io::FORMAT_VERSION,
            matches.display()
        );
        return Ok(());
    }
    // The cameras entering reconstruction, after radial pre-calibration.
    let input_cameras = graph.camera_models().to_vec();

    let reconstruction_started = Instant::now();
    let output = reconstruct(cli.engine, self_calibrate, graph, progress)?;
    let reconstruction_seconds = reconstruction_started.elapsed().as_secs_f64();
    let (reconstruction, run_report) = output.into_parts();
    let final_route = run_report.final_route();
    let has_reconstruction = run_report.has_reconstruction();

    let output_dir = create_output_dir(cli.output.as_deref(), &cli.images)?;
    // A failed export, such as a COLMAP export refusing an image name, is returned once the
    // reports are written, so that the run keeps them and the outputs written before it.
    let exported = if has_reconstruction {
        write_outputs(&reconstruction, &output_dir, image_root, cli.colmap)
    } else {
        Ok(())
    };
    let report = SfmReport {
        schema_version: REPORT_SCHEMA_VERSION,
        engine: cli.engine,
        seed: cli.seed,
        self_calibrate,
        grouping: &grouping,
        skipped_images: &skipped_images,
        frontend: frontend_ran,
        frontend_report: &frontend_report,
        final_route,
        view_count: reconstruction.view_count(),
        registered_view_count: reconstruction.registered_view_count(),
        point_count: reconstruction.point_count(),
        reconstruction: &run_report,
        frontend_seconds,
        reconstruction_seconds,
        total_seconds: total_started.elapsed().as_secs_f64(),
    };
    write_json(&output_dir.join("sfm_report.json"), &report)?;
    write_json(&output_dir.join("intrinsic_report.json"), &intrinsic_report)?;

    if !has_reconstruction {
        return Err(format!(
            "global SfM found no consistent reconstruction; diagnostic report: {}",
            output_dir.join("sfm_report.json").display()
        )
        .into());
    }
    exported?;

    println!(
        "{}: {}, {} landmarks, {:.2}s frontend + {:.2}s reconstruction",
        final_route.as_str(),
        image_summary(
            report.registered_view_count,
            report.view_count,
            unreadable_count,
            frontend_report.skipped_images.len(),
        ),
        report.point_count,
        frontend_seconds,
        reconstruction_seconds,
    );
    print_intrinsics(&reconstruction, &input_cameras, self_calibrate);
    println!("PLY: {}", output_dir.join("reconstruction.ply").display());
    println!(
        "OMVG ({} draft format, may change before 1.0): {}",
        openmvg_io::FORMAT_VERSION,
        output_dir.join("reconstruction.omvg").display()
    );
    Ok(())
}

/// Run the selected engine on the prepared graph, consuming it.
fn reconstruct(
    engine: Engine,
    self_calibrate: bool,
    graph: ViewGraph,
    progress: &dyn SfmProgressSink,
) -> openmvg_sfm::Result<openmvg_sfm::SfmOutput> {
    match engine {
        Engine::Incremental => Incremental::new(
            IncrementalSfmConfig::default().with_self_calibrate_intrinsics(self_calibrate),
        )
        .runner()
        .progress(progress)
        .run_prepared_owned(graph),
        Engine::Global => {
            Global::new(GlobalSfmConfig::default().with_self_calibrate_intrinsics(self_calibrate))
                .runner()
                .progress(progress)
                .run_prepared_owned(graph)
        }
    }
}

/// Log every camera group with a registered view: its camera before and after reconstruction.
fn print_intrinsics(
    reconstruction: &Reconstruction,
    input_cameras: &[Camera],
    self_calibrate: bool,
) {
    let mut registered_per_group = vec![0usize; input_cameras.len()];
    for (view, _) in reconstruction.registered_views() {
        if let Some(count) = reconstruction
            .views()
            .get(view.index())
            .and_then(|record| registered_per_group.get_mut(record.intrinsic_id.index()))
        {
            *count += 1;
        }
    }
    for (group, (input, refined)) in input_cameras
        .iter()
        .zip(reconstruction.camera_models())
        .enumerate()
        .filter(|(group, _)| registered_per_group[*group] > 0)
    {
        // Self-calibration writes a held group back bit-exactly.
        let state = if !self_calibrate {
            "fixed"
        } else if input == refined {
            "held"
        } else {
            "refined"
        };
        println!(
            "intrinsic {group} ({} views): {} -> {} ({state})",
            registered_per_group[group],
            describe_camera(input),
            describe_camera(refined),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unreadable_images_are_skipped_and_named() -> DynResult<()> {
        // A 1x1 PNG, the empty file a failed copy leaves, and a JPEG cut off inside its header.
        const PNG: [u8; 67] = [
            0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48,
            0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00,
            0x00, 0x1f, 0x15, 0xc4, 0x89, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x44, 0x41, 0x54, 0x78,
            0x9c, 0x63, 0x00, 0x01, 0x00, 0x00, 0x05, 0x00, 0x01, 0x0d, 0x0a, 0x2d, 0xb4, 0x00,
            0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
        ];
        let root = tempfile::TempDir::new()?;
        let good = root.path().join("good.png");
        let empty = root.path().join("empty.jpg");
        let truncated = root.path().join("truncated.jpg");
        std::fs::write(&good, PNG)?;
        std::fs::write(&empty, b"")?;
        std::fs::write(&truncated, [0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10])?;

        let (readable, skipped) =
            readable_images(vec![empty.clone(), good.clone(), truncated.clone()]);
        assert_eq!(readable, vec![good]);
        let skipped_paths: Vec<&PathBuf> = skipped.iter().map(|image| &image.path).collect();
        assert_eq!(skipped_paths, vec![&empty, &truncated]);
        for image in &skipped {
            assert!(image.reason.contains(&image.path.display().to_string()));
        }
        Ok(())
    }

    /// One view of a camera translating sideways past two interleaved bands of a textured scene
    /// at different depths.
    fn save_banded_view(path: &Path, view: u32) -> image::ImageResult<()> {
        let mut state = 7_u32;
        let texture = image::GrayImage::from_fn(320, 192, |_, _| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            image::Luma([(state >> 24) as u8])
        });
        let texture = image::imageops::blur(&texture, 1.2);
        image::GrayImage::from_fn(256, 192, |x, y| {
            let disparity = if (y / 32) % 2 == 0 { 8 } else { 20 };
            *texture.get_pixel(x + disparity * view, y)
        })
        .save(path)
    }

    #[test]
    fn undecodable_images_of_a_folder_are_skipped_and_reported() -> DynResult<()> {
        let root = tempfile::TempDir::new()?;
        let images = root.path().join("images");
        std::fs::create_dir(&images)?;
        for view in 0..3 {
            save_banded_view(&images.join(format!("view-{view}.png")), view)?;
        }
        // A JPEG whose header reads but whose entropy-coded data holds a marker, so its pixels
        // do not decode (a JPEG cut short still decodes, its missing blocks filled in), and a
        // PNG cut short, which does not decode either.
        let pattern =
            image::GrayImage::from_fn(64, 48, |x, y| image::Luma([(x * 7 + y * 13) as u8]));
        let mut jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new(&mut jpeg).encode_image(&pattern)?;
        let data = jpeg
            .windows(2)
            .position(|pair| pair == [0xff, 0xda])
            .ok_or("no scan")?
            + 10;
        jpeg[data + 5..data + 7].copy_from_slice(&[0xff, 0xc4]);
        let corrupt = images.join("corrupt.jpg");
        std::fs::write(&corrupt, jpeg)?;
        let truncated = images.join("truncated.png");
        pattern.save(&truncated)?;
        let png = std::fs::read(&truncated)?;
        std::fs::write(&truncated, &png[..png.len() / 2])?;
        // An empty file fails the header check instead.
        let empty = images.join("empty.jpg");
        std::fs::write(&empty, b"")?;

        let output = root.path().join("output");
        run(Cli::try_parse_from([
            "openmvg-sfm".as_ref(),
            images.as_os_str(),
            "--output".as_ref(),
            output.as_os_str(),
            "--no-progress".as_ref(),
        ])?)?;

        let report: serde_json::Value =
            serde_json::from_slice(&std::fs::read(output.join("sfm_report.json"))?)?;
        let skipped: Vec<PathBuf> = report["skipped_images"]
            .as_array()
            .ok_or("no skipped images")?
            .iter()
            .map(|image| PathBuf::from(image["path"].as_str().unwrap_or_default()))
            .collect();
        assert_eq!(skipped, [corrupt, empty, truncated]);
        // The two undecodable images keep a view without features, which the summary leaves
        // out of the images that could register.
        assert_eq!(report["view_count"], 5);
        assert_eq!(report["frontend_report"]["skipped_images"][0]["view"], 0);
        assert_eq!(report["frontend_report"]["skipped_images"][1]["view"], 1);
        let count = |key: &str| -> DynResult<usize> {
            Ok(usize::try_from(report[key].as_u64().ok_or("no count")?)?)
        };
        let registered = count("registered_view_count")?;
        let undecodable = report["frontend_report"]["skipped_images"]
            .as_array()
            .map_or(0, Vec::len);
        assert_eq!(
            image_summary(
                registered,
                count("view_count")?,
                skipped.len() - undecodable,
                undecodable
            ),
            format!(
                "{registered} of 3 decodable images registered, 3 skipped (1 unreadable, 2 undecodable)"
            )
        );
        Ok(())
    }

    /// Images where no pair verifies still give a match set, to inspect or verify elsewhere.
    #[test]
    fn matches_only_writes_a_match_set_without_verified_pairs() -> DynResult<()> {
        let root = tempfile::TempDir::new()?;
        let blank = image::GrayImage::new(128, 128);
        blank.save(root.path().join("left.png"))?;
        blank.save(root.path().join("right.png"))?;
        let output = root.path().join("output");
        run(Cli::try_parse_from([
            "openmvg-sfm".as_ref(),
            root.path().as_os_str(),
            "--output".as_ref(),
            output.as_os_str(),
            "--matches-only".as_ref(),
            "--no-progress".as_ref(),
        ])?)?;

        let report: serde_json::Value =
            serde_json::from_slice(&std::fs::read(output.join("matches_report.json"))?)?;
        assert_eq!(report["pair_count"], 1);
        assert_eq!(report["verified_pair_count"], 0);
        assert!(openmvg_io::check(output.join("matches.omvg")).is_empty());
        Ok(())
    }

    #[test]
    fn matches_only_writes_every_putative_match_and_no_reconstruction() -> DynResult<()> {
        let root = tempfile::TempDir::new()?;
        let images = root.path().join("images");
        std::fs::create_dir(&images)?;
        for view in 0..3 {
            save_banded_view(&images.join(format!("view-{view}.png")), view)?;
        }
        let output = root.path().join("output");
        run(Cli::try_parse_from([
            "openmvg-sfm".as_ref(),
            images.as_os_str(),
            "--output".as_ref(),
            output.as_os_str(),
            "--matches-only".as_ref(),
            "--no-progress".as_ref(),
        ])?)?;

        assert!(!output.join("reconstruction.omvg").exists());
        assert!(!output.join("sfm_report.json").exists());
        let report: serde_json::Value =
            serde_json::from_slice(&std::fs::read(output.join("matches_report.json"))?)?;
        assert_eq!(report["view_count"], 3);
        assert_eq!(report["pair_count"], 3);
        let correspondences = openmvg_io::read_correspondences(
            output.join("matches.omvg"),
            &openmvg_io::ReadOptions::new(),
        )?;
        assert_eq!(correspondences.views.len(), 3);
        assert!(
            correspondences
                .keypoints
                .iter()
                .all(|keypoints| !keypoints.is_empty())
        );
        assert!(
            correspondences
                .pairs
                .iter()
                .any(|(_, matches)| !matches.is_empty())
        );
        Ok(())
    }

    #[test]
    fn a_run_from_stored_matches_verifies_them_again_without_the_front_end() -> DynResult<()> {
        let root = tempfile::TempDir::new()?;
        let images = root.path().join("images");
        std::fs::create_dir(&images)?;
        for view in 0..3 {
            save_banded_view(&images.join(format!("view-{view}.png")), view)?;
        }
        let stored = root.path().join("stored");
        run(Cli::try_parse_from([
            "openmvg-sfm".as_ref(),
            images.as_os_str(),
            "--output".as_ref(),
            stored.as_os_str(),
            "--matches-only".as_ref(),
            "--no-progress".as_ref(),
        ])?)?;
        let output = root.path().join("output");
        let matches = stored.join("matches.omvg");
        run(Cli::try_parse_from([
            "openmvg-sfm".as_ref(),
            images.as_os_str(),
            "--matches".as_ref(),
            matches.as_os_str(),
            "--output".as_ref(),
            output.as_os_str(),
            "--no-progress".as_ref(),
        ])?)?;

        let stored_report: serde_json::Value =
            serde_json::from_slice(&std::fs::read(stored.join("matches_report.json"))?)?;
        let report: serde_json::Value =
            serde_json::from_slice(&std::fs::read(output.join("sfm_report.json"))?)?;
        assert_eq!(report["grouping"]["matches"], matches.display().to_string());
        assert!(
            report["frontend"].is_null(),
            "no front end ran: {}",
            report["frontend"]
        );
        assert_eq!(report["view_count"], 3);
        assert_eq!(report["frontend_report"]["extracted_view_count"], 3);
        assert_eq!(
            report["frontend_report"]["raw_match_count"],
            stored_report["frontend_report"]["raw_match_count"]
        );
        assert!(output.join("reconstruction.omvg/manifest.json").is_file());
        Ok(())
    }

    #[test]
    fn a_match_set_keeps_guessed_focal_lengths_as_guesses() -> DynResult<()> {
        use openmvg_sfm::model::IntrinsicPrior;

        // No EXIF and no K.txt: every camera group starts from a guessed focal length.
        let root = tempfile::TempDir::new()?;
        let images = root.path().join("images");
        std::fs::create_dir(&images)?;
        for view in 0..3 {
            save_banded_view(&images.join(format!("view-{view}.png")), view)?;
        }
        let stored = root.path().join("stored");
        run(Cli::try_parse_from([
            "openmvg-sfm".as_ref(),
            images.as_os_str(),
            "--output".as_ref(),
            stored.as_os_str(),
            "--matches-only".as_ref(),
            "--no-progress".as_ref(),
        ])?)?;
        let matches = stored.join("matches.omvg");
        let set = openmvg_io::read_correspondences(&matches, &openmvg_io::ReadOptions::new())?;
        assert!(!set.calibrated_intrinsics);
        assert!(!set.intrinsic_priors.is_empty());
        assert!(
            set.intrinsic_priors
                .iter()
                .all(|prior| *prior == IntrinsicPrior::Guess),
            "{:?}",
            set.intrinsic_priors
        );

        let output = root.path().join("output");
        run(Cli::try_parse_from([
            "openmvg-sfm".as_ref(),
            images.as_os_str(),
            "--matches".as_ref(),
            matches.as_os_str(),
            "--output".as_ref(),
            output.as_os_str(),
            "--no-progress".as_ref(),
        ])?)?;
        let report: serde_json::Value =
            serde_json::from_slice(&std::fs::read(output.join("sfm_report.json"))?)?;
        assert_eq!(report["self_calibrate"], true);
        // The reconstruction records the guesses its run started from.
        let reconstruction = openmvg_io::read_reconstruction(
            output.join("reconstruction.omvg"),
            &openmvg_io::ReadOptions::new(),
        )?
        .reconstruction;
        let priors: Vec<_> = (0..reconstruction.camera_models().len())
            .map(|intrinsic| {
                reconstruction.intrinsic_prior(openmvg_sfm::IntrinsicId::new(intrinsic))
            })
            .collect();
        assert_eq!(
            priors,
            vec![Some(IntrinsicPrior::Guess); set.intrinsic_priors.len()]
        );
        Ok(())
    }

    #[test]
    fn a_calibrated_match_set_stays_calibrated_and_fixed() -> DynResult<()> {
        let root = tempfile::TempDir::new()?;
        let images = root.path().join("images");
        std::fs::create_dir(&images)?;
        for view in 0..3 {
            save_banded_view(&images.join(format!("view-{view}.png")), view)?;
        }
        std::fs::write(images.join("K.txt"), "300 0 127.5\n0 300 95.5\n0 0 1\n")?;
        let stored = root.path().join("stored");
        run(Cli::try_parse_from([
            "openmvg-sfm".as_ref(),
            images.as_os_str(),
            "--output".as_ref(),
            stored.as_os_str(),
            "--matches-only".as_ref(),
            "--no-progress".as_ref(),
        ])?)?;
        let matches = stored.join("matches.omvg");
        let set = openmvg_io::read_correspondences(&matches, &openmvg_io::ReadOptions::new())?;
        assert!(set.calibrated_intrinsics);

        let refused = run(Cli::try_parse_from([
            "openmvg-sfm".as_ref(),
            images.as_os_str(),
            "--matches".as_ref(),
            matches.as_os_str(),
            "--self-calibrate".as_ref(),
            "true".as_ref(),
            "--output".as_ref(),
            root.path().join("refused").as_os_str(),
            "--no-progress".as_ref(),
        ])?);
        assert!(refused.is_err_and(|error| error.to_string().contains("stays fixed")));

        let output = root.path().join("output");
        run(Cli::try_parse_from([
            "openmvg-sfm".as_ref(),
            images.as_os_str(),
            "--matches".as_ref(),
            matches.as_os_str(),
            "--output".as_ref(),
            output.as_os_str(),
            "--no-progress".as_ref(),
        ])?)?;
        let report: serde_json::Value =
            serde_json::from_slice(&std::fs::read(output.join("sfm_report.json"))?)?;
        assert_eq!(report["self_calibrate"], false);
        let reconstruction = openmvg_io::read_reconstruction(
            output.join("reconstruction.omvg"),
            &openmvg_io::ReadOptions::new(),
        )?;
        assert!(reconstruction.reconstruction.has_calibrated_intrinsics());
        Ok(())
    }

    #[test]
    fn matches_exclude_the_front_end_and_grouping_flags() {
        for flag in [
            &["--matches-only"][..],
            &["--detector", "sift"],
            &["--max-dimension", "800"],
            &["--intrinsics", "K.txt"],
            &["--project", "p.json"],
        ] {
            let args = [&["openmvg-sfm", "images", "--matches", "m.omvg"][..], flag].concat();
            assert!(Cli::try_parse_from(args).is_err(), "{flag:?}");
        }
    }

    #[test]
    fn matches_only_excludes_the_reconstruction_flags() {
        for flag in [
            &["--engine", "global"][..],
            &["--colmap"],
            &["--self-calibrate", "true"],
        ] {
            let args = [&["openmvg-sfm", "images", "--matches-only"][..], flag].concat();
            assert!(Cli::try_parse_from(args).is_err(), "{flag:?}");
        }
    }

    /// COLMAP cuts an image name at its first space, so the export refuses such names; the run
    /// reports that and keeps its other outputs.
    #[test]
    fn a_refused_colmap_export_keeps_the_other_outputs() -> DynResult<()> {
        let root = tempfile::TempDir::new()?;
        let images = root.path().join("images");
        std::fs::create_dir(&images)?;
        for view in 0..3 {
            save_banded_view(&images.join(format!("view {view}.png")), view)?;
        }

        let output = root.path().join("output");
        let Err(error) = run(Cli::try_parse_from([
            "openmvg-sfm".as_ref(),
            images.as_os_str(),
            "--output".as_ref(),
            output.as_os_str(),
            "--colmap".as_ref(),
            "--no-progress".as_ref(),
        ])?) else {
            return Err("names with spaces were exported to COLMAP".into());
        };
        let message = error.to_string();
        assert!(message.contains("\"view 0.png\""), "{message}");
        assert!(message.contains("whitespace"), "{message}");
        for kept in [
            "sfm_report.json",
            "intrinsic_report.json",
            "reconstruction.ply",
            "reconstruction.omvg/manifest.json",
        ] {
            assert!(output.join(kept).is_file(), "{kept} is missing");
        }
        assert!(!output.join("colmap/sparse/0/images.txt").exists());
        Ok(())
    }

    /// A one-view reconstruction of the image `/data/scene/view-0.jpg`.
    fn one_view_reconstruction() -> DynResult<Reconstruction> {
        use openmvg_sfm::model::{ImageMeta, ViewRecord};
        use openmvg_sfm::{
            IntrinsicId, PoseId, ReconstructionParts, RunSeed, SfmEngine, ViewId, WorldToCameraPose,
        };
        let view = ViewRecord::new(
            ViewId::new(0),
            ImageMeta::path("/data/scene/view-0.jpg", 64, 48),
            IntrinsicId::new(0),
            PoseId::new(0),
        );
        Ok(Reconstruction::try_from_parts(
            ReconstructionParts::new(
                RunSeed::from_u64(7),
                SfmEngine::Incremental,
                vec![Camera::try_pinhole(50.0, 50.0, 32.0, 24.0)?],
                vec![view],
            )
            .with_pose(PoseId::new(0), WorldToCameraPose::identity()),
        )?)
    }

    /// The bytes of every file of the dataset at `path`, by name.
    fn dataset_files(path: &Path) -> DynResult<std::collections::BTreeMap<PathBuf, Vec<u8>>> {
        let mut files = std::collections::BTreeMap::new();
        for entry in std::fs::read_dir(path)? {
            let entry = entry?;
            files.insert(entry.path(), std::fs::read(entry.path())?);
        }
        Ok(files)
    }

    #[test]
    fn a_failed_omvg_write_keeps_the_previous_dataset() -> DynResult<()> {
        let reconstruction = one_view_reconstruction()?;
        let root = tempfile::TempDir::new()?;
        let dataset = root.path().join("reconstruction.omvg");
        replace_omvg(&reconstruction, &dataset, Path::new("/data/scene"))?;
        let previous = dataset_files(&dataset)?;

        // The image lies outside this image root, so the writer refuses the dataset.
        let Err(error) = replace_omvg(&reconstruction, &dataset, Path::new("/elsewhere")) else {
            return Err("an image outside the image root was written".into());
        };
        assert!(error.to_string().contains("image root"), "{error}");
        assert_eq!(dataset_files(&dataset)?, previous);
        assert!(!root.path().join("reconstruction.omvg.new").exists());

        // A successful write replaces the dataset and leaves no staged copy.
        replace_omvg(&reconstruction, &dataset, Path::new("/data"))?;
        assert_ne!(dataset_files(&dataset)?, previous);
        let names: Vec<_> = std::fs::read_dir(root.path())?
            .map(|entry| entry.map(|entry| entry.file_name()))
            .collect::<std::io::Result<_>>()?;
        assert_eq!(names, ["reconstruction.omvg"]);
        Ok(())
    }

    /// Only a dataset that openmvg-io wrote is replaced: a folder that merely holds a
    /// `manifest.json` is refused and left as it was.
    #[test]
    fn a_folder_with_another_manifest_is_refused() -> DynResult<()> {
        let reconstruction = one_view_reconstruction()?;
        let root = tempfile::TempDir::new()?;
        let dataset = root.path().join("reconstruction.omvg");
        std::fs::create_dir(&dataset)?;
        std::fs::write(dataset.join("manifest.json"), r#"{"name": "my web app"}"#)?;
        std::fs::write(dataset.join("index.html"), "<html></html>")?;
        let kept = dataset_files(&dataset)?;

        let Err(error) = replace_omvg(&reconstruction, &dataset, Path::new("/data")) else {
            return Err("a foreign folder was replaced".into());
        };
        assert!(error.to_string().contains("exists"), "{error}");
        assert_eq!(dataset_files(&dataset)?, kept);
        Ok(())
    }

    /// A downloaded image folder can ship `reconstruction.omvg` as a symlink to a dataset
    /// elsewhere; replacing it replaces the link and leaves that dataset alone.
    #[cfg(unix)]
    #[test]
    fn replacing_a_symlinked_dataset_leaves_its_target_alone() -> DynResult<()> {
        let reconstruction = one_view_reconstruction()?;
        let root = tempfile::TempDir::new()?;
        let outside = root.path().join("outside.omvg");
        replace_omvg(&reconstruction, &outside, Path::new("/data/scene"))?;
        let kept = dataset_files(&outside)?;
        let output = root.path().join("sfm_output");
        std::fs::create_dir(&output)?;
        let dataset = output.join("reconstruction.omvg");
        std::os::unix::fs::symlink(&outside, &dataset)?;

        replace_omvg(&reconstruction, &dataset, Path::new("/data"))?;

        assert_eq!(dataset_files(&outside)?, kept);
        assert!(std::fs::symlink_metadata(&dataset)?.is_dir());
        assert!(dataset.join("manifest.json").is_file());
        Ok(())
    }

    #[test]
    fn summary_counts_registered_images_out_of_those_that_decode() {
        assert_eq!(image_summary(3, 5, 0, 0), "3 of 5 images registered");
        assert_eq!(
            image_summary(3, 5, 0, 1),
            "3 of 4 decodable images registered, 1 skipped (undecodable)"
        );
        assert_eq!(
            image_summary(3, 4, 2, 0),
            "3 of 4 decodable images registered, 2 skipped (unreadable)"
        );
        assert_eq!(
            image_summary(3, 5, 1, 2),
            "3 of 3 decodable images registered, 3 skipped (1 unreadable, 2 undecodable)"
        );
    }

    #[test]
    fn previous_run_outputs_are_detected() -> DynResult<()> {
        let root = tempfile::TempDir::new()?;
        let output = root.path().join("sfm_output");
        assert!(!holds_previous_run(&output));
        std::fs::create_dir_all(&output)?;
        assert!(!holds_previous_run(&output));
        std::fs::write(output.join("unrelated.txt"), b"")?;
        assert!(!holds_previous_run(&output));
        std::fs::write(output.join("sfm_report.json"), b"{}")?;
        assert!(holds_previous_run(&output));
        Ok(())
    }

    /// A downloaded dataset can ship a symlink where a report goes; writing the report replaces
    /// the link and leaves its target alone.
    #[cfg(unix)]
    #[test]
    fn a_report_replaces_a_planted_symlink_instead_of_its_target() -> DynResult<()> {
        let root = tempfile::TempDir::new()?;
        let outside = root.path().join("outside.txt");
        std::fs::write(&outside, b"keep me")?;
        let output = root.path().join("sfm_output");
        std::fs::create_dir_all(&output)?;
        let report = output.join("sfm_report.json");
        std::os::unix::fs::symlink(&outside, &report)?;

        write_json(&report, &serde_json::json!({ "schema_version": 1 }))?;

        assert_eq!(std::fs::read(&outside)?, b"keep me");
        assert!(std::fs::symlink_metadata(&report)?.is_file());
        let written: serde_json::Value = serde_json::from_slice(&std::fs::read(&report)?)?;
        assert_eq!(written["schema_version"], 1);
        Ok(())
    }

    /// A downloaded image folder can ship `sfm_output` as a symlink, which would send every
    /// output wherever it points; the default output directory refuses it.
    #[cfg(unix)]
    #[test]
    fn a_default_output_directory_that_is_a_symlink_is_refused() -> DynResult<()> {
        let root = tempfile::TempDir::new()?;
        let images = root.path().join("images");
        let outside = root.path().join("outside");
        std::fs::create_dir_all(&images)?;
        std::fs::create_dir_all(&outside)?;
        std::os::unix::fs::symlink(&outside, images.join("sfm_output"))?;

        let Err(error) = create_output_dir(None, &images) else {
            return Err("an output directory that is a symlink was accepted".into());
        };
        assert!(error.to_string().contains("symbolic link"), "{error}");

        // A real directory, existing or not, is used as before.
        std::fs::remove_file(images.join("sfm_output"))?;
        assert_eq!(create_output_dir(None, &images)?, images.join("sfm_output"));
        assert!(images.join("sfm_output").is_dir());
        Ok(())
    }

    #[test]
    fn defaults_declare_simple_radial_and_the_recommended_frontend() -> DynResult<()> {
        let cli = Cli::try_parse_from(["openmvg-sfm", "images"])?;
        assert!(matches!(cli.engine, Engine::Incremental));
        assert!(matches!(cli.detector, DetectorArg::Alp));
        assert!(cli.density.is_none() && cli.max_dimension.is_none());
        assert!(cli.max_pairs_per_view.is_none());
        assert_eq!(cli.seed, Dataset::DEFAULT_SEED);
        assert_eq!(
            cli.camera_model.model_type(),
            CameraModelType::PinholeRadial1
        );
        assert!(cli.self_calibrate.is_none());
        assert!(!cli.no_radial_calibration && !cli.colmap && !cli.no_progress);
        // With no front-end flag the command runs the library's recommended front end.
        assert_eq!(cli.frontend()?, Frontend::default());
        Ok(())
    }

    #[test]
    fn a_project_replaces_the_grouping_flags() -> Result<(), clap::Error> {
        let with_project = |extra: &[&str]| {
            Cli::try_parse_from(
                ["openmvg-sfm", "images", "--project", "p.json"]
                    .into_iter()
                    .chain(extra.iter().copied()),
            )
        };
        // The calibration policy of the project stays overridable.
        with_project(&["--self-calibrate", "false"])?;
        for conflicting in [
            &["--intrinsics", "K.txt"][..],
            &["--camera-model", "pinhole"],
            &["--focal-scale", "2"],
            &["--share-intrinsics"],
        ] {
            assert_eq!(
                with_project(conflicting).err().map(|error| error.kind()),
                Some(clap::error::ErrorKind::ArgumentConflict),
                "{conflicting:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn frontend_flags_map_onto_the_stable_frontend() -> DynResult<()> {
        let cli = Cli::try_parse_from([
            "openmvg-sfm",
            "images",
            "--detector",
            "alp",
            "--matcher",
            "brute-force",
            "--max-dimension",
            "0",
        ])?;
        let frontend = cli.frontend()?;
        assert_eq!(frontend.extraction_method(), ExtractionMethod::Alp);
        assert_eq!(frontend.matching_method(), MatchingMethod::BruteForce);
        assert_eq!(
            frontend,
            Frontend::default()
                .with_extraction_method(ExtractionMethod::Alp)
                .with_matching_method(MatchingMethod::BruteForce)
                .with_max_dimension(None)
        );
        // The density applies to either detector; ultra is SIFT only.
        let cli = Cli::try_parse_from(["openmvg-sfm", "images", "--density", "normal"])?;
        let frontend = cli.frontend()?;
        assert_eq!(frontend.extraction_method(), ExtractionMethod::Alp);
        assert_eq!(frontend.density(), DetectorDensity::Normal);
        let cli = Cli::try_parse_from(["openmvg-sfm", "images", "--density", "ultra"])?;
        assert!(cli.frontend().is_err());
        let cli = Cli::try_parse_from([
            "openmvg-sfm",
            "images",
            "--detector",
            "sift",
            "--density",
            "ultra",
        ])?;
        assert_eq!(cli.frontend()?.density(), DetectorDensity::Ultra);
        Ok(())
    }
}
