// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A/B digests of the native adjuster over the configurations it builds, and their thread
//! identity.
//!
//! Each configuration solves one seeded synthetic scene of 40 000 observations, enough for two
//! logical shards on both linear routes (direct above 4 096 observations, retained from 32 768),
//! with each linear-solver policy at 1, 2 and 7 threads. Three rough configurations add a Cauchy
//! loss, outliers, points seen once and a far start, so that rejected steps and quarantined points
//! enter the digests; one of them adds weak points that block the steps of a calibrated solve,
//! which takes them out of its objective. One self-calibration configuration holds one group at a
//! calibration with unequal focal lengths, `k3` and tangential distortion next to three refined
//! groups. One calibrated configuration sees the scene through a fixed fisheye camera. Six rig
//! configurations mount a second camera on every body, through a fixed or a free sensor, with
//! fixed or refined lenses; two of them see every view through a free sensor, so the adjuster
//! holds one for the body frame. `digests_are_thread_identical` prints one line per solve,
//! `<config>/<linear solver> <threads> <fnv64>`, hashing the bits of the poses, points,
//! intrinsics and sensors and the report's status, iteration count, final objective,
//! observability, weak points, step counts, quarantined points and held groups, or the kind of a
//! refusal; then it asserts that the three thread counts give the same digest. Diff the output of
//! a parent and a child commit to show that a change is bit-identical. It uses the stable API
//! only, so a change inside the kernel needs no change here. The run takes about two minutes in
//! release:
//!
//! ```sh
//! pixi run --locked cargo test --locked --release -p openmvg-ba --features parallel \
//!   --test digests -- --ignored --nocapture --exact digests_are_thread_identical
//! ```
//!
//! `an_explicit_budget_decides_alike_at_every_thread_count` checks that an explicit workspace
//! budget refuses alike at every thread count from 1 to 64, and
//! `an_explicit_budget_keeps_the_rank_certificate_that_a_smaller_one_keeps` that `Auto` keeps the
//! rank certificate under budgets where the 64-bit rows fit only without it, and
//! `a_rank_confirmed_on_a_subset_of_the_tracks_reads_through_the_held_baseline` how a budget too
//! small for it reports the rank.

use nalgebra::{Point3, Rotation3, Vector2, Vector3};
use openmvg_ba::{
    BundleAdjuster, BundleIntrinsic, BundleObservation, BundlePoint, BundlePose, BundleProblem,
    BundleSensor, BundleView, ConvergenceReason, Gauge, IntrinsicCertification, IntrinsicVariables,
    LinearSolver, NativeBundleAdjuster, Observability, PoseVariables, ResidualScale, ResidualSpace,
    RobustLoss, Solution, SolveConfig, SolveError, SolveStatus,
};
use openmvg_core::PixelThreshold;
use openmvg_core::camera::{
    BrownConradyCamera, Camera, CameraModel, FisheyeCamera, FisheyeDistortion, PinholeCamera,
    RadialDistortion, TangentialDistortion,
};
use openmvg_core::model::{CameraIntrinsics, WorldToCameraPose};

const THREADS: [usize; 3] = [1, 2, 7];
const CAMERAS: usize = 48;
const POINTS: usize = 5_000;
const TRACK: usize = 8;

/// SplitMix64: a seeded generator that no dependency update can change.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `[-amplitude, amplitude)`.
    fn symmetric(&mut self, amplitude: f64) -> f64 {
        amplitude * ((self.next() >> 11) as f64 / (1u64 << 52) as f64 - 1.0)
    }
}

/// Cameras on an arc of radius 10 around the scene center, 1.4 degrees apart and looking at it;
/// each point is seen by `track` consecutive cameras.
struct Scene {
    poses: Vec<WorldToCameraPose>,
    points: Vec<Point3<f64>>,
    /// `(pose, point)` of every observation, point-major.
    tracks: Vec<(usize, usize)>,
}

fn scene(cameras: usize, points: usize, track: usize) -> Scene {
    let mut random = SplitMix64(0x0bad_5eed);
    let poses = (0..cameras)
        .map(|camera| {
            let angle = 0.025 * (camera as f64 - 0.5 * (cameras - 1) as f64);
            let rotation = Rotation3::from_euler_angles(
                random.symmetric(0.02),
                angle + random.symmetric(0.02),
                random.symmetric(0.02),
            );
            let center = Point3::new(
                10.0 * angle.sin(),
                random.symmetric(0.1),
                10.0 * (1.0 - angle.cos()),
            );
            WorldToCameraPose::from_rotation_center(rotation, center).unwrap()
        })
        .collect();
    let windows = cameras - track + 1;
    let mut tracks = Vec::with_capacity(points * track);
    let points = (0..points)
        .map(|point| {
            let first = point % windows;
            tracks.extend((first..first + track).map(|camera| (camera, point)));
            Point3::new(
                random.symmetric(5.0),
                random.symmetric(3.5),
                10.0 + random.symmetric(2.0),
            )
        })
        .collect();
    Scene {
        poses,
        points,
        tracks,
    }
}

fn brown(focal: f64, radial: RadialDistortion, tangential: TangentialDistortion) -> Camera {
    let pinhole = PinholeCamera::try_new(focal, focal, 640.0, 480.0).unwrap();
    Camera::BrownConrady(BrownConradyCamera::try_new(pinhole, radial, tangential).unwrap())
}

/// One configuration: the scene seen through intrinsic group `group_of_pose(pose)`, solved from
/// a start that perturbs every free pose coordinate and point.
struct Setup {
    scene: Scene,
    masks: Vec<PoseVariables>,
    /// Truth and start of each intrinsic group, and its variables.
    groups: Vec<(Camera, Camera, IntrinsicVariables)>,
    group_of_pose: fn(usize) -> usize,
    certification: IntrinsicCertification,
    residual_space: ResidualSpace,
    gauge: Gauge,
    /// A Cauchy loss, every 25th observation 30 px off, every 500th point seen once, and a start
    /// 25 times farther off.
    rough: bool,
    /// Points 10 000 away along the optical axis of poses 1, 3, 5, ..., each seen by that pose and
    /// the next one 5 px off: weak points that block the steps of a calibrated solve, which takes
    /// them out of its objective.
    far_points: usize,
    /// Every pose a rig body with a second camera mounted 0.3 to its right by a fixed sensor,
    /// through the same group; every other observation of a track is the second camera's, so the
    /// points both cameras see carry the metric scale of the mounting.
    rig: bool,
    /// With `rig`, the mounting free, started 1 cm and 10 mrad off: the body's own camera fixes
    /// the body frame.
    free_mounting: bool,
    /// With `free_mounting`, the body's own camera seen through a second free sensor, the
    /// identity: the rig has no reference, and the adjuster holds its first sensor.
    auto_hold: bool,
}

/// The second camera of a rig body: 0.3 to the right, turned 0.01 rad about each axis.
fn rig_mounting() -> WorldToCameraPose {
    WorldToCameraPose::from_rotation_center(
        Rotation3::from_euler_angles(0.01, -0.01, 0.01),
        Point3::new(0.3, 0.0, 0.0),
    )
    .unwrap()
}

/// The world-to-camera pose of the second camera of a rig body at `body`.
fn rig_camera(body: &WorldToCameraPose) -> WorldToCameraPose {
    let mounting = rig_mounting();
    WorldToCameraPose::from_rotation_center(
        mounting.rotation() * body.rotation(),
        body.center() + body.rotation().inverse() * mounting.center().coords,
    )
    .unwrap()
}

impl Setup {
    fn problem(&self) -> BundleProblem {
        let mut random = SplitMix64(0x5eed_0fd1_6e57);
        let start = if self.rough { 25.0 } else { 1.0 };
        let mut offset = |amplitude| {
            Vector3::new(
                random.symmetric(amplitude),
                random.symmetric(amplitude),
                random.symmetric(amplitude),
            )
        };
        let poses = (self.scene.poses.iter().zip(&self.masks))
            .map(|(truth, &mask)| {
                let mut rotation = *truth.rotation();
                if mask.rotation() {
                    let angles = offset(2e-3 * start);
                    rotation =
                        Rotation3::from_euler_angles(angles.x, angles.y, angles.z) * rotation;
                }
                let mut center = *truth.center();
                if mask.translation() {
                    center += offset(0.02 * start);
                }
                let pose = WorldToCameraPose::from_rotation_center(rotation, center).unwrap();
                BundlePose::new(pose, mask)
            })
            .collect();
        let mut points: Vec<_> = (self.scene.points.iter())
            .map(|point| BundlePoint::try_new(point + offset(0.02 * start)).unwrap())
            .collect();
        let intrinsics = (self.groups.iter())
            .map(|(_, start, variables)| {
                let intrinsic = CameraIntrinsics::try_new(start.clone(), 1280, 960).unwrap();
                BundleIntrinsic::try_new(intrinsic.with_fixed(variables.is_fixed()), *variables)
                    .unwrap()
                    .with_certification(self.certification)
            })
            .collect();
        // Rough: every 500th point keeps only the first observation of its track.
        let tracks = &self.scene.tracks;
        let dropped = |index: usize| {
            let point = tracks[index].1;
            self.rough && point.is_multiple_of(500) && index > 0 && tracks[index - 1].1 == point
        };
        let mut observations: Vec<_> = (tracks.iter().enumerate())
            .filter(|&(index, _)| !dropped(index))
            .map(|(index, &(pose, point))| {
                let group = (self.group_of_pose)(pose);
                let mounted = self.rig && index % 2 == 1;
                let seen = if mounted {
                    rig_camera(&self.scene.poses[pose]).project_to_camera(&self.scene.points[point])
                } else {
                    self.scene.poses[pose].project_to_camera(&self.scene.points[point])
                };
                let pixel = self.groups[group].0.project(&seen.coords).unwrap();
                let noise = offset(0.5);
                let outlier = if self.rough && index.is_multiple_of(25) {
                    30.0
                } else {
                    0.0
                };
                let pixel = pixel + Vector2::new(noise.x + outlier, noise.y);
                let view = if self.rig {
                    2 * pose + usize::from(mounted)
                } else {
                    pose
                };
                BundleObservation::try_new(view, point, pixel).unwrap()
            })
            .collect();
        for far in 0..self.far_points {
            let first = 2 * far + 1;
            let truth = &self.scene.poses[first];
            let position = truth.center() + 1.0e4 * (truth.rotation().inverse() * Vector3::z());
            points.push(BundlePoint::try_new(position + offset(0.02 * start)).unwrap());
            for (pose, shift) in [(first, 0.0), (first + 1, 5.0)] {
                let group = (self.group_of_pose)(pose);
                let seen = self.scene.poses[pose].project_to_camera(&position);
                let pixel = self.groups[group].0.project(&seen.coords).unwrap();
                let pixel = pixel + Vector2::new(shift, 0.0);
                let point = points.len() - 1;
                let view = if self.rig { 2 * pose } else { pose };
                observations.push(BundleObservation::try_new(view, point, pixel).unwrap());
            }
        }
        let loss = if self.rough {
            RobustLoss::Cauchy(ResidualScale::Pixels(PixelThreshold::try_new(2.0).unwrap()))
        } else {
            RobustLoss::Squared
        };
        // One view per pose: view `pose` sees through group `group_of_pose(pose)`; a rig body has
        // its own camera as view `2 pose` and the mounted one as view `2 pose + 1`.
        let views = (0..self.scene.poses.len())
            .flat_map(|pose| {
                let view = BundleView::new(pose, (self.group_of_pose)(pose));
                let mounted = self.rig.then(|| view.with_sensor(0));
                let own = if self.auto_hold {
                    view.with_sensor(1)
                } else {
                    view
                };
                std::iter::once(own).chain(mounted)
            })
            .collect();
        let sensors = match (self.rig, self.free_mounting) {
            (false, _) => Vec::new(),
            (true, false) => vec![BundleSensor::new(rig_mounting(), PoseVariables::FIXED)],
            (true, true) => {
                let truth = rig_mounting();
                let start = WorldToCameraPose::from_rotation_center(
                    Rotation3::from_euler_angles(0.006, 0.004, -0.008) * truth.rotation(),
                    truth.center() + Vector3::new(0.006, -0.004, 0.008),
                )
                .unwrap();
                let mut sensors = vec![BundleSensor::new(start, PoseVariables::FREE)];
                if self.auto_hold {
                    sensors.push(BundleSensor::new(
                        WorldToCameraPose::identity(),
                        PoseVariables::FREE,
                    ));
                }
                sensors
            }
        };
        BundleProblem::builder(poses, intrinsics, views, points, observations)
            .with_sensors(sensors)
            .with_residual_space(self.residual_space)
            .with_robust_loss(loss)
            .with_gauge(self.gauge)
            .build()
            .unwrap()
    }
}

/// Pose 0 fixed, every other pose with `mask`.
fn anchored(mask: PoseVariables) -> Vec<PoseVariables> {
    let mut masks = vec![mask; CAMERAS];
    masks[0] = PoseVariables::FIXED;
    masks
}

/// Fixed pinhole intrinsics, pixel residuals.
fn calibrated(scene: Scene, masks: Vec<PoseVariables>, gauge: Gauge) -> Setup {
    let pinhole = Camera::try_pinhole(800.0, 800.0, 640.0, 480.0).unwrap();
    Setup {
        scene,
        masks,
        groups: vec![(pinhole.clone(), pinhole, IntrinsicVariables::FIXED)],
        group_of_pose: |_| 0,
        certification: IntrinsicCertification::Required,
        residual_space: ResidualSpace::Pixels,
        gauge,
        rough: false,
        far_points: 0,
        rig: false,
        free_mounting: false,
        auto_hold: false,
    }
}

fn translation_only() -> Setup {
    calibrated(
        scene(CAMERAS, POINTS, TRACK),
        anchored(PoseVariables::FIXED.with_translation(true)),
        Gauge::Free,
    )
}

/// [`self_calibrating`] under [`IntrinsicCertification::Required`] with group 0 held at a
/// calibration the radial model cannot represent, unequal focal lengths, `k3` and tangential
/// distortion, which the solve sees through its fixed camera next to the three refined groups.
fn self_calibrating_mixed_lenses() -> Setup {
    let pinhole = PinholeCamera::try_new(810.0, 790.0, 640.0, 480.0).unwrap();
    let complete = Camera::BrownConrady(
        BrownConradyCamera::try_new(
            pinhole,
            RadialDistortion::K1K2K3(-0.055, 0.008, 0.018),
            TangentialDistortion::P1P2(0.0012, -0.0008),
        )
        .unwrap(),
    );
    let mut setup = self_calibrating(IntrinsicCertification::Required);
    setup.groups[0] = (complete.clone(), complete, IntrinsicVariables::FIXED);
    setup
}

/// Four groups of twelve consecutive cameras refine their focal length, `k1` and `k2`. Under
/// [`IntrinsicCertification::Required`] the observations certify groups 1 to 3 and hold group 0.
fn self_calibrating(certification: IntrinsicCertification) -> Setup {
    let variables = IntrinsicVariables::FIXED.with_focal(true).with_radial(true);
    let groups = (0..4)
        .map(|group| {
            let group = f64::from(group);
            let truth = brown(
                790.0 + 10.0 * group,
                RadialDistortion::K1K2(-0.05 + 0.01 * group, 0.01),
                TangentialDistortion::None,
            );
            let start = brown(
                800.0,
                RadialDistortion::K1K2(-0.04, 0.0),
                TangentialDistortion::None,
            );
            (truth, start, variables)
        })
        .collect();
    Setup {
        groups,
        group_of_pose: |pose| pose / (CAMERAS / 4),
        certification,
        ..calibrated(
            scene(CAMERAS, POINTS, TRACK),
            anchored(PoseVariables::FREE),
            Gauge::Free,
        )
    }
}

fn configurations() -> Vec<(&'static str, Setup)> {
    let masked = (0..CAMERAS)
        .map(|pose| match pose % 4 {
            _ if pose == 0 => PoseVariables::FIXED,
            1 => PoseVariables::FIXED.with_translation(true),
            2 => PoseVariables::FIXED.with_rotation(true),
            _ => PoseVariables::FREE,
        })
        .collect();
    let fixed_perspective = brown(
        800.0,
        RadialDistortion::K1K2K3(-0.055, 0.008, 0.018),
        TangentialDistortion::P1P2(0.0012, -0.0008),
    );
    let anchored_free = || {
        calibrated(
            scene(CAMERAS, POINTS, TRACK),
            anchored(PoseVariables::FREE),
            Gauge::Free,
        )
    };
    let truth = scene(CAMERAS, POINTS, TRACK);
    // The known baseline is the true one, so the start is rescaled to it first.
    let distance = (truth.poses[CAMERAS - 1].center() - truth.poses[0].center()).norm();
    vec![
        (
            "calibrated-masked",
            calibrated(scene(CAMERAS, POINTS, TRACK), masked, Gauge::Free),
        ),
        ("translation-only", translation_only()),
        (
            "angular",
            Setup {
                residual_space: ResidualSpace::Angular,
                ..anchored_free()
            },
        ),
        (
            "fixed-perspective",
            Setup {
                groups: vec![(
                    fixed_perspective.clone(),
                    fixed_perspective,
                    IntrinsicVariables::FIXED,
                )],
                ..anchored_free()
            },
        ),
        (
            "self-cal-required",
            self_calibrating(IntrinsicCertification::Required),
        ),
        (
            "self-cal-waived-rough",
            Setup {
                rough: true,
                ..self_calibrating(IntrinsicCertification::Waived)
            },
        ),
        // A two-view problem takes the multi-view route; the automatic solver's row covers it.
        (
            "two-view",
            calibrated(
                scene(2, 20_000, 2),
                vec![PoseVariables::FIXED, PoseVariables::FREE],
                Gauge::Free,
            ),
        ),
        (
            "gauge-free-rough",
            Setup {
                rough: true,
                ..calibrated(
                    scene(CAMERAS, POINTS, TRACK),
                    vec![PoseVariables::FREE; CAMERAS],
                    Gauge::Free,
                )
            },
        ),
        (
            "calibrated-weak-rough",
            Setup {
                rough: true,
                far_points: 8,
                ..anchored_free()
            },
        ),
        (
            "fixed-baseline",
            calibrated(
                truth,
                vec![PoseVariables::FREE; CAMERAS],
                Gauge::FixedBaseline {
                    first: 0,
                    second: CAMERAS - 1,
                    distance,
                },
            ),
        ),
        ("self-cal-mixed-lenses", self_calibrating_mixed_lenses()),
        ("fixed-fisheye", fixed_fisheye()),
        (
            "rig-calibrated",
            Setup {
                rig: true,
                ..calibrated(
                    scene(CAMERAS, POINTS, TRACK),
                    vec![PoseVariables::FREE; CAMERAS],
                    Gauge::Free,
                )
            },
        ),
        (
            "rig-free-sensor",
            Setup {
                rig: true,
                free_mounting: true,
                ..calibrated(
                    scene(CAMERAS, POINTS, TRACK),
                    vec![PoseVariables::FREE; CAMERAS],
                    Gauge::Free,
                )
            },
        ),
        (
            "rig-self-cal-required",
            Setup {
                rig: true,
                ..self_calibrating(IntrinsicCertification::Required)
            },
        ),
        (
            "rig-free-sensor-self-cal-required",
            Setup {
                rig: true,
                free_mounting: true,
                ..self_calibrating(IntrinsicCertification::Required)
            },
        ),
        (
            "rig-auto-hold",
            Setup {
                rig: true,
                free_mounting: true,
                auto_hold: true,
                ..calibrated(
                    scene(CAMERAS, POINTS, TRACK),
                    vec![PoseVariables::FREE; CAMERAS],
                    Gauge::Free,
                )
            },
        ),
        (
            "rig-auto-hold-self-cal-required",
            Setup {
                rig: true,
                free_mounting: true,
                auto_hold: true,
                ..self_calibrating(IntrinsicCertification::Required)
            },
        ),
    ]
}

/// Fixed fisheye intrinsics with unequal focal lengths and four distortion coefficients, pixel
/// residuals.
fn fixed_fisheye() -> Setup {
    let fisheye = Camera::Fisheye(
        FisheyeCamera::try_new(
            PinholeCamera::try_new(810.0, 790.0, 640.0, 480.0).unwrap(),
            FisheyeDistortion::K1K2K3K4(0.04, -0.01, 0.002, -0.0003),
        )
        .unwrap(),
    );
    Setup {
        groups: vec![(fisheye.clone(), fisheye, IntrinsicVariables::FIXED)],
        ..calibrated(
            scene(CAMERAS, POINTS, TRACK),
            anchored(PoseVariables::FREE),
            Gauge::Free,
        )
    }
}

/// Every policy the native adjuster accepts. Under 8 MiB, `Auto` keeps the direct solver for the
/// masked and translation-only problems, takes the iterative one for the other calibrated
/// problems, with rows small enough to keep the rank certificate beside them, and takes it
/// without a rank assessment for the self-calibration problems, which only the 64-bit rows can
/// solve and which cannot fit the certification of the required groups, all held; the rough
/// waived one, which also counts the copy of its input that its Cauchy warm-up keeps, is refused.
/// Under 2 MiB it takes the low-memory iterative operators for the calibrated problems, with their
/// rank certificate, and the self-calibration problems are refused.
fn linear_solvers() -> [(&'static str, SolveConfig); 5] {
    let config = SolveConfig::default();
    [
        ("direct", config.with_linear_solver(LinearSolver::Direct)),
        (
            "iterative",
            config.with_linear_solver(LinearSolver::Iterative),
        ),
        ("auto", config.with_linear_solver(LinearSolver::Auto)),
        ("budget-8mib", config.with_workspace_budget_bytes(8 << 20)),
        ("budget-2mib", config.with_workspace_budget_bytes(2 << 20)),
    ]
}

/// FNV-1a over 64-bit words.
struct Fnv64(u64);

impl Fnv64 {
    fn word(&mut self, word: u64) {
        for byte in word.to_le_bytes() {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn values(&mut self, values: impl IntoIterator<Item = f64>) {
        for value in values {
            self.word(value.to_bits());
        }
    }
}

/// The digest of a solution's state and report, or of a refusal's kind.
fn digest(result: &Result<Solution, SolveError>) -> u64 {
    let mut hash = Fnv64(0xcbf2_9ce4_8422_2325);
    let solution = match result {
        Ok(solution) => solution,
        // The kind, not the message, whose wording can change with no numerical change.
        Err(error) => {
            hash.word(match error {
                SolveError::InvalidConfig(_) => 1,
                SolveError::Unsupported(_) => 2,
                SolveError::ResourceExhausted(_) => 3,
                SolveError::Numerical(_) => 4,
                SolveError::Internal(_) => 5,
                _ => u64::MAX,
            });
            return hash.0;
        }
    };
    for pose in solution.poses() {
        hash.values(pose.rotation().matrix().iter().copied());
        hash.values(pose.center().coords.iter().copied());
    }
    for point in solution.points() {
        hash.values(point.coords.iter().copied());
    }
    for intrinsic in solution.intrinsics() {
        let camera = intrinsic.camera();
        let (focal_x, focal_y) = camera.focal_lengths().unwrap_or_default();
        let principal = camera.principal_point();
        hash.values([focal_x, focal_y, principal.x, principal.y]);
        if let Camera::BrownConrady(camera) = camera {
            let (radial, tangential) = (camera.radial_distortion(), camera.tangential_distortion());
            hash.values([
                radial.k1(),
                radial.k2(),
                radial.k3(),
                tangential.p1(),
                tangential.p2(),
            ]);
        }
    }
    for sensor in solution.sensors() {
        hash.values(sensor.rotation().matrix().iter().copied());
        hash.values(sensor.center().coords.iter().copied());
    }
    let report = solution.report();
    hash.word(match report.status() {
        SolveStatus::Converged(ConvergenceReason::Objective) => 0,
        SolveStatus::Converged(ConvergenceReason::Gradient) => 1,
        SolveStatus::Converged(ConvergenceReason::Step) => 2,
        SolveStatus::MaxIterations => 3,
        SolveStatus::Stalled => 4,
        SolveStatus::Degenerate => 5,
        SolveStatus::Skipped => 6,
        _ => u64::MAX,
    });
    hash.word(report.iteration_count() as u64);
    hash.word(report.final_objective().to_bits());
    let diagnostics = report.diagnostics();
    hash.word(match diagnostics.observability() {
        Observability::FullRank => 0,
        Observability::OnlyExpectedGauge => 1,
        Observability::RankDeficient => 2,
        Observability::NotAssessed => 3,
        _ => u64::MAX,
    });
    hash.word(
        diagnostics
            .weak_point_count()
            .map_or(u64::MAX, |count| count as u64),
    );
    let rejections = diagnostics.step_rejections();
    let held = report.unconstrained_intrinsics();
    for count in [
        diagnostics.accepted_step_count(),
        diagnostics.rejected_step_count(),
        rejections.linearization,
        rejections.step_solve,
        rejections.candidate,
        rejections.insufficient_reduction,
    ]
    .into_iter()
    .chain([solution.quarantined_points().len()])
    .chain(solution.quarantined_points().iter().copied())
    .chain([held.len()])
    .chain(held.iter().copied())
    {
        hash.word(count as u64);
    }
    hash.0
}

fn solve(
    problem: &BundleProblem,
    config: SolveConfig,
    threads: usize,
) -> Result<Solution, SolveError> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    pool.install(|| NativeBundleAdjuster::new().solve(problem, config))
}

#[test]
#[ignore = "release-mode A/B digest run of about 100 s; see the module docs"]
fn digests_are_thread_identical() {
    let mut thread_dependent = Vec::new();
    for (name, setup) in configurations() {
        let problem = setup.problem();
        for (solver, config) in linear_solvers() {
            if name == "two-view" && solver != "auto" {
                continue;
            }
            let digests = THREADS.map(|threads| {
                let result = solve(&problem, config, threads);
                let digest = digest(&result);
                println!("{name}/{solver} {threads} {digest:016x}");
                digest
            });
            if digests.iter().any(|&digest| digest != digests[0]) {
                thread_dependent.push(format!("{name}/{solver}"));
            }
        }
    }
    assert!(thread_dependent.is_empty(), "{thread_dependent:?}");
}

#[test]
fn an_explicit_budget_decides_alike_at_every_thread_count() {
    // The exact solver's translation-only workspace reserves 4 450 212, 4 466 888 and 4 550 268
    // bytes at 1, 2 and 7 threads, and 4 601 496 with all 16 direct-assembly workers the problem
    // admits, and this budget falls between the last two. Native compares it with the budgeted
    // bytes, which count all 16 workers, 4 601 496 on every pool, so every pool refuses. `Auto`
    // would take smaller storage that fits, so the test asks for the exact solver. A refusal is
    // compared by its message, which carries that count, so equal outcomes mean equal decisions
    // on equal counts; and a refusal comes before the first iteration, so 64 pools stay cheap.
    let problem = translation_only().problem();
    let config = SolveConfig::default()
        .with_linear_solver(LinearSolver::Direct)
        .with_workspace_budget_bytes(4_560_000);
    let outcomes: Vec<_> = (1..=64)
        .map(|threads| match solve(&problem, config, threads) {
            Ok(solution) => Ok(digest(&Ok(solution))),
            Err(error) => Err(error.to_string()),
        })
        .collect();
    assert!(outcomes[0].is_err(), "{:?}", outcomes[0]);
    assert!(
        outcomes.iter().all(|outcome| *outcome == outcomes[0]),
        "{outcomes:?}"
    );
}

#[test]
fn an_explicit_budget_keeps_the_rank_certificate_that_a_smaller_one_keeps() {
    // Through a fixed fisheye camera no observability probe backs up the solve's own rank
    // certificate. Under these budgets the translation-only workspace's 64-bit rows fit only
    // without the certificate's storage, and its 32-bit or recomputed rows fit with it, as the
    // recomputed rows already do under 3 MB: Auto takes the rows that keep the certificate.
    let problem = Setup {
        masks: anchored(PoseVariables::FIXED.with_translation(true)),
        ..fixed_fisheye()
    }
    .problem();
    for bytes in [3_500_000, 4_700_000] {
        let config = SolveConfig::default().with_workspace_budget_bytes(bytes);
        let solution = NativeBundleAdjuster::new()
            .solve(&problem, config)
            .expect("the budget fits a strategy");
        let report = solution.report();
        assert_eq!(
            report.diagnostics().linear_solver(),
            Some(LinearSolver::Iterative)
        );
        assert_eq!(
            report.diagnostics().observability(),
            Observability::FullRank,
            "{bytes} bytes"
        );
        assert_eq!(
            solution.audit_for_commit(&problem, &config),
            Ok(()),
            "{bytes} bytes"
        );
    }
}

#[test]
fn a_rank_confirmed_on_a_subset_of_the_tracks_reads_through_the_held_baseline() {
    // Under 600 000 bytes no storage of the translation-only workspace leaves room for the rank
    // certificate, so the observability probe confirms the rank on a subset of the tracks. The
    // solve held a baseline under `Gauge::Free`, as on every other route, so the confirmed system
    // has full rank, as the certificate reports it on those routes.
    let problem = translation_only().problem();
    let config = SolveConfig::default().with_workspace_budget_bytes(600_000);
    let solution = NativeBundleAdjuster::new()
        .solve(&problem, config)
        .expect("the budget fits the recomputed rows");
    let diagnostics = solution.report().diagnostics();
    assert_eq!(diagnostics.observability(), Observability::FullRank);
    let details = diagnostics
        .observability_details()
        .expect("the probe measured the rank");
    assert_eq!(details.pose_rank(), details.pose_dimension());
    assert_eq!(solution.audit_for_commit(&problem, &config), Ok(()));
}
