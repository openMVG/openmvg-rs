// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

#[cfg(feature = "faer")]
use std::collections::BTreeSet;

use nalgebra::{Point2, Point3};
use openmvg_core::{
    AngularThreshold, PixelThreshold,
    model::{CameraIntrinsics, WorldToCameraPose},
};

use crate::numerics::refine::Loss;

/// Pose coordinates exposed to optimization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoseVariables {
    rotation: bool,
    translation: bool,
}

config_accessors!(PoseVariables {
    /// Whether the rotation is optimized.
    copy rotation, with_rotation: bool;
    /// Whether the world camera center is optimized; a held center stays put when the rotation
    /// changes. For a rig pose the center is the body origin; for a [`BundleSensor`], the lever
    /// arm in body axes.
    copy translation, with_translation: bool;
});

impl PoseVariables {
    /// Rotation and translation are both optimized.
    pub const FREE: Self = Self {
        rotation: true,
        translation: true,
    };
    /// Neither the rotation nor the center is optimized.
    pub const FIXED: Self = Self {
        rotation: false,
        translation: false,
    };

    /// Whether the pose is fixed.
    #[must_use]
    pub const fn is_fixed(self) -> bool {
        !self.rotation && !self.translation
    }
}

/// Intrinsic coordinates exposed to optimization; every coordinate is fixed by default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IntrinsicVariables {
    focal: bool,
    principal_point: bool,
    radial: bool,
    tangential: bool,
}

config_accessors!(IntrinsicVariables {
    /// Whether the focal length is optimized.
    copy focal, with_focal: bool;
    /// Whether the principal point is optimized.
    copy principal_point, with_principal_point: bool;
    /// Whether the radial distortion coefficients are optimized.
    copy radial, with_radial: bool;
    /// Whether the tangential distortion coefficients are optimized.
    copy tangential, with_tangential: bool;
});

impl IntrinsicVariables {
    /// No intrinsic coordinate is optimized: the block is fixed.
    pub const FIXED: Self = Self {
        focal: false,
        principal_point: false,
        radial: false,
        tangential: false,
    };

    /// Whether every intrinsic coordinate is fixed.
    #[must_use]
    pub const fn is_fixed(self) -> bool {
        !self.focal && !self.principal_point && !self.radial && !self.tangential
    }
}

/// One pose block: a world-to-camera pose and the coordinates a solve may change.
///
/// For a view seen through a [`BundleSensor`], the pose is the world-to-body pose of the rig.
#[derive(Clone, Debug, PartialEq)]
pub struct BundlePose {
    pose: WorldToCameraPose,
    variables: PoseVariables,
}

impl BundlePose {
    /// Construct a pose block from its initial value and variable mask.
    #[must_use]
    pub const fn new(pose: WorldToCameraPose, variables: PoseVariables) -> Self {
        Self { pose, variables }
    }

    /// Initial world-to-camera pose.
    #[must_use]
    pub const fn pose(&self) -> &WorldToCameraPose {
        &self.pose
    }

    /// Pose coordinates exposed to optimization.
    #[must_use]
    pub const fn variables(&self) -> PoseVariables {
        self.variables
    }
}

/// Whether self-calibration must show that an intrinsic block is constrained by its observations
/// before the solution may change it.
///
/// A required block whose focal or distortion remains uncertain after the solve, or whose
/// uncertainty cannot be evaluated, keeps its input values. A waived block moves wherever the
/// observations take it, and its uncertainty is not evaluated. Either kind keeps its input values
/// when its refined focal and distortion fail to unproject every pixel of its image. Waive a
/// block only for values that are placeholders, such as a focal length guessed from the image
/// size.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum IntrinsicCertification {
    /// Hold the block at its input values unless the observations constrain it. This is the default.
    #[default]
    Required,
    /// Let the block move without certification.
    Waived,
}

/// One camera-intrinsic block, its variable mask and its self-calibration policy.
///
/// The [`IntrinsicVariables`] mask decides what a solve may change; [`IntrinsicVariables::FIXED`]
/// alone holds the whole block. The fixed flag of the [`CameraIntrinsics`] itself
/// ([`CameraIntrinsics::with_fixed`]) marks a calibration as known: intrinsics with that flag
/// must use [`IntrinsicVariables::FIXED`], and [`Self::try_new`] rejects any other mask.
#[derive(Clone, Debug, PartialEq)]
pub struct BundleIntrinsic {
    intrinsics: CameraIntrinsics,
    variables: IntrinsicVariables,
    certification: IntrinsicCertification,
}

impl BundleIntrinsic {
    /// Construct an intrinsic block.
    ///
    /// Fails with [`ProblemError::FixedIntrinsicIsVariable`] when the intrinsics carry the fixed
    /// flag ([`CameraIntrinsics::is_fixed`]) but `variables` lets the solve change them.
    pub fn try_new(
        intrinsics: CameraIntrinsics,
        variables: IntrinsicVariables,
    ) -> Result<Self, ProblemError> {
        if intrinsics.is_fixed() && !variables.is_fixed() {
            return Err(ProblemError::FixedIntrinsicIsVariable);
        }
        Ok(Self {
            intrinsics,
            variables,
            certification: IntrinsicCertification::Required,
        })
    }

    /// Set the self-calibration policy; [`IntrinsicCertification::Required`] by default.
    #[must_use]
    pub const fn with_certification(mut self, certification: IntrinsicCertification) -> Self {
        self.certification = certification;
        self
    }

    /// Whether self-calibration must certify this block before changing it.
    #[must_use]
    pub const fn certification(&self) -> IntrinsicCertification {
        self.certification
    }

    /// Initial camera intrinsics.
    #[must_use]
    pub const fn intrinsics(&self) -> &CameraIntrinsics {
        &self.intrinsics
    }

    /// Intrinsic coordinates exposed to optimization.
    #[must_use]
    pub const fn variables(&self) -> IntrinsicVariables {
        self.variables
    }
}

/// One 3D point block, in world coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BundlePoint {
    position: Point3<f64>,
    fixed: bool,
}

impl BundlePoint {
    /// Construct a free point block.
    ///
    /// Fails with [`ProblemError::NonFinitePoint`] when a coordinate is not finite.
    pub fn try_new(position: Point3<f64>) -> Result<Self, ProblemError> {
        if !position.coords.iter().all(|value| value.is_finite()) {
            return Err(ProblemError::NonFinitePoint);
        }
        Ok(Self {
            position,
            fixed: false,
        })
    }

    /// Set whether the point is fixed, as a control point whose position is known.
    #[must_use]
    pub const fn with_fixed(mut self, fixed: bool) -> Self {
        self.fixed = fixed;
        self
    }

    /// Initial world-frame position.
    #[must_use]
    pub const fn position(&self) -> &Point3<f64> {
        &self.position
    }

    /// Whether the point is fixed.
    #[must_use]
    pub const fn is_fixed(&self) -> bool {
        self.fixed
    }
}

/// One camera exposure: the pose it is taken from and the intrinsic block it is seen through.
///
/// Observations select a view, and through it a pose and an intrinsic block, by index. Several
/// views can share one pose. A view without a sensor sees its pose directly, so the pose is that
/// camera's world-to-camera pose: views that share it are cameras with one center and
/// orientation, or exposures of one camera through different lenses. A view with a sensor
/// ([`Self::with_sensor`]) is taken by a camera mounted on a rig: its pose is the world-to-body
/// pose of the rig at that instant, and the sensor places the camera on the body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BundleView {
    pose: usize,
    intrinsic: usize,
    sensor: Option<usize>,
}

impl BundleView {
    /// Construct a view taken from pose `pose` and seen through intrinsic block `intrinsic`;
    /// [`BundleProblemBuilder::build`] checks both indices.
    #[must_use]
    pub const fn new(pose: usize, intrinsic: usize) -> Self {
        Self {
            pose,
            intrinsic,
            sensor: None,
        }
    }

    /// Take the view through sensor `sensor` of [`BundleProblem::sensors`]: the view's pose
    /// becomes the rig body's pose, and the sensor mounts the camera on that body.
    #[must_use]
    pub const fn with_sensor(mut self, sensor: usize) -> Self {
        self.sensor = Some(sensor);
        self
    }

    /// Index of the pose in [`BundleProblem::poses`].
    #[must_use]
    pub const fn pose(&self) -> usize {
        self.pose
    }

    /// Index of the intrinsic block in [`BundleProblem::intrinsics`].
    #[must_use]
    pub const fn intrinsic(&self) -> usize {
        self.intrinsic
    }

    /// Index of the sensor in [`BundleProblem::sensors`], or `None` for a view that sees its pose
    /// directly.
    #[must_use]
    pub const fn sensor(&self) -> Option<usize> {
        self.sensor
    }
}

/// How a camera is mounted on a rig: the transform from the rig body's frame to the camera's.
///
/// The body-to-sensor transform is a [`WorldToCameraPose`] read with the body in place of the
/// world: its rotation turns body axes into camera axes, and its center is the camera's center in
/// body coordinates, the lever arm. A view seen through the sensor has the world-to-camera pose
/// `sensor ∘ pose`.
///
/// Its [`PoseVariables`] say which part of the mounting a solve may refine. The native adjuster
/// refines a whole mounting ([`PoseVariables::FREE`]) or none of it ([`PoseVariables::FIXED`]),
/// with any linear solver and with self-calibration; it refuses an observed sensor that frees
/// only its rotation or only its lever arm. [`Gauge`] explains which sensor it holds to fix a
/// rig's body frame, and [`SolveReport::sensor_covariance`](crate::SolveReport::sensor_covariance)
/// how well the observations determine each refined mounting.
#[derive(Clone, Debug, PartialEq)]
pub struct BundleSensor {
    body_to_sensor: WorldToCameraPose,
    variables: PoseVariables,
}

impl BundleSensor {
    /// Construct a sensor mounted by `body_to_sensor`, with the mounting coordinates `variables`
    /// exposes to optimization.
    #[must_use]
    pub const fn new(body_to_sensor: WorldToCameraPose, variables: PoseVariables) -> Self {
        Self {
            body_to_sensor,
            variables,
        }
    }

    /// Initial body-to-sensor transform; its center is the lever arm in body coordinates.
    #[must_use]
    pub const fn body_to_sensor(&self) -> &WorldToCameraPose {
        &self.body_to_sensor
    }

    /// Mounting coordinates exposed to optimization: the native adjuster accepts
    /// [`PoseVariables::FIXED`] and [`PoseVariables::FREE`].
    #[must_use]
    pub const fn variables(&self) -> PoseVariables {
        self.variables
    }
}

/// The world-to-camera pose of a view whose rig body has the world-to-body pose `body` and whose
/// camera is mounted by `body_to_sensor`: rotation `R_s R_b`, center `c_b + R_bᵀ c_s`.
///
/// Each rotation passed the 1e-8 orthonormality check, but their product can fall just outside
/// it, so a rejected product is renormalized and checked again. `None` only when the center is
/// not finite.
fn compose_sensor(
    body_to_sensor: &WorldToCameraPose,
    body: &WorldToCameraPose,
) -> Option<WorldToCameraPose> {
    let rotation = body_to_sensor.rotation() * body.rotation();
    let center = body.center() + body.rotation().inverse() * body_to_sensor.center().coords;
    WorldToCameraPose::from_rotation_center(rotation, center)
        .or_else(|_| {
            let mut rotation = rotation;
            rotation.renormalize();
            WorldToCameraPose::from_rotation_center(rotation, center)
        })
        .ok()
}

/// One independent pixel measurement of a point in a view.
///
/// Several observations may measure the same point in one view, or in several views of one pose.
/// Each one adds its own term to the objective: the adjuster does not merge duplicates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BundleObservation {
    view: usize,
    point: usize,
    pixel: Point2<f64>,
}

impl BundleObservation {
    /// Construct an observation of point `point` in view `view`; [`BundleProblemBuilder::build`]
    /// checks the indices.
    ///
    /// Fails with [`ProblemError::NonFiniteObservation`] when a pixel coordinate is not finite.
    pub fn try_new(view: usize, point: usize, pixel: Point2<f64>) -> Result<Self, ProblemError> {
        if !pixel.coords.iter().all(|value| value.is_finite()) {
            return Err(ProblemError::NonFiniteObservation);
        }
        Ok(Self { view, point, pixel })
    }

    /// Index of the observing view in [`BundleProblem::views`].
    #[must_use]
    pub const fn view(&self) -> usize {
        self.view
    }

    /// Index of the observed point in [`BundleProblem::points`].
    #[must_use]
    pub const fn point(&self) -> usize {
        self.point
    }

    /// Measured image position, in pixels.
    #[must_use]
    pub const fn pixel(&self) -> &Point2<f64> {
        &self.pixel
    }
}

/// Residual domain of every observation in a problem.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ResidualSpace {
    /// Reprojection error: projected point minus measured pixel, in pixels. Longitude is
    /// periodic, so a spherical camera's horizontal offset takes the shorter way around its image.
    Pixels,
    /// Tangent-plane residual at the measured pixel's bearing, whose norm is the angle, in
    /// radians, between that bearing and the direction to the point.
    Angular,
}

/// A positive robust-loss scale and its residual unit.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum ResidualScale {
    /// Scale of [`ResidualSpace::Pixels`] residuals.
    Pixels(PixelThreshold),
    /// Scale of [`ResidualSpace::Angular`] residuals, in radians.
    Angular(AngularThreshold),
}

impl ResidualScale {
    /// Residual space of this scale's unit.
    #[must_use]
    pub const fn space(self) -> ResidualSpace {
        match self {
            Self::Pixels(_) => ResidualSpace::Pixels,
            Self::Angular(_) => ResidualSpace::Angular,
        }
    }

    /// Scale magnitude, in pixels or radians.
    #[must_use]
    pub const fn value(self) -> f64 {
        match self {
            Self::Pixels(value) => value.value(),
            Self::Angular(value) => value.value(),
        }
    }
}

/// Robust loss applied to every residual of a problem.
///
/// [`Huber`](Self::Huber) suits residuals that are noisy but rarely wrong: it keeps every
/// observation and only caps how hard a large residual pulls, since beyond the scale the pull
/// stays constant and never falls. [`Cauchy`](Self::Cauchy) suits observations that may include
/// wrong matches: the weight of a residual far beyond the scale falls toward zero, so a match
/// tens of pixels off barely moves the solution.
///
/// Set the scale to two to four times the per-axis pixel noise of good observations: the
/// `robust_loss_and_gauge` example uses 2 px for 0.5 px of noise. The scale also decides which
/// observations the report counts as inliers
/// ([`SolveReport::inlier_count`](crate::SolveReport::inlier_count)), and most good residuals
/// exceed the noise itself, so a scale equal to the noise would count many good observations as
/// outliers. For nearly exact pixels, keep about 1 px rather than a tiny scale, so that rounding
/// and small model errors still count as inliers.
///
/// The scale also decides which observations count as good at the start. Under Cauchy, the
/// native adjuster first runs a least-squares *warm-up* (a quarter of the iteration limit, at
/// most five iterations) to move toward the minimum, then switches to the robust loss; Huber
/// applies from the first iteration. If good observations still sit several scales away after
/// that, as when the start is far off, the loss treats them as wrong matches: solve once with a
/// wider scale, then again from that result with the noise scale.
///
/// To solve again from a result, build a new problem with the same blocks, starting each pose,
/// intrinsic, point and sensor from [`Solution::poses`](crate::Solution::poses),
/// [`Solution::intrinsics`](crate::Solution::intrinsics),
/// [`Solution::points`](crate::Solution::points) and
/// [`Solution::sensors`](crate::Solution::sensors).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum RobustLoss {
    /// Least squares on each observation's residual norm `r`: `ρ(r) = r²/2`.
    #[default]
    Squared,
    /// Huber loss: `r²/2` up to the scale, linear beyond it.
    Huber(ResidualScale),
    /// Cauchy loss `ln(1 + r²/scale²)`: an observation whose residual norm equals the scale
    /// gets half the weight of a residual near zero. The Cauchy loss of
    /// [`numerics::refine`](crate::numerics::refine) writes the same curve as
    /// `ln(1 + (r/s)²/2)`: to match a scale here, give it `s = scale/√2`.
    Cauchy(ResidualScale),
}

impl RobustLoss {
    /// Loss scale; `None` for [`RobustLoss::Squared`].
    #[must_use]
    pub const fn scale(self) -> Option<ResidualScale> {
        match self {
            Self::Squared => None,
            Self::Huber(scale) | Self::Cauchy(scale) => Some(scale),
        }
    }

    /// The kernel loss for this objective; a Cauchy scale maps to the kernel's `scale / √2`.
    pub(crate) fn kernel_loss(self) -> Loss {
        match self {
            Self::Squared => Loss::L2,
            Self::Huber(scale) => Loss::Huber {
                delta: scale.value(),
            },
            Self::Cauchy(scale) => Loss::Cauchy {
                scale: scale.value() / 2.0_f64.sqrt(),
            },
        }
    }
}

/// Gauge constraint of a problem: what fixes the frame and the scale of the result.
///
/// Moving, rotating or uniformly scaling every pose and point together changes no residual, so
/// observations alone leave seven directions undetermined: three of position, three of
/// orientation and one of scale. Fixing them picks one solution out of a family of equally good
/// ones. The crate documentation's [choosing the gauge](crate#choosing-the-gauge) table says
/// which setup to use; this page says what the native adjuster holds and what it refuses.
/// *Fixed* blocks are the ones your masks keep constant; *held* blocks are free blocks the
/// native adjuster keeps at their start value to fix the gauge.
///
/// # Free gauge
///
/// With [`Gauge::Free`], fixed poses, fixed camera centers and fixed world points fix what they
/// can, and the native adjuster holds the rest at its starting value, so the returned frame and
/// scale follow the start:
///
/// - It holds an *anchor* pose. Among the poses that have observations, the anchor is the first
///   fixed pose, else the first that holds its center, else the first that holds its rotation,
///   else the first one. When no pose holds its center, or every held center is one point and
///   no pose holds its rotation, the anchor is held whole, rotation and center.
/// - When nothing fixes the scale, it holds the anchor's distance to the free camera farthest
///   from it. This baseline runs between body origins: a rig whose free poses all start at the
///   anchor's body origin, a body turning in place, has none, and the solve returns
///   [`SolveError::Unsupported`](crate::SolveError::Unsupported); give its cameras poses of their
///   own.
/// - Held centers that all lie on one line, with no pose holding its rotation, leave the rotation
///   about that line free, which no mask can hold: the solve returns `Unsupported`. Hold a
///   rotation, or a center off the line.
/// - Observed fixed world points (control points) set the frame themselves: with fixed
///   intrinsics and no fixed pose, no pose is held; with free intrinsics, the solve returns
///   `Unsupported` unless an observed pose is fixed.
///
/// # Rigs with fixed sensors
///
/// Fixed sensors are taken to set the scale when one pose is seen by two cameras whose lever arms
/// differ (a view without a sensor has its camera at the body origin), so no baseline is held.
/// That known distance reaches the scale only through the observations: points seen by both
/// cameras, or a body that turns while their lever arms are not parallel. Cameras that see no
/// common point, on a body that only translates or turns about a point in line with their lever
/// arms, leave the scale free; the report then reads
/// [`Observability::RankDeficient`](crate::Observability::RankDeficient), which the audit
/// rejects. Fix the scale of such a rig by holding one pose and the center of another, or with
/// control points.
///
/// # Rigs with free sensors
///
/// A rig is the set of poses and sensors that observed views link. When its sensors are free,
/// turning and moving every body of the rig by one rigid motion, and each mounting by the
/// opposite one, changes no camera, so six more directions stay open per rig. The two common
/// setups fix them:
///
/// - One fixed sensor, or one view seen without a sensor, whose camera is the body. Such a rig
///   is *referenced*: its poses' holds fix the world as cameras' do, and its free mountings come
///   back relative to that camera.
/// - Neither, and no held pose in the rig: the native adjuster holds the rig's lowest-index
///   observed sensor at its start, the same solve as with that sensor fixed; its other mountings
///   come back relative to it.
///
/// A held pose of a rig whose views all see through free sensors fixes nothing of the world, not
/// even the scale: it only ties that rig's body frame to a world fixed otherwise, by control
/// points off one line, the holds of referenced rigs, or a known trajectory (two or more fixed
/// poses of one rig). The native adjuster settles each such rig so that it holds exactly what is
/// left:
///
/// - A rig with one fixed pose holds nothing more when the world is fixed otherwise.
/// - When nothing else holds the world, the rig of the first held pose becomes the world's
///   anchor, as a pose does without sensors: its sensor is held, and that one held pose, made
///   whole, fixes the world. Another held pose in that rig is refused, since a held sensor would
///   tie its frame twice.
/// - A known trajectory holds nothing.
///
/// Two more holds leave fewer directions than a held sensor removes, so the native adjuster
/// refuses them with [`SolveError::Unsupported`](crate::SolveError::Unsupported), which names
/// the pose; fixing one sensor of the rig resolves either:
///
/// - a pose that holds only its rotation or only its center, outside the anchor's rig;
/// - a fixed pose next to control points that do not fix the world (fewer than three, or all on
///   one line).
///
/// A motion too poor to reveal the mountings, such as bodies that all turn about parallel axes,
/// reads as [`Observability::RankDeficient`](crate::Observability::RankDeficient) with the
/// sensors in [`SolveReport::rank_deficient_sensors`](crate::SolveReport::rank_deficient_sensors).
///
/// The choice is made on the problem each round solves, after the points it cannot adjust are
/// held out: a view seen directly whose points all leave does not count as a reference. A
/// reference is necessary, not sufficient: a view seen directly with two observations fixes only
/// part of the body frame, and the rank check of the solve's
/// [certificate](crate#accepting-a-result) reports the rest. A free lever arm is no
/// known distance: only fixed mountings set the scale, and the baseline the adjuster holds runs
/// between body origins, which a held mounting places, so mountings compared across solves that
/// hold different sensors differ by the scale.
///
/// # Fixed baseline
///
/// [`Gauge::FixedBaseline`] holds pose `first` at its input value, whatever its
/// [`PoseVariables`] say, and sets the distance between the centers of `first` and `second` to
/// `distance`, which gives the result a known scale. On a rig the distance is between body
/// origins, not camera centers. The native adjuster returns
/// [`SolveError::Unsupported`](crate::SolveError::Unsupported):
///
/// - When something else already sets the scale and `second`'s center is free, even at the
///   starting distance: a held camera center away from `first`'s, an observed control point, or
///   fixed sensors with different lever arms on one pose (these count even where the
///   observations leave their scale free). The requested distance would be a second scale that
///   biases the result; use [`Gauge::Free`] there.
/// - When `distance` differs from the starting distance, so the adjuster must first rescale the
///   whole start, and that would move something held: a pose other than `first` that holds its
///   center, a fixed world point, the lever arm of an observed view's fixed sensor, or a point it
///   quarantines and so leaves at its input position. The same holds when the two cameras share
///   one center. The lever arm of a free sensor, refined or held for its rig's body frame, starts
///   rescaled with the scene.
///
/// Far from the world origin, rounding can keep the solved distance from matching `distance`
/// closely enough, and the solve fails with a numerical error; express the scene near the origin.
///
/// The report's [`Observability`](crate::Observability) describes the camera system once the
/// gauge is fixed.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum Gauge {
    /// No constraint of its own: fixed poses, centers or world points fix what they can, and the
    /// native adjuster holds the rest at its starting value (see [free gauge](#free-gauge)).
    #[default]
    Free,
    /// Pose `first` anchors the gauge, and the distance between the centers of `first` and
    /// `second` is held at `distance` (see [fixed baseline](#fixed-baseline)).
    FixedBaseline {
        /// Index of the anchor pose in [`BundleProblem::poses`].
        first: usize,
        /// Index of the pose whose center distance to `first` is held; distinct from
        /// `first`.
        second: usize,
        /// Center-to-center distance in world units; finite and positive.
        distance: f64,
    },
}

/// The values of every block of a problem: what an adjuster refines and returns.
///
/// Start from [`BundleProblem::initial_state`], so the state has the problem's shape, and overwrite
/// the blocks the adjuster refines; [`Solution::try_new`](crate::Solution::try_new) checks the
/// state against the problem. The fields are public so they can be read and assigned, but a
/// state cannot be built as a struct literal, so later versions can add blocks.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct BundleState {
    /// World-to-camera poses, one per [`BundleProblem::poses`] entry.
    pub poses: Vec<WorldToCameraPose>,
    /// Camera intrinsics, one per [`BundleProblem::intrinsics`] entry.
    pub intrinsics: Vec<CameraIntrinsics>,
    /// World-frame points, one per [`BundleProblem::points`] entry.
    pub points: Vec<Point3<f64>>,
    /// Body-to-sensor transforms, one per [`BundleProblem::sensors`] entry.
    pub sensors: Vec<WorldToCameraPose>,
}

/// A checked bundle adjustment problem: the initial state, the views and observations that link
/// it, and the objective.
///
/// Construct one with [`BundleProblem::builder`]. A solve never changes the problem. The
/// objective is the [`ResidualSpace`], the [`RobustLoss`] and the [`Gauge`].
///
/// Each [`BundlePose`] is a physical world-to-camera pose, independent of lenses. Each
/// [`BundleView`] pairs a pose with the intrinsic block it is seen through, and each
/// [`BundleObservation`] selects its view and its world point by index, so several views can
/// share one pose while using different lenses. Distinct pose indices stay distinct even when
/// their initial values are equal. Observations form an ordered multiset: a repeated measurement
/// contributes a repeated term to the objective.
#[derive(Clone, Debug, PartialEq)]
pub struct BundleProblem {
    poses: Vec<BundlePose>,
    intrinsics: Vec<BundleIntrinsic>,
    views: Vec<BundleView>,
    points: Vec<BundlePoint>,
    observations: Vec<BundleObservation>,
    sensors: Vec<BundleSensor>,
    residual_space: ResidualSpace,
    robust_loss: RobustLoss,
    gauge: Gauge,
    /// Whether some observation is measured in each view, from the one pass `build` makes over
    /// the observations: the poses and intrinsic blocks a solve uses follow from the views.
    observed_views: Vec<bool>,
}

/// Unchecked parts of a [`BundleProblem`]; [`BundleProblemBuilder::build`] checks them.
#[derive(Clone, Debug)]
#[must_use = "a builder does nothing until `build` is called"]
pub struct BundleProblemBuilder {
    poses: Vec<BundlePose>,
    intrinsics: Vec<BundleIntrinsic>,
    views: Vec<BundleView>,
    points: Vec<BundlePoint>,
    observations: Vec<BundleObservation>,
    sensors: Vec<BundleSensor>,
    residual_space: ResidualSpace,
    robust_loss: RobustLoss,
    gauge: Gauge,
}

impl BundleProblemBuilder {
    /// Set the residual domain of every observation; [`ResidualSpace::Pixels`] by default.
    pub const fn with_residual_space(mut self, residual_space: ResidualSpace) -> Self {
        self.residual_space = residual_space;
        self
    }

    /// Set the robust loss; [`RobustLoss::Squared`] by default.
    pub const fn with_robust_loss(mut self, robust_loss: RobustLoss) -> Self {
        self.robust_loss = robust_loss;
        self
    }

    /// Set the gauge constraint; [`Gauge::Free`] by default.
    pub const fn with_gauge(mut self, gauge: Gauge) -> Self {
        self.gauge = gauge;
        self
    }

    /// Set the sensors that views can be seen through ([`BundleView::with_sensor`]); none by
    /// default.
    pub fn with_sensors(mut self, sensors: Vec<BundleSensor>) -> Self {
        self.sensors = sensors;
        self
    }

    /// Check every block, index and setting, and build the problem.
    ///
    /// Every check runs here, so the order of the `with_*` calls does not matter.
    ///
    /// # Errors
    ///
    /// The [`ProblemError`] of the first failed check: an empty list, an index out of range, a
    /// robust-loss scale in another unit than the residual space, or an invalid
    /// [`Gauge::FixedBaseline`].
    pub fn build(self) -> Result<BundleProblem, ProblemError> {
        let Self {
            poses,
            intrinsics,
            views,
            points,
            observations,
            sensors,
            residual_space,
            robust_loss,
            gauge,
        } = self;
        if poses.is_empty() {
            return Err(ProblemError::EmptyPoses);
        }
        if intrinsics.is_empty() {
            return Err(ProblemError::EmptyIntrinsics);
        }
        if views.is_empty() {
            return Err(ProblemError::EmptyViews);
        }
        if points.is_empty() {
            return Err(ProblemError::EmptyPoints);
        }
        if observations.is_empty() {
            return Err(ProblemError::EmptyObservations);
        }
        for (index, view) in views.iter().enumerate() {
            if let Some(sensor) = view.sensor
                && sensor >= sensors.len()
            {
                return Err(ProblemError::ViewSensorOutOfBounds {
                    view: index,
                    sensor,
                    sensor_count: sensors.len(),
                });
            }
            if view.pose >= poses.len() {
                return Err(ProblemError::ViewPoseOutOfBounds {
                    view: index,
                    pose: view.pose,
                    pose_count: poses.len(),
                });
            }
            if view.intrinsic >= intrinsics.len() {
                return Err(ProblemError::ViewIntrinsicOutOfBounds {
                    view: index,
                    intrinsic: view.intrinsic,
                    intrinsic_count: intrinsics.len(),
                });
            }
        }
        let mut observed_views = vec![false; views.len()];
        for (observation, value) in observations.iter().enumerate() {
            let Some(observed) = observed_views.get_mut(value.view) else {
                return Err(ProblemError::ObservationViewOutOfBounds {
                    observation,
                    view: value.view,
                    view_count: views.len(),
                });
            };
            *observed = true;
            if value.point >= points.len() {
                return Err(ProblemError::ObservationPointOutOfBounds {
                    observation,
                    point: value.point,
                    point_count: points.len(),
                });
            }
        }
        if let Some(scale) = robust_loss.scale()
            && scale.space() != residual_space
        {
            return Err(ProblemError::LossUnitMismatch);
        }
        match gauge {
            Gauge::FixedBaseline {
                first,
                second,
                distance,
            } => {
                if first >= poses.len() || second >= poses.len() {
                    return Err(ProblemError::GaugePoseOutOfBounds);
                }
                if first == second {
                    return Err(ProblemError::GaugeUsesOnePose);
                }
                if !distance.is_finite() || distance <= 0.0 {
                    return Err(ProblemError::InvalidBaselineDistance);
                }
            }
            Gauge::Free => {}
        }

        Ok(BundleProblem {
            poses,
            intrinsics,
            views,
            points,
            observations,
            sensors,
            residual_space,
            robust_loss,
            gauge,
            observed_views,
        })
    }
}

impl BundleProblem {
    /// Start a problem from its required blocks.
    ///
    /// The residual space, robust loss, gauge and sensors keep their defaults unless set on the
    /// returned builder. Nothing is checked until [`BundleProblemBuilder::build`].
    pub fn builder(
        poses: Vec<BundlePose>,
        intrinsics: Vec<BundleIntrinsic>,
        views: Vec<BundleView>,
        points: Vec<BundlePoint>,
        observations: Vec<BundleObservation>,
    ) -> BundleProblemBuilder {
        BundleProblemBuilder {
            poses,
            intrinsics,
            views,
            points,
            observations,
            sensors: Vec::new(),
            residual_space: ResidualSpace::Pixels,
            robust_loss: RobustLoss::default(),
            gauge: Gauge::default(),
        }
    }

    /// Pose blocks, indexed by [`BundleView::pose`].
    #[must_use]
    pub fn poses(&self) -> &[BundlePose] {
        &self.poses
    }

    /// Intrinsic blocks, indexed by [`BundleView::intrinsic`].
    #[must_use]
    pub fn intrinsics(&self) -> &[BundleIntrinsic] {
        &self.intrinsics
    }

    /// Views, indexed by [`BundleObservation::view`].
    #[must_use]
    pub fn views(&self) -> &[BundleView] {
        &self.views
    }

    /// Sensors, indexed by [`BundleView::sensor`]; empty without rigs.
    #[must_use]
    pub fn sensors(&self) -> &[BundleSensor] {
        &self.sensors
    }

    /// The view `observation` is measured in; [`BundleProblemBuilder::build`] checked its index.
    pub(crate) fn view_of(&self, observation: &BundleObservation) -> BundleView {
        self.views[observation.view]
    }

    /// The world-to-camera pose of every view, in view order, when the poses are `poses` and the
    /// sensors `sensors`, a state of this problem: its pose, or, through a sensor, the sensor
    /// composed with it. Formed once per evaluation, so an observation reads its view's pose
    /// without composing it. `Err` names the first view that has no such pose: its pose or sensor
    /// is missing from the state, or its composed center is not finite.
    pub(crate) fn view_poses(
        &self,
        poses: &[WorldToCameraPose],
        sensors: &[WorldToCameraPose],
    ) -> Result<Vec<WorldToCameraPose>, usize> {
        self.compose_views(|pose| poses.get(pose), |sensor| sensors.get(sensor))
    }

    /// The input world-to-camera pose of every view, as [`Self::view_poses`] forms them.
    pub(crate) fn input_view_poses(&self) -> Result<Vec<WorldToCameraPose>, usize> {
        self.compose_views(
            |pose| self.poses.get(pose).map(BundlePose::pose),
            |sensor| self.sensors.get(sensor).map(BundleSensor::body_to_sensor),
        )
    }

    fn compose_views<'p, 's>(
        &self,
        pose: impl Fn(usize) -> Option<&'p WorldToCameraPose>,
        sensor: impl Fn(usize) -> Option<&'s WorldToCameraPose>,
    ) -> Result<Vec<WorldToCameraPose>, usize> {
        self.views
            .iter()
            .enumerate()
            .map(|(index, view)| {
                let body = pose(view.pose).ok_or(index)?;
                match view.sensor {
                    None => Ok(body.clone()),
                    Some(mount) => sensor(mount)
                        .and_then(|mount| compose_sensor(mount, body))
                        .ok_or(index),
                }
            })
            .collect()
    }

    /// Whether some observation is seen through a sensor.
    #[cfg(feature = "faer")]
    pub(crate) fn has_observed_sensors(&self) -> bool {
        self.observed_views().any(|view| view.sensor.is_some())
    }

    /// The views some observation is measured in.
    #[cfg(feature = "faer")]
    pub(crate) fn observed_views(&self) -> impl Iterator<Item = BundleView> + '_ {
        self.views
            .iter()
            .zip(&self.observed_views)
            .filter_map(|(view, &observed)| observed.then_some(*view))
    }

    /// Whether some observation sees through each pose.
    #[cfg(feature = "faer")]
    pub(crate) fn observed_poses(&self) -> Vec<bool> {
        let mut observed = vec![false; self.poses.len()];
        for view in self.observed_views() {
            observed[view.pose] = true;
        }
        observed
    }

    /// Whether some observation sees through each intrinsic block.
    #[cfg(feature = "faer")]
    pub(crate) fn observed_intrinsics(&self) -> Vec<bool> {
        let mut observed = vec![false; self.intrinsics.len()];
        for view in self.observed_views() {
            observed[view.intrinsic] = true;
        }
        observed
    }

    /// The intrinsic block each observed pose is seen through, `None` for an unobserved pose,
    /// when the observed views of every pose share one; `None` when some observed pose is seen
    /// through two or more intrinsic blocks.
    #[cfg(feature = "faer")]
    pub(crate) fn pose_intrinsics(&self) -> Option<Vec<Option<usize>>> {
        let mut intrinsics = vec![None; self.poses.len()];
        for view in self.observed_views() {
            match intrinsics[view.pose] {
                Some(intrinsic) if intrinsic != view.intrinsic => return None,
                _ => intrinsics[view.pose] = Some(view.intrinsic),
            }
        }
        Some(intrinsics)
    }

    /// Point blocks, indexed by [`BundleObservation::point`].
    #[must_use]
    pub fn points(&self) -> &[BundlePoint] {
        &self.points
    }

    /// Observations, in input order. A repeated observation is not rejected: it adds its term to
    /// the objective again, weighting that measurement twice.
    #[must_use]
    pub fn observations(&self) -> &[BundleObservation] {
        &self.observations
    }

    /// Residual domain of every observation.
    #[must_use]
    pub const fn residual_space(&self) -> ResidualSpace {
        self.residual_space
    }

    /// Robust loss applied to every residual.
    #[must_use]
    pub const fn robust_loss(&self) -> RobustLoss {
        self.robust_loss
    }

    /// Gauge constraint.
    #[must_use]
    pub const fn gauge(&self) -> Gauge {
        self.gauge
    }

    /// The problem's initial values, the state an adjuster starts from and overwrites with what
    /// it refines before it builds its [`Solution`](crate::Solution).
    #[must_use]
    pub fn initial_state(&self) -> BundleState {
        BundleState {
            poses: self.poses.iter().map(|block| block.pose.clone()).collect(),
            intrinsics: self
                .intrinsics
                .iter()
                .map(|block| block.intrinsics.clone())
                .collect(),
            points: self.points.iter().map(|block| block.position).collect(),
            sensors: self
                .sensors
                .iter()
                .map(|block| block.body_to_sensor.clone())
                .collect(),
        }
    }

    /// This problem without the `dropped` points and their observations, optionally starting from
    /// a solution's state instead of this problem's initial state.
    ///
    /// Returns the restricted problem and, for each of its points, the index of that point here.
    #[cfg(feature = "faer")]
    pub(crate) fn without_points(
        &self,
        warm_start: Option<&crate::Solution>,
        dropped: &BTreeSet<usize>,
    ) -> Result<(Self, Vec<usize>), ProblemError> {
        // Each block keeps every setting and takes only its starting value from the warm start,
        // so a setting such as an intrinsic's certification is never reset to its default.
        let poses = self
            .poses
            .iter()
            .enumerate()
            .map(|(index, block)| BundlePose {
                pose: warm_start
                    .map_or(&block.pose, |solution| &solution.poses()[index])
                    .clone(),
                ..block.clone()
            })
            .collect();
        let intrinsics = self
            .intrinsics
            .iter()
            .enumerate()
            .map(|(index, block)| BundleIntrinsic {
                intrinsics: warm_start
                    .map_or(&block.intrinsics, |solution| &solution.intrinsics()[index])
                    .clone(),
                ..block.clone()
            })
            .collect();
        let mut new_index = vec![usize::MAX; self.points.len()];
        let mut kept = Vec::with_capacity(self.points.len().saturating_sub(dropped.len()));
        let mut points = Vec::with_capacity(kept.capacity());
        for (index, block) in self.points.iter().enumerate() {
            if dropped.contains(&index) {
                continue;
            }
            new_index[index] = kept.len();
            kept.push(index);
            let position = warm_start.map_or(block.position, |solution| solution.points()[index]);
            points.push(BundlePoint { position, ..*block });
        }
        let observations = self
            .observations
            .iter()
            .filter(|observation| new_index[observation.point] != usize::MAX)
            .map(|observation| BundleObservation {
                point: new_index[observation.point],
                ..*observation
            })
            .collect();
        let sensors = self
            .sensors
            .iter()
            .enumerate()
            .map(|(index, block)| BundleSensor {
                body_to_sensor: warm_start
                    .map_or(&block.body_to_sensor, |solution| &solution.sensors()[index])
                    .clone(),
                ..block.clone()
            })
            .collect();
        let restricted = Self::builder(poses, intrinsics, self.views.clone(), points, observations)
            .with_sensors(sensors)
            .with_residual_space(self.residual_space)
            .with_robust_loss(self.robust_loss)
            .with_gauge(self.gauge)
            .build()?;
        Ok((restricted, kept))
    }
}

/// Reason a [`BundleProblem`] or one of its blocks is rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ProblemError {
    /// The pose list is empty.
    #[error("bundle adjustment requires at least one pose")]
    EmptyPoses,
    /// The intrinsic list is empty.
    #[error("bundle adjustment requires at least one intrinsic")]
    EmptyIntrinsics,
    /// The view list is empty.
    #[error("bundle adjustment requires at least one view")]
    EmptyViews,
    /// The point list is empty.
    #[error("bundle adjustment requires at least one point")]
    EmptyPoints,
    /// The observation list is empty.
    #[error("bundle adjustment requires at least one observation")]
    EmptyObservations,
    /// A point has a non-finite coordinate.
    #[error("point coordinates must be finite")]
    NonFinitePoint,
    /// An observation has a non-finite pixel coordinate.
    #[error("observation pixels must be finite")]
    NonFiniteObservation,
    /// Intrinsics marked fixed ([`CameraIntrinsics::is_fixed`]) were given a variable mask.
    #[error("a fixed intrinsic cannot expose variable coordinates")]
    FixedIntrinsicIsVariable,
    /// A view references a missing pose.
    #[error("view {view} references pose {pose}, but only {pose_count} exist")]
    ViewPoseOutOfBounds {
        /// Index of the view.
        view: usize,
        /// Referenced pose index.
        pose: usize,
        /// Number of poses in the problem.
        pose_count: usize,
    },
    /// A view references a missing sensor.
    #[error("view {view} references sensor {sensor}, but only {sensor_count} exist")]
    ViewSensorOutOfBounds {
        /// Index of the view.
        view: usize,
        /// Referenced sensor index.
        sensor: usize,
        /// Number of sensors in the problem.
        sensor_count: usize,
    },
    /// A view references a missing intrinsic block.
    #[error("view {view} references intrinsic {intrinsic}, but only {intrinsic_count} exist")]
    ViewIntrinsicOutOfBounds {
        /// Index of the view.
        view: usize,
        /// Referenced intrinsic index.
        intrinsic: usize,
        /// Number of intrinsic blocks in the problem.
        intrinsic_count: usize,
    },
    /// An observation references a missing view.
    #[error("observation {observation} references view {view}, but only {view_count} exist")]
    ObservationViewOutOfBounds {
        /// Index of the observation.
        observation: usize,
        /// Referenced view index.
        view: usize,
        /// Number of views in the problem.
        view_count: usize,
    },
    /// An observation references a missing point.
    #[error("observation {observation} references point {point}, but only {point_count} exist")]
    ObservationPointOutOfBounds {
        /// Index of the observation.
        observation: usize,
        /// Referenced point index.
        point: usize,
        /// Number of points in the problem.
        point_count: usize,
    },
    /// The robust-loss scale unit does not match the problem's [`ResidualSpace`].
    #[error("robust-loss scale units do not match the problem residual space")]
    LossUnitMismatch,
    /// A [`Gauge::FixedBaseline`] pose index is out of range.
    #[error("fixed-baseline gauge references an out-of-range pose")]
    GaugePoseOutOfBounds,
    /// A [`Gauge::FixedBaseline`] names the same pose twice.
    #[error("fixed-baseline gauge requires two distinct poses")]
    GaugeUsesOnePose,
    /// A [`Gauge::FixedBaseline`] distance is not finite and positive.
    #[error("fixed-baseline distance must be finite and positive")]
    InvalidBaselineDistance,
}
