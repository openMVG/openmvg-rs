// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `testdata/projection.json` (§10, Appendix A): each `cameras` row maps to its Core camera,
//! which reproduces the expected pixel within 1e-9 px, or rejects the point when the
//! expected pixel is null.

use nalgebra::Vector3;
use openmvg_core::camera::CameraModel;
use serde_json::Value;

use crate::mapping::cameras::camera_from_row;
use crate::mapping::columns::{Rows, TableBuilder};

/// Appendix A's tolerance.
const TOLERANCE_PX: f64 = 1e-9;

fn number(value: &Value) -> f64 {
    value.as_f64().unwrap()
}

#[test]
fn core_cameras_reproduce_the_projection_vectors() {
    let Some(root) = crate::format::conformance::testdata() else {
        return;
    };
    let cases: Vec<Value> =
        serde_json::from_slice(&std::fs::read(root.join("projection.json")).unwrap()).unwrap();
    assert!(!cases.is_empty(), "projection.json lists no case");

    // One `cameras` row per case, built from the JSON camera exactly as stored.
    let field = |name: &str| -> Vec<Option<f64>> {
        cases
            .iter()
            .map(|case| case["camera"].get(name).map(number))
            .collect()
    };
    let int = |name: &str| -> Vec<i32> {
        cases
            .iter()
            .map(|case| i32::try_from(case["camera"][name].as_i64().unwrap()).unwrap())
            .collect()
    };
    let models: Vec<Option<String>> = cases
        .iter()
        .map(|case| Some(case["camera"]["model"].as_str().unwrap().to_owned()))
        .collect();
    let table = TableBuilder::new("cameras", cases.len())
        .int64("id", (0..cases.len() as i64).collect())
        .nullable_string("model", &models)
        .int32("width", int("width"))
        .int32("height", int("height"))
        .nullable_double("fx", field("fx"))
        .nullable_double("fy", field("fy"))
        .nullable_double("cx", field("cx"))
        .nullable_double("cy", field("cy"))
        .nullable_double("k1", field("k1"))
        .nullable_double("k2", field("k2"))
        .nullable_double("k3", field("k3"))
        .nullable_double("k4", field("k4"))
        .nullable_double("p1", field("p1"))
        .nullable_double("p2", field("p2"))
        .build()
        .unwrap();
    let rows = Rows::new(&table);

    let mut failures = Vec::new();
    for (row, case) in cases.iter().enumerate() {
        let camera = camera_from_row(&rows, row).unwrap();
        let point = case["point"].as_array().unwrap();
        let point = Vector3::new(number(&point[0]), number(&point[1]), number(&point[2]));
        let found = camera.project(&point).ok().map(|pixel| [pixel.x, pixel.y]);
        let want = case["pixel"]
            .as_array()
            .map(|pixel| [number(&pixel[0]), number(&pixel[1])]);
        let agrees = match (found, want) {
            (Some(found), Some(want)) => {
                (found[0] - want[0]).abs() <= TOLERANCE_PX
                    && (found[1] - want[1]).abs() <= TOLERANCE_PX
            }
            (None, None) => true,
            _ => false,
        };
        if !agrees {
            failures.push(format!(
                "{} {point:?}: expected {want:?}, found {found:?}",
                case["camera"]["model"]
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
