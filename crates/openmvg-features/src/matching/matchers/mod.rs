// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Feature matcher implementations.
//!
//! This module is the one public path for the concrete matchers and their
//! configuration types; the implementation submodules are private.

mod base;
mod brute_force;
mod hnsw;

pub use brute_force::BruteForceMatcher;
pub use hnsw::{HnswConfig, HnswMatcher};

/// Borrow owned test descriptors as the slice batch the matcher APIs take.
#[cfg(test)]
pub(crate) fn as_slices<T>(features: &[Vec<T>]) -> Vec<&[T]> {
    features.iter().map(Vec::as_slice).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matching::{Match, MatcherError, SquaredL2Distance};

    type Outcome = Result<Vec<Vec<Match>>, MatcherError>;
    /// Name, queries, database, k and the expected outcome, written as `Debug` prints it.
    type Case<'a> = (&'a str, &'a [&'a [f32]], &'a [&'a [f32]], usize, &'a str);

    /// HNSW reached through `build` then `query_batch`, and `query_single` for one query.
    fn hnsw(queries: &[&[f32]], database: &[&[f32]], k: usize) -> Vec<Outcome> {
        let mut index = HnswMatcher::<f32, SquaredL2Distance>::new();
        let batch = index
            .build(database)
            .and_then(|()| index.query_batch(queries, k));
        let mut outcomes = vec![batch];
        if let [query] = queries {
            let single = index
                .build(database)
                .and_then(|()| index.query_single(query, k));
            outcomes.push(single.map(|matches| vec![matches]));
        }
        outcomes
    }

    /// One input gives one error, whichever matcher and entry point reads it.
    #[test]
    fn every_matcher_rejects_bad_input_with_the_same_error() {
        let good: &[&[f32]] = &[&[0.0, 0.0], &[1.0, 1.0], &[2.0, 2.0]];
        let nan = f32::NAN;
        let cases: [Case; 13] = [
            (
                "empty database",
                &[&[0.0, 0.0]],
                &[],
                1,
                "Err(EmptyFeatures)",
            ),
            (
                "zero dimension",
                &[&[0.0, 0.0]],
                &[&[]],
                1,
                "Err(EmptyFeatures)",
            ),
            (
                "ragged database",
                &[&[0.0, 0.0]],
                &[&[0.0, 0.0], &[1.0]],
                1,
                "Err(DimensionMismatch { expected: 2, actual: 1 })",
            ),
            (
                "NaN in the database",
                &[&[0.0, 0.0]],
                &[&[0.0, 0.0], &[nan, 1.0]],
                1,
                "Err(InvalidDescriptor { index: 1 })",
            ),
            (
                "the database before the batch",
                &[],
                &[&[0.0, 0.0], &[1.0]],
                1,
                "Err(DimensionMismatch { expected: 2, actual: 1 })",
            ),
            ("empty batch, any k", &[], good, 0, "Ok([])"),
            ("empty query", &[&[]], good, 1, "Err(EmptyQuery)"),
            (
                "wrong length",
                &[&[0.0, 0.0, 0.0]],
                good,
                1,
                "Err(DimensionMismatch { expected: 2, actual: 3 })",
            ),
            (
                "NaN in a query",
                &[&[nan, 0.0]],
                good,
                1,
                "Err(InvalidQuery)",
            ),
            (
                "wrong length and NaN",
                &[&[nan, 0.0, 0.0]],
                good,
                1,
                "Err(DimensionMismatch { expected: 2, actual: 3 })",
            ),
            ("k zero", &[&[0.0, 0.0]], good, 0, "Err(InvalidK { k: 0 })"),
            (
                "k above the database",
                &[&[0.0, 0.0]],
                good,
                4,
                "Err(InvalidK { k: 4 })",
            ),
            (
                "k before the queries",
                &[&[nan]],
                good,
                0,
                "Err(InvalidK { k: 0 })",
            ),
        ];
        for (name, queries, database, k, expected) in cases {
            let brute_force =
                BruteForceMatcher::match_direct_slices(SquaredL2Distance, queries, database, k);
            assert_eq!(format!("{brute_force:?}"), expected, "brute force: {name}");
            for outcome in hnsw(queries, database, k) {
                assert_eq!(format!("{outcome:?}"), expected, "HNSW: {name}");
            }
        }
    }
}
