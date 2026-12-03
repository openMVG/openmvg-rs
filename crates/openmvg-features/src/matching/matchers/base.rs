// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The input checks every matcher runs, so that one input gives one error whichever matcher
//! reads it.
//!
//! A matcher checks the database first, then returns an empty result for an empty batch of
//! queries, then checks `k`, then the queries. Within a descriptor, the length comes before the
//! values, because a metric may judge the values by the length.

use crate::matching::{traits::DistanceMetric, types::MatcherError};

/// Check a database and return its descriptor count and dimension.
///
/// It needs at least one row, a nonzero dimension shared by every row, and values the metric
/// accepts. Rows are checked in order, and the first bad one decides the error.
pub(crate) fn validate_database<'f, T: 'f, D: DistanceMetric<T>>(
    rows: impl IntoIterator<Item = &'f [T]>,
    metric: &D,
) -> Result<(usize, usize), MatcherError> {
    let mut rows = rows.into_iter().peekable();
    let dimension = rows.peek().map_or(0, |row| row.len());
    if dimension == 0 {
        return Err(MatcherError::EmptyFeatures);
    }
    let mut count = 0;
    for row in rows {
        if row.len() != dimension {
            return Err(MatcherError::DimensionMismatch {
                expected: dimension,
                actual: row.len(),
            });
        }
        if !metric.is_valid_descriptor(row) {
            return Err(MatcherError::InvalidDescriptor { index: count });
        }
        count += 1;
    }
    Ok((count, dimension))
}

/// Check every query against the database `dimension`, in order.
pub(crate) fn validate_queries<T, D: DistanceMetric<T>>(
    queries: &[&[T]],
    dimension: usize,
    metric: &D,
) -> Result<(), MatcherError> {
    for &query in queries {
        if query.is_empty() {
            return Err(MatcherError::EmptyQuery);
        }
        if query.len() != dimension {
            return Err(MatcherError::DimensionMismatch {
                expected: dimension,
                actual: query.len(),
            });
        }
        if !metric.is_valid_descriptor(query) {
            return Err(MatcherError::InvalidQuery);
        }
    }
    Ok(())
}

/// Check that `k` is between 1 and the database size `count`.
pub(crate) fn validate_k(k: usize, count: usize) -> Result<(), MatcherError> {
    if k == 0 || k > count {
        return Err(MatcherError::InvalidK { k });
    }
    Ok(())
}
