// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Brute-force feature matcher.
//!
//! Its teaching docs are on [`BruteForceMatcher`], where docs.rs shows them.

use crate::matching::{
    acceptance::{MatchAcceptance, NearestTwo, distance_key},
    distance::SquaredL2DistanceU8,
    matchers::base::{validate_database, validate_k, validate_queries},
    traits::DistanceMetric,
    types::{FilteredMatch, Match, MatcherError},
};

/// Exhaustive nearest-neighbor matcher: exact results, no index.
///
/// Compares each query against every database descriptor to find its exact
/// nearest neighbors. It keeps no state, so its functions are associated
/// functions, and image pairs can be matched in parallel.
///
/// # How it works
///
/// Exhaustive nearest neighbor search by computing distances to all database features.
/// Guarantees exact results but scales linearly with database size.
///
/// # Algorithm overview
///
/// ```text
/// ┌─────────────────────────────────────────────────────────────────────────────┐
/// │                        Brute-force feature matcher                          │
/// │                   Exact nearest neighbor via exhaustive search              │
/// └─────────────────────────────────────────────────────────────────────────────┘
///
///     Input: Query descriptor q ∈ ℝᵈ, Database D = {d₁, d₂, ..., dₙ}
///     Validate: D non-empty, one dimension d > 0 for D and every q
///
/// ┌───────────────────────────────────────────────────────────────────────────┐
/// │                        Query phase (per query)                            │
/// └───────────────────────────────────────────────────────────────────────────┘
///                                    │
///                                    ▼
///     ┌─────────────────────────────────────────────────────────────────────┐
///     │  1. Exhaustive distance computation                                 │
///     └─────────────────────────────────────────────────────────────────────┘
///                                    │
///         For each database descriptor dᵢ:
///           dist[i] = distance(q, dᵢ)   (e.g., L2, squared L2)
///
///         Complexity: O(n × d) where n = database size, d = dimension
///                                    │
///                                    ▼
///     ┌─────────────────────────────────────────────────────────────────────┐
///     │  2. Sort and select top-k                                           │
///     └─────────────────────────────────────────────────────────────────────┘
///                                    │
///         Select the k smallest distances, ties broken by index
///         Return them sorted ascending, with indices
///
///         Complexity: O(n + k log k) for k < n/4, otherwise O(n log n)
///
///     Output: k nearest neighbors with exact distances
/// ```
///
/// # Complexity
///
/// | Operation | Time Complexity | Space Complexity |
/// |-----------|-----------------|------------------|
/// | Query     | O(n × d)        | O(n)             |
///
/// Where n = database size, d = descriptor dimension.
///
/// # Performance characteristics
///
/// - Accuracy: exact nearest neighbors.
/// - Each query compares every database descriptor, so matching two images costs the product
///   of their descriptor counts; [`HnswMatcher`](crate::matching::HnswMatcher) searches an
///   index instead.
/// - It reads the descriptors where they are and keeps no copy.
///
/// # Examples
///
/// ```rust
/// use openmvg_features::matching::BruteForceMatcher;
/// use openmvg_features::matching::{MatcherError, SquaredL2Distance};
///
/// # fn run() -> Result<(), MatcherError> {
/// let database: [&[f32]; 2] = [&[0.0, 0.0], &[1.0, 1.0]];
/// let queries: [&[f32]; 1] = [&[0.1, 0.1]];
///
/// let matches = BruteForceMatcher::match_direct_slices(
///     SquaredL2Distance::new(),
///     &queries,
///     &database,
///     2
/// )?;
/// assert_eq!(matches[0][0].index(), 0);
/// # Ok(())
/// # }
/// # run().unwrap();
/// ```
#[derive(Debug, Clone, Copy)]
pub struct BruteForceMatcher;

impl BruteForceMatcher {
    /// Find the `k` nearest database descriptors of each query, nearest first.
    ///
    /// Both queries and database are `&[&[T]]`, so callers holding fixed-size
    /// arrays can pass slices without copying descriptor elements. Distances are in the metric's
    /// units, and ties go to the lower database index.
    ///
    /// # Errors
    ///
    /// The checks run in the order of [`HnswMatcher::build`](crate::matching::HnswMatcher::build)
    /// followed by [`HnswMatcher::query_batch`](crate::matching::HnswMatcher::query_batch), and
    /// give the same errors:
    ///
    /// - [`MatcherError::EmptyFeatures`] for an empty database or a zero dimension,
    ///   [`MatcherError::DimensionMismatch`] for ragged rows, and
    ///   [`MatcherError::InvalidDescriptor`] for a row the metric rejects;
    /// - then an empty batch of queries returns an empty result, whatever `k`;
    /// - then [`MatcherError::InvalidK`] unless `k` is between 1 and the database size;
    /// - then, per query, [`MatcherError::EmptyQuery`], [`MatcherError::DimensionMismatch`] for a
    ///   length other than the database's, and [`MatcherError::InvalidQuery`] for values the
    ///   metric rejects.
    pub fn match_direct_slices<T, D: DistanceMetric<T>>(
        distance_metric: D,
        queries: &[&[T]],
        database: &[&[T]],
        k: usize,
    ) -> Result<Vec<Vec<Match>>, MatcherError> {
        let (count, dimension) = validate_database(database.iter().copied(), &distance_metric)?;
        if queries.is_empty() {
            return Ok(Vec::new());
        }
        validate_k(k, count)?;
        validate_queries(queries, dimension, &distance_metric)?;
        Ok(queries
            .iter()
            .map(|query| nearest_k(query, database, k, &distance_metric))
            .collect())
    }

    /// Exact matching of 128-byte descriptors with Lowe's ratio on squared L2
    /// distances; `ratio` is in ordinary L2 units.
    ///
    /// Each descriptor pair is compared once, updating the two nearest
    /// neighbors in both directions, and the SIMD kernel is selected once per
    /// query. Returns no matches for an invalid ratio or when
    /// [`MatchAcceptance::can_match`] rejects the descriptor counts.
    pub fn match_exact_u8(
        query: &[[u8; 128]],
        database: &[[u8; 128]],
        ratio: f32,
        acceptance: MatchAcceptance,
    ) -> Vec<FilteredMatch> {
        if !acceptance.can_match(query.len(), database.len()) {
            return Vec::new();
        }
        let metric = SquaredL2DistanceU8::new();
        let mut backward = acceptance.backward_scan(database.len());
        let mut forward = Vec::with_capacity(query.len());
        for (query_index, descriptor) in query.iter().enumerate() {
            forward.push(metric.fold_distances(
                descriptor,
                database.iter().map(|target| target.as_slice()),
                NearestTwo::EMPTY,
                |mut nearest, target_index, distance| {
                    // Byte squared-L2 distances are integers below 2^24, exact in f32.
                    let distance = distance as u32;
                    nearest.consider(distance, target_index);
                    if let Some(reverse) = backward.get_mut(target_index) {
                        reverse.consider(distance, query_index);
                    }
                    nearest
                },
            ));
        }
        acceptance.select_scans(&forward, &backward, ratio, true)
    }
}

// ============================================================================
// Exhaustive search of one query
// ============================================================================

/// A database index and its distance to the query.
type Candidate = (usize, f32);

#[inline]
fn is_valid_distance(distance: f32) -> bool {
    distance.is_finite() && distance >= 0.0
}

#[inline]
fn compare_distance_index(left: &Candidate, right: &Candidate) -> std::cmp::Ordering {
    let distance_order = if left.1 == right.1 {
        std::cmp::Ordering::Equal
    } else {
        left.1.total_cmp(&right.1)
    };
    distance_order.then_with(|| left.0.cmp(&right.0))
}

/// The `k` nearest database descriptors of one validated query, nearest first.
fn nearest_k<T, D: DistanceMetric<T>>(
    query: &[T],
    database: &[&[T]],
    k: usize,
    distance_metric: &D,
) -> Vec<Match> {
    if k == 2 {
        return find_2nn(query, database.iter().copied(), distance_metric);
    }
    let distances = compute_all_distances(query, database.iter().copied(), distance_metric);
    sort_and_truncate_matches(distances, k)
}

/// Keep the best `k` distances in deterministic `(distance, index)` order.
///
/// Uses partial selection when k is small relative to the total count:
/// for k < n/4, select_nth_unstable + sort is O(n + k*log(k)); for larger k,
/// a full sort is O(n*log(n)).
fn retain_top_k_distances(distances: &mut Vec<Candidate>, k: usize) {
    let k = k.min(distances.len());
    if k == 0 {
        distances.clear();
    } else if k < distances.len() / 4 {
        distances.select_nth_unstable_by(k - 1, compare_distance_index);
        distances.truncate(k);
        distances.sort_unstable_by(compare_distance_index);
    } else {
        distances.sort_unstable_by(compare_distance_index);
        distances.truncate(k);
    }
}

/// Sort and truncate matches by distance.
fn sort_and_truncate_matches(mut distances: Vec<Candidate>, k: usize) -> Vec<Match> {
    retain_top_k_distances(&mut distances, k);
    distances
        .into_iter()
        .map(|(idx, distance)| Match::new_unchecked(idx, distance))
        .collect()
}

/// Distances to all database descriptors, without the invalid ones.
fn compute_all_distances<'a, T: 'a, D: DistanceMetric<T>>(
    query: &[T],
    features: impl ExactSizeIterator<Item = &'a [T]>,
    distance_metric: &D,
) -> Vec<Candidate> {
    let capacity = features.len();
    distance_metric.fold_distances(
        query,
        features,
        Vec::with_capacity(capacity),
        |mut distances, index, distance| {
            if is_valid_distance(distance) {
                distances.push((index, distance));
            }
            distances
        },
    )
}

/// Find the 2 nearest neighbors with zero per-query allocation.
///
/// Tracks best and second-best inline as it scans all features, with the tie rule of
/// [`NearestTwo`]. Returns a `Vec<Match>` of length 2 (or 1 if only 1 feature, or 0 if empty),
/// sorted by distance ascending (best first).
fn find_2nn<'a, T: 'a, D: DistanceMetric<T>>(
    query: &[T],
    features: impl IntoIterator<Item = &'a [T]>,
    distance_metric: &D,
) -> Vec<Match> {
    let mut nearest = NearestTwo::EMPTY;
    distance_metric.fold_distances(query, features, (), |(), index, distance| {
        if is_valid_distance(distance) {
            nearest.consider(distance_key(distance), index);
        }
    });
    [nearest.best, nearest.second]
        .into_iter()
        .take_while(|&candidate| candidate != NearestTwo::EMPTY.best)
        .map(|(key, index)| Match::new_unchecked(index, f32::from_bits(key)))
        .collect()
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matching::distance::L2Distance;
    use crate::matching::matchers::as_slices;

    #[test]
    fn test_direct_matching() {
        let database = vec![
            vec![1.0f32, 2.0, 3.0],
            vec![4.0f32, 5.0, 6.0],
            vec![1.1f32, 2.1, 3.1],
        ];

        let queries = vec![vec![1.0f32, 2.0, 3.0], vec![4.0f32, 5.0, 6.0]];

        let results = BruteForceMatcher::match_direct_slices(
            L2Distance::new(),
            &as_slices(&queries),
            &as_slices(&database),
            2,
        )
        .unwrap();

        assert_eq!(results.len(), 2);
        assert_eq!(results[0][0].index, 0);
        assert!(results[0][0].distance < 0.001);
        assert_eq!(results[0][1].index, 2);
        assert_eq!(results[1][0].index, 1);
    }

    #[test]
    fn overflowing_float_descriptors_are_rejected() {
        assert!(matches!(
            BruteForceMatcher::match_direct_slices(
                L2Distance::new(),
                &[&[0.0, 0.0]],
                &[&[f32::MAX, 0.0], &[0.0, 0.0]],
                1,
            ),
            Err(MatcherError::InvalidDescriptor { index: 0 })
        ));
        assert!(matches!(
            BruteForceMatcher::match_direct_slices(
                L2Distance::new(),
                &[&[f32::MAX, 0.0]],
                &[&[0.0, 0.0], &[1.0, 1.0]],
                1,
            ),
            Err(MatcherError::InvalidQuery)
        ));
    }

    #[test]
    fn top_k_search_ranks_all_distances() {
        let features = [
            vec![1.0f32, 2.0, 3.0],
            vec![4.0f32, 5.0, 6.0],
            vec![7.0f32, 8.0, 9.0],
        ];
        let query = vec![1.0f32, 2.0, 3.0];
        let distances = compute_all_distances(
            &query,
            features.iter().map(Vec::as_slice),
            &L2Distance::new(),
        );
        assert_eq!(distances.len(), 3);
        assert_eq!(distances[0].0, 0);
        assert!(distances[0].1 < 0.001);

        let matches = sort_and_truncate_matches(distances, 2);
        assert_eq!(matches.len(), 2);
        assert_eq!(matches[0].index, 0);
        assert!(matches[0].distance < 0.001);
    }

    #[test]
    fn top_k_ordering_and_ties_are_deterministic() {
        let mut distances = vec![(3, 1.0), (1, 1.0), (2, 0.5), (0, 1.0)];
        retain_top_k_distances(&mut distances, 3);

        assert_eq!(distances, vec![(2, 0.5), (0, 1.0), (1, 1.0)]);

        let mut zeros = vec![(2, -0.0), (1, 0.0), (0, 0.0)];
        retain_top_k_distances(&mut zeros, 2);
        assert_eq!(
            zeros.iter().map(|&(index, _)| index).collect::<Vec<_>>(),
            [0, 1]
        );
    }

    #[test]
    fn non_finite_distances_are_never_ranked() {
        let features = [vec![f32::NAN], vec![2.0], vec![1.0]];
        let database = as_slices(&features);
        let query = vec![0.0];
        let metric = L2Distance::new();

        let all = compute_all_distances(&query, database.iter().copied(), &metric);
        let matches = sort_and_truncate_matches(all, 3);
        assert_eq!(matches.len(), 2);
        assert_eq!(matches[0].index, 2);
        assert_eq!(matches[1].index, 1);
        assert_eq!(nearest_k(&query, &database, 3, &metric), matches);
        assert_eq!(nearest_k(&query, &database, 2, &metric), matches);
    }

    /// The two-nearest scan and the full sort rank alike, bit for bit, on distances full of ties.
    #[test]
    fn two_nearest_scan_agrees_with_the_full_sort() {
        let mut state = 11_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 61) as u8
        };
        let rows: Vec<Vec<u8>> = (0..64).map(|_| (0..3).map(|_| next()).collect()).collect();
        let floats: Vec<Vec<f32>> = rows
            .iter()
            .map(|row| row.iter().map(|&value| f32::from(value) * 0.1).collect())
            .collect();
        let (bytes, floats) = (as_slices(&rows), as_slices(&floats));
        for query in 0..rows.len() {
            for (scan, sorted) in [
                (
                    find_2nn(bytes[query], bytes.iter().copied(), &SquaredL2DistanceU8),
                    sort_and_truncate_matches(
                        compute_all_distances(
                            bytes[query],
                            bytes.iter().copied(),
                            &SquaredL2DistanceU8,
                        ),
                        2,
                    ),
                ),
                (
                    find_2nn(floats[query], floats.iter().copied(), &L2Distance),
                    sort_and_truncate_matches(
                        compute_all_distances(floats[query], floats.iter().copied(), &L2Distance),
                        2,
                    ),
                ),
            ] {
                let bits = |matches: &[Match]| -> Vec<(usize, u32)> {
                    matches
                        .iter()
                        .map(|m| (m.index, m.distance.to_bits()))
                        .collect()
                };
                assert_eq!(bits(&scan), bits(&sorted), "query {query}");
            }
        }
    }

    #[test]
    fn exact_u8_matching_agrees_with_generic_search_and_acceptance() {
        let mut state = 7_u64;
        let mut next_byte = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 56) as u8
        };
        let database: Vec<[u8; 128]> = (0..31)
            .map(|_| std::array::from_fn(|_| next_byte()))
            .collect();
        let mut query: Vec<[u8; 128]> = database[..12]
            .iter()
            .map(|descriptor| descriptor.map(|value| value.saturating_add(next_byte() % 4)))
            .collect();
        // A closer copy of target 5: one-way keeps both queries, reciprocal
        // only the closer one.
        query[6] = database[5].map(|value| value.saturating_add(1));
        query.push(std::array::from_fn(|_| next_byte()));

        let slices_q: Vec<&[u8]> = query.iter().map(|d| d.as_slice()).collect();
        let slices_db: Vec<&[u8]> = database.iter().map(|d| d.as_slice()).collect();
        let forward = BruteForceMatcher::match_direct_slices(
            SquaredL2DistanceU8::new(),
            &slices_q,
            &slices_db,
            2,
        )
        .unwrap();
        for (acceptance, expected_len) in [
            (MatchAcceptance::Reciprocal, 11),
            (MatchAcceptance::OneWay, 12),
        ] {
            let expected = acceptance
                .filter_squared(&forward, 0.8, |targets| {
                    let rows: Vec<&[u8]> = targets.iter().map(|&t| slices_db[t]).collect();
                    BruteForceMatcher::match_direct_slices(
                        SquaredL2DistanceU8::new(),
                        &rows,
                        &slices_q,
                        2,
                    )
                })
                .unwrap();
            assert_eq!(expected.len(), expected_len, "{acceptance:?}");
            assert_eq!(
                BruteForceMatcher::match_exact_u8(&query, &database, 0.8, acceptance),
                expected
            );
        }
        assert!(
            BruteForceMatcher::match_exact_u8(&query, &database, 1.0, MatchAcceptance::OneWay)
                .is_empty()
        );
    }
}
