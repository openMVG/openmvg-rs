// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Read-only views over the workspace stores: features, matches, and models.

use crate::two_view::{GeometricModel, PairMatches};
use crate::workspace::pair_graph::PairGraph;
use crate::workspace::store::SparseStore;
use crate::{PairId, ViewId, ViewPair};
use openmvg_features::model::ExtractedFeatures;

/// Read-only view over feature results keyed by image id.
///
/// ```
/// # #[cfg(feature = "unstable-internals")]
/// # {
/// use openmvg_sfm::unstable::SparseStore;
/// use openmvg_sfm::unstable::FeaturesView;
/// use openmvg_sfm::ViewId;
///
/// let store = SparseStore::new(2);
/// let view = FeaturesView::new(&store);
/// assert_eq!(view.slot_count(), 2);
/// assert!(view.get(ViewId::new(0)).is_none());
/// # }
/// ```
#[derive(Debug, Clone, Copy)]
pub struct FeaturesView<'a> {
    store: &'a SparseStore<ExtractedFeatures>,
}

/// Read-only view over pair matches keyed by stable view-pair identity.
#[derive(Debug, Clone, Copy)]
pub struct MatchesView<'a> {
    store: &'a SparseStore<PairMatches>,
    #[cfg_attr(not(feature = "unstable-internals"), allow(dead_code))]
    pair_graph: &'a PairGraph,
}

#[cfg_attr(not(feature = "unstable-internals"), allow(dead_code))]
impl<'a> FeaturesView<'a> {
    /// Wrap a per-view feature store.
    pub fn new(store: &'a SparseStore<ExtractedFeatures>) -> Self {
        Self { store }
    }

    /// Slot count of the underlying store, one per view.
    pub fn slot_count(self) -> usize {
        self.store.slot_count()
    }

    /// Number of populated slots.
    pub fn populated_count(self) -> usize {
        self.store.populated_count()
    }

    /// Whether no slot is populated.
    pub fn is_empty(self) -> bool {
        self.populated_count() == 0
    }

    /// Features of `view`; `None` when not extracted yet or the ID is out of range.
    pub fn get(self, view: ViewId) -> Option<&'a ExtractedFeatures> {
        self.store.get(view.index())
    }

    /// Views that have features, in increasing view-ID order.
    pub fn iter(self) -> impl Iterator<Item = (ViewId, &'a ExtractedFeatures)> {
        self.store
            .iter_populated()
            .map(|(index, features)| (ViewId::new(index), features))
    }
}

#[cfg_attr(not(feature = "unstable-internals"), allow(dead_code))]
impl<'a> MatchesView<'a> {
    pub(crate) fn new(store: &'a SparseStore<PairMatches>, pair_graph: &'a PairGraph) -> Self {
        Self { store, pair_graph }
    }

    /// Slot count of the underlying store, one per pair-graph pair.
    pub fn slot_count(self) -> usize {
        self.store.slot_count()
    }

    /// Number of populated slots.
    pub fn populated_count(self) -> usize {
        self.store.populated_count()
    }

    /// Whether no slot is populated.
    pub fn is_empty(self) -> bool {
        self.populated_count() == 0
    }

    /// Matches of `pair`; `None` when the pair is not in the graph or not matched yet.
    pub fn get(self, pair: ViewPair) -> Option<&'a PairMatches> {
        let pair_id = self.pair_graph.pair_id(pair.first(), pair.second())?;
        self.get_by_id(pair_id)
    }

    /// Matched pairs in canonical pair order.
    pub fn iter(self) -> impl Iterator<Item = (ViewPair, &'a PairMatches)> {
        self.store.iter_populated().filter_map(|(index, matches)| {
            self.pair_graph
                .pair(PairId::new(index))
                .map(|pair| (pair, matches))
        })
    }

    pub(crate) fn get_by_id(self, pair: PairId) -> Option<&'a PairMatches> {
        self.store.get(pair.index())
    }
}

/// Read-only view over verified two-view geometric models keyed by stable view-pair identity.
#[derive(Debug, Clone, Copy)]
pub struct PairModelsView<'a> {
    store: &'a SparseStore<GeometricModel>,
    #[cfg_attr(not(feature = "unstable-internals"), allow(dead_code))]
    pair_graph: &'a PairGraph,
}

#[cfg_attr(not(feature = "unstable-internals"), allow(dead_code))]
impl<'a> PairModelsView<'a> {
    pub(crate) fn new(store: &'a SparseStore<GeometricModel>, pair_graph: &'a PairGraph) -> Self {
        Self { store, pair_graph }
    }

    /// Slot count of the underlying store, one per pair-graph pair.
    pub fn slot_count(self) -> usize {
        self.store.slot_count()
    }

    /// Number of populated slots.
    pub fn populated_count(self) -> usize {
        self.store.populated_count()
    }

    /// Whether no slot is populated.
    pub fn is_empty(self) -> bool {
        self.populated_count() == 0
    }

    /// Model of `pair`; `None` when the pair is not in the graph or not verified.
    pub fn get(self, pair: ViewPair) -> Option<&'a GeometricModel> {
        let pair_id = self.pair_graph.pair_id(pair.first(), pair.second())?;
        self.get_by_id(pair_id)
    }

    /// Verified pairs in canonical pair order.
    pub fn iter(self) -> impl Iterator<Item = (ViewPair, &'a GeometricModel)> {
        self.store.iter_populated().filter_map(|(index, model)| {
            self.pair_graph
                .pair(PairId::new(index))
                .map(|pair| (pair, model))
        })
    }

    pub(crate) fn get_by_id(self, pair: PairId) -> Option<&'a GeometricModel> {
        self.store.get(pair.index())
    }
}
