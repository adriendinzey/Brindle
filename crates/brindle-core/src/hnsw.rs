//! In-memory HNSW (Hierarchical Navigable Small World) graph — Brindle's ANN
//! index core. Pure Rust over `&[f32]`; no Postgres dependencies, so it's
//! unit-testable and benchmarkable on its own.
//!
//! Node ids are dense `usize` assigned in insertion order. Neighbor lists live in
//! `links[node][layer]`. Distances come from [`Metric`] (smaller = nearer).
//!
//! Build follows Malkov & Yashunin (<https://arxiv.org/abs/1603.09320>): random
//! level assignment, greedy descent, per-layer beam search, and the diversity
//! heuristic for neighbor selection. Pruning maintains a per-layer degree cap, so
//! edges are bidirectional *at insertion* but a later prune may drop one side —
//! the maintained invariant is the degree cap, not strict symmetry.
//!
//! Search is optionally *predicate-aware* ([`Hnsw::search_filtered`]): a node
//! that fails the predicate is never returned, but is still traversed as a
//! bridge to its own neighbors, so a selective filter cannot strand the matching
//! nodes behind non-matching ones.
//!
//! The degree caps scale with an edge-density multiplier `gamma` (γ) following
//! ACORN (<https://arxiv.org/abs/2403.04871>): a graph built with γ > 1 keeps
//! ~`m·γ` neighbors per node, so the subgraph of nodes surviving a selective
//! predicate stays navigable. γ = 1 is a standard HNSW.

use std::cmp::{Ordering, Reverse};
use std::collections::hash_map::Entry;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

use crate::distance::{dot, l2_distance, DistanceError};
use crate::filter::{AttrValue, Predicate};
use crate::vector::{cmp_distance, is_nearer, Metric};

pub mod build;

/// Errors from index operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HnswError {
    /// A vector's length didn't match the index dimensionality.
    DimensionMismatch { expected: usize, got: usize },
    /// An empty vector was supplied.
    EmptyVector,
    /// An operation referenced a node id that doesn't exist.
    UnknownNode { id: usize },
    /// The graph is full: node ids are 32-bit, so it cannot grow further.
    NodeLimitReached { limit: usize },
    /// A vector had more components than a graph can carry.
    DimensionTooLarge { got: usize, max: usize },
}

impl std::fmt::Display for HnswError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HnswError::DimensionMismatch { expected, got } => {
                write!(
                    f,
                    "vector dimension mismatch: expected {expected}, got {got}"
                )
            }
            HnswError::EmptyVector => write!(f, "vector must not be empty"),
            HnswError::UnknownNode { id } => write!(f, "unknown node id: {id}"),
            HnswError::NodeLimitReached { limit } => {
                write!(
                    f,
                    "graph is full: {limit} nodes is the ceiling for 32-bit ids"
                )
            }
            HnswError::DimensionTooLarge { got, max } => {
                write!(f, "vector has {got} dimensions, the maximum is {max}")
            }
        }
    }
}

impl std::error::Error for HnswError {}

impl From<DistanceError> for HnswError {
    fn from(e: DistanceError) -> Self {
        match e {
            DistanceError::DimensionMismatch { left, right } => HnswError::DimensionMismatch {
                expected: left,
                got: right,
            },
        }
    }
}

/// Build/query parameters.
#[derive(Debug, Clone, Copy)]
pub struct HnswParams {
    /// Neighbors per node on upper layers before γ scaling (layer 0 uses `2*m`;
    /// [`HnswParams::gamma`] multiplies both caps).
    pub m: usize,
    /// Candidate-pool size during build (larger = better graph, slower build).
    pub ef_construction: usize,
    /// Edge-density multiplier (ACORN's γ): degree caps scale to `m·γ` (layer 0
    /// to `2m·γ`) so the graph stays navigable for predicates down to selectivity
    /// ~`1/γ`. `1.0` builds a standard HNSW; non-finite values are treated as 1,
    /// finite values clamp to `[1, MAX_GAMMA]`. Density costs ~γ× link memory
    /// and superlinearly more build time (neighbor selection compares a γ-sized
    /// candidate pool against γ-sized neighbor lists).
    pub gamma: f32,
    /// Distance metric.
    pub metric: Metric,
    /// PRNG seed for reproducible level assignment.
    pub seed: u64,
}

impl HnswParams {
    /// Upper bound for [`HnswParams::gamma`]. Selectivity down to 0.1% needs
    /// γ ≈ 1000, so 1024 covers the documented use cases while keeping the
    /// γ-scaled degree caps (and the allocations sized from them) bounded.
    pub const MAX_GAMMA: f32 = 1024.0;

    /// Largest `m` a graph may declare. Matches the ceiling enforced when an
    /// index is created, so no index that exists can fail to decode.
    pub const MAX_M: usize = 128;

    /// Ceiling on the layer-0 degree cap `2·m·γ`.
    ///
    /// `m` and `γ` are each bounded, but it is their *product* that sizes link
    /// storage, and on the decode path both arrive inside the payload. Fixed
    /// stride means a node reserves its full cap whether or not it uses it, so
    /// this is the number that turns a small blob into a large allocation. The
    /// same ceiling is enforced when an index is created.
    pub const MAX_LAYER0_DEGREE: usize = 2048;

    /// Largest dimensionality a graph may declare.
    ///
    /// The decode reads each node's vector through a scratch buffer sized from
    /// this field, before anything relates it to how many bytes the payload
    /// actually holds — so without a ceiling an 85-byte blob can ask the
    /// allocator for gigabytes, and a failed allocation aborts the process
    /// rather than raising an error a session can catch. Matches the limit the
    /// SQL vector type enforces on input, so no vector that can be stored can
    /// fail to decode.
    pub const MAX_DIM: usize = 16_000;

    /// Ceiling on a graph's top layer. Levels are drawn geometrically, so even
    /// at the smallest permitted `m` the chance of reaching this is ~2⁻⁶⁴: a
    /// payload claiming more is corrupt, and each extra layer a node claims
    /// reserves another stride of link slots.
    pub const MAX_LAYER: usize = 64;
}

impl Default for HnswParams {
    fn default() -> Self {
        Self {
            m: 16,
            ef_construction: 64,
            gamma: 1.0,
            metric: Metric::L2,
            seed: 0x9E37_79B9_7F4A_7C15,
        }
    }
}

/// A scored candidate `(distance, node id)`. Ordered by distance, with `NaN`
/// last, then by id for deterministic tie-breaking.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Cand {
    dist: f32,
    id: NodeRef,
}

impl Eq for Cand {}
impl Ord for Cand {
    fn cmp(&self, other: &Self) -> Ordering {
        cmp_distance(self.dist, other.dist).then(self.id.cmp(&other.id))
    }
}
impl PartialOrd for Cand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// What one search spent.
///
/// Search under a predicate is bounded deliberately — it may walk through nodes
/// it can never return, and something has to stop that — so the bounds are part
/// of the contract, not an implementation detail. These are the counters they
/// are stated in, so a test can assert the cost of a query and not only its
/// answer.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SearchCost {
    /// Vector distances computed: the dominant per-node cost, and the one that
    /// scales with dimensionality.
    pub distances: usize,
    /// Nodes popped from a frontier and expanded.
    pub expansions: usize,
    /// Non-matching nodes enqueued purely to route through them, out of the
    /// detour allowance. The ones that lead under a broad filter are not counted.
    pub detours: usize,
}

/// What a walk that takes one row of each vector has met.
struct Spread {
    /// The [`fingerprint`]s of the vectors it has results for.
    met: HashSet<u64>,
    vector: Vec<f32>,
    /// How many more copies of those it may go through. Some lead only to other copies, such
    /// as those that were in the table before anything else. It is no smaller for a small
    /// `ef`, because how many there are has nothing to do with that.
    repeats: usize,
}

impl Spread {
    fn new(ef: usize) -> Self {
        Self {
            met: HashSet::new(),
            vector: Vec::new(),
            repeats: ef.max(64),
        }
    }

    /// Whether `node` is the first with its vector.
    fn is_new<S: GraphStore>(&mut self, store: &S, node: NodeRef) -> Result<bool, S::Error> {
        store.load_vector(node, &mut self.vector)?;
        Ok(self.met.insert(fingerprint(&self.vector)))
    }
}

/// The budgets one filtered search threads through its layers, and what it has
/// spent so far.
///
/// The expansion allowance is a total for the whole search, and the detour
/// allowance is one per phase — the descent gets one, the bottom layer another
/// (see [`Traversal::refill_detours`]). Neither is *per layer*: a per-layer
/// allowance would multiply by a layer count that grows with the graph. Both are
/// sized from the caller's `ef_search`, so one knob still governs the
/// recall/latency trade — but as separate multiples of it, because the width of
/// the result beam and the distance a search must cover to *find* results
/// answer different questions.
/// Tying them together is what left a matching region a few dozen hops away
/// unreachable at any sane `ef_search`.
struct Traversal {
    /// Remaining allowance for enqueueing non-matching nodes when a filtered
    /// expansion turns up no matching neighbor at all. Bounds the fallback, so
    /// a predicate nothing satisfies finishes promptly instead of sweeping the
    /// graph.
    detours: usize,
    /// Remaining allowance for expanding nodes on the filtered path.
    ///
    /// The detour allowance alone does not bound the search: a node that
    /// *matches* but is tombstoned never triggers a detour, yet can never fill
    /// the result heap either, and a filtered search deliberately keeps going
    /// while that heap is under-filled. A graph whose every match is deleted
    /// would therefore be walked end to end. This is the bound that holds
    /// whatever the predicate does.
    ///
    /// It bounds the predicate-aware layer searches, which is not the whole of a
    /// query: the descent's navigation half admits every live node, matching or
    /// not, and draws on no allowance, and an unfiltered layer search has this
    /// same missing stop condition when nothing is admissible. That is
    /// unreachable while any live row exists — navigation admits every live node
    /// whatever the predicate says — and shows up only with the whole table
    /// tombstoned, where plain unfiltered search has always had it too.
    expansions: usize,
    cost: SearchCost,
    /// For an insert, the distance of the new row from itself, so of each copy of it.
    own: Option<f32>,
}

impl Traversal {
    /// Detour allowance, as a multiple of `ef`.
    ///
    /// Measured on a 10 000-node graph whose filter selects regions the query
    /// is not in: 1× answers recall@10 of 0.93 at 5% selectivity and 0.67 at
    /// 1%, 4× answers 1.00 and 0.90. It buys that for nothing on an
    /// uncorrelated filter — recall and cost there are identical at 1× and 4×,
    /// to the distance — because a detour is only ever charged where two hops
    /// turn up no match at all, which there is almost nowhere. What it does
    /// cost is ~3× on a predicate nothing satisfies (175 expansions per query
    /// at 1×, 559 at 4×), a bill that stays flat in the size of the graph
    /// either way.
    const DETOURS_PER_EF: usize = 4;

    /// Expansion allowance, as a multiple of `ef`.
    ///
    /// Loose enough to be slack in every case measured — a correlated 5% filter
    /// expands ~335 nodes at the default `ef`, an uncorrelated one ~80 — and
    /// tight enough to hold the one case the detour allowance cannot bound.
    const EXPANSIONS_PER_EF: usize = 16;

    fn for_ef(ef: usize) -> Self {
        Self {
            detours: ef.saturating_mul(Self::DETOURS_PER_EF),
            expansions: ef.saturating_mul(Self::EXPANSIONS_PER_EF),
            cost: SearchCost::default(),
            own: None,
        }
    }

    /// State for a search that never filters: it draws on no allowance, so it
    /// is given none.
    fn unfiltered() -> Self {
        Self {
            detours: 0,
            expansions: 0,
            cost: SearchCost::default(),
            own: None,
        }
    }

    /// State for the search an insert makes. `own` is the row's distance from itself.
    fn inserting(own: f32) -> Self {
        Self {
            own: Some(own),
            ..Self::unfiltered()
        }
    }

    /// Hand the bottom layer its own detour allowance, independent of whatever
    /// the descent spent.
    ///
    /// The two spend detours on different jobs — finding a region that matches,
    /// then searching inside it — and the descent's job is the one with no
    /// natural limit, since a probe that finds nothing keeps looking. Sharing
    /// one pot lets it arrive at layer 0 empty, which is exactly the query that
    /// most needs a fallback there: measured on a 100 000-node graph with 18
    /// matching rows, one pot returned no rows at all where two return some.
    ///
    /// Two allowances of the same size rather than one larger one, because it
    /// is the *split* that matters, not the total — and the total stays two
    /// fixed multiples of `ef`, so it is still flat in the size of the graph.
    fn refill_detours(&mut self, ef: usize) {
        self.detours = ef.saturating_mul(Self::DETOURS_PER_EF);
    }

    /// Allow as much again, for a layer that has to be walked again. That happens at most
    /// twice, so the total still does not grow with the graph.
    fn refill(&mut self, ef: usize) {
        self.refill_detours(ef);
        self.expansions = ef.saturating_mul(Self::EXPANSIONS_PER_EF);
    }
}

/// The mutable state of one layer's beam search: every node already considered,
/// the frontier still to expand (nearest first), and the result set (farthest
/// first, capped at `ef`).
///
/// Frontier membership and result membership are deliberately separate: a
/// tombstoned or non-matching node may route the search without ever being
/// eligible to come back as an answer.
///
/// It also carries the [`Traversal`] the whole search shares, since every step
/// that touches the beam also draws on an allowance or moves a counter.
struct Beam<'t> {
    visited: HashSet<NodeRef>,
    frontier: BinaryHeap<Reverse<Cand>>,
    results: BinaryHeap<Cand>,
    ef: usize,
    /// Nodes expanded without spending a detour, with their distance.
    ///
    /// An expansion that found a matching neighbour has no reason to bridge out
    /// of its own neighbourhood — until the walk ends with the result heap
    /// unfilled, which means the matching subgraph it was walking was a
    /// fragment. These are where it can try again.
    ///
    /// Kept scored rather than as bare ids because the rescue spends a bounded
    /// allowance and should spend it nearest the query first: frontier pops are
    /// not monotonic once anything has bridged, so the order they arrive in is
    /// not distance order.
    deferred: Vec<Cand>,
    /// Set when one row of each vector is enough: those met so far.
    spread: Option<Spread>,
    /// Set for a filtered walk of the bottom layer.
    guides: Option<Guides>,
    tr: &'t mut Traversal,
}

/// The rows nearest the query that a filtered walk has met, matching or not. Under a broad
/// filter they lead the walk even if they do not match.
///
/// A walk that expands only matching rows never meets a row that only others link to, and
/// may not get from one cluster to the next. A selective filter gets round that by
/// bridging, which goes on until it has seen `m` matches. Under a broad one the first list
/// has about that many.
struct Guides {
    /// Nearest first, and at most `most`.
    nearest: Vec<Guide>,
    most: usize,
    /// How many rows were in the lists read so far, and how many of those match.
    listed: usize,
    matching: usize,
    /// Rows that do not match and were not near enough to lead, or not for long.
    left_out: Vec<NodeRef>,
}

struct Guide {
    cand: Cand,
    /// Whether it does not match and has yet to be expanded. One that matches waits in the
    /// frontier.
    waiting: bool,
}

impl Guides {
    /// How many there are. Closing in on the query and finding the last rows next to it
    /// takes few, and the vectors read for each are what they cost. Clustered rows are found
    /// as well with 16, and uniform ones are not.
    const MOST: usize = 24;

    /// A filter is broad if one row in this many matches, of those the walk has seen. Under
    /// a more selective one a list has few matches, so bridging does look past them, and
    /// most of the vectors a guide has read are of no use.
    const BROAD: usize = 7;

    /// A search with a small `ef` is meant to be a short one, so it gets fewer.
    fn new(ef: usize) -> Self {
        let most = ef.min(Self::MOST);
        Self {
            nearest: Vec::with_capacity(most + 1),
            most,
            listed: 0,
            matching: 0,
            left_out: Vec::new(),
        }
    }

    /// Whether a row at `dist` is among the nearest. One as far away as the last is not, or
    /// the rows of an identical crowd would go on taking each other's place.
    fn is_near(&self, dist: f32) -> bool {
        self.nearest.len() < self.most
            || (self.nearest.last()).is_some_and(|last| is_nearer(dist, last.cand.dist))
    }

    /// Take in a row that was just scored.
    fn meet(&mut self, cand: Cand, waiting: bool) {
        let mut out = Some(Guide { cand, waiting });
        if self.is_near(cand.dist) {
            let at = self.nearest.partition_point(|g| g.cand < cand);
            self.nearest.extend(out.take());
            self.nearest[at..].rotate_right(1);
            if self.nearest.len() > self.most {
                out = self.nearest.pop();
            }
        }
        self.left_out
            .extend(out.filter(|g| g.waiting).map(|g| g.cand.id));
    }

    /// Whether to read the vectors of rows in `cand`'s list that do not match.
    fn follow(&self, cand: Cand) -> bool {
        let is_among = (self.nearest.last()).is_some_and(|last| cand <= last.cand);
        is_among && self.matching * Self::BROAD >= self.listed
    }

    /// The nearest guide that has yet to be expanded, if it is nearer than `other`.
    fn next_before(&mut self, other: Option<&Cand>) -> Option<Cand> {
        let next = self.nearest.iter_mut().find(|g| g.waiting)?;
        if other.is_some_and(|other| *other < next.cand) {
            return None;
        }
        next.waiting = false;
        Some(next.cand)
    }
}

impl<'t> Beam<'t> {
    fn new(ef: usize, tr: &'t mut Traversal) -> Self {
        Self {
            visited: HashSet::with_capacity(ef.max(1) * 8),
            frontier: BinaryHeap::new(),
            results: BinaryHeap::new(),
            ef,
            deferred: Vec::new(),
            spread: None,
            guides: None,
            tr,
        }
    }

    /// Take the nearest node that is still to be expanded.
    #[inline]
    fn next(&mut self) -> Option<Cand> {
        if let Some(guides) = &mut self.guides {
            let guide = guides.next_before(self.frontier.peek().map(|Reverse(c)| c));
            if guide.is_some() {
                return guide;
            }
        }
        self.frontier.pop().map(|Reverse(c)| c)
    }

    /// Distance of the farthest result held. `NaN`, which nothing is farther
    /// than, while none are: infinity would not do, because a node with no
    /// distance of its own is beyond even that, and a search that starts at one
    /// would end there.
    #[inline]
    fn farthest(&self) -> f32 {
        self.results.peek().map_or(f32::NAN, |x| x.dist)
    }

    /// Queue `cand` for expansion, recording it as a result only when
    /// `admissible`.
    #[inline]
    fn push(&mut self, cand: Cand, admissible: bool) {
        self.frontier.push(Reverse(cand));
        if admissible {
            self.results.push(cand);
            if self.results.len() > self.ef {
                self.results.pop();
            }
        }
    }
}

#[inline]
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

/// Uniform `f64` in `[0, 1)` from the 53 high bits.
#[inline]
fn next_f64(state: &mut u64) -> f64 {
    (xorshift64(state) >> 11) as f64 / ((1u64 << 53) as f64)
}

/// One level draw: the geometric distribution HNSW assigns levels from, with
/// normalizer `ml`, advancing `state`. Shared by the in-memory graph and
/// [`GraphParams::draw_level`] so a stored index continues the exact sequence an
/// in-memory build would.
fn level_from(state: &mut u64, ml: f64) -> usize {
    let mut r = next_f64(state);
    if r <= 0.0 {
        r = f64::MIN_POSITIVE;
    }
    (-r.ln() * ml).floor() as usize
}

/// A node's identity as the storage layer hands it to the algorithm: an opaque
/// handle the core never interprets. The in-memory graph passes its dense
/// `usize` ids through it; a paged store packs a `(block, offset)` address into
/// it. `u64` so either fits, and so a visited set can hash it directly.
pub type NodeRef = u64;

/// A ranked search result: `(distance, node)` pairs, nearest first.
pub type Ranking = Vec<(f32, NodeRef)>;

/// The build parameters and derived degree caps a [`GraphStore`] surfaces to the
/// generic search and insert, so neither reaches into a concrete graph's fields.
///
/// The caps are recomputed from `m`/`gamma` by one function, so a stored graph
/// and a fresh one can never disagree about them.
#[derive(Debug, Clone, Copy)]
pub struct GraphParams {
    pub metric: Metric,
    pub m: usize,
    /// Degree cap above layer 0.
    pub m_cap: usize,
    /// Degree cap at layer 0.
    pub m0_cap: usize,
    pub ef_construction: usize,
    /// Component count, fixed by the first indexed vector; 0 while empty.
    pub dim: usize,
}

impl GraphParams {
    /// The degree cap for `layer`: layer 0 is denser than the layers above it.
    #[inline]
    fn max_degree(&self, layer: usize) -> usize {
        if layer == 0 {
            self.m0_cap
        } else {
            self.m_cap
        }
    }

    /// The degree cap for `layer`, for a store sizing a neighbor list.
    #[inline]
    pub fn degree_cap(&self, layer: usize) -> usize {
        self.max_degree(layer)
    }

    /// Draw the next node's level from `rng`, advancing it — the same draw the
    /// in-memory graph makes, with the level normalizer derived from `m` by the
    /// same function, so a store that persists `rng` continues the sequence a
    /// build started.
    pub fn draw_level(&self, rng: &mut u64) -> usize {
        let (_, _, _, ml, _) = Hnsw::derived_params(self.m, 1.0);
        level_from(rng, ml)
    }

    /// Build `GraphParams` from the scalars a metapage stores, recomputing the
    /// derived degree caps from `m`/`gamma` through the one shared function so a
    /// loaded index and a freshly built one cannot disagree about them
    /// (docs/STORAGE.md § 3.2).
    pub fn derive(
        metric: Metric,
        m: usize,
        ef_construction: usize,
        gamma: f32,
        dim: usize,
    ) -> Self {
        let (_, m_cap, m0_cap, _, _) = Hnsw::derived_params(m, gamma);
        Self {
            metric,
            m,
            m_cap,
            m0_cap,
            ef_construction,
            dim,
        }
    }
}

/// Read access to an HNSW graph, whatever stores it.
///
/// The generic search ([`search_generic`]) and insert ([`insert_into`]) are
/// written once over this trait and run over both the in-memory arrays (their
/// unit tests and benchmarks) and buffer pages (the index in Postgres). Nothing
/// here names a buffer, a page or a relation, so the core stays Postgres-free.
///
/// [`GraphStore::distance`] returns a number rather than lending out a `&[f32]`
/// deliberately: a paged store pins a page, computes the distance against its
/// bytes in place, and unpins before returning, so a buffer pin never outlives
/// the call. Callers pass scratch buffers (`out`) in for the same reason — to
/// keep the distance path allocation-free.
pub trait GraphStore {
    /// The store's own error type, bounded by `From<HnswError>` because the
    /// generic algorithm rejects an empty vector or a dimension mismatch on its
    /// own account, before it ever reaches the store.
    type Error: From<HnswError>;

    fn params(&self) -> GraphParams;

    /// The entry point and its layer (the graph's top layer), or `None` when the
    /// graph is empty.
    fn entry(&self) -> Option<(NodeRef, usize)>;

    fn is_deleted(&self, node: NodeRef) -> Result<bool, Self::Error>;

    /// Replace `out` with `node`'s neighbors at `layer`.
    fn neighbors(
        &self,
        node: NodeRef,
        layer: usize,
        out: &mut Vec<NodeRef>,
    ) -> Result<(), Self::Error>;

    /// [`GraphStore::neighbors`], and in `verdicts` whether each of them
    /// satisfies `predicate`, in the same order.
    ///
    /// For a store that keeps attribute values beside the list, and so can
    /// answer without visiting the neighbors. One that cannot leaves `verdicts`
    /// empty, as this default does, and the search asks [`GraphStore::attrs`]
    /// about each node it needs to.
    fn neighbors_with_verdicts(
        &self,
        node: NodeRef,
        layer: usize,
        _predicate: &Predicate,
        out: &mut Vec<NodeRef>,
        verdicts: &mut Vec<bool>,
    ) -> Result<(), Self::Error> {
        verdicts.clear();
        self.neighbors(node, layer, out)
    }

    /// Distance from `query` to `node`'s vector, in the metric's internal form.
    fn distance(&self, query: &[f32], node: NodeRef) -> Result<f32, Self::Error>;

    /// [`GraphStore::distance`], and whether `node` is deleted if reading its
    /// vector showed that too.
    ///
    /// For a store that keeps the two together, so that the search need not read
    /// the node again to learn whether it may be returned. One that keeps them
    /// apart leaves the second `None`, as this default does, and the search asks
    /// [`GraphStore::is_deleted`] about each node near enough to keep.
    fn distance_and_tombstone(
        &self,
        query: &[f32],
        node: NodeRef,
    ) -> Result<(f32, Option<bool>), Self::Error> {
        Ok((self.distance(query, node)?, None))
    }

    /// [`GraphStore::distance_and_tombstone`] under `metric`, which need not be the
    /// graph's own.
    ///
    /// Inserting asks for it under inner product, where rows are linked by L2 as well.
    /// This default copies the vector out first. A store that can measure it in place
    /// should.
    fn distance_under(
        &self,
        metric: Metric,
        query: &[f32],
        node: NodeRef,
    ) -> Result<(f32, Option<bool>), Self::Error> {
        let mut vector = Vec::new();
        self.load_vector(node, &mut vector)?;
        let dist = metric.distance(query, &vector).map_err(HnswError::from)?;
        Ok((dist, None))
    }

    /// Copy `node`'s vector into `out`, for when it must outlive a page pin — the
    /// neighbor-selection heuristic compares candidates to each other, so it
    /// needs one node's vector held while distances to others are computed.
    fn load_vector(&self, node: NodeRef, out: &mut Vec<f32>) -> Result<(), Self::Error>;

    /// Replace `out` with `node`'s attribute row (empty if it has none).
    fn attrs(&self, node: NodeRef, out: &mut Vec<AttrValue>) -> Result<(), Self::Error>;
}

/// Write access, for building and inserting. Split from [`GraphStore`] so a
/// read-only scan need not name a mutable store.
pub trait GraphStoreMut: GraphStore {
    /// What the boundary stores beside a node that the core never reads — a heap
    /// TID for the paged store, `()` for the in-memory one.
    type Payload;

    /// Draw the next node's level from the index's persistent PRNG, advancing it.
    fn next_level(&mut self) -> Result<usize, Self::Error>;

    /// Reserve a node at `level` with its vector, attribute row and payload, plus
    /// an empty neighbor list per layer. On return the node exists and nothing
    /// references it yet.
    fn add_node(
        &mut self,
        level: usize,
        vector: &[f32],
        attrs: &[AttrValue],
        payload: Self::Payload,
    ) -> Result<NodeRef, Self::Error>;

    /// Replace `node`'s neighbor list at `layer`. The only edge-write primitive:
    /// adding a back-edge and pruning a full list are both this call.
    fn set_neighbors(
        &mut self,
        node: NodeRef,
        layer: usize,
        neighbors: &[NodeRef],
    ) -> Result<(), Self::Error>;

    /// Make `node` the entry point at `level`. Only ever raises the top layer.
    fn set_entry(&mut self, node: NodeRef, level: usize) -> Result<(), Self::Error>;

    /// Set or clear a node's tombstone.
    fn set_deleted(&mut self, node: NodeRef, deleted: bool) -> Result<(), Self::Error>;
}

/// In-memory HNSW graph.
pub struct Hnsw {
    metric: Metric,
    m: usize,
    gamma: f32,
    /// γ-scaled degree cap for upper layers (γ = 1 ⇒ `m`).
    m_cap: usize,
    /// γ-scaled degree cap for layer 0 (γ = 1 ⇒ `2m`).
    m0_cap: usize,
    ef_construction: usize,
    ml: f64,
    dim: usize,
    seed: u64,
    /// Node count. Kept explicitly because `vectors` is now flat, so its length
    /// no longer identifies the node count when `dim` is 0.
    n: usize,
    // Invariant: node ids index `vectors`, `layer_base`, `attrs` and `deleted` in
    // parallel, and nodes are never removed (delete only tombstones), so every id
    // stored in `links` or `entry_point` stays valid for all of them. This is what
    // makes the raw indexing on the search/insert paths panic-free.
    //
    // Storage is flat: `vectors` holds every node's components end to end, strided
    // by `dim`, and neighbor lists live in fixed-width slots rather than in a
    // `Vec` per node per layer. Rebuilding a nested shape cost one allocation per
    // node per layer on every load, which dominated the decode.
    vectors: Vec<f32>,
    /// Prefix sum of per-node layer counts, `n + 1` entries: node `id` owns
    /// layers `layer_base[id] .. layer_base[id + 1]`. Both a node's layer count
    /// and its slot offset derive from this, so neither needs its own array.
    layer_base: Vec<u32>,
    /// Live neighbor count per (node, layer), indexed by `layer_base[id] + layer`.
    link_counts: Vec<u32>,
    /// Neighbor ids in fixed-width slots. A layer's width is its degree cap plus
    /// one: `insert` appends before pruning, so a list is transiently one over.
    ///
    /// Slots past a layer's live count hold **unspecified** bytes — pruning
    /// shortens a list without clearing what it left behind, and a decoded graph
    /// zero-fills instead. Only `neighbors` defines the graph's value; comparing
    /// this array raw would see differences that carry no meaning.
    links: Vec<u32>,
    /// Filterable attribute rows parallel to `vectors`, keyed by node id and set
    /// at insert time. Empty for nodes inserted without attributes; consulted by
    /// predicate-aware traversal, never by graph construction.
    attrs: Vec<Vec<AttrValue>>,
    /// Tombstone flags parallel to `vectors`; deleted nodes route but never return.
    deleted: Vec<bool>,
    entry_point: Option<usize>,
    max_layer: usize,
    rng: u64,
}

/// Summarizes the graph instead of dumping vectors and adjacency lists — a
/// derived `Debug` would materialize gigabytes for a production-sized index.
impl std::fmt::Debug for Hnsw {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Hnsw")
            .field("len", &self.len())
            .field("dim", &self.dim)
            .field("metric", &self.metric)
            .field("m", &self.m)
            .field("max_layer", &self.max_layer)
            .field("entry_point", &self.entry_point)
            .finish_non_exhaustive()
    }
}

impl Hnsw {
    /// γ-scaled degree caps, the level normalizer, and the ef floor, derived
    /// from `m` and a raw `gamma`. `gamma` is clamped to `[1, MAX_GAMMA]`
    /// (non-finite ⇒ 1). One definition shared by construction and decoding so
    /// the two can't drift. Returns `(gamma, m_cap, m0_cap, ml, ef_floor)`.
    fn derived_params(m: usize, gamma: f32) -> (f32, usize, usize, f64, usize) {
        // γ below 1 would only thin the graph (defeating its purpose) and an
        // unbounded γ would blow the degree caps up into absurd allocation
        // sizes, so non-finite values mean "no densification" and finite ones
        // clamp.
        let gamma = if gamma.is_finite() {
            gamma.clamp(1.0, HnswParams::MAX_GAMMA)
        } else {
            1.0
        };
        let m_cap = (m as f32 * gamma).round() as usize;
        let m0_cap = ((m * 2) as f32 * gamma).round() as usize;
        // Level assignment stays tied to the base `m`: γ densifies within layers
        // without reshaping the hierarchy.
        let ml = 1.0 / (m as f64).ln();
        // A γ-dense layer-0 list only fills if the build pool supplies that many
        // candidates; without densification keep the historical `m` floor so
        // existing builds reproduce exactly.
        let ef_floor = if gamma > 1.0 { m0_cap } else { m };
        (gamma, m_cap, m0_cap, ml, ef_floor)
    }

    /// Create an empty index. `m` is clamped to ≥ 2 and `gamma` to ≥ 1;
    /// dimensionality is fixed by the first inserted vector.
    pub fn new(params: HnswParams) -> Self {
        let m = params.m.max(2);
        let (gamma, m_cap, m0_cap, ml, ef_floor) = Self::derived_params(m, params.gamma);
        let seed = if params.seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            params.seed
        };
        Self {
            metric: params.metric,
            m,
            gamma,
            m_cap,
            m0_cap,
            ef_construction: params.ef_construction.max(ef_floor),
            ml,
            dim: 0,
            seed,
            n: 0,
            vectors: Vec::new(),
            layer_base: vec![0],
            link_counts: Vec::new(),
            links: Vec::new(),
            attrs: Vec::new(),
            deleted: Vec::new(),
            entry_point: None,
            max_layer: 0,
            rng: seed,
        }
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn metric(&self) -> Metric {
        self.metric
    }

    /// Neighbors per node on upper layers, after the `>= 2` clamp
    /// [`Hnsw::new`] applies. Layer 0 and γ scaling are derived from it.
    pub fn m(&self) -> usize {
        self.m
    }

    /// Build-time candidate pool, after [`Hnsw::new`] raised it to the graph's
    /// degree-cap floor — so it can exceed the requested value.
    pub fn ef_construction(&self) -> usize {
        self.ef_construction
    }

    /// Edge-density multiplier in effect, after clamping to
    /// `[1, HnswParams::MAX_GAMMA]`.
    pub fn gamma(&self) -> f32 {
        self.gamma
    }

    /// The PRNG seed the graph was built with (stored in the metapage).
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// The live PRNG state, advanced by each insert. Persisting it lets a
    /// restart continue the same level-assignment sequence.
    pub fn rng_state(&self) -> u64 {
        self.rng
    }

    /// Filterable attribute row stored for `id`, in the order it was inserted.
    /// An unknown id or an attribute-free node yields an empty slice (so a
    /// predicate over a missing column simply doesn't match — never panics).
    #[inline]
    pub fn attrs(&self, id: usize) -> &[AttrValue] {
        self.attrs.get(id).map(Vec::as_slice).unwrap_or(&[])
    }

    #[inline]
    fn max_degree(&self, layer: usize) -> usize {
        if layer == 0 {
            self.m0_cap
        } else {
            self.m_cap
        }
    }

    /// Width of one neighbor slot run. One over the degree cap, because `insert`
    /// appends a neighbor and only then prunes back to the cap.
    /// Largest node count the `u32` ids and layer offsets can address.
    pub const MAX_NODES: usize = u32::MAX as usize;

    #[inline]
    fn slot_width(&self, layer: usize) -> usize {
        self.max_degree(layer) + 1
    }

    /// Layers node `id` participates in. Public so a storage layer can lay the
    /// node out across pages (one neighbor chunk per layer).
    #[inline]
    pub fn levels(&self, id: usize) -> usize {
        (self.layer_base[id + 1] - self.layer_base[id]) as usize
    }

    /// Start of node `id`'s slot run in `links`. Every earlier node contributed
    /// one layer-0 run plus one upper-layer run per level above 0, and
    /// `layer_base[id] - id` is exactly that count of upper layers.
    #[inline]
    fn link_base(&self, id: usize) -> usize {
        let upper = self.layer_base[id] as usize - id;
        id * self.slot_width(0) + upper * self.slot_width(1)
    }

    /// Start of node `id`'s slots for `layer`.
    #[inline]
    fn layer_slot(&self, id: usize, layer: usize) -> usize {
        let within = if layer == 0 {
            0
        } else {
            self.slot_width(0) + (layer - 1) * self.slot_width(1)
        };
        self.link_base(id) + within
    }

    /// The stored vector for `id`, borrowed from the flat backing store.
    ///
    /// Panics on an out-of-range id, unlike [`Hnsw::attrs`]: every caller here
    /// has one from the graph itself, and silently returning an empty slice
    /// would turn a bookkeeping bug into a wrong distance.
    #[inline]
    pub fn vector(&self, id: usize) -> &[f32] {
        let start = id * self.dim;
        &self.vectors[start..start + self.dim]
    }

    /// Node `id`'s neighbor ids at `layer` (empty past its levels). Public so a
    /// storage layer can read the built graph's edges when laying it out.
    #[inline]
    pub fn neighbors(&self, id: usize, layer: usize) -> &[u32] {
        if id >= self.n || layer >= self.levels(id) {
            return &[];
        }
        let start = self.layer_slot(id, layer);
        let count = self.link_counts[self.layer_base[id] as usize + layer] as usize;
        &self.links[start..start + count]
    }

    /// Replace node `id`'s neighbor list at `layer`. `ids` must fit the slot
    /// width, which holds because callers pass a list the degree cap bounded.
    fn set_neighbors(&mut self, id: usize, layer: usize, ids: &[u32]) {
        let start = self.layer_slot(id, layer);
        self.links[start..start + ids.len()].copy_from_slice(ids);
        self.link_counts[self.layer_base[id] as usize + layer] = ids.len() as u32;
    }

    /// Append a node's storage across the flat arrays and return its id.
    ///
    /// Node ids and layer offsets are stored as `u32`, which caps a graph at
    /// [`Hnsw::MAX_NODES`] nodes. That is far beyond what the interim
    /// whole-image format can hold — every insert rewrites the entire index —
    /// but the ceiling is the representation's, not the format's, so it is
    /// checked here rather than assumed.
    fn push_node(
        &mut self,
        vector: &[f32],
        attrs: Vec<AttrValue>,
        levels: usize,
    ) -> Result<usize, HnswError> {
        if self.n >= Self::MAX_NODES {
            return Err(HnswError::NodeLimitReached {
                limit: Self::MAX_NODES,
            });
        }
        let id = self.n;
        self.vectors.extend_from_slice(vector);
        self.attrs.push(attrs);
        self.deleted.push(false);
        let end = self.layer_base[id] + levels as u32;
        self.layer_base.push(end);
        self.link_counts.resize(self.link_counts.len() + levels, 0);
        let slots = self.slot_width(0) + (levels - 1) * self.slot_width(1);
        self.links.resize(self.links.len() + slots, 0);
        self.n += 1;
        Ok(id)
    }

    fn random_level(&mut self) -> usize {
        level_from(&mut self.rng, self.ml)
    }

    /// Whether node `id` satisfies `predicate` — vacuously true without one.
    #[inline]
    fn node_matches(&self, id: usize, predicate: Option<&Predicate>) -> bool {
        match predicate {
            None => true,
            Some(p) => p.matches(self.attrs(id)),
        }
    }

    /// Whether `id` may be *returned*: live, and satisfying the predicate.
    /// Routing through a node is a separate, laxer question.
    #[inline]
    fn admissible(&self, id: usize, predicate: Option<&Predicate>) -> bool {
        !self.deleted[id] && self.node_matches(id, predicate)
    }

    /// Every live node satisfying `predicate`, in insertion order.
    ///
    /// The whole-graph scan an index scan with no `ORDER BY` needs: with no
    /// query vector there is nothing to rank against, so the answer is a set
    /// rather than a ranking, and the graph's edges are beside the point. Linear
    /// in the number of nodes — which is why [`Hnsw::search_filtered`] exists
    /// and why the cost estimate should keep the planner away from this unless
    /// it really wants every match.
    pub fn matching(&self, predicate: &Predicate) -> Vec<usize> {
        (0..self.n)
            .filter(|&id| self.admissible(id, Some(predicate)))
            .collect()
    }

    /// Insert a vector with no filterable attributes, returning its node id.
    /// Equivalent to [`Hnsw::insert_with_attrs`] with an empty row.
    pub fn insert(&mut self, vector: Vec<f32>) -> Result<usize, HnswError> {
        self.insert_with_attrs(vector, Vec::new())
    }

    /// Insert a vector and its filterable attribute row, returning its node id.
    /// The row is stored verbatim, keyed by the id, for predicate-aware
    /// traversal; it does not influence graph construction, so a graph built with
    /// or without attributes is byte-identical. Dimensionality is fixed by the
    /// first insert; later mismatches error rather than panic.
    pub fn insert_with_attrs(
        &mut self,
        vector: Vec<f32>,
        attrs: Vec<AttrValue>,
    ) -> Result<usize, HnswError> {
        let node = insert_into(self, &vector, &attrs, ())?;
        Ok(node as usize)
    }

    /// Approximate k-nearest-neighbor search. Returns up to `k` `(distance, id)`
    /// pairs, nearest first. `ef_search` is the layer-0 candidate budget (raised to
    /// at least `k`); larger means higher recall and more work. Distances are in
    /// the metric's internal form (squared, for `Metric::L2`).
    pub fn search(
        &self,
        query: &[f32],
        k: usize,
        ef_search: usize,
    ) -> Result<Vec<(f32, usize)>, HnswError> {
        Ok(self.search_inner(query, k, ef_search, None)?.0)
    }

    /// Approximate k-nearest-neighbor search restricted to nodes whose stored
    /// attributes satisfy `predicate`. Same contract as [`Hnsw::search`], with
    /// one guarantee added: a node that fails the predicate is never returned.
    ///
    /// The `ef_search` budget is spent on matching nodes alone, and traversal
    /// bridges over non-matching ones to reach them, which is what holds recall
    /// up where post-filtering — searching blind, then discarding — collapses.
    /// [`Predicate::All`] takes the unfiltered fast path.
    ///
    /// Where the matching nodes are not near the query at all — a predicate
    /// correlated with position — bridging is not enough on its own, because it
    /// only reconnects a neighborhood the search has already reached. The
    /// descent handles that: each layer above 0 is probed for a node that
    /// matches, so the bottom layer starts inside the matching region. See
    /// `docs/FILTERING.md` § 2.
    ///
    /// Recall under a *very* selective predicate is also what the graph's
    /// `gamma` is for: bridging can reconnect a thinned graph, but building
    /// dense enough to not need it is cheaper at query time.
    pub fn search_filtered(
        &self,
        query: &[f32],
        k: usize,
        ef_search: usize,
        predicate: &Predicate,
    ) -> Result<Vec<(f32, usize)>, HnswError> {
        Ok(self
            .search_filtered_with_cost(query, k, ef_search, predicate)?
            .0)
    }

    /// [`Hnsw::search_filtered`], reporting what the search spent alongside its
    /// answer.
    ///
    /// Filtered traversal walks through nodes it can never return, so its cost
    /// is bounded by allowances rather than by the result heap alone. Those
    /// bounds are part of the contract — a selective predicate must not become
    /// a full scan — and this is how they are observed.
    pub fn search_filtered_with_cost(
        &self,
        query: &[f32],
        k: usize,
        ef_search: usize,
        predicate: &Predicate,
    ) -> Result<(Vec<(f32, usize)>, SearchCost), HnswError> {
        self.search_inner(query, k, ef_search, Some(predicate))
    }

    fn search_inner(
        &self,
        query: &[f32],
        k: usize,
        ef_search: usize,
        predicate: Option<&Predicate>,
    ) -> Result<(Vec<(f32, usize)>, SearchCost), HnswError> {
        let (results, cost) = search_generic(self, query, k, ef_search, predicate)?;
        Ok((
            results.into_iter().map(|(d, r)| (d, r as usize)).collect(),
            cost,
        ))
    }

    /// Exact brute-force k-NN over all stored vectors. Used as the recall ceiling
    /// in tests/benchmarks (and as a correctness oracle).
    pub fn brute_force(&self, query: &[f32], k: usize) -> Result<Vec<(f32, usize)>, HnswError> {
        if !self.is_empty() && query.len() != self.dim {
            return Err(HnswError::DimensionMismatch {
                expected: self.dim,
                got: query.len(),
            });
        }
        let mut all: Vec<Cand> = Vec::with_capacity(self.n);
        for id in 0..self.n {
            if self.deleted[id] {
                continue;
            }
            all.push(Cand {
                dist: self.metric.distance(query, self.vector(id))?,
                id: id as NodeRef,
            });
        }
        all.sort_unstable();
        all.truncate(k);
        Ok(all.into_iter().map(|c| (c.dist, c.id as usize)).collect())
    }

    /// Roughly how much memory this graph occupies.
    ///
    /// The flat arrays are the whole of it apart from attribute rows, which are
    /// still a `Vec` per node and are counted by their capacity. Used to decide
    /// whether a decoded copy is small enough to keep, so an under-estimate
    /// would let the cache exceed its ceiling — hence capacity rather than
    /// length throughout.
    pub fn resident_bytes(&self) -> usize {
        let attrs: usize = self
            .attrs
            .iter()
            .map(|row| row.capacity() * core::mem::size_of::<AttrValue>())
            .sum();
        core::mem::size_of::<Self>()
            + self.vectors.capacity() * core::mem::size_of::<f32>()
            + self.layer_base.capacity() * core::mem::size_of::<u32>()
            + self.link_counts.capacity() * core::mem::size_of::<u32>()
            + self.links.capacity() * core::mem::size_of::<u32>()
            + self.deleted.capacity()
            + self.attrs.capacity() * core::mem::size_of::<Vec<AttrValue>>()
            + attrs
    }

    /// Number of tombstoned (soft-deleted) nodes.
    pub fn deleted_count(&self) -> usize {
        self.deleted.iter().filter(|&&d| d).count()
    }

    /// Number of live (non-deleted) nodes.
    pub fn live_len(&self) -> usize {
        self.len() - self.deleted_count()
    }

    /// Soft-delete a node: it stays in the graph as a routing-only stepping stone
    /// but is never returned by [`Hnsw::search`] / [`Hnsw::brute_force`].
    /// Idempotent. Errors (never panics) on an unknown id. Reclaim space later
    /// with [`Hnsw::compact`].
    pub fn delete(&mut self, id: usize) -> Result<(), HnswError> {
        if id >= self.deleted.len() {
            return Err(HnswError::UnknownNode { id });
        }
        self.deleted[id] = true;
        Ok(())
    }

    /// Rebuild the graph from the live nodes only, dropping all tombstones, and
    /// return the new node count. Node ids are **not** stable across compaction
    /// (they're reassigned densely); a caller holding an external id↔node mapping
    /// must rebuild it afterwards. Each live node's attribute row moves with it.
    pub fn compact(&mut self) -> Result<usize, HnswError> {
        let mut live: Vec<(Vec<f32>, Vec<AttrValue>)> = Vec::with_capacity(self.live_len());
        for (id, &deleted) in self.deleted.iter().enumerate() {
            if !deleted {
                live.push((self.vector(id).to_vec(), self.attrs[id].clone()));
            }
        }
        let mut fresh = Hnsw::new(HnswParams {
            m: self.m,
            ef_construction: self.ef_construction,
            gamma: self.gamma,
            metric: self.metric,
            seed: self.seed,
        });
        for (vector, attrs) in live {
            fresh.insert_with_attrs(vector, attrs)?;
        }
        let n = fresh.len();
        *self = fresh;
        Ok(n)
    }
}

impl GraphStore for Hnsw {
    type Error = HnswError;

    fn params(&self) -> GraphParams {
        GraphParams {
            metric: self.metric,
            m: self.m,
            m_cap: self.m_cap,
            m0_cap: self.m0_cap,
            ef_construction: self.ef_construction,
            dim: self.dim,
        }
    }

    fn entry(&self) -> Option<(NodeRef, usize)> {
        // The entry point is by construction a node at the top layer, so its
        // level is `max_layer`.
        self.entry_point.map(|e| (e as NodeRef, self.max_layer))
    }

    fn is_deleted(&self, node: NodeRef) -> Result<bool, HnswError> {
        Ok(self.deleted[node as usize])
    }

    fn neighbors(
        &self,
        node: NodeRef,
        layer: usize,
        out: &mut Vec<NodeRef>,
    ) -> Result<(), HnswError> {
        out.clear();
        out.extend(
            Hnsw::neighbors(self, node as usize, layer)
                .iter()
                .map(|&n| n as NodeRef),
        );
        Ok(())
    }

    fn distance(&self, query: &[f32], node: NodeRef) -> Result<f32, HnswError> {
        Ok(self.metric.distance(query, self.vector(node as usize))?)
    }

    fn distance_under(
        &self,
        metric: Metric,
        query: &[f32],
        node: NodeRef,
    ) -> Result<(f32, Option<bool>), HnswError> {
        let dist = metric.distance(query, self.vector(node as usize))?;
        Ok((dist, None))
    }

    fn load_vector(&self, node: NodeRef, out: &mut Vec<f32>) -> Result<(), HnswError> {
        out.clear();
        out.extend_from_slice(self.vector(node as usize));
        Ok(())
    }

    fn attrs(&self, node: NodeRef, out: &mut Vec<AttrValue>) -> Result<(), HnswError> {
        out.clear();
        out.extend_from_slice(Hnsw::attrs(self, node as usize));
        Ok(())
    }
}

impl GraphStoreMut for Hnsw {
    type Payload = ();

    fn next_level(&mut self) -> Result<usize, HnswError> {
        Ok(self.random_level())
    }

    fn add_node(
        &mut self,
        level: usize,
        vector: &[f32],
        attrs: &[AttrValue],
        _payload: (),
    ) -> Result<NodeRef, HnswError> {
        if self.dim == 0 {
            self.dim = vector.len();
        }
        let id = self.push_node(vector, attrs.to_vec(), level + 1)?;
        Ok(id as NodeRef)
    }

    fn set_neighbors(
        &mut self,
        node: NodeRef,
        layer: usize,
        neighbors: &[NodeRef],
    ) -> Result<(), HnswError> {
        let ids: Vec<u32> = neighbors.iter().map(|&n| n as u32).collect();
        Hnsw::set_neighbors(self, node as usize, layer, &ids);
        Ok(())
    }

    fn set_entry(&mut self, node: NodeRef, level: usize) -> Result<(), HnswError> {
        self.entry_point = Some(node as usize);
        self.max_layer = level;
        Ok(())
    }

    fn set_deleted(&mut self, node: NodeRef, deleted: bool) -> Result<(), HnswError> {
        self.deleted[node as usize] = deleted;
        Ok(())
    }
}

/// Reusable buffers threaded through the generic search and insert so the hot
/// loops allocate once per query/insert rather than once per hop. Each field is
/// a distinct scratch slot, so a caller can hold two of them borrowed at once
/// (a neighbor list while classifying its attributes, say) without aliasing.
#[derive(Default)]
struct Scratch {
    /// The node currently being expanded — its neighbor list.
    neighbors: Vec<NodeRef>,
    /// A bridge node's neighbor list, read while `neighbors` still holds the
    /// node being expanded.
    bridge_neighbors: Vec<NodeRef>,
    /// Non-matching neighbors collected to bridge over.
    bridges: Vec<NodeRef>,
    /// The predicate verdicts this search has already reached.
    verdicts: PredicateMemo,
    /// The neighbor lists a filtered search has already read.
    lists: NeighborMemo,
    /// A base node's vector, held for the node-to-node distances neighbor
    /// selection needs.
    base: Vec<f32>,
    /// A neighbor's current list while a back-edge is added and pruned.
    cand_neighbors: Vec<NodeRef>,
    /// Scored candidates handed to the selection heuristic during a prune.
    pruning: Vec<Cand>,
    selecting: Selecting,
}

/// Every predicate verdict one search has reached, so each node's attributes are
/// read at most once per search.
///
/// The filtered traversal asks about the same node many times: as a neighbor, as
/// a bridge's neighbor from every bridge that reaches it, and again when it is
/// admitted to the results. Against the in-memory graph a repeat costs a slice
/// copy; against the paged store each one is a buffer pin, a share lock and a
/// page decode, and repeats outnumbered distance computations by a few hundred
/// to one. A node's attributes do not change while a search runs, so the first
/// verdict is the answer every time.
///
/// Holds verdicts for one predicate only. It lives in a [`Scratch`], which is
/// built afresh for each search and never handed to a second one.
///
/// Holds at most [`MEMO_ENTRIES_CAP`] verdicts; past that a node's row is read
/// each time it is asked about, as it was before the memo.
#[derive(Default)]
struct PredicateMemo {
    /// A node's attribute row, read on a miss.
    row: Vec<AttrValue>,
    /// Verdicts reached so far.
    known: NodeMap<bool>,
    /// The verdicts that came with the neighbor list last read, in its order;
    /// empty if the store gave none or the list came from a [`NeighborMemo`].
    with_list: Vec<bool>,
}

impl PredicateMemo {
    /// Keep the verdicts that arrived with `neighbors`.
    fn learn(&mut self, neighbors: &[NodeRef]) {
        for (&node, &verdict) in neighbors.iter().zip(&self.with_list) {
            if self.known.len() >= MEMO_ENTRIES_CAP {
                return;
            }
            self.known.insert(node, verdict);
        }
    }

    /// Whether `node`, at position `i` of the neighbor list last read, satisfies
    /// `predicate`. The verdict that came with the list is there however large
    /// the search has grown; [`Self::known`] stops at its cap.
    #[inline]
    fn listed<S: GraphStore>(
        &mut self,
        store: &S,
        i: usize,
        node: NodeRef,
        predicate: Option<&Predicate>,
    ) -> Result<bool, S::Error> {
        match self.with_list.get(i) {
            Some(&verdict) => Ok(verdict),
            None => store_node_matches(store, node, predicate, self),
        }
    }
}

/// The neighbor lists one filtered search has already read, so on each layer
/// it filters, the search reads a list from the store at most once.
///
/// Bridging reads a non-matching neighbor's list from every expansion that
/// reaches it, and the rescue pass re-reads the lists of nodes it already
/// expanded. Under a correlated filter that came to about eleven reads per
/// distinct list, and a paged store pays two buffer visits for each (the element
/// for the chunk address, then the chunk). A reader is already entitled to a
/// stale graph (`docs/STORAGE.md` § 8.2), so reusing the first read for the rest
/// of the search shows it nothing a slower search could not have seen.
///
/// The unfiltered path expands each node once and reads no bridges, so it
/// bypasses this.
#[derive(Default)]
struct NeighborMemo {
    /// The layer the held lists belong to. A search descends and never returns
    /// to a layer, so moving to another one drops them.
    layer: usize,
    /// Where each held list sits in `lists`: `(start, end)`.
    spans: NodeMap<(usize, usize)>,
    /// Every held list, end to end, so caching one is an append rather than an
    /// allocation of its own.
    lists: Vec<NodeRef>,
}

/// How many node refs a [`NeighborMemo`] holds before it stops taking more:
/// 8 MiB. Past it, lists are read from the store every time, as they were
/// without the memo.
const NEIGHBOR_MEMO_CAP: usize = 1 << 20;

/// How many entries either memo's map holds before it stops taking more. A
/// filtered search at `ef_search = 64` over this module's 10k-node test graphs
/// reaches under ten thousand. The caps are there so a very large `ef_search`
/// cannot grow one search's memory with the index.
const MEMO_ENTRIES_CAP: usize = 1 << 18;

impl Scratch {
    /// Size the memos for a filtered search at `ef` over a graph of degree
    /// `m`, so they rarely grow in the middle of the traversal. Grown past this
    /// they reallocate as usual, up to their caps.
    ///
    /// The sizes follow what 1% filters reached at `ef_search = 64`, `m = 16`
    /// over this module's 10k-node test graphs: about 750 verdicts per search
    /// when the filter correlates with position and 8,400 when it does not, and
    /// 550 to 1,100 lists of up to `2m` refs. Verdicts are reserved at
    /// `2 * ef * m`, lists at `ef * m`, with room for `m` refs each.
    fn reserve_for_filtered(&mut self, ef: usize, m: usize) {
        let lists = ef.saturating_mul(m).min(MEMO_ENTRIES_CAP);
        self.verdicts
            .known
            .reserve(lists.saturating_mul(2).min(MEMO_ENTRIES_CAP));
        self.lists.spans.reserve(lists);
        self.lists
            .lists
            .reserve(lists.saturating_mul(m).min(NEIGHBOR_MEMO_CAP));
    }
}

impl NeighborMemo {
    /// `node`'s neighbor list at `layer` into `out`: from the memo when this
    /// search has read it already, otherwise from `store`, along with any
    /// verdicts it has on them.
    fn read<S: GraphStore>(
        &mut self,
        store: &S,
        node: NodeRef,
        layer: usize,
        predicate: &Predicate,
        out: &mut Vec<NodeRef>,
        verdicts: &mut PredicateMemo,
    ) -> Result<(), S::Error> {
        if layer != self.layer {
            self.layer = layer;
            self.spans.clear();
            self.lists.clear();
        }
        if let Some(&(start, end)) = self.spans.get(&node) {
            verdicts.with_list.clear();
            out.clear();
            out.extend_from_slice(&self.lists[start..end]);
            return Ok(());
        }
        store.neighbors_with_verdicts(node, layer, predicate, out, &mut verdicts.with_list)?;
        verdicts.learn(out);
        if self.spans.len() < MEMO_ENTRIES_CAP && self.lists.len() + out.len() <= NEIGHBOR_MEMO_CAP
        {
            let start = self.lists.len();
            self.lists.extend_from_slice(out);
            self.spans.insert(node, (start, self.lists.len()));
        }
        Ok(())
    }
}

/// A map keyed by node, on [`NodeRefHasher`]. For the memos here and for a store
/// that keeps its own per-node state.
pub type NodeMap<V> = HashMap<NodeRef, V, BuildHasherDefault<NodeRefHasher>>;

/// A hasher for a lone [`NodeRef`]. The default SipHash is built to resist
/// keys chosen by an attacker, which node refs are not, and the memos look one
/// up on every predicate test and list read — hundreds of thousands in a large
/// filtered search. This does it in two multiplies.
///
/// A paged store packs `block << 16 | offset`, so the low bits hold a line
/// pointer from a small range and the block lives in the high bits. The table
/// picks a bucket from the low bits of the hash, so they must depend on every
/// input bit, not just the low ones a plain multiply would leave them on. This
/// is the 64-bit finalizer from MurmurHash3, which mixes every input bit into
/// every output bit.
#[derive(Default)]
pub struct NodeRefHasher(u64);

impl Hasher for NodeRefHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        // Only `write_u64` is reached for a `NodeRef` key; this keeps the
        // hasher total for any other input.
        for &b in bytes {
            self.0 = (self.0.rotate_left(8) ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }

    #[inline]
    fn write_u64(&mut self, n: u64) {
        let mut x = n;
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        x ^= x >> 33;
        self.0 = x;
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

/// Whether `predicate` requires the predicate-aware traversal path. Both `None`
/// and the match-all predicate take the plain HNSW path, so filtering support
/// leaves unfiltered search bit-for-bit unchanged.
#[inline]
fn predicate_is_filtered(predicate: Option<&Predicate>) -> bool {
    active_filter(predicate).is_some()
}

/// `predicate`, if it can reject anything.
#[inline]
fn active_filter(predicate: Option<&Predicate>) -> Option<&Predicate> {
    predicate.filter(|p| !matches!(p, Predicate::All))
}

/// Whether `node` satisfies `predicate`: vacuously true without one or under
/// the match-all predicate, neither of which needs the row, and otherwise
/// answered from `memo` when this search has already asked.
#[inline]
fn store_node_matches<S: GraphStore>(
    store: &S,
    node: NodeRef,
    predicate: Option<&Predicate>,
    memo: &mut PredicateMemo,
) -> Result<bool, S::Error> {
    let p = match predicate {
        None | Some(Predicate::All) => return Ok(true),
        Some(p) => p,
    };
    let full = memo.known.len() >= MEMO_ENTRIES_CAP;
    match memo.known.entry(node) {
        Entry::Occupied(seen) => Ok(*seen.get()),
        Entry::Vacant(slot) => {
            store.attrs(node, &mut memo.row)?;
            let verdict = p.matches(memo.row.as_slice());
            if !full {
                slot.insert(verdict);
            }
            Ok(verdict)
        }
    }
}

/// Whether `node` may be *returned*: live, and satisfying the predicate. Routing
/// through it is a separate, laxer question. `deleted` is its tombstone, if
/// [`GraphStore::distance_and_tombstone`] gave one.
#[inline]
fn store_admissible<S: GraphStore>(
    store: &S,
    node: NodeRef,
    deleted: Option<bool>,
    predicate: Option<&Predicate>,
    memo: &mut PredicateMemo,
) -> Result<bool, S::Error> {
    let deleted = match deleted {
        Some(deleted) => deleted,
        None => store.is_deleted(node)?,
    };
    Ok(!deleted && store_node_matches(store, node, predicate, memo)?)
}

/// Score `node` and fold it into `beam`, unless it was already considered or is
/// too far to improve on the results already held. Reports whether it joined the
/// frontier.
fn visit<S: GraphStore>(
    store: &S,
    query: &[f32],
    node: NodeRef,
    predicate: Option<&Predicate>,
    beam: &mut Beam,
    memo: &mut PredicateMemo,
) -> Result<bool, S::Error> {
    if !beam.visited.insert(node) {
        return Ok(false);
    }
    let (d, deleted) = store.distance_and_tombstone(query, node)?;
    beam.tr.cost.distances += 1;
    if let Some(guides) = &mut beam.guides {
        guides.meet(Cand { dist: d, id: node }, false);
    }
    if beam.results.len() < beam.ef || is_nearer(d, beam.farthest()) {
        let mut admissible = store_admissible(store, node, deleted, predicate, memo)?;
        if let Some(spread) = beam.spread.as_mut().filter(|_| admissible) {
            admissible = spread.is_new(store, node)?;
            if !admissible {
                if spread.repeats == 0 {
                    return Ok(false);
                }
                spread.repeats -= 1;
            }
        }
        beam.push(Cand { dist: d, id: node }, admissible);
        return Ok(true);
    }
    Ok(false)
}

/// Fold `node`'s neighbors into `beam`.
///
/// Unfiltered this is plain HNSW: every neighbor is a candidate. Under a
/// predicate only matching neighbors can be answers, and a selective predicate
/// can leave a node with none at all — the matching subgraph fragments and
/// greedy search dead-ends. ACORN's fix, implemented here: when the neighbor
/// list yields fewer than `m` matching nodes, hop *over* the non-matching
/// neighbors and take *their* neighbors instead, so traversal crosses
/// filtered-out regions rather than stopping at them.
///
/// Two bounds keep that from degenerating into a breadth-first sweep: one
/// expansion reaches at most two hops, and at most `m` bridges are taken per
/// node, stopping as soon as `m` matching neighbors have been produced. Two hops
/// is not always far enough — under a very selective predicate a node can have no
/// match anywhere in its two-hop neighborhood, so such a node routes on through
/// its non-matching neighbors, limited by the search's detour allowance.
///
/// Under a broad filter the list has enough matches to need no bridge, and the walk is led
/// by the nearest rows whether they match or not: see [`Guides`].
///
/// Node ids are read out of the scratch buffers by index rather than borrowed
/// across the calls to [`visit`], so one scratch slot can be read while another
/// is written without aliasing.
#[allow(clippy::too_many_arguments)]
fn expand<S: GraphStore>(
    store: &S,
    query: &[f32],
    from: Cand,
    layer: usize,
    predicate: Option<&Predicate>,
    m: usize,
    beam: &mut Beam,
    scratch: &mut Scratch,
) -> Result<bool, S::Error> {
    let node = from.id;
    let Some(filter) = active_filter(predicate) else {
        store.neighbors(node, layer, &mut scratch.neighbors)?;
        for i in 0..scratch.neighbors.len() {
            let n = scratch.neighbors[i];
            visit(store, query, n, predicate, beam, &mut scratch.verdicts)?;
        }
        return Ok(false);
    };

    scratch.lists.read(
        store,
        node,
        layer,
        filter,
        &mut scratch.neighbors,
        &mut scratch.verdicts,
    )?;

    // Both bounds scale with the graph's own base degree, so bridging costs a
    // small multiple of the work an unfiltered expansion already does.
    let target = m;
    let max_bridges = m;

    scratch.bridges.clear();
    let mut matching = 0usize;
    for i in 0..scratch.neighbors.len() {
        let n = scratch.neighbors[i];
        if scratch.verdicts.listed(store, i, n, predicate)? {
            matching += 1;
            visit(store, query, n, predicate, beam, &mut scratch.verdicts)?;
        } else if scratch.bridges.len() < max_bridges {
            scratch.bridges.push(n);
        }
    }
    if let Some(guides) = &mut beam.guides {
        guides.listed += scratch.neighbors.len();
        guides.matching += matching;
    }

    let mut bi = 0;
    while bi < scratch.bridges.len() && matching < target {
        let bridge = scratch.bridges[bi];
        bi += 1;
        scratch.lists.read(
            store,
            bridge,
            layer,
            filter,
            &mut scratch.bridge_neighbors,
            &mut scratch.verdicts,
        )?;
        let mut j = 0;
        while j < scratch.bridge_neighbors.len() && matching < target {
            let nn = scratch.bridge_neighbors[j];
            let matches = scratch.verdicts.listed(store, j, nn, predicate)?;
            j += 1;
            if matches {
                matching += 1;
                visit(store, query, nn, predicate, beam, &mut scratch.verdicts)?;
            }
        }
    }

    if matching == 0 {
        // Stranded: nothing matches within two hops. Walk on through the
        // non-matching nodes themselves (`scratch.neighbors` still holds them —
        // only the bridge scan touched `bridge_neighbors`).
        bridge_out(
            store,
            query,
            predicate,
            beam,
            &scratch.neighbors,
            &mut scratch.verdicts,
        )?;
        return Ok(true);
    }
    if beam.guides.as_ref().is_some_and(|g| g.follow(from)) {
        // The first ones will do: a list starts with the links chosen to lead different ways.
        for &n in &scratch.bridges {
            if !beam.visited.insert(n) {
                continue;
            }
            let (dist, _) = store.distance_and_tombstone(query, n)?;
            beam.tr.cost.distances += 1;
            if let Some(guides) = &mut beam.guides {
                guides.meet(Cand { dist, id: n }, true);
            }
        }
    }
    // It found something, so it has no reason to leave its neighbourhood — unless
    // the walk later ends short. The caller records it for that.
    Ok(false)
}

/// Enqueue every one of `neighbors` regardless of the predicate, so the search
/// can walk *through* a region it can never return. The allowance is charged per
/// node *enqueued*, not per call. Reports whether anything was queued.
fn bridge_out<S: GraphStore>(
    store: &S,
    query: &[f32],
    predicate: Option<&Predicate>,
    beam: &mut Beam,
    neighbors: &[NodeRef],
    memo: &mut PredicateMemo,
) -> Result<bool, S::Error> {
    let mut queued = false;
    for &n in neighbors {
        if beam.tr.detours == 0 {
            break;
        }
        if visit(store, query, n, predicate, beam, memo)? {
            beam.tr.detours -= 1;
            beam.tr.cost.detours += 1;
            queued = true;
        }
    }
    Ok(queued)
}

/// A node a layer's search starts from. It comes with its distance, because the layer
/// above has already met it and reading it again would cost as much as a new one.
#[derive(Clone, Copy)]
struct Start {
    cand: Cand,
    /// Its tombstone, if known: see [`GraphStore::distance_and_tombstone`].
    deleted: Option<bool>,
}

impl Start {
    /// A node that no search has met yet, such as the graph's entry point.
    fn scored<S: GraphStore>(
        store: &S,
        query: &[f32],
        node: NodeRef,
        tr: &mut Traversal,
    ) -> Result<Self, S::Error> {
        let (dist, deleted) = store.distance_and_tombstone(query, node)?;
        tr.cost.distances += 1;
        Ok(Self {
            cand: Cand { dist, id: node },
            deleted,
        })
    }

    fn is_deleted<S: GraphStore>(&self, store: &S) -> Result<bool, S::Error> {
        match self.deleted {
            Some(deleted) => Ok(deleted),
            None => store.is_deleted(self.cand.id),
        }
    }

    /// A node another layer's search returned, so one that is not deleted.
    fn found(&cand: &Cand) -> Self {
        Self {
            cand,
            deleted: Some(false),
        }
    }
}

/// Greedy beam search within one layer (HNSW SEARCH-LAYER). Returns up to `ef`
/// nearest candidates to `query`, ascending by distance. With a predicate, only
/// matching nodes are returned and the `ef` budget is spent on those alone;
/// [`expand`] covers how traversal still reaches them across non-matching
/// regions.
///
/// Rows with equal vectors are all at one distance, so once a walk has `ef` of them,
/// nothing further away can lead it on. If that is how it ended, there is a second walk
/// that takes one row of each vector and so passes through. A query has a third, from
/// what both found, for the copies of whatever is nearest after all.
#[allow(clippy::too_many_arguments)]
fn search_layer<S: GraphStore>(
    store: &S,
    query: &[f32],
    starts: &[Start],
    ef: usize,
    layer: usize,
    predicate: Option<&Predicate>,
    tr: &mut Traversal,
    scratch: &mut Scratch,
    m: usize,
) -> Result<Vec<Cand>, S::Error> {
    let mut found = walk_layer(
        store, query, starts, ef, layer, predicate, false, tr, scratch, m,
    )?;
    if !is_crowded(store, query, &found, ef, tr, &mut scratch.selecting)? {
        return Ok(found);
    }
    tr.refill(ef);
    let others = walk_layer(
        store, query, starts, ef, layer, predicate, true, tr, scratch, m,
    )?;
    // A new row needs links to many different ones, and one copy leads to the rest.
    if tr.own.is_some() {
        return Ok(others);
    }
    found.extend(others);
    found.sort_unstable();
    found.dedup();
    found.truncate(ef);
    let starts: Vec<Start> = found.iter().map(Start::found).collect();
    tr.refill(ef);
    walk_layer(
        store, query, &starts, ef, layer, predicate, false, tr, scratch, m,
    )
}

/// Whether the results of a search are full of copies of a few rows. Finding none costs
/// a look at a few of the distances.
fn is_crowded<S: GraphStore>(
    store: &S,
    query: &[f32],
    found: &[Cand],
    ef: usize,
    tr: &Traversal,
    selecting: &mut Selecting,
) -> Result<bool, S::Error> {
    let few = (ef / 8).max(1);
    let changes = found.windows(2).filter(|w| w[0].dist != w[1].dist);
    if found.len() < ef.max(2) || changes.take(few).count() >= few {
        return Ok(false);
    }
    // Different rows can be at one distance too, most of all if they hold small whole
    // numbers. A search among those can go on.
    let Selecting { vector, tied } = selecting;
    tied.clear();
    for cand in found {
        store.load_vector(cand.id, vector)?;
        // An insert that finds a copy of its own row is where it belongs.
        if tr.own == Some(cand.dist) && vector == query {
            return Ok(false);
        }
        let print = fingerprint(vector);
        if !tied.contains(&print) {
            tied.push(print);
            if tied.len() > few {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// One walk of [`search_layer`]. If `spread`, it takes one row of each vector.
#[allow(clippy::too_many_arguments)]
fn walk_layer<S: GraphStore>(
    store: &S,
    query: &[f32],
    starts: &[Start],
    ef: usize,
    layer: usize,
    predicate: Option<&Predicate>,
    spread: bool,
    tr: &mut Traversal,
    scratch: &mut Scratch,
    m: usize,
) -> Result<Vec<Cand>, S::Error> {
    let filtered = predicate_is_filtered(predicate);
    let mut beam = Beam::new(ef, tr);
    beam.spread = spread.then(|| Spread::new(ef));
    beam.guides = (filtered && layer == 0).then(|| Guides::new(ef));

    for &Start { cand, deleted } in starts {
        if beam.visited.insert(cand.id) {
            // A seed routes even when tombstoned or non-matching: it may be the
            // only way into the region that does match.
            let mut admissible =
                store_admissible(store, cand.id, deleted, predicate, &mut scratch.verdicts)?;
            if let Some(spread) = beam.spread.as_mut().filter(|_| admissible) {
                admissible = spread.is_new(store, cand.id)?;
            }
            if let Some(guides) = &mut beam.guides {
                guides.meet(cand, false);
            }
            beam.push(cand, admissible);
        }
    }

    loop {
        while let Some(c) = beam.next() {
            // A filtered search admits only matching nodes, so a result set that
            // is not yet full means the budget is still unspent and its farthest
            // entry is no cutoff. Unfiltered, the original rule stands, except that
            // a node with no distance is no reason to stop while there is room:
            // what lies behind it may well have one.
            if is_nearer(beam.farthest(), c.dist)
                && (beam.results.len() >= ef || (!filtered && !c.dist.is_nan()))
            {
                break;
            }
            if filtered {
                if beam.tr.expansions == 0 {
                    break;
                }
                beam.tr.expansions -= 1;
            }
            beam.tr.cost.expansions += 1;
            let bridged = expand(store, query, c, layer, predicate, m, &mut beam, scratch)?;
            if filtered && !bridged {
                beam.deferred.push(c);
            }
        }

        // The walk ended with the heap unfilled. Under a selective predicate that
        // means the matching subgraph fragmented; go back to the expansions that
        // found a match without bridging and bridge out of them, nearest first.
        // Layer 0 only — the layers above are navigation, whose unfilled heap
        // means nothing, and they share a detour allowance a rescue could drain.
        let Some(filter) = active_filter(predicate) else {
            break;
        };
        if layer != 0 || beam.results.len() >= ef || beam.tr.detours == 0 {
            break;
        }
        let mut deferred = core::mem::take(&mut beam.deferred);
        if deferred.is_empty() {
            break;
        }
        deferred.sort_unstable();
        // What was not near enough to lead can still be a way out.
        for node in beam.guides.iter_mut().flat_map(|g| g.left_out.drain(..)) {
            beam.visited.remove(&node);
        }
        let mut progressed = false;
        for cand in deferred {
            if beam.tr.detours == 0 {
                break;
            }
            scratch.lists.read(
                store,
                cand.id,
                layer,
                filter,
                &mut scratch.neighbors,
                &mut scratch.verdicts,
            )?;
            progressed |= bridge_out(
                store,
                query,
                predicate,
                &mut beam,
                &scratch.neighbors,
                &mut scratch.verdicts,
            )?;
        }
        if !progressed {
            break;
        }
    }

    let mut out = beam.results.into_vec();
    out.sort_unstable();
    Ok(out)
}

/// Nodes explored on each upper layer on the way down: the nearest met.
///
/// HNSW as published explores one. On rows in separate clusters that one is sometimes at
/// the edge of the wrong cluster, and the layers below seldom lead from one cluster to
/// another, so a search finds nothing near its query and a new row is linked to nothing
/// near itself. The second nearest is usually in another cluster.
///
/// Exploring is what costs: it scores a node's whole list. More than two finds a little
/// more and slows every search. A row must not be placed more thoroughly than searches
/// look, either: the few rows in the wrong cluster are what leads searches out of it.
const DESCENT_EXPLORED: usize = 2;

/// Nodes handed from one layer to the next. They are scored already, so the next layer is
/// spared looking for them. A filtered search does pay for them, by testing and exploring
/// each at the bottom, and finds enough more to be worth it.
const DESCENT_KEPT: usize = 16;

/// Matching nodes a filtered search explores on layer 1, if it meets that many among the
/// [`DESCENT_KEPT`] nearest. Otherwise it explores all of those.
///
/// About one way down in seven misses the query's own cluster when clusters are small. The
/// bottom layer makes up for that as long as every node there leads on, and a filter leaves
/// too few that do. So the fewer nodes match, the harder this looks, and it looks where that
/// is cheap: a list on layer 1 is half as long as one below it.
const DESCENT_MATCHING: usize = 4;

/// Walk towards `query` on an upper layer until the [`DESCENT_EXPLORED`] nearest nodes met
/// have been explored, and leave the [`DESCENT_KEPT`] nearest in `starts`, nearest first.
/// With a `filter`, layer 1 is explored further: see [`DESCENT_MATCHING`].
///
/// Only live nodes count and are left there. Deleted ones lead on, however many there are:
/// a search that started the bottom layer among nothing else might never leave them. If the
/// layer has no live node within reach, `starts` stays as it was.
fn descend<S: GraphStore>(
    store: &S,
    query: &[f32],
    starts: &mut Vec<Start>,
    layer: usize,
    filter: Option<&Predicate>,
    tr: &mut Traversal,
    scratch: &mut Scratch,
) -> Result<(), S::Error> {
    let Scratch {
        neighbors,
        lists,
        verdicts,
        ..
    } = scratch;
    let wide = filter.is_some() && layer == 1;
    let explored = if wide { DESCENT_KEPT } else { DESCENT_EXPLORED };
    let mut met: HashSet<NodeRef> = starts.iter().map(|s| s.cand.id).collect();
    let mut frontier: BinaryHeap<Reverse<Cand>> = starts.iter().map(|s| Reverse(s.cand)).collect();
    let mut live: Vec<Cand> = Vec::with_capacity(DESCENT_KEPT + 1);
    // The nearest of those that match, if this walk is a wide one.
    let mut matching: Vec<Cand> = Vec::new();
    for start in starts.iter() {
        if !start.is_deleted(store)? {
            keep_nearest(&mut live, start.cand, DESCENT_KEPT);
            if wide && store_node_matches(store, start.cand.id, filter, verdicts)? {
                keep_nearest(&mut matching, start.cand, DESCENT_MATCHING);
            }
        }
    }
    // How many deleted nodes a walk explores past the first live ones, so that a few rows in
    // a layer of deleted ones do not send every search through all of them.
    let mut spare = DESCENT_KEPT;
    while let Some(Reverse(next)) = frontier.pop() {
        // Of nodes at one distance the lower id is the nearer, so that a crowd of identical
        // rows counts too. Not when there is no distance: one of those may yet lead to a
        // row that has one.
        let is_past = |c: &Cand| !c.dist.is_nan() && *c < next;
        if matching.get(DESCENT_MATCHING - 1).is_some_and(is_past)
            || live.get(explored - 1).is_some_and(is_past)
        {
            break;
        }
        let is_extra = match live.get(DESCENT_EXPLORED - 1) {
            // Deleted copies of a live row are as near as it is, and may have lower ids.
            Some(c) => wide && !is_nearer(next.dist, c.dist),
            None => live.last().is_some_and(|c| *c < next),
        };
        // A live node this near would be in `live`.
        if is_extra && live.binary_search(&next).is_err() {
            if spare == 0 {
                break;
            }
            spare -= 1;
        }
        tr.cost.expansions += 1;
        match filter {
            // The probe that follows reads many of the same lists.
            Some(filter) => lists.read(store, next.id, layer, filter, neighbors, verdicts)?,
            None => store.neighbors(next.id, layer, neighbors)?,
        }
        for &n in neighbors.iter() {
            if !met.insert(n) {
                continue;
            }
            let start = Start::scored(store, query, n, tr)?;
            let enough = live.get(explored - 1);
            if enough.is_none_or(|c| is_nearer(start.cand.dist, c.dist)) {
                frontier.push(Reverse(start.cand));
            }
            if !start.is_deleted(store)?
                && keep_nearest(&mut live, start.cand, DESCENT_KEPT)
                && wide
                && store_node_matches(store, n, filter, verdicts)?
            {
                keep_nearest(&mut matching, start.cand, DESCENT_MATCHING);
            }
        }
    }
    if !live.is_empty() {
        starts.clear();
        starts.extend(live.iter().map(Start::found));
    }
    Ok(())
}

/// Put `cand` in its place among the `most` nearest, if it is one of them. Reports whether
/// it is.
fn keep_nearest(nearest: &mut Vec<Cand>, cand: Cand, most: usize) -> bool {
    let at = nearest.partition_point(|c| *c < cand);
    if at < most {
        nearest.truncate(most - 1);
        nearest.insert(at, cand);
    }
    at < most
}

/// A neighbor list as [`select_neighbors`] leaves it.
struct Selection {
    /// First the neighbors that passed the rule, then the leftovers there was room for,
    /// both nearest first. [`select_by_both`] leaves them in no order.
    list: Vec<Cand>,
    /// How many passed. None did as far as [`select_by_both`] says, which applies the rule
    /// by two distances.
    passed: usize,
    /// How many have a verdict: all of them, or after [`select_by_both`] none.
    judged: usize,
}

impl Selection {
    fn ids(&self) -> impl Iterator<Item = NodeRef> + '_ {
        self.list.iter().map(|c| c.id)
    }
}

/// What the rule of [`select_neighbors`] made of the candidates for a list, nearest first.
struct Ruled {
    passed: Vec<Cand>,
    failed: Vec<Cand>,
    /// Those that say nothing another candidate does not, so they come last.
    copies: Vec<Cand>,
}

/// Buffers [`apply_rule`] uses, kept from one list to the next.
#[derive(Default)]
struct Selecting {
    /// The candidate being compared to the others. Holding its vector is the reason
    /// [`GraphStore::load_vector`] exists.
    vector: Vec<f32>,
    /// The [`fingerprint`]s of the candidates before it at the same distance.
    tied: Vec<u64>,
}

/// Malkov's neighbor-selection heuristic (Alg. 4) for the list of `node`, whose vector is
/// `base`: prefer candidates closer to the base than to any already-selected neighbor
/// (keeps the graph diverse and navigable), backfilling with the nearest leftovers up to
/// `m`.
///
/// `candidates` come nearest first and by id where that is equal, each with whether it
/// passed the last time, if the rule was applied to this list before and everything that
/// passed then is a candidate again. That saves comparisons and never changes the answer:
/// a verdict stands until something new passes, or something that had passed no longer does.
///
/// Rows with equal vectors need two more rules, or a crowd of them takes every place in
/// each other's lists and leaves no way out of it, and no way to its newer members.
/// - Of `node`'s own copies, the [`copies_a_side`] with the nearest ids on each side pass,
///   whatever else is there. That chains all of them together, and leaves half the list
///   to other rows. Copies have no part in the rule itself: another candidate is as far
///   from a copy of the base as from the base, so a copy never stands in its way.
/// - A copy of a candidate already considered comes after everything else. It leads
///   nowhere that one does not.
fn select_neighbors<S: GraphStore>(
    store: &S,
    node: NodeRef,
    base: &[f32],
    candidates: impl IntoIterator<Item = (Cand, Option<bool>)>,
    m: usize,
    selecting: &mut Selecting,
) -> Result<Selection, S::Error> {
    let kept = Vec::with_capacity(m);
    let ruled = apply_rule(store, node, base, candidates, kept, m, selecting)?;
    let (mut list, mut leftovers, mut copies) = (ruled.passed, ruled.failed, ruled.copies);
    let passed = list.len();
    leftovers.truncate(m - passed);
    if !copies.is_empty() {
        copies.truncate(m - passed - leftovers.len());
        leftovers.append(&mut copies);
        leftovers.sort_unstable();
    }
    list.append(&mut leftovers);
    let judged = list.len();
    Ok(Selection {
        list,
        passed,
        judged,
    })
}

/// The rule of [`select_neighbors`], until `m` have passed. `kept` are neighbors the list
/// has already, which none of the candidates is. They count as having passed.
fn apply_rule<S: GraphStore>(
    store: &S,
    node: NodeRef,
    base: &[f32],
    candidates: impl IntoIterator<Item = (Cand, Option<bool>)>,
    kept: Vec<Cand>,
    m: usize,
    selecting: &mut Selecting,
) -> Result<Ruled, S::Error> {
    let Selecting { vector, tied } = selecting;
    let mut list = kept;
    let mut leftovers: Vec<Cand> = Vec::with_capacity(m);
    // Those in `list` that had not passed before, and whether one that had is missing.
    let mut new: Vec<Cand> = Vec::new();
    let mut missing = false;

    // The node's own copies, and copies of other candidates.
    let mut own: Vec<Cand> = Vec::new();
    let mut copies: Vec<Cand> = Vec::new();
    let reach = copies_within(store.params().metric, base)?;
    let mut previous: Option<Cand> = None;

    for (cand, before) in candidates {
        if cand.dist <= reach && is_copy(store, base, cand, vector)? {
            own.push(cand);
            continue;
        }
        if list.len() >= m {
            if cand.dist <= reach {
                continue;
            }
            break;
        }
        // Copies are at the same distance, so only a tie is worth a closer look.
        match previous.replace(cand) {
            Some(previous) if previous.dist == cand.dist => {
                if repeats_a_tie(store, previous.id, cand.id, tied, vector)? {
                    copies.push(cand);
                    missing |= before == Some(true);
                    continue;
                }
            }
            _ => tied.clear(),
        }
        let rivals = match before {
            // It passed beside all the others that had.
            Some(true) => &new,
            // What it failed beside is nearer than it, and still in the list.
            Some(false) if !missing => {
                leftovers.push(cand);
                continue;
            }
            _ => &list,
        };
        let mut keep = true;
        // A candidate with nothing to be compared to is kept without loading its vector.
        if !rivals.is_empty() {
            store.load_vector(cand.id, vector)?;
            for r in rivals {
                let d = store.distance(vector, r.id)?;
                if is_nearer(d, cand.dist) {
                    keep = false;
                    break;
                }
            }
        }
        if keep {
            list.push(cand);
            if before != Some(true) {
                new.push(cand);
            }
        } else {
            leftovers.push(cand);
            missing |= before == Some(true);
        }
    }

    if !own.is_empty() {
        place_own_copies(node, &mut own, &mut copies, m);
        list.truncate(m - own.len());
        list.append(&mut own);
        list.sort_unstable();
    }
    Ok(Ruled {
        passed: list,
        failed: leftovers,
        copies,
    })
}

/// How many of a node's copies to keep in a list of `m`, before it in id order and after.
/// Always one, which is what makes a chain.
fn copies_a_side(m: usize) -> usize {
    (m / 4).max(1)
}

/// Leave in `own`, a node's copies by id, the ones its list of `m` must have. The others
/// go in front of `spare`.
fn place_own_copies(node: NodeRef, own: &mut Vec<Cand>, spare: &mut Vec<Cand>, m: usize) {
    let after = own.partition_point(|c| c.id < node);
    let first = after.saturating_sub(copies_a_side(m));
    let last = own.len().min(after + copies_a_side(m)).min(first + m);
    spare.splice(..0, own.drain(last..));
    spare.splice(..0, own.drain(..first));
}

/// No copy of `base` is further from it than this. Nearly every list has no copies, and
/// for two of the metrics this shows it without a look at `base`, which is seldom in the
/// cache.
fn copies_within(metric: Metric, base: &[f32]) -> Result<f32, HnswError> {
    Ok(match metric {
        Metric::L2 => 0.0,
        // Rounding can put them a little off zero.
        Metric::Cosine => 1e-5,
        Metric::InnerProduct => metric.distance(base, base)?,
    })
}

#[cold]
fn is_copy<S: GraphStore>(
    store: &S,
    base: &[f32],
    cand: Cand,
    vector: &mut Vec<f32>,
) -> Result<bool, S::Error> {
    store.load_vector(cand.id, vector)?;
    Ok(vector == base)
}

/// Whether `node` is a copy of one of the candidates before it at the same distance, the
/// last of which is `previous`. `tied` has their [`fingerprint`]s, or nothing yet if there
/// is only that one.
#[cold]
fn repeats_a_tie<S: GraphStore>(
    store: &S,
    previous: NodeRef,
    node: NodeRef,
    tied: &mut Vec<u64>,
    vector: &mut Vec<f32>,
) -> Result<bool, S::Error> {
    if tied.is_empty() {
        store.load_vector(previous, vector)?;
        tied.push(fingerprint(vector));
    }
    store.load_vector(node, vector)?;
    let print = fingerprint(vector);
    let repeats = tied.contains(&print);
    if !repeats {
        tied.push(print);
    }
    Ok(repeats)
}

/// A number that is the same for equal vectors, and for others almost never is. Taking two
/// different ones for copies would only move one of them down a list.
fn fingerprint(vector: &[f32]) -> u64 {
    vector.iter().fold(0, |hash: u64, x| {
        // The sum makes both zeros the same.
        let bits = u64::from((x + 0.0).to_bits());
        (hash.rotate_left(5) ^ bits).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    })
}

/// A graph as it is, measured by [`Metric::L2`] whatever its own metric.
struct UnderL2<'a, S>(&'a S);

impl<S: GraphStore> GraphStore for UnderL2<'_, S> {
    type Error = S::Error;

    fn params(&self) -> GraphParams {
        GraphParams {
            metric: Metric::L2,
            ..self.0.params()
        }
    }

    fn entry(&self) -> Option<(NodeRef, usize)> {
        self.0.entry()
    }

    fn is_deleted(&self, node: NodeRef) -> Result<bool, S::Error> {
        self.0.is_deleted(node)
    }

    fn neighbors(
        &self,
        node: NodeRef,
        layer: usize,
        out: &mut Vec<NodeRef>,
    ) -> Result<(), S::Error> {
        self.0.neighbors(node, layer, out)
    }

    fn distance(&self, query: &[f32], node: NodeRef) -> Result<f32, S::Error> {
        Ok(self.distance_and_tombstone(query, node)?.0)
    }

    fn distance_and_tombstone(
        &self,
        query: &[f32],
        node: NodeRef,
    ) -> Result<(f32, Option<bool>), S::Error> {
        self.0.distance_under(Metric::L2, query, node)
    }

    fn load_vector(&self, node: NodeRef, out: &mut Vec<f32>) -> Result<(), S::Error> {
        self.0.load_vector(node, out)
    }

    fn attrs(&self, node: NodeRef, out: &mut Vec<AttrValue>) -> Result<(), S::Error> {
        self.0.attrs(node, out)
    }
}

/// Whether two rows, given their squared lengths, are so nearly equally long that inner
/// product and L2 put the rows around them in the same order. Normalized embeddings are,
/// also when they were rounded to four decimals. No row was out of reach until lengths
/// varied by four times this much, even in very tight clusters.
fn is_as_long(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1e-3 * a
}

/// What is known of the rows' lengths, which decide how rows are linked under inner product.
#[derive(Clone, Copy)]
enum Lengths<'a> {
    /// Nothing, so the rows met on the way have to be measured.
    Unknown,
    /// All rows are as long as each other, or the metric is another one.
    Same,
    /// The squared length of every node.
    Each(&'a [f32]),
}

impl Lengths<'_> {
    /// Whether `ids` are all as long as `node`, if that is known.
    fn are_same(self, node: NodeRef, mut ids: impl Iterator<Item = NodeRef>) -> Option<bool> {
        match self {
            Lengths::Unknown => None,
            Lengths::Same => Some(true),
            Lengths::Each(lengths) => {
                let length = lengths[node as usize];
                Some(ids.all(|id| is_as_long(length, lengths[id as usize])))
            }
        }
    }
}

/// How far the node of `cand`, which has an inner product distance from `base`, is from it
/// under L2, and whether it is as long as `base`. `length` is the squared length of `base`.
fn remeasure<S: GraphStore>(
    store: &S,
    base: &[f32],
    length: f32,
    cand: Cand,
) -> Result<(Cand, bool), S::Error> {
    let (dist, _) = store.distance_under(Metric::L2, base, cand.id)?;
    let same = is_as_long(length, dist - length - 2.0 * cand.dist);
    Ok((Cand { dist, id: cand.id }, same))
}

/// [`select_neighbors`] under inner product, for rows that differ in length.
///
/// To inner product the longest rows are the nearest ones, whichever row is asking. Chosen
/// by it alone, the lists all hold the same few long rows: nothing leads to a short row, and
/// not always from one long row to the next. Under L2 a row's neighbors are the ones like
/// it, so every row is a neighbor of some other. But a search takes longer to get to the
/// longest rows by those links alone. So a list has both kinds.
///
/// The neighbors that pass the rule by inner product come first, in up to three quarters of
/// the list. Those that pass it by L2 beside them come next. The leftovers share what room
/// there is in the same way. Copies of other candidates come last.
///
/// `by_product` and `by_l2` can be different rows. The distances in the list are inner
/// products, whichever found the neighbor.
fn select_by_both<S: GraphStore>(
    store: &S,
    node: NodeRef,
    base: &[f32],
    by_product: &[Cand],
    mut by_l2: Vec<Cand>,
    m: usize,
    selecting: &mut Selecting,
) -> Result<Selection, S::Error> {
    // The node's own copies have their places whatever else there is. By inner product
    // longer rows are nearer than they are, so it is the L2 search that is sure to meet them.
    let (mut own, mut spare) = (Vec::new(), Vec::new());
    for &cand in by_l2.iter().take_while(|c| c.dist == 0.0) {
        if is_copy(store, base, cand, &mut selecting.vector)? {
            own.push(cand);
        }
    }
    let copies_of_base: Vec<NodeRef> = own.iter().map(|c| c.id).collect();
    let is_other = |c: &Cand| !copies_of_base.contains(&c.id);
    if !own.is_empty() {
        by_l2.retain(is_other);
        place_own_copies(node, &mut own, &mut spare, m);
    }
    let room = m - own.len();

    let others = by_product.iter().filter(|c| is_other(c));
    let others = others.map(|&c| (c, None));
    let none = Vec::with_capacity(room);
    let product = apply_rule(store, node, base, others, none, room, selecting)?;
    let most = room.saturating_sub((room / 4).max(1));
    let mut kept = product.passed;
    let more = kept.split_off(kept.len().min(most));

    // A copy of a kept neighbor would fail beside it and pass for an ordinary leftover.
    by_l2.retain(|c| kept.iter().chain(&product.copies).all(|k| k.id != c.id));
    let by_l2 = by_l2.into_iter().map(|c| (c, None));
    let l2 = apply_rule(&UnderL2(store), node, base, by_l2, kept, room, selecting)?;
    let mut list = l2.passed;

    let for_l2 = (room - list.len()) / 4;
    for (from, until) in [
        (more, room - for_l2),
        (product.failed, room - for_l2),
        (l2.failed, room),
        (spare, room),
        (product.copies, room),
        (l2.copies, room),
    ] {
        for cand in from {
            if list.len() >= until {
                break;
            }
            if list.iter().all(|c| c.id != cand.id) {
                list.push(cand);
            }
        }
    }
    list.append(&mut own);
    for cand in &mut list {
        cand.dist = match by_product.iter().find(|c| c.id == cand.id) {
            Some(known) => known.dist,
            None => store.distance(base, cand.id)?,
        };
    }
    Ok(Selection {
        list,
        passed: 0,
        judged: 0,
    })
}

/// The list of `node` under inner product once it may hold any of `candidates`, which come
/// nearest first, if it is not known that they are all as long as `node`.
fn select_among<S: GraphStore>(
    store: &S,
    node: NodeRef,
    base: &[f32],
    candidates: &[Cand],
    m: usize,
    selecting: &mut Selecting,
) -> Result<Selection, S::Error> {
    let length = dot(base, base);
    let mut by_l2 = Vec::with_capacity(candidates.len());
    let mut one_length = true;
    for &cand in candidates {
        let (near, same) = remeasure(store, base, length, cand)?;
        by_l2.push(near);
        one_length &= same;
    }
    if one_length {
        let candidates = candidates.iter().map(|&c| (c, None));
        return select_neighbors(store, node, base, candidates, m, selecting);
    }
    by_l2.sort_unstable();
    select_by_both(store, node, base, candidates, by_l2, m, selecting)
}

/// Leave in `scratch.cand_neighbors` what `node`'s list at `layer` becomes once
/// `added` point back at it: the back-edge half of an insert. Past the degree cap
/// the list is pruned with the same heuristic the forward edges use.
fn list_with<S: GraphStore>(
    store: &S,
    node: NodeRef,
    layer: usize,
    added: impl IntoIterator<Item = NodeRef>,
    max_deg: usize,
    scratch: &mut Scratch,
) -> Result<(), S::Error> {
    store.neighbors(node, layer, &mut scratch.cand_neighbors)?;
    scratch.cand_neighbors.extend(added);
    if scratch.cand_neighbors.len() > max_deg {
        store.load_vector(node, &mut scratch.base)?;
        scratch.pruning.clear();
        for &nn in &scratch.cand_neighbors {
            let d = store.distance(&scratch.base, nn)?;
            scratch.pruning.push(Cand { dist: d, id: nn });
        }
        scratch.pruning.sort_unstable();
        let (base, selecting) = (&scratch.base, &mut scratch.selecting);
        let kept = if store.params().metric == Metric::InnerProduct {
            select_among(store, node, base, &scratch.pruning, max_deg, selecting)?
        } else {
            let candidates = scratch.pruning.iter().map(|&cand| (cand, None));
            select_neighbors(store, node, base, candidates, max_deg, selecting)?
        };
        scratch.cand_neighbors.clear();
        scratch.cand_neighbors.extend(kept.ids());
    }
    Ok(())
}

/// The most links [`nearest_copy`] follows on a layer. The layer above leaves few to
/// follow, unless it had no copy to start from.
const CHAIN_STEPS: usize = 256;

/// The copy of the new node `id` with the nearest id on a layer, if there is one to start
/// from: `known`, from the layer above, or one of `met`, nodes at the distance of a copy.
/// Only that copy and those next to it will keep a link back to the new node.
///
/// Among nodes at one distance a search has nothing to go by. The chain of copies does lead
/// there, deleted ones included.
fn nearest_copy<S: GraphStore>(
    store: &S,
    id: NodeRef,
    vector: &[f32],
    layer: usize,
    known: Option<NodeRef>,
    met: impl Iterator<Item = NodeRef>,
    scratch: &mut Scratch,
) -> Result<Option<NodeRef>, S::Error> {
    let buffer = &mut scratch.selecting.vector;
    // The distance is not enough. Under cosine, twice the row is as near as a copy.
    let mut is_copy = |node: NodeRef| -> Result<bool, S::Error> {
        store.load_vector(node, buffer)?;
        Ok(buffer == vector)
    };

    let mut nearest = known;
    for node in met {
        let nearer = nearest.is_none_or(|n| id.abs_diff(node) < id.abs_diff(n));
        if nearer && is_copy(node)? {
            nearest = Some(node);
        }
    }
    let Some(mut nearest) = nearest else {
        return Ok(None);
    };
    for _ in 0..CHAIN_STEPS {
        let from = nearest;
        store.neighbors(from, layer, &mut scratch.neighbors)?;
        for &node in &scratch.neighbors {
            if id.abs_diff(node) < id.abs_diff(nearest) && is_copy(node)? {
                nearest = node;
            }
        }
        if nearest == from {
            break;
        }
    }
    Ok(Some(nearest))
}

/// Add `copy`, a copy of a new row, and its links to `found`. `own` is the distance of a
/// copy from the row.
///
/// The rows around the two are the same, so the new one can have the same links to other
/// rows. Its own search may have met nothing but copies, and a copy with links to other
/// copies only would be a dead end.
fn borrow_links<S: GraphStore>(
    store: &S,
    vector: &[f32],
    own: f32,
    layer: usize,
    copy: NodeRef,
    found: &mut Vec<Cand>,
    scratch: &mut Scratch,
) -> Result<(), S::Error> {
    store.neighbors(copy, layer, &mut scratch.neighbors)?;
    scratch.neighbors.push(copy);
    for &id in &scratch.neighbors {
        if found.iter().any(|c| c.id == id) {
            continue;
        }
        let (dist, deleted) = store.distance_and_tombstone(vector, id)?;
        let deleted = match deleted {
            Some(deleted) => deleted,
            None => store.is_deleted(id)?,
        };
        // Deleted copies are links in the chain like any other.
        if dist == own || !deleted {
            found.push(Cand { dist, id });
        }
    }
    Ok(())
}

/// The neighbors the new node `id` at `level` should have, as `(layer, neighbors)` from the
/// top layer down: the half of an insert that only reads.
///
/// `peers` are nodes the graph does not lead to yet but the new one may still link
/// to, each scored against `vector` and with its level. A lone insert has none; a
/// batch passes the rows that come before this one in it.
///
/// Under inner product the rows it meets decide whether it looks for more by L2, which it
/// need not do if all are as long as the new one. The search goes to the longest rows there
/// are, so it does not miss them.
fn choose_neighbors<S: GraphStore>(
    store: &S,
    id: NodeRef,
    vector: &[f32],
    level: usize,
    peers: &[(Cand, usize)],
    lengths: Lengths,
    scratch: &mut Scratch,
) -> Result<Vec<(usize, Selection)>, S::Error> {
    let params = store.params();
    let found = find_neighbors(store, id, vector, level, peers, scratch)?;
    let mut chosen = Vec::with_capacity(found.len());

    let length = dot(vector, vector);
    let met = || found.iter().flat_map(|(_, found)| found);
    let one_length = if params.metric != Metric::InnerProduct {
        true
    } else if let Some(same) = lengths.are_same(id, met().map(|c| c.id)) {
        same
    } else {
        let mut same = true;
        for &cand in met() {
            same = remeasure(store, vector, length, cand)?.1;
            if !same {
                break;
            }
        }
        same
    };
    if one_length {
        for (lc, found) in found {
            let candidates = found.into_iter().map(|cand| (cand, None));
            let (m, selecting) = (params.max_degree(lc), &mut scratch.selecting);
            let selected = select_neighbors(store, id, vector, candidates, m, selecting)?;
            chosen.push((lc, selected));
        }
        return Ok(chosen);
    }

    let mut peers = peers.to_vec();
    for (peer, _) in &mut peers {
        *peer = remeasure(store, vector, length, *peer)?.0;
    }
    let near = find_neighbors(&UnderL2(store), id, vector, level, &peers, scratch)?;
    for ((lc, found), (_, near)) in found.into_iter().zip(near) {
        let (m, selecting) = (params.max_degree(lc), &mut scratch.selecting);
        let selected = select_by_both(store, id, vector, &found, near, m, selecting)?;
        chosen.push((lc, selected));
    }
    Ok(chosen)
}

/// The rows near the new node `id` on each of its layers, nearest first, for
/// [`choose_neighbors`] to choose from.
fn find_neighbors<S: GraphStore>(
    store: &S,
    id: NodeRef,
    vector: &[f32],
    level: usize,
    peers: &[(Cand, usize)],
    scratch: &mut Scratch,
) -> Result<Vec<(usize, Vec<Cand>)>, S::Error> {
    let params = store.params();
    let entry = store.entry();
    // Nothing has a neighbor above the highest node there is.
    let peer_top = peers.iter().map(|&(_, level)| level).max();
    let Some(top) = entry.map(|(_, level)| level).max(peer_top) else {
        return Ok(Vec::new());
    };
    // Build never filters, so no allowance is ever drawn on; the counters ride
    // along because one layer search serves both paths.
    let own = params.metric.distance(vector, vector);
    let own = own.map_err(HnswError::from)?;
    let mut build = Traversal::inserting(own);
    let entry = match entry {
        Some((node, level)) => Some((Start::scored(store, vector, node, &mut build)?, level)),
        None => None,
    };
    let mut starts: Vec<Start> = entry.iter().map(|&(start, _)| start).collect();

    // The copy of the new node with the nearest id so far.
    let mut copy = None;

    // From the top down to just above the new node's level.
    if let Some((_, entry_level)) = entry {
        for lc in ((level + 1)..=entry_level).rev() {
            descend(store, vector, &mut starts, lc, None, &mut build, scratch)?;
            let met = starts.iter().filter(|s| s.cand.dist == own);
            let met = met.map(|s| s.cand.id);
            copy = nearest_copy(store, id, vector, lc, copy, met, scratch)?;
        }
    }

    let highest = level.min(top);
    let mut layers = Vec::with_capacity(highest + 1);
    for lc in (0..=highest).rev() {
        let mut found = Vec::new();
        if let Some((start, _)) = entry.filter(|&(_, entry_level)| lc <= entry_level) {
            found = search_layer(
                store,
                vector,
                &starts,
                params.ef_construction,
                lc,
                None,
                &mut build,
                scratch,
                params.m,
            )?;
            starts.clear();
            starts.extend(found.iter().map(Start::found));
            if starts.is_empty() {
                starts.push(start);
            }
            let met = found.iter().filter(|c| c.dist == own).map(|c| c.id);
            copy = nearest_copy(store, id, vector, lc, copy, met, scratch)?;
            if let Some(copy) = copy {
                borrow_links(store, vector, own, lc, copy, &mut found, scratch)?;
            }
        }
        if !peers.is_empty() {
            let here = peers.iter().filter(|&&(_, level)| lc <= level);
            found.extend(here.map(|&(cand, _)| cand));
        }
        found.sort_unstable();
        // Neither copies of the row nor the rest may keep the others out.
        let mut others = 0;
        found.retain(|c| {
            others += usize::from(c.dist != own);
            c.dist == own || others <= params.ef_construction
        });
        layers.push((lc, found));
    }
    Ok(layers)
}

/// Approximate k-NN search over any [`GraphStore`]. Returns up to `k`
/// `(distance, node)` pairs, nearest first; `predicate` restricts results to
/// matching nodes while still routing through non-matching ones. This is the one
/// implementation of the search, run over both the in-memory graph and the paged
/// one.
pub fn search_generic<S: GraphStore>(
    store: &S,
    query: &[f32],
    k: usize,
    ef_search: usize,
    predicate: Option<&Predicate>,
) -> Result<(Ranking, SearchCost), S::Error> {
    let (entry, entry_level) = match store.entry() {
        Some(e) => e,
        None => return Ok((Vec::new(), SearchCost::default())),
    };
    if k == 0 {
        return Ok((Vec::new(), SearchCost::default()));
    }
    let params = store.params();
    if query.len() != params.dim {
        return Err(HnswError::DimensionMismatch {
            expected: params.dim,
            got: query.len(),
        }
        .into());
    }

    let filtered = predicate_is_filtered(predicate);
    let ef = ef_search.max(k);
    let mut tr = if filtered {
        Traversal::for_ef(ef)
    } else {
        Traversal::unfiltered()
    };
    let mut scratch = Scratch::default();
    let m = params.m;
    if filtered {
        scratch.reserve_for_filtered(ef, m);
    }
    let mut starts = vec![Start::scored(store, query, entry, &mut tr)?];
    let mut seeds: Vec<Start> = Vec::new();
    let mut probe: Vec<Start> = Vec::new();

    for lc in (1..=entry_level).rev() {
        // Navigation looks for the nearest nodes whether they match or not: the answer to
        // "which are nearest" does not depend on the filter, only how hard to look does.
        let filter = active_filter(predicate);
        descend(store, query, &mut starts, lc, filter, &mut tr, &mut scratch)?;
        if filtered {
            // ...but *where to start looking* does: layer 0 needs a node that matches, to
            // start inside the matching region rather than tens of hops from it. See
            // `docs/FILTERING.md` § 2. Usually navigation has met one.
            let mut near = None;
            for start in &starts {
                let Start { cand, deleted } = *start;
                if store_admissible(store, cand.id, deleted, predicate, &mut scratch.verdicts)? {
                    near = Some(*start);
                    break;
                }
            }
            if let Some(near) = near {
                // The one from the layer above can still be the nearer.
                if seeds.first().is_none_or(|seed| near.cand < seed.cand) {
                    seeds.clear();
                    seeds.push(near);
                }
                continue;
            }
            // If not, the layer is probed for one. The nearest node is way in enough: its
            // neighbors are the other near ones.
            probe.clear();
            probe.extend(starts.first());
            probe.extend_from_slice(&seeds);
            let found = search_layer(
                store,
                query,
                &probe,
                1,
                lc,
                predicate,
                &mut tr,
                &mut scratch,
                m,
            )?;
            seeds.clear();
            seeds.extend(found.iter().map(Start::found));
        }
    }
    if filtered {
        // Each start is explored whether it matches or not, and a filtered search can
        // explore only so many nodes: a small one would spend them all on its way in.
        starts.truncate(ef);
        tr.refill_detours(ef);
    }
    starts.extend_from_slice(&seeds);

    let mut w = search_layer(
        store,
        query,
        &starts,
        ef,
        0,
        predicate,
        &mut tr,
        &mut scratch,
        m,
    )?;
    w.truncate(k);
    Ok((w.into_iter().map(|c| (c.dist, c.id)).collect(), tr.cost))
}

/// Put the rows of an L2 search that tie at an end of the `f32` range in order of
/// their true distance.
///
/// The search ranks by the squared distance, which is infinite for vectors more
/// than about 1.8e19 apart and 0 or imprecise for ones less than about 1e-19
/// apart. Rows out there come back in no particular order, while
/// [`l2_distance`] still tells them apart, so a caller that promises its rows in
/// distance order must settle them. `found` is what [`search_generic`] returned;
/// a row that ties with no other is not read again.
pub fn settle_l2_ties<S: GraphStore>(
    store: &S,
    query: &[f32],
    found: &mut [(f32, NodeRef)],
) -> Result<(), S::Error> {
    let mut vector = Vec::new();
    let mut settled = Vec::new();
    for ties in found.chunk_by_mut(|a, b| a.0 == b.0) {
        if ties.len() < 2 || ties[0].0.is_normal() {
            continue;
        }
        settled.clear();
        for &(_, id) in ties.iter() {
            store.load_vector(id, &mut vector)?;
            let dist = l2_distance(query, &vector).map_err(HnswError::from)?;
            settled.push(Cand { dist, id });
        }
        settled.sort_unstable();
        for (tie, cand) in ties.iter_mut().zip(&settled) {
            tie.1 = cand.id;
        }
    }
    Ok(())
}

/// Refuse a vector a graph with these parameters cannot hold.
fn check_vector(params: &GraphParams, vector: &[f32]) -> Result<(), HnswError> {
    if vector.is_empty() {
        return Err(HnswError::EmptyVector);
    }
    // Refused on the way in, not only on the way back: a graph that accepted a
    // wider vector could serialize to something it could never read back.
    if vector.len() > HnswParams::MAX_DIM {
        return Err(HnswError::DimensionTooLarge {
            got: vector.len(),
            max: HnswParams::MAX_DIM,
        });
    }
    if params.dim != 0 && vector.len() != params.dim {
        return Err(HnswError::DimensionMismatch {
            expected: params.dim,
            got: vector.len(),
        });
    }
    Ok(())
}

/// Insert a vector, its attribute row and the store's payload into any
/// [`GraphStoreMut`], returning the new node. The one implementation of HNSW
/// insertion, run over both the in-memory graph and the paged one: level
/// assignment, descent, per-layer beam search, neighbor selection and back-edge
/// pruning. `Hnsw::insert` is a thin wrapper over it.
pub fn insert_into<S: GraphStoreMut>(
    store: &mut S,
    vector: &[f32],
    attrs: &[AttrValue],
    payload: S::Payload,
) -> Result<NodeRef, S::Error> {
    let params = store.params();
    check_vector(&params, vector)?;

    let level = store.next_level()?;
    let id = store.add_node(level, vector, attrs, payload)?;

    let Some((_, entry_level)) = store.entry() else {
        store.set_entry(id, level)?;
        return Ok(id);
    };

    // The new node's own list at every layer first, and only then the back-edges that
    // make it reachable. A store that persists each change on its own can stop
    // between any two of them — a crash, an error — and a node something points
    // at must already lead on, at every layer, or a descent that lands on it
    // finds nothing below. Deferring the back-edges changes no result: a
    // layer's search reads only that layer's lists, and the new node is not
    // reachable at a layer until its back-edges there are written.
    let mut scratch = Scratch::default();
    let chosen = choose_neighbors(
        store,
        id,
        vector,
        level,
        &[],
        Lengths::Unknown,
        &mut scratch,
    )?;
    let chosen: Vec<(usize, Vec<NodeRef>)> = chosen
        .into_iter()
        .map(|(lc, selected)| (lc, selected.ids().collect()))
        .collect();
    for (lc, selected) in &chosen {
        store.set_neighbors(id, *lc, selected)?;
    }
    for (lc, selected) in &chosen {
        for &n in selected {
            list_with(store, n, *lc, [id], params.max_degree(*lc), &mut scratch)?;
            store.set_neighbors(n, *lc, &scratch.cand_neighbors)?;
        }
    }

    if level > entry_level {
        store.set_entry(id, level)?;
    }

    Ok(id)
}

/// Errors from decoding a graph serialized by [`Hnsw::to_bytes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HnswDecodeError {
    /// The input ended before the encoding said it would.
    Truncated,
    /// The input doesn't start with the serialized-graph magic.
    BadMagic,
    /// The format version is one this build doesn't understand.
    UnsupportedVersion { got: u16 },
    /// A structurally impossible value (bad metric code, id out of range, …).
    Invalid(&'static str),
}

impl std::fmt::Display for HnswDecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HnswDecodeError::Truncated => write!(f, "serialized graph is truncated"),
            HnswDecodeError::BadMagic => write!(f, "not a serialized graph (bad magic)"),
            HnswDecodeError::UnsupportedVersion { got } => {
                write!(f, "unsupported graph format version {got}")
            }
            HnswDecodeError::Invalid(what) => write!(f, "invalid serialized graph: {what}"),
        }
    }
}

impl std::error::Error for HnswDecodeError {}

const CODEC_MAGIC: u32 = 0x4248_4E57; // "BHNW"
/// Bumped to 2 when attribute rows joined the payload. Version 1 blobs are
/// rejected rather than read as attribute-free: a filtered scan over silently
/// missing attributes returns *zero rows* instead of failing, so a loud
/// `UnsupportedVersion` (rebuild the index) is the safer incompatibility. No
/// release ever wrote a v1 blob.
const CODEC_VERSION: u16 = 2;

// Attribute value tags. `Null` carries no payload; the numeric variants carry
// 8 little-endian bytes, floats as raw bits so a `NaN` survives the round trip.
const ATTR_TAG_NULL: u8 = 0;
const ATTR_TAG_INT: u8 = 1;
const ATTR_TAG_FLOAT: u8 = 2;

/// Append one attribute row, length-prefixed, in the graph codec's encoding.
pub fn write_attr_row(out: &mut Vec<u8>, row: &[AttrValue]) {
    out.extend_from_slice(&(row.len() as u64).to_le_bytes());
    for value in row {
        match value {
            AttrValue::Null => out.push(ATTR_TAG_NULL),
            AttrValue::Int(v) => {
                out.push(ATTR_TAG_INT);
                out.extend_from_slice(&v.to_le_bytes());
            }
            AttrValue::Float(v) => {
                out.push(ATTR_TAG_FLOAT);
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
    }
}

/// Read one length-prefixed attribute row written by [`write_attr_row`].
pub fn read_attr_row<S: GraphBytes + ?Sized>(r: &mut S) -> Result<Vec<AttrValue>, HnswDecodeError> {
    let count = r.read_len()?;
    // Every value costs at least a tag byte, so a count exceeding what is left
    // is corrupt -- checked before reserving, like every other count in this
    // format.
    if count > r.remaining() {
        return Err(HnswDecodeError::Truncated);
    }
    // The reservation is clamped separately, because that check alone is weaker
    // here than for the fixed-width counts: an all-`Null` row is 1 byte per
    // value but 16 bytes per value in memory, so the count on its own would let
    // a crafted blob reserve 16x the bytes it supplies. A `Null`-heavy row
    // simply grows the vector instead.
    let mut row = Vec::with_capacity(count.min(r.remaining() / 9));
    for _ in 0..count {
        row.push(match r.u8()? {
            ATTR_TAG_NULL => AttrValue::Null,
            ATTR_TAG_INT => AttrValue::Int(r.u64()? as i64),
            ATTR_TAG_FLOAT => AttrValue::Float(f64::from_bits(r.u64()?)),
            _ => return Err(HnswDecodeError::Invalid("bad attribute tag")),
        });
    }
    Ok(row)
}

/// Bounds-checked little-endian reader over untrusted bytes. Every accessor
/// errors (never panics) past the end of the buffer.
struct ByteReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], HnswDecodeError> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&end| end <= self.buf.len())
            .ok_or(HnswDecodeError::Truncated)?;
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }
}

impl GraphBytes for ByteReader<'_> {
    fn read_exact(&mut self, out: &mut [u8]) -> Result<(), HnswDecodeError> {
        out.copy_from_slice(self.take(out.len())?);
        Ok(())
    }

    fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }
}

/// Reads from a slice, so callers already holding the bytes — and the framing
/// tests — drive exactly the same code as a page walk.
impl GraphBytes for &[u8] {
    fn read_exact(&mut self, out: &mut [u8]) -> Result<(), HnswDecodeError> {
        if out.len() > self.len() {
            return Err(HnswDecodeError::Truncated);
        }
        let (head, tail) = self.split_at(out.len());
        out.copy_from_slice(head);
        *self = tail;
        Ok(())
    }

    fn remaining(&self) -> usize {
        self.len()
    }
}

/// The serialized bytes of a graph, consumed strictly front to back.
///
/// Reading through this trait lets one decoder serve a plain slice or a source
/// that delivers the bytes a piece at a time, without materializing them whole.
pub trait GraphBytes {
    /// Fill `out` completely, or fail if fewer bytes remain.
    fn read_exact(&mut self, out: &mut [u8]) -> Result<(), HnswDecodeError>;

    /// Bytes not yet consumed. The decoder bounds its allocations by this, so an
    /// implementation must never report more than it can actually supply.
    fn remaining(&self) -> usize;

    /// Read one little-endian value of the named width, advancing the source.
    fn u8(&mut self) -> Result<u8, HnswDecodeError> {
        let mut b = [0u8; 1];
        self.read_exact(&mut b)?;
        Ok(b[0])
    }

    fn u16(&mut self) -> Result<u16, HnswDecodeError> {
        let mut b = [0u8; 2];
        self.read_exact(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }

    fn u32(&mut self) -> Result<u32, HnswDecodeError> {
        let mut b = [0u8; 4];
        self.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn u64(&mut self) -> Result<u64, HnswDecodeError> {
        let mut b = [0u8; 8];
        self.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    /// A `u64` that must fit in `usize` (counts, ids, sizes).
    fn read_len(&mut self) -> Result<usize, HnswDecodeError> {
        usize::try_from(self.u64()?)
            .map_err(|_| HnswDecodeError::Invalid("value exceeds address space"))
    }

    /// Whether every byte has been consumed.
    fn done(&self) -> bool {
        self.remaining() == 0
    }
}

impl Hnsw {
    /// Upper bound on the byte length of this graph's serialization, walking
    /// the real per-node layer and attribute counts rather than assuming the
    /// degree caps — a node above layer 0 carries one neighbor list per level,
    /// which a per-node constant understates. Exact unless a row holds `Null`s,
    /// which encode to 1 byte where this budgets 9. Use it to size a buffer
    /// before [`Hnsw::to_bytes_into`].
    pub fn serialized_len_hint(&self) -> usize {
        // Header, then per node: tombstone flag, level count, vector, attribute
        // count, each layer's own count, and the ids and values themselves.
        let mut total = 76 + self.n * (17 + self.dim * 4);
        for id in 0..self.n {
            for layer in 0..self.levels(id) {
                total += 8 + self.neighbors(id, layer).len() * 8;
            }
            total += self.attrs[id].len() * 9;
        }
        total
    }

    /// Serialize the graph to a self-contained, versioned little-endian blob.
    /// The PRNG state is included, so a graph restored with [`Hnsw::from_bytes`]
    /// continues inserting exactly as the original would have.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.serialized_len_hint());
        self.to_bytes_into(&mut out);
        out
    }

    /// Append this graph's serialization to `out`. Lets a caller frame the
    /// graph into a larger buffer (e.g. a length-prefixed on-disk payload)
    /// without allocating a standalone graph blob first.
    pub fn to_bytes_into(&self, out: &mut Vec<u8>) {
        out.reserve(self.serialized_len_hint());
        out.extend_from_slice(&CODEC_MAGIC.to_le_bytes());
        out.extend_from_slice(&CODEC_VERSION.to_le_bytes());
        out.push(self.metric.code());
        out.push(0); // reserved
        out.extend_from_slice(&(self.m as u64).to_le_bytes());
        out.extend_from_slice(&self.gamma.to_bits().to_le_bytes());
        out.extend_from_slice(&(self.ef_construction as u64).to_le_bytes());
        out.extend_from_slice(&(self.dim as u64).to_le_bytes());
        out.extend_from_slice(&(self.max_layer as u64).to_le_bytes());
        out.extend_from_slice(&self.seed.to_le_bytes());
        out.extend_from_slice(&self.rng.to_le_bytes());
        let entry = self.entry_point.map_or(u64::MAX, |e| e as u64);
        out.extend_from_slice(&entry.to_le_bytes());
        out.extend_from_slice(&(self.n as u64).to_le_bytes());
        for id in 0..self.n {
            out.push(u8::from(self.deleted[id]));
            out.extend_from_slice(&(self.levels(id) as u64).to_le_bytes());
            for x in self.vector(id) {
                out.extend_from_slice(&x.to_le_bytes());
            }
            for layer in 0..self.levels(id) {
                let ids = self.neighbors(id, layer);
                out.extend_from_slice(&(ids.len() as u64).to_le_bytes());
                for &neighbor in ids {
                    out.extend_from_slice(&(neighbor as u64).to_le_bytes());
                }
            }
            write_attr_row(out, &self.attrs[id]);
        }
    }

    /// Reconstruct a graph serialized by [`Hnsw::to_bytes`].
    ///
    /// Validates everything needed for memory safety (magic, version, id
    /// ranges, flag values); the graph's *quality* invariants (degree caps,
    /// neighbor choice) are trusted as-is, since a well-formed-but-worse graph
    /// only degrades recall, never safety.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, HnswDecodeError> {
        Self::from_graph_bytes(&mut ByteReader::new(bytes))
    }

    /// Decode from any [`GraphBytes`] source. The storage layer uses this to
    /// decode straight out of index pages, which avoids assembling the whole
    /// serialized blob in memory only to read it once and drop it.
    pub fn from_graph_bytes<S: GraphBytes + ?Sized>(r: &mut S) -> Result<Self, HnswDecodeError> {
        if r.u32()? != CODEC_MAGIC {
            return Err(HnswDecodeError::BadMagic);
        }
        let version = r.u16()?;
        if version != CODEC_VERSION {
            return Err(HnswDecodeError::UnsupportedVersion { got: version });
        }
        let metric =
            Metric::from_code(r.u8()?).ok_or(HnswDecodeError::Invalid("unknown metric code"))?;
        let _reserved = r.u8()?;
        let m = r.read_len()?;
        // Bounded on both sides. The upper bound is not cosmetic: `m` and
        // `gamma` below size the link storage, and that is the one allocation
        // here the payload's own length does not constrain. A Rust allocation
        // that fails aborts the process instead of raising an error a session
        // can catch, so an unbounded one turns a corrupt index into a crash of
        // every backend.
        if !(2..=HnswParams::MAX_M).contains(&m) {
            return Err(HnswDecodeError::Invalid("m out of range"));
        }
        let gamma = f32::from_bits(r.u32()?);
        if !gamma.is_finite() || !(1.0..=HnswParams::MAX_GAMMA).contains(&gamma) {
            return Err(HnswDecodeError::Invalid("gamma out of range"));
        }
        // Same derivation `new()` uses, so a decoded graph's degree caps and ef
        // floor match a freshly built one's.
        let (_, m_cap, m0_cap, ml, ef_floor) = Self::derived_params(m, gamma);
        if m0_cap > HnswParams::MAX_LAYER0_DEGREE {
            return Err(HnswDecodeError::Invalid("degree cap out of range"));
        }
        let ef_construction = r.read_len()?;
        if ef_construction < ef_floor {
            return Err(HnswDecodeError::Invalid("ef_construction below floor"));
        }
        let dim = r.read_len()?;
        if dim > HnswParams::MAX_DIM {
            return Err(HnswDecodeError::Invalid("dimension out of range"));
        }
        let max_layer = r.read_len()?;
        if max_layer > HnswParams::MAX_LAYER {
            return Err(HnswDecodeError::Invalid("top layer out of range"));
        }
        let seed = r.u64()?;
        let rng = r.u64()?;
        // Encoded graphs come from `new()`, which never produces a zero seed
        // or zero PRNG state (xorshift preserves nonzero-ness).
        if seed == 0 || rng == 0 {
            return Err(HnswDecodeError::Invalid("PRNG state must be nonzero"));
        }
        let entry_raw = r.u64()?;
        let n = r.read_len()?;
        let entry_point = if entry_raw == u64::MAX {
            None
        } else {
            let e = usize::try_from(entry_raw)
                .ok()
                .filter(|&e| e < n)
                .ok_or(HnswDecodeError::Invalid("entry point out of range"))?;
            Some(e)
        };
        if n > 0 && entry_point.is_none() {
            return Err(HnswDecodeError::Invalid(
                "nonempty graph without entry point",
            ));
        }
        if n > 0 && dim == 0 {
            return Err(HnswDecodeError::Invalid(
                "nonempty graph with zero dimension",
            ));
        }

        let vector_bytes = dim
            .checked_mul(4)
            .ok_or(HnswDecodeError::Invalid("dimension out of range"))?;
        // Pre-size from `n` only up to what the remaining bytes could possibly
        // hold, so a corrupt count can't trigger a huge allocation. Same
        // pattern below for per-node level and link counts. `saturating_add`
        // because `vector_bytes` can be near `usize::MAX` on a crafted blob.
        let min_node_bytes = 25usize.saturating_add(vector_bytes);
        let plausible_n = n.min(r.remaining() / min_node_bytes);
        // Ceiling on the link slots the whole graph may reserve.
        //
        // The header bounds alone do not constrain this. Fixed stride reserves a
        // node's full degree cap on every layer it claims, so one 8-byte layer
        // count can reserve `cap * 4` bytes of padding the payload never has to
        // fill — a node declaring the maximum layers with no neighbours at all
        // costs a few hundred bytes and reserves a few hundred kilobytes. At the
        // permitted extremes that is a thousandfold, and a Vec reservation that
        // fails aborts the process rather than raising an error a session can
        // catch, which for an extension means every backend dies.
        //
        // A graph a build actually produces reserves roughly one slot per
        // neighbour it stores, and stores each neighbour as 8 payload bytes, so
        // slots land near payload/8. Allowing one slot per payload byte leaves
        // eight times that headroom — ample for a sparse graph, far under what
        // the padding trick needs.
        //
        // The floor covers small graphs, where a node's full stride dwarfs a
        // short payload. It has to clear what a *build* actually produces at the
        // densest legal settings, not just what looks generous: at m = 2 with
        // gamma = 512 the layer-0 cap lands exactly on its ceiling, half the
        // nodes draw a second layer, and a few hundred nodes then reserve past
        // 256K slots — rejecting one of those would make an index that exists
        // permanently unreadable, which is worse than the allocation it guards
        // against. Sized to clear the worst observed by a wide margin; at any
        // size where an attacker gains from the padding, `remaining` dominates
        // and the floor is irrelevant.
        let max_slots = r.remaining().saturating_add(1 << 22);
        // Sized from `plausible_n` so the decode does not reallocate, and flat so
        // it does not allocate per node at all. `links` is sized for the common
        // case of a single layer; nodes above layer 0 grow it, which is rare.
        let slot0 = m0_cap + 1;
        let slot_up = m_cap + 1;
        let mut vectors: Vec<f32> = Vec::with_capacity(plausible_n * dim);
        let mut layer_base: Vec<u32> = Vec::with_capacity(plausible_n + 1);
        layer_base.push(0);
        let mut link_counts: Vec<u32> = Vec::with_capacity(plausible_n);
        // Clamped by the same ceiling as the per-node growth below: the
        // reservation is itself an allocation, and sizing it from the header
        // alone is how a small payload asks for gigabytes up front.
        let mut links: Vec<u32> = Vec::with_capacity((plausible_n * slot0).min(max_slots));
        let mut attrs: Vec<Vec<AttrValue>> = Vec::with_capacity(plausible_n);
        let mut scratch: Vec<u8> = Vec::new();
        let mut deleted: Vec<bool> = Vec::with_capacity(plausible_n);
        for _ in 0..n {
            deleted.push(match r.u8()? {
                0 => false,
                1 => true,
                _ => return Err(HnswDecodeError::Invalid("bad tombstone flag")),
            });
            let levels = r.read_len()?;
            if levels == 0 {
                return Err(HnswDecodeError::Invalid("node with no layers"));
            }
            if levels - 1 > max_layer {
                return Err(HnswDecodeError::Invalid("node above the top layer"));
            }
            // Read through a reusable scratch buffer rather than borrowing: a
            // page source has no contiguous slice to lend. The buffer is one
            // vector wide and stays hot in cache, so this costs far less than
            // assembling the whole blob to borrow from.
            scratch.resize(vector_bytes, 0);
            r.read_exact(&mut scratch)?;
            vectors.extend(
                scratch
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c)),
            );
            if levels > r.remaining() / 8 {
                return Err(HnswDecodeError::Truncated);
            }
            layer_base.push(
                u32::try_from(link_counts.len() + levels)
                    .map_err(|_| HnswDecodeError::Invalid("too many layers"))?,
            );
            let node_slots = slot0 + (levels - 1) * slot_up;
            let node_start = links.len();
            if node_start.saturating_add(node_slots) > max_slots {
                return Err(HnswDecodeError::Invalid(
                    "link storage exceeds what the payload could describe",
                ));
            }
            links.resize(node_start + node_slots, 0);
            for layer in 0..levels {
                let count = r.read_len()?;
                let cap = if layer == 0 { m0_cap } else { m_cap };
                if count > cap {
                    return Err(HnswDecodeError::Invalid("neighbor list over degree cap"));
                }
                if count > r.remaining() / 8 {
                    return Err(HnswDecodeError::Truncated);
                }
                let within = if layer == 0 {
                    0
                } else {
                    slot0 + (layer - 1) * slot_up
                };
                let start = node_start + within;
                for slot in 0..count {
                    let id = r.read_len()?;
                    if id >= n {
                        return Err(HnswDecodeError::Invalid("link target out of range"));
                    }
                    links[start + slot] = id as u32;
                }
                link_counts.push(count as u32);
            }

            attrs.push(read_attr_row(r)?);
        }
        if !r.done() {
            return Err(HnswDecodeError::Invalid("trailing bytes"));
        }

        // `insert` maintains "the entry point owns the top layer"; a graph
        // violating it would panic in a later insert's layer indexing, so
        // reject it here. This also bounds max_layer by a real node's layer
        // count, keeping search's top-down descent finite.
        match entry_point {
            Some(e) => {
                // `- 1` cannot underflow: every node has ≥ 1 layer.
                let entry_levels = (layer_base[e + 1] - layer_base[e]) as usize;
                if entry_levels - 1 != max_layer {
                    return Err(HnswDecodeError::Invalid(
                        "entry point does not own the top layer",
                    ));
                }
            }
            None => {
                if max_layer != 0 {
                    return Err(HnswDecodeError::Invalid(
                        "empty graph with nonzero top layer",
                    ));
                }
            }
        }

        Ok(Self {
            metric,
            m,
            gamma,
            m_cap,
            m0_cap,
            ef_construction,
            ml,
            dim,
            seed,
            n,
            vectors,
            layer_base,
            link_counts,
            links,
            attrs,
            deleted,
            entry_point,
            max_layer,
            rng,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::Atom;
    use std::ops::Bound;

    /// Build an index over `n` deterministic random vectors of dimension `dim`.
    fn build(n: usize, dim: usize, seed: u64) -> (Hnsw, Vec<Vec<f32>>) {
        build_gamma(n, dim, seed, 1.0)
    }

    /// Like [`build`], with an explicit edge-density multiplier.
    fn build_gamma(n: usize, dim: usize, seed: u64, gamma: f32) -> (Hnsw, Vec<Vec<f32>>) {
        let mut data_rng = seed ^ 0xABCD_EF01;
        let mut h = Hnsw::new(HnswParams {
            m: 8,
            ef_construction: 50,
            gamma,
            metric: Metric::L2,
            seed,
        });
        let mut data = Vec::with_capacity(n);
        for _ in 0..n {
            let v: Vec<f32> = (0..dim).map(|_| next_f64(&mut data_rng) as f32).collect();
            h.insert(v.clone()).expect("insert");
            data.push(v);
        }
        (h, data)
    }

    /// FNV-1a over the full graph structure (links, entry point, max layer).
    /// Stable across platforms and std versions, unlike `DefaultHasher`.
    fn graph_fingerprint(h: &Hnsw) -> u64 {
        const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
        const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
        let mut hash = FNV_OFFSET;
        let mut mix = |x: u64| {
            for b in x.to_le_bytes() {
                hash ^= b as u64;
                hash = hash.wrapping_mul(FNV_PRIME);
            }
        };
        for id in 0..h.len() {
            let levels = h.levels(id);
            mix(levels as u64);
            for lc in 0..levels {
                let nbrs = h.neighbors(id, lc);
                mix(nbrs.len() as u64);
                for &n in nbrs {
                    mix(n as u64);
                }
            }
        }
        mix(h.entry_point.map(|e| e as u64 + 1).unwrap_or(0));
        mix(h.max_layer as u64);
        hash
    }

    /// Fingerprint of `build(200, 16, 42)` captured from the build code as it was
    /// before `gamma` existed. Guards the promise that γ = 1 reproduces that
    /// graph byte-for-byte; a deliberate algorithm change must update the
    /// constant and say so in the commit message.
    const REFERENCE_FINGERPRINT: u64 = 0xD0A7_2FC5_93B4_C94B;

    #[test]
    fn gamma_one_reproduces_pre_gamma_graph() {
        let (h, _) = build(200, 16, 42);
        assert_eq!(
            graph_fingerprint(&h),
            REFERENCE_FINGERPRINT,
            "graph structure drifted from the pre-gamma build"
        );
    }

    #[test]
    fn invalid_gamma_treated_as_one() {
        for gamma in [0.5, 0.0, -3.0, f32::NAN, f32::INFINITY] {
            let (h, _) = build_gamma(200, 16, 42, gamma);
            assert_eq!(
                graph_fingerprint(&h),
                REFERENCE_FINGERPRINT,
                "gamma = {gamma} did not clamp to 1"
            );
        }
    }

    #[test]
    fn len_and_dim() {
        let (h, _) = build(100, 8, 1);
        assert_eq!(h.len(), 100);
        assert_eq!(h.dim(), 8);
        assert!(!h.is_empty());
    }

    /// Live neighbor lists, which is what the graph's value *is*. The backing
    /// slot array cannot be compared directly: its padding is unspecified, so a
    /// raw comparison both fails on meaningless differences and could pass on a
    /// wrong count that happened to leave matching bytes behind.
    fn adjacency(h: &Hnsw) -> Vec<Vec<Vec<u32>>> {
        (0..h.len())
            .map(|id| {
                (0..h.levels(id))
                    .map(|lc| h.neighbors(id, lc).to_vec())
                    .collect()
            })
            .collect()
    }

    /// A byte source that hands out at most `chunk` bytes per call, so every
    /// multi-byte value in the encoding straddles a boundary at some chunk size.
    /// The storage layer's page walk has exactly this shape; this exercises the
    /// decoder's half of it without a running server.
    struct ChokedSource<'a> {
        buf: &'a [u8],
        pos: usize,
        chunk: usize,
    }

    impl GraphBytes for ChokedSource<'_> {
        fn read_exact(&mut self, out: &mut [u8]) -> Result<(), HnswDecodeError> {
            if out.len() > self.buf.len() - self.pos {
                return Err(HnswDecodeError::Truncated);
            }
            let mut filled = 0;
            while filled < out.len() {
                let take = (out.len() - filled).min(self.chunk);
                out[filled..filled + take].copy_from_slice(&self.buf[self.pos..self.pos + take]);
                self.pos += take;
                filled += take;
            }
            Ok(())
        }

        fn remaining(&self) -> usize {
            self.buf.len() - self.pos
        }
    }

    #[test]
    fn decodes_identically_from_a_fragmented_source() {
        let (h, _) = build(200, 12, 9);
        let bytes = h.to_bytes();
        let whole = Hnsw::from_bytes(&bytes).expect("decode");

        // 1 and 3 split every scalar; 7 lands mid-vector; a prime near the
        // vector width keeps the seams from lining up with node boundaries.
        for chunk in [1usize, 3, 7, 53] {
            let mut src = ChokedSource {
                buf: &bytes,
                pos: 0,
                chunk,
            };
            let piecewise = Hnsw::from_graph_bytes(&mut src).expect("decode");
            assert_eq!(
                adjacency(&piecewise),
                adjacency(&whole),
                "chunk size {chunk} changed the graph"
            );
            assert_eq!(piecewise.vectors, whole.vectors, "chunk size {chunk}");
            assert_eq!(piecewise.entry_point, whole.entry_point);
            assert_eq!(src.remaining(), 0, "chunk size {chunk} left bytes unread");
        }
    }

    /// Header for a blob that is well-formed up to the fields under test, so a
    /// case fails on the bound it targets rather than on framing.
    fn header(m: u64, gamma: f32, max_layer: u64, n: u64) -> Vec<u8> {
        header_ef(m, gamma, max_layer, n, 64)
    }

    /// As [`header`], with an explicit `ef_construction`. A densified graph
    /// floors it at the layer-0 cap, so a fixture using a large gamma has to
    /// supply one or it is rejected before reaching what it meant to test.
    fn header_ef(m: u64, gamma: f32, max_layer: u64, n: u64, ef: u64) -> Vec<u8> {
        header_dim(m, gamma, max_layer, n, ef, 2)
    }

    /// As [`header_ef`], with an explicit `dim`.
    fn header_dim(m: u64, gamma: f32, max_layer: u64, n: u64, ef: u64, dim: u64) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&CODEC_MAGIC.to_le_bytes());
        b.extend_from_slice(&CODEC_VERSION.to_le_bytes());
        b.push(Metric::L2.code());
        b.push(0);
        b.extend_from_slice(&m.to_le_bytes());
        b.extend_from_slice(&gamma.to_bits().to_le_bytes());
        b.extend_from_slice(&ef.to_le_bytes()); // ef_construction
        b.extend_from_slice(&dim.to_le_bytes()); // dim
        b.extend_from_slice(&max_layer.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes()); // seed
        b.extend_from_slice(&1u64.to_le_bytes()); // rng
        b.extend_from_slice(&0u64.to_le_bytes()); // entry point
        b.extend_from_slice(&n.to_le_bytes());
        b
    }

    /// Reports what a decoded graph costs in memory, which is what the cache
    /// ceiling is set against. Ignored by default.
    ///
    /// ```text
    /// cargo test -p brindle-core --release --lib cached_graph_footprint -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore]
    fn cached_graph_footprint() {
        for &(n, dim) in &[(10_000usize, 128usize), (25_000, 128), (50_000, 128)] {
            let mut h = Hnsw::new(HnswParams::default());
            let mut st = 0x2545_F491_4F6C_DD1D_u64;
            for _ in 0..n {
                let v: Vec<f32> = (0..dim)
                    .map(|_| {
                        st ^= st << 13;
                        st ^= st >> 7;
                        st ^= st << 17;
                        (st >> 11) as f32 / (1u64 << 53) as f32
                    })
                    .collect();
                h.insert(v).expect("insert");
            }
            let bytes = h.resident_bytes();
            println!(
                "{n} x {dim}: {:.1} MB resident, {:.0} bytes/node, serialized {:.1} MB",
                bytes as f64 / 1e6,
                bytes as f64 / n as f64,
                h.to_bytes().len() as f64 / 1e6
            );
        }
    }

    /// Reports how close a graph a build actually produces comes to the
    /// decode's slot ceiling. Ignored by default — it is a margin probe rather
    /// than an assertion, and it takes a couple of minutes.
    ///
    /// Run it after changing the floor, `MAX_LAYER0_DEGREE`, or the stride:
    ///
    /// ```text
    /// cargo test -p brindle-core --release --lib slot_ceiling_margin -- --ignored --nocapture
    /// ```
    ///
    /// The floor was raised to 1 << 22 because 1 << 18 refused real graphs. At
    /// the time of writing the worst legitimate case uses 19.5% of the ceiling
    /// (m = 2, gamma = 512, n = 300, dim = 1), against 105% before.
    #[test]
    #[ignore]
    fn slot_ceiling_margin() {
        let mut worst = 0.0f64;
        let mut worst_desc = String::new();
        for &(m, gamma) in &[
            (2usize, 512.0f32),
            (2, 256.0),
            (3, 341.0),
            (4, 256.0),
            (16, 4.0),
            (128, 8.0),
        ] {
            for seed in 1u64..=40 {
                for n in [1usize, 2, 64, 130, 154, 200, 300] {
                    for dim in [1usize, 8] {
                        let mut h = Hnsw::new(HnswParams {
                            m,
                            ef_construction: 4,
                            gamma,
                            metric: Metric::L2,
                            seed,
                        });
                        let mut st = seed | 1;
                        for _ in 0..n {
                            let v: Vec<f32> = (0..dim)
                                .map(|_| {
                                    st ^= st << 13;
                                    st ^= st >> 7;
                                    st ^= st << 17;
                                    (st >> 11) as f32 / (1u64 << 53) as f32
                                })
                                .collect();
                            if h.insert(v).is_err() {
                                break;
                            }
                        }
                        let bytes = h.to_bytes();
                        let budget = (bytes.len() - 76) + (1 << 22);
                        let slots: usize = (0..h.len())
                            .map(|id| (h.m0_cap + 1) + (h.levels(id) - 1) * (h.m_cap + 1))
                            .sum();
                        let ratio = slots as f64 / budget as f64;
                        if ratio > worst {
                            worst = ratio;
                            worst_desc = format!(
                                "m={m} gamma={gamma} n={n} dim={dim} seed={seed} \
                                 slots={slots} budget={budget}"
                            );
                        }
                        assert!(
                            Hnsw::from_bytes(&bytes).is_ok(),
                            "the ceiling refused a graph this build produced: {worst_desc}"
                        );
                    }
                }
            }
        }
        println!(
            "worst legitimate use of the slot ceiling: {:.1}% -- {worst_desc}",
            worst * 100.0
        );
    }

    #[test]
    fn decodes_graphs_built_at_the_densest_legal_settings() {
        // The slot ceiling guards against a payload reserving far more than it
        // describes, and the cost of getting it wrong is asymmetric: too loose
        // risks an allocation abort, too tight makes an index that already
        // exists permanently unreadable. This walks the side the attack-shaped
        // test cannot see.
        //
        // m = 2 with gamma = 512 is the worst legal case, not an arbitrary one:
        // it puts the layer-0 cap exactly on its ceiling while ml = 1/ln 2 sends
        // half the nodes to a second layer, so the wide upper stride is paid on
        // a payload that stays short. Small n is where the per-node stride most
        // outweighs the bytes, so the sizes sweep the region that matters rather
        // than a large graph where `remaining` dominates.
        // Sized to stay quick enough to run on every `cargo test`: the worst
        // configuration is swept properly and the others are sampled, because
        // it is m = 2 / gamma = 512 that puts the ceiling under pressure. The
        // ignored `slot_ceiling_margin` probe beside this one sweeps widely.
        for &(m, gamma) in &[(2usize, 512.0f32), (128, 8.0), (16, 1.0)] {
            for &n in &[1usize, 2, 130, 154, 300] {
                for &dim in &[1usize] {
                    for &seed in &[27u64, 0x9E37_79B9_7F4A_7C15] {
                        let mut h = Hnsw::new(HnswParams {
                            m,
                            ef_construction: 4,
                            gamma,
                            metric: Metric::L2,
                            seed,
                        });
                        let mut state = seed | 1;
                        for _ in 0..n {
                            let v: Vec<f32> = (0..dim)
                                .map(|_| {
                                    state ^= state << 13;
                                    state ^= state >> 7;
                                    state ^= state << 17;
                                    (state >> 11) as f32 / (1u64 << 53) as f32
                                })
                                .collect();
                            h.insert(v).expect("insert");
                        }
                        let bytes = h.to_bytes();
                        Hnsw::from_bytes(&bytes).unwrap_or_else(|e| {
                            panic!(
                                "a graph this build produced will not decode: \
                                 m={m} gamma={gamma} n={n} dim={dim} seed={seed:#x} \
                                 blob={} bytes: {e}",
                                bytes.len()
                            )
                        });
                    }
                }
            }
        }
    }

    #[test]
    fn rejects_a_payload_that_reserves_far_more_than_it_describes() {
        // The header ceilings bound m, the degree cap and the top layer, and a
        // payload sitting exactly *at* all three still gets through them. Fixed
        // stride is what makes that dangerous: a node claiming the maximum
        // layers with no neighbours on any of them costs a few hundred bytes and
        // reserves a few hundred kilobytes, so a megabyte of payload asks for
        // gigabytes. The reservation failing aborts the process rather than
        // raising a catchable error, so this must be refused, not merely slow.
        //
        // m = 2 with gamma = 512 lands the layer-0 cap on its ceiling exactly.
        let m0_cap = 2048usize;
        let m_cap = 1024usize;
        let max_layer = HnswParams::MAX_LAYER;
        let levels = max_layer + 1;
        let nodes = 2000usize;

        // ef_construction is floored at the layer-0 cap for a densified graph,
        // so it has to clear 2048 or the header is refused before the payload
        // this case is actually about is ever read.
        let mut blob = header_ef(2, 512.0, max_layer as u64, nodes as u64, m0_cap as u64);
        for _ in 0..nodes {
            blob.push(0); // not tombstoned
            blob.extend_from_slice(&(levels as u64).to_le_bytes());
            // The header helper declares dim = 2, so supply both components.
            blob.extend_from_slice(&1.0f32.to_le_bytes());
            blob.extend_from_slice(&2.0f32.to_le_bytes());
            for _ in 0..levels {
                blob.extend_from_slice(&0u64.to_le_bytes()); // no neighbours
            }
            blob.extend_from_slice(&0u64.to_le_bytes()); // no attributes
        }

        let reserved_slots = nodes * (m0_cap + 1 + max_layer * (m_cap + 1));
        assert!(
            reserved_slots * 4 > blob.len() * 100,
            "fixture is not amplifying: {} bytes would reserve {} slots",
            blob.len(),
            reserved_slots
        );

        let err = Hnsw::from_bytes(&blob)
            .expect_err("a payload reserving 100x what it describes must be refused");
        assert!(
            matches!(
                err,
                HnswDecodeError::Invalid("link storage exceeds what the payload could describe")
            ),
            "must be refused by the slot ceiling specifically, got {err:?}"
        );
    }

    #[test]
    fn rejects_headers_that_would_size_a_huge_allocation() {
        // Link storage is sized from `m` and `gamma`, which arrive in the blob,
        // and fixed stride reserves a node's whole cap whether or not it uses
        // it — so these fields, unlike the rest, are not bounded by how many
        // bytes the payload actually supplies. A Rust allocation that fails
        // aborts the process rather than raising a catchable error, which for
        // an extension means every backend dies and the server enters crash
        // recovery. A handful of bytes must not be able to ask for terabytes.
        for (label, blob) in [
            ("m beyond the ceiling", header(1 << 40, 1024.0, 0, 1)),
            (
                "m times gamma beyond the degree cap",
                header(128, 1024.0, 0, 1),
            ),
            ("top layer beyond the ceiling", header(16, 1.0, 1 << 40, 1)),
            // The vector read reserves a scratch buffer from `dim` before
            // anything compares it to the payload's length, so an 85-byte blob
            // could ask the allocator for gigabytes — and a failed reservation
            // aborts the process rather than raising a catchable error.
            (
                "dimension beyond the ceiling",
                header_dim(16, 1.0, 0, 1, 64, 1 << 30),
            ),
        ] {
            let err = Hnsw::from_bytes(&blob)
                .expect_err(&format!("{label}: should be rejected, not decoded"));
            assert!(
                matches!(err, HnswDecodeError::Invalid(_)),
                "{label}: expected a validation error, got {err:?}"
            );
        }
    }

    fn assert_degree_caps(h: &Hnsw) {
        for id in 0..h.len() {
            for lc in 0..h.levels(id) {
                let nbrs = h.neighbors(id, lc);
                assert!(
                    nbrs.len() <= h.max_degree(lc),
                    "node {id} layer {lc}: {} neighbors > cap {}",
                    nbrs.len(),
                    h.max_degree(lc)
                );
            }
        }
    }

    #[test]
    fn degree_cap_respected() {
        let (h, _) = build(300, 12, 7);
        assert_degree_caps(&h);
    }

    #[test]
    fn deterministic_for_seed() {
        for gamma in [1.0, 2.0] {
            let (h1, _) = build_gamma(150, 10, 42, gamma);
            let (h2, _) = build_gamma(150, 10, 42, gamma);
            assert_eq!(h1.links, h2.links, "gamma = {gamma}");
            assert_eq!(h1.entry_point, h2.entry_point);
            assert_eq!(h1.max_layer, h2.max_layer);
        }
    }

    #[test]
    fn degree_scales_with_gamma() {
        let avg_layer0_degree = |h: &Hnsw| {
            let total: usize = (0..h.len()).map(|id| h.neighbors(id, 0).len()).sum();
            total as f64 / h.len() as f64
        };
        let (h1, _) = build_gamma(400, 12, 21, 1.0);
        let (h2, _) = build_gamma(400, 12, 21, 2.0);

        // Doubling γ doubles the degree caps; realized average degree (and with it
        // link memory) should grow by well over half that headroom.
        let (d1, d2) = (avg_layer0_degree(&h1), avg_layer0_degree(&h2));
        assert!(
            d2 >= 1.5 * d1,
            "γ=2 avg layer-0 degree {d2:.2} not ≥ 1.5× γ=1's {d1:.2}"
        );

        assert_degree_caps(&h2);
    }

    #[test]
    fn empty_index_state() {
        let h = Hnsw::new(HnswParams::default());
        assert!(h.is_empty());
        assert_eq!(h.len(), 0);
    }

    #[test]
    fn dimension_mismatch_errors() {
        let mut h = Hnsw::new(HnswParams::default());
        h.insert(vec![1.0, 2.0, 3.0]).unwrap();
        assert_eq!(
            h.insert(vec![1.0, 2.0]).unwrap_err(),
            HnswError::DimensionMismatch {
                expected: 3,
                got: 2
            }
        );
    }

    #[test]
    fn empty_vector_errors() {
        let mut h = Hnsw::new(HnswParams::default());
        assert_eq!(h.insert(vec![]).unwrap_err(), HnswError::EmptyVector);
    }

    #[test]
    fn search_on_empty_index_is_empty() {
        let h = Hnsw::new(HnswParams::default());
        assert!(h.search(&[1.0, 2.0], 5, 10).unwrap().is_empty());
    }

    #[test]
    fn search_returns_self_at_rank_zero() {
        let (h, data) = build(200, 16, 3);
        for &probe in &[0usize, 50, 199] {
            let res = h.search(&data[probe], 5, 50).unwrap();
            assert_eq!(
                res[0].1, probe,
                "expected node {probe} at rank 0, got {res:?}"
            );
            assert!(res[0].0 < 1e-6, "self distance not ~0: {}", res[0].0);
        }
    }

    /// Unfiltered recall@10 over 40 queries against an 800-vector build with the
    /// given edge density.
    fn recall_at_10(gamma: f32) -> f64 {
        let (dim, n, k, queries) = (24usize, 800usize, 10usize, 40usize);
        let mut rng = 0x1234_5678u64;
        let mut h = Hnsw::new(HnswParams {
            m: 16,
            ef_construction: 100,
            gamma,
            metric: Metric::L2,
            seed: 99,
        });
        for _ in 0..n {
            let v: Vec<f32> = (0..dim).map(|_| next_f64(&mut rng) as f32).collect();
            h.insert(v).unwrap();
        }

        let mut hits = 0usize;
        for _ in 0..queries {
            let q: Vec<f32> = (0..dim).map(|_| next_f64(&mut rng) as f32).collect();
            let approx = h.search(&q, k, 64).unwrap();
            let exact: HashSet<usize> = h.brute_force(&q, k).unwrap().iter().map(|x| x.1).collect();
            hits += approx.iter().filter(|(_, id)| exact.contains(id)).count();
        }
        hits as f64 / (queries * k) as f64
    }

    #[test]
    fn recall_at_10_beats_threshold() {
        let recall = recall_at_10(1.0);
        assert!(recall >= 0.9, "recall@10 too low: {recall:.3}");
    }

    #[test]
    fn gamma_dense_recall_not_below_baseline() {
        // Densification is for filtered search; it must not cost unfiltered
        // recall. Same 0.9 bar the γ=1 build is held to above.
        let recall = recall_at_10(2.0);
        assert!(recall >= 0.9, "recall@10 at γ=2 too low: {recall:.3}");
    }

    /// Vectors whose squared distances overflow, vanish, or do neither, mixed in
    /// one graph: the rows must still come back in order of distance.
    #[test]
    fn l2_results_are_in_order_at_every_magnitude() {
        let mut rng = 0x5EED_0105u64;
        let mut h = Hnsw::new(HnswParams {
            metric: Metric::L2,
            ..HnswParams::default()
        });
        // Few enough that every row can list every other: the subject here is the
        // order rows come back in, not whether a search reaches them.
        let n = 32;
        for i in 0..n {
            let scale = [1e-40f32, 1e-30, 1e-21, 1.0, 1e18, 1e20, 1e30][i % 7];
            let v: Vec<f32> = (0..8)
                .map(|_| (next_f64(&mut rng) as f32 - 0.5) * scale)
                .collect();
            h.insert(v).unwrap();
        }
        let query = [0.0f32; 8];
        let (mut found, _) = search_generic(&h, &query, n, n, None).unwrap();
        let distances = |found: &[(f32, NodeRef)]| -> Vec<f32> {
            let at = |id: NodeRef| l2_distance(&query, h.vector(id as usize)).unwrap();
            found.iter().map(|&(_, id)| at(id)).collect()
        };
        assert!(
            !distances(&found).is_sorted(),
            "nothing ties, so this proves nothing"
        );
        settle_l2_ties(&h, &query, &mut found).unwrap();
        assert_eq!(found.len(), n);
        let ordered = distances(&found);
        assert!(ordered.is_sorted(), "out of order: {ordered:?}");
        assert!(found.windows(2).all(|w| w[0].0 <= w[1].0));
        let distinct: HashSet<NodeRef> = found.iter().map(|&(_, id)| id).collect();
        assert_eq!(distinct.len(), found.len(), "a row was lost or repeated");
    }

    /// A cosine graph of `n` random vectors in which `is_zero` says which rows
    /// are all zeros instead: rows with no direction, so no distance to anything.
    fn cosine_graph(n: usize, dim: usize, is_zero: impl Fn(usize) -> bool) -> Hnsw {
        let mut rng = 0x5EED_0064u64;
        let mut h = Hnsw::new(HnswParams {
            m: 16,
            ef_construction: 64,
            gamma: 1.0,
            metric: Metric::Cosine,
            seed: 7,
        });
        for i in 0..n {
            // Drawn for a zero row too, so the other rows never move.
            let v: Vec<f32> = (0..dim).map(|_| next_f64(&mut rng) as f32 - 0.5).collect();
            h.insert_with_attrs(
                if is_zero(i) { vec![0.0; dim] } else { v },
                vec![AttrValue::Int((i % 5) as i64)],
            )
            .unwrap();
        }
        h
    }

    /// Mean recall@10 over 60 queries, asserting that nothing with a distance
    /// is ever ranked behind something without one.
    fn recall_with_nan_last(h: &Hnsw, predicate: &Predicate) -> f64 {
        let (k, queries) = (10usize, 60usize);
        let mut rng = 0x0DD_BA11u64;
        let mut hits = 0usize;
        for _ in 0..queries {
            let q: Vec<f32> = (0..h.dim())
                .map(|_| next_f64(&mut rng) as f32 - 0.5)
                .collect();
            let exact: HashSet<usize> = h
                .brute_force(&q, h.len())
                .unwrap()
                .into_iter()
                .map(|(_, id)| id)
                .filter(|&id| predicate.matches(h.attrs(id)))
                .take(k)
                .collect();
            let got = h.search_filtered(&q, k, 64, predicate).unwrap();
            assert!(
                got.windows(2).all(|w| w[1].0.is_nan() || w[0].0 <= w[1].0),
                "results out of order: {got:?}"
            );
            hits += got.iter().filter(|(_, id)| exact.contains(id)).count();
        }
        hits as f64 / (queries * k) as f64
    }

    /// Zero vectors are what a failed embedding call leaves behind, so a table
    /// has a few sooner or later. The index keeps them out of its graph, but one
    /// built before it did has them in, and they must cost the other rows little.
    #[test]
    fn zero_vectors_do_not_lower_cosine_recall() {
        type IsZero = fn(usize) -> bool;
        let (n, dim) = (2000usize, 16usize);
        let one_bucket = Predicate::And(vec![Atom::Eq {
            col: 0,
            value: AttrValue::Int(3),
        }]);
        for predicate in [Predicate::All, one_bucket] {
            let clean = recall_with_nan_last(&cosine_graph(n, dim, |_| false), &predicate);
            let cases: [(&str, IsZero); 3] = [
                ("1% of rows", |i| i % 100 == 50),
                ("half the rows", |i| i % 2 == 1),
                ("the first row, where searches start", |i| i == 0),
            ];
            for (what, is_zero) in cases {
                let recall = recall_with_nan_last(&cosine_graph(n, dim, is_zero), &predicate);
                assert!(
                    recall >= clean - 0.01,
                    "{what} zero, {predicate:?}: recall@10 {recall:.3}, {clean:.3} without"
                );
            }
        }
    }

    /// A deleted entry point still routes. With no distance of its own it must
    /// not look farther than the results nobody holds yet, or the search ends
    /// before its first step.
    #[test]
    fn search_starts_from_a_deleted_zero_vector() {
        let mut h = cosine_graph(500, 16, |_| false);
        let (entry, _) = GraphStore::entry(&h).unwrap();
        h = cosine_graph(500, 16, |i| i == entry as usize);
        assert_eq!(GraphStore::entry(&h).unwrap().0, entry);
        h.delete(entry as usize).unwrap();
        let recall = recall_with_nan_last(&h, &Predicate::All);
        assert!(recall >= 0.95, "recall@10 {recall:.3}");
    }

    /// Deleted zero vectors take no place among the results but still have to be
    /// walked through, even once something with a distance has been found. Wired
    /// by hand so that one row's only way to the others is through them.
    #[test]
    fn search_continues_through_deleted_zero_vectors() {
        let mut h = cosine_graph(12, 4, |i| i == 1 || i == 2);
        h.set_neighbors(0, 0, &[1]);
        h.set_neighbors(1, 0, &[0, 2]);
        h.set_neighbors(2, 0, &[1, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
        h.entry_point = Some(0);
        h.max_layer = 0;
        h.delete(1).unwrap();
        h.delete(2).unwrap();
        let found = h.search(&[0.3, -0.1, 0.2, 0.4], 10, 10).unwrap();
        assert_eq!(found.len(), 10, "found only {found:?}");
    }

    #[test]
    fn a_zero_query_and_an_all_zero_graph_still_answer() {
        let h = cosine_graph(300, 16, |i| i % 10 == 0);
        let got = h.search(&[0.0; 16], 10, 64).unwrap();
        assert_eq!(got.len(), 10);
        assert!(got.iter().all(|(d, _)| d.is_nan()));

        let h = cosine_graph(300, 16, |_| true);
        assert_eq!(h.search(&[1.0; 16], 10, 64).unwrap().len(), 10);
    }

    #[test]
    fn huge_gamma_clamps_to_bound() {
        let mut h = Hnsw::new(HnswParams {
            m: 2,
            ef_construction: 4,
            gamma: f32::MAX,
            metric: Metric::L2,
            seed: 1,
        });
        assert_eq!(h.m0_cap, (4.0 * HnswParams::MAX_GAMMA) as usize);
        // Inserting must allocate from the clamped caps, not panic.
        for i in 0..5 {
            h.insert(vec![i as f32, 0.0]).expect("insert");
        }
    }

    #[test]
    fn delete_excludes_from_results() {
        let (mut h, data) = build(200, 16, 5);
        let target = 42usize;
        h.delete(target).unwrap();
        let res = h.search(&data[target], 5, 50).unwrap();
        assert!(
            res.iter().all(|(_, id)| *id != target),
            "deleted node was returned: {res:?}"
        );
    }

    #[test]
    fn delete_unknown_id_errors() {
        let (mut h, _) = build(10, 4, 1);
        assert_eq!(
            h.delete(999).unwrap_err(),
            HnswError::UnknownNode { id: 999 }
        );
    }

    #[test]
    fn delete_all_but_one() {
        let (mut h, data) = build(60, 8, 2);
        for id in 0..h.len() {
            if id != 7 {
                h.delete(id).unwrap();
            }
        }
        let res = h.search(&data[7], 3, 64).unwrap();
        assert_eq!(res.len(), 1);
        assert_eq!(res[0].1, 7);
    }

    #[test]
    fn recall_holds_under_tombstones() {
        let (dim, n, k, queries) = (24usize, 800usize, 10usize, 30usize);
        let mut rng = 0xBEEF_0001u64;
        let mut h = Hnsw::new(HnswParams {
            m: 16,
            ef_construction: 100,
            gamma: 1.0,
            metric: Metric::L2,
            seed: 11,
        });
        for _ in 0..n {
            let v: Vec<f32> = (0..dim).map(|_| next_f64(&mut rng) as f32).collect();
            h.insert(v).unwrap();
        }
        let mut del_rng = 0x0BAD_F00Du64;
        for id in 0..h.len() {
            if next_f64(&mut del_rng) < 0.2 {
                h.delete(id).unwrap();
            }
        }
        assert!(h.deleted_count() > 0);

        let mut hits = 0usize;
        for _ in 0..queries {
            let q: Vec<f32> = (0..dim).map(|_| next_f64(&mut rng) as f32).collect();
            let approx = h.search(&q, k, 96).unwrap();
            assert!(
                approx.iter().all(|(_, id)| !h.deleted[*id]),
                "search returned a tombstoned node"
            );
            let exact: HashSet<usize> = h.brute_force(&q, k).unwrap().iter().map(|x| x.1).collect();
            hits += approx.iter().filter(|(_, id)| exact.contains(id)).count();
        }
        let recall = hits as f64 / (queries * k) as f64;
        assert!(
            recall >= 0.85,
            "recall under ~20% tombstones too low: {recall:.3}"
        );
    }

    #[test]
    fn compact_removes_tombstones_preserving_recall() {
        let (dim, n) = (20usize, 500usize);
        let mut rng = 0x1111_2222u64;
        let mut h = Hnsw::new(HnswParams {
            m: 16,
            ef_construction: 100,
            gamma: 1.0,
            metric: Metric::L2,
            seed: 3,
        });
        let mut data = Vec::new();
        for _ in 0..n {
            let v: Vec<f32> = (0..dim).map(|_| next_f64(&mut rng) as f32).collect();
            h.insert(v.clone()).unwrap();
            data.push(v);
        }
        for id in (0..h.len()).step_by(3) {
            h.delete(id).unwrap();
        }
        let live_before = h.live_len();
        assert!(h.deleted_count() > 0);

        let new_n = h.compact().unwrap();
        assert_eq!(new_n, live_before);
        assert_eq!(h.deleted_count(), 0);
        assert_eq!(h.len(), live_before);

        // data[1] survived (1 % 3 != 0); still findable at rank 0 after remap
        let res = h.search(&data[1], 3, 64).unwrap();
        assert!(
            res[0].0 < 1e-6,
            "survivor self-distance not ~0: {}",
            res[0].0
        );
    }

    #[test]
    fn attributes_stored_and_survive_build() {
        let mut h = Hnsw::new(HnswParams::default());
        let a = h
            .insert_with_attrs(
                vec![1.0, 2.0],
                vec![AttrValue::Int(42), AttrValue::Float(9.5)],
            )
            .unwrap();
        let b = h
            .insert_with_attrs(vec![3.0, 4.0], vec![AttrValue::Null])
            .unwrap();
        let c = h.insert(vec![5.0, 6.0]).unwrap(); // no attributes

        assert_eq!(h.attrs(a), &[AttrValue::Int(42), AttrValue::Float(9.5)]);
        assert_eq!(h.attrs(b), &[AttrValue::Null]);
        assert!(h.attrs(c).is_empty());
        // Unknown id is empty, not a panic.
        assert!(h.attrs(999).is_empty());
    }

    #[test]
    fn attributes_follow_nodes_through_compaction() {
        // Each vector is tagged with an attribute encoding its identity, so we can
        // confirm the row stayed paired with the right vector after the id remap.
        let mut h = Hnsw::new(HnswParams::default());
        let survivors = 0..40usize;
        for i in survivors.clone() {
            h.insert_with_attrs(vec![i as f32, 0.0], vec![AttrValue::Int(i as i64)])
                .unwrap();
        }
        // Tombstone the even-numbered nodes.
        for id in (0..h.len()).step_by(2) {
            h.delete(id).unwrap();
        }
        h.compact().unwrap();

        // For every odd marker that survived, find its new id and check the tag.
        for i in survivors.filter(|i| i % 2 == 1) {
            let res = h.search(&[i as f32, 0.0], 1, 32).unwrap();
            assert_eq!(res.len(), 1);
            let new_id = res[0].1;
            assert_eq!(
                h.attrs(new_id),
                &[AttrValue::Int(i as i64)],
                "vector {i} lost or mismatched its attribute after compaction"
            );
        }
    }

    #[test]
    fn bytes_round_trip_preserves_graph() {
        let (mut h, _) = build(250, 12, 21);
        h.delete(17).unwrap();
        h.delete(42).unwrap();
        let restored = Hnsw::from_bytes(&h.to_bytes()).expect("decode");
        assert_eq!(
            adjacency(&restored),
            adjacency(&h),
            "neighbor lists must round-trip"
        );
        assert_eq!(restored.entry_point, h.entry_point);
        assert_eq!(restored.vectors, h.vectors);
        assert_eq!(restored.deleted, h.deleted);
        assert_eq!(restored.max_layer, h.max_layer);
        assert_eq!(restored.dim(), h.dim());
        assert_eq!(restored.metric(), h.metric());
        assert_eq!(
            (
                restored.m,
                restored.m_cap,
                restored.m0_cap,
                restored.ef_construction
            ),
            (h.m, h.m_cap, h.m0_cap, h.ef_construction)
        );
        assert_eq!(restored.gamma, h.gamma);
        assert_eq!((restored.seed, restored.rng), (h.seed, h.rng));
    }

    #[test]
    fn bytes_round_trip_preserves_gamma() {
        // A γ-dense graph must come back with the same density (caps derive from
        // the persisted γ) and the same neighbor lists.
        let (h, _) = build_gamma(200, 12, 7, 4.0);
        let restored = Hnsw::from_bytes(&h.to_bytes()).expect("decode");
        assert_eq!(restored.gamma, 4.0);
        assert_eq!(
            (restored.m_cap, restored.m0_cap),
            (h.m_cap, h.m0_cap),
            "degree caps must survive the round-trip"
        );
        assert_eq!(adjacency(&restored), adjacency(&h));
    }

    #[test]
    fn serialized_len_hint_bounds_the_real_encoding() {
        // It sizes the buffer callers reserve, so an under-estimate is a silent
        // realloc; the multi-layer and attribute terms are the easy ones to get
        // wrong, so cover graphs deep enough to have upper layers.
        for &(n, dim, gamma) in &[(1usize, 4usize, 1.0f32), (200, 16, 1.0), (200, 12, 4.0)] {
            let (h, _) = build_gamma(n, dim, 7, gamma);
            assert!(
                h.to_bytes().len() <= h.serialized_len_hint(),
                "hint {} under-estimated {} bytes (n={n}, dim={dim}, gamma={gamma})",
                h.serialized_len_hint(),
                h.to_bytes().len()
            );
        }
        let empty = Hnsw::new(HnswParams::default());
        assert!(empty.to_bytes().len() <= empty.serialized_len_hint());

        let mut attrs = Hnsw::new(HnswParams::default());
        attrs
            .insert_with_attrs(
                vec![1.0, 2.0],
                vec![AttrValue::Int(1), AttrValue::Null, AttrValue::Float(2.0)],
            )
            .expect("insert");
        assert!(attrs.to_bytes().len() <= attrs.serialized_len_hint());
    }

    #[test]
    fn bytes_round_trip_preserves_attributes() {
        let mut h = Hnsw::new(HnswParams::default());
        let rows = [
            vec![AttrValue::Int(42), AttrValue::Float(9.5)],
            vec![AttrValue::Null],
            Vec::new(), // a node inserted without attributes
            vec![
                AttrValue::Int(i64::MIN),
                AttrValue::Int(i64::MAX),
                AttrValue::Float(f64::NAN),
                AttrValue::Float(f64::NEG_INFINITY),
            ],
        ];

        for (i, row) in rows.iter().enumerate() {
            h.insert_with_attrs(vec![i as f32, 1.0], row.clone())
                .expect("insert");
        }

        let restored = Hnsw::from_bytes(&h.to_bytes()).expect("decode");
        for id in 0..rows.len() {
            let (before, after) = (h.attrs(id), restored.attrs(id));
            assert_eq!(before.len(), after.len(), "row {id} changed length");
            for (b, a) in before.iter().zip(after) {
                match (b, a) {
                    // NaN is never equal to itself, so compare the bits the
                    // codec actually promises to preserve.
                    (AttrValue::Float(x), AttrValue::Float(y)) => {
                        assert_eq!(x.to_bits(), y.to_bits(), "row {id} float changed")
                    }
                    _ => assert_eq!(b, a, "row {id} value changed"),
                }
            }
        }
    }

    #[test]
    fn round_tripped_index_answers_filtered_search() {
        // The failure this guards is silent: without persisted attributes every
        // node decodes attribute-free, so a predicate matches nothing and a
        // filtered scan returns zero rows rather than erroring.
        let (h, mut rng) = build_labeled(400, 16, 1.0);
        let restored = Hnsw::from_bytes(&h.to_bytes()).expect("decode");
        let pred = selectivity(10);
        for _ in 0..10 {
            let q: Vec<f32> = (0..16).map(|_| next_f64(&mut rng) as f32).collect();
            let after = restored
                .search_filtered(&q, 10, 64, &pred)
                .expect("filtered search");
            assert!(!after.is_empty(), "round-tripped index matched nothing");
            assert_eq!(
                after,
                h.search_filtered(&q, 10, 64, &pred)
                    .expect("filtered search"),
                "filtered results changed across a round-trip"
            );
        }
    }

    #[test]
    fn decode_rejects_bad_attribute_tag() {
        let mut h = Hnsw::new(HnswParams::default());
        h.insert_with_attrs(vec![1.0, 2.0], vec![AttrValue::Int(7)])
            .expect("insert");
        let mut bytes = h.to_bytes();
        // The lone attribute's tag is the last 9 bytes' first byte.
        let tag = bytes.len() - 9;
        assert_eq!(bytes[tag], ATTR_TAG_INT);
        bytes[tag] = 0xEE;
        assert!(matches!(
            Hnsw::from_bytes(&bytes),
            Err(HnswDecodeError::Invalid("bad attribute tag"))
        ));
    }

    #[test]
    fn bytes_round_trip_empty_index() {
        let h = Hnsw::new(HnswParams::default());
        let restored = Hnsw::from_bytes(&h.to_bytes()).expect("decode");
        assert!(restored.is_empty());
        assert_eq!(restored.dim(), 0);
        assert_eq!(restored.entry_point, None);
        assert!(restored.search(&[1.0, 2.0], 5, 10).unwrap().is_empty());
    }

    #[test]
    fn restored_index_inserts_identically() {
        let (mut original, _) = build(80, 8, 33);
        let mut restored = Hnsw::from_bytes(&original.to_bytes()).unwrap();
        let mut rng = 0xFEED_u64;
        for _ in 0..40 {
            let v: Vec<f32> = (0..8).map(|_| next_f64(&mut rng) as f32).collect();
            original.insert(v.clone()).unwrap();
            restored.insert(v).unwrap();
        }
        assert_eq!(original.links, restored.links);
        assert_eq!(original.entry_point, restored.entry_point);
    }

    #[test]
    fn decode_rejects_bad_magic() {
        let (h, _) = build(10, 4, 1);
        let mut bytes = h.to_bytes();
        bytes[0] ^= 0xFF;
        assert_eq!(
            Hnsw::from_bytes(&bytes).unwrap_err(),
            HnswDecodeError::BadMagic
        );
    }

    #[test]
    fn decode_rejects_newer_version() {
        let (h, _) = build(10, 4, 1);
        let mut bytes = h.to_bytes();
        bytes[4] = 0xFF; // version lives right after the 4-byte magic
        assert!(matches!(
            Hnsw::from_bytes(&bytes),
            Err(HnswDecodeError::UnsupportedVersion { .. })
        ));
    }

    #[test]
    fn decode_rejects_inflated_max_layer() {
        // Corrupting max_layer must fail the entry-point/top-layer check
        // instead of decoding into a graph whose search loops over phantom
        // layers (or whose next insert panics).
        let (h, _) = build(10, 4, 1);
        let mut bytes = h.to_bytes();
        // Layout: magic(4) version(2) metric(1) reserved(1) m(8) gamma(4) ef(8)
        // dim(8), then max_layer at offset 36.
        bytes[36..44].copy_from_slice(&(h.max_layer as u64 + 1).to_le_bytes());
        assert_eq!(
            Hnsw::from_bytes(&bytes).unwrap_err(),
            HnswDecodeError::Invalid("entry point does not own the top layer")
        );
    }

    #[test]
    fn decode_rejects_nonzero_max_layer_on_empty_graph() {
        let h = Hnsw::new(HnswParams::default());
        let mut bytes = h.to_bytes();
        bytes[36..44].copy_from_slice(&1u64.to_le_bytes());
        assert_eq!(
            Hnsw::from_bytes(&bytes).unwrap_err(),
            HnswDecodeError::Invalid("empty graph with nonzero top layer")
        );
    }

    #[test]
    fn decode_rejects_trailing_bytes() {
        let (h, _) = build(10, 4, 1);
        let mut bytes = h.to_bytes();
        bytes.push(0);
        assert_eq!(
            Hnsw::from_bytes(&bytes).unwrap_err(),
            HnswDecodeError::Invalid("trailing bytes")
        );
    }

    #[test]
    fn decode_of_any_prefix_errors_not_panics() {
        let (h, _) = build(12, 4, 5);
        let bytes = h.to_bytes();
        for cut in 0..bytes.len() {
            assert!(
                Hnsw::from_bytes(&bytes[..cut]).is_err(),
                "prefix of {cut} bytes decoded successfully"
            );
        }
    }

    #[test]
    fn higher_ef_does_not_reduce_recall() {
        let (dim, n) = (20usize, 500usize);
        let mut rng = 0x0000_CAFEu64;
        let mut h = Hnsw::new(HnswParams {
            m: 12,
            ef_construction: 80,
            gamma: 1.0,
            metric: Metric::L2,
            seed: 7,
        });
        for _ in 0..n {
            let v: Vec<f32> = (0..dim).map(|_| next_f64(&mut rng) as f32).collect();
            h.insert(v).unwrap();
        }
        let q: Vec<f32> = (0..dim).map(|_| next_f64(&mut rng) as f32).collect();
        let exact: HashSet<usize> = h.brute_force(&q, 10).unwrap().iter().map(|x| x.1).collect();
        let recall = |ef: usize| {
            h.search(&q, 10, ef)
                .unwrap()
                .iter()
                .filter(|(_, id)| exact.contains(id))
                .count()
        };
        assert!(
            recall(100) >= recall(10),
            "more ef_search should not reduce recall"
        );
    }

    // ---- predicate-aware (filtered) search -------------------------------

    /// A labelled index: `n` random vectors, node `i` tagged `Int(i % 100)` in
    /// column 0, so `col0 < b` selects a `b%` share that is uncorrelated with
    /// vector position. Returns the index and the PRNG state, so queries drawn
    /// afterwards stay deterministic and disjoint from the data.
    fn build_labeled(n: usize, dim: usize, gamma: f32) -> (Hnsw, u64) {
        let mut rng = 0x51EC_71F1u64;
        let mut h = Hnsw::new(HnswParams {
            m: 16,
            ef_construction: 100,
            gamma,
            metric: Metric::L2,
            seed: 4242,
        });
        for i in 0..n {
            let v: Vec<f32> = (0..dim).map(|_| next_f64(&mut rng) as f32).collect();
            h.insert_with_attrs(v, vec![AttrValue::Int((i % 100) as i64)])
                .expect("insert");
        }
        (h, rng)
    }

    /// `col0 < percent` — matches `percent`% of a [`build_labeled`] index.
    fn selectivity(percent: i64) -> Predicate {
        Predicate::And(vec![Atom::Range {
            col: 0,
            lo: Bound::Unbounded,
            hi: Bound::Excluded(AttrValue::Int(percent)),
        }])
    }

    /// Filtered recall@k for predicate-aware search vs naive post-filtering, both
    /// given the same `ef`. The ceiling is the exact top-k *among matching nodes*.
    fn filtered_recall(h: &Hnsw, rng: &mut u64, pred: &Predicate, ef: usize) -> (f64, f64) {
        let (dim, k, queries) = (h.dim(), 10usize, 20usize);
        let (mut aware_hits, mut post_hits, mut total) = (0usize, 0usize, 0usize);

        for _ in 0..queries {
            let q: Vec<f32> = (0..dim).map(|_| next_f64(rng) as f32).collect();
            let truth: HashSet<usize> = h
                .brute_force(&q, h.len())
                .expect("brute force")
                .into_iter()
                .filter(|&(_, id)| pred.matches(h.attrs(id)))
                .map(|(_, id)| id)
                .take(k)
                .collect();
            total += truth.len();

            let aware = h.search_filtered(&q, k, ef, pred).expect("filtered search");
            assert!(
                aware.iter().all(|&(_, id)| pred.matches(h.attrs(id))),
                "filtered search returned a non-matching node"
            );
            aware_hits += aware.iter().filter(|(_, id)| truth.contains(id)).count();

            // Naive post-filter: spend the same budget blind, then discard the
            // non-matches from what came back.
            post_hits += h
                .search(&q, ef, ef)
                .expect("search")
                .iter()
                .filter(|&&(_, id)| pred.matches(h.attrs(id)))
                .take(k)
                .filter(|(_, id)| truth.contains(id))
                .count();
        }
        (
            aware_hits as f64 / total as f64,
            post_hits as f64 / total as f64,
        )
    }

    #[test]
    fn filtered_search_returns_only_matching_nodes() {
        let (h, mut rng) = build_labeled(600, 16, 1.0);
        let pred = selectivity(10);
        for _ in 0..10 {
            let q: Vec<f32> = (0..16).map(|_| next_f64(&mut rng) as f32).collect();
            let res = h
                .search_filtered(&q, 10, 64, &pred)
                .expect("filtered search");
            assert!(!res.is_empty(), "filtered search found nothing");
            for &(_, id) in &res {
                assert!(
                    pred.matches(h.attrs(id)),
                    "node {id} was returned but does not match: {:?}",
                    h.attrs(id)
                );
            }
        }
    }

    /// FNV-1a over the ids `search` returns for a fixed graph and query set.
    /// Guards the *query* path the way [`graph_fingerprint`] guards the build
    /// path: a change after `search_layer` — truncation, ordering, tie-breaks —
    /// moves this without moving the graph. Ids only, not distances, so it does
    /// not turn into a float-formatting test.
    fn search_fingerprint(h: &Hnsw) -> u64 {
        const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
        const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
        let mut hash = FNV_OFFSET;
        let mut mix = |x: u64| {
            for b in x.to_le_bytes() {
                hash ^= b as u64;
                hash = hash.wrapping_mul(FNV_PRIME);
            }
        };
        let mut rng = 0x00C0_FFEEu64;
        for _ in 0..20 {
            let q: Vec<f32> = (0..16).map(|_| next_f64(&mut rng) as f32).collect();
            for &(k, ef) in &[(1usize, 1usize), (10, 64), (25, 200)] {
                let res = h.search(&q, k, ef).expect("search");
                mix(res.len() as u64);
                for (rank, &(_, id)) in res.iter().enumerate() {
                    mix(rank as u64);
                    mix(id as u64);
                }
            }
        }
        hash
    }

    /// Captured by running [`search_fingerprint`] against the search code as it
    /// stood before predicates existed. Unlike the match-all equality test
    /// below — where both sides run the same branch by construction — this pins
    /// unfiltered results to what they were *before* filtering was added. A
    /// deliberate change to unfiltered search must update the constant and say
    /// so in the commit message.
    const SEARCH_REFERENCE_FINGERPRINT: u64 = 0x4746_07C6_BEFA_E8F9;

    #[test]
    fn unfiltered_search_reproduces_pre_filter_results() {
        let (mut h, _) = build(200, 16, 42);
        // Tombstones included: they are the one case where the filtered and
        // unfiltered termination rules could diverge without the graph changing.
        for id in (0..h.len()).step_by(7) {
            h.delete(id).expect("delete");
        }
        assert_eq!(
            search_fingerprint(&h),
            SEARCH_REFERENCE_FINGERPRINT,
            "unfiltered search results drifted from their pre-filter behavior"
        );
    }

    #[test]
    fn match_all_predicate_reproduces_unfiltered_search() {
        let (mut h, mut rng) = build_labeled(400, 16, 1.0);
        // Tombstones are where the filtered and unfiltered termination rules
        // could most easily diverge, so hold the fast path to equality with them
        // present.
        for id in (0..h.len()).step_by(7) {
            h.delete(id).expect("delete");
        }
        for _ in 0..10 {
            let q: Vec<f32> = (0..16).map(|_| next_f64(&mut rng) as f32).collect();
            assert_eq!(
                h.search_filtered(&q, 10, 64, &Predicate::All)
                    .expect("filtered search"),
                h.search(&q, 10, 64).expect("search"),
                "the match-all predicate diverged from unfiltered search"
            );
        }
    }

    #[test]
    fn filtered_search_never_returns_tombstoned_matches() {
        let (mut h, mut rng) = build_labeled(400, 16, 1.0);
        let pred = selectivity(50);
        let buried: Vec<usize> = (0..h.len())
            .filter(|&id| pred.matches(h.attrs(id)) && id % 3 == 0)
            .collect();
        for &id in &buried {
            h.delete(id).expect("delete");
        }
        let dead: HashSet<usize> = buried.into_iter().collect();
        for _ in 0..10 {
            let q: Vec<f32> = (0..16).map(|_| next_f64(&mut rng) as f32).collect();
            for (_, id) in h
                .search_filtered(&q, 10, 64, &pred)
                .expect("filtered search")
            {
                assert!(!dead.contains(&id), "returned tombstoned node {id}");
            }
        }
    }

    #[test]
    fn unsatisfiable_predicate_terminates_and_returns_nothing() {
        let (h, mut rng) = build_labeled(600, 16, 1.0);
        // No node carries this label, so every neighbor is a bridge and nothing
        // can ever enter the result set — the case where unbounded bridging
        // would sweep the whole graph, or not terminate at all.
        let pred = Predicate::And(vec![Atom::Eq {
            col: 0,
            value: AttrValue::Int(4242),
        }]);
        for _ in 0..5 {
            let q: Vec<f32> = (0..16).map(|_| next_f64(&mut rng) as f32).collect();
            assert!(h
                .search_filtered(&q, 10, 64, &pred)
                .expect("filtered search")
                .is_empty());
        }
    }

    #[test]
    fn bridging_reaches_a_lone_match() {
        // One node in 200 qualifies. Its neighbors are, almost surely, all
        // filtered out — so it is reachable only by hopping over them.
        let (mut h, mut rng) = (
            Hnsw::new(HnswParams {
                m: 16,
                ef_construction: 100,
                gamma: 1.0,
                metric: Metric::L2,
                seed: 31,
            }),
            0x0BAD_5EEDu64,
        );
        let n = 200usize;
        let needle = 137usize;
        for i in 0..n {
            let v: Vec<f32> = (0..16).map(|_| next_f64(&mut rng) as f32).collect();
            h.insert_with_attrs(v, vec![AttrValue::Int((i == needle) as i64)])
                .expect("insert");
        }
        let pred = Predicate::And(vec![Atom::Eq {
            col: 0,
            value: AttrValue::Int(1),
        }]);
        for _ in 0..10 {
            let q: Vec<f32> = (0..16).map(|_| next_f64(&mut rng) as f32).collect();
            let res = h
                .search_filtered(&q, 10, 64, &pred)
                .expect("filtered search");
            assert_eq!(
                res.iter().map(|&(_, id)| id).collect::<Vec<_>>(),
                vec![needle],
                "the only matching node was not reached"
            );
        }
    }

    #[test]
    fn empty_conjunction_matches_everything() {
        // Vacuously true, so it takes the *filtered* path while admitting every
        // node — the combination most likely to expose a bookkeeping bug.
        let (h, mut rng) = build_labeled(400, 16, 1.0);
        let pred = Predicate::And(Vec::new());
        for _ in 0..5 {
            let q: Vec<f32> = (0..16).map(|_| next_f64(&mut rng) as f32).collect();
            let res = h
                .search_filtered(&q, 10, 64, &pred)
                .expect("filtered search");
            assert_eq!(res.len(), 10);
            let exact = h.brute_force(&q, 1).expect("brute force");
            assert_eq!(res[0], exact[0], "nearest neighbor missed");
        }
    }

    #[test]
    fn selective_filter_keeps_recall_over_tombstones() {
        // The case that pays for the filtered search continuing past a
        // partly-filled result heap. A tombstoned *matching* node satisfies the
        // predicate, so it never triggers a detour, yet it can never fill the
        // budget either — stopping at the first candidate beyond the farthest
        // live match therefore truncates the search exactly where matches are
        // scarcest. Dropping that clause measures ~0.85 here, below this bar.
        let (mut h, mut rng) = build_labeled(2000, 16, 1.0);
        // Every third node, and 100 is not a multiple of 3, so a matching row
        // survives to be found.
        for id in (0..h.len()).step_by(3) {
            h.delete(id).expect("delete");
        }
        let (aware, _) = filtered_recall(&h, &mut rng, &selectivity(1), 64);
        assert!(
            aware >= 0.9,
            "recall@10 at 1% selectivity over tombstones: {aware:.3}"
        );
    }

    /// The differentiator, in numbers. As the filter tightens, naive
    /// post-filtering spends its budget on rows it then throws away; predicate-
    /// aware traversal keeps spending it on rows that qualify.
    ///
    /// Measured on a γ = 1 graph — the *unfavourable* case. Densification is the
    /// other half of ACORN's answer, so a graph with no spare edges is where
    /// bridging has to carry recall on its own. Numbers observed at the time of
    /// writing are quoted per case; the bars sit below them with margin.
    ///
    /// The 1% bar is what pins the two-hop bridge specifically: delete the bridge
    /// loop and this case falls to ~0.61, well under it. Keep that in mind before
    /// relaxing it — a softer bound there would let the bridge rot untested.
    #[test]
    fn filtered_recall_beats_post_filtering() {
        let (h, mut rng) = build_labeled(2000, 16, 1.0);
        let ef = 64;

        // Half the index qualifies: post-filtering copes fine here, so the bar is
        // that predicate-awareness costs nothing to get its wins elsewhere.
        // Observed: aware 1.000, post 1.000.
        let (aware, post) = filtered_recall(&h, &mut rng, &selectivity(50), ef);
        assert!(aware >= 0.95, "recall@10 at 50% selectivity: {aware:.3}");
        assert!(
            aware >= post - 0.02,
            "50% selectivity: aware {aware:.3} regressed against post-filter {post:.3}"
        );

        // One row in ten: post-filtering is already losing a third of the answers.
        // Observed: aware 0.995, post 0.625 — unmoved by the reach work, which
        // is the point of the bar sitting this close to it. An uncorrelated
        // filter is the case that was already good, and it stays good only
        // because a detour is charged where two hops find no match at all,
        // which here is almost nowhere.
        let (aware, post) = filtered_recall(&h, &mut rng, &selectivity(10), ef);
        assert!(aware >= 0.99, "recall@10 at 10% selectivity: {aware:.3}");
        assert!(
            aware >= post + 0.25,
            "10% selectivity: aware {aware:.3} vs post-filter {post:.3} at ef={ef}"
        );

        // One row in a hundred: post-filtering has collapsed.
        // Observed: aware 0.985, post 0.060.
        let (aware, post) = filtered_recall(&h, &mut rng, &selectivity(1), ef);
        assert!(aware >= 0.9, "recall@10 at 1% selectivity: {aware:.3}");
        assert!(
            aware >= post + 0.5,
            "1% selectivity: aware {aware:.3} vs post-filter {post:.3} at ef={ef}"
        );
    }

    // ---- reach: matching regions away from the query ----------------------

    /// A grid whose filter selects whole *columns* of it, so the matching rows
    /// sit in bands the query is not in. Node `i` is at `(i % 500, i / 500)`
    /// and carries `Int(i % 100)`, so `col0 < 5` keeps 5% of the rows — 25 of
    /// the 500 x-positions, the nearest of them 46 away from a query at x = 250,
    /// with thousands of non-matching nodes in between.
    ///
    /// This is the shape an uncorrelated label cannot produce, and the reason a
    /// suite full of uncorrelated ones passed on a search that could not reach
    /// past its own neighbourhood: there the matches are spread through every
    /// region, so looking only near the query still finds them.
    fn build_correlated(n: usize, gamma: f32) -> Hnsw {
        let mut h = Hnsw::new(HnswParams {
            m: 16,
            ef_construction: 64,
            gamma,
            metric: Metric::L2,
            seed: 7,
        });
        for i in 0..n {
            let v = vec![(i % 500) as f32, (i / 500) as f32];
            h.insert_with_attrs(v, vec![AttrValue::Int((i % 100) as i64)])
                .expect("insert");
        }
        h
    }

    /// The exact top-`k` among the nodes `pred` matches.
    fn matching_truth(h: &Hnsw, q: &[f32], pred: &Predicate, k: usize) -> Vec<usize> {
        h.brute_force(q, h.len())
            .expect("brute force")
            .into_iter()
            .filter(|&(_, id)| pred.matches(h.attrs(id)))
            .map(|(_, id)| id)
            .take(k)
            .collect()
    }

    #[test]
    fn filtered_search_reaches_a_matching_region_away_from_the_query() {
        let h = build_correlated(10_000, 1.0);
        let pred = selectivity(5);
        let q = [250.0f32, 10.0];

        // Nothing within 46 units of the query matches, so this asks the search
        // to cross a wide non-matching region rather than step over a few nodes.
        // It used to come back empty — not short, empty — at every ef_search
        // below 5000, while the same graph under an uncorrelated filter of the
        // same selectivity answered perfectly.
        let (res, _) = h
            .search_filtered_with_cost(&q, 10, 64, &pred)
            .expect("filtered search");
        assert_eq!(
            res.len(),
            10,
            "asked for 10 matching rows at 5% selectivity and got {}",
            res.len()
        );
        assert!(
            res.iter().all(|&(_, id)| pred.matches(h.attrs(id))),
            "filtered search returned a node that fails the predicate"
        );
        let truth = matching_truth(&h, &q, &pred, 10);
        let hits = res.iter().filter(|(_, id)| truth.contains(id)).count();
        assert_eq!(
            hits,
            10,
            "recall@10 on the far region: {}",
            hits as f64 / 10.0
        );
    }

    #[test]
    fn filtered_recall_holds_when_the_filter_correlates_with_position() {
        // One query is a fixture that could be lucky; these are spread across
        // the grid, so every distance from a matching band is represented —
        // including queries sitting between two of them.
        let h = build_correlated(10_000, 1.0);
        let pred = selectivity(5);
        let (mut hits, mut total, mut short) = (0usize, 0usize, 0usize);
        for qx in (10..500).step_by(37) {
            for qy in [3.0f32, 10.0, 17.0] {
                let q = [qx as f32, qy];
                let truth = matching_truth(&h, &q, &pred, 10);
                let (res, _) = h
                    .search_filtered_with_cost(&q, 10, 64, &pred)
                    .expect("filtered search");
                assert!(
                    res.iter().all(|&(_, id)| pred.matches(h.attrs(id))),
                    "filtered search returned a node that fails the predicate"
                );
                if res.len() < 10 {
                    short += 1;
                }
                hits += res.iter().filter(|(_, id)| truth.contains(id)).count();
                total += truth.len();
            }
        }
        let recall = hits as f64 / total as f64;
        // Observed 1.000, and 0.381 with the descent probe removed (0.214 with
        // the old, single, ef-sized detour allowance as well). The bar is the
        // card's 0.85.
        assert!(
            recall >= 0.85,
            "recall@10 over a correlated 5% filter: {recall:.3}"
        );
        assert_eq!(short, 0, "{short} queries came back under 10 rows");
    }

    // ---- broad filters ----------------------------------------------------

    /// `n` rows in clusters of 50, each row tagged at random with one of 100 labels, and
    /// queries from the same clusters.
    fn build_small_clusters(n: usize, seed: u64) -> (Hnsw, Vec<Vec<f32>>) {
        const DIM: usize = 24;
        let mut rng = 0x0B5E_55ED ^ (seed << 32);
        let mut unit = || next_f64(&mut rng) as f32 - 0.5;
        let clusters = n / 50;
        let centers: Vec<Vec<f32>> = (0..clusters)
            .map(|_| (0..DIM).map(|_| unit()).collect())
            .collect();
        let mut near = |i: usize| -> Vec<f32> {
            let center = &centers[i % clusters];
            center.iter().map(|c| c + unit() * 0.25).collect()
        };
        let rows: Vec<_> = (0..n).map(&mut near).collect();
        let queries = (0..60).map(|i| near(i * 7)).collect();
        let mut h = Hnsw::new(HnswParams {
            m: 8,
            ef_construction: 40,
            seed: seed + 1,
            metric: Metric::L2,
            ..HnswParams::default()
        });
        for row in rows {
            let label = (next_f64(&mut rng) * 100.0) as i64;
            h.insert_with_attrs(row, vec![AttrValue::Int(label)])
                .unwrap();
        }
        (h, queries)
    }

    /// A filter in the search must be worth having whatever it matches: no worse than
    /// searching without it and dropping the rows that fail.
    #[test]
    fn a_broad_filter_finds_what_post_filtering_does() {
        const EF: usize = 64;
        let mut found = HashMap::new();
        for seed in 0..3 {
            let (h, queries) = build_small_clusters(4000, seed);
            for q in &queries {
                let all = h.search(q, EF, EF).unwrap();
                for percent in [20, 30, 50] {
                    let pred = selectivity(percent);
                    let truth = matching_truth(&h, q, &pred, 10);
                    let right = |ids: &mut dyn Iterator<Item = usize>| {
                        ids.take(10).filter(|id| truth.contains(id)).count()
                    };
                    let inside = h.search_filtered(q, 10, EF, &pred).unwrap();
                    let mut after = all
                        .iter()
                        .map(|&(_, id)| id)
                        .filter(|&id| pred.matches(h.attrs(id)));
                    let counts: &mut (usize, usize) = found.entry(percent).or_default();
                    counts.0 += right(&mut inside.iter().map(|&(_, id)| id));
                    counts.1 += right(&mut after);
                }
            }
        }
        for (percent, (inside, after)) in found {
            let (inside, after) = (inside as f64 / 1800.0, after as f64 / 1800.0);
            println!("{percent}%: inside {inside:.4}, afterwards {after:.4}");
            assert!(
                inside >= after - 0.01,
                "{percent}%: {inside:.3} inside, {after:.3} afterwards"
            );
        }
    }

    /// The start's list has all the matches an expansion looks for, so nothing is bridged,
    /// and the nearest row hangs on one that does not match.
    #[test]
    fn a_row_that_only_others_link_to_is_found() {
        let mut h = Hnsw::new(HnswParams {
            metric: Metric::L2,
            ..HnswParams::default()
        });
        let m = h.m() as u32;
        let (other, nearest) = (m + 1, m + 2);
        for id in 0..=nearest {
            let x = match id {
                _ if id == nearest => 1.0,
                _ if id == other => 2.0,
                _ => 10.0 + id as f32,
            };
            let label = AttrValue::Int(i64::from(id != other));
            GraphStoreMut::add_node(&mut h, 0, &[x], &[label], ()).unwrap();
        }
        h.set_neighbors(0, 0, &(1..=other).collect::<Vec<_>>());
        h.set_neighbors(other as usize, 0, &[0, nearest]);
        for id in (1..=m).chain([nearest]) {
            h.set_neighbors(id as usize, 0, &[0]);
        }
        let pred = Predicate::And(vec![Atom::Eq {
            col: 0,
            value: AttrValue::Int(1),
        }]);
        for ef in [1, 4, 10] {
            let mut tr = Traversal::for_ef(ef);
            let start = Start::scored(&h, &[0.0], 0, &mut tr).unwrap();
            let scratch = &mut Scratch::default();
            let found = search_layer(
                &h,
                &[0.0],
                &[start],
                ef,
                0,
                Some(&pred),
                &mut tr,
                scratch,
                m as usize,
            )
            .unwrap();
            assert_eq!(found.len(), ef);
            assert_eq!(found[0].id, NodeRef::from(nearest), "ef {ef}");
        }
    }

    #[test]
    fn guides_lead_only_under_a_broad_filter_and_none_is_forgotten() {
        let cand = |id: NodeRef| Cand {
            dist: id as f32,
            id,
        };
        let mut guides = Guides::new(2);
        for (id, waiting) in [(5, true), (3, false), (9, true), (1, true)] {
            guides.meet(cand(id), waiting);
        }
        assert_eq!(guides.left_out, [9, 5], "never near, and pushed out");
        assert!(
            !guides.is_near(3.0),
            "or a crowd of equal rows would lead on"
        );
        assert_eq!(guides.next_before(Some(&cand(0))), None);
        assert_eq!(guides.next_before(Some(&cand(2))), Some(cand(1)));
        assert_eq!(guides.next_before(None), None, "3 is in the frontier");

        guides.listed = 100;
        guides.matching = 14;
        assert!(!guides.follow(cand(1)), "one row in seven has to match");
        guides.matching = 15;
        assert!(guides.follow(cand(1)) && guides.follow(cand(3)));
        assert!(!guides.follow(cand(4)), "not among the nearest");
    }

    // ---- what the filtered path is allowed to cost ------------------------

    /// The allowances exist because a filtered search walks through nodes it can
    /// never return: correctness alone would let it walk the whole graph. These
    /// pin the cost of the two cases that have no natural stopping point, and
    /// both are stated in absolute counts rather than ratios, so the bars fail
    /// on a graph that got bigger as well as on a search that got greedier.
    #[test]
    fn a_predicate_nothing_satisfies_stays_cheap() {
        // Every neighbour is a bridge and the result heap can never fill, so
        // the detour allowance is the only thing that ends this search.
        let never = Predicate::And(vec![Atom::Eq {
            col: 0,
            value: AttrValue::Int(4242),
        }]);
        for n in [2000usize, 20_000] {
            let (h, mut rng) = build_labeled(n, 16, 1.0);
            for _ in 0..5 {
                let q: Vec<f32> = (0..16).map(|_| next_f64(&mut rng) as f32).collect();
                let (res, cost) = h
                    .search_filtered_with_cost(&q, 10, 64, &never)
                    .expect("filtered search");
                assert!(res.is_empty());
                // Observed at most 751 distances and 559 expansions at n = 20 000,
                // and 832 and 564 at 60 000: flat in the graph, which is the
                // property that matters. At n = 2000 the search runs out of nodes
                // to look at before it runs out of allowance, at 498 and 439.
                // The bars also hold the allowance's *per-node* charge: charge
                // it once per stranded expansion instead, letting one unit queue
                // a whole neighbour list, and this measured 1744 and 1034.
                assert!(
                    cost.distances <= 1000,
                    "n={n}: {} distances for a predicate nothing satisfies",
                    cost.distances
                );
                assert!(
                    cost.expansions <= 700,
                    "n={n}: {} expansions for a predicate nothing satisfies",
                    cost.expansions
                );
            }
        }
    }

    #[test]
    fn filtered_cost_does_not_grow_with_the_graph() {
        // A tombstoned *matching* node satisfies the predicate, so it never
        // triggers a detour — and it can never fill the result heap either,
        // which is exactly when a filtered search keeps going. With every match
        // deleted, nothing about the predicate bounds the walk, and the search
        // used to expand the graph end to end: 206 nodes at n = 2000 but 2007 at
        // n = 20 000, i.e. Θ(n), and 156 ms at n = 100k.
        //
        // Only the matching rows are deleted here, which is the case the
        // allowance actually bounds. Tombstone the *whole* table and the
        // descent's navigation has nothing admissible either, so it
        // sweeps as a plain unfiltered search always has: 622 expansions at
        // n = 2000 and 2353 at n = 20 000, against a 1024 allowance. Bounding
        // that means changing where an unfiltered search stops.
        let pred = selectivity(10);
        let mut costs = Vec::new();
        for n in [2000usize, 20_000] {
            let (mut h, mut rng) = build_labeled(n, 16, 1.0);
            for id in 0..h.len() {
                if pred.matches(h.attrs(id)) {
                    h.delete(id).expect("delete");
                }
            }
            let mut worst = 0usize;
            for _ in 0..5 {
                let q: Vec<f32> = (0..16).map(|_| next_f64(&mut rng) as f32).collect();
                let (res, cost) = h
                    .search_filtered_with_cost(&q, 10, 64, &pred)
                    .expect("filtered search");
                assert!(res.is_empty(), "a deleted node was returned");
                worst = worst.max(cost.expansions);
            }
            costs.push(worst);
        }
        // The expansion allowance is 16x ef, so a tenfold graph may cost at most
        // the slack between the small case and that ceiling — never tenfold.
        //
        // The extra ef is what the descent's *navigation* spends: it goes through
        // every live node and so draws on no allowance. It stays small here because
        // only the matching rows are deleted, leaving navigation plenty that is
        // admissible; tombstone the whole table and that term is unbounded, as
        // it is for a plain unfiltered search. Observed 1052 of 1088.
        let ceiling = 16 * 64 + 64;
        assert!(
            costs[1] <= ceiling,
            "n=20000 expanded {} nodes, over the {ceiling} the allowance permits",
            costs[1]
        );
        assert!(
            costs[1] < costs[0] * 6,
            "cost grew {}x from n=2000 to n=20000 ({} -> {}), which is scaling with the graph",
            costs[1] / costs[0].max(1),
            costs[0],
            costs[1]
        );
    }
    /// The same 500x20 grid as [`build_correlated`], but labelled by a *hash* of
    /// the id, so the matching set is spread through every neighbourhood
    /// instead of forming columns.
    ///
    /// This is the uncorrelated shape, and it is not the easy case it sounds
    /// like. At one node in twenty matching and ~32 neighbours each, a matching
    /// node has one or two matching neighbours and they are often each other's:
    /// the matching subgraph breaks into small components, and a traversal that
    /// only bridges when it finds *no* match explores one of them and stops.
    fn build_hash_labeled(n: usize) -> Hnsw {
        let mut h = Hnsw::new(HnswParams {
            m: 16,
            ef_construction: 64,
            gamma: 1.0,
            metric: Metric::L2,
            seed: 7,
        });
        for i in 0..n {
            // splitmix64, so the label does not correlate with position. An
            // arithmetic label cannot do this job here: x is `i % 500` and 100
            // divides 500, so any `(a*i + b) % 100` is a function of x and would
            // reproduce the *correlated* fixture under another name.
            let mut z = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            h.insert_with_attrs(
                vec![(i % 500) as f32, (i / 500) as f32],
                vec![AttrValue::Int((z % 100) as i64)],
            )
            .expect("insert");
        }
        h
    }

    #[test]
    fn selective_filter_escapes_a_fragmented_matching_subgraph() {
        let h = build_hash_labeled(10_000);
        let pred = selectivity(5);
        let (mut hits, mut total, mut short) = (0usize, 0usize, 0usize);
        for qx in (7..500).step_by(19) {
            for qy in [3.0f32, 10.0, 16.0] {
                let q = [qx as f32, qy];
                let truth = matching_truth(&h, &q, &pred, 10);
                let res = h
                    .search_filtered(&q, 10, 64, &pred)
                    .expect("filtered search");
                assert!(
                    res.iter().all(|&(_, id)| pred.matches(h.attrs(id))),
                    "filtered search returned a node that fails the predicate"
                );
                if res.len() < 10 {
                    short += 1;
                }
                hits += res.iter().filter(|(_, id)| truth.contains(id)).count();
                total += truth.len();
            }
        }
        let recall = hits as f64 / total as f64;
        // Observed 0.996, and 0.751 when the walk could only bridge out of a
        // node with no matching neighbour at all.
        assert!(
            recall >= 0.85,
            "recall@10 over an uncorrelated 5% filter: {recall:.3}"
        );
        assert_eq!(short, 0, "{short} queries came back under 10 rows");
    }

    #[test]
    fn a_wider_beam_still_buys_recall_under_a_selective_filter() {
        // The defect here is subtler than a low number: raising `ef_search`
        // stopped helping at all. Once the walk has explored its component the
        // frontier is empty, and a bigger budget has nothing left to spend
        // itself on — so recall flattened into a ceiling no setting could
        // clear. Measured on this fixture at 1% selectivity, ef 64 → 512 used
        // to move recall 0.356 → 0.530, and at 2% it was flat from ef 128
        // onward (0.514 → 0.515).
        //
        // A bar on recall alone would not catch that coming back: 0.53 reads as
        // ordinary ANN recall on a hard fixture. The property worth pinning is
        // that the curve still *rises*.
        let h = build_hash_labeled(10_000);
        let pred = selectivity(1);
        let recall_at = |ef: usize| {
            let (mut hits, mut total) = (0usize, 0usize);
            for qx in (7..500).step_by(19) {
                for qy in [3.0f32, 10.0, 16.0] {
                    let q = [qx as f32, qy];
                    let truth = matching_truth(&h, &q, &pred, 10);
                    let res = h.search_filtered(&q, 10, ef, &pred).expect("search");
                    assert!(res.iter().all(|&(_, id)| pred.matches(h.attrs(id))));
                    hits += res.iter().filter(|(_, id)| truth.contains(id)).count();
                    total += truth.len();
                }
            }
            hits as f64 / total as f64
        };
        let (narrow, wide) = (recall_at(64), recall_at(512));
        // Observed 0.500 → 0.985, a gain of 0.485; the old ceiling gained 0.174.
        //
        // The `narrow` escape matters: a bar on the *gain* alone also pins the
        // narrow end down, so a later change that lifts recall at ef 64 would
        // turn this red for getting better. What must not come back is a wide
        // beam buying nothing.
        assert!(
            wide - narrow >= 0.30 || narrow >= 0.90,
            "an 8x wider beam moved recall only {narrow:.3} → {wide:.3}: \
             ef_search has stopped buying recall under a selective filter"
        );
        assert!(wide >= 0.85, "recall@10 at ef_search 512: {wide:.3}");
    }

    #[test]
    fn graph_params_draw_the_levels_the_graph_assigned() {
        // A paged store draws levels through `GraphParams::draw_level` from the
        // PRNG state it persists; it must reproduce the in-memory sequence
        // exactly, or an index would assign different levels after a restart.
        for gamma in [1.0_f32, 2.5] {
            let mut g = Hnsw::new(HnswParams {
                m: 6,
                gamma,
                ..HnswParams::default()
            });
            let mut rng = g.seed();
            let params = GraphParams::derive(g.metric(), g.m(), g.ef_construction(), g.gamma(), 2);
            for i in 0..300 {
                let id = g.insert(vec![i as f32, (i * 7 % 13) as f32]).unwrap();
                assert_eq!(params.draw_level(&mut rng), g.levels(id) - 1, "node {id}");
            }
            assert_eq!(rng, g.rng_state());
        }
    }

    // ---- what the filtered path reads from storage ------------------------

    /// Counts what a search asks its store for: distances and attribute rows per
    /// node, neighbor lists per node and layer, and tombstones on their own. The
    /// in-memory graph makes a repeat cheap enough that nothing else would notice
    /// one; a paged store pays a buffer pin and lock for each.
    struct ReadCountingStore<'a> {
        inner: &'a Hnsw,
        /// Whether a tombstone comes with a distance, as it does from a page.
        together: bool,
        tombstones: std::cell::Cell<usize>,
        rows: std::cell::RefCell<HashMap<NodeRef, usize>>,
        scored: std::cell::RefCell<HashMap<NodeRef, usize>>,
        lists: std::cell::RefCell<HashMap<(NodeRef, usize), usize>>,
    }

    impl<'a> ReadCountingStore<'a> {
        fn new(inner: &'a Hnsw) -> Self {
            Self {
                inner,
                together: false,
                tombstones: std::cell::Cell::new(0),
                rows: std::cell::RefCell::new(HashMap::new()),
                scored: std::cell::RefCell::new(HashMap::new()),
                lists: std::cell::RefCell::new(HashMap::new()),
            }
        }

        /// The most often read key and how many times it was read.
        fn most_read<K: Copy + std::fmt::Debug>(counts: &HashMap<K, usize>) -> (K, usize) {
            counts
                .iter()
                .max_by_key(|&(_, &n)| n)
                .map(|(&k, &n)| (k, n))
                .expect("the search read something")
        }
    }

    // Each method names the trait: `Hnsw` has inherent methods of the same
    // names and different signatures.
    impl GraphStore for ReadCountingStore<'_> {
        type Error = HnswError;
        fn params(&self) -> GraphParams {
            GraphStore::params(self.inner)
        }
        fn entry(&self) -> Option<(NodeRef, usize)> {
            GraphStore::entry(self.inner)
        }
        fn is_deleted(&self, node: NodeRef) -> Result<bool, HnswError> {
            self.tombstones.set(self.tombstones.get() + 1);
            GraphStore::is_deleted(self.inner, node)
        }
        fn neighbors(
            &self,
            node: NodeRef,
            layer: usize,
            out: &mut Vec<NodeRef>,
        ) -> Result<(), HnswError> {
            *self.lists.borrow_mut().entry((node, layer)).or_default() += 1;
            GraphStore::neighbors(self.inner, node, layer, out)
        }
        fn distance(&self, query: &[f32], node: NodeRef) -> Result<f32, HnswError> {
            *self.scored.borrow_mut().entry(node).or_default() += 1;
            GraphStore::distance(self.inner, query, node)
        }
        fn distance_and_tombstone(
            &self,
            query: &[f32],
            node: NodeRef,
        ) -> Result<(f32, Option<bool>), HnswError> {
            let deleted = self.together.then(|| self.inner.deleted[node as usize]);
            Ok((self.distance(query, node)?, deleted))
        }
        fn load_vector(&self, node: NodeRef, out: &mut Vec<f32>) -> Result<(), HnswError> {
            GraphStore::load_vector(self.inner, node, out)
        }
        fn attrs(&self, node: NodeRef, out: &mut Vec<AttrValue>) -> Result<(), HnswError> {
            *self.rows.borrow_mut().entry(node).or_default() += 1;
            GraphStore::attrs(self.inner, node, out)
        }
    }

    /// A search for the entry point itself starts every layer from it.
    #[test]
    fn a_node_a_layer_starts_from_is_not_scored_again() {
        let (h, _) = build_labeled(3000, 16, 1.0);
        let (entry, top) = GraphStore::entry(&h).unwrap();
        assert!(top >= 2, "too few layers to tell");
        for pred in [Predicate::All, selectivity(50)] {
            let store = ReadCountingStore::new(&h);
            let query = h.vector(entry as usize).to_vec();
            search_generic(&store, &query, 10, 64, Some(&pred)).unwrap();
            assert_eq!(store.scored.borrow()[&entry], 1, "{pred:?}");
        }
    }

    /// [`descend`], on its own.
    fn way_down(
        h: &Hnsw,
        query: &[f32],
        starts: &mut Vec<Start>,
        layer: usize,
        filter: Option<&Predicate>,
        tr: &mut Traversal,
    ) {
        descend(h, query, starts, layer, filter, tr, &mut Scratch::default()).unwrap();
    }

    /// Rows in a line away from the query, each linked to the next.
    #[test]
    fn the_fewer_rows_match_the_further_the_way_down_goes() {
        let mut h = Hnsw::new(HnswParams {
            metric: Metric::L2,
            ..HnswParams::default()
        });
        for node in 0..100u32 {
            let label = AttrValue::Int(i64::from(node % 10));
            GraphStoreMut::add_node(&mut h, 2, &[node as f32], &[label], ()).unwrap();
            for layer in [1, 2] {
                h.set_neighbors(node as usize, layer, &[(node + 1).min(99)]);
            }
        }
        // The label is the last digit, so below 2 it is rows 0, 1, 10 and 11.
        for (layer, filter, explored) in [
            (1, None, DESCENT_EXPLORED),
            (1, Some(selectivity(10)), 4),
            (1, Some(selectivity(2)), 12),
            (1, Some(selectivity(1)), DESCENT_KEPT),
            (1, Some(selectivity(0)), DESCENT_KEPT),
            (2, Some(selectivity(1)), DESCENT_EXPLORED),
        ] {
            let mut tr = Traversal::unfiltered();
            let mut starts = vec![Start::scored(&h, &[0.0], 0, &mut tr).unwrap()];
            way_down(&h, &[0.0], &mut starts, layer, filter.as_ref(), &mut tr);
            assert_eq!(tr.cost.expansions, explored, "layer {layer}, {filter:?}");
        }
    }

    /// The probe finds node 3 on layer 2. Layer 1 leads only to node 4, which matches too but
    /// is further away, and nothing on the bottom layer leads from there to the answer.
    #[test]
    fn a_nearer_match_from_the_layer_above_is_kept() {
        let mut h = Hnsw::new(HnswParams {
            metric: Metric::L2,
            ..HnswParams::default()
        });
        let rows = [(1.0, 9), (2.0, 9), (3.0, 9), (5.0, 0), (-6.0, 0), (4.5, 0)];
        for (x, label) in rows {
            GraphStoreMut::add_node(&mut h, 2, &[x], &[AttrValue::Int(label)], ()).unwrap();
        }
        GraphStoreMut::set_entry(&mut h, 0, 2).unwrap();
        let links: [(usize, usize, &[u32]); 7] = [
            (0, 2, &[1]),
            (1, 2, &[0, 2]),
            (2, 2, &[1, 3]),
            (0, 1, &[1]),
            (1, 1, &[0, 4]),
            (3, 0, &[5]),
            (5, 0, &[3]),
        ];
        for (node, layer, list) in links {
            h.set_neighbors(node, layer, list);
        }
        let found = h.search_filtered(&[0.0], 1, 1, &selectivity(5)).unwrap();
        assert_eq!(found, [(4.5 * 4.5, 5)]);
    }

    /// 200 clusters of 50 rows, far apart, and one row in ten matches: about five a cluster.
    /// Before a filtered search looked further on its way down, 42 of these 500 found nothing
    /// right. Observed: none.
    #[test]
    fn a_filtered_search_reaches_small_clusters() {
        const CLUSTERS: usize = 200;
        let mut rng = 2;
        let mut uniform = || next_f64(&mut rng) as f32 - 0.5;
        let centers: Vec<Vec<f32>> = (0..CLUSTERS)
            .map(|_| (0..32).map(|_| uniform()).collect())
            .collect();
        let mut near = |i: usize| -> Vec<f32> {
            let center = &centers[i % CLUSTERS];
            center.iter().map(|x| x + uniform() * 0.05).collect()
        };
        let mut h = Hnsw::new(HnswParams {
            metric: Metric::L2,
            seed: 2,
            ..HnswParams::default()
        });
        let mut label_rng = 3;
        for i in 0..10_000 {
            let label = (next_f64(&mut label_rng) * 100.0) as i64;
            h.insert_with_attrs(near(i), vec![AttrValue::Int(label)])
                .unwrap();
        }
        let pred = selectivity(10);
        let lost = (0..500).filter(|&i| {
            let query = near(i);
            let right = matching_truth(&h, &query, &pred, 10);
            let found = h.search_filtered(&query, 10, 64, &pred).unwrap();
            !found.iter().any(|(_, id)| right.contains(id))
        });
        let lost = lost.count();
        assert!(lost <= 15, "{lost} of 500 searches found nothing right");
    }

    /// The nearest node next to the entry point is a dead end; the one after it is not.
    #[test]
    fn the_way_down_does_not_end_at_the_nearest_dead_end() {
        let mut h = Hnsw::new(HnswParams {
            metric: Metric::L2,
            ..HnswParams::default()
        });
        for x in [5.0, 3.0, 4.0, 0.1, 1.0, 2.0] {
            GraphStoreMut::add_node(&mut h, 1, &[x], &[], ()).unwrap();
        }
        let lists: [&[u32]; 6] = [&[1, 2], &[0], &[0, 3], &[2, 4, 5], &[3], &[3]];
        for (node, list) in lists.iter().enumerate() {
            h.set_neighbors(node, 1, list);
        }
        let mut tr = Traversal::unfiltered();
        let mut starts = vec![Start::scored(&h, &[0.0], 0, &mut tr).unwrap()];
        way_down(&h, &[0.0], &mut starts, 1, None, &mut tr);
        let ids: Vec<NodeRef> = starts.iter().map(|s| s.cand.id).collect();
        assert_eq!(ids, [3, 4, 5, 1, 2, 0], "every node met, nearest first");
        assert_eq!(tr.cost.distances, 6, "each scored once");
        assert_eq!(tr.cost.expansions, 5, "all but node 5, the third nearest");
    }

    /// Next to no budget, and every match some way from the query: it must not go on
    /// exploring the nodes the search came in by.
    #[test]
    fn a_tiny_filtered_search_still_gets_to_the_matching_rows() {
        let h = build_correlated(10_000, 1.0);
        let pred = selectivity(10);
        let mut right = 0;
        for i in 0..100 {
            // From 5 to 45 columns away from the nearest match.
            let q = [(i % 5 * 100 + 15 + i * 40 / 100) as f32, (i % 20) as f32];
            let found = h.search_filtered(&q, 1, 2, &pred).unwrap();
            let nearest = matching_truth(&h, &q, &pred, 1);
            right += usize::from(found.iter().any(|&(_, id)| nearest.contains(&id)));
        }
        assert!(
            right >= 50,
            "{right} of 100 searches found the nearest match"
        );
    }

    /// More deleted rows than a layer hands on, all met before the one live row, which only
    /// the last of them leads to. Once they are near the query, once they have no distance.
    #[test]
    fn the_way_down_leads_out_of_deleted_rows() {
        for (metric, dead, alive) in [
            (Metric::L2, [1.0, 0.0], [9.0, 0.0]),
            (Metric::Cosine, [0.0, 0.0], [1.0, 1.0]),
        ] {
            let mut h = Hnsw::new(HnswParams {
                metric,
                ..HnswParams::default()
            });
            for node in 0..=40u32 {
                let vector = if node == 40 { alive } else { dead };
                GraphStoreMut::add_node(&mut h, 1, &vector, &[], ()).unwrap();
                h.set_neighbors(
                    node as usize,
                    1,
                    &[node.saturating_sub(1), (node + 1).min(40)],
                );
                h.deleted[node as usize] = node != 40;
            }
            let query = [1.0, 0.0];
            let mut tr = Traversal::unfiltered();
            let mut starts = vec![Start::scored(&h, &query, 0, &mut tr).unwrap()];
            way_down(&h, &query, &mut starts, 1, None, &mut tr);
            let ids: Vec<NodeRef> = starts.iter().map(|s| s.cand.id).collect();
            assert_eq!(ids, [40], "{metric:?}");
        }
    }

    /// Neither a crowd of identical rows nor one of deleted rows is explored in full, whether
    /// or not a filter has the search look further.
    #[test]
    fn the_way_down_stays_short_in_a_crowd() {
        const ROWS: u32 = 1000;
        let (all, none) = (selectivity(100), selectivity(0));
        let past = |live: usize| live + DESCENT_KEPT;
        for (what, live, filter, a_layer) in [
            ("identical", ROWS, None, DESCENT_EXPLORED),
            ("identical", ROWS, Some(&all), DESCENT_MATCHING),
            ("identical", ROWS, Some(&none), DESCENT_KEPT),
            ("in a line", 1, None, past(1)),
            ("in a line", 1, Some(&all), past(1)),
            ("in a line", 3, Some(&all), past(3)),
            ("in a line", 3, Some(&none), past(3)),
            ("last one far", 3, None, DESCENT_EXPLORED),
            ("last one far", 3, Some(&all), past(DESCENT_EXPLORED)),
        ] {
            let mut h = Hnsw::new(HnswParams {
                metric: Metric::L2,
                ..HnswParams::default()
            });
            // Each row is linked to the next eight, and only the first ones are live.
            for node in 0..ROWS {
                let x = match what {
                    "identical" => 1.0,
                    "last one far" if node + 1 == live => 5000.0,
                    _ => node as f32,
                };
                let label = AttrValue::Int(50);
                GraphStoreMut::add_node(&mut h, 1, &[x], &[label], ()).unwrap();
                let next: Vec<u32> = (node + 1..(node + 9).min(ROWS)).collect();
                h.set_neighbors(node as usize, 1, &next);
                h.deleted[node as usize] = node >= live;
            }
            let mut tr = Traversal::unfiltered();
            let mut starts = vec![Start::scored(&h, &[0.0], 0, &mut tr).unwrap()];
            for _ in 0..2 {
                way_down(&h, &[0.0], &mut starts, 1, filter, &mut tr);
            }
            let explored = tr.cost.expansions;
            assert_eq!(explored, 2 * a_layer, "{what}, {live} live, {filter:?}");
        }
    }

    /// The live rows come last, so every deleted one has a lower id. All of them are at one
    /// distance from the query, or at none.
    #[test]
    fn the_way_down_stays_short_among_deleted_copies() {
        let all = selectivity(100);
        for (metric, row, query) in [
            (Metric::L2, [1.0, 0.0], [0.0, 0.0]),
            (Metric::Cosine, [1.0, 0.0], [0.0, 0.0]),
        ] {
            let mut h = Hnsw::new(HnswParams {
                metric,
                ..HnswParams::default()
            });
            // Each row is linked to the eight before it.
            for node in 0..1000u32 {
                let label = AttrValue::Int(50);
                GraphStoreMut::add_node(&mut h, 1, &row, &[label], ()).unwrap();
                let before: Vec<u32> = (node.saturating_sub(8)..node).collect();
                h.set_neighbors(node as usize, 1, &before);
                h.deleted[node as usize] = node < 997;
            }
            for filter in [None, Some(&all)] {
                let mut tr = Traversal::unfiltered();
                let mut starts = vec![Start::scored(&h, &query, 999, &mut tr).unwrap()];
                way_down(&h, &query, &mut starts, 1, filter, &mut tr);
                let explored = tr.cost.expansions;
                assert!(
                    explored <= 3 + DESCENT_KEPT,
                    "{metric:?}, {filter:?}: {explored} explored"
                );
            }
        }
    }

    /// A whole cluster deleted and vacuumed stays in the graph as dead rows.
    #[test]
    fn a_search_in_a_deleted_cluster_finds_the_rows_around_it() {
        const CLUSTERS: usize = 4;
        let mut rng = 11;
        let mut near = |cluster: usize| -> Vec<f32> {
            let at = |d: usize| if d == cluster { 20.0 } else { 0.0 };
            (0..16).map(|d| at(d) + next_f64(&mut rng) as f32).collect()
        };
        let mut h = Hnsw::new(HnswParams {
            metric: Metric::L2,
            ..HnswParams::default()
        });
        for i in 0..4000 {
            h.insert(near(i % CLUSTERS)).unwrap();
        }
        for id in (0..h.len()).step_by(CLUSTERS) {
            h.delete(id).unwrap();
        }
        for _ in 0..50 {
            let found = h.search(&near(0), 10, 64).unwrap();
            assert_eq!(found.len(), 10, "found only {found:?}");
        }
        // Rows loaded again where the deleted ones were.
        let again: Vec<usize> = (0..50).map(|_| h.insert(near(0)).unwrap()).collect();
        for &id in &again {
            let found = h.search(h.vector(id), 1, 64).unwrap();
            assert_eq!(found[0].1, id, "a row put back cannot be found");
        }
    }

    #[test]
    fn a_filtered_search_reads_each_row_and_list_once() {
        // The correlated layout is the expensive one: the query sits outside
        // the matching band, so the search bridges through a region it can
        // never return and meets the same nodes from many directions. Before
        // the memos, a 1% query read each touched node's row ~215 times and
        // each neighbor list ~11 times, on average.
        let h = build_correlated(10_000, 1.0);
        for pct in [1i64, 10, 50] {
            let pred = selectivity(pct);
            for qx in (10..500).step_by(97) {
                let q = [qx as f32, 10.0];
                let store = ReadCountingStore::new(&h);
                let (via_store, _) =
                    search_generic(&store, &q, 10, 64, Some(&pred)).expect("filtered search");
                let (node, n) = ReadCountingStore::most_read(&store.rows.borrow());
                assert_eq!(
                    n, 1,
                    "{pct}%, query {q:?}: node {node}'s row read {n} times"
                );
                let lists = store.lists.borrow();
                let (&(node, layer), &n) = lists.iter().max_by_key(|&(_, &n)| n).unwrap();
                assert_eq!(
                    n, 1,
                    "{pct}%, query {q:?}: node {node}'s list at layer {layer} read {n} times"
                );
                assert!(
                    via_store
                        .iter()
                        .all(|&(_, id)| pred.matches(h.attrs(id as usize))),
                    "{pct}%: a result fails the predicate"
                );
            }
        }
    }

    /// A store that keeps attribute values beside its neighbor lists, and counts
    /// the rows it is asked for anyway.
    struct VerdictStore<'a>(ReadCountingStore<'a>);

    impl GraphStore for VerdictStore<'_> {
        type Error = HnswError;
        fn params(&self) -> GraphParams {
            self.0.params()
        }
        fn entry(&self) -> Option<(NodeRef, usize)> {
            self.0.entry()
        }
        fn is_deleted(&self, node: NodeRef) -> Result<bool, HnswError> {
            self.0.is_deleted(node)
        }
        fn neighbors(
            &self,
            node: NodeRef,
            layer: usize,
            out: &mut Vec<NodeRef>,
        ) -> Result<(), HnswError> {
            self.0.neighbors(node, layer, out)
        }
        fn neighbors_with_verdicts(
            &self,
            node: NodeRef,
            layer: usize,
            predicate: &Predicate,
            out: &mut Vec<NodeRef>,
            verdicts: &mut Vec<bool>,
        ) -> Result<(), HnswError> {
            self.0.neighbors(node, layer, out)?;
            verdicts.clear();
            for &n in out.iter() {
                verdicts.push(predicate.matches(self.0.inner.attrs(n as usize)));
            }
            Ok(())
        }
        fn distance(&self, query: &[f32], node: NodeRef) -> Result<f32, HnswError> {
            self.0.distance(query, node)
        }
        fn load_vector(&self, node: NodeRef, out: &mut Vec<f32>) -> Result<(), HnswError> {
            self.0.load_vector(node, out)
        }
        fn attrs(&self, node: NodeRef, out: &mut Vec<AttrValue>) -> Result<(), HnswError> {
            self.0.attrs(node, out)
        }
    }

    #[test]
    fn verdicts_that_come_with_a_list_replace_row_reads() {
        // Scattered matches are the case that costs rows: nearly every neighbor
        // is new and nearly every one is rejected.
        let (h, mut rng) = build_labeled(5000, 16, 1.0);
        let pred = selectivity(2);
        for _ in 0..10 {
            let q: Vec<f32> = (0..16).map(|_| next_f64(&mut rng) as f32).collect();
            let without = ReadCountingStore::new(&h);
            let with = VerdictStore(ReadCountingStore::new(&h));
            let expected = search_generic(&without, &q, 10, 64, Some(&pred)).expect("search");
            let got = search_generic(&with, &q, 10, 64, Some(&pred)).expect("search");
            assert_eq!(got.0, expected.0, "same nodes, same order");
            // Only a node the search starts from arrives without a list, and so
            // without a verdict.
            let (asked, before) = (with.0.rows.borrow().len(), without.rows.borrow().len());
            assert!(
                asked <= 8,
                "asked for {asked} rows; {before} without verdicts"
            );
            assert!(
                before > 500,
                "the comparison needs a search that reads rows"
            );
        }
    }

    #[test]
    fn a_tombstone_that_comes_with_a_distance_is_not_read_again() {
        let (mut h, mut rng) = build_labeled(3000, 16, 1.0);
        for id in (0..h.len()).step_by(7) {
            h.delete(id).unwrap();
        }
        // The entry point is scored apart from the rest, so have it deleted too.
        let (entry, _) = GraphStore::entry(&h).unwrap();
        let _ = h.delete(entry as usize);
        assert!(h.deleted[entry as usize]);
        for pred in [Predicate::All, selectivity(50), selectivity(5)] {
            for _ in 0..10 {
                let q: Vec<f32> = (0..16).map(|_| next_f64(&mut rng) as f32).collect();
                let apart = ReadCountingStore::new(&h);
                let mut together = ReadCountingStore::new(&h);
                together.together = true;
                let (expected, cost) = search_generic(&apart, &q, 10, 64, Some(&pred)).unwrap();
                let (got, _) = search_generic(&together, &q, 10, 64, Some(&pred)).unwrap();
                assert_eq!(got, expected, "{pred:?}: same nodes, same order");
                assert_eq!(together.tombstones.get(), 0, "{pred:?}: read on their own");
                assert!(got.iter().all(|&(_, id)| !h.deleted[id as usize]));
                // Kept apart, they are read only for the nodes near enough to keep.
                assert!((1..cost.distances).contains(&apart.tombstones.get()));
            }
        }
    }

    #[test]
    fn the_match_all_predicate_reads_no_rows() {
        // The scan passes the match-all predicate for an unfiltered query; it
        // needs no row to answer, so asking for one is a wasted page read on
        // every admitted node.
        let (h, mut rng) = build_labeled(2000, 16, 1.0);
        let store = ReadCountingStore::new(&h);
        for _ in 0..10 {
            let q: Vec<f32> = (0..16).map(|_| next_f64(&mut rng) as f32).collect();
            let (res, _) =
                search_generic(&store, &q, 10, 64, Some(&Predicate::All)).expect("search");
            assert_eq!(res.len(), 10);
        }
        assert!(
            store.rows.borrow().is_empty(),
            "the match-all predicate read attribute rows"
        );
    }

    /// More copies than a search has room for, and nearer the query than either row on the
    /// only way to the answer, which is several copies itself. Only the first few copies
    /// lead there. Of the rows' attribute, only those on the way have a 0.
    const CROWD: u32 = 100;
    const ANSWERS: std::ops::Range<u32> = CROWD + 2..CROWD + 22;
    const PAST_THE_CROWD: [f32; 1] = [10.0];

    fn crowd_in_the_way() -> Hnsw {
        const WAY: [u32; 2] = [CROWD, CROWD + 1];
        let mut h = Hnsw::new(HnswParams::default());
        let crowd = std::iter::repeat_n(0.0, CROWD as usize);
        for x in crowd.chain([-1.0, 21.0]).chain([11.5; 20]) {
            let attr = AttrValue::Int(i64::from(x != -1.0 && x != 21.0));
            GraphStoreMut::add_node(&mut h, 0, &[x], &[attr], ()).unwrap();
        }
        let beside = |id: u32, among: std::ops::Range<u32>| {
            let near = id.saturating_sub(4).max(among.start)..(id + 5).min(among.end);
            near.filter(move |&n| n != id)
        };
        for id in 0..CROWD {
            let out = (id < 5).then_some(WAY[0]);
            let list: Vec<u32> = beside(id, 0..CROWD).chain(out).collect();
            h.set_neighbors(id as usize, 0, &list);
        }
        h.set_neighbors(WAY[0] as usize, 0, &[0, WAY[1]]);
        h.set_neighbors(WAY[1] as usize, 0, &[WAY[0], ANSWERS.start]);
        for id in ANSWERS {
            let list: Vec<u32> = beside(id, ANSWERS).collect();
            h.set_neighbors(id as usize, 0, &list);
        }
        h
    }

    fn past_the_crowd(
        h: &Hnsw,
        starts: std::ops::Range<u32>,
        ef: usize,
        predicate: Option<&Predicate>,
        tr: &mut Traversal,
    ) -> Vec<u32> {
        let starts: Vec<Start> = starts
            .map(|id| Start::scored(h, &PAST_THE_CROWD, id.into(), tr).unwrap())
            .collect();
        let scratch = &mut Scratch::default();
        let (query, m) = (&PAST_THE_CROWD, 16);
        let found = search_layer(h, query, &starts, ef, 0, predicate, tr, scratch, m);
        found.unwrap().iter().map(|c| c.id as u32).collect()
    }

    #[test]
    fn a_search_gets_past_more_copies_than_it_has_room_for() {
        let h = crowd_in_the_way();
        // From one copy, or as many as a layer hands down.
        for starts in [0..1, 50..51, 1..17, 40..56] {
            for ef in [4, 5, 10, 20, 64] {
                let tr = &mut Traversal::unfiltered();
                let found = past_the_crowd(&h, starts.clone(), ef, None, tr);
                assert_eq!(found.len(), ef, "{starts:?}, ef {ef}");
                let (answers, rest) = found.split_at(ef.min(20));
                assert!(
                    ANSWERS.zip(answers).all(|(a, &b)| a == b),
                    "{starts:?}, ef {ef}"
                );
                assert!(rest.iter().all(|&id| id < CROWD), "{starts:?}, ef {ef}");
            }
        }
    }

    /// Getting to the crowd may take all the allowance a filtered search has.
    #[test]
    fn a_filtered_search_has_something_left_to_get_past_copies() {
        let h = crowd_in_the_way();
        let predicate = Predicate::And(vec![Atom::Eq {
            col: 0,
            value: AttrValue::Int(1),
        }]);
        let mut tr = Traversal::for_ef(64);
        tr.detours = 0;
        let found = past_the_crowd(&h, 0..1, 64, Some(&predicate), &mut tr);
        assert_eq!(found[..20], ANSWERS.collect::<Vec<_>>());
    }

    /// New rows must not be linked to deleted ones, except to stay in line: the copies
    /// before it lead to the new one through those that were deleted.
    #[test]
    fn a_copy_of_deleted_rows_borrows_no_links_to_deleted_rows() {
        let mut rng = 0xDE1E7Eu64;
        let mut row = || -> Vec<f32> {
            let mut unit = || (xorshift64(&mut rng) >> 40) as f32 / (1 << 24) as f32 - 0.5;
            (0..8).map(|_| unit()).collect()
        };
        let mut h = Hnsw::new(HnswParams::default());
        let same = vec![0.0; 8];
        for _ in 0..300 {
            h.insert(row()).unwrap();
        }
        for _ in 0..200 {
            h.insert(same.clone()).unwrap();
        }
        // Every other row around the copies, and the last of the copies.
        for id in (0..300).filter(|id| id % 2 == 0).chain(460..500) {
            h.deleted[id] = true;
        }
        for _ in 0..20 {
            let id = h.insert(same.clone()).unwrap();
            let list = h.neighbors(id, 0);
            let others = list.iter().filter(|&&n| n < 300);
            assert!(others.clone().count() >= 8);
            assert!(others.clone().all(|&n| n % 2 == 1), "{list:?}");
        }
        let found = h.search(&same, 180, 600).unwrap();
        assert!(found.iter().all(|&(dist, _)| dist == 0.0));
        assert_eq!(found.iter().filter(|&&(_, id)| id >= 500).count(), 20);
    }

    /// Under cosine a row is as near to twice itself as to a copy. The first row with its
    /// vector has none, so it needs links of its own to others, and so do its later copies.
    #[test]
    fn a_crowd_at_the_distance_of_a_copy_is_no_reason_to_stay() {
        let mut rng = 0x2B1D;
        let mut unit = || (xorshift64(&mut rng) >> 40) as f32 / (1 << 24) as f32 - 0.5;
        let mut row = || -> Vec<f32> { (0..16).map(|_| unit()).collect() };
        let mut h = Hnsw::new(HnswParams {
            metric: Metric::Cosine,
            ..HnswParams::default()
        });
        let same: Vec<f32> = row();
        for _ in 0..300 {
            h.insert(row()).unwrap();
        }
        for _ in 0..300 {
            h.insert(same.iter().map(|x| x * 2.0).collect()).unwrap();
        }
        for _ in 0..100 {
            let id = h.insert(same.clone()).unwrap();
            let others = h.neighbors(id, 0).iter().filter(|&&n| n < 300);
            assert!(others.count() >= 8, "{:?}", h.neighbors(id, 0));
        }
        let found = h.search(&same, 400, 800).unwrap();
        assert_eq!(found.iter().filter(|&&(_, id)| id >= 300).count(), 400);
    }

    /// Ids on disk are addresses, so the new one can be far from all of its copies.
    #[test]
    fn the_chain_leads_to_the_nearest_copy() {
        let h = crowd_in_the_way();
        for id in [1 << 40, CROWD.into()] {
            let scratch = &mut Scratch::default();
            let mut from = |known, met: &[NodeRef]| {
                nearest_copy(&h, id, &[0.0], 0, known, met.iter().copied(), scratch).unwrap()
            };
            let last = Some(NodeRef::from(CROWD - 1));
            assert_eq!(from(Some(0), &[]), last);
            assert_eq!(from(None, &[3]), last);
            // One that is no copy.
            assert_eq!(from(None, &[ANSWERS.start.into()]), None);
            assert_eq!(from(None, &[]), None);
        }
    }
}
