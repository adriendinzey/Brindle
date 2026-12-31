//! Building a whole graph, on one thread or several.
//!
//! The first rows go in one by one, as [`Hnsw::insert_with_attrs`] puts them. The rest
//! are linked a batch at a time, in four steps:
//!
//! 1. every row of the batch chooses its neighbors, in the graph as it was before
//!    the batch and among the batch's earlier rows — shared out between threads;
//! 2. one thread writes those lists, and groups the back-edges by the node they lead
//!    back from;
//! 3. every such node's list is extended and pruned, starting from what the build
//!    remembers of the last time ([`Memory`]) — shared out again;
//! 4. one thread writes the results.
//!
//! What a step computes depends on the rows and their order, never on which thread
//! computed it or when. So the graph is the same, byte for byte, for any number of
//! threads, and nothing needs a lock: while threads run, the graph is only read.
//!
//! One thread could go on row by row, and gets a worse graph if it does. The search
//! that places a row sometimes ends in the wrong region, and the row is then linked to
//! nothing near it. In a batch it is also compared with the rows around it in the
//! table, whichever region the search ended in.
//!
//! Threads exist only inside steps 1 and 3, and all of them have ended before
//! anything else happens. That is what lets a Postgres backend use this: whatever it
//! does between batches, including giving up, it does alone (see [`Host`]).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use super::{
    check_vector, choose_neighbors, is_as_long, select_among, select_neighbors, Cand, GraphStore,
    Hnsw, HnswError, HnswParams, Lengths, NodeRef, Scratch, Selection,
};
use crate::distance::dot;
use crate::filter::AttrValue;
use crate::vector::Metric;

/// Rows inserted one by one before the first batch, so that a batch has a graph to
/// search.
///
/// Tests use smaller numbers, which cost them less and are harder on the graph: a
/// batch is as large beside what came before it.
const SERIAL_ROWS: usize = if cfg!(test) { 125 } else { 1000 };

/// Rows linked together. Each is compared with every earlier row of its batch, so
/// the batch must stay small beside what a search looks at; and a batch has to be
/// long enough to be worth starting threads for.
const BATCH_ROWS: usize = if cfg!(test) { 64 } else { 512 };

/// How many lists a thread takes at a time in step 3, where one is quick to do.
const LISTS_AT_ONCE: usize = 16;

/// Neighbors held in memory in step 3 before they are written: 8 MB of them. A whole
/// batch fits at the default parameters. With the densest graphs it could come to
/// gigabytes, so there the step is taken in parts.
const NEIGHBORS_HELD: usize = if cfg!(test) { 1 << 11 } else { 1 << 19 };

/// What the process around a build needs from it. The defaults ask for nothing.
pub trait Host {
    /// Start the helper threads by calling `start`, with whatever has to hold while
    /// they start. A host that does not call it gets the same graph from one thread.
    fn starting(&self, start: &mut dyn FnMut()) {
        start();
    }

    /// Whether the host wants the calling thread back. Asked between one piece of
    /// work and the next, so it has to be cheap.
    fn is_waiting(&self) -> bool {
        false
    }

    /// Called after [`Host::is_waiting`] said yes, once every helper thread has
    /// ended. May panic, which abandons the build.
    fn attend(&self) {}
}

/// A [`Host`] with no requests.
impl Host for () {}

/// What a build remembers of every neighbor list, so that pruning one again costs
/// little more than looking at what was added to it.
///
/// Nearly every new link lands in a full list, most of which was judged the last time
/// that happened. Finding the same verdicts again took nine in ten of the distances a
/// build of clustered rows computed. The price is about 140 bytes a row at the default
/// parameters, until the build is finished.
///
/// A list chosen by two distances at once ([`select_by_both`](super::select_by_both)) has
/// no verdicts here, only distances.
#[derive(Default)]
struct Memory {
    /// How far each neighbor is from the node whose list it is in, slot for slot beside
    /// [`Hnsw`]'s `links`.
    dists: Vec<f32>,
    /// What the rule said of each list, beside `link_counts`.
    judged: Vec<Judged>,
}

/// The part of a neighbor list the rule has been applied to. Neighbors past `all` were
/// added since, while there was room.
#[derive(Clone, Copy, Default)]
struct Judged {
    /// This many neighbors, at the front of the list, passed.
    passed: u32,
    /// This many were judged. The ones that failed come after the ones that passed.
    all: u32,
}

impl Memory {
    /// Make room for the graph's newest nodes.
    fn grow(&mut self, graph: &Hnsw) {
        self.dists.resize(graph.links.len(), 0.0);
        let lists = graph.link_counts.len();
        self.judged.resize(lists, Judged::default());
    }

    /// Measure the lists of the first `count` nodes, which were linked without a memory.
    fn catch_up(&mut self, graph: &Hnsw, count: usize) -> Result<(), HnswError> {
        for id in 0..count {
            for layer in 0..graph.levels(id) {
                let dists = &mut self.dists[graph.layer_slot(id, layer)..];
                for (dist, &n) in dists.iter_mut().zip(graph.neighbors(id, layer)) {
                    let n = graph.vector(n as usize);
                    *dist = graph.metric.distance(graph.vector(id), n)?;
                }
            }
        }
        Ok(())
    }

    /// `id`'s neighbors at `layer` and the rows in `added`, nearest first, each with its
    /// verdict if it has one. `added` can be in any order, and is used as a buffer.
    fn candidates<'a>(
        &'a self,
        graph: &'a Hnsw,
        id: usize,
        layer: usize,
        added: &'a mut Vec<Cand>,
    ) -> impl Iterator<Item = (Cand, Option<bool>)> + 'a {
        let Judged { passed, all } = self.judged[graph.layer_base[id] as usize + layer];
        let (passed, all) = (passed as usize, all as usize);
        let ids = graph.neighbors(id, layer);
        let dists = &self.dists[graph.layer_slot(id, layer)..];
        let cand = move |i: usize| Cand {
            dist: dists[i],
            id: NodeRef::from(ids[i]),
        };
        added.extend((all..ids.len()).map(cand));
        added.sort_unstable();
        // Three runs, each in order already, so there is nothing left to sort.
        let mut passed = (0..passed).map(cand).peekable();
        let mut failed = (passed.len()..all).map(cand).peekable();
        let mut unjudged = added.iter().copied().peekable();
        std::iter::from_fn(move || {
            let first = |a: Option<&Cand>, b: Option<&Cand>| match (a, b) {
                (Some(a), Some(b)) => a < b,
                (a, _) => a.is_some(),
            };
            let (p, f, u) = (passed.peek(), failed.peek(), unjudged.peek());
            if first(f, p) && first(f, u) {
                Some((failed.next()?, Some(false)))
            } else if first(p, u) {
                Some((passed.next()?, Some(true)))
            } else {
                Some((unjudged.next()?, None))
            }
        })
    }
}

/// A new link back to a row from a neighbor it chose.
struct BackEdge {
    /// The neighbor, whose list the row joins.
    node: NodeRef,
    layer: usize,
    row: NodeRef,
    /// The same in both directions, so the neighbor need not work it out again.
    dist: f32,
}

/// Builds an [`Hnsw`] from rows added in order.
pub struct GraphBuilder<H: Host = ()> {
    graph: Hnsw,
    /// Nodes `linked..` are stored in `graph` but nothing leads to them yet.
    linked: usize,
    /// The squared length of every node under inner product. Otherwise empty.
    lengths: Vec<f32>,
    /// The least and the greatest of them.
    length_range: (f32, f32),
    memory: Memory,
    threads: usize,
    host: H,
}

impl<H: Host> GraphBuilder<H> {
    /// `threads` counts the calling one, so 1 (or 0) means no others. It makes a build
    /// faster and changes nothing else.
    pub fn new(params: HnswParams, threads: usize, host: H) -> Self {
        Self {
            graph: Hnsw::new(params),
            linked: 0,
            lengths: Vec::new(),
            length_range: (f32::INFINITY, 0.0),
            memory: Memory::default(),
            threads: threads.max(1),
            host,
        }
    }

    /// The graph so far. Its last rows may not be linked into it yet.
    pub fn graph(&self) -> &Hnsw {
        &self.graph
    }

    /// Add a row and its filterable attributes, returning its node id. An error leaves
    /// a graph that is only good for dropping.
    pub fn add(&mut self, vector: Vec<f32>, attrs: Vec<AttrValue>) -> Result<usize, HnswError> {
        if self.graph.metric == Metric::InnerProduct {
            let length = dot(&vector, &vector);
            self.lengths.push(length);
            let (least, greatest) = self.length_range;
            self.length_range = (least.min(length), greatest.max(length));
        }
        if self.graph.len() < SERIAL_ROWS {
            let id = self.graph.insert_with_attrs(vector, attrs)?;
            self.linked = self.graph.len();
            return Ok(id);
        }
        check_vector(&GraphStore::params(&self.graph), &vector)?;
        let level = self.graph.random_level();
        let id = self.graph.push_node(&vector, attrs, level + 1)?;
        if self.graph.len() - self.linked == BATCH_ROWS {
            self.link_batch()?;
        }
        Ok(id)
    }

    /// The finished graph.
    pub fn finish(mut self) -> Result<Hnsw, HnswError> {
        self.link_batch()?;
        Ok(self.graph)
    }

    fn lengths(&self) -> Lengths<'_> {
        let (least, greatest) = self.length_range;
        if self.graph.metric != Metric::InnerProduct || is_as_long(least, greatest) {
            Lengths::Same
        } else {
            Lengths::Each(&self.lengths)
        }
    }

    fn link_batch(&mut self) -> Result<(), HnswError> {
        let first = self.linked;
        let rows = self.graph.len() - first;
        let lengths = self.lengths();

        let chosen = self.share_out(rows, 1, |graph, i, scratch| {
            let id = first + i;
            let vector = graph.vector(id);
            let mut peers = Vec::with_capacity(i);
            for peer in first..id {
                let dist = graph.metric.distance(vector, graph.vector(peer))?;
                let id = peer as NodeRef;
                peers.push((Cand { dist, id }, graph.levels(peer) - 1));
            }
            let level = graph.levels(id) - 1;
            choose_neighbors(
                graph,
                id as NodeRef,
                vector,
                level,
                &peers,
                lengths,
                scratch,
            )
        })?;

        let nothing_known = self.memory.judged.is_empty();
        self.memory.grow(&self.graph);
        if nothing_known {
            self.memory.catch_up(&self.graph, first)?;
        }
        let mut back: Vec<BackEdge> = Vec::new();
        for (id, lists) in (first..).zip(&chosen) {
            for (layer, selected) in lists {
                let layer = *layer;
                self.set_list(id, layer, selected);
                back.extend(selected.list.iter().map(|c| BackEdge {
                    node: c.id,
                    layer,
                    row: id as NodeRef,
                    dist: c.dist,
                }));
            }
        }
        back.sort_unstable_by_key(|e| (e.node, e.layer, e.row));
        let mut nodes: Vec<_> = back
            .chunk_by(|a, b| (a.node, a.layer) == (b.node, b.layer))
            .collect();
        // Any order gives the same lists. In this one, lists worked out in a row belong
        // to nodes near each other, and need many of the same vectors. That made builds
        // of clustered rows a fifth faster on one thread than going node by node.
        nodes.sort_unstable_by_key(|edges| (edges[0].row, edges[0].layer, edges[0].node));

        // A list depends on no other, so writing some before the rest are worked out
        // changes nothing.
        let part = (NEIGHBORS_HELD / self.graph.max_degree(0)).max(1);
        for nodes in nodes.chunks(part) {
            let (lengths, memory) = (self.lengths(), &self.memory);
            let lists = self.share_out(nodes.len(), LISTS_AT_ONCE, |graph, i, scratch| {
                let BackEdge { node, layer, .. } = nodes[i][0];
                let id = node as usize;
                let cap = graph.max_degree(layer);
                if graph.neighbors(id, layer).len() + nodes[i].len() <= cap {
                    return Ok(None);
                }
                let base = graph.vector(id);
                let old = graph.neighbors(id, layer).iter().map(|&n| n.into());
                let ids = old.chain(nodes[i].iter().map(|e| e.row));
                let one_length = lengths.are_same(node, ids) == Some(true);
                scratch.pruning.clear();
                let edges = nodes[i].iter();
                scratch.pruning.extend(edges.map(|e| Cand {
                    dist: e.dist,
                    id: e.row,
                }));
                let candidates = memory.candidates(graph, id, layer, &mut scratch.pruning);
                let selecting = &mut scratch.selecting;
                let selected = if one_length {
                    select_neighbors(graph, node, base, candidates, cap, selecting)?
                } else {
                    let candidates: Vec<Cand> = candidates.map(|(cand, _)| cand).collect();
                    select_among(graph, node, base, &candidates, cap, selecting)?
                };
                Ok(Some(selected))
            })?;
            for (edges, pruned) in nodes.iter().zip(&lists) {
                let BackEdge { node, layer, .. } = edges[0];
                match pruned {
                    Some(kept) => self.set_list(node as usize, layer, kept),
                    None => self.append(node as usize, layer, edges),
                }
            }
        }

        for id in first..self.graph.len() {
            let level = self.graph.levels(id) - 1;
            if self.graph.entry_point.is_none() || level > self.graph.max_layer {
                self.graph.entry_point = Some(id);
                self.graph.max_layer = level;
            }
        }
        self.linked = self.graph.len();
        Ok(())
    }

    /// Replace a node's list with one the rule has just been applied to.
    fn set_list(&mut self, id: usize, layer: usize, selected: &Selection) {
        let ids: Vec<u32> = selected.ids().map(|n| n as u32).collect();
        self.graph.set_neighbors(id, layer, &ids);
        let from = self.graph.layer_slot(id, layer);
        for (dist, cand) in self.memory.dists[from..].iter_mut().zip(&selected.list) {
            *dist = cand.dist;
        }
        self.memory.judged[self.graph.layer_base[id] as usize + layer] = Judged {
            passed: selected.passed as u32,
            all: selected.judged as u32,
        };
    }

    /// Add to a node's list, which has room for all of `edges`.
    fn append(&mut self, id: usize, layer: usize, edges: &[BackEdge]) {
        let list = self.graph.layer_base[id] as usize + layer;
        let from = self.graph.layer_slot(id, layer) + self.graph.link_counts[list] as usize;
        for (slot, edge) in (from..).zip(edges) {
            self.graph.links[slot] = edge.row as u32;
            self.memory.dists[slot] = edge.dist;
        }
        self.graph.link_counts[list] += edges.len() as u32;
    }

    /// `[task(0), task(1), …, task(count - 1)]`, worked out by all the threads,
    /// `at_once` at a time. Every helper has ended when this returns, or panics.
    fn share_out<T: Send>(
        &self,
        count: usize,
        at_once: usize,
        task: impl Fn(&Hnsw, usize, &mut Scratch) -> Result<T, HnswError> + Sync,
    ) -> Result<Vec<T>, HnswError> {
        let graph = &self.graph;
        let next = AtomicUsize::new(0);
        let stop = AtomicBool::new(false);
        // Whatever a thread takes it finishes, so stopping early loses nothing.
        let work = |wanted_elsewhere: &dyn Fn() -> bool| {
            let mut scratch = Scratch::default();
            let mut done = Vec::new();
            while !stop.load(Ordering::Relaxed) {
                if wanted_elsewhere() {
                    stop.store(true, Ordering::Relaxed);
                    break;
                }
                let from = next.fetch_add(at_once, Ordering::Relaxed);
                if from >= count {
                    break;
                }
                for i in from..count.min(from + at_once) {
                    done.push((i, task(graph, i, &mut scratch)));
                }
            }
            done
        };

        let mut results: Vec<Option<Result<T, HnswError>>> = Vec::new();
        results.resize_with(count, || None);
        // A host that still wants attention after getting it would never let the build
        // go on, so it is asked again only at the next step.
        let mut attended = false;
        loop {
            let parts = std::thread::scope(|scope| {
                let mut helpers = Vec::new();
                if self.threads > 1 && count > at_once {
                    self.host.starting(&mut || {
                        for _ in 1..self.threads {
                            // Too many threads on the machine is no reason to fail:
                            // the ones there are do all the work.
                            let helper = std::thread::Builder::new()
                                .name("brindle build".into())
                                .spawn_scoped(scope, || work(&|| false));
                            helpers.extend(helper);
                        }
                    });
                }
                let mut parts = vec![work(&|| !attended && self.host.is_waiting())];
                for helper in helpers {
                    match helper.join() {
                        Ok(part) => parts.push(part),
                        Err(panic) => std::panic::resume_unwind(panic),
                    }
                }
                parts
            });
            for (i, result) in parts.into_iter().flatten() {
                results[i] = Some(result);
            }
            if !stop.swap(false, Ordering::Relaxed) {
                break;
            }
            self.host.attend();
            attended = self.host.is_waiting();
        }
        // Every index was handed out, and whoever took one finished it.
        debug_assert!(results.iter().all(Option::is_some));
        results.into_iter().flatten().collect()
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use super::*;
    use crate::filter::{Atom, Predicate};
    use crate::hnsw::xorshift64;
    use crate::vector::Metric;

    const DIM: usize = 16;
    const ROWS: usize = SERIAL_ROWS + 4 * BATCH_ROWS + 19;

    /// Vectors around 40 centers. `sorted` puts each center's rows next to each other,
    /// as in a table loaded one category at a time.
    fn rows(count: usize, sorted: bool) -> Vec<Vec<f32>> {
        seeded_rows(0x5EED, count, sorted)
    }

    fn seeded_rows(seed: u64, count: usize, sorted: bool) -> Vec<Vec<f32>> {
        let mut rng = seed;
        let mut unit = || (xorshift64(&mut rng) >> 40) as f32 / (1 << 24) as f32 - 0.5;
        let centers: Vec<Vec<f32>> = (0..40)
            .map(|_| (0..DIM).map(|_| unit() * 4.0).collect())
            .collect();
        (0..count)
            .map(|i| {
                let center = if sorted { i * 40 / count } else { i % 40 };
                centers[center].iter().map(|c| c + unit()).collect()
            })
            .collect()
    }

    fn params(metric: Metric) -> HnswParams {
        HnswParams {
            metric,
            ..HnswParams::default()
        }
    }

    fn build<H: Host>(params: HnswParams, threads: usize, host: H, rows: &[Vec<f32>]) -> Hnsw {
        let mut builder = GraphBuilder::new(params, threads, host);
        for (i, row) in rows.iter().enumerate() {
            let attrs = vec![AttrValue::Int(i as i64 % 10)];
            assert_eq!(builder.add(row.clone(), attrs).expect("add"), i);
        }
        builder.finish().expect("finish")
    }

    fn one_by_one(params: HnswParams, rows: &[Vec<f32>]) -> Hnsw {
        let mut graph = Hnsw::new(params);
        for (i, row) in rows.iter().enumerate() {
            let attrs = vec![AttrValue::Int(i as i64 % 10)];
            graph.insert_with_attrs(row.clone(), attrs).expect("insert");
        }
        graph
    }

    /// Queries from between the rows, each with the distance of its tenth nearest row
    /// among those that match.
    fn queries(graph: &Hnsw, predicate: Option<&Predicate>) -> Vec<(Vec<f32>, f32)> {
        (0..100)
            .map(|q| {
                let (a, b) = (q * 13 % graph.len(), (q * 13 + 1) % graph.len());
                let query: Vec<f32> = graph
                    .vector(a)
                    .iter()
                    .zip(graph.vector(b))
                    .map(|(x, y)| 0.8 * x + 0.2 * y)
                    .collect();
                let mut exact = graph.brute_force(&query, graph.len()).expect("exact");
                exact.retain(|&(_, id)| graph.node_matches(id, predicate));
                (query, exact[9].0)
            })
            .collect()
    }

    /// The share of the true ten nearest that a search finds.
    fn recall(
        graph: &Hnsw,
        queries: &[(Vec<f32>, f32)],
        ef: usize,
        predicate: Option<&Predicate>,
    ) -> f64 {
        let found: usize = queries
            .iter()
            .map(|(query, tenth)| {
                let near = match predicate {
                    None => graph.search(query, 10, ef),
                    Some(p) => graph.search_filtered(query, 10, ef, p),
                };
                near.expect("search")
                    .iter()
                    .filter(|r| r.0 <= *tenth)
                    .count()
            })
            .sum();
        found as f64 / (10 * queries.len()) as f64
    }

    /// How much more a parallel build finds than a serial one, for each `ef`.
    fn gains(
        serial: &Hnsw,
        parallel: &Hnsw,
        predicate: Option<&Predicate>,
        efs: [usize; 2],
    ) -> [f64; 2] {
        let queries = queries(serial, predicate);
        efs.map(|ef| {
            recall(parallel, &queries, ef, predicate) - recall(serial, &queries, ef, predicate)
        })
    }

    #[test]
    fn any_number_of_threads_builds_the_same_graph() {
        let rows = rows(ROWS, false);
        let two = build(params(Metric::L2), 2, (), &rows).to_bytes();
        for threads in [0, 1, 3, 4, 9] {
            assert_eq!(
                build(params(Metric::L2), threads, (), &rows).to_bytes(),
                two,
                "{threads} threads"
            );
        }
    }

    /// Rows of every awkward kind: many alike, some at equal distances, and some without
    /// a direction, which have no cosine distance to anything.
    fn awkward_rows() -> Vec<Vec<f32>> {
        let mut rows = rows(ROWS, false);
        for i in 0..rows.len() {
            match i % 10 {
                0 => rows[i] = rows[i % 7].clone(),
                1 => rows[i] = vec![0.0; DIM],
                2 => rows[i].iter_mut().for_each(|x| *x = x.round()),
                _ => {}
            }
        }
        rows
    }

    /// The rows that have a direction, all equally long, as normalized embeddings are.
    fn of_one_length(mut rows: Vec<Vec<f32>>) -> Vec<Vec<f32>> {
        rows.retain(|row| dot(row, row) > 0.0);
        for row in &mut rows {
            let length = dot(row, row).sqrt();
            row.iter_mut().for_each(|x| *x /= length);
        }
        rows
    }

    /// Rows of one length but for a few odd ones, all of which come after several batches.
    fn mostly_of_one_length() -> Vec<Vec<f32>> {
        let mut rows = of_one_length(rows(ROWS, false));
        for (i, times) in [(300, 0.0), (330, 3.0), (331, 0.2), (390, 1.1)] {
            rows[i].iter_mut().for_each(|x| *x *= times);
        }
        rows
    }

    #[test]
    fn remembering_verdicts_does_not_change_the_graph() {
        for (metric, m, gamma, rows) in [
            (Metric::L2, 16, 1.0, awkward_rows()),
            (Metric::Cosine, 16, 1.0, awkward_rows()),
            (Metric::InnerProduct, 4, 1.0, of_one_length(awkward_rows())),
            (Metric::InnerProduct, 16, 1.0, awkward_rows()),
            (Metric::InnerProduct, 4, 1.0, mostly_of_one_length()),
            (Metric::L2, 4, 2.5, rows(ROWS, false)),
            (Metric::Cosine, 4, 1.0, rows(ROWS, true)),
        ] {
            let params = HnswParams {
                m,
                gamma,
                ..params(metric)
            };
            let mut builder = GraphBuilder::new(params, 3, ());
            let mut forgetful = GraphBuilder::new(params, 1, ());
            for row in rows {
                builder.add(row.clone(), Vec::new()).expect("a good row");
                forgetful.add(row, Vec::new()).expect("a good row");
                forgetful.memory.judged.fill(Judged::default());
            }
            let graph = builder.finish().expect("a graph").to_bytes();
            let forgetful = forgetful.finish().expect("a graph").to_bytes();
            assert!(graph == forgetful, "{metric:?}, m {m}, gamma {gamma}");
        }
    }

    #[test]
    fn a_build_remembers_its_lists_as_they_are() {
        for (metric, rows) in [
            (Metric::L2, awkward_rows()),
            (Metric::Cosine, awkward_rows()),
            (Metric::InnerProduct, of_one_length(awkward_rows())),
            (Metric::InnerProduct, mostly_of_one_length()),
        ] {
            let mut builder = GraphBuilder::new(params(metric), 1, ());
            for row in rows {
                builder.add(row, Vec::new()).expect("a good row");
            }
            builder.link_batch().expect("a batch");
            let (graph, memory) = (&builder.graph, &builder.memory);
            let mut judged = 0;
            for id in 0..graph.len() {
                for layer in 0..graph.levels(id) {
                    let dists = &memory.dists[graph.layer_slot(id, layer)..];
                    let neighbors = graph.neighbors(id, layer);
                    let mut list = Vec::new();
                    for (&n, dist) in neighbors.iter().zip(dists) {
                        let (a, b) = (graph.vector(id), graph.vector(n as usize));
                        let d = metric.distance(a, b).expect("equal dimensions");
                        assert!(d.to_bits() == dist.to_bits() || d.is_nan() && dist.is_nan());
                        list.push(Cand {
                            dist: d,
                            id: n.into(),
                        });
                    }
                    let known = memory.judged[graph.layer_base[id] as usize + layer];
                    list.truncate(known.all as usize);
                    judged += list.len();
                    let was: Vec<NodeRef> = list.iter().map(|c| c.id).collect();
                    list.sort_unstable();
                    let fresh = list.into_iter().map(|c| (c, None));
                    let cap = graph.max_degree(layer);
                    let (node, base) = (id as NodeRef, graph.vector(id));
                    let mut selecting = super::super::Selecting::default();
                    let again = select_neighbors(graph, node, base, fresh, cap, &mut selecting)
                        .expect("a list of nodes there are");
                    assert_eq!(again.passed, known.passed as usize);
                    assert_eq!(again.ids().collect::<Vec<_>>(), was);
                }
            }
            assert!(
                judged > graph.len(),
                "{metric:?}: hardly anything was judged"
            );
        }
    }

    /// Rows that lean one way, some much longer than others, as in recommendation data where
    /// the popular items are long.
    fn leaning_rows(count: usize) -> Vec<Vec<f32>> {
        let mut rng = 0x1EA4;
        let mut unit = || (xorshift64(&mut rng) >> 40) as f32 / (1 << 24) as f32 - 0.5;
        (0..count)
            .map(|_| {
                let length = (5.0 * unit()).exp();
                let mut row: Vec<f32> = (0..DIM).map(|_| unit() * length).collect();
                row[0] += 3.0 * length;
                row
            })
            .collect()
    }

    #[test]
    fn every_row_can_be_reached() {
        const COUNT: usize = 2000;
        let few_odd = mostly_of_one_length();
        for (what, rows) in [
            ("clusters", rows(COUNT, false)),
            ("leaning rows", leaning_rows(COUNT)),
            ("a few of another length", few_odd),
        ] {
            let count = rows.len();
            for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
                for (how, graph) in [
                    ("in batches", build(params(metric), 2, (), &rows)),
                    ("one by one", one_by_one(params(metric), &rows)),
                ] {
                    let found = graph.search(&rows[0], count, count).expect("search");
                    let lost = count - found.len();
                    assert!(
                        lost <= count / 1000,
                        "{metric:?}, {what}, {how}: {lost} lost"
                    );
                }
            }
        }
    }

    /// If the lists hold nothing but the longest rows, the longest in some other direction
    /// than most are out of reach, and those can be what a query wants.
    #[test]
    fn inner_product_finds_long_rows_that_lean_no_way() {
        let rows = leaning_rows(2000);
        for (how, graph) in [
            (
                "in batches",
                build(params(Metric::InnerProduct), 2, (), &rows),
            ),
            (
                "one by one",
                one_by_one(params(Metric::InnerProduct), &rows),
            ),
        ] {
            let queries: Vec<_> = seeded_rows(0xD1FF, 100, false)
                .into_iter()
                .map(|mut query| {
                    query[0] = 0.0;
                    let tenth = graph.brute_force(&query, 10).expect("exact")[9].0;
                    (query, tenth)
                })
                .collect();
            let recall = recall(&graph, &queries, 64, None);
            assert!(recall >= 0.98, "{how}: {recall}");
        }
    }

    /// The rows decide for themselves whether inner product needs links by L2 as well. A
    /// builder that knows them to be equally long only saves them the trouble.
    #[test]
    fn rows_of_one_length_are_linked_by_inner_product_alone() {
        let rows = of_one_length(rows(ROWS, false));
        let mut told = GraphBuilder::new(params(Metric::InnerProduct), 2, ());
        let mut untold = GraphBuilder::new(params(Metric::InnerProduct), 2, ());
        untold.length_range.0 = 0.0;
        for row in &rows {
            told.add(row.clone(), Vec::new()).expect("a good row");
            untold.add(row.clone(), Vec::new()).expect("a good row");
        }
        assert!(
            matches!(told.lengths(), Lengths::Same),
            "rounding makes a length"
        );
        let told = told.finish().expect("a graph").to_bytes();
        assert!(told == untold.finish().expect("a graph").to_bytes());
    }

    /// Boilerplate text and documents loaded twice give rows with equal vectors. They used
    /// to take every place in each other's lists. A search that met them could not leave,
    /// and all but the first forty or so could not be found.
    #[test]
    fn identical_rows_hide_no_others_and_are_all_found() {
        const COUNT: usize = 1500;
        type Kind = (&'static str, fn(usize) -> Option<usize>, f64);
        // Which vector a row repeats, if any, and the least share of the ten nearest rows
        // a search may find.
        let kinds: [Kind; 5] = [
            ("none", |_| None, 0.995),
            ("a tenth", |i| (i % 10 == 5).then_some(0), 0.99),
            ("the first fifth", |i| (i < COUNT / 5).then_some(0), 0.99),
            (
                "the rest, three vectors",
                |i| (i > COUNT / 3).then_some(i % 3),
                0.98,
            ),
            ("all, 100 times", |i| Some(i % (COUNT / 100)), 0.995),
        ];
        let mut rng = 0xC0B1E5;
        let mut random = |count: usize| -> Vec<Vec<f32>> {
            let mut unit = || (xorshift64(&mut rng) >> 40) as f32 / (1 << 24) as f32 - 0.5;
            let mut row = || (0..DIM).map(|_| unit()).collect();
            (0..count).map(|_| row()).collect()
        };
        let (plain, repeated, wanted) = (random(COUNT), random(COUNT / 100), random(100));

        for (what, repeats, least) in kinds {
            let row = |i: usize| repeats(i).map_or(&plain[i], |which| &repeated[which]);
            let rows: Vec<Vec<f32>> = (0..COUNT).map(|i| row(i).clone()).collect();
            for (metric, how, graph) in [
                (
                    Metric::L2,
                    "in batches",
                    build(params(Metric::L2), 2, (), &rows),
                ),
                (
                    Metric::L2,
                    "one by one",
                    one_by_one(params(Metric::L2), &rows),
                ),
                (
                    Metric::Cosine,
                    "in batches",
                    build(params(Metric::Cosine), 2, (), &rows),
                ),
                (
                    Metric::InnerProduct,
                    "in batches",
                    build(params(Metric::InnerProduct), 2, (), &rows),
                ),
                (
                    Metric::InnerProduct,
                    "one by one",
                    one_by_one(params(Metric::InnerProduct), &rows),
                ),
            ] {
                let what = format!("{metric:?}, {what}, {how}");
                let found = graph.search(&repeated[0], COUNT, COUNT).expect("search");
                let copies = |&id: &usize| repeats(id) == Some(0);
                let found = found.iter().map(|&(_, id)| id).filter(copies).count();
                assert_eq!(found, (0..COUNT).filter(copies).count(), "{what}");

                let exact = |query| graph.brute_force(query, 10).expect("exact")[9].0;
                let queries: Vec<_> = wanted.iter().map(|q| (q.clone(), exact(q))).collect();
                let recall = recall(&graph, &queries, 64, None);
                assert!(recall >= least, "{what}: {recall}");

                // Whichever copy a search meets, it can go on from there. The first rows may
                // have had nothing but copies to link to.
                if repeats(0).is_some() && repeats(COUNT - 1).is_some() {
                    continue; // Too few vectors to ask for many links.
                }
                for id in COUNT / 5..COUNT {
                    let mut others: Vec<&[f32]> = graph
                        .neighbors(id, 0)
                        .iter()
                        .map(|&n| graph.vector(n as usize))
                        .filter(|&n| n != graph.vector(id))
                        .collect();
                    others.sort_by(|a, b| a.partial_cmp(b).expect("no NaN"));
                    others.dedup();
                    let others = others.len();
                    assert!(others >= 8, "{what}: row {id} leads to {others} others");
                }
            }
        }
    }

    /// A copy of another neighbor leads nowhere new, so it only gets a place nothing else
    /// wants, whichever of the two distances found it.
    #[test]
    fn copies_of_other_rows_come_last_under_inner_product() {
        const LINKS: usize = 8;
        for base in 0..20 {
            let mut rows = seeded_rows(base, 1 + LINKS, false);
            rows.extend_from_within(1..);
            let graph = one_by_one(params(Metric::InnerProduct), &rows);
            let base = graph.vector(0);
            let mut candidates: Vec<Cand> = (1..rows.len())
                .map(|id| Cand {
                    dist: graph.distance(base, id as NodeRef).expect("a node"),
                    id: id as NodeRef,
                })
                .collect();
            candidates.sort_unstable();
            let mut selecting = super::super::Selecting::default();
            let list = select_among(&graph, 0, base, &candidates, LINKS, &mut selecting)
                .expect("a list of nodes there are");
            let mut different: Vec<usize> =
                list.ids().map(|id| (id as usize - 1) % LINKS).collect();
            different.sort_unstable();
            assert_eq!(different, Vec::from_iter(0..LINKS));
        }
    }

    /// The chain is what finds every copy, however many there are. It has to hold under inner
    /// product too, where a longer row can be nearer than a copy.
    #[test]
    fn each_copy_is_linked_to_the_next() {
        let mut rows = rows(1200, false);
        let same = rows[0].clone();
        let copies: Vec<usize> = (0..rows.len()).filter(|i| i % 4 == 1).collect();
        copies.iter().for_each(|&i| rows[i].clone_from(&same));
        for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
            for (how, graph) in [
                ("in batches", build(params(metric), 2, (), &rows)),
                ("one by one", one_by_one(params(metric), &rows)),
            ] {
                let leads = |a: usize, b: usize| graph.neighbors(a, 0).contains(&(b as u32));
                for pair in copies.windows(2) {
                    let both = leads(pair[0], pair[1]) && leads(pair[1], pair[0]);
                    assert!(both, "{metric:?}, {how}: {pair:?}");
                }
            }
        }
    }

    /// Rows in tight clusters far apart, which is where a search ends in the wrong one.
    /// Placed by a search alone, some rows are linked to no other of their cluster.
    #[test]
    fn a_batch_strands_fewer_rows_than_single_inserts() {
        const CLUSTERS: usize = 16;
        let mut rng = 0x5EED;
        let mut unit = || (xorshift64(&mut rng) >> 40) as f32 / (1 << 24) as f32 - 0.5;
        let centers: Vec<Vec<f32>> = (0..CLUSTERS)
            .map(|_| (0..64).map(|_| unit()).collect())
            .collect();
        let rows: Vec<Vec<f32>> = (0..8000)
            .map(|i| {
                centers[i % CLUSTERS]
                    .iter()
                    .map(|c| c + unit() * 0.25)
                    .collect()
            })
            .collect();
        let stranded = |graph: &Hnsw| {
            let alone = |id: usize| {
                let near = graph.neighbors(id, 0).iter();
                near.filter(|&&n| n as usize % CLUSTERS == id % CLUSTERS)
                    .count()
                    == 0
            };
            (0..rows.len()).filter(|&id| alone(id)).count()
        };
        // Short lists, so that so few rows are enough for it to happen.
        let params = HnswParams {
            m: 4,
            ef_construction: 16,
            ..params(Metric::L2)
        };
        let single = stranded(&one_by_one(params, &rows));
        let batched = stranded(&build(params, 4, (), &rows));
        assert!(
            batched * 2 < single,
            "{batched} in batches, {single} one by one"
        );
    }

    #[test]
    fn a_small_table_is_built_row_by_row() {
        let rows = rows(SERIAL_ROWS, false);
        assert_eq!(
            build(params(Metric::L2), 4, (), &rows).to_bytes(),
            one_by_one(params(Metric::L2), &rows).to_bytes()
        );
    }

    /// Rows that arrive grouped are the hard case: a whole batch belongs somewhere the
    /// graph has not reached, so its rows have to find each other.
    ///
    /// Two graphs over the same rows differ by up to 0.02 either way in what a
    /// filtered search finds, so what is compared is the mean over several sets.
    #[test]
    fn a_parallel_build_finds_as_much_as_a_serial_one() {
        const SEEDS: u64 = 6;
        let third = Predicate::And(vec![Atom::Eq {
            col: 0,
            value: AttrValue::Int(3),
        }]);
        let efs = [16, 64];
        let dense = HnswParams {
            gamma: 2.0,
            ..params(Metric::L2)
        };
        for (what, params, sorted) in [
            ("l2", params(Metric::L2), false),
            ("l2, grouped rows", params(Metric::L2), true),
            ("cosine, grouped rows", params(Metric::Cosine), true),
            ("inner product", params(Metric::InnerProduct), false),
            ("gamma 2, grouped rows", dense, true),
        ] {
            let third = &third;
            let sets: Vec<_> = std::thread::scope(|scope| {
                let sets: Vec<_> = (1..=SEEDS)
                    .map(|seed| {
                        scope.spawn(move || {
                            let rows = seeded_rows(seed * 0x5EED, ROWS, sorted);
                            let serial = one_by_one(params, &rows);
                            let parallel = build(params, 2, (), &rows);
                            [None, Some(third)].map(|p| gains(&serial, &parallel, p, efs))
                        })
                    })
                    .collect();
                sets.into_iter().map(|s| s.join().expect("a set")).collect()
            });
            for (f, filtered) in [false, true].into_iter().enumerate() {
                for (e, ef) in efs.into_iter().enumerate() {
                    let mean = sets.iter().map(|set| set[f][e]).sum::<f64>() / SEEDS as f64;
                    assert!(
                        mean > -0.01,
                        "{what}, ef {ef}, filtered {filtered}: recall changes by {mean:.4}"
                    );
                }
            }
        }
    }

    #[test]
    fn identical_rows_cost_a_parallel_build_no_more_than_a_serial_one() {
        let mut rows = rows(ROWS, false);
        for i in (0..ROWS).step_by(10) {
            rows[i] = vec![0.25; DIM];
        }
        let serial = one_by_one(params(Metric::L2), &rows);
        let parallel = build(params(Metric::L2), 4, (), &rows);
        for gain in gains(&serial, &parallel, None, [16, 64]) {
            assert!(gain > -0.01, "recall changes by {gain:.4}");
        }
    }

    #[test]
    fn a_batch_leaves_a_well_formed_graph() {
        let graph = build(params(Metric::L2), 4, (), &rows(ROWS, true));
        assert_eq!(graph.len(), ROWS);
        let top = (0..ROWS).map(|id| graph.levels(id) - 1).max();
        assert_eq!(top, Some(graph.max_layer));
        let entry = graph.entry_point.expect("an entry point");
        assert_eq!(graph.levels(entry) - 1, graph.max_layer);
        for id in 0..ROWS {
            for layer in 0..graph.levels(id) {
                let list = graph.neighbors(id, layer);
                assert!(!list.is_empty() || layer > 0, "row {id} has no neighbors");
                assert!(list.len() <= graph.max_degree(layer));
                let mut seen = list.to_vec();
                seen.sort_unstable();
                seen.dedup();
                assert_eq!(seen.len(), list.len(), "row {id} lists a neighbor twice");
                for &n in list {
                    assert_ne!(n as usize, id);
                    assert!(graph.levels(n as usize) > layer);
                }
            }
        }
    }

    /// Asks for attention every third time it is asked, and checks it is alone.
    #[derive(Default)]
    struct Nosy {
        asked: Cell<usize>,
        attended: Cell<usize>,
        never_satisfied: bool,
        gives_up_at: Option<usize>,
    }

    impl Host for &Nosy {
        fn is_waiting(&self) -> bool {
            self.asked.set(self.asked.get() + 1);
            self.never_satisfied || self.asked.get().is_multiple_of(3)
        }

        fn attend(&self) {
            self.attended.set(self.attended.get() + 1);
            if self.gives_up_at == Some(self.attended.get()) {
                panic!("cancelled");
            }
        }
    }

    #[test]
    fn interruptions_do_not_change_the_graph() {
        let rows = rows(SERIAL_ROWS + BATCH_ROWS, false);
        let calm = build(params(Metric::L2), 3, (), &rows).to_bytes();
        for never_satisfied in [false, true] {
            let nosy = Nosy {
                never_satisfied,
                ..Nosy::default()
            };
            assert_eq!(build(params(Metric::L2), 3, &nosy, &rows).to_bytes(), calm);
            assert!(nosy.attended.get() > 1);
        }
    }

    #[test]
    fn a_host_can_abandon_a_build() {
        let rows = rows(SERIAL_ROWS + BATCH_ROWS, false);
        let nosy = Nosy {
            gives_up_at: Some(5),
            ..Nosy::default()
        };
        let abandoned = catch_unwind(AssertUnwindSafe(|| {
            build(params(Metric::L2), 3, &nosy, &rows)
        }));
        assert!(abandoned.is_err());
        assert_eq!(nosy.attended.get(), 5);
    }

    #[test]
    fn a_build_that_gets_no_helpers_still_finishes() {
        struct Refuses;
        impl Host for Refuses {
            fn starting(&self, _start: &mut dyn FnMut()) {}
        }
        let rows = rows(SERIAL_ROWS + BATCH_ROWS + 3, false);
        assert_eq!(
            build(params(Metric::L2), 4, Refuses, &rows).to_bytes(),
            build(params(Metric::L2), 4, (), &rows).to_bytes()
        );
    }

    /// A thread that dies must take the build with it, on the calling thread and with
    /// its own message, after every other thread has ended.
    #[test]
    fn a_panic_in_a_helper_reaches_the_caller() {
        let caller = std::thread::current().id();
        let builder = GraphBuilder::new(params(Metric::L2), 3, ());
        let helper_ran = AtomicBool::new(false);
        let died = catch_unwind(AssertUnwindSafe(|| {
            builder.share_out(100, 1, |_, i, _| {
                if std::thread::current().id() != caller {
                    helper_ran.store(true, Ordering::Relaxed);
                    panic!("a helper broke");
                }
                // The caller must not finish everything before a helper has started.
                while !helper_ran.load(Ordering::Relaxed) {
                    std::thread::yield_now();
                }
                Ok(i)
            })
        }));
        let message = died.expect_err("the panic was lost");
        assert_eq!(message.downcast_ref::<&str>(), Some(&"a helper broke"));
    }

    #[test]
    fn a_bad_row_is_refused_in_a_batch_too() {
        let mut builder = GraphBuilder::new(params(Metric::L2), 2, ());
        for row in rows(SERIAL_ROWS + 1, false) {
            builder.add(row, vec![]).expect("add");
        }
        assert_eq!(builder.add(vec![], vec![]), Err(HnswError::EmptyVector));
        assert!(matches!(
            builder.add(vec![1.0; DIM + 1], vec![]),
            Err(HnswError::DimensionMismatch { .. })
        ));
        assert_eq!(builder.graph().len(), SERIAL_ROWS + 1);
    }
}
