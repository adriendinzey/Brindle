//! Buffer-manager-backed storage for the durable HNSW index (docs/STORAGE.md
//! §3, §6, §7).
//!
//! This is the layer that puts the pure byte codecs in [`super::page`] onto real
//! Postgres pages: it pins and locks buffers, allocates element/neighbor items
//! with `PageAddItemExtended`, reads them back through the buffer cache, and
//! manages the metapage at block 0. The graph search and insert run over it
//! through the pure-core `GraphStore`/`GraphStoreMut` traits, so the algorithm
//! itself lives in `brindle_core::hnsw`, not here.
//!
//! WAL is deliberately out of scope for now (a later task wraps these page
//! mutations in generic WAL records); every mutation here `MarkBufferDirty`s the
//! buffer so a clean shutdown persists it, which is what the restart test needs.
//!
//! Lock discipline (docs/STORAGE.md §8): every path holds at most one buffer
//! content lock at a time, and [`LockedBuffer`] releases both the lock and the
//! pin on drop — including on an error unwind — so no path leaks either.

use pgrx::pg_sys;

use brindle_core::distance::DistanceError;
use brindle_core::filter::AttrValue;
use brindle_core::hnsw::{GraphParams, GraphStore, HnswError, NodeRef};

use super::page::{self, Meta, PageError, Special};
use super::storage::TidPair;

/// The metapage is block 0 of the main fork.
pub(crate) const META_BLOCK: pg_sys::BlockNumber = 0;

/// A pinned, content-locked buffer. Drop releases the lock and the pin together,
/// so an early return or a panic cannot leak either — the property the
/// no-leak acceptance criterion rests on.
pub(crate) struct LockedBuffer {
    buffer: pg_sys::Buffer,
}

impl LockedBuffer {
    /// Pin `blkno` in `forknum` and take `mode` (`BUFFER_LOCK_SHARE` /
    /// `BUFFER_LOCK_EXCLUSIVE`) on it.
    ///
    /// # Safety
    /// `index` is an open relation this backend may access; `blkno` exists in
    /// `forknum`.
    unsafe fn read(
        index: pg_sys::Relation,
        forknum: pg_sys::ForkNumber::Type,
        blkno: pg_sys::BlockNumber,
        mode: i32,
    ) -> Self {
        let buffer = pg_sys::ReadBufferExtended(
            index,
            forknum,
            blkno,
            pg_sys::ReadBufferMode::RBM_NORMAL,
            core::ptr::null_mut(),
        );
        pg_sys::LockBuffer(buffer, mode);
        Self { buffer }
    }

    /// Extend `forknum` by one page and take an exclusive lock on it. Writer
    /// serialization (docs/STORAGE.md §8.3) is what keeps two backends from
    /// racing here; the `P_NEW` path does not take the extension lock itself.
    ///
    /// # Safety
    /// As [`LockedBuffer::read`], and the caller holds the writer lock.
    unsafe fn extend(index: pg_sys::Relation, forknum: pg_sys::ForkNumber::Type) -> Self {
        let buffer = pg_sys::ReadBufferExtended(
            index,
            forknum,
            pg_sys::InvalidBlockNumber, // P_NEW: append a fresh block
            pg_sys::ReadBufferMode::RBM_NORMAL,
            core::ptr::null_mut(),
        );
        pg_sys::LockBuffer(buffer, pg_sys::BUFFER_LOCK_EXCLUSIVE as i32);
        Self { buffer }
    }

    #[inline]
    unsafe fn page(&self) -> pg_sys::Page {
        pg_sys::BufferGetPage(self.buffer)
    }

    #[inline]
    fn block_number(&self) -> pg_sys::BlockNumber {
        unsafe { pg_sys::BufferGetBlockNumber(self.buffer) }
    }

    #[inline]
    unsafe fn mark_dirty(&self) {
        pg_sys::MarkBufferDirty(self.buffer);
    }
}

impl Drop for LockedBuffer {
    fn drop(&mut self) {
        // Unlocks the content lock and drops the pin in one call, on every path.
        unsafe { pg_sys::UnlockReleaseBuffer(self.buffer) }
    }
}

/// Initialize `page` as a Brindle page of `special_kind`: reserve the 8-byte
/// special space, stamp it, and (for data pages) leave it ready for
/// `PageAddItemExtended`.
///
/// # Safety
/// `page` points at a `BLCKSZ` buffer this backend holds exclusively locked.
unsafe fn init_page(page: pg_sys::Page, special_kind: u16) {
    pg_sys::PageInit(page, pg_sys::BLCKSZ as usize, page::SPECIAL_SIZE);
    let special = pg_sys::PageGetSpecialPointer(page).cast::<u8>();
    let bytes = Special::new(special_kind).encode();
    core::ptr::copy_nonoverlapping(bytes.as_ptr(), special, page::SPECIAL_SIZE);
}

/// Read and validate a page's special space, returning its decoded form.
///
/// # Safety
/// `page` points at an initialized `BLCKSZ` buffer this backend holds locked.
unsafe fn read_special(page: pg_sys::Page) -> Special {
    let src = pg_sys::PageGetSpecialPointer(page).cast::<u8>();
    let mut bytes = [0u8; page::SPECIAL_SIZE];
    core::ptr::copy_nonoverlapping(src, bytes.as_mut_ptr(), page::SPECIAL_SIZE);
    Special::decode(&bytes)
}

// ---- metapage (block 0) --------------------------------------------------

/// Write the metapage into a freshly initialized block 0. The struct lives in
/// the page's content area (`PageGetContents`), not as a line-pointer item, so
/// `magic`/`version` sit at the fixed page offsets the format check relies on
/// (docs/STORAGE.md §3.2).
///
/// # Safety
/// `page` is block 0, exclusively locked.
unsafe fn write_meta_page(page: pg_sys::Page, meta: &Meta) {
    init_page(page, page::PAGE_KIND_META);
    let contents = pg_sys::PageGetContents(page).cast::<u8>();
    let bytes = meta.encode();
    core::ptr::copy_nonoverlapping(bytes.as_ptr(), contents, page::META_SIZE);
    // Mark the content area used so `pd_lower` covers the struct, matching how
    // pgvector and the interim format carry their metapages.
    let header = page.cast::<pg_sys::PageHeaderData>();
    let contents_off = contents as usize - page as usize;
    (*header).pd_lower = (contents_off + page::META_SIZE) as u16;
}

/// Read and validate the metapage. Validation order is magic, then version,
/// then special space (docs/STORAGE.md I2b): an index in an older on-disk
/// format gets a clean [`PageError::UnsupportedVersion`] rather than an
/// out-of-page read.
///
/// # Safety
/// `index` is an open relation this backend may read.
pub(crate) unsafe fn read_meta(index: pg_sys::Relation) -> Result<Meta, PageError> {
    let buf = LockedBuffer::read(
        index,
        pg_sys::ForkNumber::MAIN_FORKNUM,
        META_BLOCK,
        pg_sys::BUFFER_LOCK_SHARE as i32,
    );
    let page = buf.page();
    let contents = pg_sys::PageGetContents(page).cast::<u8>();
    let mut bytes = [0u8; page::META_SIZE];
    core::ptr::copy_nonoverlapping(contents, bytes.as_mut_ptr(), page::META_SIZE);
    // `Meta::decode` checks magic then version before anything reads the special
    // space, so decode it first; only then validate the page kind.
    let meta = Meta::decode(&bytes)?;
    read_special(page).check(page::PAGE_KIND_META)?;
    Ok(meta)
}

/// Overwrite the metapage in place under the writer lock. Used when an insert
/// moves the entry point or bumps a counter (docs/STORAGE.md §7.2 steps 5–6).
///
/// # Safety
/// `index` is an open, writable relation and the caller holds the writer lock.
pub(crate) unsafe fn update_meta(index: pg_sys::Relation, meta: &Meta) {
    let buf = LockedBuffer::read(
        index,
        pg_sys::ForkNumber::MAIN_FORKNUM,
        META_BLOCK,
        pg_sys::BUFFER_LOCK_EXCLUSIVE as i32,
    );
    let page = buf.page();
    let contents = pg_sys::PageGetContents(page).cast::<u8>();
    let bytes = meta.encode();
    core::ptr::copy_nonoverlapping(bytes.as_ptr(), contents, page::META_SIZE);
    buf.mark_dirty();
}

// ---- item reads ----------------------------------------------------------

/// Run `f` over the raw bytes of the item at `(blkno, offset)`, holding the page
/// share-locked for the duration and releasing it after. The item's `kind` byte
/// is validated against `expected` before `f` sees it (docs/STORAGE.md I4).
///
/// The closure form keeps the buffer pinned exactly as long as the bytes are
/// borrowed and no longer — the pin never escapes into generic core code.
///
/// # Safety
/// `index` is an open relation this backend may read; `(blkno, offset)` names a
/// live item on a Brindle page.
unsafe fn with_item<R, E>(
    index: pg_sys::Relation,
    blkno: pg_sys::BlockNumber,
    offset: u16,
    expected_page_kind: u16,
    f: impl FnOnce(&[u8]) -> Result<R, E>,
) -> Result<R, E>
where
    E: From<PageError>,
{
    let buf = LockedBuffer::read(
        index,
        pg_sys::ForkNumber::MAIN_FORKNUM,
        blkno,
        pg_sys::BUFFER_LOCK_SHARE as i32,
    );
    let page = buf.page();
    read_special(page).check(expected_page_kind)?;
    if offset == 0 || offset > pg_sys::PageGetMaxOffsetNumber(page) {
        return Err(PageError::Corrupt("item offset out of range").into());
    }
    let item_id = pg_sys::PageGetItemId(page, offset);
    let len = (*item_id).lp_len() as usize;
    let item = pg_sys::PageGetItem(page, item_id).cast::<u8>();
    let bytes = core::slice::from_raw_parts(item, len);
    f(bytes)
}

// ---- allocation (docs/STORAGE.md §7.4) -----------------------------------

/// Append `item` to the insert page for its kind, extending the fork when it no
/// longer fits, and return the item's `(block, offset)` address.
///
/// `insert_page` is the metapage's hint for where to try first; it is updated to
/// the page actually written. The comparison uses `MAXALIGN(item.len())`, the
/// size `PageAddItemExtended` will actually consume.
///
/// # Safety
/// `index` is an open, writable relation; the caller holds the writer lock; the
/// item already fits one page (checked by build/insert before calling).
unsafe fn add_item(
    index: pg_sys::Relation,
    insert_page: &mut pg_sys::BlockNumber,
    page_kind: u16,
    item: &[u8],
) -> TidPair {
    let forknum = pg_sys::ForkNumber::MAIN_FORKNUM;
    let needed = page::maxalign(item.len());

    // Try the current insert page first, then a freshly extended one. The
    // allocator never scans: an item that does not fit the insert page extends.
    let have_insert = *insert_page != page::INVALID_BLOCK;
    if have_insert {
        let buf = LockedBuffer::read(
            index,
            forknum,
            *insert_page,
            pg_sys::BUFFER_LOCK_EXCLUSIVE as i32,
        );
        let page = buf.page();
        if !pg_sys::PageIsNew(page) && pg_sys::PageGetFreeSpace(page) >= needed {
            let offset = place_item(page, item);
            buf.mark_dirty();
            return (buf.block_number(), offset);
        }
    }

    // Extend: a new page becomes the insert page.
    let buf = LockedBuffer::extend(index, forknum);
    let page = buf.page();
    init_page(page, page_kind);
    let offset = place_item(page, item);
    buf.mark_dirty();
    let blkno = buf.block_number();
    *insert_page = blkno;
    (blkno, offset)
}

/// `PageAddItemExtended` at the end of `page`, erroring loudly if it fails — a
/// failure means the caller mis-sized the item, which is a bug, not a runtime
/// condition.
///
/// # Safety
/// `page` is an initialized data page, exclusively locked, with room for `item`.
unsafe fn place_item(page: pg_sys::Page, item: &[u8]) -> u16 {
    let offset = pg_sys::PageAddItemExtended(
        page,
        item.as_ptr() as pg_sys::Item,
        item.len(),
        pg_sys::InvalidOffsetNumber,
        0,
    );
    if offset == pg_sys::InvalidOffsetNumber {
        pgrx::error!("brindle: PageAddItem failed for a {}-byte item", item.len());
    }
    offset
}

// ---- errors --------------------------------------------------------------

/// What a paged store operation can fail with: a page-decode problem, or an
/// error the generic algorithm raised (it checks dimensions and emptiness on
/// its own account). The `From` impls thread all of them through one `Error`
/// type, which `GraphStore` requires to be `From<HnswError>`.
#[derive(Debug)]
pub(crate) enum StoreError {
    Page(PageError),
    Hnsw(HnswError),
}

impl From<PageError> for StoreError {
    fn from(e: PageError) -> Self {
        StoreError::Page(e)
    }
}
impl From<HnswError> for StoreError {
    fn from(e: HnswError) -> Self {
        StoreError::Hnsw(e)
    }
}
impl From<DistanceError> for StoreError {
    fn from(e: DistanceError) -> Self {
        StoreError::Hnsw(HnswError::from(e))
    }
}
impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StoreError::Page(e) => write!(f, "{e}"),
            StoreError::Hnsw(e) => write!(f, "{e}"),
        }
    }
}
impl std::error::Error for StoreError {}

// ---- paged read store (docs/STORAGE.md §6.2) -----------------------------

/// A read-only view of a paged index for one scan: the relation plus a snapshot
/// of the metapage taken when the scan opens (entry point and parameters).
/// Search runs over this through `GraphStore`; nothing is cached across scans.
pub(crate) struct PagedStore {
    index: pg_sys::Relation,
    meta: Meta,
}

impl PagedStore {
    /// Open the index for reading, snapshotting its metapage once.
    ///
    /// # Safety
    /// `index` is an open relation this backend may read.
    pub(crate) unsafe fn open(index: pg_sys::Relation) -> Result<Self, PageError> {
        let meta = read_meta(index)?;
        Ok(Self { index, meta })
    }
}

impl GraphStore for PagedStore {
    type Error = StoreError;

    fn params(&self) -> GraphParams {
        GraphParams::derive(
            self.meta.metric,
            self.meta.m as usize,
            self.meta.ef_construction as usize,
            self.meta.gamma,
            self.meta.dim as usize,
        )
    }

    fn entry(&self) -> Option<(NodeRef, usize)> {
        if self.meta.is_empty() {
            None
        } else {
            Some((
                page::pack_node(self.meta.entry_block, self.meta.entry_offset),
                self.meta.entry_level as usize,
            ))
        }
    }

    fn is_deleted(&self, node: NodeRef) -> Result<bool, StoreError> {
        let (blk, off) = page::unpack_node(node);
        unsafe {
            with_item(self.index, blk, off, page::PAGE_KIND_ELEMENT, |b| {
                Ok(page::ElementRef::new(b)?.is_deleted())
            })
        }
    }

    fn neighbors(&self, node: NodeRef, layer: usize, out: &mut Vec<NodeRef>) -> Result<(), StoreError> {
        let (blk, off) = page::unpack_node(node);
        // Read the chunk address under the element's lock and release it, then
        // read the chunk under its own lock — one content lock at a time (§8).
        let chunk = unsafe {
            with_item(self.index, blk, off, page::PAGE_KIND_ELEMENT, |b| {
                let e = page::ElementRef::new(b)?;
                if layer > e.level() {
                    Ok::<_, StoreError>(None)
                } else {
                    Ok(Some(e.neighbor_ptr(layer)))
                }
            })?
        };
        out.clear();
        let Some((cblk, coff)) = chunk else {
            return Ok(());
        };
        unsafe {
            with_item(self.index, cblk, coff, page::PAGE_KIND_NEIGHBOR, |b| {
                page::NeighborChunkRef::new(b)?.read_into(out);
                Ok::<(), StoreError>(())
            })
        }
    }

    fn distance(&self, query: &[f32], node: NodeRef) -> Result<f32, StoreError> {
        let (blk, off) = page::unpack_node(node);
        let metric = self.meta.metric;
        unsafe {
            with_item(self.index, blk, off, page::PAGE_KIND_ELEMENT, |b| {
                let e = page::ElementRef::new(b)?;
                let vb = e.vector_bytes();
                // The vector is 8-byte aligned within the item and the page is
                // aligned, so reading it as `&[f32]` in place is sound and copy-free.
                let v = core::slice::from_raw_parts(vb.as_ptr().cast::<f32>(), e.dim());
                Ok(metric.distance(query, v)?)
            })
        }
    }

    fn load_vector(&self, node: NodeRef, out: &mut Vec<f32>) -> Result<(), StoreError> {
        let (blk, off) = page::unpack_node(node);
        unsafe {
            with_item(self.index, blk, off, page::PAGE_KIND_ELEMENT, |b| {
                page::ElementRef::new(b)?.read_vector(out);
                Ok::<(), StoreError>(())
            })
        }
    }

    fn attrs(&self, node: NodeRef, out: &mut Vec<AttrValue>) -> Result<(), StoreError> {
        let (blk, off) = page::unpack_node(node);
        unsafe {
            with_item(self.index, blk, off, page::PAGE_KIND_ELEMENT, |b| {
                page::ElementRef::new(b)?.read_attrs(out);
                Ok::<(), StoreError>(())
            })
        }
    }
}
