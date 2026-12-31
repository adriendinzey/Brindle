//! Buffer-manager-backed storage for the durable HNSW index (docs/STORAGE.md
//! §3, §6–§9).
//!
//! This is the layer that puts the pure byte codecs in [`super::page`] onto real
//! Postgres pages: it pins and locks buffers, allocates element/neighbor items
//! with `PageAddItemExtended`, reads them back through the buffer cache, and
//! manages the metapage at block 0. The graph search and insert run over it
//! through the pure-core `GraphStore`/`GraphStoreMut` traits, so the algorithm
//! itself lives in `brindle_core::hnsw`, not here.
//!
//! WAL (docs/STORAGE.md §9): a build writes its pages directly and logs the
//! whole fork with `log_newpage_range` once it is complete, because the
//! relfilenode is not visible to anyone until the build commits. Every later
//! change — an insert's items and edges, a tombstone, a metapage update — goes
//! through generic WAL, one record per page change, in the order invariant I5
//! requires, so every prefix of an insert that a crash can leave behind is a
//! valid index.
//!
//! Lock discipline (docs/STORAGE.md §8): every path holds at most one buffer
//! content lock at a time, and `LockedBuffer` releases both the lock and the
//! pin on drop — including on an error unwind — so no path leaks either.
//! Writers (insert, vacuum) are serialized by a heavyweight lock on
//! `WRITER_LOCK_BLOCK`; readers take none.

use core::cell::RefCell;
use core::ffi::c_char;

use pgrx::pg_sys;

// Distances read a vector straight out of the page as `&[f32]`, and the format
// stores it little-endian (docs/STORAGE.md §3.3), so the two agree only on a
// little-endian target.
#[cfg(target_endian = "big")]
compile_error!("brindle's page format reads vectors in place and needs a little-endian target");

use brindle_core::distance::DistanceError;
use brindle_core::filter::{AttrValue, Predicate};
use brindle_core::hnsw::{
    GraphParams, GraphStore, GraphStoreMut, Hnsw, HnswError, NodeMap, NodeRef,
};
use brindle_core::vector::Metric;

use super::attrs;
use super::options;
use super::page::{
    self, ElementRef, Meta, NeighborChunkRef, PageError, PageLayout, Special, TidPair,
    UnrankableRef, UnrankableRow,
};

/// The metapage is block 0 of the main fork.
pub(crate) const META_BLOCK: pg_sys::BlockNumber = 0;

/// The block whose heavyweight page lock serializes writers (docs/STORAGE.md
/// §8.3). A page lock, not a buffer content lock: it is held for a whole insert
/// or vacuum pass, across many page reads and writes, and readers never take it.
pub(crate) const WRITER_LOCK_BLOCK: pg_sys::BlockNumber = 0;

const MAIN: pg_sys::ForkNumber::Type = pg_sys::ForkNumber::MAIN_FORKNUM;

// ---- buffers -------------------------------------------------------------

/// A pinned, content-locked buffer. Drop releases the lock and the pin together,
/// so an early return or an error unwinding through the frame cannot leak
/// either — the property the no-leak acceptance criterion rests on.
pub(crate) struct LockedBuffer {
    buffer: pg_sys::Buffer,
}

impl LockedBuffer {
    /// Pin `blkno` in `forknum` and take `mode` (`BUFFER_LOCK_SHARE` /
    /// `BUFFER_LOCK_EXCLUSIVE`) on it.
    ///
    /// Block numbers here often come off a page — a neighbor slot, an element's
    /// chunk pointer — so one that is `InvalidBlockNumber` is refused rather than
    /// passed on: the buffer manager reads it as `P_NEW` and would extend the
    /// relation, from a reader that holds no writer lock. A block past the end
    /// of the fork needs no check here; reading it raises an error naming it.
    ///
    /// # Safety
    /// `index` is an open relation this backend may access.
    unsafe fn read(
        index: pg_sys::Relation,
        forknum: pg_sys::ForkNumber::Type,
        blkno: pg_sys::BlockNumber,
        mode: u32,
    ) -> Result<Self, PageError> {
        Self::read_with(index, forknum, blkno, mode, core::ptr::null_mut())
    }

    /// [`LockedBuffer::read`] through a buffer access strategy, as VACUUM asks
    /// for, so that one pass over a large index does not evict everything else
    /// from shared buffers.
    ///
    /// # Safety
    /// As [`LockedBuffer::read`]; `strategy` is null or a live strategy.
    unsafe fn read_with(
        index: pg_sys::Relation,
        forknum: pg_sys::ForkNumber::Type,
        blkno: pg_sys::BlockNumber,
        mode: u32,
        strategy: pg_sys::BufferAccessStrategy,
    ) -> Result<Self, PageError> {
        if blkno == pg_sys::InvalidBlockNumber {
            return Err(PageError::Corrupt("pointer names an invalid block"));
        }
        Ok(Self::pin_and_lock(index, forknum, blkno, mode, strategy))
    }

    /// Extend `forknum` by one page and take an exclusive lock on it.
    ///
    /// The `P_NEW` path does not take the relation extension lock (it is a
    /// backwards-compatibility path in `bufmgr.c`); what keeps two backends from
    /// extending at once here is that every caller is either a build — which
    /// holds the new relfilenode exclusively — or holds [`WRITER_LOCK_BLOCK`]
    /// (docs/STORAGE.md §7.4).
    ///
    /// # Safety
    /// As [`LockedBuffer::read`], and the caller excludes other extenders.
    unsafe fn extend(index: pg_sys::Relation, forknum: pg_sys::ForkNumber::Type) -> Self {
        Self::pin_and_lock(
            index,
            forknum,
            pg_sys::InvalidBlockNumber, // P_NEW: append a fresh, zeroed block
            pg_sys::BUFFER_LOCK_EXCLUSIVE,
            core::ptr::null_mut(),
        )
    }

    /// # Safety
    /// As [`LockedBuffer::read_with`]; `InvalidBlockNumber` extends the fork.
    unsafe fn pin_and_lock(
        index: pg_sys::Relation,
        forknum: pg_sys::ForkNumber::Type,
        blkno: pg_sys::BlockNumber,
        mode: u32,
        strategy: pg_sys::BufferAccessStrategy,
    ) -> Self {
        let buffer = pg_sys::ReadBufferExtended(
            index,
            forknum,
            blkno,
            pg_sys::ReadBufferMode::RBM_NORMAL,
            strategy,
        );
        pg_sys::LockBuffer(buffer, mode as i32);
        // Constructed only once the lock is held: dropping it unlocks, and
        // unlocking a lock that was never taken is itself an error. Should the
        // lock call raise, transaction abort releases the bare pin.
        Self { buffer }
    }

    /// The buffer's page.
    ///
    /// # Safety
    /// The pointer is valid only while `self` lives, and writable only under an
    /// exclusive lock — and then only through [`edit_page`] or by a build.
    #[inline]
    unsafe fn page(&self) -> pg_sys::Page {
        pg_sys::BufferGetPage(self.buffer)
    }

    #[inline]
    fn block_number(&self) -> pg_sys::BlockNumber {
        // SAFETY: the buffer is pinned for as long as `self` lives.
        unsafe { pg_sys::BufferGetBlockNumber(self.buffer) }
    }

    /// # Safety
    /// `self` is exclusively locked, and its page was changed in a way that is
    /// WAL-logged separately — a build, which logs the whole fork at the end.
    #[inline]
    unsafe fn mark_dirty(&self) {
        pg_sys::MarkBufferDirty(self.buffer);
    }
}

impl Drop for LockedBuffer {
    fn drop(&mut self) {
        // SAFETY: `self.buffer` is pinned and content-locked by this value and by
        // nothing else; this releases both exactly once.
        unsafe { pg_sys::UnlockReleaseBuffer(self.buffer) }
    }
}

/// Apply `f` to `buf`'s page through generic WAL: `f` edits the copy generic
/// WAL hands out, and the change is applied and logged together when `f`
/// succeeds; when `f` fails nothing at all is applied. For an unlogged relation
/// generic WAL still applies and dirties the page, just without a record
/// (docs/STORAGE.md §9.4).
///
/// `fresh` says `f` initializes the page: it must then be logged as a full
/// image, because generic WAL logs the delta from the page as it was at
/// registration and a page `PageInit`ed before that would replay onto a zeroed
/// block (docs/STORAGE.md §9.2).
///
/// A build does not come through here: it writes pages directly and logs the
/// whole fork once at the end ([`build`]).
///
/// # Safety
/// `buf` is exclusively locked, and belongs to `index`.
unsafe fn edit_page<R, E>(
    index: pg_sys::Relation,
    buf: &LockedBuffer,
    fresh: bool,
    f: impl FnOnce(pg_sys::Page) -> Result<R, E>,
) -> Result<R, E> {
    let state = pg_sys::GenericXLogStart(index);
    let flags = if fresh {
        pg_sys::GENERIC_XLOG_FULL_IMAGE as i32
    } else {
        0
    };
    let page = pg_sys::GenericXLogRegisterBuffer(state, buf.buffer, flags);
    match f(page) {
        Ok(r) => {
            // Copies the edited image into the buffer, dirties it and writes the
            // record, all inside one critical section.
            pg_sys::GenericXLogFinish(state);
            Ok(r)
        }
        Err(e) => {
            pg_sys::GenericXLogAbort(state);
            Err(e)
        }
    }
}

/// WAL-log every page of `forknum` as a full page image, so a build survives a
/// crash and reaches replicas. The init fork of an unlogged index is always
/// logged (it seeds the main fork after recovery); the main fork only when the
/// relation needs WAL at all — which, under `wal_level = minimal`, an index
/// created in this transaction does not: it is synced at commit instead.
///
/// # Safety
/// `index` is an open index relation this backend may read.
unsafe fn log_fork_pages(index: pg_sys::Relation, forknum: pg_sys::ForkNumber::Type) {
    if forknum == pg_sys::ForkNumber::INIT_FORKNUM || relation_needs_wal(index) {
        pg_sys::log_newpage_range(
            index,
            forknum,
            0,
            pg_sys::RelationGetNumberOfBlocksInFork(index, forknum),
            true,
        );
    }
}

/// `RelationNeedsWAL`, a macro in `utils/rel.h` and so not in the bindings: a
/// permanent relation needs WAL unless `wal_level = minimal` and its storage
/// was created in the current transaction.
///
/// # Safety
/// `index` is an open relation.
unsafe fn relation_needs_wal(index: pg_sys::Relation) -> bool {
    let rel = &*index;
    if (*rel.rd_rel).relpersistence != pg_sys::RELPERSISTENCE_PERMANENT as c_char {
        return false;
    }
    if pg_sys::wal_level >= pg_sys::WalLevel::WAL_LEVEL_REPLICA as i32 {
        return true;
    }
    #[cfg(feature = "pg15")]
    let first_storage_subid = rel.rd_firstRelfilenodeSubid;
    #[cfg(not(feature = "pg15"))]
    let first_storage_subid = rel.rd_firstRelfilelocatorSubid;
    rel.rd_createSubid == pg_sys::InvalidSubTransactionId
        && first_storage_subid == pg_sys::InvalidSubTransactionId
}

// ---- pages and items -----------------------------------------------------

/// Initialize `page` as a Brindle page of `special_kind`: reserve the 8-byte
/// special space and stamp it.
///
/// # Safety
/// `page` points at a `BLCKSZ` page image this backend may write.
unsafe fn init_page(page: pg_sys::Page, special_kind: u16) {
    pg_sys::PageInit(page, pg_sys::BLCKSZ as usize, page::SPECIAL_SIZE);
    let special = pg_sys::PageGetSpecialPointer(page).cast::<u8>();
    let bytes = Special::new(special_kind).encode();
    core::ptr::copy_nonoverlapping(bytes.as_ptr(), special, page::SPECIAL_SIZE);
}

#[inline]
unsafe fn page_header<'a>(page: pg_sys::Page) -> &'a pg_sys::PageHeaderData {
    &*page.cast::<pg_sys::PageHeaderData>()
}

/// Read a page's special space. Only meaningful on an initialized page — test
/// `PageIsNew` first (docs/STORAGE.md §3.1).
///
/// The special space's size is checked before it is read: a page initialized
/// with none — a data page of an older on-disk format — puts its special
/// pointer at the very end of the page, and reading eight bytes there would run
/// into whatever follows the buffer.
///
/// # Safety
/// `page` points at an initialized `BLCKSZ` page this backend holds locked.
unsafe fn read_special(page: pg_sys::Page) -> Result<Special, PageError> {
    if usize::from(page_header(page).pd_special) != pg_sys::BLCKSZ as usize - page::SPECIAL_SIZE {
        return Err(PageError::Corrupt("page has no brindle special space"));
    }
    let src = pg_sys::PageGetSpecialPointer(page).cast::<u8>();
    let mut bytes = [0u8; page::SPECIAL_SIZE];
    core::ptr::copy_nonoverlapping(src, bytes.as_mut_ptr(), page::SPECIAL_SIZE);
    Ok(Special::decode(&bytes))
}

/// Where the item at `offset` lies on `page`, as `(start, len)` in bytes from
/// the page's start: a line pointer in use, `MAXALIGN`ed, and wholly between
/// `pd_upper` and the special space. `PageGetItem` trusts the line pointer, and
/// the buffer manager's checks on read cover the page header but not line
/// pointers, so a damaged one is caught here rather than handing out bytes from
/// beyond the page. The alignment is what lets a vector be read in place.
///
/// # Safety
/// `page` is an initialized page this backend holds locked.
unsafe fn item_span(page: pg_sys::Page, offset: u16) -> Result<(usize, usize), PageError> {
    if offset == 0 || offset > pg_sys::PageGetMaxOffsetNumber(page) {
        return Err(PageError::Corrupt("item offset out of range"));
    }
    let item_id = &*pg_sys::PageGetItemId(page, offset);
    if item_id.lp_flags() != pg_sys::LP_NORMAL {
        return Err(PageError::Corrupt("item pointer is not in use"));
    }
    let (start, len) = (item_id.lp_off() as usize, item_id.lp_len() as usize);
    let header = page_header(page);
    if start < usize::from(header.pd_upper)
        || start + len > usize::from(header.pd_special)
        || page::maxalign(start) != start
    {
        return Err(PageError::Corrupt("item lies outside its page"));
    }
    Ok((start, len))
}

/// The bytes of the item at `offset`, read-only. The slice borrows the page, so
/// the caller keeps it locked — a share lock is enough — for `'a`.
///
/// # Safety
/// `page` is an initialized page this backend holds locked for `'a`.
unsafe fn item_bytes<'a>(page: pg_sys::Page, offset: u16) -> Result<&'a [u8], PageError> {
    let (start, len) = item_span(page, offset)?;
    Ok(core::slice::from_raw_parts(
        page.cast::<u8>().add(start),
        len,
    ))
}

/// The bytes of the item at `offset`, writable. Only for the page copy generic
/// WAL hands out inside [`edit_page`]: writing a shared buffer directly would
/// change it without a WAL record.
///
/// # Safety
/// `page` is a page image from `GenericXLogRegisterBuffer`, valid for `'a`.
unsafe fn item_bytes_mut<'a>(page: pg_sys::Page, offset: u16) -> Result<&'a mut [u8], PageError> {
    let (start, len) = item_span(page, offset)?;
    Ok(core::slice::from_raw_parts_mut(
        page.cast::<u8>().add(start),
        len,
    ))
}

/// Run `f` over the raw bytes of the item at `(blkno, offset)`, holding the page
/// share-locked for the duration and releasing it after. The page's kind is
/// validated against `expected_page_kind` first (docs/STORAGE.md I2, I4).
///
/// The closure form keeps the buffer pinned exactly as long as the bytes are
/// borrowed and no longer — the pin never escapes into generic core code.
///
/// # Safety
/// `index` is an open relation this backend may read.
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
    // No check against the fork's length: that is a system call, and this is
    // the distance loop. A block past the end fails in the buffer manager with
    // an error naming it, and `InvalidBlockNumber` — which the buffer manager
    // would read as "extend" — is refused by `LockedBuffer::read`.
    if blkno == META_BLOCK {
        return Err(PageError::Corrupt("node address names the metapage").into());
    }
    let buf = LockedBuffer::read(index, MAIN, blkno, pg_sys::BUFFER_LOCK_SHARE)?;
    let page = buf.page();
    if pg_sys::PageIsNew(page) {
        // A pointer into a page that was never initialized: nothing written
        // through the documented order can produce one (I3).
        return Err(PageError::Corrupt("item on an uninitialized page").into());
    }
    read_special(page)?.check(expected_page_kind)?;
    f(item_bytes(page, offset)?)
}

/// `PageAddItemExtended` at the end of `page`, returning the new item's offset.
///
/// # Safety
/// `page` is an initialized data page image this backend may write, with room
/// for `item` (checked by the caller).
unsafe fn place_item(page: pg_sys::Page, item: &[u8]) -> Result<u16, PageError> {
    let offset = pg_sys::PageAddItemExtended(
        page,
        item.as_ptr() as pg_sys::Item,
        item.len(),
        pg_sys::InvalidOffsetNumber,
        0,
    );
    if offset == pg_sys::InvalidOffsetNumber {
        // The caller sized the item against this page's free space, so this is
        // a bookkeeping bug, not a runtime condition.
        return Err(PageError::Corrupt("PageAddItem refused an item that fit"));
    }
    Ok(offset)
}

/// Append `item` to the insert page for its kind, extending the fork when it no
/// longer fits, and return the item's `(block, offset)` address
/// (docs/STORAGE.md §7.4).
///
/// `insert_page` is the metapage's hint for where to try first; it is updated to
/// the page actually written. The comparison uses `MAXALIGN(item.len())`, the
/// size `PageAddItemExtended` will actually consume. A hinted page that is
/// still uninitialized — left by an extension whose record never landed — is
/// initialized and used.
///
/// # Safety
/// `index` is an open, writable relation; the caller holds the writer lock; the
/// item already fits one page (I7, checked before calling).
unsafe fn add_item(
    index: pg_sys::Relation,
    insert_page: &mut pg_sys::BlockNumber,
    page_kind: u16,
    item: &[u8],
) -> Result<TidPair, PageError> {
    let needed = page::maxalign(item.len());

    if *insert_page != page::INVALID_BLOCK
        && *insert_page != META_BLOCK
        && *insert_page < pg_sys::RelationGetNumberOfBlocksInFork(index, MAIN)
    {
        let buf = LockedBuffer::read(index, MAIN, *insert_page, pg_sys::BUFFER_LOCK_EXCLUSIVE)?;
        let page = buf.page();
        if pg_sys::PageIsNew(page) {
            let offset = edit_page(index, &buf, true, |p| {
                init_page(p, page_kind);
                place_item(p, item)
            })?;
            return Ok((buf.block_number(), offset));
        }
        let special = read_special(page)?;
        if special.page_id == page::PAGE_ID
            && special.kind == page_kind
            && pg_sys::PageGetFreeSpace(page) >= needed
        {
            let offset = edit_page(index, &buf, false, |p| place_item(p, item))?;
            return Ok((buf.block_number(), offset));
        }
        // A stale hint (wrong kind, or full): fall through and extend. Hints
        // cost a wasted page at worst, never correctness.
    }

    let buf = LockedBuffer::extend(index, MAIN);
    let offset = edit_page(index, &buf, true, |p| {
        init_page(p, page_kind);
        place_item(p, item)
    })?;
    let blkno = buf.block_number();
    *insert_page = blkno;
    Ok((blkno, offset))
}

// ---- metapage (block 0) --------------------------------------------------

/// Write `meta` into a page image as the metapage. The struct lives in the
/// page's content area (`PageGetContents`), not as a line-pointer item, so
/// `magic`/`version` sit at the fixed page offsets the format check relies on
/// (docs/STORAGE.md §3.2).
///
/// # Safety
/// `page` is a `BLCKSZ` page image this backend may write.
unsafe fn write_meta_page(page: pg_sys::Page, meta: &Meta) {
    init_page(page, page::PAGE_KIND_META);
    let contents = pg_sys::PageGetContents(page).cast::<u8>();
    let bytes = meta.encode();
    core::ptr::copy_nonoverlapping(bytes.as_ptr(), contents, page::META_SIZE);
    // `pd_lower` covers the struct, as pgvector and the interim format do, so
    // the page's free space does not include it.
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
    if pg_sys::RelationGetNumberOfBlocksInFork(index, MAIN) == 0 {
        return Err(PageError::Corrupt("index has no metapage"));
    }
    let buf = LockedBuffer::read(index, MAIN, META_BLOCK, pg_sys::BUFFER_LOCK_SHARE)?;
    let page = buf.page();
    if pg_sys::PageIsNew(page) {
        return Err(PageError::Corrupt("metapage is uninitialized"));
    }
    let contents = pg_sys::PageGetContents(page).cast::<u8>();
    let mut bytes = [0u8; page::META_SIZE];
    core::ptr::copy_nonoverlapping(contents, bytes.as_mut_ptr(), page::META_SIZE);
    // `Meta::decode` checks magic then version before anything reads the special
    // space, so decode first; only then validate the page kind.
    let meta = Meta::decode(&bytes)?;
    read_special(page)?.check(page::PAGE_KIND_META)?;
    Ok(meta)
}

/// Overwrite the metapage in place, WAL-logged. Used last in an insert, after
/// everything it names is durable (I5), and at the end of a vacuum pass.
///
/// # Safety
/// `index` is an open, writable relation and the caller holds the writer lock.
unsafe fn update_meta(index: pg_sys::Relation, meta: &Meta) -> Result<(), PageError> {
    let buf = LockedBuffer::read(index, MAIN, META_BLOCK, pg_sys::BUFFER_LOCK_EXCLUSIVE)?;
    edit_page(index, &buf, false, |p| {
        let contents = pg_sys::PageGetContents(p).cast::<u8>();
        let bytes = meta.encode();
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), contents, page::META_SIZE);
        Ok(())
    })
}

// ---- errors --------------------------------------------------------------

/// What a paged store operation can fail with: a page-decode problem, a vector
/// too large for a page, or an error the generic algorithm raised (it checks
/// dimensions and emptiness on its own account). The `From` impls thread all of
/// them through one type, which `GraphStore` requires to be `From<HnswError>`.
#[derive(Debug)]
pub(crate) enum StoreError {
    Page(PageError),
    Hnsw(HnswError),
    /// A node's element tuple would not fit one page (docs/STORAGE.md §5, I7).
    TooLarge {
        dim: usize,
    },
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
            StoreError::TooLarge { dim } => write!(
                f,
                "a {dim}-dimension vector is too large to index: at most {} dimensions fit an \
                 index page, fewer with attribute columns",
                page::MAX_INDEXABLE_DIM
            ),
        }
    }
}
impl std::error::Error for StoreError {}

// ---- build (docs/STORAGE.md §7.1) ----------------------------------------

/// Reject a vector that cannot be indexed with `attr_count` attributes, before
/// any work is spent on it. It must fit a page at [`page::LEVEL_HEADROOM`], so
/// whether a row can be indexed does not depend on the level it draws.
pub(crate) fn check_indexable(dim: usize, attr_count: usize) -> Result<(), StoreError> {
    if page::indexable(dim, attr_count) {
        Ok(())
    } else {
        Err(StoreError::TooLarge { dim })
    }
}

/// Appends items to consecutive freshly extended pages in exactly the places the
/// layout pass predicted, erroring on any disagreement rather than writing a
/// pointer that names the wrong item. Holds one page locked at a time.
struct SequentialWriter {
    index: pg_sys::Relation,
    forknum: pg_sys::ForkNumber::Type,
    current: Option<LockedBuffer>,
}

impl SequentialWriter {
    /// # Safety
    /// `addr` continues the layout this writer is following; `index` is the
    /// relation being built, held exclusively.
    unsafe fn put(&mut self, addr: TidPair, page_kind: u16, item: &[u8]) -> Result<(), PageError> {
        let on_page = matches!(&self.current, Some(b) if b.block_number() == addr.0);
        if !on_page {
            // Releases the finished page before extending — one lock at a time.
            self.current = None;
            let buf = LockedBuffer::extend(self.index, self.forknum);
            if buf.block_number() != addr.0 {
                return Err(PageError::Corrupt(
                    "build layout disagrees with the relation",
                ));
            }
            init_page(buf.page(), page_kind);
            // Dirtied once here; every later item on the page is added under the
            // same exclusive lock, before it can be written out.
            buf.mark_dirty();
            self.current = Some(buf);
        }
        let Some(buf) = self.current.as_ref() else {
            return Err(PageError::Corrupt("build writer has no page"));
        };
        if place_item(buf.page(), item)? != addr.1 {
            return Err(PageError::Corrupt(
                "build layout disagrees with PageAddItem",
            ));
        }
        Ok(())
    }
}

/// Lay a graph built in memory out onto pages: elements, then the rows with no
/// vector, then neighbor chunks, then log the fork.
///
/// Every address is computed before anything is written (the layout pass),
/// because an element names its neighbor chunks and a chunk names elements, so
/// neither can be written first with real pointers otherwise. Nodes are laid
/// out in id order, so a node's address order is its insertion order.
///
/// `width` is how many components the table's vectors have, or 0 if there were
/// none. The graph knows its own, but it may be empty when the table is not.
///
/// # Safety
/// `index` is a freshly created relation held exclusively, whose `forknum` fork
/// is empty.
pub(crate) unsafe fn build(
    index: pg_sys::Relation,
    forknum: pg_sys::ForkNumber::Type,
    hnsw: &Hnsw,
    tids: &[TidPair],
    unrankable: &[UnrankableRow],
    width: usize,
) -> Result<(), StoreError> {
    if pg_sys::RelationGetNumberOfBlocksInFork(index, forknum) != 0 {
        return Err(PageError::Corrupt("refusing to build over a non-empty fork").into());
    }
    let n = hnsw.len();
    if tids.len() != n {
        return Err(PageError::Corrupt("every node needs exactly one heap pointer").into());
    }
    let params = GraphStore::params(hnsw);
    check_width(hnsw.dim(), width)?;
    let dim = width;

    // Size checks, all before the first page is touched (I7).
    for id in 0..n {
        if !page::element_fits(hnsw.levels(id) - 1, hnsw.attrs(id).len(), dim) {
            return Err(StoreError::TooLarge { dim });
        }
    }
    if !page::neighbor_chunk_fits(params.degree_cap(0), 0) {
        return Err(PageError::Corrupt("neighbor list does not fit a page").into());
    }
    // Attribute values go beside each neighbor's address unless the index opts
    // out or its lists would be too long with them (§14.3). Counted from
    // the catalog rather than the rows, so an empty index gets the layout its
    // first insert will need.
    let attr_count = attrs::count(index);
    let inline = options::inline_attributes(index)
        && page::neighbor_chunks_share_a_page(params.degree_cap(0), attr_count);
    let inline_attrs = if inline { attr_count } else { 0 };
    for (_, attrs) in unrankable {
        if page::maxalign(page::unrankable_len(attrs.len())) > page::max_item_len() {
            return Err(PageError::Corrupt("attribute row does not fit a page").into());
        }
    }

    // Layout pass: addresses only.
    let mut elements = PageLayout::new(META_BLOCK + 1);
    let elem_addr: Vec<TidPair> = (0..n)
        .map(|id| {
            elements.place(page::element_len(
                hnsw.levels(id) - 1,
                hnsw.attrs(id).len(),
                dim,
            ))
        })
        .collect();
    let unrankable_addr: Vec<TidPair> = unrankable
        .iter()
        .map(|(_, attrs)| elements.place(page::unrankable_len(attrs.len())))
        .collect();
    let mut chunks = PageLayout::new(elements.end_block());
    // Node `id`'s chunk for `layer` is `chunk_addr[chunk_base[id] + layer]`.
    let mut chunk_base = Vec::with_capacity(n + 1);
    let mut chunk_addr = Vec::with_capacity(n);
    for id in 0..n {
        chunk_base.push(chunk_addr.len());
        for layer in 0..hnsw.levels(id) {
            chunk_addr.push(chunks.place(page::neighbor_chunk_len(
                params.degree_cap(layer),
                inline_attrs,
            )));
        }
    }
    chunk_base.push(chunk_addr.len());

    let (entry_block, entry_offset, entry_level) = match GraphStore::entry(hnsw) {
        Some((node, level)) => {
            let (b, o) = elem_addr[node as usize];
            (b, o, level as u16)
        }
        None => (page::INVALID_BLOCK, 0, 0),
    };
    let meta = Meta {
        metric: hnsw.metric(),
        flags: 0,
        inline_attrs: inline_attrs as u16,
        dim: dim as u32,
        m: hnsw.m() as u32,
        ef_construction: hnsw.ef_construction() as u32,
        gamma: hnsw.gamma(),
        entry_block,
        entry_offset,
        entry_level,
        element_insert_page: elements.last_block().unwrap_or(page::INVALID_BLOCK),
        neighbor_insert_page: chunks.last_block().unwrap_or(page::INVALID_BLOCK),
        free_head: page::INVALID_BLOCK,
        node_count: n as u64,
        deleted_count: hnsw.deleted_count() as u64,
        seed: hnsw.seed(),
        rng_state: hnsw.rng_state(),
    };

    // Write pass. The metapage goes first only to claim block 0; it is final
    // already, and nobody can read any of this until the build commits.
    {
        let buf = LockedBuffer::extend(index, forknum);
        if buf.block_number() != META_BLOCK {
            return Err(PageError::Corrupt("metapage is not block 0").into());
        }
        write_meta_page(buf.page(), &meta);
        buf.mark_dirty();
    }

    let mut writer = SequentialWriter {
        index,
        forknum,
        current: None,
    };
    let mut item = Vec::new();
    let mut ptrs = Vec::new();
    let mut rows: Vec<AttrValue> = Vec::new();
    for id in 0..n {
        ptrs.clear();
        ptrs.extend_from_slice(&chunk_addr[chunk_base[id]..chunk_base[id + 1]]);
        item.clear();
        page::write_element(
            &mut item,
            GraphStore::is_deleted(hnsw, id as NodeRef)?,
            hnsw.levels(id) - 1,
            tids[id],
            &ptrs,
            hnsw.attrs(id),
            hnsw.vector(id),
        );
        writer.put(elem_addr[id], page::PAGE_KIND_ELEMENT, &item)?;
    }
    for ((tid, attrs), &addr) in unrankable.iter().zip(&unrankable_addr) {
        item.clear();
        page::write_unrankable(&mut item, *tid, attrs);
        writer.put(addr, page::PAGE_KIND_ELEMENT, &item)?;
    }
    for id in 0..n {
        for layer in 0..hnsw.levels(id) {
            ptrs.clear();
            ptrs.extend(
                hnsw.neighbors(id, layer)
                    .iter()
                    .map(|&nb| elem_addr[nb as usize]),
            );
            let capacity = params.degree_cap(layer);
            if ptrs.len() > capacity {
                return Err(PageError::Corrupt("neighbor list exceeds its degree cap").into());
            }
            rows.clear();
            if inline_attrs > 0 {
                for &nb in hnsw.neighbors(id, layer) {
                    rows.extend_from_slice(hnsw.attrs(nb as usize));
                }
            }
            item.clear();
            page::write_neighbor_chunk(&mut item, layer, capacity, inline_attrs, &ptrs, &rows);
            writer.put(
                chunk_addr[chunk_base[id] + layer],
                page::PAGE_KIND_NEIGHBOR,
                &item,
            )?;
        }
    }
    drop(writer);

    log_fork_pages(index, forknum);
    Ok(())
}

// ---- the paged graph (docs/STORAGE.md §6.2, §7.2) -------------------------

const ATTR_COUNT_DISAGREES: &str = "element attribute count disagrees with the metapage";

/// Most vector components a [`NodeCache`] holds for each search an insert makes:
/// 16 MiB of `f32`. A search at the default `ef_construction` reads about 1 900
/// nodes, which fits even at [`page::MAX_INDEXABLE_DIM`]; the cap is for a much
/// larger setting. Past it, nodes not already held are read from their pages
/// every time, so an insert that far past the default gives back part of what
/// the cache saves.
const NODE_CACHE_CAP: usize = 4 << 20;

/// The nodes one insert has read, so each comes off its page once.
///
/// Neighbor selection compares candidates with each other, and a full neighbor
/// list is pruned the same way for every back-edge, so an insert asks for the
/// same few vectors many times over: about 16 000 reads of 1 700 distinct nodes
/// at `m = 16`. Each read is a buffer lookup, a pin, a lock and a page check,
/// which cost far more than the distance they were for.
///
/// Only an insert may hold one. It has the writer lock from before its first
/// read until after its last write, so no tombstone it has cached can change
/// under it, and an element's vector and attributes never change at all
/// (docs/STORAGE.md § 8.3, I3).
struct NodeCache {
    nodes: NodeMap<CachedNode>,
    /// Every held vector, end to end, `dim` components each.
    data: Vec<f32>,
    /// Every held attribute row, end to end, when the index keeps attributes in
    /// its neighbor lists: linking a node writes its row beside its address.
    attrs: Vec<AttrValue>,
    /// Most components `data` may hold: [`NODE_CACHE_CAP`] for each search,
    /// outside tests.
    cap: usize,
}

impl NodeCache {
    /// A cache sized for one insert into an index with these parameters.
    ///
    /// The search visits up to `ef_construction` nodes' neighbors, so their
    /// product is about how many nodes it reads: 2 048 at the defaults, where
    /// 1 700 to 1 900 is typical. Under inner product an insert searches a second
    /// time, by L2, unless all the rows it meets are as long as the new one. The
    /// two read about 3 000 nodes. Memory that goes unused is never touched.
    fn for_insert(meta: &Meta, params: &GraphParams, cap: usize) -> Self {
        let searches = match params.metric {
            Metric::InnerProduct => 2,
            Metric::L2 | Metric::Cosine => 1,
        };
        let cap = searches * cap;
        let nodes = searches * params.ef_construction * params.degree_cap(0);
        let nodes = nodes.min(meta.node_count as usize);
        let mut cache = Self {
            nodes: NodeMap::default(),
            data: Vec::new(),
            attrs: Vec::new(),
            cap,
        };
        cache.nodes.reserve(nodes);
        cache
            .data
            .reserve_exact(nodes.saturating_mul(params.dim).min(cap));
        cache
    }

    /// Keep a node, if there is room for its vector. `row` is its attributes, or
    /// nothing in an index that keeps none in its neighbor lists.
    fn insert(
        &mut self,
        node: NodeRef,
        vector: &[f32],
        deleted: bool,
        row: impl Iterator<Item = AttrValue>,
    ) {
        let start = self.data.len();
        let end = start + vector.len();
        if end > self.cap {
            return;
        }
        if end > self.data.capacity() {
            // Grown by hand: `Vec` would double past the cap.
            let grown = (2 * self.data.capacity()).clamp(end, self.cap);
            self.data.reserve_exact(grown - start);
        }
        self.data.extend_from_slice(vector);
        let attrs_start = self.attrs.len();
        self.attrs.extend(row);
        let held = CachedNode {
            start,
            attrs_start,
            deleted,
        };
        self.nodes.insert(node, held);
    }
}

#[derive(Clone, Copy)]
struct CachedNode {
    /// Where the vector starts in [`NodeCache::data`].
    start: usize,
    /// Where the row starts in [`NodeCache::attrs`].
    attrs_start: usize,
    deleted: bool,
}

/// A paged index opened for one scan or one insert: the relation plus a copy of
/// the metapage taken when it was opened (entry point and parameters).
///
/// Searches run over this through `GraphStore`; an insert runs over it through
/// `GraphStoreMut` under the writer lock, changing the copy as it goes, and
/// [`PagedStore::finish`] writes the copy back last. Nothing is cached across
/// scans or inserts.
pub(crate) struct PagedStore {
    index: pg_sys::Relation,
    meta: Meta,
    meta_dirty: bool,
    /// Serialization scratch for the items an insert writes.
    item: Vec<u8>,
    /// Nodes already read, for an insert; `None` for a scan, which holds no lock
    /// that would keep a cached tombstone true.
    cache: Option<RefCell<NodeCache>>,
    /// One attribute row, for testing a predicate against each neighbor in a
    /// list.
    row: RefCell<Vec<AttrValue>>,
}

impl PagedStore {
    /// Open the index, reading its metapage once.
    ///
    /// The metapage's `entry_level` repeats the entry node's own level, so it is
    /// checked against it here rather than trusted (I8b): a disagreement would
    /// start every descent at the wrong layer. The entry node is the first
    /// thing any search reads, so this costs no page the search would not
    /// touch anyway.
    ///
    /// # Safety
    /// `index` is an open relation this backend may read — and, to mutate the
    /// store, write, with the writer lock held.
    pub(crate) unsafe fn open(index: pg_sys::Relation) -> Result<Self, PageError> {
        let meta = read_meta(index)?;
        if !meta.is_empty() {
            let level = with_item(
                index,
                meta.entry_block,
                meta.entry_offset,
                page::PAGE_KIND_ELEMENT,
                |b| Ok::<_, PageError>(ElementRef::new(b)?.level()),
            )?;
            if level != usize::from(meta.entry_level) {
                return Err(PageError::Corrupt(
                    "metapage entry level disagrees with the entry node",
                ));
            }
        }
        Ok(Self {
            index,
            meta,
            meta_dirty: false,
            item: Vec::new(),
            cache: None,
            row: RefCell::default(),
        })
    }

    /// Open the index for one insert, keeping the vectors it reads.
    ///
    /// # Safety
    /// As [`PagedStore::open`], and the caller holds the writer lock until the
    /// store is dropped or [finished](PagedStore::finish).
    pub(crate) unsafe fn open_for_insert(index: pg_sys::Relation) -> Result<Self, PageError> {
        #[cfg(not(any(test, feature = "pg_test")))]
        let cap = NODE_CACHE_CAP;
        #[cfg(any(test, feature = "pg_test"))]
        let cap = inspect::NODE_CACHE_LIMIT.load(core::sync::atomic::Ordering::Relaxed);
        let mut store = Self::open(index)?;
        let cache = NodeCache::for_insert(&store.meta, &GraphStore::params(&store), cap);
        store.cache = Some(RefCell::new(cache));
        Ok(store)
    }

    /// The metric this index was built with.
    pub(crate) fn metric(&self) -> Metric {
        self.meta.metric
    }

    /// Whether `vector` belongs in the graph, or beside it because the index's
    /// metric gives it no distance to anything. Refuses one of the wrong width
    /// either way.
    pub(crate) fn can_rank(&self, vector: &[f32]) -> Result<bool, StoreError> {
        check_width(self.meta.dim as usize, vector.len())?;
        Ok(self.meta.metric.can_rank(vector))
    }

    /// View a neighbor chunk, checked against the metapage: every chunk in an
    /// index holds the same number of attribute values beside each address
    /// (I14).
    fn checked_chunk<'a>(&self, bytes: &'a [u8]) -> Result<NeighborChunkRef<'a>, PageError> {
        let chunk = NeighborChunkRef::new(bytes)?;
        if chunk.attr_count() != usize::from(self.meta.inline_attrs) {
            return Err(PageError::Corrupt(
                "neighbor list attribute count disagrees with the metapage",
            ));
        }
        Ok(chunk)
    }

    /// Run `f` over `node`'s vector and tombstone, read in place on its page or
    /// out of the insert's cache.
    fn with_vector<R>(
        &self,
        node: NodeRef,
        f: impl FnOnce(&[f32], bool) -> Result<R, StoreError>,
    ) -> Result<R, StoreError> {
        let dim = self.meta.dim as usize;
        if let Some(cache) = &self.cache {
            let cache = cache.borrow();
            if let Some(held) = cache.nodes.get(&node) {
                return f(&cache.data[held.start..held.start + dim], held.deleted);
            }
        }
        let (blk, off) = page::unpack_node(node);
        // SAFETY: `self.index` is open for the life of the store.
        unsafe {
            with_item(self.index, blk, off, page::PAGE_KIND_ELEMENT, |b| {
                let e = ElementRef::new(b)?;
                if e.dim() != dim {
                    // I8b: checked on read, not trusted.
                    return Err(PageError::Corrupt(
                        "element dimension disagrees with the metapage",
                    )
                    .into());
                }
                let vb = e.vector_bytes();
                // The vector is 8-byte aligned within the item and items are
                // MAXALIGNed on the page, so reading it as `&[f32]` in place is
                // sound and copy-free; ElementRef::new checked it is all there.
                let v = core::slice::from_raw_parts(vb.as_ptr().cast::<f32>(), dim);
                let deleted = e.is_deleted();
                if let Some(cache) = &self.cache {
                    let inline = usize::from(self.meta.inline_attrs);
                    if inline > 0 && e.attr_count() != inline {
                        return Err(PageError::Corrupt(ATTR_COUNT_DISAGREES).into());
                    }
                    let row = e.attrs().take(inline);
                    cache.borrow_mut().insert(node, v, deleted, row);
                }
                f(v, deleted)
            })
        }
    }

    /// The heap tuple `node` answers with.
    pub(crate) fn heap_tid(&self, node: NodeRef) -> Result<TidPair, StoreError> {
        let (blk, off) = page::unpack_node(node);
        // SAFETY: `self.index` is open for the life of the store.
        unsafe {
            with_item(self.index, blk, off, page::PAGE_KIND_ELEMENT, |b| {
                Ok::<_, StoreError>(ElementRef::new(b)?.heap_tid())
            })
        }
    }

    /// Write the metapage back if this store changed it. An insert calls this
    /// last, so the entry point never names an element that is not yet durable
    /// (I5).
    ///
    /// # Safety
    /// The writer lock is held.
    pub(crate) unsafe fn finish(self) -> Result<(), PageError> {
        if self.meta_dirty {
            update_meta(self.index, &self.meta)?;
        }
        Ok(())
    }

    /// Read `node`'s neighbor-chunk address for `layer`.
    fn chunk_of(&self, node: NodeRef, layer: usize) -> Result<Option<TidPair>, StoreError> {
        let (blk, off) = page::unpack_node(node);
        // SAFETY: `self.index` is open for the life of the store.
        unsafe {
            with_item(self.index, blk, off, page::PAGE_KIND_ELEMENT, |b| {
                let e = ElementRef::new(b)?;
                Ok::<_, StoreError>((layer <= e.level()).then(|| e.neighbor_ptr(layer)))
            })
        }
    }

    /// Rewrite one element tuple's tombstone, WAL-logged.
    ///
    /// # Safety
    /// The writer lock is held.
    unsafe fn write_tombstone(&self, node: NodeRef, deleted: bool) -> Result<bool, StoreError> {
        let (blk, off) = page::unpack_node(node);
        if blk == META_BLOCK {
            return Err(PageError::Corrupt("node address names the metapage").into());
        }
        let buf = LockedBuffer::read(self.index, MAIN, blk, pg_sys::BUFFER_LOCK_EXCLUSIVE)?;
        read_special(buf.page())?.check(page::PAGE_KIND_ELEMENT)?;
        let was = ElementRef::new(item_bytes(buf.page(), off)?)?.is_deleted();
        if was == deleted {
            return Ok(false);
        }
        edit_page(self.index, &buf, false, |p| {
            page::set_item_deleted(item_bytes_mut(p, off)?, deleted);
            Ok::<_, StoreError>(true)
        })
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
        if self.cache.is_some() {
            return self.with_vector(node, |_, deleted| Ok(deleted));
        }
        let (blk, off) = page::unpack_node(node);
        // SAFETY: `self.index` is open for the life of the store.
        unsafe {
            with_item(self.index, blk, off, page::PAGE_KIND_ELEMENT, |b| {
                Ok(ElementRef::new(b)?.is_deleted())
            })
        }
    }

    fn neighbors(
        &self,
        node: NodeRef,
        layer: usize,
        out: &mut Vec<NodeRef>,
    ) -> Result<(), StoreError> {
        out.clear();
        // The chunk address is read under the element's lock, which is released
        // before the chunk's is taken — one content lock at a time (§8.1).
        let Some((cblk, coff)) = self.chunk_of(node, layer)? else {
            return Ok(());
        };
        // SAFETY: `self.index` is open for the life of the store.
        unsafe {
            with_item(self.index, cblk, coff, page::PAGE_KIND_NEIGHBOR, |b| {
                self.checked_chunk(b)?.read_into(out);
                Ok::<(), StoreError>(())
            })
        }
    }

    fn neighbors_with_verdicts(
        &self,
        node: NodeRef,
        layer: usize,
        predicate: &Predicate,
        out: &mut Vec<NodeRef>,
        verdicts: &mut Vec<bool>,
    ) -> Result<(), StoreError> {
        verdicts.clear();
        if self.meta.inline_attrs == 0 {
            return self.neighbors(node, layer, out);
        }
        out.clear();
        let Some((cblk, coff)) = self.chunk_of(node, layer)? else {
            return Ok(());
        };
        let mut row = self.row.borrow_mut();
        // SAFETY: `self.index` is open for the life of the store.
        unsafe {
            with_item(self.index, cblk, coff, page::PAGE_KIND_NEIGHBOR, |b| {
                let chunk = self.checked_chunk(b)?;
                chunk.read_into(out);
                for i in 0..chunk.count() {
                    chunk.read_attrs(i, &mut row);
                    verdicts.push(predicate.matches(&row));
                }
                Ok::<(), StoreError>(())
            })
        }
    }

    fn distance(&self, query: &[f32], node: NodeRef) -> Result<f32, StoreError> {
        let metric = self.meta.metric;
        self.with_vector(node, |v, _| Ok(metric.distance(query, v)?))
    }

    /// One page read for both: the tombstone is in the element's header.
    fn distance_and_tombstone(
        &self,
        query: &[f32],
        node: NodeRef,
    ) -> Result<(f32, Option<bool>), StoreError> {
        self.distance_under(self.meta.metric, query, node)
    }

    fn distance_under(
        &self,
        metric: Metric,
        query: &[f32],
        node: NodeRef,
    ) -> Result<(f32, Option<bool>), StoreError> {
        self.with_vector(node, |v, deleted| {
            Ok((metric.distance(query, v)?, Some(deleted)))
        })
    }

    fn load_vector(&self, node: NodeRef, out: &mut Vec<f32>) -> Result<(), StoreError> {
        self.with_vector(node, |v, _| {
            out.clear();
            out.extend_from_slice(v);
            Ok(())
        })
    }

    fn attrs(&self, node: NodeRef, out: &mut Vec<AttrValue>) -> Result<(), StoreError> {
        let inline = usize::from(self.meta.inline_attrs);
        if let (Some(cache), true) = (&self.cache, inline > 0) {
            let cache = cache.borrow();
            if let Some(held) = cache.nodes.get(&node) {
                out.clear();
                out.extend_from_slice(&cache.attrs[held.attrs_start..held.attrs_start + inline]);
                return Ok(());
            }
        }
        let (blk, off) = page::unpack_node(node);
        // SAFETY: `self.index` is open for the life of the store.
        unsafe {
            with_item(self.index, blk, off, page::PAGE_KIND_ELEMENT, |b| {
                ElementRef::new(b)?.read_attrs(out);
                Ok::<(), StoreError>(())
            })
        }
    }
}

/// Insert support. Every method assumes the caller holds the writer lock
/// ([`WRITER_LOCK_BLOCK`]) for the whole insert.
impl GraphStoreMut for PagedStore {
    type Payload = TidPair;

    fn next_level(&mut self) -> Result<usize, StoreError> {
        let params = self.params();
        let level = params.draw_level(&mut self.meta.rng_state);
        self.meta_dirty = true;
        Ok(level)
    }

    fn add_node(
        &mut self,
        level: usize,
        vector: &[f32],
        attrs: &[AttrValue],
        heap: TidPair,
    ) -> Result<NodeRef, StoreError> {
        let dim = vector.len();
        if !page::element_fits(level, attrs.len(), dim) {
            // Past `LEVEL_HEADROOM`, which `check_indexable` reserved room for:
            // vanishingly rare, but the level was drawn from the persisted
            // PRNG, and failing without saving its advance would have every
            // later insert draw the same level and fail the same way.
            // SAFETY: open, writable relation; writer lock held.
            unsafe { update_meta(self.index, &self.meta)? };
            return Err(StoreError::TooLarge { dim });
        }
        let params = self.params();
        let inline_attrs = usize::from(self.meta.inline_attrs);
        if !page::neighbor_chunk_fits(params.degree_cap(0), inline_attrs) {
            return Err(PageError::Corrupt("neighbor list does not fit a page").into());
        }
        if inline_attrs > 0 && attrs.len() != inline_attrs {
            return Err(PageError::Corrupt("row has the wrong number of attributes").into());
        }
        // Empty chunks first, then the element naming them (§7.2 step 3): no
        // prefix of this leaves an element pointing at a chunk that is not there,
        // and nothing points at any of it until a back-edge does.
        let mut ptrs = Vec::with_capacity(level + 1);
        for layer in 0..=level {
            self.item.clear();
            page::write_neighbor_chunk(
                &mut self.item,
                layer,
                params.degree_cap(layer),
                inline_attrs,
                &[],
                &[],
            );
            // SAFETY: open, writable relation; writer lock held; fits (checked).
            let addr = unsafe {
                add_item(
                    self.index,
                    &mut self.meta.neighbor_insert_page,
                    page::PAGE_KIND_NEIGHBOR,
                    &self.item,
                )?
            };
            ptrs.push(addr);
        }
        self.item.clear();
        page::write_element(&mut self.item, false, level, heap, &ptrs, attrs, vector);
        // SAFETY: as above.
        let (blk, off) = unsafe {
            add_item(
                self.index,
                &mut self.meta.element_insert_page,
                page::PAGE_KIND_ELEMENT,
                &self.item,
            )?
        };
        if self.meta.dim == 0 {
            self.meta.dim = dim as u32;
        }
        self.meta.node_count += 1;
        self.meta_dirty = true;
        let node = page::pack_node(blk, off);
        if let Some(cache) = &self.cache {
            // Every back-edge writes this node's row and may score its vector.
            let row = attrs.iter().take(inline_attrs).copied();
            cache.borrow_mut().insert(node, vector, false, row);
        }
        Ok(node)
    }

    fn set_neighbors(
        &mut self,
        node: NodeRef,
        layer: usize,
        neighbors: &[NodeRef],
    ) -> Result<(), StoreError> {
        let Some((cblk, coff)) = self.chunk_of(node, layer)? else {
            return Err(PageError::Corrupt("neighbor list above the node's level").into());
        };
        // Every neighbor's row is read before the chunk is locked: one content
        // lock at a time (§8.1).
        let inline = usize::from(self.meta.inline_attrs);
        let mut rows = Vec::new();
        if inline > 0 {
            rows.reserve(inline * neighbors.len());
            let mut row = Vec::with_capacity(inline);
            for &nb in neighbors {
                self.attrs(nb, &mut row)?;
                if row.len() != inline {
                    return Err(PageError::Corrupt(ATTR_COUNT_DISAGREES).into());
                }
                rows.extend_from_slice(&row);
            }
        }
        // SAFETY: open, writable relation; writer lock held. One page, one
        // record (§9.2): a neighbor list only ever changes within its own page.
        unsafe {
            if cblk == META_BLOCK {
                return Err(PageError::Corrupt("chunk address names the metapage").into());
            }
            let buf = LockedBuffer::read(self.index, MAIN, cblk, pg_sys::BUFFER_LOCK_EXCLUSIVE)?;
            read_special(buf.page())?.check(page::PAGE_KIND_NEIGHBOR)?;
            edit_page(self.index, &buf, false, |p| {
                let bytes = item_bytes_mut(p, coff)?;
                let (chunk_layer, capacity) = {
                    let c = self.checked_chunk(bytes)?;
                    (c.layer(), c.capacity())
                };
                if chunk_layer != layer {
                    return Err(PageError::Corrupt("neighbor chunk is for another layer").into());
                }
                if neighbors.len() > capacity {
                    return Err(PageError::Corrupt("neighbor list exceeds its chunk").into());
                }
                for (i, &nb) in neighbors.iter().enumerate() {
                    let row = &rows[inline * i..inline * (i + 1)];
                    page::neighbor_set_entry(bytes, i, page::unpack_node(nb), row);
                }
                page::neighbor_set_count(bytes, neighbors.len());
                Ok::<(), StoreError>(())
            })
        }
    }

    fn set_entry(&mut self, node: NodeRef, level: usize) -> Result<(), StoreError> {
        let (blk, off) = page::unpack_node(node);
        self.meta.entry_block = blk;
        self.meta.entry_offset = off;
        self.meta.entry_level = level as u16;
        self.meta_dirty = true;
        Ok(())
    }

    fn set_deleted(&mut self, node: NodeRef, deleted: bool) -> Result<(), StoreError> {
        // SAFETY: open, writable relation; writer lock held.
        if unsafe { self.write_tombstone(node, deleted)? } {
            if let Some(cache) = &self.cache {
                if let Some(held) = cache.borrow_mut().nodes.get_mut(&node) {
                    held.deleted = deleted;
                }
            }
            self.meta.deleted_count = if deleted {
                self.meta.deleted_count + 1
            } else {
                self.meta.deleted_count.saturating_sub(1)
            };
            self.meta_dirty = true;
        }
        Ok(())
    }
}

/// Check a vector of `got` components against an index of `width`, where 0 means
/// the index has seen none yet. The graph checks its own, but not a vector that
/// never reaches it.
pub(crate) fn check_width(width: usize, got: usize) -> Result<(), StoreError> {
    if width != 0 && got != width {
        return Err(HnswError::DimensionMismatch {
            expected: width,
            got,
        }
        .into());
    }
    Ok(())
}

/// Add a row with no vector, or none its metric can rank (docs/STORAGE.md §11):
/// it cannot be placed in the graph, but the index is not partial, so it must be
/// in the index. Kept on element pages, where the unordered scan and vacuum find it.
///
/// `width` is how many components the vector has, or 0 for a NULL one: the first
/// vector an index sees fixes its width, whether or not it can be ranked.
///
/// # Safety
/// `index` is an open, writable relation and the caller holds the writer lock.
pub(crate) unsafe fn insert_unrankable(
    index: pg_sys::Relation,
    heap: TidPair,
    attrs: &[AttrValue],
    width: usize,
) -> Result<(), StoreError> {
    let mut meta = read_meta(index)?;
    let mut item = Vec::with_capacity(page::unrankable_len(attrs.len()));
    page::write_unrankable(&mut item, heap, attrs);
    if page::maxalign(item.len()) > page::max_item_len() {
        return Err(PageError::Corrupt("attribute row does not fit a page").into());
    }
    let before = meta.element_insert_page;
    add_item(
        index,
        &mut meta.element_insert_page,
        page::PAGE_KIND_ELEMENT,
        &item,
    )?;
    let fixes_width = meta.dim == 0 && width != 0;
    if fixes_width {
        meta.dim = width as u32;
    }
    if fixes_width || meta.element_insert_page != before {
        update_meta(index, &meta)?;
    }
    Ok(())
}

// ---- sweeps (docs/STORAGE.md §6.3) ---------------------------------------

/// One item an element-page sweep visits.
pub(crate) enum Swept<'a> {
    Element(ElementRef<'a>),
    Unrankable(UnrankableRef<'a>),
}

/// One row on an element page, decoded from its bytes.
fn swept_item(bytes: &[u8]) -> Result<Swept<'_>, PageError> {
    match bytes.first() {
        Some(&page::ITEM_KIND_ELEMENT) => Ok(Swept::Element(ElementRef::new(bytes)?)),
        Some(&page::ITEM_KIND_UNRANKABLE) => Ok(Swept::Unrankable(UnrankableRef::new(bytes)?)),
        Some(&k) => Err(PageError::BadItemKind(k)),
        None => Err(PageError::Truncated),
    }
}

/// Whether a sweep should read `page`: an initialized element page. An
/// uninitialized page, or one of another kind, is skipped (§3.1); a page that
/// is not a Brindle page at all is an error.
///
/// # Safety
/// `page` is a `BLCKSZ` page this backend holds locked.
unsafe fn is_element_page(page: pg_sys::Page) -> Result<bool, PageError> {
    if pg_sys::PageIsNew(page) {
        return Ok(false);
    }
    let special = read_special(page)?;
    if special.page_id != page::PAGE_ID {
        return Err(PageError::BadPageId(special.page_id));
    }
    Ok(special.kind == page::PAGE_KIND_ELEMENT)
}

/// Walk every element page in block order and hand `f` each element tuple and
/// unrankable row on it with its address, holding one page share-locked at a
/// time. Uninitialized pages are skipped, never errors (§3.1); pages of other
/// kinds are skipped.
///
/// The metapage is validated first — magic, then version (I2b) — so an index
/// in an older format gets the error naming `REINDEX` rather than one about
/// whichever data page the walk reaches first.
///
/// # Safety
/// `index` is an open relation this backend may read.
pub(crate) unsafe fn sweep<E: From<PageError>>(
    index: pg_sys::Relation,
    mut f: impl FnMut(TidPair, Swept<'_>) -> Result<(), E>,
) -> Result<(), E> {
    read_meta(index)?;
    let nblocks = pg_sys::RelationGetNumberOfBlocksInFork(index, MAIN);
    for blkno in (META_BLOCK + 1)..nblocks {
        // Between pages, with no buffer held: a sweep reads the whole index.
        pgrx::check_for_interrupts();
        let buf = LockedBuffer::read(index, MAIN, blkno, pg_sys::BUFFER_LOCK_SHARE)?;
        let page = buf.page();
        if !is_element_page(page)? {
            continue;
        }
        for off in 1..=pg_sys::PageGetMaxOffsetNumber(page) {
            f((blkno, off), swept_item(item_bytes(page, off)?)?)?;
        }
    }
    Ok(())
}

/// Every live row matching `predicate`, in the order the pages hold them — the
/// unordered scan, which promises every matching row, including the ones with no
/// vector.
///
/// # Safety
/// `index` is an open relation this backend may read.
pub(crate) unsafe fn matching(
    index: pg_sys::Relation,
    predicate: &Predicate,
    out: &mut Vec<TidPair>,
) -> Result<(), PageError> {
    let mut attrs = Vec::new();
    sweep(index, |_, item| {
        match item {
            Swept::Element(e) if !e.is_deleted() => {
                e.read_attrs(&mut attrs);
                if predicate.matches(&attrs) {
                    out.push(e.heap_tid());
                }
            }
            Swept::Unrankable(r) if !r.is_deleted() => {
                r.read_attrs(&mut attrs);
                if predicate.matches(&attrs) {
                    out.push(r.heap_tid());
                }
            }
            _ => {}
        }
        Ok(())
    })
}

/// What a vacuum pass did.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct VacuumCounts {
    /// Rows tombstoned by this pass.
    pub removed: u64,
    /// Rows still live afterwards, graph nodes and rows without a vector alike.
    pub live: u64,
}

/// Tombstone every row whose heap tuple `is_dead` says VACUUM is removing
/// (docs/STORAGE.md §7.3): one flag bit per row, one WAL record per page that
/// changed. Tombstoned graph nodes still route traffic but are never returned.
///
/// Each page is read under a share lock, so scans are not held up by a pass that
/// finds nothing to do; only a page with dead rows is relocked exclusively to
/// flip them. Nothing can change the page in between — every writer holds the
/// writer lock, and so does this pass — so the rows found are still the rows
/// there.
///
/// `is_dead` is VACUUM's own callback, a lookup in memory; `strategy` is the
/// vacuum's buffer access strategy.
///
/// # Safety
/// `index` is an open, writable relation and the caller holds the writer lock;
/// `strategy` is null or a live strategy.
pub(crate) unsafe fn bulk_delete(
    index: pg_sys::Relation,
    strategy: pg_sys::BufferAccessStrategy,
    mut is_dead: impl FnMut(TidPair) -> bool,
) -> Result<VacuumCounts, PageError> {
    // First, as in `sweep`: an older format gets the error naming REINDEX. The
    // writer lock keeps this copy current until it is written back below.
    let mut meta = read_meta(index)?;
    let mut counts = VacuumCounts::default();
    let mut nodes_removed = 0u64;
    let mut doomed: Vec<u16> = Vec::new();
    let nblocks = pg_sys::RelationGetNumberOfBlocksInFork(index, MAIN);
    for blkno in (META_BLOCK + 1)..nblocks {
        // Between pages, with no buffer held: honors vacuum_cost_delay, and
        // checks for interrupts so a long pass can be cancelled.
        #[cfg(not(feature = "pg18"))]
        pg_sys::vacuum_delay_point();
        #[cfg(feature = "pg18")]
        pg_sys::vacuum_delay_point(false);

        doomed.clear();
        {
            let buf =
                LockedBuffer::read_with(index, MAIN, blkno, pg_sys::BUFFER_LOCK_SHARE, strategy)?;
            let page = buf.page();
            if !is_element_page(page)? {
                continue;
            }
            for off in 1..=pg_sys::PageGetMaxOffsetNumber(page) {
                let (deleted, heap, is_node) = match swept_item(item_bytes(page, off)?)? {
                    Swept::Element(e) => (e.is_deleted(), e.heap_tid(), true),
                    Swept::Unrankable(r) => (r.is_deleted(), r.heap_tid(), false),
                };
                if deleted {
                    continue;
                }
                if is_dead(heap) {
                    doomed.push(off);
                    nodes_removed += u64::from(is_node);
                } else {
                    counts.live += 1;
                }
            }
        }
        if doomed.is_empty() {
            continue;
        }
        // The share lock is released above; one content lock at a time.
        let buf =
            LockedBuffer::read_with(index, MAIN, blkno, pg_sys::BUFFER_LOCK_EXCLUSIVE, strategy)?;
        edit_page(index, &buf, false, |p| {
            for &off in &doomed {
                page::set_item_deleted(item_bytes_mut(p, off)?, true);
            }
            Ok::<(), PageError>(())
        })?;
        counts.removed += doomed.len() as u64;
    }
    if nodes_removed > 0 {
        meta.deleted_count += nodes_removed;
        update_meta(index, &meta)?;
    }
    Ok(counts)
}

/// Reading a whole index back for tests: every node in address order — which is
/// insertion order, since build lays nodes out in id order and inserts only ever
/// append — so a test can compare it id for id with an in-memory build.
#[cfg(any(test, feature = "pg_test"))]
pub(crate) mod inspect {
    use core::sync::atomic::AtomicUsize;
    use std::collections::HashMap;

    use pgrx::PgRelation;

    use brindle_core::hnsw::search_generic;
    use brindle_core::vector::Metric;

    use super::*;

    /// The cap an insert's [`NodeCache`] is given, so a test can fill it. Per
    /// backend, and every test has its own.
    pub(crate) static NODE_CACHE_LIMIT: AtomicUsize = AtomicUsize::new(NODE_CACHE_CAP);

    /// A persisted index as the tests see it.
    pub(crate) struct Persisted {
        relation: PgRelation,
        meta: Meta,
        /// Node address → its position in address order.
        ids: HashMap<NodeRef, usize>,
        deleted: Vec<bool>,
        edges: usize,
    }

    /// Open `name` and read it back: the graph, the heap pointer of node `i` at
    /// `tids[i]`, and the live rows that have no vector.
    pub(crate) fn read(name: &str) -> (Persisted, Vec<TidPair>, Vec<UnrankableRow>) {
        // SAFETY: the index exists; PgRelation holds AccessShare on it for as
        // long as the returned value lives.
        let relation = unsafe { PgRelation::open_with_name(name) }.expect("open index");
        let index = relation.as_ptr();
        // SAFETY: `index` stays open for every read below.
        let meta = unsafe { read_meta(index) }.expect("metapage");
        let (mut nodes, mut levels, mut tids, mut deleted, mut unrankable) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        // SAFETY: as above.
        unsafe {
            sweep(index, |(blk, off), item| {
                match item {
                    Swept::Element(e) => {
                        nodes.push(page::pack_node(blk, off));
                        levels.push(e.level());
                        tids.push(e.heap_tid());
                        deleted.push(e.is_deleted());
                    }
                    Swept::Unrankable(r) if !r.is_deleted() => {
                        let mut attrs = Vec::new();
                        r.read_attrs(&mut attrs);
                        unrankable.push((r.heap_tid(), attrs));
                    }
                    Swept::Unrankable(_) => {}
                }
                Ok::<(), PageError>(())
            })
        }
        .expect("sweep");

        // SAFETY: as above.
        let store = unsafe { PagedStore::open(index) }.expect("open store");
        let mut edges = 0;
        let mut out = Vec::new();
        for (&node, &level) in nodes.iter().zip(&levels) {
            for layer in 0..=level {
                store.neighbors(node, layer, &mut out).expect("neighbors");
                edges += out.len();
            }
        }
        let ids = nodes.iter().enumerate().map(|(i, &n)| (n, i)).collect();
        (
            Persisted {
                relation,
                meta,
                ids,
                deleted,
                edges,
            },
            tids,
            unrankable,
        )
    }

    /// A value as its exact bits, since a NaN does not equal itself.
    fn bits(value: &AttrValue) -> (u8, u64) {
        match *value {
            AttrValue::Null => (0, 0),
            AttrValue::Int(i) => (1, i as u64),
            AttrValue::Float(f) => (2, f.to_bits()),
        }
    }

    impl Persisted {
        pub(crate) fn len(&self) -> usize {
            self.deleted.len()
        }
        pub(crate) fn live_len(&self) -> usize {
            self.deleted.iter().filter(|&&d| !d).count()
        }
        pub(crate) fn deleted_count(&self) -> usize {
            self.len() - self.live_len()
        }
        pub(crate) fn dim(&self) -> usize {
            self.meta.dim as usize
        }
        pub(crate) fn m(&self) -> usize {
            self.meta.m as usize
        }
        pub(crate) fn ef_construction(&self) -> usize {
            self.meta.ef_construction as usize
        }
        pub(crate) fn gamma(&self) -> f32 {
            self.meta.gamma
        }
        pub(crate) fn metric(&self) -> Metric {
            self.meta.metric
        }
        pub(crate) fn version(&self) -> u32 {
            self.meta.version()
        }

        /// Compare the attribute values beside each address in every neighbor
        /// list with the row of the element it names. Returns how many rows were
        /// compared.
        pub(crate) fn check_inline_attrs(&self) -> usize {
            // SAFETY: `self.relation` is open for as long as `self` lives.
            let store = unsafe { PagedStore::open(self.relation.as_ptr()) }.expect("open store");
            let (mut beside, mut own) = (Vec::new(), Vec::new());
            let mut compared = 0;
            for &node in self.ids.keys() {
                for layer in 0.. {
                    let Some((blk, off)) = store.chunk_of(node, layer).expect("element") else {
                        break;
                    };
                    // SAFETY: as above.
                    let rows: Vec<(NodeRef, Vec<AttrValue>)> = unsafe {
                        with_item(store.index, blk, off, page::PAGE_KIND_NEIGHBOR, |b| {
                            let c = store.checked_chunk(b)?;
                            Ok::<_, StoreError>(
                                (0..c.count())
                                    .map(|i| {
                                        c.read_attrs(i, &mut beside);
                                        let (b, o) = c.entry(i);
                                        (page::pack_node(b, o), beside.clone())
                                    })
                                    .collect(),
                            )
                        })
                    }
                    .expect("chunk");
                    for (neighbor, row) in rows {
                        store.attrs(neighbor, &mut own).expect("attrs");
                        assert_eq!(
                            row.iter().map(bits).collect::<Vec<_>>(),
                            own.iter().map(bits).collect::<Vec<_>>(),
                            "node {node}'s layer-{layer} list"
                        );
                        compared += 1;
                    }
                }
            }
            compared
        }

        /// How many nodes the read that scores a node finds tombstoned, after
        /// checking each against the reads that ask for one thing at a time.
        pub(crate) fn tombstones_seen_while_scoring(&self) -> usize {
            // SAFETY: `self.relation` is open for as long as `self` lives.
            let store = unsafe { PagedStore::open(self.relation.as_ptr()) }.expect("open store");
            let query = vec![0.5; self.dim()];
            let deleted = |&&node: &&NodeRef| {
                let (dist, deleted) = store.distance_and_tombstone(&query, node).expect("score");
                assert_eq!(dist, store.distance(&query, node).expect("distance"));
                let deleted = deleted.expect("the tombstone is on the page just read");
                assert_eq!(deleted, store.is_deleted(node).expect("tombstone"));
                deleted
            };
            self.ids.keys().filter(deleted).count()
        }

        /// Total edges stored across every node's neighbor lists.
        pub(crate) fn edges(&self) -> usize {
            self.edges
        }

        /// An unfiltered search over the pages — the scan's own path — with
        /// results named by position, as an in-memory graph names them.
        pub(crate) fn search(
            &self,
            query: &[f32],
            k: usize,
            ef_search: usize,
        ) -> Result<Vec<(f32, usize)>, StoreError> {
            // SAFETY: `self.relation` is open for as long as `self` lives.
            let store = unsafe { PagedStore::open(self.relation.as_ptr()) }?;
            let (found, _) = search_generic(&store, query, k, ef_search, None)?;
            Ok(found.into_iter().map(|(d, n)| (d, self.ids[&n])).collect())
        }

        /// Damage the index for a test: point the first slot of the entry
        /// node's top-layer neighbor list — the first list any search reads — at
        /// `target`. Written straight into the shared buffer, unlogged; the
        /// test's transaction drops the relation, and its buffers with it.
        pub(crate) fn damage_entry_neighbor(&self, target: TidPair) {
            let index = self.relation.as_ptr();
            // SAFETY: `index` is open; the buffer is exclusively locked while
            // the item is written, and the item was validated by `item_span`.
            unsafe {
                let store = PagedStore::open(index).expect("open store");
                let (node, level) = GraphStore::entry(&store).expect("an entry point");
                let (blk, off) = store
                    .chunk_of(node, level)
                    .expect("element")
                    .expect("a chunk at the entry's level");
                let buf = LockedBuffer::read(index, MAIN, blk, pg_sys::BUFFER_LOCK_EXCLUSIVE)
                    .expect("chunk page");
                let bytes = item_bytes_mut(buf.page(), off).expect("chunk");
                assert!(NeighborChunkRef::new(bytes).expect("chunk").count() > 0);
                let mut row = Vec::new();
                NeighborChunkRef::new(bytes)
                    .expect("chunk")
                    .read_attrs(0, &mut row);
                page::neighbor_set_entry(bytes, 0, target, &row);
                buf.mark_dirty();
            }
        }

        /// Damage the index for a test: stretch the entry element's line
        /// pointer — the first item any search reads — to `len` bytes, as
        /// above.
        pub(crate) fn damage_entry_line_pointer(&self, len: u32) {
            let index = self.relation.as_ptr();
            // SAFETY: `index` is open; the line pointer belongs to a page held
            // exclusively locked while it is written.
            unsafe {
                let buf = LockedBuffer::read(
                    index,
                    MAIN,
                    self.meta.entry_block,
                    pg_sys::BUFFER_LOCK_EXCLUSIVE,
                )
                .expect("element page");
                (*pg_sys::PageGetItemId(buf.page(), self.meta.entry_offset)).set_lp_len(len);
                buf.mark_dirty();
            }
        }
    }
}
