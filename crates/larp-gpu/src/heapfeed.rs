//! The title's graphics heap as one buffer in the card's memory, fed from
//! title memory at the moments the title states a range of it written.
//!
//! Title memory stays what the title reads and writes. The heap's title
//! buffer (the title's resource over its transient pool, frame heaps and
//! pools) gets one buffer in the card's memory, which shaders bind and
//! which is the layer's only copy of it (`crate::shadow`, the fed heap).
//! Its whole range goes up once when it is made ([`fill`]). After that the
//! title-side hooks call [`written`] with each range the title announces:
//! the bytes are taken from title memory into upload memory at once, on the
//! caller's thread, and a copy of them into the card buffer is queued.
//! Ahead of every host submission the copies queued so far go to the copy
//! queue (`crate::host`, `Host::copy_send`), and the submission's queue
//! waits for them (`Host::behind_copies`). Nothing comes back from the card
//! and nothing is compared: the card's own writes live in the card buffer
//! alone, and the ranges the card alone writes (the title's frame heaps 4
//! and 5, [`cards_own`]) are never a copy's destination.
//!
//! The feed knows nothing of the title's structures: the hooks turn the
//! title's calls into byte ranges.
//!
//! The feed's lock protects what the feed holds; upload memory is made with
//! no lock held, since every submission takes the lock, and the range it
//! was made for is worked out again under the lock before it is cut
//! (`Feed`).
//!
//! Diagnostics builds, `LARP_HEAP_CHECK=1`: the feed keeps a model in
//! the PC's memory of every byte it queued, the first fill's included, and
//! at each flip ([`flipped`]) compares title memory with it over the heap's
//! range but the transient pool ([`transient_pool`]), whose pages of
//! contexts still recording differ rightly. A difference is a CPU write no
//! announcement carried; one in the card's own ranges is a CPU write where
//! the design has the CPU write nothing. And at each list's submission
//! ([`Reads`]) it compares title memory with the model over the ranges of
//! the heap the list's binds read, the transient pool's included: a
//! difference there is bytes a list is sent to read that had not gone up
//! as they are, announced after the list or written after their
//! announcement.
//!
//! Such a difference is one of three things, which the submission alone
//! cannot tell apart: bytes the title wrote for the list's frame and
//! announced only after the submission (the card is stale for the list);
//! bytes inside a wide view that no shader of the list reads; bytes the
//! title already wrote for a later frame, or a list submitted late (a part
//! a queue held behind a wait). So each differing range is said with the
//! list's host queue, whether it is a released part, how many frame-heap
//! flips lie between the recording of its binds and its submission, the
//! program whose bind asked and the runs of differing bytes in it (where in
//! a view they lie); and it is followed ([`Follow`]) to the announcements
//! that cover its runs afterwards: which announcement, before the list's
//! flight landed or by which flip, and whether it carried the bytes the
//! list was sent beside, or never within [`FOLLOW_FLIPS`] flips.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{CopyClass, CopyRef};
use crate::shadow::Shadow;
use crate::staging::{Made, Piece, Staging, Want};

/// What the title's announcement was (for the counts only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// A cache write-back of cached heap memory.
    WriteBack,
    /// The frame heaps' flip: what was allocated after the write-back job.
    Flip,
    /// A transient page released.
    TransientRelease,
    /// A kept transient page at a kick, up to its cursor.
    TransientKick,
    /// A transient page its context retired and still holds, at the enqueue
    /// of lists that read it.
    TransientRetired,
    /// The material constants pool.
    Material,
    /// The record pool.
    RecordPool,
    /// The instance lists a view's finish job fills (frame heap 5).
    InstanceLists,
    /// A write of the layer's own into title memory ([`layer_wrote`]).
    Layer,
}

#[cfg(feature = "diagnostics")]
impl Event {
    /// The announcement in words, for the check's lines.
    fn words(self) -> &'static str {
        match self {
            Event::WriteBack => "a cache write-back",
            Event::Flip => "the frame heaps' flip",
            Event::TransientRelease => "a transient release",
            Event::TransientKick => "a transient kick",
            Event::TransientRetired => "a retired transient page at an enqueue",
            Event::Material => "the material constants",
            Event::RecordPool => "the record pool",
            Event::InstanceLists => "a view's instance lists",
            Event::Layer => "a write of ours",
        }
    }
}

/// How many [`Event`]s there are.
const EVENTS: usize = 9;

/// Whether the title-side hooks are all in ([`hooked`]).
static HOOKED: AtomicBool = AtomicBool::new(false);

/// Whether the heap is not fed: said once, at the first ask for its title
/// buffer that finds it cannot be ([`feeding`], [`refused`]).
static NOT_FED: AtomicBool = AtomicBool::new(false);

/// The title-side hooks are all in: announcements will come. Without this
/// the heap is not fed.
pub fn hooked() {
    HOOKED.store(true, Ordering::Relaxed);
}

/// Whether the heap is fed here (or is to be, once its title buffer is
/// asked for): otherwise a hook has nothing to tell.
pub fn on() -> bool {
    HOOKED.load(Ordering::Relaxed) && !NOT_FED.load(Ordering::Acquire)
}

/// A title buffer `[start, start + len)` of the graphics heap is asked for
/// a copy (`crate::shadow`): whether the heap is fed. Says once why not.
pub(crate) fn feeding(start: u64, len: u64) -> bool {
    if NOT_FED.load(Ordering::Acquire) {
        return false;
    }
    if made() {
        return true;
    }
    if !HOOKED.load(Ordering::Relaxed) {
        refused(
            start,
            len,
            "the heap events' hooks, the title's statements that a range of the heap is written, are not all in \
             for this build (`apps/larp` `heap_events`)",
        );
        return false;
    }
    if !crate::titleviews::shown(start as usize, len as usize) {
        refused(start, len, "the runtime's views do not show all of its memory");
        return false;
    }
    true
}

/// The heap is not fed from now on, for `why`: each title buffer in it has
/// a host copy of its own, as other title memory (said once).
pub(crate) fn refused(start: u64, len: u64, why: &str) {
    if !NOT_FED.swap(true, Ordering::AcqRel) {
        tracing::warn!("the title's graphics heap {start:#x}+{len:#x} is not fed, its buffers have host copies of their own: {why}");
    }
}

/// Whether the card buffer is made ([`fill`]).
pub(crate) fn made() -> bool {
    RANGE[1].load(Ordering::Acquire) != 0
}

/// A title buffer `[start, start + len)` of the graphics heap that the fed
/// heap does not hold has a host copy of its own beside it (said once: the
/// heap has one title buffer over all of it, and that is what is fed).
pub(crate) fn beside(start: u64, len: u64) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(
            "the title's graphics heap: a title buffer {start:#x}+{len:#x} outside the fed heap's range has a host copy of its own (said once)"
        )
    });
}

/// A named part of the heap's title memory, `[from, to)`, for the check's
/// report ([`regions`]).
#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub name: &'static str,
    pub from: usize,
    pub to: usize,
}

/// A copy queued: `len` bytes from `offset` of upload buffer `buffer` (cut
/// from arena `arena`, `crate::staging::Piece`), to offset `at` of the card
/// buffer.
pub(crate) struct Queued {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) offset: u64,
    pub(crate) arena: Option<usize>,
    pub(crate) at: u64,
    pub(crate) len: u64,
    /// Number of [`Staging`] arena cuts coalesced into this copy, so
    /// [`Staging::taken`] decrements `waiting` once per cut.
    pieces: u32,
    /// The processor's clock when it was queued: the
    /// order of the copies where threads queue on their own ([`shards_on`]).
    ts: u64,
    /// Queued by a thread on its own, out of a block of its own: the
    /// block's arena is counted by the block, not by this copy.
    shard: bool,
    /// With the check ([`check_mode`]): where its bytes lie in upload
    /// memory, and the bytes as they were taken.
    side: Side,
}

/// A copy's bytes beside its upload memory, for the check ([`check_mode`]).
type Side = Option<(usize, Box<[u8]>)>;

/// Title bytes `[from, from + len)` into upload memory at `data`: with the
/// check through a copy of them kept beside (the model takes that copy when
/// the queue is taken), else straight.
fn take_side(from: usize, data: *mut u8, len: usize) -> Side {
    if check_mode() == 0 {
        take(from, data, len);
        return None;
    }
    let mut beside = vec![0u8; len].into_boxed_slice();
    take(from, beside.as_mut_ptr(), len);
    // SAFETY: `data` is mapped upload memory of `len` bytes, apart from
    // `beside`.
    unsafe { std::ptr::copy_nonoverlapping(beside.as_ptr(), data, len) };
    Some((data as usize, beside))
}

/// The processor's time-stamp counter: one clock for all threads (invariant
/// and synchronised across cores on the processors this runs on).
#[inline(always)]
fn clock() -> u64 {
    // SAFETY: the instruction has no preconditions.
    unsafe { core::arch::x86_64::_rdtsc() }
}

/// The card buffer and what it is of.
struct Heap {
    /// Title memory `[start, end)`: the heap's title buffer.
    start: usize,
    end: usize,
    /// Its copy, the fed heap (`Shadow::fed`), which holds the card buffer.
    shadow: Arc<Shadow>,
}

/// What the feed holds, under one lock: an announcement takes its bytes and
/// queues its copy under it, so the copies are queued in the order the
/// bytes were taken, whatever threads announce.
///
/// The lock protects what the feed holds; the host's calls that make memory
/// (upload memory, `crate::staging`) are made with no lock held, since every
/// submission takes this lock ([`send`]). Where a range needs upload memory
/// not yet made, the announcement lets the lock go, has it made, takes the
/// lock again and goes on from that range ([`written`], [`fill`]).
struct Feed {
    heap: Option<Heap>,
    queued: Vec<Queued>,
    staging: Staging,
    /// The ranges the card alone writes, `[from, to)`, sorted and apart
    /// ([`cards_own`]).
    cards_own: Vec<(usize, usize)>,
    /// The heap's named parts ([`regions`]), for the check's report.
    #[cfg(feature = "diagnostics")]
    regions: Vec<Region>,
    /// With the check ([`check_on`]): the heap's bytes as the feed queued
    /// them, from the heap's start.
    #[cfg(feature = "diagnostics")]
    model: Option<Vec<u8>>,
    /// With the check: the differing ranges of lists' reads being followed
    /// to the announcements that cover them.
    #[cfg(feature = "diagnostics")]
    follow: Follow,
}

static FEED: Mutex<Feed> = Mutex::new(Feed {
    heap: None,
    queued: Vec::new(),
    staging: Staging::new("upload memory of the fed graphics heap", uploads_made),
    cards_own: Vec::new(),
    #[cfg(feature = "diagnostics")]
    regions: Vec::new(),
    #[cfg(feature = "diagnostics")]
    model: None,
    #[cfg(feature = "diagnostics")]
    follow: Follow::new(),
});

/// The transient pool's title range `[from, to)` ([`transient_pool`]).
static TRANSIENT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The title's transient pool is `[range.0, range.1)` of title memory: the
/// check leaves it out ([`flipped`]).
pub fn transient_pool(range: (usize, usize)) {
    TRANSIENT[0].store(range.0 as u64, Ordering::Relaxed);
    TRANSIENT[1].store(range.1 as u64, Ordering::Relaxed);
}

/// `LARP_HEAP_CHECK=1` (diagnostics builds): the check of what went up
/// against title memory, at each flip and at each list's submission.
#[cfg(feature = "diagnostics")]
pub(crate) fn check_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_HEAP_CHECK").is_some_and(|v| v == "1"))
}

// ---------------------------------------------------------------------------
// The threads' own queues: `LARP_FEED_SHARDS=1`
// (with `LARP_FEED_COPY=outside`; off without it).
//
// Why: with the copies outside the lock the lock is held for a fraction of a
// microsecond, yet thirteen threads take it 8,300 times a frame and seven
// takings in ten find it held: in a profile of a turn the job threads spent
// 5 % of their time trying it again, the recording threads 1 %.
//
// How: an announcement of up to [`SHARD_PIECE_MOST`] bytes that meets none
// of the card's own ranges cuts its upload memory from a block its thread
// holds ([`SHARD_BLOCK`] bytes, cut from the feed's arenas under the lock
// once it is full) and queues its copy in the thread's own queue, stamped
// with the processor's clock ([`clock`]); then it takes its bytes. No lock
// and no line of memory shared with another thread on the way, but two
// flags: the thread's own ("inside an announcement") and the one a taker of
// the queues sets ([`DRAINING`]).
//
// What stays as it was. A taker of the queue (a submission's send, the
// card's own ranges changing) holds the feed's lock, sets [`DRAINING`] and
// waits until no thread is inside an announcement: every announcement is
// then wholly before it (queued, its bytes taken) or wholly after, as with
// the lock and [`FILLING`]. It joins the threads' queues to the feed's and
// sorts all by their stamps: an announcement that began after another
// ended is queued behind it, as the lock's order had it, and takes its bytes
// after it began, so after every write announced before. Two that overlap
// in time are in either order, as two takings of the lock were.
//
// The blocks. A block is one piece of its arena (`crate::staging`): it
// waits there until its thread has gone on to the next one and a send has
// taken what was queued from it; a send that takes copies from a block
// still in use tells the arena its number ([`Staging::sent`]). A block no
// announcement used for [`SHARD_IDLE`] sends is given up, so that a thread
// that announces once a minute does not hold an arena.

/// `LARP_FEED_SHARDS=1` (with `LARP_FEED_COPY=outside`).
fn shards_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = copy_outside() && std::env::var("LARP_FEED_SHARDS").map_or(true, |v| matches!(v.trim(), "1" | "check"));
        if on {
            tracing::info!("the fed graphics heap: announcements queue on their threads' own queues (LARP_FEED_SHARDS=1)");
        }
        on
    })
}

/// `LARP_FEED_SHARDS=check` (1): the threads' own queues, with a model of
/// what went up kept and compared with title memory ([`check_taken`]);
/// `=checklocked` (2): the same check with every announcement under the
/// lock, to compare the two. 0: no check. Slow (a copy of every byte beside
/// its upload, the heap compared every [`CHECK_EVERY`] takings of the queue).
fn check_mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("LARP_FEED_SHARDS").as_deref().map(str::trim) {
        Ok("check") => 1,
        Ok("checklocked") => 2,
        _ => 0,
    })
}

/// The bytes of a thread's block of upload memory.
const SHARD_BLOCK: u64 = 512 << 10;
/// The most bytes an announcement queues on its thread's own queue (a whole
/// page of the title's transient pool); a longer one takes the lock.
const SHARD_PIECE_MOST: usize = 128 << 10;
/// Sends a block may stand unused before it is given up.
const SHARD_IDLE: u32 = 256;

/// A thread's block of upload memory: a piece of an arena.
struct Block {
    buffer: ID3D12Resource,
    /// Where the block begins in `buffer`, and its mapping there.
    offset: u64,
    data: *mut u8,
    arena: Option<usize>,
    /// Bytes cut from it.
    used: u64,
    /// The thread has gone on to another block.
    closed: bool,
    /// A copy queued since the last send lies in it.
    sent: bool,
    /// Sends since a copy was last queued from it.
    idle: u32,
}

/// A copy a thread queued on its own: [`Queued`] without the buffer, which
/// is its block's.
struct Rec {
    ts: u64,
    block: u32,
    offset: u64,
    at: u64,
    len: u64,
    side: Side,
}

struct ShardInner {
    /// The blocks copies were queued from since the last send; the last is
    /// the one in use unless closed.
    blocks: Vec<Block>,
    recs: Vec<Rec>,
    /// What [`COUNTS`] is owed (announcements and bytes by event).
    counts: [u64; 2 * EVENTS],
    /// The card's own ranges as this thread last took them, and their
    /// number ([`OWN_GEN`]).
    own: Arc<Vec<(usize, usize)>>,
    own_gen: u64,
}

/// A thread's own queue. `state` is 1 while the thread is inside an
/// announcement: `inner` is the thread's then, and a taker's while
/// [`DRAINING`] is set and `state` is 0.
struct Shard {
    state: std::sync::atomic::AtomicU32,
    inner: std::cell::UnsafeCell<ShardInner>,
}

// SAFETY: `inner` is touched by its thread inside an announcement and by a
// taker of the queues while none is inside one (`state`, [`DRAINING`]);
// the upload memory it points into is written by its thread alone.
unsafe impl Send for Shard {}
// SAFETY: as above.
unsafe impl Sync for Shard {}

/// Every thread's queue, for the takers. Taken with the feed's lock held or
/// alone, never the other way round.
static SHARDS: Mutex<Vec<Arc<Shard>>> = Mutex::new(Vec::new());
/// A taker of the queues is at work: no announcement begins on a thread's
/// own queue.
static DRAINING: AtomicBool = AtomicBool::new(false);
/// The card's own ranges for the threads' own queues, with their number,
/// and the number alone ([`cards_own`]).
static OWN: Mutex<(u64, Option<Arc<Vec<(usize, usize)>>>)> = Mutex::new((0, None));
static OWN_GEN: AtomicU64 = AtomicU64::new(0);
/// Since the last line: announcements queued on the threads' own queues,
/// blocks cut, blocks given up idle.
static SHARD_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

thread_local! {
    static SHARD: Arc<Shard> = {
        let shard = Arc::new(Shard {
            state: std::sync::atomic::AtomicU32::new(0),
            inner: std::cell::UnsafeCell::new(ShardInner {
                blocks: Vec::new(),
                recs: Vec::new(),
                counts: [0; 2 * EVENTS],
                own: Arc::new(Vec::new()),
                own_gen: 0,
            }),
        });
        SHARDS.lock().unwrap_or_else(|e| e.into_inner()).push(shard.clone());
        shard
    };
}

/// This thread is inside an announcement on its own queue from here on:
/// waits while a taker is at work.
#[inline]
fn shard_enter(shard: &Shard) {
    loop {
        shard.state.store(1, Ordering::SeqCst);
        if !DRAINING.load(Ordering::SeqCst) {
            return;
        }
        shard.state.store(0, Ordering::SeqCst);
        let mut spins = 0u32;
        while DRAINING.load(Ordering::Acquire) {
            spins = spins.wrapping_add(1);
            if spins % 256 == 0 {
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
    }
}

/// A block of upload memory for this thread, cut under the feed's lock (the
/// memory made with the lock let go, as [`written`] has it). None where no
/// upload memory could be made.
fn shard_block() -> Option<Block> {
    let mut made: Option<Made> = None;
    loop {
        let want = {
            let mut feed = feed();
            match feed.staging.cut_from(SHARD_BLOCK, &mut made) {
                Ok(Piece { buffer, offset, data, arena }) => {
                    drop(feed);
                    drop(made.take());
                    SHARD_STATS[1].fetch_add(1, Ordering::Relaxed);
                    return Some(Block { buffer, offset, data, arena, used: 0, closed: false, sent: false, idle: 0 });
                }
                Err(want) => want,
            }
        };
        drop(made.take());
        made = Some(want.make()?);
    }
}

/// Title bytes `[from, to)` of the heap (which begins at `start`), announced
/// by `event`, on this thread's own queue. False where they are not for it
/// (too long, meeting a range the card alone writes, no thread state): the
/// caller takes the lock. True where they were queued, or could not go up
/// for want of upload memory (said once).
fn written_shard(from: usize, to: usize, start: usize, event: Event) -> bool {
    let len = to - from;
    if len > SHARD_PIECE_MOST {
        return false;
    }
    let piece = (len as u64).max(1).next_multiple_of(16);
    SHARD
        .try_with(|shard| {
            // A block cut for this announcement, and the card's own ranges
            // taken for it: both with no announcement begun.
            let mut fresh: Option<Block> = None;
            let mut own: Option<(u64, Arc<Vec<(usize, usize)>>)> = None;
            loop {
                shard_enter(shard);
                // SAFETY: inside an announcement, `inner` is this thread's.
                let inner = unsafe { &mut *shard.inner.get() };
                if let Some(block) = fresh.take() {
                    if let Some(last) = inner.blocks.last_mut() {
                        last.closed = true;
                    }
                    inner.blocks.push(block);
                }
                if let Some((number, ranges)) = own.take() {
                    (inner.own_gen, inner.own) = (number, ranges);
                }
                if inner.own_gen != OWN_GEN.load(Ordering::Acquire) {
                    shard.state.store(0, Ordering::Release);
                    let taken = OWN.lock().unwrap_or_else(|e| e.into_inner());
                    own = Some((taken.0, taken.1.clone().unwrap_or_default()));
                    continue;
                }
                if inner.own.iter().any(|&(a, b)| a < to && b > from) {
                    shard.state.store(0, Ordering::Release);
                    return false;
                }
                if !inner.blocks.last().is_some_and(|b| !b.closed && b.used + piece <= SHARD_BLOCK) {
                    shard.state.store(0, Ordering::Release);
                    match shard_block() {
                        Some(block) => fresh = Some(block),
                        None => {
                            no_upload_memory();
                            return true;
                        }
                    }
                    continue;
                }
                let at = inner.blocks.len() - 1;
                let block = &mut inner.blocks[at];
                let (offset, data) = (block.offset + block.used, block.data.wrapping_add(block.used as usize));
                block.used += piece;
                block.sent = true;
                // Stamped before the bytes are taken: they are then no older than the stamp.
                let ts = clock();
                let side = take_side(from, data, len);
                inner.recs.push(Rec { ts, block: at as u32, offset, at: (from - start) as u64, len: len as u64, side });
                inner.counts[2 * event as usize] += 1;
                inner.counts[2 * event as usize + 1] += len as u64;
                if !QUEUED.load(Ordering::Relaxed) {
                    QUEUED.store(true, Ordering::Release);
                }
                shard.state.store(0, Ordering::Release);
                if early_bytes() != 0 {
                    queued_more(len as u64);
                }
                return true;
            }
        })
        .unwrap_or(false)
}

/// Holding the feed's lock: no thread is inside an announcement on its own
/// queue until this is dropped.
struct Quiet;

fn quiet() -> Quiet {
    DRAINING.store(true, Ordering::SeqCst);
    let shards = SHARDS.lock().unwrap_or_else(|e| e.into_inner());
    for shard in shards.iter() {
        let mut spins = 0u32;
        while shard.state.load(Ordering::SeqCst) != 0 {
            spins = spins.wrapping_add(1);
            if spins % 4096 == 0 {
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
    }
    Quiet
}

impl Drop for Quiet {
    fn drop(&mut self) {
        DRAINING.store(false, Ordering::SeqCst);
    }
}

/// Holding the feed's lock, for the send that takes the queue for
/// submission `number`: the threads' own queues join the feed's, all in the
/// order of their stamps, and their blocks' arenas are told.
fn drain_shards(feed: &mut Feed, number: u64) {
    if !shards_on() {
        return;
    }
    let _quiet = quiet();
    let shards = SHARDS.lock().unwrap_or_else(|e| e.into_inner());
    let mut joined = 0u64;
    for shard in shards.iter() {
        // SAFETY: no thread is inside an announcement ([`quiet`]).
        let inner = unsafe { &mut *shard.inner.get() };
        for (at, owed) in inner.counts.iter_mut().enumerate() {
            if *owed != 0 {
                count(at, std::mem::take(owed));
            }
        }
        if inner.blocks.is_empty() {
            continue;
        }
        for r in inner.recs.drain(..) {
            let block = &inner.blocks[r.block as usize];
            feed.queued.push(Queued {
                buffer: block.buffer.clone(),
                offset: r.offset,
                arena: block.arena,
                at: r.at,
                len: r.len,
                pieces: 1,
                ts: r.ts,
                shard: true,
                side: r.side,
            });
            joined += 1;
        }
        let last = inner.blocks.len() - 1;
        let mut kept = None;
        for (i, mut block) in inner.blocks.drain(..).enumerate() {
            block.idle = if block.sent { 0 } else { block.idle + 1 };
            if i != last || block.closed || block.idle > SHARD_IDLE {
                // Done with: every copy queued from it is in this send or
                // an earlier one.
                if i == last && !block.closed {
                    SHARD_STATS[2].fetch_add(1, Ordering::Relaxed);
                }
                feed.staging.taken(block.arena, number);
            } else {
                if block.sent {
                    feed.staging.sent(block.arena, number);
                }
                block.sent = false;
                kept = Some(block);
            }
        }
        inner.blocks.extend(kept);
    }
    drop(shards);
    if joined != 0 {
        SHARD_STATS[0].fetch_add(joined, Ordering::Relaxed);
        feed.queued.sort_by_key(|q| q.ts);
    }
}

/// Takings of the queue between two compares of the model with title memory.
const CHECK_EVERY: u64 = 512;

/// The check's model ([`check_mode`]): the heap's bytes as the copies sent
/// so far leave the card buffer, and the pages that differed from title
/// memory at the last compare with what both held (hashes).
struct Model {
    bytes: Vec<u8>,
    takings: u64,
    differed: std::collections::HashMap<usize, (u64, u64)>,
    /// Since the last line: copies and bytes applied, copies whose upload
    /// memory did not hold their bytes, copies with no bytes kept, compares,
    /// pages compared, pages that differed, pages that differed twice running
    /// with neither side changed.
    n: [u64; 8],
    compares: u64,
}

static MODEL: Mutex<Option<Model>> = Mutex::new(None);

/// With the check, holding the feed's lock as the queue is taken (after the
/// threads' own queues have joined it, in the order the copies go up): the
/// copies' bytes into the model, their upload memory against them; and
/// every [`CHECK_EVERY`] takings the model against title memory, page by
/// page, outside the transient pool and the card's own ranges. A page that
/// differs is the title's write not yet announced, or one that never is: one
/// that differs at two compares running with the same bytes on both sides
/// was not sent although nothing changed ("stuck"). The same counts with
/// `=check` and `=checklocked` say the threads' own queues send what the
/// lock's order sent.
fn check_taken(feed: &mut Feed) {
    if check_mode() == 0 {
        return;
    }
    let Some((start, end)) = feed.heap.as_ref().map(|h| (h.start, h.end)) else {
        return;
    };
    let mut guard = MODEL.lock().unwrap_or_else(|e| e.into_inner());
    let model = guard.get_or_insert_with(|| Model {
        bytes: vec![0; end - start],
        takings: 0,
        differed: Default::default(),
        n: [0; 8],
        compares: 0,
    });
    for q in feed.queued.iter_mut() {
        let Some((data, bytes)) = q.side.take() else {
            model.n[3] += 1;
            continue;
        };
        let at = q.at as usize;
        model.bytes[at..at + bytes.len()].copy_from_slice(&bytes);
        model.n[0] += 1;
        model.n[1] += bytes.len() as u64;
        // The upload memory's first and last bytes (write-combined memory: read sparingly).
        let ends = bytes.len().min(32);
        // SAFETY: the copy's mapped upload memory, `bytes.len()` bytes, written and not yet let go.
        let up = unsafe { std::slice::from_raw_parts(data as *const u8, bytes.len()) };
        if up[..ends] != bytes[..ends] || up[bytes.len() - ends..] != bytes[bytes.len() - ends..] {
            model.n[2] += 1;
        }
    }
    model.takings += 1;
    if model.takings % CHECK_EVERY != 0 {
        return;
    }
    // No announcement under way on a thread's own queue while the pages are read.
    let _quiet = shards_on().then(quiet);
    let (pool, pool_end) = (TRANSIENT[0].load(Ordering::Relaxed) as usize, TRANSIENT[1].load(Ordering::Relaxed) as usize);
    let mut page = [0u8; 4096];
    let mut now: std::collections::HashMap<usize, (u64, u64)> = Default::default();
    let mut stuck: Vec<usize> = Vec::new();
    let hash = |b: &[u8]| u64::from_le_bytes(blake3::hash(b).as_bytes()[..8].try_into().unwrap_or_default());
    let mut at = start;
    while at + 4096 <= end {
        let skip = (at < pool_end && at + 4096 > pool) || feed.cards_own.iter().any(|&(a, b)| a < at + 4096 && b > at);
        if !skip && crate::safecopy::copy_known(at as *const u8, page.as_mut_ptr(), 4096) {
            model.n[5] += 1;
            let mine = &model.bytes[at - start..at - start + 4096];
            if mine != page {
                model.n[6] += 1;
                let both = (hash(&page), hash(mine));
                if model.differed.get(&at) == Some(&both) {
                    model.n[7] += 1;
                    stuck.push(at);
                }
                now.insert(at, both);
            }
        }
        at += 4096;
    }
    model.differed = now;
    model.n[4] += 1;
    model.compares += 1;
    if model.compares % 8 == 0 {
        let n = std::mem::take(&mut model.n);
        tracing::info!(
            "the fed heap's check (LARP_FEED_SHARDS={}): {} copies ({:.1} MB) into the model, {} whose upload memory did not hold              their bytes, {} with no bytes kept; {} compares with title memory: {:.0} pages a compare, {:.1} of them differed,              {:.2} differed twice running with nothing changed (stuck){}",
            if check_mode() == 1 { "check" } else { "checklocked" },
            n[0],
            n[1] as f64 / 1048576.0,
            n[2],
            n[3],
            n[4],
            n[5] as f64 / n[4].max(1) as f64,
            n[6] as f64 / n[4].max(1) as f64,
            n[7] as f64 / n[4].max(1) as f64,
            if stuck.is_empty() {
                String::new()
            } else {
                // As runs of pages: heap offset and pages.
                let mut runs: Vec<(usize, usize)> = Vec::new();
                for &a in &stuck {
                    match runs.last_mut() {
                        Some((first, pages)) if *first + *pages * 4096 == a - start => *pages += 1,
                        _ => runs.push((a - start, 1)),
                    }
                }
                let text: Vec<String> = runs.iter().take(24).map(|(a, n)| format!("{a:#x}+{n}")).collect();
                format!("; stuck now, {} runs of pages (heap offset+pages): {}", runs.len(), text.join(" "))
            },
        );
    }
}

fn feed() -> std::sync::MutexGuard<'static, Feed> {
    // Counted for `LARP_FEED_STATS=1` ([`stats_line`]): takings, those that found it held, and
    // the time they waited. (Evening: only with that switch. The counts are one line of memory every thread
    // wrote, and the clock read cost the job threads 2 % of their time.)
    let timed = stats_on();
    if timed {
        LOCK_STATS[0].fetch_add(1, Ordering::Relaxed);
    }
    match FEED.try_lock() {
        Ok(feed) => feed,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let began = timed.then(std::time::Instant::now);
            // `LARP_FEED_SPIN=<tries>` (0 to 100000; unset: 0, as upstream): the lock is
            // tried again that many times, a pause apart, before the thread goes to sleep on it. With the
            // copies outside it (`LARP_FEED_COPY=outside`) it is held for a fraction of a microsecond, and a
            // sleep and its wake-up cost several: measured 2026-12-07, 2,500 takings a frame still slept,
            // 3.7 microseconds each.
            let mut taken = None;
            for _ in 0..spin_tries() {
                std::hint::spin_loop();
                match FEED.try_lock() {
                    Ok(feed) => {
                        taken = Some(feed);
                        break;
                    }
                    Err(std::sync::TryLockError::Poisoned(e)) => {
                        taken = Some(e.into_inner());
                        break;
                    }
                    Err(std::sync::TryLockError::WouldBlock) => {}
                }
            }
            let slept = taken.is_none();
            let feed = taken.unwrap_or_else(|| FEED.lock().unwrap_or_else(|e| e.into_inner()));
            if let Some(began) = began {
                LOCK_STATS[1].fetch_add(1, Ordering::Relaxed);
                LOCK_STATS[2].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
                if slept {
                    LOCK_STATS[7].fetch_add(1, Ordering::Relaxed);
                }
            }
            feed
        }
    }
}

/// The feed's lock since the last line: takings, takings that found it held, nanoseconds those
/// waited, nanoseconds announcements held it, nanoseconds of their copying done with it let go, nanoseconds a
/// taker of the queue waited for such copying to end, and such waits.
static LOCK_STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// `LARP_FEED_SPIN` ([`feed`]).
fn spin_tries() -> u32 {
    static TRIES: OnceLock<u32> = OnceLock::new();
    *TRIES.get_or_init(|| std::env::var("LARP_FEED_SPIN").ok().map_or(Some(2000), |v| v.trim().parse::<u32>().ok()).map_or(0, |n| n.min(100_000)))
}

/// Copies of announced bytes into upload memory under way with the feed's lock let go
/// ([`written`]). A taker of the queue waits for none, holding the lock: no such copy can begin while it is held.
static FILLING: AtomicU64 = AtomicU64::new(0);

/// `LARP_FEED_COPY=outside`: an announcement holds the feed's lock only to cut its upload
/// memory and queue its copy, and takes the bytes from title memory after letting the lock go; whoever takes
/// the queue for a submission waits until every such taking has ended ([`wait_fills`]). As upstream has it
/// (unset, or `locked`), the bytes are taken inside the lock: every thread of the title that announces (its
/// five workers that write the frame's constants, the recording threads, the render thread) then stands in one
/// line for each 30 MB a frame of copying (measured 2026-12-07 in a turn of the camera: those five threads put
/// one another to sleep 73,000 times a second, and each recording thread was asleep 12 % of the time behind
/// them).
///
/// What stays as it was: copies are queued in the order of the lock, and the copy queued last over a byte takes
/// that byte after it was queued, so after every write announced before it; a write the title makes later is
/// announced later and queued behind. What differs: a copy queued earlier may take its bytes later than one
/// queued after it, so it may hold newer bytes than it would have, never older ones than its own announcement.
fn copy_outside() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !cfg!(feature = "diagnostics") && std::env::var("LARP_FEED_COPY").map_or(true, |v| v.trim() == "outside"))
}

/// `LARP_FEED_EARLY_KB=<n>` (16 to 65536; unset or 0: off, as upstream): once that many
/// kilobytes of copies are queued, they are sent to the copy queue at once by a thread of the feed's own
/// (`Host::heap_send_early`), not held back until the next host submission takes them. A submission's lists
/// run behind every copy queued before it either way; sent only then, the copy queue starts on them while the
/// graphics queue already stands waiting (measured 2026-12-07 with LARP_CARD_TIMES: 0.8 ms a frame standing and
/// 1.5 ms turning of "a submission sent and not begun, behind a wait for the copy queue"). Sent early they run
/// while the card still draws the lists before. The order of the copies is the order they were queued in, as
/// before: each send takes all that is queued.
fn early_bytes() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    *BYTES.get_or_init(|| {
        std::env::var("LARP_FEED_EARLY_KB").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|kb| (16..=65536).contains(kb)).map_or(0, |kb| kb << 10)
    })
}

/// Bytes queued since the queue was last taken, and whether the early thread has been asked and has not run yet.
static PENDING: AtomicU64 = AtomicU64::new(0);
static EARLY_ASKED: AtomicBool = AtomicBool::new(false);
/// Early sends made since the last line ([`stats_line`]).
static EARLY_SENDS: AtomicU64 = AtomicU64::new(0);

/// An announcement queued `len` more bytes: past the threshold the early thread is woken (once until it has run).
fn queued_more(len: u64) {
    let limit = early_bytes();
    if limit == 0 {
        return;
    }
    if PENDING.fetch_add(len, Ordering::Relaxed) + len >= limit && !EARLY_ASKED.swap(true, Ordering::AcqRel) {
        static THREAD: OnceLock<Option<std::thread::Thread>> = OnceLock::new();
        let thread = THREAD.get_or_init(|| {
            std::thread::Builder::new()
                .name("larp-feed-early".into())
                .spawn(|| {
                    loop {
                        std::thread::park();
                        // (port to v1.2.6) Host::heap_send_early is not carried over (measured: no gain), so
                        // LARP_FEED_EARLY_KB wakes this thread for nothing.
                        EARLY_ASKED.store(false, Ordering::Release);
                    }
                })
                .ok()
                .map(|handle| handle.thread().clone())
        });
        if let Some(thread) = thread {
            thread.unpark();
        }
    }
}

/// Holding the feed's lock: until no copy into upload memory is under way outside it ([`FILLING`]).
fn wait_fills() {
    if FILLING.load(Ordering::Acquire) == 0 {
        return;
    }
    let began = std::time::Instant::now();
    let mut spins = 0u32;
    while FILLING.load(Ordering::Acquire) != 0 {
        spins = spins.wrapping_add(1);
        if spins % 4096 == 0 {
            std::thread::yield_now();
        } else {
            std::hint::spin_loop();
        }
    }
    LOCK_STATS[5].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
    LOCK_STATS[6].fetch_add(1, Ordering::Relaxed);
}

/// `LARP_FEED_STATS=1` ([`stats_line`], [`line`]).
fn stats_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_FEED_STATS").is_some_and(|v| v == "1"))
}

/// Nanoseconds announcements spent taking their bytes with the lock let go, per [`Event`],
/// since the last line ([`line`] with `LARP_FEED_STATS=1`).
static EVENT_NS: [AtomicU64; EVENTS] = [const { AtomicU64::new(0) }; EVENTS];

/// `LARP_FEED_HELPERS=<n>` (1 to 6; unset or 0: none, as before): threads of the feed's own that
/// share the announcements of [`written_many`] with the thread that makes them. Only with `LARP_FEED_COPY=outside`
/// (inside the lock the takings stand in one line whoever makes them).
fn helpers() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        if !copy_outside() {
            return 0;
        }
        std::env::var("LARP_FEED_HELPERS").ok().and_then(|v| v.trim().parse::<usize>().ok()).map_or(0, |n| n.min(6))
    })
}

/// The least bytes a call of [`written_many`] shares out, and the most one share of it holds.
const SHARE_LEAST: usize = 96 << 10;
const SHARE_MOST: usize = 128 << 10;

/// Ranges being announced by several threads at once ([`written_many`]): each thread takes the next and
/// announces it ([`written`]) until none is left.
struct Shared {
    ranges: Vec<(usize, usize, Event)>,
    next: std::sync::atomic::AtomicUsize,
    done: std::sync::atomic::AtomicUsize,
}

impl Shared {
    /// Announces ranges until none is left to take; how many this thread announced.
    fn work(&self) -> u64 {
        let mut n = 0;
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            let Some(&(address, len, event)) = self.ranges.get(i) else {
                return n;
            };
            written(address, len, event);
            n += 1;
            self.done.fetch_add(1, Ordering::Release);
        }
    }
}

/// What the helpers are asked to share in, while a call of [`written_many`] runs.
static SHARED: Mutex<Option<Arc<Shared>>> = Mutex::new(None);
/// Calls of [`written_many`] that were shared out, the ranges of them, those a helper announced, and the
/// nanoseconds the calls took, since the last line ([`stats_line`]).
static SHARED_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The helper threads, made at the first shared call.
fn helper_threads() -> &'static [std::thread::Thread] {
    static THREADS: OnceLock<Vec<std::thread::Thread>> = OnceLock::new();
    THREADS.get_or_init(|| {
        (0..helpers())
            .filter_map(|i| {
                std::thread::Builder::new()
                    .name(format!("larp-feed-copy {i}"))
                    .spawn(|| {
                        // Every processor of the process, whatever the thread that made this one is held to
                        // (a new thread starts with its maker's set; the main render thread may be pinned).
                        // SAFETY: plain calls on this process and this thread; the masks are locals.
                        unsafe {
                            use windows_sys::Win32::System::Threading::{
                                GetCurrentProcess, GetCurrentThread, GetProcessAffinityMask, SetThreadAffinityMask,
                            };
                            let (mut process, mut system) = (0usize, 0usize);
                            if GetProcessAffinityMask(GetCurrentProcess(), &mut process, &mut system) != 0 && process != 0 {
                                SetThreadAffinityMask(GetCurrentThread(), process);
                            }
                        }
                        loop {
                            std::thread::park();
                            let shared = SHARED.lock().unwrap_or_else(|e| e.into_inner()).clone();
                            if let Some(shared) = shared {
                                let n = shared.work();
                                SHARED_STATS[2].fetch_add(n, Ordering::Relaxed);
                            }
                        }
                    })
                    .ok()
                    .map(|handle| handle.thread().clone())
            })
            .collect()
    })
}

/// As [`written`] for each of `ranges` (title address, bytes, what announced it), which lie
/// apart from one another: with `LARP_FEED_HELPERS` the ranges are shared between this thread and the helpers, each announced
/// by whichever thread takes it, and the call returns when all are announced. So every range's bytes are taken
/// before the caller goes on, as with [`written`] one after another; what is not kept is the order the ranges'
/// copies are queued in, which says nothing between ranges that share no byte.
///
/// For the pages a batch names at its enqueue (`apps/larp` `heap_events`): the thread that enqueues takes the
/// bytes of every page the recording threads filled, one page after another (measured 2026-12-07 in a turn of
/// the camera: 1.0 ms a frame of the main render thread, a fifth of its own time, while the recording threads
/// that have just finished stand idle).
pub fn written_many(ranges: &[(usize, usize, Event)]) {
    let bytes: usize = ranges.iter().map(|r| r.1).sum();
    let helpers = helpers();
    if helpers == 0 || bytes < SHARE_LEAST || !on() {
        for &(address, len, event) in ranges {
            written(address, len, event);
        }
        return;
    }
    let began = std::time::Instant::now();
    // Shares of at most `SHARE_MOST` bytes, so that one long range is not one thread's alone.
    let mut shares = Vec::with_capacity(ranges.len() + bytes / SHARE_MOST);
    for &(address, len, event) in ranges {
        let mut at = 0;
        while at < len {
            let n = (len - at).min(SHARE_MOST);
            shares.push((address + at, n, event));
            at += n;
        }
    }
    let count = shares.len();
    let shared = Arc::new(Shared { ranges: shares, next: Default::default(), done: Default::default() });
    *SHARED.lock().unwrap_or_else(|e| e.into_inner()) = Some(shared.clone());
    // One helper for each share of work beyond this thread's own.
    let wake = helpers.min(bytes / SHARE_LEAST).min(count.saturating_sub(1));
    for thread in helper_threads().iter().take(wake) {
        thread.unpark();
    }
    shared.work();
    // A helper is still inside its last range.
    while shared.done.load(Ordering::Acquire) < count {
        std::hint::spin_loop();
    }
    *SHARED.lock().unwrap_or_else(|e| e.into_inner()) = None;
    SHARED_STATS[0].fetch_add(1, Ordering::Relaxed);
    SHARED_STATS[1].fetch_add(count as u64, Ordering::Relaxed);
    SHARED_STATS[3].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// `LARP_FEED_STATS=1`: with the frame line, what the feed's lock cost per frame.
pub(crate) fn stats_line(frames: f64) {
    let c: [u64; 8] = std::array::from_fn(|i| LOCK_STATS[i].swap(0, Ordering::Relaxed));
    let s: [u64; 4] = std::array::from_fn(|i| SHARED_STATS[i].swap(0, Ordering::Relaxed));
    if !stats_on() || frames <= 0.0 {
        return;
    }
    if helpers() != 0 {
        tracing::info!(
            "the fed heap's shared announcements per frame (LARP_FEED_HELPERS={}): {:.1} calls shared out, {:.1} shares, {:.1} of them announced by a helper, {:.3} ms in those calls",
            helpers(),
            s[0] as f64 / frames,
            s[1] as f64 / frames,
            s[2] as f64 / frames,
            s[3] as f64 / 1e6 / frames,
        );
    }
    if shards_on() {
        let t: [u64; 3] = std::array::from_fn(|i| SHARD_STATS[i].swap(0, Ordering::Relaxed));
        tracing::info!(
            "the fed heap's threads' own queues per frame (LARP_FEED_SHARDS=1): {:.0} announcements queued there, {:.1} blocks of upload memory cut, {:.2} given up idle",
            t[0] as f64 / frames,
            t[1] as f64 / frames,
            t[2] as f64 / frames,
        );
    }
    tracing::info!(
        "the fed heap's lock per frame ({}, {} tries before a sleep): taken {:.0} times, {:.0} of them found it held ({:.0} slept) and waited {:.3} ms in all; \
         announcements held it {:.3} ms and copied {:.3} ms with it let go; takers of the queue waited {:.1} times, {:.3} ms, for such copies; early sends {:.1} (LARP_FEED_EARLY_KB)",
        if copy_outside() { "LARP_FEED_COPY=outside" } else { "copies inside the lock" },
        spin_tries(),
        c[0] as f64 / frames,
        c[1] as f64 / frames,
        c[7] as f64 / frames,
        c[2] as f64 / 1e6 / frames,
        c[3] as f64 / 1e6 / frames,
        c[4] as f64 / 1e6 / frames,
        c[6] as f64 / frames,
        c[5] as f64 / 1e6 / frames,
        EARLY_SENDS.swap(0, Ordering::Relaxed) as f64 / frames,
    );
}

pub(crate) fn trim_uploads(finished: u64, now: u64) {
    let released = match FEED.try_lock() {
        Ok(mut feed) => feed.staging.trim(finished, now),
        Err(_) => return,
    };
    if !released.is_empty() {
        tracing::debug!(arenas = released.len(), "fed graphics heap: released idle upload arenas");
    }
}

/// The heap's title range `[start, end)` once its card buffer is made (0, 0
/// before): asked with no lock. Set once, under the feed's lock.
static RANGE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether copies are queued (asked at every submission).
static QUEUED: AtomicBool = AtomicBool::new(false);

/// Since the last frame line: per [`Event`], copies queued and their bytes;
/// then ranges refused (in the card's own memory) and their bytes; ranges
/// dropped before the card buffer was made and their bytes; reads of title
/// memory that faulted and went through the kernel; microseconds the
/// feed's lock was held by announcements.
static COUNTS: [AtomicU64; 2 * EVENTS + 6] = [const { AtomicU64::new(0) }; 2 * EVENTS + 6];
const REFUSED: usize = 2 * EVENTS;
const DROPPED: usize = 2 * EVENTS + 2;
const FAULTED: usize = 2 * EVENTS + 4;
const HELD_US: usize = 2 * EVENTS + 5;

fn count(at: usize, n: u64) {
    COUNTS[at].fetch_add(n, Ordering::Relaxed);
}

/// Upload buffers made for the feed since the start: arenas, buffers of
/// their own; and their bytes.
static MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`Staging`]'s note of an upload buffer made.
fn uploads_made(arena: bool, bytes: u64) {
    let i = usize::from(!arena);
    MADE[i].fetch_add(1, Ordering::Relaxed);
    MADE[2 + i].fetch_add(bytes, Ordering::Relaxed);
}

/// Copies `len` bytes of title memory at `src` into `dst` (upload memory
/// of ours). The source lies in the heap's range, which the runtime's views
/// showed whole when the card buffer was made and which stays reserved for
/// the run, so it is read where it is; a fault all the same goes to the
/// kernel's read, and a range the kernel cannot read either is zeros.
fn take(src: usize, dst: *mut u8, len: usize) {
    if crate::safecopy::copy_known(src as *const u8, dst, len) {
        return;
    }
    count(FAULTED, 1);
    // SAFETY: `dst` is mapped upload memory of `len` bytes, written only
    // by this thread under the feed's lock.
    let into = unsafe { std::slice::from_raw_parts_mut(dst, len) };
    if !crate::host::read_title(src as *const u8, into) {
        into.fill(0);
    }
}

/// Whether a consecutive queued copy `(arena, offset, at, len)` from the same
/// staging arena buffer can be coalesced into the previous entry `(prev_arena,
/// prev_offset, prev_at, prev_len, prev_pieces)` without introducing any gap.
#[inline]
fn can_coalesce_span(
    prev_arena: Option<usize>,
    prev_offset: u64,
    prev_at: u64,
    prev_len: u64,
    prev_pieces: u32,
    arena: Option<usize>,
    offset: u64,
    at: u64,
    len: u64,
) -> Option<u64> {
    if arena.is_some()
        && prev_arena == arena
        && prev_offset.checked_add(prev_len) == Some(offset)
        && prev_at.checked_add(prev_len) == Some(at)
        && prev_pieces < u32::MAX
    {
        prev_len.checked_add(len)
    } else {
        None
    }
}

impl Feed {
    /// Appends a queued copy, coalescing with the previous entry when both
    /// come from the same staging arena and touch contiguously in both upload
    /// offset and card-buffer destination.
    /// Not coalesced where threads queue on their own ([`shards_on`]): the copies are put
    /// in the order of their clocks when the queue is taken, and a joined copy would carry one clock for two. Nor
    /// with the check's side copies.
    fn push_queued(&mut self, buffer: ID3D12Resource, offset: u64, arena: Option<usize>, at: u64, len: u64, ts: u64, side: Side) {
        if side.is_none()
            && !shards_on()
            && let Some(prev) = self.queued.last_mut()
            && prev.side.is_none()
            && !prev.shard
            && prev.buffer == buffer
            && let Some(merged_len) =
                can_coalesce_span(prev.arena, prev.offset, prev.at, prev.len, prev.pieces, arena, offset, at, len)
        {
            prev.len = merged_len;
            prev.pieces += 1;
            return;
        }
        self.queued.push(Queued { buffer, offset, arena, at, len, pieces: 1, ts, shard: false, side });
        QUEUED.store(true, Ordering::Release);
    }

    /// Title bytes `[from, to)` of the heap into upload memory, and their
    /// copy queued, in this one section of the feed's lock. `made`: upload
    /// memory made for this range's [`Want`] with the lock let go, taken
    /// first; what of it is not used stays there for the caller to drop
    /// with the lock let go. `Err`: the range needs upload memory not yet
    /// made, and nothing was taken or queued.
    fn queue(&mut self, start: usize, from: usize, to: usize, made: &mut Option<Made>) -> Result<(), Want> {
        let len = (to - from) as u64;
        let Piece { buffer, offset, data, arena } = self.staging.cut_from(len, made)?;
        // With the check: taken into the model, and from there into the
        // upload memory (write-combined: not read back).
        #[cfg(feature = "diagnostics")]
        if let Some(model) = &mut self.model {
            let beside = &mut model[from - start..to - start];
            take(from, beside.as_mut_ptr(), to - from);
            // SAFETY: `data` is mapped upload memory of `to - from` bytes,
            // apart from the model.
            unsafe { std::ptr::copy_nonoverlapping(beside.as_ptr(), data, to - from) };
            self.push_queued(buffer, offset, arena, (from - start) as u64, len, clock(), None);
            return Ok(());
        }
        let ts = clock();
        let side = take_side(from, data, to - from);
        self.push_queued(buffer, offset, arena, (from - start) as u64, len, ts, side);
        Ok(())
    }
}

impl Feed {
    /// As [`Feed::queue`] without the bytes: the upload memory is cut and the copy queued, and
    /// where the bytes go is handed back for the caller to fill with the lock let go ([`written`], [`FILLING`]).
    fn reserve(&mut self, start: usize, from: usize, to: usize, made: &mut Option<Made>) -> Result<*mut u8, Want> {
        let len = (to - from) as u64;
        let Piece { buffer, offset, data, arena } = self.staging.cut_from(len, made)?;
        self.queued.push(Queued { buffer, offset, arena, at: (from - start) as u64, len, pieces: 1, ts: clock(), shard: false, side: None });
        QUEUED.store(true, Ordering::Release);
        Ok(data)
    }
}

/// No upload memory could be made for a range of the heap: it did not go
/// up (said once).
fn no_upload_memory() {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| tracing::warn!("the fed graphics heap: no upload memory; a range did not go up (said once)"));
}

/// The fed heap `shadow` (`Shadow::fed`) is made: it is registered, and its
/// whole range goes up from title memory, under the feed's lock (an
/// announcement is then either before it, and inside it, or after it, and
/// queued). Its upload memory is made first with no lock held
/// ([`Feed`]); the lock is then taken again, and if another fill came first
/// what was made is dropped with the lock let go. False if no upload memory
/// could be had for it (the heap is then not fed), or if another fill came
/// first.
pub(crate) fn fill(shadow: &Arc<Shadow>) -> bool {
    let (start, len) = shadow.span();
    let (start, end) = (start as usize, (start + len) as usize);
    let mut made: Option<Made> = None;
    loop {
        let mut feed = feed();
        if feed.heap.is_some() {
            drop(feed);
            drop(made);
            return false;
        }
        #[cfg(feature = "diagnostics")]
        if check_on() {
            feed.model = Some(vec![0; end - start]);
        }
        if let Err(want) = feed.queue(start, start, end, &mut made) {
            #[cfg(feature = "diagnostics")]
            {
                feed.model = None;
            }
            drop(feed);
            drop(made.take());
            match want.make() {
                Some(m) => {
                    made = Some(m);
                    continue;
                }
                None => {
                    no_upload_memory();
                    return false;
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        if check_on() {
            tracing::debug!(
                "the fed graphics heap's check (LARP_HEAP_CHECK=1): title memory against what went up, at each flip and at \
                 each list's submission over the ranges its binds read"
            );
        }
        feed.heap = Some(Heap { start, end, shadow: shadow.clone() });
        // (Before the range: a caller that finds the range finds the copy.)
        let _ = FED.set(shadow.clone());
        RANGE[0].store(start as u64, Ordering::Release);
        RANGE[1].store(end as u64, Ordering::Release);
        drop(feed);
        drop(made);
        tracing::info!(
            "the title's graphics heap {start:#x}+{len:#x}: one buffer in the card's memory, fed from title memory at the \
             title's announcements through the copy queue; nothing compared, nothing fetched back, no guards"
        );
        return true;
    }
}

/// The fed heap, if it holds title memory `[start, start + len)`: another
/// title buffer inside the heap's shares its copy. Lock-free via [`FED`] and
/// [`RANGE`] (set once in [`fill`] before [`RANGE`] is published).
pub(crate) fn holding(start: u64, len: u64) -> Option<Arc<Shadow>> {
    holds(start, len).then(|| FED.get().cloned()).flatten()
}

/// Whether title memory `[at, at + len)` lies in the fed heap (two loads).
pub(crate) fn holds(at: u64, len: u64) -> bool {
    let end = RANGE[1].load(Ordering::Acquire);
    end != 0 && at >= RANGE[0].load(Ordering::Acquire) && at.saturating_add(len) <= end
}

/// The fed heap's copy once its card buffer is made, with no lock: it is
/// made once and never let go (the feed holds it for the run), so what
/// is made on its buffer or answers with it needs no count of its own.
static FED: OnceLock<Arc<Shadow>> = OnceLock::new();

/// [`FED`], if title memory `[at, at + len)` lies in the fed heap.
pub(crate) fn copy_holding(at: u64, len: u64) -> Option<&'static Arc<Shadow>> {
    if !holds(at, len) {
        return None;
    }
    FED.get()
}

/// The card buffer, with the title range it is of (start, bytes), once it
/// is made. Lock-free: `fill` initializes [`FED`] and `RANGE[0]` before
/// releasing `RANGE[1]`.
pub(crate) fn card_buffer() -> Option<(ID3D12Resource, u64, u64)> {
    let end = RANGE[1].load(Ordering::Acquire);
    if end == 0 {
        return None;
    }
    let start = RANGE[0].load(Ordering::Acquire);
    let fed = FED.get()?;
    Some((fed.buffer.clone(), start, end - start))
}

const OUTSIDE_INLINE: usize = 4;

/// Stack-first storage for the disjoint pieces returned by [`outside`].
/// `cards_own` holds only frame heaps 4 and 5 (typically 2–4 ranges), so
/// announcements never heap-allocate under `FEED`.
struct OutsidePieces {
    inline: [(usize, usize); OUTSIDE_INLINE],
    inline_len: usize,
    spilled: Vec<(usize, usize)>,
}

impl OutsidePieces {
    #[inline]
    fn new() -> Self {
        Self { inline: [(0, 0); OUTSIDE_INLINE], inline_len: 0, spilled: Vec::new() }
    }

    #[inline]
    fn push(&mut self, piece: (usize, usize)) {
        if self.inline_len < OUTSIDE_INLINE {
            self.inline[self.inline_len] = piece;
            self.inline_len += 1;
        } else {
            self.spilled.push(piece);
        }
    }

    #[cfg(any(feature = "diagnostics", test))]
    fn iter(&self) -> impl Iterator<Item = &(usize, usize)> {
        self.inline[..self.inline_len].iter().chain(self.spilled.iter())
    }
}

struct OutsideIntoIter {
    inline: [(usize, usize); OUTSIDE_INLINE],
    inline_idx: usize,
    inline_len: usize,
    spilled: std::vec::IntoIter<(usize, usize)>,
}

impl Iterator for OutsideIntoIter {
    type Item = (usize, usize);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.inline_idx < self.inline_len {
            let item = self.inline[self.inline_idx];
            self.inline_idx += 1;
            Some(item)
        } else {
            self.spilled.next()
        }
    }
}

impl IntoIterator for OutsidePieces {
    type Item = (usize, usize);
    type IntoIter = OutsideIntoIter;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        OutsideIntoIter {
            inline: self.inline,
            inline_idx: 0,
            inline_len: self.inline_len,
            spilled: self.spilled.into_iter(),
        }
    }
}

/// `[from, to)` without the ranges in `skip` (sorted and apart), in order.
fn outside(from: usize, to: usize, skip: &[(usize, usize)]) -> OutsidePieces {
    let mut out = OutsidePieces::new();
    if from >= to {
        return out;
    }
    if skip.is_empty() || to <= skip[0].0 || from >= skip[skip.len() - 1].1 {
        out.push((from, to));
        return out;
    }
    let mut at = from;
    for &(a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
        if at >= to {
            break;
        }
    }
    if at < to {
        out.push((at, to));
    }
    out
}

/// These bytes of title memory, `[address, address + len)`, are final now
/// (`event`: what the title's announcement was). Cut to the heap's range:
/// their copy into the card buffer is queued, with the bytes as they are
/// now, ahead of the next host submission; what lies in the card's own
/// ranges ([`cards_own`]) is refused (counted). Before the card buffer is
/// made they are dropped (counted): its first fill carries them. Called
/// from any title thread.
///
/// Where a range needs upload memory not yet made, the feed's lock is let
/// go while it is made ([`Feed`]) and the announcement goes on from that
/// range with the lock taken again, the ranges worked out again with the
/// card's own ranges as they are then. Each range's bytes are taken and
/// its copy queued in one section of the lock, so a later copy of the same
/// bytes holds later bytes.
pub fn written(address: usize, len: usize, event: Event) {
    if len == 0 || !on() {
        return;
    }
    let end = address.saturating_add(len);
    // Outside the heap, once its range is known: no lock.
    let (start, stop) = (RANGE[0].load(Ordering::Acquire) as usize, RANGE[1].load(Ordering::Acquire) as usize);
    if stop != 0 && (address >= stop || end <= start) {
        return;
    }
    // On this thread's own queue where it is for it ([`shards_on`]).
    if stop != 0 && shards_on() {
        let (from, to) = (address.max(start), end.min(stop));
        if from >= to || written_shard(from, to, start, event) {
            return;
        }
    }
    // Where the bytes not yet queued begin, and upload memory made for the
    // range there.
    let mut at = address;
    let mut made: Option<Made> = None;
    // Whether this announcement is counted among those refused in part.
    let mut refused = false;
    // With `LARP_FEED_COPY=outside`: the pieces queued in a section of the lock whose bytes
    // are taken after it (title address, upload memory, bytes); a section's fifth piece on is taken inside.
    let out_of_lock = copy_outside() && check_mode() == 0;
    let mut fills = [(0usize, 0usize, 0usize); 4];
    // Bytes this announcement queued, for the early send ([`queued_more`]).
    let mut early = 0u64;
    loop {
        let mut filled = 0;
        let mut feed = feed();
        // (The time the lock is held and the copies take: with `LARP_FEED_STATS=1` alone.)
        let held = stats_on().then(std::time::Instant::now);
        let Some(heap) = &feed.heap else {
            drop(feed);
            drop(made);
            count(DROPPED, 1);
            count(DROPPED + 1, len as u64);
            return;
        };
        let (start, from, to) = (heap.start, at.max(heap.start), end.min(heap.end));
        // The range that wants upload memory, and where it begins.
        let mut wanted: Option<(Want, usize)> = None;
        if from < to {
            // Inside the feed's lock: with nothing of the card's own in the way (most
            // announcements) the one piece is the range itself, and no list is made on the heap for it.
            let whole = [(from, to)];
            let cut: Vec<(usize, usize)>;
            let pieces: &[(usize, usize)] = if feed.cards_own.iter().any(|&(a, b)| a < to && b > from) {
                cut = outside(from, to, &feed.cards_own).into_iter().collect();
                &cut
            } else {
                &whole
            };
            let mut kept = 0;
            for &(a, b) in pieces {
                let queued = if out_of_lock && filled < fills.len() {
                    feed.reserve(start, a, b, &mut made).map(|data| {
                        fills[filled] = (a, data as usize, b - a);
                        filled += 1;
                    })
                } else {
                    feed.queue(start, a, b, &mut made)
                };
                match queued {
                    Ok(()) => {
                        early += (b - a) as u64;
                        kept += b - a;
                        count(2 * event as usize, 1);
                        count(2 * event as usize + 1, (b - a) as u64);
                        // With the check: the differing runs this covers are stated.
                        #[cfg(feature = "diagnostics")]
                        if let Feed { follow, model: Some(model), .. } = &mut *feed {
                            follow.stated(a, b, event, model, start);
                        }
                    }
                    Err(want) => {
                        wanted = Some((want, a));
                        break;
                    }
                }
            }
            // The card's own bytes passed over in this section.
            let passed = wanted.as_ref().map_or(to, |w| w.1) - from;
            if kept < passed {
                if !refused {
                    count(REFUSED, 1);
                    refused = true;
                }
                count(REFUSED + 1, (passed - kept) as u64);
            }
        }
        // Said while the lock is still held: a taker of the queue then waits for these bytes.
        if filled != 0 {
            FILLING.fetch_add(1, Ordering::AcqRel);
        }
        drop(feed);
        if let Some(held) = held {
            let held = held.elapsed();
            count(HELD_US, held.as_micros() as u64);
            LOCK_STATS[3].fetch_add(held.as_nanos() as u64, Ordering::Relaxed);
        }
        if filled != 0 {
            let began = held.map(|_| std::time::Instant::now());
            for &(from, data, len) in &fills[..filled] {
                take(from, data as *mut u8, len);
            }
            FILLING.fetch_sub(1, Ordering::AcqRel);
            if let Some(began) = began {
                let took = began.elapsed().as_nanos() as u64;
                LOCK_STATS[4].fetch_add(took, Ordering::Relaxed);
                EVENT_NS[event as usize].fetch_add(took, Ordering::Relaxed);
            }
        }
        // Made for a range that came out otherwise: dropped unlocked.
        drop(made.take());
        if early != 0 {
            queued_more(std::mem::take(&mut early));
        }
        let Some((want, a)) = wanted else { return };
        match want.make() {
            Some(m) => made = Some(m),
            None => {
                no_upload_memory();
                return;
            }
        }
        at = a;
    }
}

/// The layer itself wrote title memory `[at, at + len)` on the CPU (a value
/// a title list writes when it has run, what a card wrote put back, a title
/// copy carried out in memory: `crate::watch::our_write`,
/// `crate::queue::Written`): what of it lies in the fed heap goes up to the
/// card buffer as an announcement does, since title memory is the truth of
/// every byte the CPU writes there.
pub(crate) fn layer_wrote(at: usize, len: usize) {
    let (start, end) = (RANGE[0].load(Ordering::Acquire) as usize, RANGE[1].load(Ordering::Acquire) as usize);
    if end != 0 && at < end && at.saturating_add(len) > start {
        written(at, len, Event::Layer);
    }
}

/// The set of title address ranges `[from, to)` the card alone writes (the
/// title's frame heaps 4 and 5) is now `ranges`: what an announcement holds
/// there is refused ([`written`]). The hooks tell it at each frame flip.
pub fn cards_own(ranges: &[(usize, usize)]) {
    let mut own: Vec<(usize, usize)> = ranges.iter().copied().filter(|&(a, b)| a < b).collect();
    own.sort_unstable();
    let mut joined: Vec<(usize, usize)> = Vec::with_capacity(own.len());
    for (a, b) in own {
        match joined.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => joined.push((a, b)),
        }
    }
    let mut feed = feed();
    if shards_on() {
        // No announcement is under way on a thread's own queue while the
        // ranges change: each is before the change or sees it.
        let _quiet = quiet();
        if feed.cards_own != joined {
            let mut own = OWN.lock().unwrap_or_else(|e| e.into_inner());
            own.0 += 1;
            own.1 = Some(Arc::new(joined.clone()));
            OWN_GEN.store(own.0, Ordering::Release);
        }
    }
    feed.cards_own = joined;
}

/// The heap's named parts are now `named` (the title's frame heaps' buffers
/// and pools, as the hooks know them): the check reports the bytes that
/// differ by them. The hooks tell it at each frame flip.
pub fn regions(named: &[Region]) {
    #[cfg(feature = "diagnostics")]
    if check_on() {
        let mut feed = feed();
        if feed.regions.len() != named.len() || feed.regions.iter().zip(named).any(|(a, b)| (a.from, a.to) != (b.from, b.to)) {
            feed.regions = named.to_vec();
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = named;
}

/// The title's frame heaps flipped (after the flip's own [`written`]
/// calls): with the check, title memory is compared with what went up, the
/// flip is counted ([`FLIPS`]), and the differing ranges of lists' reads
/// that are followed far enough are settled ([`Follow::flipped`]).
pub fn flipped() {
    #[cfg(feature = "diagnostics")]
    crate::passrec::flip();
    #[cfg(feature = "diagnostics")]
    if check_on() && on() {
        check();
        let flips = FLIPS.fetch_add(1, Ordering::Relaxed) + 1;
        let lines = feed().follow.flipped(flips);
        for line in lines {
            tracing::debug!("{line}");
        }
    }
}

/// The check's counts since the last report: flips checked, bytes that
/// differed, the 4 KiB pages they lay in, and of the bytes those in the
/// card's own ranges.
#[cfg(feature = "diagnostics")]
static CHECKED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// At a flip, with the check: title memory over the heap's range but the
/// transient pool against the model, under the feed's lock (no announcement
/// changes either meanwhile). One line when something differs: the bytes,
/// the 4 KiB pages they lie in, those in the card's own ranges, and the
/// first sixteen differing bytes with what went up and what is there now.
#[cfg(feature = "diagnostics")]
fn check() {
    const CHUNK: usize = 1 << 20;
    let feed = feed();
    let (Some(heap), Some(model)) = (&feed.heap, &feed.model) else { return };
    let transient = (TRANSIENT[0].load(Ordering::Relaxed) as usize, TRANSIENT[1].load(Ordering::Relaxed) as usize);
    // Not before the transient pool is known: its pages would be compared.
    if transient.0 >= transient.1 {
        return;
    }
    let skip = [transient];
    // The bytes that differ, by named part; the last count is of those in
    // none.
    let mut by_part = vec![0u64; feed.regions.len() + 1];
    let own = |at: usize| {
        let i = feed.cards_own.partition_point(|&(_, b)| b <= at);
        feed.cards_own.get(i).is_some_and(|&(a, _)| a <= at)
    };
    let mut now = vec![0u8; CHUNK];
    let (mut bytes, mut pages, mut in_own, mut unread) = (0u64, 0u64, 0u64, 0u64);
    let mut last_page = usize::MAX;
    // The first differing bytes: the address, what went up, what title
    // memory holds.
    let mut first: Vec<(usize, u8, u8)> = Vec::new();
    for (a, b) in outside(heap.start, heap.end, &skip) {
        let mut at = a;
        while at < b {
            let n = (b - at).min(CHUNK);
            let now = &mut now[..n];
            if !crate::safecopy::copy_known(at as *const u8, now.as_mut_ptr(), n) && !crate::host::read_title(at as *const u8, now) {
                unread += n as u64;
                at += n;
                continue;
            }
            let was = &model[at - heap.start..at - heap.start + n];
            if now != was {
                for (i, (&is, &went)) in now.iter().zip(was).enumerate().filter(|(_, (x, y))| x != y) {
                    let address = at + i;
                    bytes += 1;
                    if address >> 12 != last_page {
                        last_page = address >> 12;
                        pages += 1;
                    }
                    in_own += u64::from(own(address));
                    let part = feed.regions.iter().position(|r| (r.from..r.to).contains(&address));
                    by_part[part.unwrap_or(feed.regions.len())] += 1;
                    if first.len() < 16 {
                        first.push((address, went, is));
                    }
                }
            }
            at += n;
        }
    }
    let parts: Vec<String> = by_part
        .iter()
        .enumerate()
        .filter(|(_, n)| **n > 0)
        .map(|(i, n)| format!("{} {n}", feed.regions.get(i).map_or("elsewhere in the heap", |r| r.name)))
        .collect();
    drop(feed);
    for (c, v) in CHECKED.iter().zip([1, bytes, pages, in_own]) {
        c.fetch_add(v, Ordering::Relaxed);
    }
    if bytes > 0 || unread > 0 {
        let first: Vec<String> = first.iter().map(|(a, went, is)| format!("{a:#x} {went:02x}>{is:02x}")).collect();
        tracing::debug!(
            "the fed graphics heap at the flip: {bytes} bytes of title memory differ from what went up, in {pages} pages \
             of 4 KiB, {in_own} of them in the card's own ranges; by part: {}; the first (address, the byte that went \
             up > the byte there now) {}; {unread} bytes could not be read",
            parts.join(", "),
            first.join(", ")
        );
    }
}

/// The frame heaps' flips since the check began ([`flipped`]): the clock
/// the check measures lists and announcements by. The title records the
/// lists of frame k between the flip that begins k and the next one, and
/// states frame k's frame-heap bytes final at its write-back job (after
/// the first flip) and at the next flip's ranges.
#[cfg(feature = "diagnostics")]
static FLIPS: AtomicU64 = AtomicU64::new(0);

/// A program whose bind asked for a range: its stage and the first 8 bytes
/// of its hash, as other lines print programs.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq)]
struct Program {
    stage: &'static str,
    hash: u64,
}

#[cfg(feature = "diagnostics")]
fn program_words(program: Option<Program>) -> String {
    match program {
        Some(p) => format!("{} {:016x}", p.stage, p.hash),
        None => "no program (a bind outside a stage's roots and tables)".to_owned(),
    }
}

#[cfg(feature = "diagnostics")]
thread_local! {
    /// With the check: the program whose stage this thread binds
    /// ([`Binding`]).
    static PROGRAM: std::cell::Cell<Option<Program>> = const { std::cell::Cell::new(None) };
    /// With the check: the submission this thread prepares: its host
    /// queue ([`Submitting`], `usize::MAX` none), and whether its lists are
    /// a part a queue held behind a wait and released ([`Released`]).
    static SUBMITTING: std::cell::Cell<(usize, bool)> = const { std::cell::Cell::new((usize::MAX, false)) };
}

/// With the check, while a stage of a draw or dispatch is bound
/// (`crate::draw`, `State::bind`): the asks of the fed heap this thread
/// makes meanwhile are that stage's program's. Nothing without the check.
#[cfg(feature = "diagnostics")]
#[must_use]
pub(crate) struct Binding(Option<Option<Program>>);

#[cfg(feature = "diagnostics")]
impl Binding {
    /// The stage `stage` of the program whose hash is `hash` (as logged).
    pub(crate) fn stage(stage: &'static str, hash: &str) -> Binding {
        if !check_on() {
            return Binding(None);
        }
        let hash = hash.get(..16).and_then(|h| u64::from_str_radix(h, 16).ok()).unwrap_or(0);
        Binding(Some(PROGRAM.replace(Some(Program { stage, hash }))))
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Binding {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            PROGRAM.set(before);
        }
    }
}

/// With the check, while `Host::submit` prepares a submission on this
/// thread: the host queue its lists go to (`crate::queues`).
#[cfg(feature = "diagnostics")]
#[must_use]
pub(crate) struct Submitting(Option<usize>);

#[cfg(feature = "diagnostics")]
impl Submitting {
    pub(crate) fn to(queue: usize) -> Submitting {
        if !check_on() {
            return Submitting(None);
        }
        let (before, held) = SUBMITTING.get();
        SUBMITTING.set((queue, held));
        Submitting(Some(before))
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Submitting {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            SUBMITTING.set((before, SUBMITTING.get().1));
        }
    }
}

/// With the check, while a part a queue held behind a wait is submitted
/// (`crate::queue::release_held`): its lists are such a part.
#[cfg(feature = "diagnostics")]
#[must_use]
pub(crate) struct Released(Option<bool>);

#[cfg(feature = "diagnostics")]
impl Released {
    pub(crate) fn part() -> Released {
        if !check_on() {
            return Released(None);
        }
        let (queue, before) = SUBMITTING.get();
        SUBMITTING.set((queue, true));
        Released(Some(before))
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Released {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            SUBMITTING.set((SUBMITTING.get().0, before));
        }
    }
}

/// Who asked for a range: the bind's kind (`crate::askwhy`), and the
/// program whose bind it was.
#[cfg(feature = "diagnostics")]
type Asker = (&'static str, Option<Program>);

/// With the check: the ranges of the fed heap a list's binds read (each
/// ask of the fed heap's copy, `Shadow::refresh`), each once, compared with
/// the model at the list's submission ([`Reads::check`]). Left out: asks
/// that declare no size, asks of what the card writes (unordered views, a
/// copy's destination), asks spanning a whole copy, and asks of more than
/// [`reads::WIDEST`] bytes (a view of a pool, a frame heap or the heap
/// itself that its stage reads a part of by an index: most of it is other
/// lists' memory, some still being written), each counted. A range asked
/// for twice in a list is its first asker's.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
pub(crate) struct Reads {
    /// The first address, the bytes, and who asked.
    ranges: Vec<(u64, u64, Asker)>,
    seen: std::collections::HashSet<(u64, u64)>,
    /// [`FLIPS`] when the first range was noted: the frame the list's
    /// binds were recorded in.
    recorded: u64,
}

/// The reads' counts since the last report: ranges compared and their
/// bytes; ranges that differed, their differing bytes, and of the ranges
/// those in the transient pool; asks left out for no size, for their kind;
/// ranges cut for the card's own memory; ranges that could not be read;
/// asks left out for their width.
#[cfg(feature = "diagnostics")]
static READS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
#[cfg(feature = "diagnostics")]
mod reads {
    pub(super) const RANGES: usize = 0;
    pub(super) const BYTES: usize = 1;
    pub(super) const DIFFER: usize = 2;
    pub(super) const DIFFER_BYTES: usize = 3;
    pub(super) const DIFFER_TRANSIENT: usize = 4;
    pub(super) const NO_SIZE: usize = 5;
    pub(super) const KIND: usize = 6;
    pub(super) const OWN: usize = 7;
    pub(super) const UNREAD: usize = 8;
    pub(super) const WIDE: usize = 9;
    /// The bytes of the widest ask compared.
    pub(super) const WIDEST: u64 = 1 << 20;
    /// The differing ranges said in full between two reports, at most:
    /// this many for each part of the heap, none of them said before (the
    /// ranges of a run's start do not use up the world's).
    pub(super) const SAID_MOST: u32 = 8;
    /// And in a whole run, at most: each differing range is looked for
    /// among those said.
    pub(super) const SAID_IN_ALL: usize = 1024;
    /// The readers the report names, the most differing ranges first.
    pub(super) const READERS_SAID: usize = 16;
}

/// The list being submitted, for the check ([`Reads::check`]): its host
/// queue (`usize::MAX`: not known), whether it is a part a queue held and
/// released, its submission's number (`crate::host::started`), and
/// [`FLIPS`] when its binds were recorded.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct Sent {
    queue: usize,
    held: bool,
    number: u64,
    recorded: u64,
}

/// A reader of a differing range in the tally: who asked, the heap's part,
/// the host queue, whether the list was a released part, and whether it was
/// submitted after a flip that followed the recording of its binds.
#[cfg(feature = "diagnostics")]
type ReaderKey = (Asker, &'static str, usize, bool, bool);

/// The differing ranges and their differing bytes since the last report, by
/// reader.
#[cfg(feature = "diagnostics")]
static READS_BY: Mutex<Vec<(ReaderKey, (u64, u64))>> = Mutex::new(Vec::new());

/// The differing ranges said in full so far (their first address and
/// bytes), and how many of each part of the heap since the last report
/// ([`reads::SAID_MOST`]).
#[cfg(feature = "diagnostics")]
type Said = (Vec<(usize, usize)>, Vec<(&'static str, u32)>);
#[cfg(feature = "diagnostics")]
static READS_SAID: Mutex<Said> = Mutex::new((Vec::new(), Vec::new()));

/// Whether the differing range `[a, b)` in `part` is to be said in full:
/// not said before, and its part's count not full.
#[cfg(feature = "diagnostics")]
fn say(a: usize, b: usize, part: &'static str) -> bool {
    let mut said = READS_SAID.lock().unwrap_or_else(|e| e.into_inner());
    let (ranges, parts) = &mut *said;
    if ranges.len() >= reads::SAID_IN_ALL || ranges.contains(&(a, b - a)) {
        return false;
    }
    let at = match parts.iter().position(|(p, _)| *p == part) {
        Some(at) => at,
        None => {
            parts.push((part, 0));
            parts.len() - 1
        }
    };
    if parts[at].1 >= reads::SAID_MOST {
        return false;
    }
    parts[at].1 += 1;
    ranges.push((a, b - a));
    true
}

#[cfg(feature = "diagnostics")]
impl Reads {
    /// A bind asks for `len` bytes at title address `address` of the fed
    /// heap (cut to the heap's end), by `ask`, for the program this thread
    /// binds ([`Binding`]).
    pub(crate) fn note(&mut self, address: u64, len: u64, ask: crate::askwhy::Ask) {
        use crate::askwhy::Who;
        if matches!(ask.who(), Who::RootUav | Who::TableUav | Who::CopyDest | Who::HeapViews | Who::RtWhole) {
            READS[reads::KIND].fetch_add(1, Ordering::Relaxed);
            return;
        }
        let Some(declared) = ask.declared() else {
            READS[reads::NO_SIZE].fetch_add(1, Ordering::Relaxed);
            return;
        };
        let len = len.min(declared);
        if len > reads::WIDEST {
            READS[reads::WIDE].fetch_add(1, Ordering::Relaxed);
            return;
        }
        if len != 0 && self.seen.insert((address, len)) {
            if self.ranges.is_empty() {
                self.recorded = FLIPS.load(Ordering::Relaxed);
            }
            self.ranges.push((address, len, (ask.who_words(), PROGRAM.get())));
        }
    }

    /// At the list's submission, before the copies queued are sent: each
    /// range's bytes in title memory against the model, the submission
    /// as this thread prepares it ([`Submitting`], [`Released`]).
    pub(crate) fn check(&mut self) {
        if !self.ranges.is_empty() {
            let (queue, held) = SUBMITTING.get();
            compare(&self.ranges, Sent { queue, held, number: crate::host::started(), recorded: self.recorded });
        }
        self.ranges.clear();
        self.seen.clear();
    }

    /// At the list's reset.
    pub(crate) fn reuse(&mut self) {
        use crate::host::Reuse;
        self.ranges.reuse();
        self.seen.reuse();
    }
}

/// Differing bytes less than this far apart are one run.
#[cfg(feature = "diagnostics")]
const RUN_GAP: usize = 16;
/// The runs of a differing range said and followed, at most: its first.
#[cfg(feature = "diagnostics")]
const RUNS: usize = 8;
/// The bytes of title memory kept from a run's start at the submission,
/// against which an announcement's are held ([`Stated::same`]).
#[cfg(feature = "diagnostics")]
const SAMPLE: usize = 16;
/// The flips after a submission over which its differing ranges are
/// followed: as many as a frame heap has buffers at most, so a range of a
/// frame heap is not followed into its buffer's next frame.
#[cfg(feature = "diagnostics")]
const FOLLOW_FLIPS: u64 = 3;
/// The differing ranges followed at once, at most; more are counted.
#[cfg(feature = "diagnostics")]
const FOLLOW_MOST: usize = 4096;

/// An announcement ([`written`]) that covered the first byte of a run of
/// differing bytes after the list's submission.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct Stated {
    event: Event,
    /// Whether the list's flight had landed (`crate::host::finished`).
    landed: bool,
    /// Flips between the submission and the announcement.
    flips: u64,
    /// Whether the announcement carried, from the run's start, the bytes
    /// title memory held at the submission: the bytes the list was sent
    /// beside are the ones the title stated final then.
    same: bool,
}

/// A run of differing bytes of a followed range: title memory `[from, to)`,
/// the first [`SAMPLE`] bytes from `from` at the submission (`n` of them),
/// and the first announcement that covered `from`.
#[cfg(feature = "diagnostics")]
struct Run {
    from: usize,
    to: usize,
    now: [u8; SAMPLE],
    n: u8,
    stated: Option<Stated>,
}

/// A differing range of a list's reads, followed from the list's
/// submission until each of its runs is stated or [`FOLLOW_FLIPS`] flips
/// have passed.
#[cfg(feature = "diagnostics")]
struct Followed {
    /// Its number in the lines.
    id: u64,
    /// Whether the range was said in full: its outcome is said too.
    said: bool,
    /// Title memory `[at, at + len)`, in the heap's part `part`.
    at: usize,
    len: usize,
    part: &'static str,
    asker: Asker,
    sent: Sent,
    /// [`FLIPS`] at the submission.
    flip: u64,
    runs: Vec<Run>,
    /// The range's runs beyond those followed.
    more: u32,
}

#[cfg(feature = "diagnostics")]
impl Followed {
    /// The line said when a range said in full is settled.
    fn line(&self) -> String {
        let stated = self.runs.iter().filter(|r| r.stated.is_some()).count();
        let runs: Vec<String> = self
            .runs
            .iter()
            .map(|r| {
                let place = format!("+{:#x} ({} bytes)", r.from - self.at, r.to - r.from);
                match r.stated {
                    None => format!("{place}: not stated"),
                    Some(s) => format!(
                        "{place}: {} {} {} flips after the submission, {} bytes",
                        s.event.words(),
                        if s.landed { "after its flight landed," } else { "before its flight landed," },
                        s.flips,
                        if s.same { "the same" } else { "other" },
                    ),
                }
            })
            .collect();
        format!(
            "the fed graphics heap's range {} ({:#x} bytes at {:#x} in {}, read by a {} of {}, submission {}) followed to the \
             title's statements: {stated} of its first {} runs of differing bytes (of {}) stated by the flip {FOLLOW_FLIPS} \
             after the submission: {}",
            self.id,
            self.len,
            self.at,
            self.part,
            self.asker.0,
            program_words(self.asker.1),
            self.sent.number,
            self.runs.len(),
            self.runs.len() + self.more as usize,
            runs.join(", "),
        )
    }
}

/// The outcome of a settled range, by its first run: stated before the
/// list's flight landed (the same bytes, other bytes), after it landed and
/// before the next flip (same, other), by flip [`FOLLOW_FLIPS`] (same,
/// other), or not by then.
#[cfg(feature = "diagnostics")]
const OUTCOMES: usize = 7;

#[cfg(feature = "diagnostics")]
fn outcome(stated: Option<Stated>) -> usize {
    match stated {
        Some(s) if !s.landed => usize::from(!s.same),
        Some(s) if s.flips == 0 => 2 + usize::from(!s.same),
        Some(s) => 4 + usize::from(!s.same),
        None => 6,
    }
}

/// The ranges settled since the last report, by the heap's part, whether
/// the list was submitted after a flip that followed its recording, and
/// whether it was a released part ([`outcome`]); and the differing ranges
/// not followed ([`FOLLOW_MOST`]).
#[cfg(feature = "diagnostics")]
type OutcomeKey = (&'static str, bool, bool);
#[cfg(feature = "diagnostics")]
static SETTLED: Mutex<Vec<(OutcomeKey, [u64; OUTCOMES])>> = Mutex::new(Vec::new());
#[cfg(feature = "diagnostics")]
static UNFOLLOWED: AtomicU64 = AtomicU64::new(0);

/// The differing ranges being followed, under the feed's lock: a range is
/// added at its list's submission ([`compare`]), every announcement queued
/// marks the runs whose first byte it covers ([`Follow::stated`]), and at
/// each flip the ranges whose runs are all stated, or whose
/// [`FOLLOW_FLIPS`] flips have passed, are settled ([`Follow::flipped`]).
#[cfg(feature = "diagnostics")]
struct Follow {
    ranges: Vec<Followed>,
    /// Each followed run's first byte, its range's place in `ranges` and
    /// its place in that range's runs; sorted by the first byte when
    /// `sorted`.
    index: Vec<(usize, u32, u8)>,
    sorted: bool,
    next: u64,
}

#[cfg(feature = "diagnostics")]
impl Follow {
    const fn new() -> Follow {
        Follow { ranges: Vec::new(), index: Vec::new(), sorted: true, next: 0 }
    }

    /// A differing range `[at, at + now.len())` of a list's reads at its
    /// submission: `runs` its first runs of differing bytes (offsets from
    /// `at`), `more` the others, `now` title memory over it. Its number,
    /// unless [`FOLLOW_MOST`] are followed already.
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        at: usize,
        now: &[u8],
        part: &'static str,
        asker: Asker,
        sent: Sent,
        runs: &[(usize, usize)],
        more: u32,
        said: bool,
    ) -> Option<u64> {
        if self.ranges.len() >= FOLLOW_MOST {
            UNFOLLOWED.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let id = self.next;
        self.next += 1;
        let place = self.ranges.len() as u32;
        let index = &mut self.index;
        let runs = runs
            .iter()
            .enumerate()
            .map(|(k, &(from, to))| {
                let n = SAMPLE.min(now.len() - from);
                let mut sample = [0; SAMPLE];
                sample[..n].copy_from_slice(&now[from..from + n]);
                index.push((at + from, place, k as u8));
                Run { from: at + from, to: at + to, now: sample, n: n as u8, stated: None }
            })
            .collect();
        self.sorted = false;
        self.ranges.push(Followed {
            id,
            said,
            at,
            len: now.len(),
            part,
            asker,
            sent,
            flip: FLIPS.load(Ordering::Relaxed),
            runs,
            more,
        });
        Some(id)
    }

    /// An announcement `event` of `[from, to)` was queued, its bytes now in
    /// `model` (the heap's from `start`): each followed run whose first
    /// byte it covers and that nothing stated yet is stated by it.
    fn stated(&mut self, from: usize, to: usize, event: Event, model: &[u8], start: usize) {
        if self.index.is_empty() {
            return;
        }
        if !self.sorted {
            self.index.sort_unstable_by_key(|r| r.0);
            self.sorted = true;
        }
        let Follow { ranges, index, .. } = self;
        let (flips, finished) = (FLIPS.load(Ordering::Relaxed), crate::host::finished());
        let first = index.partition_point(|r| r.0 < from);
        for &(at, place, k) in index[first..].iter().take_while(|r| r.0 < to) {
            let range = &mut ranges[place as usize];
            let run = &mut range.runs[usize::from(k)];
            if run.stated.is_some() {
                continue;
            }
            let n = usize::from(run.n).min(to - at);
            run.stated = Some(Stated {
                event,
                landed: finished >= range.sent.number,
                flips: flips.saturating_sub(range.flip),
                same: model[at - start..at - start + n] == run.now[..n],
            });
        }
    }

    /// Flip `now` ([`FLIPS`]): the ranges whose runs are all stated, or
    /// whose [`FOLLOW_FLIPS`] flips have passed, are settled and counted;
    /// the lines of those said in full come back.
    fn flipped(&mut self, now: u64) -> Vec<String> {
        let mut lines = Vec::new();
        let before = self.ranges.len();
        let mut settled = SETTLED.lock().unwrap_or_else(|e| e.into_inner());
        self.ranges.retain(|r| {
            if now < r.flip + FOLLOW_FLIPS && r.runs.iter().any(|run| run.stated.is_none()) {
                return true;
            }
            let key = (r.part, r.flip > r.sent.recorded, r.sent.held);
            let at = match settled.iter().position(|(k, _)| *k == key) {
                Some(at) => at,
                None => {
                    settled.push((key, [0; OUTCOMES]));
                    settled.len() - 1
                }
            };
            settled[at].1[outcome(r.runs.first().and_then(|run| run.stated))] += 1;
            if r.said {
                lines.push(r.line());
            }
            false
        });
        if self.ranges.len() != before {
            self.index.clear();
            for (place, r) in self.ranges.iter().enumerate() {
                for (k, run) in r.runs.iter().enumerate() {
                    self.index.push((run.from, place as u32, k as u8));
                }
            }
            self.sorted = false;
        }
        lines
    }
}

/// The ranges a list being submitted reads in the fed heap (the first
/// address, the bytes, who asked), outside the card's own: title memory now
/// against the model, under the feed's lock (every announcement so far is
/// in the model, and its copy goes ahead of the submission). A range that
/// differs is counted by its reader ([`ReaderKey`]), followed ([`Follow`]),
/// and the first [`reads::SAID_MOST`] apart ones of each part since the
/// last report are said with
/// the list's submission, the runs of differing bytes, and sixteen bytes of
/// both from the first that differs.
#[cfg(feature = "diagnostics")]
fn compare(ranges: &[(u64, u64, Asker)], sent: Sent) {
    let add = |at: usize, n: u64| {
        READS[at].fetch_add(n, Ordering::Relaxed);
    };
    let mut feed = feed();
    let Feed { heap, model, follow, cards_own, regions, .. } = &mut *feed;
    let (Some(heap), Some(model)) = (heap.as_ref(), model.as_ref()) else { return };
    let transient = (TRANSIENT[0].load(Ordering::Relaxed) as usize, TRANSIENT[1].load(Ordering::Relaxed) as usize);
    let late = FLIPS.load(Ordering::Relaxed).saturating_sub(sent.recorded);
    let mut now: Vec<u8> = Vec::new();
    for &(address, len, asker) in ranges {
        let (from, to) = ((address as usize).max(heap.start), (address.saturating_add(len) as usize).min(heap.end));
        if from >= to {
            continue;
        }
        let pieces = outside(from, to, cards_own.as_slice());
        if pieces.iter().map(|&(a, b)| b - a).sum::<usize>() < to - from {
            add(reads::OWN, 1);
        }
        for (a, b) in pieces {
            now.resize(b - a, 0);
            if !crate::safecopy::copy_known(a as *const u8, now.as_mut_ptr(), b - a) && !crate::host::read_title(a as *const u8, &mut now) {
                add(reads::UNREAD, 1);
                continue;
            }
            add(reads::RANGES, 1);
            add(reads::BYTES, (b - a) as u64);
            let went = &model[a - heap.start..b - heap.start];
            if now.as_slice() == went {
                continue;
            }
            // The differing bytes, and their runs (offsets from `a`): the
            // first [`RUNS`] kept, the others counted.
            let mut runs: Vec<(usize, usize)> = Vec::new();
            let (mut differing, mut more, mut end, mut kept) = (0u64, 0u32, None::<usize>, false);
            for (i, _) in now.iter().zip(went).enumerate().filter(|(_, (x, y))| x != y) {
                differing += 1;
                if end.is_some_and(|e| i < e + RUN_GAP) {
                    if kept && let Some(run) = runs.last_mut() {
                        run.1 = i + 1;
                    }
                } else {
                    kept = runs.len() < RUNS;
                    if kept {
                        runs.push((i, i + 1));
                    } else {
                        more += 1;
                    }
                }
                end = Some(i + 1);
            }
            let first = runs.first().map_or(0, |r| r.0);
            let in_transient = (transient.0..transient.1).contains(&a);
            let part = if in_transient {
                "the transient pool"
            } else {
                regions.iter().find(|r| (r.from..r.to).contains(&a)).map_or("elsewhere in the heap", |r| r.name)
            };
            add(reads::DIFFER, 1);
            add(reads::DIFFER_BYTES, differing);
            add(reads::DIFFER_TRANSIENT, u64::from(in_transient));
            {
                let key = (asker, part, sent.queue, sent.held, late > 0);
                let mut by = READS_BY.lock().unwrap_or_else(|e| e.into_inner());
                match by.iter_mut().find(|(k, _)| *k == key) {
                    Some((_, n)) => {
                        n.0 += 1;
                        n.1 += differing;
                    }
                    None => by.push((key, (1, differing))),
                }
            }
            let said = say(a, b, part);
            let id = follow.add(a, &now, part, asker, sent, &runs, more, said);
            if said {
                let hex = |bytes: &[u8]| bytes[first..bytes.len().min(first + 16)].iter().map(|b| format!("{b:02x}")).collect::<String>();
                let places: Vec<String> = runs.iter().map(|&(x, y)| format!("+{x:#x} ({} bytes)", y - x)).collect();
                tracing::warn!(
                    "the fed graphics heap at a list's submission (frame {}, submission {} to the {} queue{}, {late} flips after \
                     its binds were recorded): the {:#x} bytes at {a:#x} in {part} that a {} of {} reads differ from what \
                     went up in {differing} bytes, in {} runs (bytes under {RUN_GAP} apart are one run), the first {}; at \
                     +{first:#x}: went up {}, there now {}; the ask was {len:#x} bytes at {address:#x}; {}",
                    crate::frame::current(),
                    sent.number,
                    queue_words(sent.queue),
                    if sent.held { ", a part held behind a wait and released" } else { "" },
                    b - a,
                    asker.0,
                    program_words(asker.1),
                    runs.len() + more as usize,
                    places.join(", "),
                    hex(went),
                    hex(&now),
                    match id {
                        Some(id) => format!("followed as range {id}"),
                        None => format!("not followed ({FOLLOW_MOST} are)"),
                    },
                );
            }
        }
    }
}

/// A host queue's name for the check's lines.
#[cfg(feature = "diagnostics")]
fn queue_words(queue: usize) -> &'static str {
    if queue == usize::MAX { "unknown" } else { crate::queues::name(queue) }
}

/// The diagnostics report's lines of the check ([`CHECKED`], [`READS`],
/// [`SETTLED`]), per frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    if !check_on() {
        return;
    }
    let [flips, bytes, pages, own] = CHECKED.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::debug!(
        "the fed graphics heap's check per frame: {flips:.2} flips checked, {bytes:.0} bytes of title memory differing \
         from what went up, in {pages:.1} pages of 4 KiB, {own:.0} of the bytes in the card's own ranges"
    );
    let r = READS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    let mut by = std::mem::take(&mut *READS_BY.lock().unwrap_or_else(|e| e.into_inner()));
    by.sort_unstable_by_key(|&(_, (ranges, _))| std::cmp::Reverse(ranges));
    let (named, rest) = by.split_at(by.len().min(reads::READERS_SAID));
    let mut readers: Vec<String> = named
        .iter()
        .map(|&(((who, program), part, queue, held, late), (ranges, bytes))| {
            format!(
                "a {who} of {} in {part}, {} queue{}{}: {ranges} ({bytes} bytes)",
                program_words(program),
                queue_words(queue),
                if held { ", released parts" } else { "" },
                if late { ", submitted after a flip since their recording" } else { "" },
            )
        })
        .collect();
    if !rest.is_empty() {
        readers.push(format!(
            "{} other readers: {} ({} bytes)",
            rest.len(),
            rest.iter().map(|(_, (n, _))| n).sum::<u64>(),
            rest.iter().map(|(_, (_, b))| b).sum::<u64>()
        ));
    }
    tracing::debug!(
        "the fed graphics heap's reads at lists' submissions per frame: {:.1} ranges ({:.2} MB) of binds compared with \
         what went up, {:.2} differing ({:.1} bytes), {:.2} of them in the transient pool; not compared: {:.1} asks with \
         no size, {:.1} of what the card writes or of a whole copy, {:.1} wider than {} bytes, {:.2} ranges cut for the \
         card's own memory, {:.2} not readable; differing since the last line, by reader (ranges, not per frame): [{}]; \
         said in full since the start {} (at most {} apart ones of each part between two lines)",
        r[reads::RANGES],
        r[reads::BYTES] / 1e6,
        r[reads::DIFFER],
        r[reads::DIFFER_BYTES],
        r[reads::DIFFER_TRANSIENT],
        r[reads::NO_SIZE],
        r[reads::KIND],
        r[reads::WIDE],
        reads::WIDEST,
        r[reads::OWN],
        r[reads::UNREAD],
        readers.join(", "),
        READS_SAID.lock().unwrap_or_else(|e| e.into_inner()).0.len(),
        reads::SAID_MOST,
    );
    READS_SAID.lock().unwrap_or_else(|e| e.into_inner()).1.clear();
    let settled = std::mem::take(&mut *SETTLED.lock().unwrap_or_else(|e| e.into_inner()));
    let settled: Vec<String> = settled
        .iter()
        .map(|&((part, late, held), n)| {
            format!(
                "{part}, lists submitted {}{}: before their flights landed {}/{}, after and before the next flip {}/{}, by \
                 flip {FOLLOW_FLIPS} {}/{}, not stated {}",
                if late { "after a flip since their recording" } else { "in the frame they were recorded in" },
                if held { ", released parts" } else { "" },
                n[0],
                n[1],
                n[2],
                n[3],
                n[4],
                n[5],
                n[6],
            )
        })
        .collect();
    tracing::debug!(
        "the fed graphics heap's differing ranges settled since the last line (ranges, not per frame), by the first \
         announcement after the submission that covered the first byte of their first run of differing bytes, the \
         same/other bytes as title memory held there at the submission: [{}]; {} differing ranges not followed",
        settled.join("; "),
        UNFOLLOWED.swap(0, Ordering::Relaxed),
    );
}

/// For the frame line, when the heap is fed: per frame, the copies queued
/// and their megabytes by [`Event`], the ranges refused and dropped, and
/// the microseconds announcements held the feed's lock. (What the copy
/// queue was sent, and the submissions put behind it: `crate::host`
/// `copy_line`.)
pub(crate) fn line(frames: f64) {
    let c: [u64; 2 * EVENTS + 6] = std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    if !made() {
        return;
    }
    let n = |v: u64| v as f64 / frames;
    let mb = |v: u64| v as f64 / 1e6 / frames;
    let e = |event: Event| (n(c[2 * event as usize]), mb(c[2 * event as usize + 1]));
    let [w, f, r, k, t, m, p, i, l] = [
        Event::WriteBack,
        Event::Flip,
        Event::TransientRelease,
        Event::TransientKick,
        Event::TransientRetired,
        Event::Material,
        Event::RecordPool,
        Event::InstanceLists,
        Event::Layer,
    ]
    .map(e);
    // `LARP_FEED_STATS=1`: the same counts in a release build's log (whose filter stops at
    // info), with the milliseconds a frame each kind's bytes took to take with the lock let go.
    let ns: [u64; EVENTS] = std::array::from_fn(|i| EVENT_NS[i].swap(0, Ordering::Relaxed));
    if stats_on() {
        let ms = |event: Event| ns[event as usize] as f64 / 1e6 / frames;
        tracing::info!(
            "the fed heap's announcements per frame, copies (MB, ms taking the bytes): cache write-backs {:.1} ({:.2}, {:.3}); the frame heaps' flip \
             {:.1} ({:.2}, {:.3}); transient releases {:.1} ({:.2}, {:.3}); transient kicks {:.1} ({:.2}, {:.3}); retired transient pages at an \
             enqueue {:.1} ({:.2}, {:.3}); material constants {:.1} ({:.2}, {:.3}); record pool {:.1} ({:.2}, {:.3}); instance lists {:.1} ({:.2}, {:.3}); \
             writes of ours {:.1} ({:.2}, {:.3}); refused {:.2} ({:.3} MB)",
            w.0, w.1, ms(Event::WriteBack),
            f.0, f.1, ms(Event::Flip),
            r.0, r.1, ms(Event::TransientRelease),
            k.0, k.1, ms(Event::TransientKick),
            t.0, t.1, ms(Event::TransientRetired),
            m.0, m.1, ms(Event::Material),
            p.0, p.1, ms(Event::RecordPool),
            i.0, i.1, ms(Event::InstanceLists),
            l.0, l.1, ms(Event::Layer),
            n(c[REFUSED]),
            mb(c[REFUSED + 1]),
        );
    }
    tracing::debug!(
        "the fed graphics heap per frame: copies queued (MB) at cache write-backs {:.1} ({:.2}), the frame heaps' flip \
         {:.1} ({:.2}), transient releases {:.1} ({:.2}), transient kicks {:.1} ({:.2}), retired transient pages still held at an \
         enqueue {:.1} ({:.2}), the material constants {:.1} \
         ({:.2}), the record pool {:.1} ({:.2}), views' instance lists {:.1} ({:.2}), writes of ours {:.1} ({:.2}); ranges refused in the card's own \
         memory {:.2} ({:.3} MB), dropped before \
         the card buffer was made {:.2} ({:.3} MB); the feed's lock held by announcements {:.0} microseconds; reads of \
         title memory that faulted {:.2}",
        w.0,
        w.1,
        f.0,
        f.1,
        r.0,
        r.1,
        k.0,
        k.1,
        t.0,
        t.1,
        m.0,
        m.1,
        p.0,
        p.1,
        i.0,
        i.1,
        l.0,
        l.1,
        n(c[REFUSED]),
        mb(c[REFUSED + 1]),
        n(c[DROPPED]),
        mb(c[DROPPED + 1]),
        n(c[HELD_US]),
        n(c[FAULTED]),
    );
    lie_line(frames);
}

/// How the copies of the sends since the last line lie in the card buffer
/// ([`lie`]): sends, their copies; of the copies, sorted by where they go
/// in their send and each held against the furthest byte those before it
/// reach, those that begin before it, at it (and of these, those whose
/// upload piece also begins where that copy's ends), within [`LIE_NEAR`]
/// bytes behind it and those bytes, within [`LIE_CLOSE`] and those bytes,
/// and further.
static LIE: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
const LIE_NEAR: u64 = 64;
const LIE_CLOSE: u64 = 4096;

/// Counts how the copies of one send lie in the card buffer ([`LIE`]), for
/// what fewer and larger copies could be: copies that touch are one copy
/// if their upload pieces touch as well; copies with a gap between are one
/// only by a copy that writes the gap too.
fn lie(queued: &[Queued]) {
    let mut order: Vec<&Queued> = queued.iter().collect();
    order.sort_unstable_by_key(|q| q.at);
    let mut counts = [0u64; 10];
    (counts[0], counts[1]) = (1, order.len() as u64);
    // The copy before that reaches furthest.
    let mut reach: Option<&Queued> = None;
    for q in order {
        if let Some(r) = reach {
            let end = r.at + r.len;
            match q.at.checked_sub(end) {
                None => counts[2] += 1,
                Some(0) => {
                    counts[3] += 1;
                    counts[4] += u64::from(q.buffer == r.buffer && q.offset == r.offset + r.len);
                }
                Some(gap) if gap <= LIE_NEAR => (counts[5], counts[6]) = (counts[5] + 1, counts[6] + gap),
                Some(gap) if gap <= LIE_CLOSE => (counts[7], counts[8]) = (counts[7] + 1, counts[8] + gap),
                Some(_) => counts[9] += 1,
            }
            if q.at + q.len <= end {
                continue;
            }
        }
        reach = Some(q);
    }
    for (sum, n) in LIE.iter().zip(counts) {
        sum.fetch_add(n, Ordering::Relaxed);
    }
}

/// Behind [`line`], where sends were counted ([`lie`]).
fn lie_line(frames: f64) {
    let c = LIE.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    if c[0] == 0.0 {
        return;
    }
    tracing::info!(
        "the fed graphics heap's copies by where they lie (LARP_CARD_TIMES), per frame: {:.1} sends of {:.1} copies; sorted by where they go in their send, each against the furthest byte those before it reach: {:.1} begin          before it, {:.1} at it ({:.1} of them with their upload pieces touching too), {:.1} within {LIE_NEAR} bytes          behind it ({:.0} bytes between), {:.1} within {LIE_CLOSE} ({:.1} KB between), {:.1} further; the first of          each send and those further make {:.1} blocks",
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        c[5],
        c[6],
        c[7],
        c[8] / 1e3,
        c[9],
        c[0] + c[9],
    );
}

/// Whether copies wait for a submission ([`send`]).
pub(crate) fn queued() -> bool {
    QUEUED.load(Ordering::Acquire)
}

/// Invokes `on_taken(arena)` once per original staging cut represented by
/// `queued` (accounting for coalesced [`Queued::pieces`]).
fn take_queued_pieces<T>(
    queued: &[T],
    mut arena_and_pieces: impl FnMut(&T) -> (Option<usize>, u32),
    mut on_taken: impl FnMut(Option<usize>),
) {
    for q in queued {
        let (arena, pieces) = arena_and_pieces(q);
        for _ in 0..pieces {
            on_taken(arena);
        }
    }
}

/// Drains queued fed-heap copies for submission `number` so `Host::submit`
/// can batch them with disjoint `small_send` copies in one `copy_send` call.
pub(crate) fn take_for_send(number: u64) -> Option<(Vec<Queued>, ID3D12Resource)> {
    let (queued, buffer) = {
        let mut feed = feed();
        wait_fills();
        PENDING.store(0, Ordering::Relaxed);
        QUEUED.store(false, Ordering::Release);
        drain_shards(&mut feed, number);
        check_taken(&mut feed);
        if feed.queued.is_empty() {
            return None;
        }
        let queued = std::mem::take(&mut feed.queued);
        take_queued_pieces(&queued, |q| (q.arena, if q.shard { 0 } else { q.pieces }), |arena| feed.staging.taken(arena, number));
        let heap = feed.heap.as_ref()?;
        (queued, heap.shadow.buffer.clone())
    };
    if crate::cardzones::times() {
        lie(&queued);
    }
    Some((queued, buffer))
}

/// Ahead of host submission `number`'s lists: every copy queued so far goes
/// to the copy queue (`Host::copy_send`), in the order queued, the staging
/// pieces taken by `number`. The submission's queue goes behind them where
/// its lists are sent (`Host::behind_copies`).
pub(crate) fn send(host: &crate::host::Host, number: u64) {
    let (queued, buffer) = {
        let mut feed = feed();
        wait_fills();
        PENDING.store(0, Ordering::Relaxed);
        QUEUED.store(false, Ordering::Release);
        drain_shards(&mut feed, number);
        check_taken(&mut feed);
        if feed.queued.is_empty() {
            return;
        }
        let queued = std::mem::take(&mut feed.queued);
        take_queued_pieces(&queued, |q| (q.arena, if q.shard { 0 } else { q.pieces }), |arena| feed.staging.taken(arena, number));
        let Some(heap) = &feed.heap else { return };
        (queued, heap.shadow.buffer.clone())
    };
    if crate::cardzones::times() {
        lie(&queued);
    }
    // Borrow both destination (`&buffer`) and source (`&q.buffer`) via `CopyRef`
    // so `copy_send_refs` performs zero per-copy COM AddRef/Release traffic.
    let copies: Vec<CopyRef<'_>> = queued
        .iter()
        .map(|q| CopyRef {
            class: CopyClass::Heap,
            to: &buffer,
            from: &q.buffer,
            offset: q.offset,
            at: q.at,
            len: q.len,
        })
        .collect();
    host.copy_send_refs(number, &copies);
    // A buffer of its own is kept until this submission has finished (its
    // queue ran behind the copy); an arena's piece by its arena.
    // By the submission's number, not "every submission running now": an early send
    // (`Host::heap_send_early`) may come with none running, and its copies have not run then.
    for q in queued {
        if q.arena.is_none() {
            crate::host::retire_behind(number, q.buffer);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn old_outside(from: usize, to: usize, skip: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut at = from;
        for &(a, b) in skip.iter().filter(|&&(a, b)| a < to && b > from) {
            if a > at {
                out.push((at, a));
            }
            at = at.max(b);
        }
        if at < to {
            out.push((at, to));
        }
        out
    }

    #[test]
    fn outside_stack_first_matches_reference_and_avoids_heap_alloc() {
        // Common no-overlap fast path: 0 heap allocation.
        let skip = [(0x1000, 0x2000), (0x5000, 0x6000)];
        let pieces = outside(0x2000, 0x5000, &skip);
        assert_eq!(pieces.spilled.capacity(), 0);
        assert_eq!(pieces.into_iter().collect::<Vec<_>>(), vec![(0x2000, 0x5000)]);

        // Empty range or fully skipped range.
        assert!(outside(0x1200, 0x1800, &skip).into_iter().collect::<Vec<_>>().is_empty());
        assert!(outside(0x3000, 0x3000, &skip).into_iter().collect::<Vec<_>>().is_empty());

        // Spill past OUTSIDE_INLINE (7 disjoint pieces).
        let many_skip: Vec<(usize, usize)> = (0..6).map(|i| (100 + i * 20, 110 + i * 20)).collect();
        let got: Vec<_> = outside(90, 230, &many_skip).into_iter().collect();
        let expected = old_outside(90, 230, &many_skip);
        assert_eq!(got, expected);
        assert_eq!(got.len(), 7);

        // Randomized equivalence over 500 cases.
        let mut seed = 0xCAFE_BABE_1357_2468u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..500 {
            let mut skip = Vec::new();
            let mut cur = (next() % 40) as usize;
            let n = (next() % 10) as usize;
            for _ in 0..n {
                let len = 1 + (next() % 20) as usize;
                skip.push((cur, cur + len));
                cur += len + 1 + (next() % 20) as usize;
            }
            let from = (next() % 250) as usize;
            let to = from + (next() % 200) as usize;
            let pieces = outside(from, to, &skip);
            let got: Vec<_> = pieces.iter().copied().collect();
            let got_into: Vec<_> = pieces.into_iter().collect();
            let expected = old_outside(from, to, &skip);
            assert_eq!(got, expected, "from={from} to={to} skip={skip:?}");
            assert_eq!(got_into, expected);
        }
    }

    #[test]
    fn coalesce_span_merges_only_contiguous_arena_copies_and_tracks_pieces() {
        // Touching arena cuts merge cleanly.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(0), 256, 1280, 512), Some(768));
        // Non-16-aligned previous length -> next staging cut padded, offset does not touch -> no merge.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 20, 1, Some(0), 32, 1044, 16), None);
        // Destination gap -> no merge (never overwrites gap bytes).
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(0), 256, 1280 + 64, 256), None);
        // Overlapping / out-of-order destination -> no merge.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(0), 256, 1024, 256), None);
        // Different staging arena -> no merge.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(1), 256, 1280, 256), None);
        // Standalone upload buffer (`arena: None`) -> never merged (each must retire separately).
        assert_eq!(can_coalesce_span(None, 0, 1024, 256, 1, None, 256, 1280, 256), None);
        // Piece count saturation guard.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, u32::MAX, Some(0), 256, 1280, 256), None);

        // Simulate a stream of cuts and verify total `pieces` equals total cuts (preserving Staging::waiting).
        struct FakeQueued {
            arena: Option<usize>,
            offset: u64,
            at: u64,
            len: u64,
            pieces: u32,
        }
        let mut q: Vec<FakeQueued> = Vec::new();
        let mut staging_offset = 0u64;
        let mut total_cuts = 0u32;
        for i in 0..200u64 {
            let len: u64 = if i % 11 == 0 { 20 } else { 256 };
            let at = if i % 25 == 0 { i * 1024 } else { q.last().map_or(0, |p| p.at + p.len) };
            let offset = staging_offset;
            staging_offset += len.next_multiple_of(16);
            total_cuts += 1;
            if let Some(prev) = q.last_mut()
                && let Some(merged_len) =
                    can_coalesce_span(prev.arena, prev.offset, prev.at, prev.len, prev.pieces, Some(0), offset, at, len)
            {
                prev.len = merged_len;
                prev.pieces += 1;
            } else {
                q.push(FakeQueued { arena: Some(0), offset, at, len, pieces: 1 });
            }
        }
        assert!(q.len() < 40, "expected substantial coalescing, got {} entries from 200 cuts", q.len());
        assert_eq!(q.iter().map(|e| e.pieces).sum::<u32>(), total_cuts);
    }

    #[test]
    fn staging_taken_decremented_once_per_coalesced_cut() {
        // Mirrors `Staging::cut_current` (+1 waiting per cut) and `Staging::taken`
        // (-1 waiting per call) across 2 arenas plus standalone (`arena: None`) cuts,
        // exercising the exact `take_queued_pieces` drain helper used by `take_for_send` and `send`.
        struct Entry {
            arena: Option<usize>,
            offset: u64,
            at: u64,
            len: u64,
            pieces: u32,
        }

        let mut waiting = [0u32; 2];
        let mut cuts_per_arena = [0u32; 2];
        let mut standalone_cuts = 0u32;
        let mut arena_off = [0u64; 2];
        let mut queued: Vec<Entry> = Vec::new();

        let mut push_cut = |arena: Option<usize>, at: u64, len: u64| {
            let offset = match arena {
                Some(i) => {
                    waiting[i] += 1;
                    cuts_per_arena[i] += 1;
                    let off = arena_off[i];
                    arena_off[i] += len.max(1).next_multiple_of(16);
                    off
                }
                None => {
                    standalone_cuts += 1;
                    0
                }
            };
            if let Some(prev) = queued.last_mut()
                && let Some(merged_len) =
                    can_coalesce_span(prev.arena, prev.offset, prev.at, prev.len, prev.pieces, arena, offset, at, len)
            {
                prev.len = merged_len;
                prev.pieces += 1;
            } else {
                queued.push(Entry { arena, offset, at, len, pieces: 1 });
            }
        };

        // 5 contiguous cuts in arena 0 -> coalesced into 1 entry with pieces == 5.
        for i in 0..5u64 {
            push_cut(Some(0), 0x1000 + i * 256, 256);
        }
        // Standalone cut (`arena: None`) -> never merges.
        push_cut(None, 0x1500, 256);
        // 4 contiguous cuts in arena 1 -> coalesced into 1 entry with pieces == 4.
        for i in 0..4u64 {
            push_cut(Some(1), 0x4000 + i * 512, 512);
        }
        // Non-16-aligned tail merges into the preceding aligned run, while the cut
        // AFTER it (offset padded to 16 bytes) does NOT merge across the 12-byte pad.
        push_cut(Some(1), 0x4800, 20);
        push_cut(Some(1), 0x4814, 64);

        assert_eq!(queued.len(), 4);
        assert_eq!(queued[0].pieces, 5);
        assert_eq!(queued[1].pieces, 1);
        assert_eq!(queued[2].pieces, 5);
        assert_eq!(queued[3].pieces, 1);
        assert_eq!(waiting, [5, 6]);

        let mut taken_per_arena = [0u32; 2];
        let mut taken_none = 0u32;
        take_queued_pieces(
            &queued,
            |e| (e.arena, e.pieces),
            |arena| match arena {
                Some(i) => {
                    assert!(waiting[i] > 0, "Staging::taken underflow on arena {i}");
                    waiting[i] -= 1;
                    taken_per_arena[i] += 1;
                }
                None => taken_none += 1,
            },
        );
        assert_eq!(waiting, [0, 0]);
        assert_eq!(taken_per_arena, cuts_per_arena);
        assert_eq!(taken_none, standalone_cuts);
    }

    #[test]
    fn queued_mirror_concurrent_append_and_drain_never_hides_nonempty_queue() {
        use std::sync::atomic::AtomicUsize;

        // Mirrors the exact `FEED` + `QUEUED` protocol:
        // - Producers hold mutex, either coalesce into `last_mut()` or push and
        //   set `flag.store(true, Release)` only when transitioning empty -> non-empty.
        // - Drainers gate on `flag.load(Acquire)`, take mutex, store `flag.store(false, Release)`,
        //   and drain via `mem::take`.
        struct MockFeed {
            flag: AtomicBool,
            queue: Mutex<Vec<(u64, u64, u32)>>, // (at, len, pieces)
        }

        let feed = Arc::new(MockFeed { flag: AtomicBool::new(false), queue: Mutex::new(Vec::new()) });
        let stop = Arc::new(AtomicBool::new(false));
        let drained_pieces = Arc::new(AtomicUsize::new(0));

        const PRODUCERS: usize = 4;
        const ITEMS_PER_PRODUCER: usize = 4_000;

        let mut consumers = Vec::new();
        for _ in 0..2 {
            let f = Arc::clone(&feed);
            let stop = Arc::clone(&stop);
            let drained = Arc::clone(&drained_pieces);
            consumers.push(std::thread::spawn(move || {
                while !stop.load(Ordering::Acquire) {
                    if f.flag.load(Ordering::Acquire) {
                        let batch = {
                            let mut q = f.queue.lock().unwrap();
                            f.flag.store(false, Ordering::Release);
                            if q.is_empty() {
                                continue;
                            }
                            std::mem::take(&mut *q)
                        };
                        let pieces: usize = batch.iter().map(|&(_, _, p)| p as usize).sum();
                        drained.fetch_add(pieces, Ordering::Relaxed);
                    } else {
                        std::thread::yield_now();
                    }
                }
            }));
        }

        let mut producers = Vec::new();
        for tid in 0..PRODUCERS {
            let f = Arc::clone(&feed);
            producers.push(std::thread::spawn(move || {
                for i in 0..ITEMS_PER_PRODUCER {
                    let mut q = f.queue.lock().unwrap();
                    let at = ((tid * ITEMS_PER_PRODUCER + i) as u64) * 256;
                    // Exercise both the coalescing branch (no flag write) and the empty -> non-empty branch.
                    if let Some(prev) = q.last_mut()
                        && prev.0 + prev.1 == at
                    {
                        prev.1 += 256;
                        prev.2 += 1;
                    } else {
                        let was_empty = q.is_empty();
                        q.push((at, 256, 1));
                        if was_empty {
                            f.flag.store(true, Ordering::Release);
                        }
                    }
                }
            }));
        }

        for p in producers {
            p.join().unwrap();
        }
        stop.store(true, Ordering::Release);
        for c in consumers {
            c.join().unwrap();
        }

        // One final check using ONLY the `QUEUED` mirror: if anything remained in the queue,
        // `flag` MUST be true (never hidden behind `false`).
        if feed.flag.load(Ordering::Acquire) {
            let batch = {
                let mut q = feed.queue.lock().unwrap();
                feed.flag.store(false, Ordering::Release);
                std::mem::take(&mut *q)
            };
            let pieces: usize = batch.iter().map(|&(_, _, p)| p as usize).sum();
            drained_pieces.fetch_add(pieces, Ordering::Relaxed);
        }

        assert!(
            feed.queue.lock().unwrap().is_empty(),
            "non-empty queue was hidden behind QUEUED == false"
        );
        assert!(!feed.flag.load(Ordering::Acquire));
        assert_eq!(drained_pieces.load(Ordering::Relaxed), PRODUCERS * ITEMS_PER_PRODUCER);
    }

    #[test]
    #[ignore = "manual release benchmark"]
    fn benchmark_heapfeed_outside_and_coalesce() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1. outside() on 4 cards_own ranges x 2,000,000 announcements.
        const ANNOUNCE: usize = 2_000_000;
        let skip = [(0x10_0000, 0x20_0000), (0x40_0000, 0x50_0000), (0x80_0000, 0x90_0000), (0xC0_0000, 0xD0_0000)];
        let ranges = [(0x25_0000, 0x25_1000), (0x35_0000, 0x45_0000), (0x01_0000, 0x02_0000), (0xE0_0000, 0xE1_0000)];

        let t0 = Instant::now();
        let mut old_bytes = 0usize;
        for i in 0..ANNOUNCE {
            let (from, to) = ranges[i & 3];
            for (a, b) in old_outside(black_box(from), black_box(to), black_box(&skip)) {
                old_bytes += b - a;
            }
        }
        let old_outside_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let mut new_bytes = 0usize;
        for i in 0..ANNOUNCE {
            let (from, to) = ranges[i & 3];
            for (a, b) in outside(black_box(from), black_box(to), black_box(&skip)) {
                new_bytes += b - a;
            }
        }
        let new_outside_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(old_bytes, new_bytes);

        println!(
            "heapfeed outside() ({ANNOUNCE} announcements, 4 cards_own ranges): old={old_outside_ms:.2} ms -> new={new_outside_ms:.2} ms ({:.2}x)",
            old_outside_ms / new_outside_ms
        );
    }
}
