//! the unpacked bytes of zlib requests from files, kept
//! in memory (`LARP_DSTORAGE_RAM_MB=<megabytes>`, nothing without it).
//!
//! Why: the title drops streamed resources the moment they leave its view
//! and reads them again when they come back (measured at the home balcony:
//! standing, the same six reads every nine frames, 94 MB a second unpacked;
//! turning, 480 MB a second of which 93 % was read within the two seconds
//! before). The console unpacks in hardware; here every read is a file read
//! and an inflate on a worker. A read whose file (path, size, time), offset
//! and sizes are those of one kept is a copy from memory instead.
//!
//! The least recently used go when the limit is passed. A request of over
//! an eighth of the limit is not kept. Only zlib alone: BCPack requests
//! have the store on disk (`super::store`), plain reads nothing to save.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

/// What decides a request's unpacked bytes: the file's path hash, size and
/// time, the offset, the packed size and the unpacked size.
pub(super) type Key = (u64, u64, u64, u64, u32, u32);

struct Cache {
    /// The bytes and the stamp of their last use.
    map: HashMap<Key, (Arc<[u8]>, u64)>,
    /// By stamp of last use, oldest first.
    order: BTreeMap<u64, Key>,
    bytes: u64,
    stamp: u64,
    said: std::time::Instant,
}

static CACHE: Mutex<Option<Cache>> = Mutex::new(None);
/// Since the last line: hits and their bytes, reads kept and their bytes,
/// entries let go and their bytes.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// The limit in bytes (0: off).
fn limit() -> u64 {
    static LIMIT: OnceLock<u64> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        let mb = std::env::var("LARP_DSTORAGE_RAM_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0);
        if mb != 0 {
            tracing::info!(mb, "dstorage: unpacked zlib reads are kept in memory (LARP_DSTORAGE_RAM_MB) and read again from there");
        }
        mb << 20
    })
}

pub(super) fn on() -> bool {
    limit() != 0
}

fn line(c: &mut Cache) {
    if c.said.elapsed().as_secs() < 10 {
        return;
    }
    let secs = c.said.elapsed().as_secs_f64();
    c.said = std::time::Instant::now();
    let n = COUNTS.each_ref().map(|a| a.swap(0, Relaxed));
    let mb = |b: u64| b as f64 / 1048576.0;
    tracing::info!(
        "dstorage memory cache: {} reads kept, {:.0} MB of {:.0}; a second over the last {secs:.0} s: read from memory {:.0} \
         ({:.1} MB), unpacked and kept {:.0} ({:.1} MB), let go {:.0} ({:.1} MB)",
        c.map.len(),
        mb(c.bytes),
        mb(limit()),
        n[0] as f64 / secs,
        mb(n[1]) / secs,
        n[2] as f64 / secs,
        mb(n[3]) / secs,
        n[4] as f64 / secs,
        mb(n[5]) / secs,
    );
}

/// The unpacked bytes of the request `key` names, if kept.
pub(super) fn get(key: &Key) -> Option<Arc<[u8]>> {
    let mut guard = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let c = guard.as_mut()?;
    c.stamp += 1;
    let stamp = c.stamp;
    let (bytes, old) = {
        let (bytes, last) = c.map.get_mut(key)?;
        let old = std::mem::replace(last, stamp);
        (bytes.clone(), old)
    };
    c.order.remove(&old);
    c.order.insert(stamp, *key);
    COUNTS[0].fetch_add(1, Relaxed);
    COUNTS[1].fetch_add(bytes.len() as u64, Relaxed);
    line(c);
    Some(bytes)
}

/// Keeps `bytes`, the request's unpacked bytes, under `key`.
pub(super) fn put(key: Key, bytes: &[u8]) {
    let len = bytes.len() as u64;
    if len == 0 || len > limit() / 8 {
        return;
    }
    // Copied before the lock is taken.
    let data: Arc<[u8]> = Arc::from(bytes);
    let mut guard = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let c = guard.get_or_insert_with(|| Cache {
        map: HashMap::new(),
        order: BTreeMap::new(),
        bytes: 0,
        stamp: 0,
        said: std::time::Instant::now(),
    });
    if c.map.contains_key(&key) {
        return;
    }
    c.stamp += 1;
    let stamp = c.stamp;
    c.map.insert(key, (data, stamp));
    c.order.insert(stamp, key);
    c.bytes += len;
    COUNTS[2].fetch_add(1, Relaxed);
    COUNTS[3].fetch_add(len, Relaxed);
    while c.bytes > limit() {
        let Some((_, oldest)) = c.order.pop_first() else {
            break;
        };
        if let Some((gone, _)) = c.map.remove(&oldest) {
            c.bytes -= gone.len() as u64;
            COUNTS[4].fetch_add(1, Relaxed);
            COUNTS[5].fetch_add(gone.len() as u64, Relaxed);
        }
    }
    line(c);
}
