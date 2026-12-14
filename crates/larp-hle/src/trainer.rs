//! (from coasting's trainer of 2026-12-04) A single-player trainer: find a value in the title's memory (money, health) the way a memory
//! scanner does, then set it or hold it. Driven by a small command file the Lab writes (`LARP_TRAINER_FILE=<path>`),
//! read again every 200 ms by a thread of ours inside the process; results go to `<path>.out`.
//!
//! The command file:
//!   `cmd <n> scan <i32|i64|f32> <value>`   every place holding the value: a new candidate list
//!   `cmd <n> next <value>`                  keep the candidates that hold it now
//!   `cmd <n> changed|same|inc|dec`          keep those that changed / did not / went up / went down since last look
//!   `cmd <n> list`                          the first candidates and their values
//!   `cmd <n> set <0xaddr> <i32|i64|f32> <value>`   one write
//!   `cmd <n> setall <value>`                every listed place written (64 at most)
//!   `hold <0xaddr> <i32|i64|f32> <value>`   (any number of lines) written again every 100 ms while listed
//!   `cmd <n> mark`                          (for values that cannot be named: a position) every
//!                                           page of the plain regions is remembered by a hash
//!   `cmd <n> moved <lo> <hi>`               a new f32 candidate list: every float of magnitude lo..hi in the pages
//!                                           that differ from the `mark` (stand still, mark, walk, moved)
//!   `cmd <n> moved i32 <lo> <hi>`           the same for whole numbers (a hidden score)
//!   `cmd <n> vec3`                          keep the candidates that begin three in a row (x, y, z)
//!   `cmd <n> list <count>`                  as `list`, that many
//!   `cmd <n> setvec <0xaddr> <x> <y> <z>`   three floats written at once
//! A command runs once, when its number `<n>` changes.
//!
//! Reads go through ReadProcessMemory (a page that cannot be read fails, it does not fault). Write-combined and
//! uncached regions (card memory mapped for the CPU: some MB/s to read) are never scanned, nor images (code), and a
//! region that reads slowly is left after its first slow MB. Writes are plain stores as the title's own (its memory is
//! the layer's to watch; plain stores behave as the title's own), and
//! only into committed read-write pages, checked just before.

#[cfg(windows)]
mod imp {
    use std::time::{Duration, Instant};

    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_IMAGE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE, PAGE_GUARD, PAGE_NOACCESS, PAGE_NOCACHE,
        PAGE_READWRITE, PAGE_WRITECOMBINE, VirtualQuery,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Kind {
        I32,
        I64,
        F32,
    }

    impl Kind {
        fn parse(s: &str) -> Option<Self> {
            match s {
                "i32" => Some(Self::I32),
                "i64" => Some(Self::I64),
                "f32" => Some(Self::F32),
                _ => None,
            }
        }
        fn size(self) -> usize {
            if self == Self::I64 { 8 } else { 4 }
        }
        /// The value at `b` (little-endian, `size()` bytes) as f64.
        fn get(self, b: &[u8]) -> f64 {
            match self {
                Self::I32 => i32::from_le_bytes(b[..4].try_into().unwrap()) as f64,
                Self::I64 => i64::from_le_bytes(b[..8].try_into().unwrap()) as f64,
                Self::F32 => f32::from_le_bytes(b[..4].try_into().unwrap()) as f64,
            }
        }
        fn bytes(self, v: f64) -> Vec<u8> {
            match self {
                Self::I32 => (v as i32).to_le_bytes().to_vec(),
                Self::I64 => (v as i64).to_le_bytes().to_vec(),
                Self::F32 => (v as f32).to_le_bytes().to_vec(),
            }
        }
        fn same(self, a: f64, b: f64) -> bool {
            if self == Self::F32 { (a - b).abs() <= 0.01_f64.max(b.abs() * 1e-5) } else { a == b }
        }
    }

    fn read(at: usize, n: usize) -> Option<Vec<u8>> {
        let mut v = vec![0u8; n];
        // SAFETY: the kernel copies at most `n` bytes into `v`, and fails where there is nothing to read.
        let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), at as *const _, v.as_mut_ptr().cast(), n, std::ptr::null_mut()) };
        (ok != 0).then_some(v)
    }

    fn query(at: usize) -> Option<MEMORY_BASIC_INFORMATION> {
        // SAFETY: a plain query; `info` is ours.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let got = unsafe { VirtualQuery(at as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
        (got != 0).then_some(info)
    }

    /// Committed, readable, plain (not image, not write-combined / uncached / guarded) regions: (base, size).
    fn regions() -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut at = 0x1_0000usize;
        while at < 0x7fff_ffff_0000 {
            let Some(info) = query(at) else { break };
            let (base, size) = (info.BaseAddress as usize, info.RegionSize);
            if size == 0 {
                break;
            }
            let p = info.Protect;
            let readable = p & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE) != 0;
            if info.State == MEM_COMMIT
                && info.Type != MEM_IMAGE
                && readable
                && p & (PAGE_GUARD | PAGE_NOACCESS | PAGE_NOCACHE | PAGE_WRITECOMBINE) == 0
            {
                out.push((base, size));
            }
            at = base + size;
        }
        out
    }

    fn writable(at: usize, n: usize) -> bool {
        query(at).is_some_and(|i| {
            i.State == MEM_COMMIT
                && i.Protect & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE) != 0
                && i.Protect & (PAGE_GUARD | PAGE_NOACCESS) == 0
                && at + n <= i.BaseAddress as usize + i.RegionSize
        })
    }

    fn store(at: usize, bytes: &[u8]) -> bool {
        if !writable(at, bytes.len()) {
            return false;
        }
        for (i, b) in bytes.iter().enumerate() {
            // SAFETY: committed read-write memory of this process, checked just above; the title's write watch
            // takes the first store to a watched page as it does the title's own.
            unsafe { std::ptr::write_volatile((at + i) as *mut u8, *b) };
        }
        true
    }

    struct State {
        kind: Kind,
        /// (address, value at the last look)
        cands: Vec<(usize, f64)>,
    }

    /// A page's bytes as one number (FNV over its 64-bit words).
    fn page_hash(page: &[u8]) -> u64 {
        page.chunks_exact(8).fold(0xcbf2_9ce4_8422_2325u64, |h, w| (h ^ u64::from_le_bytes(w.try_into().unwrap())).wrapping_mul(0x0100_0000_01b3))
    }

    /// Calls `each` with every 4 KiB page of the plain regions (its address and bytes); slow regions are left as
    /// [`scan`] leaves them. Returns the bytes read.
    fn pages(mut each: impl FnMut(usize, &[u8])) -> usize {
        let mut scanned = 0;
        for (base, size) in regions() {
            let mut at = base;
            while at < base + size {
                let n = (base + size - at).min(1 << 20);
                let t = Instant::now();
                if let Some(chunk) = read(at, n) {
                    scanned += n;
                    for (i, page) in chunk.chunks_exact(4096).enumerate() {
                        each(at + i * 4096, page);
                    }
                    if t.elapsed() > Duration::from_millis(40) {
                        break;
                    }
                }
                at += n;
            }
        }
        scanned
    }

    /// Every aligned place in the plain regions holding `value`.
    fn scan(kind: Kind, value: f64, log: &mut Vec<String>) -> Vec<(usize, f64)> {
        let began = Instant::now();
        let step = kind.size();
        let (mut found, mut scanned, mut skipped) = (Vec::new(), 0usize, 0usize);
        let target = kind.bytes(value);
        for (base, size) in regions() {
            let mut at = base;
            while at < base + size {
                let n = (base + size - at).min(1 << 20);
                let t = Instant::now();
                let Some(chunk) = read(at, n) else {
                    at += n;
                    continue;
                };
                scanned += n;
                if kind == Kind::F32 {
                    for (i, w) in chunk.chunks_exact(4).enumerate() {
                        let v = kind.get(w);
                        if kind.same(v, value) {
                            found.push((at + i * 4, v));
                        }
                    }
                } else {
                    for (i, w) in chunk.chunks_exact(step).enumerate() {
                        if w == target.as_slice() {
                            found.push((at + i * step, value));
                        }
                    }
                }
                if t.elapsed() > Duration::from_millis(40) {
                    // A slow region (card memory, swapped out): left.
                    skipped += base + size - at - n;
                    break;
                }
                if found.len() > 20_000_000 {
                    log.push("too many places hold that value (over 20 million): pick a rarer value".into());
                    return found;
                }
                at += n;
            }
        }
        log.push(format!(
            "scanned {:.1} GB in {:.1} s ({:.1} GB of slow regions skipped): {} places hold {value}",
            scanned as f64 / 1e9,
            began.elapsed().as_secs_f64(),
            skipped as f64 / 1e9,
            found.len()
        ));
        found
    }

    fn refresh(st: &mut State) -> Vec<(usize, Option<f64>, f64)> {
        let size = st.kind.size();
        st.cands.iter().map(|&(a, old)| (a, read(a, size).map(|b| st.kind.get(&b)), old)).collect()
    }

    fn run(cmd: &[&str], st: &mut Option<State>, log: &mut Vec<String>) {
        thread_local! {
            static MARK: std::cell::RefCell<std::collections::HashMap<usize, u64>> = std::cell::RefCell::new(Default::default());
        }
        match cmd {
            ["mark"] => {
                let began = Instant::now();
                let mut marks = std::collections::HashMap::new();
                let scanned = pages(|at, page| {
                    marks.insert(at, page_hash(page));
                });
                log.push(format!("mark: {} pages ({:.1} GB) remembered in {:.1} s", marks.len(), scanned as f64 / 1e9, began.elapsed().as_secs_f64()));
                MARK.with(|m| *m.borrow_mut() = marks);
            }
            // `moved i32 <lo> <hi>`: the same for whole numbers (a hidden score that only a
            // notification tells of: mark, wait for the notification, `moved i32 1 100000`, then narrow with
            // same / inc / dec over the next ones).
            ["moved", rest @ ..] if matches!(rest.len(), 2 | 3) => {
                let (kind, lo, hi) = match rest {
                    [k, lo, hi] => (Kind::parse(k), *lo, *hi),
                    [lo, hi] => (Some(Kind::F32), *lo, *hi),
                    _ => (None, "", ""),
                };
                let (Some(kind), Ok(lo), Ok(hi)) = (kind.filter(|k| *k != Kind::I64), lo.parse::<f64>(), hi.parse::<f64>()) else {
                    log.push("moved: expected [i32|f32] <lo> <hi>".into());
                    return;
                };
                let began = Instant::now();
                let mut found: Vec<(usize, f64)> = Vec::new();
                let (mut differ, mut full) = (0usize, false);
                MARK.with(|m| {
                    let marks = m.borrow();
                    if marks.is_empty() {
                        log.push("moved: no mark yet".into());
                        return;
                    }
                    pages(|at, page| {
                        if full || marks.get(&at) == Some(&page_hash(page)) {
                            return;
                        }
                        differ += 1;
                        for (i, w) in page.chunks_exact(4).enumerate() {
                            let v = kind.get(w);
                            if v.is_finite() && v.abs() >= lo && v.abs() <= hi {
                                found.push((at + i * 4, v));
                            }
                        }
                        full = found.len() > 30_000_000;
                    });
                });
                log.push(format!(
                    "moved: {differ} pages differ from the mark; {} values of magnitude {lo}..{hi} in them{} ({:.1} s)",
                    found.len(),
                    if full { " (STOPPED at 30 million: narrow the range)" } else { "" },
                    began.elapsed().as_secs_f64()
                ));
                *st = Some(State { kind, cands: found });
            }
            ["vec3"] => {
                let Some(s) = st.as_mut() else {
                    log.push("no scan yet".into());
                    return;
                };
                let have: std::collections::HashSet<usize> = s.cands.iter().map(|c| c.0).collect();
                let before = s.cands.len();
                s.cands.retain(|&(a, _)| have.contains(&(a + 4)) && have.contains(&(a + 8)));
                log.push(format!("vec3: {before} -> {} places that begin three in a row", s.cands.len()));
            }
            ["list", count] => {
                let (Some(s), Ok(count)) = (st.as_mut(), count.parse::<usize>()) else {
                    log.push("list: expected a count, after a scan".into());
                    return;
                };
                let rows = refresh(s);
                log.push(format!("{} places ({:?}):", rows.len(), s.kind));
                for (a, now, _) in rows.iter().take(count.min(100)) {
                    let next = |d: usize| read(a + d, 4).map_or(f64::NAN, |b| Kind::F32.get(&b));
                    log.push(format!("  {a:#x} = {} (then {:.3}, {:.3})", now.map_or("(unreadable)".into(), |v| format!("{v:.3}")), next(4), next(8)));
                }
            }
            ["setvec", a, x, y, z] => {
                let (Ok(addr), Ok(x), Ok(y), Ok(z)) =
                    (usize::from_str_radix(a.trim_start_matches("0x"), 16), x.parse::<f32>(), y.parse::<f32>(), z.parse::<f32>())
                else {
                    log.push("setvec: expected <0xaddr> <x> <y> <z>".into());
                    return;
                };
                let mut bytes = Vec::with_capacity(12);
                for v in [x, y, z] {
                    bytes.extend(v.to_le_bytes());
                }
                let ok = store(addr, &bytes);
                tracing::warn!(address = format_args!("{addr:#x}"), x, y, z, ok, "trainer: three floats written");
                log.push(format!("setvec {addr:#x} = {x} {y} {z}: {}", if ok { "done" } else { "REFUSED (not writable memory)" }));
            }
            ["scan", k, v] => {
                let (Some(kind), Ok(value)) = (Kind::parse(k), v.parse::<f64>()) else {
                    log.push(format!("scan: expected <i32|i64|f32> <value>, got {k} {v}"));
                    return;
                };
                *st = Some(State { kind, cands: scan(kind, value, log) });
            }
            [what @ ("next" | "changed" | "same" | "inc" | "dec"), rest @ ..] => {
                let Some(s) = st.as_mut() else {
                    log.push("no scan yet".into());
                    return;
                };
                let want = rest.first().and_then(|v| v.parse::<f64>().ok());
                if *what == "next" && want.is_none() {
                    log.push("next: expected a value".into());
                    return;
                }
                let before = s.cands.len();
                let kind = s.kind;
                s.cands = refresh(s)
                    .into_iter()
                    .filter_map(|(a, now, old)| {
                        let now = now?;
                        let keep = match *what {
                            "next" => kind.same(now, want.unwrap()),
                            "changed" => !kind.same(now, old),
                            "same" => kind.same(now, old),
                            "inc" => now > old,
                            _ => now < old,
                        };
                        keep.then_some((a, now))
                    })
                    .collect();
                log.push(format!("{what}{}: {before} -> {} places", want.map(|v| format!(" {v}")).unwrap_or_default(), s.cands.len()));
            }
            ["list"] => {
                let Some(s) = st.as_mut() else {
                    log.push("no scan yet".into());
                    return;
                };
                let rows = refresh(s);
                log.push(format!("{} places ({:?}):", rows.len(), s.kind));
                for (a, now, _) in rows.iter().take(40) {
                    log.push(format!("  {a:#x} = {}", now.map_or("(unreadable)".into(), |v| format!("{v}"))));
                }
            }
            ["set", a, k, v] => {
                let (Ok(addr), Some(kind), Ok(value)) =
                    (usize::from_str_radix(a.trim_start_matches("0x"), 16), Kind::parse(k), v.parse::<f64>())
                else {
                    log.push(format!("set: expected <0xaddr> <i32|i64|f32> <value>, got {a} {k} {v}"));
                    return;
                };
                let ok = store(addr, &kind.bytes(value));
                tracing::warn!(address = format_args!("{addr:#x}"), value, ok, "trainer: a value written");
                log.push(format!("set {addr:#x} = {value}: {}", if ok { "done" } else { "REFUSED (not writable memory)" }));
            }
            // Every place of the list at once (the wallet is kept in several): at most 64.
            ["setall", v] => {
                let (Some(s), Ok(value)) = (st.as_mut(), v.parse::<f64>()) else {
                    log.push("setall: expected a value, after a scan".into());
                    return;
                };
                if s.cands.len() > 64 {
                    log.push(format!("setall: {} places is too many (64 at most): narrow the list first", s.cands.len()));
                    return;
                }
                let bytes = s.kind.bytes(value);
                let mut done = 0;
                for (a, old) in &mut s.cands {
                    if store(*a, &bytes) {
                        done += 1;
                        *old = value;
                    }
                }
                tracing::warn!(value, done, of = s.cands.len(), "trainer: every listed place written");
                log.push(format!("setall {value}: {done} of {} places written", s.cands.len()));
            }
            other => log.push(format!("unknown command: {}", other.join(" "))),
        }
    }

    pub(super) fn start() {
        let Some(path) = std::env::var_os("LARP_TRAINER_FILE") else { return };
        let path = std::path::PathBuf::from(path);
        let out = {
            let mut p = path.clone().into_os_string();
            p.push(".out");
            std::path::PathBuf::from(p)
        };
        tracing::info!(file = %path.display(), "trainer on (LARP_TRAINER_FILE)");
        let _ = std::thread::Builder::new().name("larp-trainer".into()).spawn(move || {
            let mut st: Option<State> = None;
            let mut last_cmd = String::new();
            let mut log: Vec<String> = vec!["trainer ready".into()];
            let _ = std::fs::write(&out, "trainer ready\n");
            let mut holds: Vec<(usize, Vec<u8>)> = Vec::new();
            let mut next_read = Instant::now();
            loop {
                if Instant::now() >= next_read {
                    next_read = Instant::now() + Duration::from_millis(200);
                    let text = std::fs::read_to_string(&path).unwrap_or_default();
                    let mut new_holds = Vec::new();
                    for line in text.lines() {
                        let w: Vec<&str> = line.split_whitespace().collect();
                        match w.as_slice() {
                            ["cmd", n, rest @ ..] if *n != last_cmd && !rest.is_empty() => {
                                last_cmd = (*n).to_owned();
                                log.push(format!("> {}", rest.join(" ")));
                                run(rest, &mut st, &mut log);
                                if log.len() > 120 {
                                    log.drain(..log.len() - 120);
                                }
                                let _ = std::fs::write(&out, log.join("\n") + "\n");
                            }
                            ["hold", a, k, v] => {
                                if let (Ok(addr), Some(kind), Ok(value)) =
                                    (usize::from_str_radix(a.trim_start_matches("0x"), 16), Kind::parse(k), v.parse::<f64>())
                                {
                                    new_holds.push((addr, kind.bytes(value)));
                                }
                            }
                            _ => {}
                        }
                    }
                    if new_holds != holds {
                        log.push(format!("holding {} value(s)", new_holds.len()));
                        let _ = std::fs::write(&out, log.join("\n") + "\n");
                        holds = new_holds;
                    }
                }
                for (addr, bytes) in &holds {
                    if read(*addr, bytes.len()).as_deref() != Some(bytes.as_slice()) {
                        store(*addr, bytes);
                    }
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        });
    }
}

/// Starts the trainer thread when `LARP_TRAINER_FILE` names a command file.
pub(crate) fn start() {
    #[cfg(windows)]
    imp::start();
}
