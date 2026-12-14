//! Your own radio station: the decoded audio of chosen game audio streams (a station the user
//! picks) is replaced by audio from outside the game (the YouTube Music app, captured by the Linux helper
//! `ytm-radio`), so it plays through the title's own mixer: in the car, muffled outside it, gone with the radio off.
//!
//! * `LARP_RADIO_PROBE=1`: every audio stream's activation and end, and every 3 s the streams playing with their
//!   frames a second (to learn which streams are the station: switch stations in a car and watch).
//! * `LARP_RADIO_FEED=<path>`: the ring file the helper fills (header below, then interleaved f32 stereo 48 kHz).
//! * `LARP_RADIO_CTL=<path>`: a control file read once a second: one target a line, `<connection hex>:<stream>`, or
//!   `stereo-music` (every stereo decode-only Opus stream that has run 20 s or more), or nothing (off).
//!
//! * `LARP_RADIO_STATION=<n>` (or a control-file line `station <n>`): follow that station by itself (the first station is
//!   13). The game's radio manager hangs off a pointer at image + `0xab5cdf8` (found from the code that builds the
//!   `RADIO_STATIONS_%02u` lists); its `+0xf60` is the station tuned (its `+8`, u16, the station's number) and its
//!   `+0x9d8` is -1 with the radio off. When the station becomes the one followed, the stereo stream that starts
//!   then is its song; when that piece ends, the stereo stream starting next to it carries on; tuning away or the
//!   radio going off drops it. All reads go through ReadProcessMemory (a freed object reads as nothing, not a fault).
//!
//! The ring file: magic `YTMR`, version 1, rate, channels, capacity in frames (u32 each), u32 pad, then at 24 the
//! writer's frame position (u64, the helper's), at 32 the reader's (u64, ours), at 40 `active` (u32, ours: the last
//! time in ms of this process's clock that a hijacked stream took audio, so the helper pauses the app when it
//! stops), at 48 the track's title (256 bytes, UTF-8, zero-ended, the helper's); the samples start at 512.

use std::collections::HashMap;
use std::fs::File;
use std::os::windows::fs::FileExt;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::time::Instant;

const HEADER: u64 = 512;
const W_POS: u64 = 24;
const ACTIVE: u64 = 40;
const TITLE: u64 = 48;

fn start() -> Instant {
    static T: OnceLock<Instant> = OnceLock::new();
    *T.get_or_init(Instant::now)
}

pub(crate) fn probe_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_RADIO_PROBE").is_ok_and(|v| v.trim() == "1"))
}

fn any_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| probe_on() || std::env::var_os("LARP_RADIO_FEED").is_some())
}

#[derive(Default)]
struct Seen {
    channels: u32,
    process: u32,
    since: Option<Instant>,
    frames: u64,
    window_frames: u64,
    /// The title's last input (compressed packets) and output buffer addresses for this stream (probe).
    input: usize,
    output: usize,
    /// Where in audio.rpf this stream's data comes from (found by its first packet's bytes), once looked up.
    source: Option<u64>,
    looked: bool,
    packets: u32,
    /// The bass shelf's state per channel (x1, x2, y1, y2).
    shelf: [[f32; 4]; 2],
    /// Where this stream reads the feed (frames on the writer's timeline): every hijacked stream has its own, so
    /// two of one station (a song and the next, crossfading) play the same audio, not alternate pieces of it.
    cursor: Option<u64>,
}

struct Feed {
    file: File,
    capacity: u64,
    channels: u64,
}

#[derive(Default)]
struct State {
    streams: HashMap<(usize, u32), Seen>,
    last_report: Option<Instant>,
    targets: Vec<(usize, u32)>,
    stereo_music: bool,
    last_ctl: Option<Instant>,
    feed: Option<Feed>,
    feed_tried: bool,
    title: String,
    last_title_check: Option<Instant>,
    hijacked_frames: u64,
    /// Streams fed at least once (to log each the first time).
    fed: Vec<(usize, u32)>,
    /// The station followed (`LARP_RADIO_STATION` / `station <n>`), what the game was on at the last look, and when.
    follow: Option<u16>,
    tuned: Option<u16>,
    tuned_at: Option<Instant>,
    tuned_looked: Option<Instant>,
    /// The stream carrying the followed station now, and when the last one ended without a successor yet.
    chain: Option<(usize, u32)>,
    chain_ended: Option<Instant>,
}

/// The game's radio manager: a pointer at image + this (this exe build).
const RADIO_MANAGER: usize = 0xab5cdf8;

fn read_mem<const N: usize>(at: usize) -> Option<[u8; N]> {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if at < 0x10000 {
        return None;
    }
    let mut b = [0u8; N];
    let mut got = 0usize;
    // SAFETY: reads our own process; an unreadable address fails instead of faulting.
    let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), at as *const _, b.as_mut_ptr().cast(), N, &mut got) };
    (ok != 0 && got == N).then_some(b)
}

/// Our own station's object (built by the native-station hook in the app; 0 = none).
static OUR_STATION: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Called by the app's station-constructor hook with the station object it built for us.
pub fn our_station(station: usize) {
    OUR_STATION.store(station, std::sync::atomic::Ordering::Relaxed);
    tracing::info!(station = format_args!("{station:#x}"), "radio: our station's object");
}

/// Whether the game's radio is tuned to our station now (looked at most every 100 ms).
fn tuned_to_ours() -> bool {
    static LAST: Mutex<(Option<Instant>, bool)> = Mutex::new((None, false));
    let ours = OUR_STATION.load(std::sync::atomic::Ordering::Relaxed);
    if ours == 0 {
        return false;
    }
    let mut g = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if g.0.is_some_and(|t| t.elapsed().as_millis() < 100) {
        return g.1;
    }
    let now = (|| {
        let base = crate::runtime::main_image()?;
        let manager = usize::from_le_bytes(read_mem::<8>(base + RADIO_MANAGER)?);
        // The station the radio plays shows at +0xf60 or, in other situations (another seat or vehicle, the radio
        // switched on from the list), only at +0x9b0: either being ours counts.
        let tuned = usize::from_le_bytes(read_mem::<8>(manager + 0xf60)?);
        let playing = usize::from_le_bytes(read_mem::<8>(manager + 0x9b0)?);
        Some(tuned == ours || playing == ours)
    })()
    .unwrap_or(false);
    if now != g.1 {
        tracing::info!(on_ours = now, "radio: tuned to our station");
    }
    *g = (Some(Instant::now()), now);
    now
}

/// The station the game's radio is on, or None with the radio off (or no manager).
fn station_now() -> Option<u16> {
    let base = crate::runtime::main_image()?;
    let manager = usize::from_le_bytes(read_mem::<8>(base + RADIO_MANAGER)?);
    let state = u32::from_le_bytes(read_mem::<4>(manager + 0x9d8)?);
    if state == u32::MAX {
        return None;
    }
    let station = usize::from_le_bytes(read_mem::<8>(manager + 0xf60)?);
    Some(u16::from_le_bytes(read_mem::<2>(station + 8)?))
}

/// Look at the game's station (at most every 100 ms); drops the chain when it is no longer the one followed.
fn look_station(s: &mut State, now_please: bool) {
    let Some(follow) = s.follow else { return };
    if !now_please && s.tuned_looked.is_some_and(|t| t.elapsed().as_millis() < 100) {
        return;
    }
    s.tuned_looked = Some(Instant::now());
    let now = station_now();
    if now != s.tuned {
        tracing::info!(station = ?now, follow, "radio: the game's station");
        s.tuned = now;
        s.tuned_at = Some(Instant::now());
        if now.is_some() && now != Some(follow) {
            s.chain = None;
            s.chain_ended = None;
        } else if now.is_some() && s.chain.is_none() {
            // Tuned in: the station's stream may have started a moment before this look saw the station change.
            let recent = s
                .streams
                .iter()
                .filter(|(_, v)| v.channels == 2 && v.since.is_some_and(|t| t.elapsed().as_millis() < 1500))
                .max_by_key(|(_, v)| v.since)
                .map(|(k, _)| *k);
            if let Some(k) = recent {
                s.chain = Some(k);
                tracing::info!(stream = k.1, "radio: following the station on this stream (started just before)");
            }
        }
    }
}

fn on_followed(s: &State) -> bool {
    // On foot the manager reads "off" while the car's radio plays on outside: the stream being followed stays ours
    // (it ends by itself when the radio really goes off).
    s.follow.is_some() && (s.tuned == s.follow || (s.tuned.is_none() && s.chain.is_some()))
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(State::default))
}

/// A stream began (the decoder's activate).
/// `context` is the title's own value for the stream (its playback object), `init` / `processing` its buffers:
/// logged by the probe so a stream can be traced back to the game object that plays it.
pub(crate) fn activated(connection: usize, stream: u32, channels: u32, process: u32, context: u64, init: usize, processing: usize) {
    if !any_on() {
        return;
    }
    with(|s| {
        s.streams.insert((connection, stream), Seen { channels, process, since: Some(Instant::now()), ..Default::default() });
        read_ctl(s);
        look_station(s, true);
        if channels == 2 && s.follow.is_some() && s.tuned == s.follow && s.chain.is_none() {
            let just_tuned = s.tuned_at.is_some_and(|t| t.elapsed().as_millis() < 5000);
            let just_ended = s.chain_ended.is_some_and(|t| t.elapsed().as_millis() < 1500);
            if just_tuned || just_ended {
                s.chain = Some((connection, stream));
                s.chain_ended = None;
                tracing::info!(stream, just_tuned, just_ended, "radio: following the station on this stream");
            }
        }
    });
    if probe_on() {
        // the call stack that started a stereo stream, as offsets in the title's image: radio streams
        // should come in through the radio's own code, other music through other code.
        let stack = if channels == 2 { title_stack() } else { String::new() };
        tracing::info!(connection = format_args!("{connection:#x}"), stream, channels, process, context = format_args!("{context:#x}"), init = format_args!("{init:#x}"), processing = format_args!("{processing:#x}"), stack, t = start().elapsed().as_secs_f32(), "radio probe: stream on");
    }
}

/// A stream ended (the decoder's deactivate).
pub(crate) fn deactivated(connection: usize, stream: u32) {
    if !any_on() {
        return;
    }
    let seen = with(|s| {
        let seen = s.streams.remove(&(connection, stream));
        if let Some(i) = s.fed.iter().position(|k| *k == (connection, stream)) {
            s.fed.remove(i);
            tracing::info!(stream, frames = seen.as_ref().map_or(0, |v| v.frames), "radio: a fed stream ended");
        }
        if s.chain == Some((connection, stream)) {
            // The successor: the newest stereo stream that began in the last 1.5 s (a song's next piece starts a
            // moment before or after this one ends); none yet, and the next one to start in 1.5 s takes over.
            let next = s
                .streams
                .iter()
                .filter(|(_, v)| v.channels == 2 && v.since.is_some_and(|t| t.elapsed().as_millis() < 1500))
                .max_by_key(|(_, v)| v.since)
                .map(|(k, _)| *k);
            s.chain = next;
            s.chain_ended = next.is_none().then(Instant::now);
            tracing::info!(stream, next = ?next.map(|k| k.1), "radio: the station's piece ended");
        }
        seen
    });
    if probe_on()
        && let Some(seen) = seen
    {
        let secs = seen.since.map_or(0.0, |t| t.elapsed().as_secs_f32());
        tracing::info!(connection = format_args!("{connection:#x}"), stream, secs, frames = seen.frames, t = start().elapsed().as_secs_f32(), "radio probe: stream off");
    }
}

fn read_ctl(s: &mut State) {
    if s.last_ctl.is_some_and(|t| t.elapsed().as_millis() < 1000) {
        return;
    }
    s.last_ctl = Some(Instant::now());
    let Some(path) = std::env::var_os("LARP_RADIO_CTL") else { return };
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let mut targets = Vec::new();
    let mut stereo_music = false;
    let mut ctl_station = None;
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        if line == "stereo-music" {
            stereo_music = true;
        } else if let Some(n) = line.strip_prefix("station ").and_then(|n| n.trim().parse::<u16>().ok()) {
            ctl_station = Some(n);
        } else if let Some((c, st)) = line.split_once(':')
            && let (Ok(c), Ok(st)) = (usize::from_str_radix(c.trim().trim_start_matches("0x"), 16), st.trim().parse::<u32>())
        {
            targets.push((c, st));
        }
    }
    if targets != s.targets || stereo_music != s.stereo_music {
        tracing::info!(?targets, stereo_music, "radio: targets");
    }
    s.targets = targets;
    s.stereo_music = stereo_music;
    let follow = ctl_station.or_else(|| std::env::var("LARP_RADIO_STATION").ok().and_then(|v| v.trim().parse().ok()));
    if follow != s.follow {
        tracing::info!(?follow, "radio: station followed");
        s.follow = follow;
        s.chain = None;
    }
}

fn open_feed(s: &mut State) {
    if s.feed_tried {
        return;
    }
    s.feed_tried = true;
    let Some(path) = std::env::var_os("LARP_RADIO_FEED") else { return };
    let file = match std::fs::OpenOptions::new().read(true).write(true).open(&path) {
        Ok(f) => f,
        Err(e) => {
            tracing::warn!(path = ?path, "radio: the feed file did not open: {e}");
            return;
        }
    };
    let mut head = [0u8; 24];
    if file.seek_read(&mut head, 0).ok() != Some(24) || &head[0..4] != b"YTMR" {
        tracing::warn!("radio: the feed file is not a YTMR ring");
        return;
    }
    let u = |i: usize| u32::from_le_bytes(head[i..i + 4].try_into().unwrap()) as u64;
    let (rate, channels, capacity) = (u(8), u(12), u(16));
    if rate != 48_000 || channels != 2 || capacity == 0 {
        tracing::warn!(rate, channels, capacity, "radio: the feed is not 48 kHz stereo");
        return;
    }
    tracing::info!(capacity, "radio: feed open");
    s.feed = Some(Feed { file, capacity, channels });
}

fn u64_at(file: &File, at: u64) -> u64 {
    let mut b = [0u8; 8];
    let _ = file.seek_read(&mut b, at);
    u64::from_le_bytes(b)
}

fn check_title(s: &mut State) {
    if s.last_title_check.is_some_and(|t| t.elapsed().as_millis() < 1000) {
        return;
    }
    s.last_title_check = Some(Instant::now());
    let Some(feed) = &s.feed else { return };
    let mut b = [0u8; 256];
    let _ = feed.file.seek_read(&mut b, TITLE);
    let end = b.iter().position(|&c| c == 0).unwrap_or(256);
    let title = String::from_utf8_lossy(&b[..end]).into_owned();
    if title != s.title {
        s.title = title.clone();
        *CURRENT_TITLE.lock().unwrap_or_else(|e| e.into_inner()) = title.clone();
        if !title.is_empty() {
            larp_gpu::overlay::notice_for(&format!("Now playing: {title}"), 5000);
        }
    }
}

fn is_target(s: &State, key: (usize, u32), seen: &Seen) -> bool {
    if s.targets.contains(&key) || (on_followed(s) && s.chain == Some(key)) {
        return true;
    }
    // Our own station: a stream whose data comes from the map's banks (the station's music, idents, DJ lines and
    // the shared radio bank) while the game is tuned to our station.
    if let Some(at) = seen.source
        && station_of(at).is_some()
        && tuned_to_ours()
    {
        return true;
    }
    s.stereo_music
        && seen.channels == 2
        && seen.process == 1
        && seen.since.is_some_and(|t| t.elapsed().as_secs() >= 20)
}

/// After a packet was decoded into `out` (`frames` frames of `channels` f32 samples, interleaved unless
/// `deinterleaved`): the probe's count, and for a hijacked stream the frames replaced by the feed's.
pub(crate) fn decoded(connection: usize, stream: u32, out: *mut u8, frames: u32, channels: u32, deinterleaved: bool) {
    if !any_on() || frames == 0 || out.is_null() {
        return;
    }
    let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let s = g.get_or_insert_with(State::default);
    let key = (connection, stream);
    let seen = s.streams.entry(key).or_insert_with(|| Seen { channels, since: Some(Instant::now()), ..Default::default() });
    seen.frames += u64::from(frames);
    seen.window_frames += u64::from(frames);
    if probe_on() && s.last_report.is_none_or(|t| t.elapsed().as_secs() >= 3) {
        let secs = s.last_report.map_or(3.0, |t| t.elapsed().as_secs_f64());
        s.last_report = Some(Instant::now());
        let mut lines: Vec<String> = s
            .streams
            .iter_mut()
            .filter(|(_, v)| v.window_frames > 0)
            .map(|((c, st), v)| {
                let line = format!(
                    "{c:#x}:{st} ch{} p{} {:.0} f/s up {:.0}s",
                    v.channels,
                    v.process,
                    v.window_frames as f64 / secs,
                    v.since.map_or(0.0, |t| t.elapsed().as_secs_f64())
                );
                v.window_frames = 0;
                line
            })
            .collect();
        lines.sort();
        tracing::info!(t = start().elapsed().as_secs_f32(), "radio probe: playing {}", lines.join(" | "));
    }
    read_ctl(s);
    look_station(s, false);
    let Some(seen) = s.streams.get(&key) else { return };
    if !is_target(s, key, seen) {
        return;
    }
    if !s.fed.contains(&key) {
        s.fed.push(key);
        tracing::info!(stream, source = ?s.streams.get(&key).and_then(|v| v.source).map(|a| format!("{a:#x}")), "radio: feeding YouTube Music into this stream");
    }
    open_feed(s);
    check_title(s);
    let Some(feed) = &s.feed else { return };
    let ch = channels.max(1) as usize;
    let n = frames as usize;
    // The writer's position, and this stream's: it starts LAG behind the writer (the title decodes radio in bursts
    // ahead of playing it), and is pulled back to that if it runs past the writer or falls far behind.
    const LAG: u64 = 48_000;
    let w = u64_at(&feed.file, W_POS);
    let seen = s.streams.get_mut(&key).expect("seen above");
    // Never step back (that repeats what was just heard: the stutter): past the writer, wait with silence; far
    // behind (the writer jumped or a long stall ended), catch up to LAG behind.
    let mut r = seen.cursor.unwrap_or_else(|| w.saturating_sub(LAG));
    if w > r && w - r > 3 * LAG {
        r = w - LAG;
    }
    let avail = w.saturating_sub(r).min(n as u64) as usize;
    let mut stereo = vec![0f32; n * 2];
    if avail > 0 {
        let mut bytes = vec![0u8; avail * 8];
        let mut got = 0usize;
        let mut pos = r;
        while got < avail {
            let at = pos % feed.capacity;
            let run = ((feed.capacity - at) as usize).min(avail - got);
            let _ = feed.file.seek_read(&mut bytes[got * 8..(got + run) * 8], HEADER + at * 8);
            got += run;
            pos += run as u64;
        }
        for (i, c) in bytes.chunks_exact(4).enumerate() {
            stereo[i] = f32::from_le_bytes(c.try_into().unwrap());
        }
    }
    // YouTube plays loudness-normalised (about -14 LUFS) while the game's radio is mastered hot: a gain and a low
    // shelf (`LARP_RADIO_GAIN_DB`, default 4; `LARP_RADIO_BASS_DB`, default 5, below ~90 Hz), then a soft clip.
    {
        let (gain, shelf) = tone();
        let st = &mut s.streams.get_mut(&key).expect("seen above").shelf;
        for f in 0..n {
            for c in 0..2 {
                let x = stereo[f * 2 + c];
                let z = &mut st[c];
                let y = shelf[0] * x + shelf[1] * z[0] + shelf[2] * z[1] - shelf[3] * z[2] - shelf[4] * z[3];
                z[1] = z[0];
                z[0] = x;
                z[3] = z[2];
                z[2] = y;
                let v = y * gain;
                stereo[f * 2 + c] = if v.abs() < 0.8 { v } else { v.signum() * (0.8 + 0.2 * ((v.abs() - 0.8) / 0.2).tanh()) };
            }
        }
    }
    let seen = s.streams.get_mut(&key).expect("seen above");
    seen.cursor = Some(r + avail as u64);
    let now_ms = start().elapsed().as_millis() as u32 + 1;
    let _ = feed.file.seek_write(&now_ms.to_le_bytes(), ACTIVE);
    s.hijacked_frames += n as u64;
    // SAFETY: the title's output buffer of this command: `frames` frames of `channels` f32 samples were just written.
    let out = unsafe { std::slice::from_raw_parts_mut(out, n * ch * 4) };
    for f in 0..n {
        let (l, rr) = (stereo[f * 2], stereo[f * 2 + 1]);
        if ch == 1 {
            out[f * 4..f * 4 + 4].copy_from_slice(&((l + rr) * 0.5).to_le_bytes());
        } else if deinterleaved {
            out[f * 4..f * 4 + 4].copy_from_slice(&l.to_le_bytes());
            out[(n + f) * 4..(n + f) * 4 + 4].copy_from_slice(&rr.to_le_bytes());
        } else {
            out[f * 8..f * 8 + 4].copy_from_slice(&l.to_le_bytes());
            out[f * 8 + 4..f * 8 + 8].copy_from_slice(&rr.to_le_bytes());
        }
    }
}


/// With the probe: every stream's last input/output buffer addresses, and once a second a file
/// `radio-streams.txt` beside the feed's folder (LARP_RADIO_STREAMS=<path>) listing the live streams:
/// `stream channels seconds input output`, to trace a stream back to the game object that feeds it.
pub(crate) fn pointers(connection: usize, stream: u32, input: usize, output: usize) {
    if map_on() && input != 0 {
        // Not the first packets: a song starts in near-silence, whose bytes are the same in every file, so it would
        // be found in whichever file was read last. The 30th packet and the 120th are well into the audio.
        let first = with(|s| {
            // Our station's stream is known and running: whatever else starts is not it, so nothing is searched for
            // (one long mix: this holds until the radio goes elsewhere). Not where the map is several banks: the
            // next piece starts while the last one still plays.
            let have = station_map().len() == 1
                && s.streams.values().any(|v| v.since.is_some() && v.source.is_some_and(|a| station_of(a).is_some()));
            if have {
                return false;
            }
            match s.streams.get_mut(&(connection, stream)) {
            Some(seen) if seen.channels == 2 => {
                seen.packets += 1;
                if seen.packets == 1 {
                    // SAFETY: the title's input packets of this command, at least a packet long while the call runs.
                    let first: [u8; 40] = unsafe { std::ptr::read_unaligned(input as *const [u8; 40]) };
                    // Off the audio thread: a search here stalled the title's audio (stutters).
                    if tuned_to_ours() {
                        bank_lookup((connection, stream), first);
                    }
                }
                // Only on our station: the search goes through the whole bank pack, and the title starts stereo
                // streams all the time (other cars' radios, score). One that began before the radio was tuned to
                // ours is looked up once it is.
                let now = seen.packets >= 30 && !seen.looked && (probe_on() || tuned_to_ours());
                if now {
                    seen.looked = true;
                }
                now
            }
            _ => false,
            }
        });
        if first {
            // SAFETY: the title's input packets of this command, at least a packet long while the call runs; a
            // short packet only makes the lookup miss.
            let bytes: [u8; 40] = unsafe { std::ptr::read_unaligned(input as *const [u8; 40]) };
            lookup_source((connection, stream), bytes);
        }
    }
    if !probe_on() {
        return;
    }
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let mut text = None;
    with(|s| {
        if let Some(seen) = s.streams.get_mut(&(connection, stream)) {
            seen.input = input;
            seen.output = output;
        }
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if last.is_none_or(|t| t.elapsed().as_millis() >= 1000) {
            *last = Some(Instant::now());
            let mut lines: Vec<String> = s
                .streams
                .iter()
                .map(|((_, st), v)| {
                    format!("{st} {} {:.1} {:#x} {:#x}", v.channels, v.since.map_or(0.0, |t| t.elapsed().as_secs_f64()), v.input, v.output)
                })
                .collect();
            lines.sort();
            text = Some(lines.join("\n"));
        }
    });
    if let (Some(text), Some(path)) = (text, std::env::var_os("LARP_RADIO_STREAMS")) {
        let _ = std::fs::write(path, text);
    }
}


/// Values on the current thread's stack (the 24 KiB above this frame) that point into the title's image: its
/// return addresses among them (a raw scan: the title's unwind tables are not registered, so no proper walk).
fn title_stack() -> String {
    let Some(base) = crate::runtime::main_image() else { return String::new() };
    let size = crate::runtime::image_size(base);
    let here = 0u64;
    let sp = std::ptr::addr_of!(here) as usize & !7;
    let mut out = Vec::new();
    let mut heap: Vec<usize> = Vec::new();
    for i in 0..(24 * 1024 / 8) {
        let at = sp + i * 8;
        let mut v = [0u8; 8];
        let mut got = 0usize;
        // SAFETY: reads our own stack through ReadProcessMemory: past its top it fails instead of faulting.
        let ok = unsafe {
            windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory(
                windows_sys::Win32::System::Threading::GetCurrentProcess(),
                at as *const _,
                v.as_mut_ptr().cast(),
                8,
                &mut got,
            )
        };
        if ok == 0 {
            break;
        }
        let v = u64::from_le_bytes(v) as usize;
        if (0x1_0000_0000..0x7f00_0000_0000).contains(&v) && v % 8 == 0 && !(base..base + size).contains(&v) && heap.len() < 96 && !heap.contains(&v) {
            heap.push(v);
        }
        if v > base + 0x1000 && v < base + 0x67e2000 {
            out.push(format!("{:x}", v - base));
            if out.len() >= 40 {
                break;
            }
        }
    }
    if out.is_empty() {
        // diagnostic: what the stack walker sees, and the thread
        use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
        let mut frames = [std::ptr::null_mut(); 24];
        // SAFETY: fills at most `frames.len()` return addresses of this thread.
        let n = unsafe { RtlCaptureStackBackTrace(0, frames.len() as u32, frames.as_mut_ptr(), std::ptr::null_mut()) };
        let raw: Vec<String> = frames[..usize::from(n)].iter().map(|&f| format!("{:x}", f as usize)).collect();
        // SAFETY: plain call.
        let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        return format!("none(base {base:x} sp {sp:x} tid {tid} walk {})", raw.join(","));
    }
    format!("{} ptrs {}", out.join(","), heap.iter().map(|v| format!("{v:x}")).collect::<Vec<_>>().join(","))
}


// Which station a stream plays, from where its data is in audio.rpf. larp serves the title's
// DirectStorage reads: those of audio.rpf are kept (offset, length) in a ring; a new stereo stream's first packet is
// searched for in those regions of the file (newest first, on a worker thread) and its offset is looked up in the
// map `LARP_RADIO_MAP` (lines "<start hex> <end hex> <station number>", from radio-re/sweep.sh). A stream whose data
// is in the followed station's ranges is that station's, whatever else plays.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering as AtomicOrdering};

static AUDIO_OBJECT: AtomicUsize = AtomicUsize::new(0);
static AUDIO_FILE: Mutex<Option<File>> = Mutex::new(None);
static READS: Mutex<std::collections::VecDeque<(u64, u32)>> = Mutex::new(std::collections::VecDeque::new());

fn map_on() -> bool {
    !station_map().is_empty()
}

fn station_map() -> &'static Vec<(u64, u64, u16)> {
    static MAP: OnceLock<Vec<(u64, u64, u16)>> = OnceLock::new();
    MAP.get_or_init(|| {
        let Some(path) = std::env::var_os("LARP_RADIO_MAP") else { return Vec::new() };
        // "builtin": the mix station's one bank (build 1.0.2.1).
        let text = if path == "builtin" {
            "213134000 2183782d0 13".to_string()
        } else {
            std::fs::read_to_string(&path).unwrap_or_default()
        };
        let map: Vec<(u64, u64, u16)> = text
            .lines()
            .filter_map(|l| {
                let mut f = l.split_whitespace();
                let a = u64::from_str_radix(f.next()?.trim_start_matches("0x"), 16).ok()?;
                let b = u64::from_str_radix(f.next()?.trim_start_matches("0x"), 16).ok()?;
                let st = f.next()?.parse().ok()?;
                Some((a, b, st))
            })
            .collect();
        tracing::info!(ranges = map.len(), "radio: station map loaded");
        map
    })
}

fn station_of(at: u64) -> Option<u16> {
    station_map().iter().find(|(a, b, _)| (*a..*b).contains(&at)).map(|r| r.2)
}

/// The title opened audio.rpf through DirectStorage: a handle of ours to read it.
pub(crate) fn audio_archive(file: std::fs::File) {
    // Our station's banks, read into memory once in the background: a new stream's packet is found there whenever
    // its data was read (the game reads a song long before it plays it, so recent reads alone miss songs).
    if map_on() && let Ok(copy) = file.try_clone() {
        let _ = std::thread::Builder::new().name("radio banks".into()).spawn(move || {
            // The station's own pack (the ranges within 512 MB of the lowest); far ranges such as the shared ad
            // pack are found through recent reads instead (the game reads an ad just before it plays it).
            let lo = station_map().iter().map(|r| r.0).min().unwrap_or(0);
            let hi = station_map().iter().map(|r| r.1).filter(|&b| b > lo && b - lo <= (512 << 20)).max().unwrap_or(0);
            if hi <= lo || hi - lo > (512 << 20) {
                return;
            }
            let mut buf = vec![0u8; (hi - lo) as usize];
            if copy.seek_read(&mut buf, lo).is_ok() {
                tracing::info!(mb = buf.len() >> 20, "radio: our station's banks loaded");
                let _ = BANKS.set((lo, buf));
            }
        });
    }
    *AUDIO_FILE.lock().unwrap_or_else(|e| e.into_inner()) = Some(file);
}

static BANKS: OnceLock<(u64, Vec<u8>)> = OnceLock::new();

/// Where `packet` is in our station's banks (absolute audio.rpf offset), if it is.
fn find_in_banks(packet: &[u8]) -> Option<u64> {
    let (lo, buf) = BANKS.get()?;
    let at = lo + memchr::memmem::find(buf, packet)? as u64;
    station_of(at).map(|_| at)
}

/// Whether every mapped range is in [`BANKS`].
fn map_in_memory() -> bool {
    BANKS.get().is_some_and(|(lo, buf)| station_map().iter().all(|r| r.0 >= *lo && r.1 <= lo + buf.len() as u64))
}

/// The DirectStorage file object of audio.rpf (what its requests name as their source).
pub(crate) fn audio_archive_object(object: usize) {
    AUDIO_OBJECT.store(object, AtomicOrdering::Relaxed);
}

/// A DirectStorage read was asked for: kept if it is of audio.rpf.
pub(crate) fn audio_read(source: usize, offset: u64, length: u32) {
    if source == 0 || source != AUDIO_OBJECT.load(AtomicOrdering::Relaxed) || !map_on() {
        return;
    }
    let mut reads = READS.lock().unwrap_or_else(|e| e.into_inner());
    if reads.len() >= 2048 {
        reads.pop_front();
    }
    reads.push_back((offset, length));
    drop(reads);
    // Reads of our station's banks, kept apart: a new stream's first packet is looked for in these at once.
    if station_map().iter().any(|(a, b, _)| offset < *b && offset + u64::from(length) > *a) {
        let mut ours = OUR_READS.lock().unwrap_or_else(|e| e.into_inner());
        if ours.len() >= 256 {
            ours.pop_front();
        }
        ours.push_back((offset, length));
    }
}

static OUR_READS: Mutex<std::collections::VecDeque<(u64, u32)>> = Mutex::new(std::collections::VecDeque::new());

/// The first packet of a new stream, looked for in the recent reads of our station's banks (newest first, at most
/// 32 MiB, in the page cache since the title just read them): found = the stream is one of ours from its start.
fn find_in_our_reads(packet: &[u8]) -> Option<u64> {
    let regions: Vec<(u64, u32)> = OUR_READS.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().copied().collect();
    let file = AUDIO_FILE.lock().unwrap_or_else(|e| e.into_inner());
    let file = file.as_ref()?;
    let mut budget: u64 = 32 << 20;
    let mut buf = Vec::new();
    for (offset, length) in regions {
        if u64::from(length) > budget {
            break;
        }
        budget -= u64::from(length);
        buf.resize(length as usize, 0);
        if file.seek_read(&mut buf, offset).is_err() {
            continue;
        }
        if let Some(i) = memchr::memmem::find(&buf, packet) {
            return Some(offset + i as u64);
        }
    }
    None
}

fn lookup_source(key: (usize, u32), packet: [u8; 40]) {
    static WORK: OnceLock<std::sync::mpsc::Sender<((usize, u32), [u8; 40])>> = OnceLock::new();
    let tx = WORK.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<((usize, u32), [u8; 40])>();
        let _ = std::thread::Builder::new().name("radio source".into()).spawn(move || {
            for (key, packet) in rx {
                // The pack, the title's recent reads of the other mapped ranges (the shared ads), then every recent
                // read of the archive (up to 512 MiB: only streams that start while our station plays get here).
                // With the whole map in memory (the mix station: one bank) the pack alone answers; the title's
                // reads are only gone through where part of the map lies outside it (shared adverts).
                let found = find_in_banks(&packet).or_else(|| {
                    if map_in_memory() { None } else { find_in_our_reads(&packet).or_else(|| find_in_reads(&packet)) }
                });
                let station = found.and_then(station_of);
                with(|s| {
                    if let Some(seen) = s.streams.get_mut(&key) {
                        if station.is_some() {
                            seen.source = found;
                        } else if seen.source.is_some_and(|a| station_of(a).is_some()) {
                            tracing::info!(stream = key.1, "radio: let go (its 30th packet is not from our banks)");
                            seen.source = None;
                        }
                    }
                });
                tracing::info!(stream = key.1, at = ?found.map(|a| format!("{a:#x}")), ?station, "radio: stream source");
            }
        });
        tx
    });
    let _ = tx.send((key, packet));
}

fn find_in_reads(packet: &[u8]) -> Option<u64> {
    let regions: Vec<(u64, u32)> = READS.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().copied().collect();
    let file = AUDIO_FILE.lock().unwrap_or_else(|e| e.into_inner());
    let file = file.as_ref()?;
    let mut budget: u64 = 512 << 20;
    let mut buf = Vec::new();
    for (offset, length) in regions {
        if u64::from(length) > budget {
            break;
        }
        budget -= u64::from(length);
        buf.resize(length as usize, 0);
        if file.seek_read(&mut buf, offset).is_err() {
            continue;
        }
        if let Some(i) = memchr::memmem::find(&buf, packet) {
            return Some(offset + i as u64);
        }
    }
    None
}


/// The feed's gain (linear) and low-shelf biquad coefficients (b0, b1, b2, a1, a2 over a0), from the environment.
fn tone() -> (f32, [f32; 5]) {
    static T: OnceLock<(f32, [f32; 5])> = OnceLock::new();
    *T.get_or_init(|| {
        let env = |k: &str, d: f32| std::env::var(k).ok().and_then(|v| v.trim().parse::<f32>().ok()).unwrap_or(d);
        let gain = 10f32.powf(env("LARP_RADIO_GAIN_DB", 4.0) / 20.0);
        let db = env("LARP_RADIO_BASS_DB", 5.0);
        // RBJ low shelf, S = 1, at 90 Hz, 48 kHz.
        let a = 10f32.powf(db / 40.0);
        let w0 = 2.0 * std::f32::consts::PI * 90.0 / 48_000.0;
        let (sn, cs) = w0.sin_cos();
        let alpha = sn / 2.0 * 2f32.sqrt();
        let sq = 2.0 * a.sqrt() * alpha;
        let b0 = a * ((a + 1.0) - (a - 1.0) * cs + sq);
        let b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cs);
        let b2 = a * ((a + 1.0) - (a - 1.0) * cs - sq);
        let a0 = (a + 1.0) + (a - 1.0) * cs + sq;
        let a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cs);
        let a2 = (a + 1.0) + (a - 1.0) * cs - sq;
        tracing::info!(gain_db = env("LARP_RADIO_GAIN_DB", 4.0), bass_db = db, "radio: feed tone");
        (gain, [b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0])
    })
}


/// A new stream's first packet, looked for in our station's banks on a worker thread (tens of ms over the whole pack).
fn bank_lookup(key: (usize, u32), packet: [u8; 40]) {
    static WORK: OnceLock<std::sync::mpsc::Sender<((usize, u32), [u8; 40])>> = OnceLock::new();
    let tx = WORK.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<((usize, u32), [u8; 40])>();
        let _ = std::thread::Builder::new().name("radio bank search".into()).spawn(move || {
            for (key, packet) in rx {
                if let Some(at) = find_in_banks(&packet)
                    .or_else(|| if map_in_memory() { None } else { find_in_our_reads(&packet) })
                {
                    with(|s| {
                        if let Some(seen) = s.streams.get_mut(&key) {
                            seen.source = Some(at);
                        }
                    });
                    tracing::info!(stream = key.1, at = format_args!("{at:#x}"), "radio: a stream of our station's banks (found in the banks)");
                }
            }
        });
        tx
    });
    let _ = tx.send((key, packet));
}

/// The slot of text key `known` in one of the title's text tables, and that table (see [`name_station`]).
fn find_text(known: u32) -> Option<(usize, usize)> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery};
    let key = known.to_le_bytes();
    let mut at: usize = 0x1_0000_0000;
    let mut found = None;
    let mut buf = Vec::new();
    while at < 0x80_0000_0000 && found.is_none() {
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of our own address space.
        if unsafe { VirtualQuery(at as *const _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            break;
        }
        let (base, size) = (mbi.BaseAddress as usize, mbi.RegionSize);
        if mbi.State == MEM_COMMIT && mbi.Protect == PAGE_READWRITE && size <= 1 << 30 {
            buf.resize(size, 0);
            let mut got = 0usize;
            // SAFETY: our own process; a page that cannot be read fails the call instead of faulting.
            let ok = unsafe {
                windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory(
                    windows_sys::Win32::System::Threading::GetCurrentProcess(),
                    base as *const _,
                    buf.as_mut_ptr().cast(),
                    size,
                    &mut got,
                )
            };
            if ok != 0 {
                for i in memchr::memmem::find_iter(&buf[..got], &key) {
                    // A slot {key, 0, entry}, 16-byte aligned, whose group's control byte for it is key & 0x7f.
                    if (base + i) % 16 != 0 || i + 16 > got || buf[i + 4..i + 8] != [0, 0, 0, 0] {
                        continue;
                    }
                    let slot = base + i;
                    for s in 0..16usize {
                        let ctrl = slot - 16 - s * 16;
                        if ctrl < base {
                            break;
                        }
                        if buf[ctrl - base + s] == (known & 0x7f) as u8 {
                            let table = ctrl - ((known >> 7) % 4096) as usize * 272;
                            found = Some((table, slot));
                            break;
                        }
                    }
                    if found.is_some() {
                        break;
                    }
                }
            }
        }
        at = base + size.max(0x1000);
    }
    found
}

/// Gives our station a name in the title's text table, so the radio list shows it. The table is a
/// grouped hash map: 4096 groups of 16 control bytes (key & 0x7f, 0x80 empty) and 16 slots {u32 key, u32 0, u64
/// entry}, a key's group (key >> 7) % 4096; an entry is {u64 type, u64 char*}. It is found through a station whose
/// name is known (`known`, a station's settings hash): its slot is searched for in the title's memory and checked
/// against its group's control byte. Call while the game loads, before the radio list is built.
pub fn name_station(known: u32, ours: u32, text: &str) {
    let started = Instant::now();
    let found = find_text(known);
    let Some((table, slot)) = found else {
        tracing::warn!(ms = started.elapsed().as_millis(), "radio: the text table was not found: our station stays unnamed");
        return;
    };
    // SAFETY: the table found above, alive for the game's lifetime.
    let type_ptr = unsafe { std::ptr::read_unaligned(std::ptr::read_unaligned((slot + 8) as *const usize) as *const u64) };
    TEXT_TABLE.store(table, AtomicOrdering::Relaxed);
    TEXT_TYPE.store(type_ptr as usize, AtomicOrdering::Relaxed);
    if let Some((_, entry)) = add_text(ours, text, 0) {
        OUR_NAME.store(entry, AtomicOrdering::Relaxed);
        tracing::info!(name = text, table = format_args!("{table:#x}"), ms = started.elapsed().as_millis(), "radio: our station named");
        // The "now playing" texts our station shows instead of the station's own song names (see `now_playing_key`).
        let t = add_text(NOW_TITLE_KEY, "HAZZA FM", 256);
        let a = add_text(NOW_ARTIST_KEY, "YOUTUBE MUSIC", 256);
        if let (Some((t, te)), Some((a, ae))) = (t, a) {
            NOW_TITLE.store(t.as_mut_ptr() as usize, AtomicOrdering::Relaxed);
            NOW_ARTIST.store(a.as_mut_ptr() as usize, AtomicOrdering::Relaxed);
            NOW_TITLE_ENTRY.store(te, AtomicOrdering::Relaxed);
            NOW_ARTIST_ENTRY.store(ae, AtomicOrdering::Relaxed);
            let _ = std::thread::Builder::new().name("radio texts".into()).spawn(find_tracks);
        }
        return;
    }
    tracing::warn!("radio: no free slot in our name's group: our station stays unnamed");
}

static TEXT_TABLE: AtomicUsize = AtomicUsize::new(0);
static TEXT_TYPE: AtomicUsize = AtomicUsize::new(0);
static NOW_TITLE: AtomicUsize = AtomicUsize::new(0);
static NOW_ARTIST: AtomicUsize = AtomicUsize::new(0);
static NOW_TITLE_ENTRY: AtomicUsize = AtomicUsize::new(0);
static NOW_ARTIST_ENTRY: AtomicUsize = AtomicUsize::new(0);
const NOW_TITLE_KEY: u32 = 0x4a03_e800 | 0x01;
const NOW_ARTIST_KEY: u32 = 0x4a03_e800 | 0x02;

/// Adds `key` -> `text` to the title's text table (found by `name_station`), with a string buffer of at least
/// `cap` bytes that stays ours (the "now playing" texts are rewritten in place). `None` if the table is unknown or
/// the key's group is full.
fn add_text(key: u32, text: &str, cap: usize) -> Option<(&'static mut [u8], usize)> {
    let table = TEXT_TABLE.load(AtomicOrdering::Relaxed);
    if table == 0 {
        return None;
    }
    let mut buf = vec![0u8; cap.max(text.len() + 1)];
    buf[..text.len()].copy_from_slice(text.as_bytes());
    let buf: &'static mut [u8] = Box::leak(buf.into_boxed_slice());
    let entry: &'static mut [u64; 2] = Box::leak(Box::new([TEXT_TYPE.load(AtomicOrdering::Relaxed) as u64, buf.as_ptr() as u64]));
    let group = table + ((key >> 7) % 4096) as usize * 272;
    // SAFETY: the title's text table (alive for its lifetime); our slot is written before its control byte.
    unsafe {
        for s in 0..16usize {
            let c = (group as *mut u8).add(s);
            if *c == 0x80 {
                let sl = (group + 16 + s * 16) as *mut u8;
                std::ptr::write_unaligned(sl.cast::<u32>(), key);
                std::ptr::write_unaligned(sl.add(4).cast::<u32>(), 0);
                std::ptr::write_unaligned(sl.add(8).cast::<u64>(), entry.as_ptr() as u64);
                std::sync::atomic::fence(AtomicOrdering::SeqCst);
                *c = (key & 0x7f) as u8;
                return Some((buf, entry.as_ptr() as usize));
            }
        }
    }
    None
}

fn write_text(buf: usize, text: &str) {
    if buf == 0 {
        return;
    }
    let mut t = text.as_bytes();
    if t.len() > 255 {
        t = &t[..255];
    }
    // SAFETY: our 256-byte buffer, zero-ended.
    if unsafe { std::ffi::CStr::from_ptr(buf as *const std::ffi::c_char) }.to_bytes() == t {
        return;
    }
    // SAFETY: our 256-byte buffer (leaked); the zero is written after the bytes it ends.
    unsafe {
        std::ptr::copy_nonoverlapping(t.as_ptr(), buf as *mut u8, t.len());
        std::sync::atomic::fence(AtomicOrdering::SeqCst);
        *(buf as *mut u8).add(t.len()) = 0;
    }
}

/// Where the title keeps its radio tracks' names: one array of text entries ({vtable, char*}, 16 bytes each) with
/// every station's titles and artists, apart from its other texts. Empty until found.
static TRACKS: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

/// Finds [`TRACKS`] through a track whose key is known (keys are the same every run): its
/// entry, and from there both ways as long as the entries go on.
fn find_tracks() {
    const KNOWN_TRACK: u32 = 0x2614_745b;
    for _ in 0..20 {
        let entry = find_text(KNOWN_TRACK).and_then(|(_, slot)| read_mem::<8>(slot + 8)).map(usize::from_le_bytes);
        if let Some(entry) = entry
            && let Some(vtable) = read_mem::<8>(entry)
        {
            let is_entry = |at: usize| read_mem::<8>(at) == Some(vtable);
            let (mut lo, mut hi) = (entry, entry + 16);
            while is_entry(lo - 16) && entry - lo < 1 << 20 {
                lo -= 16;
            }
            while is_entry(hi) && hi - entry < 1 << 20 {
                hi += 16;
            }
            TRACKS[1].store(hi, AtomicOrdering::Relaxed);
            TRACKS[0].store(lo, AtomicOrdering::Release);
            tracing::info!(texts = (hi - lo) / 16, "radio: the tracks' names found");
            return;
        }
        std::thread::sleep(std::time::Duration::from_secs(5));
    }
    tracing::warn!("radio: the tracks' names were not found: our station shows its base station's songs");
}

/// Our station's name entry, and the other stations' (from the radio list's own table, [`station_names`]).
static OUR_NAME: AtomicUsize = AtomicUsize::new(0);
static NAMES: OnceLock<Vec<usize>> = OnceLock::new();

/// The radio list's table was seen: `keys` are its stations' name keys. Their text entries say which station the list
/// is showing, at the moment it shows it.
pub fn station_names(keys: &[u32]) {
    NAMES.get_or_init(|| {
        let table = TEXT_TABLE.load(AtomicOrdering::Relaxed);
        let mut names: Vec<usize> = keys.iter().filter_map(|&k| if table == 0 { None } else { text_entry(table, k) }).collect();
        names.sort_unstable();
        tracing::info!(stations = keys.len(), names = names.len(), "radio: the stations' names found");
        names
    });
}

/// The entry of `key` in the title's text table at `table` (layout: [`name_station`]).
fn text_entry(table: usize, key: u32) -> Option<usize> {
    let group: [u8; 272] = read_mem(table + ((key >> 7) % 4096) as usize * 272)?;
    (0..16).find_map(|s| {
        let slot = &group[16 + s * 16..32 + s * 16];
        (group[s] == (key & 0x7f) as u8 && slot[..4] == key.to_le_bytes())
            .then(|| usize::from_le_bytes(slot[8..16].try_into().unwrap()))
    })
}

/// A text with no string: the title takes it as missing.
static NO_TEXT: [u64; 2] = [0; 2];

/// A text entry is being read. While our station is tuned, the track names the radio list reads (title, then at once
/// its artist: 0.02 to 0.13 ms apart, over and over while the list is open) are read from our "now playing" entries
/// instead: YouTube Music's song. `None`: read `entry` as it is.
///
/// The list takes the string itself only when the track changes, and ours is one long track. So when the song has
/// changed, its names are missing for a moment: the list lets go of the old ones and takes the new.
pub fn now_playing_entry(entry: usize) -> Option<usize> {
    /// When a title was last read (microseconds), 0 once its artist was.
    static TITLE_AT: AtomicU64 = AtomicU64::new(0);
    /// When our station's name was last read, 0 since another station's was; the song last shown; missing until.
    static OURS_AT: AtomicU64 = AtomicU64::new(0);
    /// When the list came to our station from another (not: was opened again on ours, where it still has the names
    /// it took before).
    static CAME_AT: AtomicU64 = AtomicU64::new(0);
    static SHOWN: Mutex<String> = Mutex::new(String::new());
    static MISSING_UNTIL: AtomicU64 = AtomicU64::new(0);
    let now = || start().elapsed().as_micros() as u64 + 1;
    let (lo, hi) = (TRACKS[0].load(AtomicOrdering::Acquire), TRACKS[1].load(AtomicOrdering::Relaxed));
    if lo == 0 {
        return None;
    }
    if entry < lo || entry >= hi {
        if entry == OUR_NAME.load(AtomicOrdering::Relaxed) {
            let now = now();
            if OURS_AT.swap(now, AtomicOrdering::Relaxed) == 0 {
                CAME_AT.store(now, AtomicOrdering::Relaxed);
            }
        } else if let Some(names) = NAMES.get()
            && names.first().is_some_and(|&f| entry >= f)
            && names.binary_search(&entry).is_ok()
        {
            OURS_AT.store(0, AtomicOrdering::Relaxed);
        }
        return None;
    }
    let now = now();
    let ours_at = OURS_AT.load(AtomicOrdering::Relaxed);
    let just_shown = ours_at != 0 && now - ours_at < 1_500_000;
    if !just_shown && !(tuned_to_ours() && (ours_at != 0 || NAMES.get().is_none())) {
        return None;
    }
    let missing = now < MISSING_UNTIL.load(AtomicOrdering::Relaxed);
    let give = |e: &AtomicUsize| Some(if missing { NO_TEXT.as_ptr() as usize } else { e.load(AtomicOrdering::Relaxed) });
    let title_at = TITLE_AT.load(AtomicOrdering::Relaxed);
    if title_at != 0 && now - title_at < 5_000 {
        TITLE_AT.store(0, AtomicOrdering::Relaxed);
        return give(&NOW_ARTIST_ENTRY);
    }
    TITLE_AT.store(now, AtomicOrdering::Relaxed);
    let (artist, title) = now_playing_text();
    let song = format!("{artist} - {title}");
    let mut shown = SHOWN.lock().unwrap_or_else(|e| e.into_inner());
    if *shown != song {
        let first = shown.is_empty();
        *shown = song;
        write_text(NOW_TITLE.load(AtomicOrdering::Relaxed), &title);
        write_text(NOW_ARTIST.load(AtomicOrdering::Relaxed), &artist.to_uppercase());
        let came = CAME_AT.load(AtomicOrdering::Relaxed);
        if !first && (came == 0 || now - came >= 1_500_000) {
            MISSING_UNTIL.store(now + 400_000, AtomicOrdering::Relaxed);
            return Some(NO_TEXT.as_ptr() as usize);
        }
    }
    give(&NOW_TITLE_ENTRY)
}

/// YouTube Music's song as the helper wrote it into the ring ("artist - title"): (artist, title).
fn now_playing_text() -> (String, String) {
    let t = ring_title().unwrap_or_default();
    match t.split_once(" - ") {
        Some((a, b)) => (a.trim().to_string(), b.trim().to_string()),
        None => ("YouTube Music".to_string(), t),
    }
}

static CURRENT_TITLE: Mutex<String> = Mutex::new(String::new());

/// YouTube Music's current song as the helper last wrote it (checked once a second while a stream is fed).
fn ring_title() -> Option<String> {
    let t = CURRENT_TITLE.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if !t.is_empty() {
        return Some(t);
    }
    // Not fed yet: read the ring's title directly.
    let path = std::env::var_os("LARP_RADIO_FEED")?;
    let f = File::open(path).ok()?;
    let mut b = [0u8; 256];
    f.seek_read(&mut b, TITLE).ok()?;
    let end = b.iter().position(|&c| c == 0).unwrap_or(256);
    Some(String::from_utf8_lossy(&b[..end]).into_owned()).filter(|t| !t.is_empty())
}

