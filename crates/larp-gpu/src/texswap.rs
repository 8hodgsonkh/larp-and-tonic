//! Swapping one of the title's textures for a picture of ours (the radio station logo): a texture is known by a
//! fingerprint of the title's own bytes (FNV-1a of its first 64 KiB, the same every run). `LARP_TEX_PROBE=1` logs
//! the fingerprint, format and size of every 256x256 texture fed and dumps its first level (rows packed) to
//! `LARP_TEX_DUMP`; `LARP_TEX_SWAP=<fingerprint hex>=<file>` replaces that texture's first level with the file's
//! bytes (already in its format, rows packed, as the dump).

use std::sync::OnceLock;

use crate::texture::Part;

fn probe_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_TEX_PROBE").is_ok_and(|v| v.trim() == "1"))
}

fn swap() -> Option<&'static (u64, Vec<u8>)> {
    static SWAP: OnceLock<Option<(u64, Vec<u8>)>> = OnceLock::new();
    SWAP.get_or_init(|| {
        let v = std::env::var("LARP_TEX_SWAP").ok()?;
        let (fp, path) = v.split_once('=')?;
        let fp = u64::from_str_radix(fp.trim().trim_start_matches("0x"), 16).ok()?;
        let bytes = match path.trim() {
            "builtin" => include_bytes!("hazza-fm.bc7").to_vec(),
            path => std::fs::read(path).ok()?,
        };
        tracing::info!(fingerprint = format_args!("{fp:016x}"), bytes = bytes.len(), "texswap: will replace a texture");
        Some((fp, bytes))
    })
    .as_ref()
}

fn fingerprint(tiled: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in &tiled[..tiled.len().min(65536)] {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// After a texture was detiled from `tiled` into the upload memory `data` (its subresources `parts`, at their
/// footprints' offsets from `data`).
pub(crate) fn fed(tiled: &[u8], data: *mut u8, parts: &[Part]) {
    let probe = probe_on();
    let swap = swap();
    if !probe && swap.is_none() {
        return;
    }
    let Some(p0) = parts.iter().find(|p| p.mip == 0 && p.slice == 0) else { return };
    let fmt = p0.footprint.Footprint.Format.0;
    if p0.footprint.Footprint.Width != 256 || p0.footprint.Footprint.Height != 256 {
        return;
    }
    let fp = fingerprint(tiled);
    let f = &p0.footprint;
    let row = |pitch_rows: u32| (f.Footprint.RowPitch as usize, pitch_rows as usize);
    let (pitch, rows) = row(p0.rows);
    if probe {
        static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 400 {
            tracing::info!(fingerprint = format_args!("{fp:016x}"), format = fmt, parts = parts.len(),
                pitch, rows, "texswap: 256x256 texture fed");
            if let Some(dir) = std::env::var_os("LARP_TEX_DUMP") {
                let mut out = Vec::with_capacity(pitch * rows);
                // SAFETY: the upload memory the detile just wrote, this part's rows at its offset.
                let src = unsafe { std::slice::from_raw_parts(data.add(f.Offset as usize), pitch * rows) };
                out.extend_from_slice(src);
                let path = std::path::Path::new(&dir).join(format!("{fp:016x}_f{fmt}_p{pitch}_r{rows}.bin"));
                let _ = std::fs::write(path, out);
            }
        }
    }
    if let Some((want, bytes)) = swap
        && *want == fp
    {
        // The file's rows are packed: as many bytes a row as the texture's packed row (pitch may be wider).
        let packed = bytes.len() / rows.max(1);
        let n = packed.min(pitch);
        for r in 0..rows {
            // SAFETY: row `r` of this part in the upload memory; the file has `rows` rows of `packed` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr().add(r * packed), data.add(f.Offset as usize + r * pitch), n);
            }
        }
        tracing::info!(fingerprint = format_args!("{fp:016x}"), "texswap: texture replaced");
    }
}
