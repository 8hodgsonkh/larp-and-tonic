//! Host textures for the textures the title places, cut from heaps that
//! stay.
//!
//! A committed texture is an allocation of the graphics kernel's on
//! Microsoft's runtime, and the title places textures by the thousand a
//! second while it streams: a capture of a drive had 171,774 of them in
//! 150 s at 0.31 ms each on the title's render thread, 72% of the time of
//! its long frames. A texture placed in a heap that
//! is there already asks the kernel for nothing.
//!
//! The heaps and their pieces are D3D12 Memory Allocator's (`d3d12ma/`,
//! built by `build.rs`), behind the functions here: heaps of [`BLOCK`]
//! bytes in two pools of the layer's, by what they may hold
//! (`d3d12ma/shim.cpp` has why the pools are the layer's and their heaps of
//! one size), and a piece taken back when the host destroys the texture
//! placed in it (the piece is the texture's private data).
//!
//! Whether a heap may be made for a texture is the budget's word
//! (`crate::cardmem::may_grow`): while the card's use with one more heap is
//! at or under the target, it may; from there a texture takes free space of
//! the heaps there are, which `crate::mips` holds free by dropping kept
//! textures. A texture that finds no room there has a heap made all the
//! same, counted: it is one the title shows. A texture larger than a heap
//! has a heap of its own, counted.
//!
//! A texture that takes 128 KiB or less at the default 64 KiB is placed
//! on 4 KiB instead where the host allows it and it then takes less
//! (`d3d12ma/shim.cpp` `on_4k`): the title streams tens of thousands of
//! textures smaller than 64 KiB, and at the default each takes that. They
//! have heaps of their own, so that their coming and going leaves the
//! larger textures' heaps whole spaces.
//! Counted with the budget's line (`crate::cardmem`).
//!
//! The layer lets a texture go only once the submissions that name
//! it have finished, so a piece is not taken again while the card may use
//! it. A piece holds what the texture before it held: the levels a
//! placement shows are uploaded before they are read
//! (`crate::texevents`).

use std::ffi::c_void;
use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATES, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};
use windows::core::{HRESULT, Interface};

unsafe extern "C" {
    fn larp_d3d12ma_create(device: *mut c_void, adapter: *mut c_void, block: u64, heaps: *mut *mut c_void) -> HRESULT;
    fn larp_d3d12ma_texture(
        heaps: *mut c_void,
        device: *mut c_void,
        desc: *const D3D12_RESOURCE_DESC,
        state: i32,
        grow: i32,
        texture: *mut *mut c_void,
        bytes: *mut u64,
        how: *mut u32,
        saved: *mut u64,
    ) -> HRESULT;
    fn larp_d3d12ma_bytes(heaps: *mut c_void, all: *mut u64, taken: *mut u64);
    fn larp_d3d12ma_blocks(heaps: *mut c_void, count: *mut u64, bytes: *mut u64);
    fn larp_d3d12ma_piece(
        heaps: *mut c_void,
        size: u64,
        alignment: u64,
        target: i32,
        small: i32,
        grow: i32,
        piece: *mut *mut c_void,
        heap: *mut *mut c_void,
        offset: *mut u64,
        how: *mut u32,
    ) -> HRESULT;
    fn larp_d3d12ma_attach(piece: *mut c_void, texture: *mut c_void) -> HRESULT;
    fn larp_d3d12ma_let_go(piece: *mut c_void);
}

/// The size of a heap of the pools': textures of up to this are cut from
/// such heaps (the allocator's own default size for its heaps).
pub(crate) const BLOCK: u64 = 64 << 20;

/// The allocator and its pools (the shim's `Heaps`), kept for the run.
struct Allocator(*mut c_void);
// SAFETY: D3D12 Memory Allocator's allocator is made for use from any
// thread (its own locks).
unsafe impl Send for Allocator {}
// SAFETY: as above.
unsafe impl Sync for Allocator {}

static ALLOCATOR: OnceLock<Option<Allocator>> = OnceLock::new();

fn allocator(host: &crate::host::Host) -> Option<&'static Allocator> {
    ALLOCATOR
        .get_or_init(|| {
            // SAFETY: plain queries and object creation; the allocator
            // holds the device and the adapter it is given.
            let made = unsafe {
                (|| -> windows::core::Result<Allocator> {
                    let adapter: IDXGIAdapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?
                        .EnumAdapterByLuid(host.device.GetAdapterLuid())?;
                    let mut allocator = std::ptr::null_mut();
                    larp_d3d12ma_create(host.device.as_raw(), adapter.as_raw(), BLOCK, &mut allocator).ok()?;
                    Ok(Allocator(allocator))
                })()
            };
            match made {
                Ok(allocator) => {
                    tracing::info!(
                        "placed textures: host textures cut from D3D12 Memory Allocator's heaps of {} MB in the \
                         layer's pools, a heap made while the card's budget allows",
                        BLOCK >> 20
                    );
                    Some(allocator)
                }
                Err(e) => {
                    tracing::error!(error = %e, "placed textures: no allocator for their host textures: none is made");
                    None
                }
            }
        })
        .as_ref()
}

/// A host texture of `desc` (the host's layout) in `state`, placed in a
/// piece of a heap of the allocator's (module comment: whether one may be
/// made for it). `None`, said once, if the allocator or the host refuses
/// it.
#[track_caller]
pub(crate) fn texture(
    host: &crate::host::Host,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    let allocator = allocator(host)?;
    let mut texture = std::ptr::null_mut();
    let (mut bytes, mut how, mut saved) = (0u64, 0u32, 0u64);
    let grow = crate::cardmem::may_grow(BLOCK);
    // SAFETY: the allocator and the device are live; `desc` is a whole
    // description the caller holds; the out pointers are ours.
    let made = unsafe {
        larp_d3d12ma_texture(
            allocator.0,
            host.device.as_raw(),
            desc,
            state.0,
            grow.into(),
            &mut texture,
            &mut bytes,
            &mut how,
            &mut saved,
        )
    };
    if made.is_err() || texture.is_null() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::error!(
                error = %windows::core::Error::from(made),
                bytes,
                "placed textures: a host texture could not be placed in a heap: none is made (said once)"
            );
        });
        return None;
    }
    match how & 3 {
        1 => crate::cardmem::add(crate::cardmem::PAST_TARGET, 1),
        2 => crate::cardmem::add(crate::cardmem::OWN_HEAP, 1),
        _ => {}
    }
    crate::cardmem::add(crate::cardmem::PLACED, 1);
    if how & 4 != 0 {
        crate::cardmem::add(crate::cardmem::PLACED_SMALL, 1);
        crate::cardmem::add(crate::cardmem::PLACED_SMALL_SAVED, saved);
    }
    crate::made::at("texture placed in a heap", bytes);
    // SAFETY: a reference the call gave us.
    Some(unsafe { ID3D12Resource::from_raw(texture) })
}

/// Whether the title's texture objects that would be committed are placed
/// in the pools' heaps instead ([`title_piece`]): `LARP_TITLE_TEXTURES_IN_HEAPS`
/// (opt-in: `1`, `on`, `true` or `yes`), and only under Wine, where
/// vkd3d-proton frees a committed texture's chunk with its last texture
/// (#1181). On native Windows the switch is ignored: committed, as before.
pub(crate) fn title_textures_in_heaps() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = title_textures_flag(std::env::var("LARP_TITLE_TEXTURES_IN_HEAPS").ok().as_deref());
        let on = asked && crate::host::on_wine();
        if asked {
            tracing::info!(
                on,
                wine = crate::host::on_wine(),
                "title textures: texture objects (not targets) placed in the layer's heaps that stay, not \
                 committed (LARP_TITLE_TEXTURES_IN_HEAPS; under Wine only)"
            );
        }
        on
    })
}

/// `LARP_TITLE_TEXTURES_IN_HEAPS` read: off unless `1`, `on`, `true` or `yes`.
fn title_textures_flag(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

/// A piece of a heap of the pools for a title's texture object, which the
/// caller places in it (`crate::resource` `host_texture`, with the
/// enhanced-barrier layout, clear value and castable formats the title's
/// texture has) and then gives the piece to ([`Piece::attach`]).
///
/// A committed texture's memory is its own, and vkd3d-proton cuts the small
/// ones from chunks of 16 MiB that it frees with their last texture: both go
/// back to the driver when the title releases the texture, and the title
/// reads some of them later (#1181: point-light shadow maps in a chunk, read
/// 51 s after it was freed; a 2048x2048 texture read 8 to 11 s after). A
/// piece of a heap here goes back to the allocator instead, and the heap
/// stays while any other texture has a piece of it (and D3D12 Memory
/// Allocator may keep one empty heap a pool for a while, by its own rule),
/// so such a read mostly finds memory. Nothing is held past what the allocator holds
/// already: a heap that empties goes back by the allocator's own rule.
pub(crate) struct Piece {
    piece: *mut c_void,
    heap: windows::Win32::Graphics::Direct3D12::ID3D12Heap,
    offset: u64,
}

impl Piece {
    pub(crate) fn heap(&self) -> &windows::Win32::Graphics::Direct3D12::ID3D12Heap {
        &self.heap
    }

    pub(crate) fn offset(&self) -> u64 {
        self.offset
    }

    /// `texture`, placed in the piece, holds it until the host destroys it.
    /// `false` where it cannot be made to: the caller lets the texture go.
    pub(crate) fn attach(mut self, texture: &ID3D12Resource) -> bool {
        let piece = std::mem::replace(&mut self.piece, std::ptr::null_mut());
        // SAFETY: a piece of ours and a live texture; the call takes our
        // reference on the piece.
        unsafe { larp_d3d12ma_attach(piece, texture.as_raw()) }.is_ok()
    }
}

impl Drop for Piece {
    fn drop(&mut self) {
        if !self.piece.is_null() {
            // SAFETY: a piece of ours no texture took.
            unsafe { larp_d3d12ma_let_go(self.piece) };
        }
    }
}

/// A piece for a texture of `desc` (castable to `casts`), where it fits a
/// heap (larger ones stay committed). A small texture that is no target is
/// put on 4 KiB where the host allows that and it then takes less: `desc`
/// then names that alignment, as the placed texture's description must.
pub(crate) fn title_piece(
    host: &crate::host::Host,
    desc: &mut windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC1,
    casts: &[u32],
) -> Option<Piece> {
    if !title_textures_in_heaps() {
        return None;
    }
    let allocator = allocator(host)?;
    let (size, alignment) = if casts.is_empty() {
        // SAFETY: a plain query on a live device.
        let info = unsafe { host.device.GetResourceAllocationInfo(0, &[plain_desc(desc)]) };
        (info.SizeInBytes, info.Alignment)
    } else {
        crate::poolheap::castable_info(host, &plain_desc(desc), casts)?
    };
    piece_for(allocator, &host.device, desc, size, alignment, casts.is_empty(), crate::cardmem::may_grow(BLOCK))
}

/// The plain description of `d` (no sampler feedback region), for the size queries.
fn plain_desc(d: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC1) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: d.Dimension,
        Alignment: d.Alignment,
        Width: d.Width,
        Height: d.Height,
        DepthOrArraySize: d.DepthOrArraySize,
        MipLevels: d.MipLevels,
        Format: d.Format,
        SampleDesc: d.SampleDesc,
        Layout: d.Layout,
        Flags: d.Flags,
    }
}

/// [`title_piece`] past the switch and the size query: a piece of
/// `allocator`'s heaps of `size` on `alignment` (what `device` answered for
/// `desc`, with its castable formats where it has any: `uncast` without), a
/// heap made for it if `grow`.
fn piece_for(
    allocator: &Allocator,
    device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
    desc: &mut windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC1,
    mut size: u64,
    mut alignment: u64,
    uncast: bool,
    grow: bool,
) -> Option<Piece> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT, D3D12_TEXTURE_LAYOUT_UNKNOWN, ID3D12Heap,
    };
    if size == u64::MAX || alignment == 0 || size > BLOCK {
        return None;
    }
    let target =
        (desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)).0 != 0;
    // Render and depth targets stay committed: a placed target needs a
    // discard or clear before its first use and the residency priority the
    // committed path gives it; the late reads of #1181 are of textures the
    // title samples, not of its targets.
    if target {
        return None;
    }
    // As `d3d12ma/shim.cpp` `on_4k`.
    let mut small = false;
    if !target
        && uncast
        && size <= 128 << 10
        && desc.Alignment == 0
        && desc.SampleDesc.Count == 1
        && desc.Layout == D3D12_TEXTURE_LAYOUT_UNKNOWN
    {
        let mut on = plain_desc(desc);
        on.Alignment = u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT);
        // SAFETY: as above.
        let info = unsafe { device.GetResourceAllocationInfo(0, &[on]) };
        if info.SizeInBytes != u64::MAX && info.Alignment == on.Alignment && info.SizeInBytes < size {
            (size, alignment, small) = (info.SizeInBytes, info.Alignment, true);
            desc.Alignment = on.Alignment;
        }
    }
    let (mut piece, mut heap, mut offset, mut how) = (std::ptr::null_mut(), std::ptr::null_mut(), 0u64, 0u32);
    // SAFETY: the allocator is live; the out pointers are ours.
    let taken = unsafe {
        larp_d3d12ma_piece(
            allocator.0,
            size,
            alignment,
            target.into(),
            small.into(),
            grow.into(),
            &mut piece,
            &mut heap,
            &mut offset,
            &mut how,
        )
    };
    if taken.is_err() || piece.is_null() {
        desc.Alignment = 0;
        return None;
    }
    // SAFETY: the piece's heap, live while the piece is; the clone is a
    // reference of our own.
    let Some(heap) = (unsafe { ID3D12Heap::from_raw_borrowed(&heap) }).cloned() else {
        // SAFETY: a piece of ours.
        unsafe { larp_d3d12ma_let_go(piece) };
        desc.Alignment = 0;
        return None;
    };
    match how & 3 {
        1 => crate::cardmem::add(crate::cardmem::PAST_TARGET, 1),
        2 => crate::cardmem::add(crate::cardmem::OWN_HEAP, 1),
        _ => {}
    }
    crate::cardmem::add(crate::cardmem::PLACED, 1);
    crate::made::at("title texture placed in a heap", size);
    Some(Piece { piece, heap, offset })
}

/// The bytes of the heaps on the card and, of them, those in pieces taken
/// (the allocator's own counts); `None` before the first texture. A piece
/// given back is free space of its heap, for the next texture: the heap
/// itself goes back to the system only when it is empty, so letting
/// textures go lowers the second figure and, as a rule, not the card's
/// memory in use.
pub(crate) fn bytes() -> Option<[u64; 2]> {
    let allocator = ALLOCATOR.get()?.as_ref()?;
    let (mut heaps, mut taken) = (0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe { larp_d3d12ma_bytes(allocator.0, &mut heaps, &mut taken) };
    Some([heaps, taken])
}

/// The pools' heaps, their count and bytes, and the bytes of all the
/// allocator's heaps (the rest are heaps of one texture); `None` before
/// the first texture. A pass over the heaps: for a line, not a frame.
pub(crate) fn blocks() -> Option<[u64; 3]> {
    let allocator = ALLOCATOR.get()?.as_ref()?;
    let (mut count, mut pooled, mut all, mut taken) = (0u64, 0u64, 0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe {
        larp_d3d12ma_blocks(allocator.0, &mut count, &mut pooled);
        larp_d3d12ma_bytes(allocator.0, &mut all, &mut taken);
    }
    Some([count, pooled, all])
}

#[cfg(test)]
mod search_tests {
    //! The allocator's search of one heap (`BlockMetadata_TLSF::
    //! CreateAllocationRequest`), on virtual blocks: no device.
    use std::ffi::c_void;
    use std::time::{Duration, Instant};

    unsafe extern "C" {
        fn larp_d3d12ma_test_heap(pieces: u32, piece: u64) -> *mut c_void;
        fn larp_d3d12ma_test_ask(heap: *mut c_void, bytes: u64, align: u64, rounds: u32) -> u32;
        fn larp_d3d12ma_test_heap_of(sizes: *const u64, count: u32, holes: u32) -> *mut c_void;
        fn larp_d3d12ma_test_place(heap: *mut c_void, bytes: u64, align: u64, flags: u32) -> u64;
        fn larp_d3d12ma_test_heap_free(heap: *mut c_void);
    }

    /// `ALLOCATION_FLAG_STRATEGY_MIN_MEMORY` and `_MIN_TIME`.
    const MIN_MEMORY: u32 = 0x0001_0000;
    const MIN_TIME: u32 = 0x0002_0000;

    const PIECE: u64 = 64 << 10;

    /// A heap of `pieces` 64 KiB pieces with every other one free.
    struct Fragmented(*mut c_void);

    impl Fragmented {
        fn new(pieces: u32) -> Self {
            // SAFETY: a plain function of the shim's; no device is used.
            let heap = unsafe { larp_d3d12ma_test_heap(pieces, PIECE) };
            assert!(!heap.is_null());
            Self(heap)
        }

        /// How many of `rounds` requests for `bytes` the heap refuses.
        fn refused(&self, bytes: u64, rounds: u32) -> u32 {
            // SAFETY: the heap is live until drop.
            unsafe { larp_d3d12ma_test_ask(self.0, bytes, PIECE, rounds) }
        }

        /// What one refusal of two pieces' bytes takes: the least of
        /// several timed runs.
        fn refusal(&self, rounds: u32) -> Duration {
            let run = || {
                let from = Instant::now();
                assert_eq!(self.refused(2 * PIECE, rounds), rounds);
                from.elapsed() / rounds
            };
            (0..7).map(|_| run()).min().unwrap()
        }
    }

    impl Drop for Fragmented {
        fn drop(&mut self) {
            // SAFETY: made by `new`, freed once.
            unsafe { larp_d3d12ma_test_heap_free(self.0) }
        }
    }

    #[test]
    fn a_fragmented_heap_places_what_fits_and_refuses_what_does_not() {
        let heap = Fragmented::new(1024);
        assert_eq!(heap.refused(PIECE / 4, 64), 0);
        assert_eq!(heap.refused(PIECE, 64), 0);
        assert_eq!(heap.refused(PIECE + 1, 64), 64);
        assert_eq!(heap.refused(2 * PIECE, 64), 64);
        assert_eq!(heap.refused(PIECE, 64), 0, "a refusal leaves the heap as it was");
    }

    /// The search still goes on to the lists of larger pieces when the
    /// first one it finds does not fit: a 96 KiB hole at 64 KiB cannot
    /// hold 64 KiB on 256 KiB, the 128 KiB hole at 256 KiB can, and it is
    /// in a later list.
    #[test]
    fn a_piece_in_a_later_list_is_found_when_the_first_fails_alignment() {
        const K: u64 = 1 << 10;
        let sizes = [64 * K, 96 * K, 96 * K, 128 * K, 128 * K];
        // SAFETY: plain functions of the shim's; no device is used.
        let heap = Fragmented(unsafe { larp_d3d12ma_test_heap_of(sizes.as_ptr(), 5, 0b01010) });
        assert!(!heap.0.is_null());
        // SAFETY: the heap is live until drop.
        let place = |bytes, align, flags| unsafe { larp_d3d12ma_test_place(heap.0, bytes, align, flags) };
        assert_eq!(place(96 * K, 1, MIN_MEMORY), 64 * K, "the first hole is where the test means it to be");
        assert_eq!(place(128 * K, 1, MIN_MEMORY), 256 * K, "and the second");
        for (flags, name) in [(0, "default"), (MIN_TIME, "MIN_TIME"), (MIN_MEMORY, "MIN_MEMORY")] {
            assert_eq!(place(64 * K, 256 * K, flags), 256 * K, "{name}");
        }
        assert_eq!(place(64 * K, 512 * K, 0), u64::MAX, "no hole starts on 512 KiB");
    }

    /// The search gives the same answers as the released file's, so
    /// only its cost can be told apart: it must not walk every free
    /// piece of a heap to refuse. The assertion is on the ratio of two
    /// times measured here, each the least of seven runs: about 1 now,
    /// about 300 with the released file (113 us against 0.36 us).
    #[test]
    fn a_refusal_does_not_walk_the_free_pieces() {
        let (few, many) = (Fragmented::new(16), Fragmented::new(64 << 10));
        let (few, many) = (few.refusal(20_000), many.refusal(200));
        println!("a refusal by a heap of 8 free pieces {few:?}, of 32,768 free pieces {many:?}");
        assert!(many < few * 32, "8 free pieces {few:?}, 32,768 free pieces {many:?}");
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Allocator, BLOCK, larp_d3d12ma_blocks, larp_d3d12ma_bytes, larp_d3d12ma_create, piece_for, plain_desc,
        title_textures_flag,
    };

    #[test]
    fn title_textures_flag_defaults_off_and_respects_on_values() {
        assert!(!title_textures_flag(None));
        for on in ["1", "on", "ON", "true", "Yes", " 1 ", "1\r\n"] {
            assert!(title_textures_flag(Some(on)), "{on:?} should place title textures in heaps");
        }
        for off in ["", "0", "off", "OFF", "false", "No", " 0 ", "0\r\n", "2"] {
            assert!(!title_textures_flag(Some(off)), "{off:?} should leave title textures committed");
        }
    }

    /// #1181: the title reads some textures after it releases them. A title
    /// texture placed in a piece gives the piece back when the host destroys
    /// it, while its heap stays as long as another texture has a piece of it
    /// (so a late read lands in mapped memory); the next texture takes the
    /// freed space with no new heap; once every texture is gone the heaps go
    /// back by the allocator's own rule (at most one empty heap a pool),
    /// nothing held past it; and a piece no texture took goes back. With the
    /// debug layer, where there is one: no warning or error, and the device
    /// stays.
    #[test]
    #[ignore = "requires a D3D12 device"]
    fn title_pieces_are_taken_again_and_their_heaps_go_back_by_the_allocators_rule() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_BARRIER_LAYOUT_COMMON, D3D12_INFO_QUEUE_FILTER, D3D12_INFO_QUEUE_FILTER_DESC,
            D3D12_MESSAGE_SEVERITY, D3D12_MESSAGE_SEVERITY_INFO, D3D12_MESSAGE_SEVERITY_MESSAGE,
            D3D12_RESOURCE_DESC1, D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_TEXTURE_LAYOUT_UNKNOWN,
            D3D12CreateDevice, D3D12GetDebugInterface, ID3D12Debug, ID3D12Device, ID3D12Device10, ID3D12InfoQueue,
            ID3D12Resource,
        };
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_BC3_UNORM, DXGI_SAMPLE_DESC};
        use windows::Win32::Graphics::Dxgi::{
            CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4,
        };
        use windows::core::Interface;
        // The debug layer removes the devices the process made before it
        // (descriptor::host's test): a process of its own.
        const CHILD: &str = "LARP_TEST_DEBUG_LAYER_CHILD";
        const NAME: &str =
            "texheap::tests::title_pieces_are_taken_again_and_their_heaps_go_back_by_the_allocators_rule";
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new(std::env::current_exe().expect("this test binary"))
                .args(["--exact", NAME, "--ignored", "--test-threads=1", "--nocapture"])
                .env(CHILD, "1")
                .output()
                .expect("the test binary started again");
            let said = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            assert!(out.status.success() && said.contains("1 passed;"), "{said}");
            return;
        }
        // SAFETY: plain D3D12 calls on objects made here; the allocator is
        // made on this device and outlives every piece taken of it.
        unsafe {
            let mut debug: Option<ID3D12Debug> = None;
            if D3D12GetDebugInterface(&mut debug).is_ok()
                && let Some(debug) = &debug
            {
                debug.EnableDebugLayer();
            }
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).expect("a device");
            let device = device.expect("a device");
            let queue: Option<ID3D12InfoQueue> = device.cast().ok();
            println!("debug layer: {}", if queue.is_some() { "on" } else { "none on this host" });
            if let Some(queue) = &queue {
                let mut deny: [D3D12_MESSAGE_SEVERITY; 2] =
                    [D3D12_MESSAGE_SEVERITY_INFO, D3D12_MESSAGE_SEVERITY_MESSAGE];
                let filter = D3D12_INFO_QUEUE_FILTER {
                    DenyList: D3D12_INFO_QUEUE_FILTER_DESC {
                        NumSeverities: deny.len() as u32,
                        pSeverityList: deny.as_mut_ptr(),
                        ..Default::default()
                    },
                    ..Default::default()
                };
                queue.PushStorageFilter(&filter).expect("a storage filter");
                queue.ClearStoredMessages();
            }
            let placer: ID3D12Device10 = device.cast().expect("CreatePlacedResource2 (ID3D12Device10)");
            let adapter: IDXGIAdapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
                .and_then(|f| f.EnumAdapterByLuid(device.GetAdapterLuid()))
                .expect("the device's adapter");
            let mut raw = std::ptr::null_mut();
            larp_d3d12ma_create(device.as_raw(), adapter.as_raw(), BLOCK, &mut raw).ok().expect("the allocator");
            let allocator = Allocator(raw);
            let heaps = || {
                let (mut count, mut bytes) = (0u64, 0u64);
                larp_d3d12ma_blocks(raw, &mut count, &mut bytes);
                count
            };
            let taken = || {
                let (mut all, mut taken) = (0u64, 0u64);
                larp_d3d12ma_bytes(raw, &mut all, &mut taken);
                taken
            };
            let quiet = |what: &str| {
                if let Some(queue) = &queue {
                    let n = queue.GetNumStoredMessages();
                    assert_eq!(n, 0, "{what}: {n} warnings or errors from the debug layer");
                }
                device.GetDeviceRemovedReason().expect(what);
            };
            // The report's texture: 2048x2048 BC3 with its levels, read 8 to
            // 11 s after the title released it.
            let bc3 = D3D12_RESOURCE_DESC1 {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 2048,
                Height: 2048,
                DepthOrArraySize: 1,
                MipLevels: 12,
                Format: DXGI_FORMAT_BC3_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                ..Default::default()
            };
            let size = device.GetResourceAllocationInfo(0, &[plain_desc(&bc3)]).SizeInBytes;
            // A texture placed as `crate::resource` `host_texture` places it:
            // its heap (as a pointer) and the texture.
            let place = || -> (usize, ID3D12Resource) {
                let mut desc = bc3;
                let info = device.GetResourceAllocationInfo(0, &[plain_desc(&desc)]);
                let piece = piece_for(&allocator, &device, &mut desc, info.SizeInBytes, info.Alignment, true, true)
                    .expect("a piece");
                let heap = piece.heap().as_raw() as usize;
                let mut texture: Option<ID3D12Resource> = None;
                placer
                    .CreatePlacedResource2(
                        piece.heap(),
                        piece.offset(),
                        &desc,
                        D3D12_BARRIER_LAYOUT_COMMON,
                        None,
                        None,
                        &mut texture,
                    )
                    .expect("a texture placed in the piece");
                let texture = texture.expect("a texture placed in the piece");
                assert!(piece.attach(&texture), "the texture holds its piece");
                (heap, texture)
            };

            let (heap_a, a) = place();
            let (heap_b, b) = place();
            assert_eq!(heap_a, heap_b, "two textures of this size share a heap");
            assert_eq!(heaps(), 1);
            let held = taken();
            assert_eq!(held, 2 * size);
            quiet("two textures placed");

            // The title releases one: its piece goes back, its heap stays
            // while the other has a piece of it.
            drop(a);
            assert_eq!(taken(), held - size, "the released texture's piece went back to the allocator");
            assert_eq!(heaps(), 1, "the heap stays while another texture has a piece of it");

            // The next texture takes free space of that heap: no new heap.
            let (heap_c, c) = place();
            assert_eq!(heap_c, heap_a, "the next texture is placed in the heap there is");
            assert_eq!(heaps(), 1, "no heap made for it");
            assert_eq!(taken(), held);

            // A piece no texture took goes back.
            let mut desc = bc3;
            let piece = piece_for(&allocator, &device, &mut desc, size, 64 << 10, true, true).expect("a piece");
            assert_eq!(taken(), held + size);
            drop(piece);
            assert_eq!(taken(), held, "a piece no texture took went back");

            // Several heaps' worth, then every texture gone: the heaps go
            // back by the allocator's rule, at most one empty heap kept.
            let many: Vec<_> = (0..2 * (BLOCK / size) + 1).map(|_| place()).collect();
            assert!(heaps() >= 2, "{} heaps for {} textures", heaps(), many.len() + 2);
            quiet("several heaps of textures placed");
            drop((b, c, many));
            assert_eq!(taken(), 0, "every piece went back");
            assert!(heaps() <= 1, "{} empty heaps kept: none is held past the allocator's rule", heaps());
            quiet("every texture released");
        }
    }
}
