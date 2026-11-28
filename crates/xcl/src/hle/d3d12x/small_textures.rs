//! Pack small committed-fallback textures into independent D3D12 heaps.
//! Each placement gets a fresh range, so the texture's ordinary upload and lifetime paths
//! apply without introducing a new alias or reusing pages before an earlier GPU use retires.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

use crate::util::HRESULT;

const ALIGNMENT: u64 = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT as u64;
const HEAP_BYTES: u64 = 4 << 20;
const MAX_HEAPS: usize = 16;

struct Heap {
    native: ID3D12Heap,
    next: u64,
}

struct Pool {
    device: usize,
    heaps: Vec<Heap>,
}

static POOL: Mutex<Option<Pool>> = Mutex::new(None);

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_SMALL_TEXTURES").is_ok_and(|v| v.trim() == "1"))
}

fn reserve(next: &mut u64, bytes: u64) -> Option<u64> {
    let first = *next;
    let end = first.checked_add(bytes)?.checked_next_multiple_of(ALIGNMENT)?;
    if end > HEAP_BYTES {
        return None;
    }
    *next = end;
    Some(first)
}

fn eligible(desc: &D3D12_RESOURCE_DESC) -> bool {
    matches!(desc.Dimension, D3D12_RESOURCE_DIMENSION_TEXTURE1D | D3D12_RESOURCE_DIMENSION_TEXTURE2D)
        && desc.Flags == D3D12_RESOURCE_FLAG_NONE
        && desc.Layout == D3D12_TEXTURE_LAYOUT_UNKNOWN
        && desc.SampleDesc.Count == 1
}

pub(super) unsafe fn place(
    this: *mut c_void, desc: D3D12_RESOURCE_DESC, state: u32, clear: *const c_void,
    riid: *const windows_sys::core::GUID, ppv: *mut *mut c_void,
) -> Option<HRESULT> {
    if !enabled() || !eligible(&desc) || !clear.is_null() || ppv.is_null() {
        return None;
    }
    let dev = ID3D12Device::from_raw_borrowed(&this)?;
    let desc = D3D12_RESOURCE_DESC { Alignment: ALIGNMENT, ..desc };
    let info = dev.GetResourceAllocationInfo(0, &[desc]);
    if info.Alignment != ALIGNMENT || info.SizeInBytes == 0 || info.SizeInBytes > D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64 {
        return None;
    }
    let (heap, offset) = {
        let mut slot = POOL.lock().unwrap();
        let pool = slot.get_or_insert_with(|| Pool { device: this as usize, heaps: Vec::new() });
        if pool.device != this as usize {
            return None;
        }
        if let Some(existing) = pool.heaps.iter_mut().find_map(|heap| {
            reserve(&mut heap.next, info.SizeInBytes).map(|offset| (heap.native.clone(), offset))
        }) {
            existing
        } else {
            if pool.heaps.len() == MAX_HEAPS {
                return None;
            }
            let props = D3D12_HEAP_DESC {
                SizeInBytes: HEAP_BYTES,
                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
                ..Default::default()
            };
            let mut native: Option<ID3D12Heap> = None;
            dev.CreateHeap(&props, &mut native).ok()?;
            let native = native?;
            let mut next = 0;
            let offset = reserve(&mut next, info.SizeInBytes)?;
            pool.heaps.push(Heap { native: native.clone(), next });
            (native, offset)
        }
    };
    let hr = super::real::dev_create_placed_resource(
        this, heap.as_raw() as usize, offset as usize, &desc as *const _ as usize,
        state as usize, 0, riid, ppv,
    );
    if hr < 0 || (*ppv).is_null() {
        return None;
    }
    static COUNT: AtomicU64 = AtomicU64::new(0);
    let count = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
    if count == 1 || count.is_power_of_two() {
        let mib = heap_bytes_for(this as usize) >> 20;
        crate::xlog_info!("D3D12.X: {count} small fallback textures packed so far, {mib} MiB in backing heaps");
    }
    Some(hr)
}

pub(super) fn heap_bytes_for(device: usize) -> u64 {
    POOL.lock().unwrap().as_ref().filter(|pool| pool.device == device)
        .map_or(0, |pool| pool.heaps.len() as u64 * HEAP_BYTES)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placements_use_fresh_aligned_space_and_preserve_the_bump_on_failure() {
        let mut next = HEAP_BYTES - 3 * ALIGNMENT;
        assert_eq!(reserve(&mut next, ALIGNMENT + 1), Some(HEAP_BYTES - 3 * ALIGNMENT));
        assert_eq!(next, HEAP_BYTES - ALIGNMENT);
        assert_eq!(reserve(&mut next, ALIGNMENT + 1), None);
        assert_eq!(reserve(&mut next, ALIGNMENT), Some(HEAP_BYTES - ALIGNMENT));
        assert_eq!(reserve(&mut next, 1), None);
    }

    #[test]
    fn packing_accepts_only_small_sampled_texture_kinds() {
        let mut desc = D3D12_RESOURCE_DESC::default();
        desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE1D;
        desc.SampleDesc.Count = 1;
        assert!(eligible(&desc));
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        assert!(!eligible(&desc));
        desc.Flags = D3D12_RESOURCE_FLAG_NONE;
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        assert!(!eligible(&desc));
    }
}
