//! A mandatory two-pass draw that cannot allocate its local scratch can use a bounded
//! D3D12 L0 UAV. The checked-out bytes remain charged through GPU completion.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

use super::{reserve, uav_buffer, TwoPassBuf};

static ALIVE: AtomicU64 = AtomicU64::new(0);
static MADE: AtomicU64 = AtomicU64::new(0);
static DENIED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static PROBE: Mutex<Probe> = Mutex::new(Probe { adapter: None, denied: None });

pub(super) struct Credit {
    bytes: u64,
    meter: &'static AtomicU64,
}

impl Credit {
    fn take(meter: &'static AtomicU64, bytes: u64, limit: u64) -> Option<Self> {
        if reserve(meter, bytes, limit) { Some(Self { bytes, meter }) } else { None }
    }
}

impl Drop for Credit {
    fn drop(&mut self) { self.meter.fetch_sub(self.bytes, Ordering::Relaxed); }
}

#[cfg(test)]
thread_local! {
    pub(super) static TEST_LIMIT: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

fn configured_limit() -> u64 {
    #[cfg(test)]
    if let Some(limit) = TEST_LIMIT.get() { return limit; }
    static LIMIT: OnceLock<u64> = OnceLock::new();
    *LIMIT.get_or_init(|| std::env::var("XCL_TWO_PASS_NONLOCAL_MB").ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .and_then(|mb| mb.checked_mul(1 << 20)).unwrap_or(0))
}

pub(super) fn report(fenced: u64) {
    let limit = configured_limit();
    if limit != 0 {
        crate::xlog_info!("D3D12.X: two-pass L0: {} made, {} KiB alive ({} KiB awaiting fences), {} MiB configured, {} admission denials, {} creation failures",
            MADE.load(Ordering::Relaxed), ALIVE.load(Ordering::Relaxed) >> 10, fenced >> 10,
            limit >> 20, DENIED.load(Ordering::Relaxed), FAILED.load(Ordering::Relaxed));
    }
}

#[derive(Clone, Copy, Debug)]
struct Room {
    nonlocal: u64,
    commit: u64,
    physical: u64,
}

impl Room {
    // Charge all of our outstanding buffers against at most half the smallest currently
    // available budget. Other allocations and paged out spill buffers still count.
    fn limit(self, configured: u64) -> u64 {
        configured.min(self.nonlocal.min(self.commit).min(self.physical) / 2)
    }
}

type AdapterId = (u32, i32);

struct Probe {
    adapter: Option<(AdapterId, IDXGIAdapter3)>,
    denied: Option<(AdapterId, u64, u64, Instant)>,
}

impl Probe {
    unsafe fn room(&mut self, dev: &ID3D12Device, id: AdapterId) -> Option<Room> {
        if !self.adapter.as_ref().is_some_and(|(key, _)| *key == id) {
            let factory: IDXGIFactory4 = CreateDXGIFactory1().ok()?;
            let adapter: IDXGIAdapter3 = factory.EnumAdapterByLuid(dev.GetAdapterLuid()).ok()?;
            self.adapter = Some((id, adapter));
        }
        let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        self.adapter.as_ref()?.1.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut info).ok()?;
        let mut os: MEMORYSTATUSEX = std::mem::zeroed();
        os.dwLength = std::mem::size_of_val(&os) as u32;
        if info.Budget == 0 || GlobalMemoryStatusEx(&mut os) == 0 { return None; }
        let (used, limit) = crate::host::system_commit();
        Some(Room {
            nonlocal: info.Budget.saturating_sub(info.CurrentUsage),
            commit: limit.saturating_sub(used).min(os.ullAvailPageFile),
            physical: os.ullAvailPhys,
        })
    }
}

fn note_denied(bytes: u64, limit: u64, room: Option<Room>, why: &str) {
    let n = DENIED.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        crate::xlog_info!("D3D12.X: two-pass L0 denied #{n}, {why}: {} KiB requested, {} MiB alive, {} MiB configured, headroom bytes {room:?}",
            bytes >> 10, ALIVE.load(Ordering::Relaxed) >> 20, limit >> 20);
    }
}

pub(super) fn reserve_mandatory(list: *mut std::ffi::c_void, bytes: u64) -> Option<Reservation> {
    let limit = configured_limit();
    if limit == 0 { return None; }
    // Unidentified or bundle recordings may retire by age alone. Additional buffers only
    // belong to identified direct recordings with an allocator to fall back to.
    if !super::super::alloc_pool::enabled()
        || super::super::list_x::tracked_list_type(list) != Some(D3D12_COMMAND_LIST_TYPE_DIRECT)
        || !super::with(list, |s| s.allocator != 0 && !s.res_untracked)
    {
        note_denied(bytes, limit, None, "untracked recording");
        return None;
    }
    Reservation::take(bytes, limit)
}

pub(super) unsafe fn mandatory(list: *mut std::ffi::c_void, dev: &ID3D12Device, bytes: u64, what: &str) -> Option<TwoPassBuf> {
    reserve_mandatory(list, bytes)?.create(dev, what)
}

#[cfg(test)]
pub(super) fn alive_bytes() -> u64 { ALIVE.load(Ordering::Relaxed) }

#[cfg(test)]
pub(super) fn creation_attempts() -> u64 { MADE.load(Ordering::Relaxed) + FAILED.load(Ordering::Relaxed) }

#[cfg(test)]
pub(super) unsafe fn make(dev: &ID3D12Device, bytes: u64, what: &str, limit: u64) -> Option<TwoPassBuf> {
    Reservation::take(bytes, limit)?.create(dev, what)
}

/// Claim the configured credit before picking records for an indirect pair. Materialize
/// only after the other parts of that draw are viable, with fresh OS and adapter budgets.
pub(super) struct Reservation {
    credit: Credit,
    limit: u64,
}

impl Reservation {
    fn take(bytes: u64, limit: u64) -> Option<Self> {
        if limit == 0 { return None; }
        let allocated = bytes.checked_next_multiple_of(u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT))?;
        let Some(credit) = Credit::take(&ALIVE, allocated, limit) else {
            note_denied(allocated, limit, None, "credit limit");
            return None;
        };
        Some(Self { credit, limit })
    }

    pub(super) fn bytes(&self) -> u64 { self.credit.bytes }

    pub(super) unsafe fn create(self, dev: &ID3D12Device, what: &str) -> Option<TwoPassBuf> {
        let Self { credit, limit } = self;
        let allocated = credit.bytes;
        let luid = dev.GetAdapterLuid();
        let id = (luid.LowPart, luid.HighPart);
        let mut probe = PROBE.lock().unwrap();
        let claimed = ALIVE.load(Ordering::Relaxed);
        let before = claimed - allocated;
        let now = Instant::now();
        if probe.denied.is_some_and(|(old, min, held, until)| old == id && allocated >= min && before >= held && now < until) {
            note_denied(allocated, limit, None, "recently denied or failed allocation");
            return None;
        }
        let room = probe.room(dev, id);
        if !room.is_some_and(|r| claimed <= r.limit(limit)) {
            probe.denied = Some((id, allocated, before, now + Duration::from_millis(100)));
            note_denied(allocated, limit, room, "adapter or system headroom");
            return None;
        }
        // Credit covers simultaneously admitted creations, including any driver allocation
        // that fails before returning a resource.
        drop(probe);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM, CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0, CreationNodeMask: 1, VisibleNodeMask: 1,
        };
        let res = match uav_buffer(dev, allocated, what, &heap) {
            Ok(r) => r,
            Err(e) => {
                let n = FAILED.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() { crate::xlog_warn!("D3D12.X: two-pass L0 creation failed #{n}: {e}"); }
                PROBE.lock().unwrap().denied = Some((id, allocated, before, Instant::now() + Duration::from_millis(100)));
                return None;
            }
        };
        let n = MADE.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            crate::xlog_info!("D3D12.X: two-pass L0 {what} #{n}: {} KiB, {} MiB alive, {} MiB configured, {} admission denials, {} creation failures, headroom bytes {room:?}",
                allocated >> 10, ALIVE.load(Ordering::Relaxed) >> 20, limit >> 20, DENIED.load(Ordering::Relaxed), FAILED.load(Ordering::Relaxed));
        }
        Some(TwoPassBuf { res, bytes: allocated, dev: dev.as_raw() as usize, nonlocal: Some(credit) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admission_uses_available_adapter_commit_and_physical_headroom() {
        for (nonlocal, commit, physical, configured, expected) in [
            (80, 140, 200, 99, 40), (80, 20, 200, 99, 10), (80, 140, 6, 99, 3),
            (80, 140, 200, 12, 12), (0, 20, 40, 99, 0), (80, 0, 80, 99, 0),
        ] {
            assert_eq!(Room { nonlocal, commit, physical }.limit(configured), expected);
        }
    }

    #[test]
    fn simultaneous_creations_hold_credits_until_their_owners_release_them() {
        static METER: AtomicU64 = AtomicU64::new(0);
        let credits = std::thread::scope(|s| {
            let threads: Vec<_> = (0..16).map(|_| s.spawn(|| Credit::take(&METER, 32, 128))).collect();
            threads.into_iter().filter_map(|t| t.join().unwrap()).collect::<Vec<_>>()
        });
        assert_eq!(credits.len(), 4);
        assert_eq!(METER.load(Ordering::Relaxed), 128);
        drop(credits);
        assert_eq!(METER.load(Ordering::Relaxed), 0);
        assert!(Credit::take(&METER, u64::MAX, 128).is_none());
    }
}
