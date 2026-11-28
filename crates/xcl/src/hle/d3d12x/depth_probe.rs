//! Bounded logs for the title's R16 depth textures and unordered-access transitions.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::{D3D12_BARRIER_GROUP, D3D12_BARRIER_TYPE_TEXTURE, D3D12_TEXTURE_BARRIER};

#[derive(Default)]
struct Probe {
    resources: HashMap<usize, u64>,
    recordings: HashMap<usize, u64>,
    created: u64,
    recorded: u64,
    submitted: u64,
}

fn probe() -> Option<&'static Mutex<Probe>> {
    static PROBE: OnceLock<Option<Mutex<Probe>>> = OnceLock::new();
    PROBE.get_or_init(|| (std::env::var("XCL_RT_TRACE").as_deref() == Ok("1")).then(Mutex::default)).as_ref()
}

fn sampled(count: u64) -> bool {
    count <= 16 || count.is_power_of_two()
}

pub(super) fn created(res: usize, va: Option<usize>, console: &[u8; 0x38], native: &[u8; 0x38], title_state: u32, pc_state: u32) {
    let field = |desc: &[u8; 0x38], offset: usize| u32::from_le_bytes(desc[offset..offset + 4].try_into().unwrap());
    if field(native, 0x20) != 53 || field(native, 0x30) & 2 == 0 {
        return;
    }
    let Some(probe) = probe() else { return };
    let id = {
        let mut guard = probe.lock().unwrap();
        guard.created += 1;
        let id = guard.created;
        guard.resources.insert(res, id);
        id
    };
    if sampled(id) {
        crate::xlog_info!(
            "D3D12.X: R16 depth resource #{id} {res:#x} at {va:x?}: guest flags={:#x}, guest state={title_state:#x}, native state={pc_state:#x}, {} slices",
            field(console, 0x30), u16::from_le_bytes(native[0x1c..0x1e].try_into().unwrap())
        );
    }
}

pub(super) fn resource_released(res: usize) {
    if let Some(probe) = probe() {
        probe.lock().unwrap().resources.remove(&res);
    }
}

pub(super) fn reset(list: usize) {
    if let Some(probe) = probe() {
        probe.lock().unwrap().recordings.remove(&list);
    }
}

fn observe(list: usize, res: usize) -> Option<(u64, u64)> {
    let mut p = probe()?.lock().unwrap();
    let resource_id = *p.resources.get(&res)?;
    p.recorded += 1;
    let event = p.recorded;
    p.recordings.entry(list).or_insert(event);
    sampled(event).then_some((resource_id, event))
}

pub(super) fn legacy(path: &str, list: *mut c_void, words: &[u32; 8]) {
    if words[0] != 0 || (words[5] | words[6]) & 8 == 0 {
        return;
    }
    let res = (u64::from(words[2]) | u64::from(words[3]) << 32) as usize;
    if let Some((id, event)) = observe(list as usize, res) {
        crate::xlog_info!(
            "D3D12.X: R16 depth event #{event} {path} legacy transition on depth #{id} {res:#x}, list {list:p} type {:?}, flags {:#x}, slice {:#x}, {:#x} -> {:#x}",
            super::list_x::tracked_list_type(list).map(|t| t.0), words[1], words[4], words[5], words[6]
        );
    }
}

pub(super) fn clear(path: &str, list: *mut c_void, res: usize, rects: u32, allowed: bool) {
    if let Some((id, event)) = observe(list as usize, res) {
        crate::xlog_info!("D3D12.X: R16 depth event #{event} {path} UAV clear (allowed={allowed}, rectangles={rects}) on depth #{id} {res:#x}, list {list:p}");
    }
}

pub(super) fn enabled() -> bool { probe().is_some() }

pub(super) unsafe fn enhanced(
    path: &str, list: *mut c_void, groups: u32, input: *const c_void,
    mut transitions: Option<&mut Vec<super::enhanced_depth::Transition>>,
) {
    let trace = probe().is_some();
    if !trace && transitions.is_none() {
        return;
    }
    if trace {
        static CALLS: AtomicU64 = AtomicU64::new(0);
        let count = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
        if sampled(count) {
            crate::xlog_info!("D3D12.X: R16 depth probe saw {path} Barrier slot 146 (call #{count}, {groups} groups, list {list:p})");
        }
    }
    let group_count = groups as usize;
    if group_count == 0 || group_count > 64 || input.is_null()
        || !crate::gpu::shader::readable(input as usize, group_count * std::mem::size_of::<D3D12_BARRIER_GROUP>())
    {
        return;
    }
    let input = input.cast::<D3D12_BARRIER_GROUP>();
    for index in 0..group_count {
        let group = input.add(index).read_unaligned();
        let barrier_count = group.NumBarriers as usize;
        if group.Type != D3D12_BARRIER_TYPE_TEXTURE || barrier_count == 0 || barrier_count > 1024 {
            continue;
        }
        let barriers = group.Anonymous.pTextureBarriers;
        if barriers.is_null()
            || !crate::gpu::shader::readable(barriers as usize, barrier_count * std::mem::size_of::<D3D12_TEXTURE_BARRIER>())
        {
            continue;
        }
        for index in 0..barrier_count {
            let barrier = barriers.add(index).read_unaligned();
            let Some(resource) = barrier.pResource.as_ref() else { continue };
            let res = resource.as_raw() as usize;
            if let Some(out) = transitions.as_deref_mut() {
                super::enhanced_depth::record(res, &barrier, out);
            }
            if trace {
                let Some((id, event)) = observe(list as usize, res) else { continue };
                crate::xlog_info!(
                    "D3D12.X: R16 depth event #{event} {path} enhanced transition on depth #{id} {res:#x}, list {list:p}: layout {} -> {}, access {:#x} -> {:#x}, range {:?}, flags {:#x}",
                    barrier.LayoutBefore.0, barrier.LayoutAfter.0, barrier.AccessBefore.0,
                    barrier.AccessAfter.0, barrier.Subresources, barrier.Flags.0
                );
            }
        }
    }
}

pub(super) fn submitted(queue: *mut c_void, lists: &[*mut c_void]) {
    let Some(probe) = probe() else { return };
    let mut guard = probe.lock().unwrap();
    for &list in lists {
        if let Some(&event) = guard.recordings.get(&(list as usize)) {
            guard.submitted += 1;
            let count = guard.submitted;
            if sampled(count) {
                crate::xlog_info!("D3D12.X: R16 depth submission #{count} on queue {queue:p}, list {list:p} first recorded event #{event}");
            }
        }
    }
}
