//! Opt-in correlation of guest texture barriers with native validation errors.

use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::mem::size_of;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};

const MAX_GROUPS: usize = 256;
const MAX_CALL_TEXTURES: usize = 4096;
const MAX_RECORDING_EVENTS: usize = 512;
const MAX_RESOURCES: usize = 65536;
const MAX_HISTORY: usize = 32768;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Group {
    kind: i32,
    count: u32,
    data: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Texture {
    sync: [u32; 2],
    access: [u32; 2],
    layout: [u32; 2],
    resource: usize,
    range: [u32; 6],
    flags: u32,
}

use windows::Win32::Graphics::Direct3D12::{D3D12_BARRIER_GROUP, D3D12_BARRIER_TYPE_TEXTURE, D3D12_TEXTURE_BARRIER};
const _: () = {
    assert!(size_of::<Group>() == size_of::<D3D12_BARRIER_GROUP>());
    assert!(size_of::<Texture>() == size_of::<D3D12_TEXTURE_BARRIER>());
    assert!(std::mem::offset_of!(Texture, resource) == std::mem::offset_of!(D3D12_TEXTURE_BARRIER, pResource));
    assert!(std::mem::offset_of!(Texture, range) == std::mem::offset_of!(D3D12_TEXTURE_BARRIER, Subresources));
};

static ON: LazyLock<bool> = LazyLock::new(|| std::env::var("XCL_BARRIER_PAYLOAD_TRACE").is_ok_and(|v| v.trim() == "1"));
static IDS: AtomicU64 = AtomicU64::new(1);
static CALLS: AtomicU64 = AtomicU64::new(0);
static TEXTURES: AtomicU64 = AtomicU64::new(0);
static LEGACY: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);

pub(super) fn enabled() -> bool { *ON }

fn identity() -> u64 { IDS.fetch_add(1, Ordering::Relaxed) }

pub(super) fn dropped(count: usize) { DROPPED.fetch_add(count as u64, Ordering::Relaxed); }

#[derive(Clone, Copy)]
enum Payload {
    Guest(Texture),
    Legacy { subresource: u32, before: u32, after: u32, flags: u32 },
}

#[derive(Clone, Copy)]
pub(super) struct Event {
    resource: usize,
    generation: u64,
    payload: Payload,
}

#[derive(Clone)]
pub(super) struct Recording {
    id: u64,
    events: Vec<Event>,
}

impl Recording {
    pub(super) fn add(slot: &mut Option<Self>, events: Vec<Event>) {
        if events.is_empty() { return; }
        let recording = slot.get_or_insert_with(|| Self { id: identity(), events: Vec::new() });
        let take = events.len().min(MAX_RECORDING_EVENTS - recording.events.len());
        dropped(events.len() - take);
        recording.events.extend(events.into_iter().take(take));
    }
}

#[derive(Clone, Copy)]
struct Submitted {
    event: Event,
    queue: usize,
    batch: u64,
    list: usize,
    order: usize,
    position: usize,
    recording: u64,
    at: u64,
}

#[derive(Default)]
struct Trace {
    resources: HashMap<usize, u64>,
    submitted: VecDeque<Submitted>,
    overwritten: u64,
}

static TRACE: LazyLock<Mutex<Trace>> = LazyLock::new(Default::default);

fn event(trace: &mut Trace, resource: usize, payload: Payload) -> Option<Event> {
    if resource == 0 { return None; }
    if !trace.resources.contains_key(&resource) && trace.resources.len() >= MAX_RESOURCES {
        dropped(1);
        return None;
    }
    let generation = *trace.resources.entry(resource).or_insert_with(identity);
    Some(Event { resource, generation, payload })
}

pub(super) fn guest(n: u32, groups: *const c_void) -> Vec<Event> {
    CALLS.fetch_add(1, Ordering::Relaxed);
    if n == 0 { return Vec::new(); }
    let count = (n as usize).min(MAX_GROUPS);
    dropped(n as usize - count);
    let mut groups_copy = vec![Group::default(); count];
    if !unsafe { crate::hle::dstorage::read_own(groups as usize, groups_copy.as_mut_ptr().cast(), count * size_of::<Group>()) } {
        dropped(count);
        return Vec::new();
    }
    let mut textures = Vec::new();
    let mut remaining = MAX_CALL_TEXTURES;
    for group in groups_copy {
        if group.kind != D3D12_BARRIER_TYPE_TEXTURE.0 || group.count == 0 { continue; }
        let len = (group.count as usize).min(remaining);
        remaining -= len;
        dropped(group.count as usize - len);
        if len == 0 { continue; }
        let start = textures.len();
        textures.resize(start + len, Texture::default());
        if !unsafe { crate::hle::dstorage::read_own(group.data, textures[start..].as_mut_ptr().cast(), len * size_of::<Texture>()) } {
            textures.truncate(start);
            dropped(len);
        }
    }
    TEXTURES.fetch_add(textures.len() as u64, Ordering::Relaxed);
    if textures.is_empty() { return Vec::new(); }
    let Ok(mut trace) = TRACE.try_lock() else {
        dropped(textures.len());
        return Vec::new();
    };
    textures.into_iter().filter_map(|t| event(&mut trace, t.resource, Payload::Guest(t))).collect()
}

pub(super) fn legacy(barriers: &[[u32; 8]]) -> Vec<Event> {
    // Keep target/depth transitions and later transitions of previously seen guest resources.
    let Ok(mut trace) = TRACE.try_lock() else {
        dropped(barriers.len());
        return Vec::new();
    };
    barriers.iter().filter_map(|w| {
        if w[0] != 0 { return None; }
        let resource = (w[2] as u64 | ((w[3] as u64) << 32)) as usize;
        if (w[5] | w[6]) & (0x4 | 0x10 | 0x20) == 0 && !trace.resources.contains_key(&resource) { return None; }
        LEGACY.fetch_add(1, Ordering::Relaxed);
        event(&mut trace, resource, Payload::Legacy { subresource: w[4], before: w[5], after: w[6], flags: w[1] })
    }).collect()
}

pub(super) fn forget(resource: usize) {
    if enabled() {
        if let Ok(mut trace) = TRACE.lock() {
            trace.resources.remove(&resource);
        }
    }
}

pub(super) fn enter<'a>(queue: usize, recordings: impl Iterator<Item = (usize, usize, &'a Recording)>) {
    let mut recordings = recordings.peekable();
    if recordings.peek().is_none() { return; }
    let Ok(mut trace) = TRACE.try_lock() else {
        dropped(recordings.map(|(_, _, r)| r.events.len()).sum());
        return;
    };
    let batch = identity();
    let at = super::list_x::sync_trace_micros();
    for (order, list, recording) in recordings {
        for (position, &event) in recording.events.iter().enumerate() {
            if trace.submitted.len() == MAX_HISTORY {
                trace.submitted.pop_front();
                trace.overwritten += 1;
            }
            trace.submitted.push_back(Submitted { event, queue, batch, list, order, position, recording: recording.id, at });
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Clear {
    list: usize,
    resource: usize,
    generation: Option<u64>,
}

pub(super) fn clear(message: &str) -> Option<Clear> {
    let hex = |marker: &str| {
        let suffix = message.split_once(marker)?.1;
        usize::from_str_radix(suffix.split_once(':')?.0, 16).ok()
    };
    if !message.contains("Using ClearRenderTargetView") && !message.contains("Using ClearDepthStencilView") { return None; }
    let list = hex("on Command List (0x")?;
    let resource = hex("of resource (0x")?;
    let generation = match TRACE.try_lock() {
        Ok(trace) => trace.resources.get(&resource).copied(),
        Err(_) => {
            dropped(1);
            None
        }
    };
    Some(Clear { list, resource, generation })
}

pub(super) fn report(clears: impl Iterator<Item = (Clear, u64)>) {
    if !enabled() { return; }
    crate::xlog_info!("barrier payload trace: {} slot 146 calls, {} texture payloads, {} legacy target or tracked transitions, {} dropped inputs",
        CALLS.load(Ordering::Relaxed), TEXTURES.load(Ordering::Relaxed), LEGACY.load(Ordering::Relaxed), DROPPED.load(Ordering::Relaxed));
    let mut seen = std::collections::HashSet::new();
    for (clear, at) in clears {
        if !seen.insert(clear) || seen.len() > 12 { continue; }
        let Ok(trace) = TRACE.try_lock() else {
            crate::xlog_warn!("barrier payload trace: submission history unavailable");
            return;
        };
        let mut matched = Vec::new();
        let mut counts = [0; 2];
        for s in trace.submitted.iter().rev().filter(|s| s.at <= at && s.event.resource == clear.resource
            && Some(s.event.generation) == clear.generation)
        {
            let source = usize::from(matches!(s.event.payload, Payload::Legacy { .. }));
            counts[source] += 1;
            if counts[source] <= 12 { matched.push(*s); }
        }
        let overwritten = trace.overwritten;
        drop(trace);
        crate::xlog_info!("barrier payload trace for clear on list {:#x}, resource {:#x}, generation {:?}: {} slot 146 / {} legacy matching events, newest 12 per source shown, {} history events overwritten",
            clear.list, clear.resource, clear.generation, counts[0], counts[1], overwritten);
        matched.sort_unstable_by_key(|s| (s.batch, s.order, s.position));
        for s in matched {
            let here = if s.list == clear.list { "matching list address" } else { "different list address" };
            let where_at = format!("queue {:#x} batch {} list[{}] {:#x} recording {} event[{}] ({here})", s.queue, s.batch, s.order, s.list, s.recording, s.position);
            match s.event.payload {
                Payload::Guest(t) => crate::xlog_info!("barrier payload trace {where_at}: slot 146 layouts {:x?}, access {:x?}, sync {:x?}, range {:?}, flags {:#x}", t.layout, t.access, t.sync, t.range, t.flags),
                Payload::Legacy { subresource, before, after, flags } => crate::xlog_info!("barrier payload trace {where_at}: legacy {before:#x} to {after:#x}, subresource {subresource:#x}, flags {flags:#x}"),
            }
        }
    }
}
