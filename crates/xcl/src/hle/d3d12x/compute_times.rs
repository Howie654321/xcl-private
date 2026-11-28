//! XCL_GPU_COMPUTE_TIMES=<present intervals>,<seconds after first PresentX>.
//! Measure native submissions containing translated compute. A dedicated deferred-compute
//! segment can be named exactly. Other chunks report the programs they contain and include
//! all other GPU work in the chunk. Private one-use lists bracket the original native Execute
//! under its queue turn; replaying a title recording never replays a diagnostic command.

use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::{offset_of, size_of, transmute};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant};
use windows::core::{GUID, HRESULT, Interface};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use super::alloc_pool::{SubmissionReceipt, SubmissionReceiptStatus};
use super::real;

const MAX_CHUNKS: usize = 128;
const PER_FRAME: usize = 32;
const MAX_TAGS: usize = 8;
const WAITING: u8 = 0;
const CAPTURE: u8 = 1;
const DRAIN: u8 = 2;
const DONE: u8 = 3;
static PHASE: AtomicU8 = AtomicU8::new(WAITING);
static DATA: LazyLock<Mutex<Data>> = LazyLock::new(Mutex::default);

fn parse(s: &str) -> Option<(u64, Duration)> {
    let (frames, after) = s.split_once(',').unwrap_or((s, "0"));
    let frames = frames.trim().parse::<u64>().ok()?;
    let after = Duration::try_from_secs_f64(after.trim().parse().ok()?).ok()?;
    (1..=16).contains(&frames).then_some((frames, after))
}

fn config() -> Option<(u64, Duration)> {
    static CONFIG: OnceLock<Option<(u64, Duration)>> = OnceLock::new();
    *CONFIG.get_or_init(|| {
        let value = std::env::var("XCL_GPU_COMPUTE_TIMES").ok()?;
        let parsed = parse(&value);
        if parsed.is_none() { crate::xlog_warn!("GPU compute times: invalid XCL_GPU_COMPUTE_TIMES={value:?}"); }
        parsed
    })
}

#[derive(Clone, Copy)]
struct Tag { hash: u64, indirect: bool, size: [u32; 3], calls: u32 }

#[derive(Default)]
struct Recording {
    tags: Vec<Tag>,
    other: u32,
    isolated: bool,
}

impl Recording {
    fn note(&mut self, op: Tag) {
        if let Some(tag) = self.tags.iter_mut().find(|t| t.hash == op.hash && t.indirect == op.indirect && t.size == op.size) {
            tag.calls = tag.calls.saturating_add(op.calls);
        } else if self.tags.len() < MAX_TAGS {
            self.tags.push(op);
        } else {
            self.other = self.other.saturating_add(op.calls);
        }
    }

    fn chunk(lists: &[*mut c_void], recordings: &HashMap<usize, Self>) -> Self {
        let mut result = Self::default();
        for &list in lists {
            if let Some(r) = recordings.get(&(list as usize)) {
                for &tag in &r.tags { result.note(tag); }
                result.other = result.other.saturating_add(r.other);
                result.isolated = lists.len() == 1 && r.isolated && r.other == 0 && r.tags.len() == 1 && r.tags[0].calls == 1;
            }
        }
        result
    }
}

#[derive(Default)]
struct Data {
    pipelines: HashMap<usize, u64>,
    recordings: HashMap<usize, Recording>,
    first: u64,
    frame: u64,
    in_frame: usize,
    reserved: usize,
    preparing: usize,
    over_budget: usize,
    no_tags: usize,
    failed: usize,
    pending: Vec<Pending>,
}

// When a published marker's fence could not be confirmed before timeout, its COM objects
// must still outlive the GPU. At most MAX_CHUNKS marker pairs exist in the process.
static UNCONFIRMED: Mutex<Vec<Markers>> = Mutex::new(Vec::new());

pub(super) fn remember(pso: usize, record: u64) {
    if config().is_some() && PHASE.load(Ordering::Relaxed) <= CAPTURE {
        DATA.lock().unwrap().pipelines.insert(pso, record);
    }
}

pub(super) fn forget(pso: usize) {
    if config().is_some() && PHASE.load(Ordering::Relaxed) <= CAPTURE {
        DATA.lock().unwrap().pipelines.remove(&pso);
    }
}

pub(super) fn new_recording(list: usize) {
    if PHASE.load(Ordering::Relaxed) == CAPTURE { DATA.lock().unwrap().recordings.remove(&list); }
}

pub(super) fn recorded(list: *mut c_void, pso: usize, indirect: bool, size: [u32; 3]) {
    if PHASE.load(Ordering::Acquire) != CAPTURE { return; }
    let mut data = DATA.lock().unwrap();
    let hash = data.pipelines.get(&pso).copied();
    let r = data.recordings.entry(list as usize).or_default();
    if let Some(hash) = hash {
        r.note(Tag { hash, indirect, size, calls: 1 });
    } else {
        r.other = r.other.saturating_add(1);
    }
}

// Only record_deferred knows its successfully closed physical list contains this one op.
pub(super) fn isolated(list: usize) {
    if PHASE.load(Ordering::Relaxed) == CAPTURE {
        if let Some(r) = DATA.lock().unwrap().recordings.get_mut(&list) { r.isolated = true; }
    }
}

unsafe fn native_slot(obj: *mut c_void, slot: usize) -> usize {
    if real::is_adopted(obj) { real::orig_fn(obj, slot) } else { *(*(obj as *const *const usize)).add(slot) }
}

struct Markers {
    _allocator: ID3D12CommandAllocator,
    _heap: ID3D12QueryHeap,
    before: ID3D12CommandList,
    after: ID3D12CommandList,
    readback: ID3D12Resource,
    hz: u64,
}

impl Markers {
    unsafe fn create(queue: *mut c_void, first_list: *mut c_void) -> Result<Self, String> {
        const TYPE: usize = offset_of!(ID3D12CommandList_Vtbl, GetType) / size_of::<usize>();
        const FREQ: usize = offset_of!(ID3D12CommandQueue_Vtbl, GetTimestampFrequency) / size_of::<usize>();
        const GET_DEV: usize = offset_of!(ID3D12DeviceChild_Vtbl, GetDevice) / size_of::<usize>();
        let get_type: unsafe extern "system" fn(*mut c_void) -> D3D12_COMMAND_LIST_TYPE = transmute(native_slot(first_list, TYPE));
        let ty = get_type(first_list);
        if !matches!(ty, D3D12_COMMAND_LIST_TYPE_DIRECT | D3D12_COMMAND_LIST_TYPE_COMPUTE) { return Err("unsupported queue type".into()); }
        let freq: unsafe extern "system" fn(*mut c_void, *mut u64) -> HRESULT = transmute(native_slot(queue, FREQ));
        let mut hz = 0;
        freq(queue, &mut hz).ok().map_err(|e| e.to_string())?;
        if hz == 0 { return Err("queue has no timestamp frequency".into()); }
        let get_dev: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT = transmute(native_slot(queue, GET_DEV));
        let mut raw_dev = std::ptr::null_mut();
        get_dev(queue, &ID3D12Device::IID, &mut raw_dev).ok().map_err(|e| e.to_string())?;
        if raw_dev.is_null() { return Err("queue has no device".into()); }
        let dev = ID3D12Device::from_raw(raw_dev);
        let mut heap: Option<ID3D12QueryHeap> = None;
        dev.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2, NodeMask: 0 }, &mut heap)
            .map_err(|e| e.to_string())?;
        let heap = heap.ok_or("no timestamp heap")?;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 16, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default()
        };
        let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let mut readback: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut readback)
            .map_err(|e| e.to_string())?;
        let readback = readback.ok_or("no timestamp readback")?;

        // Create native lists at the PC slots; title-facing device creation can return
        // console-shaped wrappers. The allocator is used sequentially and never reset.
        const ALLOC: usize = offset_of!(ID3D12Device_Vtbl, CreateCommandAllocator) / size_of::<usize>();
        const LIST: usize = offset_of!(ID3D12Device_Vtbl, CreateCommandList) / size_of::<usize>();
        let alloc: unsafe extern "system" fn(*mut c_void, D3D12_COMMAND_LIST_TYPE, *const GUID, *mut *mut c_void) -> HRESULT = transmute(native_slot(raw_dev, ALLOC));
        let mut raw = std::ptr::null_mut();
        alloc(raw_dev, ty, &ID3D12CommandAllocator::IID, &mut raw).ok().map_err(|e| e.to_string())?;
        if raw.is_null() { return Err("no marker allocator".into()); }
        let allocator = ID3D12CommandAllocator::from_raw(raw);
        let create: unsafe extern "system" fn(*mut c_void, u32, D3D12_COMMAND_LIST_TYPE, *mut c_void, *mut c_void, *const GUID, *mut *mut c_void) -> HRESULT = transmute(native_slot(raw_dev, LIST));
        let marker = |i: u32| -> Result<ID3D12CommandList, String> {
            let mut raw = std::ptr::null_mut();
            create(raw_dev, 0, ty, allocator.as_raw(), std::ptr::null_mut(), &ID3D12GraphicsCommandList::IID, &mut raw).ok().map_err(|e| e.to_string())?;
            if raw.is_null() { return Err("no marker list".into()); }
            let list = ID3D12GraphicsCommandList::from_raw(raw);
            list.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, i);
            if i == 1 { list.ResolveQueryData(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &readback, 0); }
            list.Close().map_err(|e| e.to_string())?;
            list.cast().map_err(|e| e.to_string())
        };
        let before = marker(0)?;
        let after = marker(1)?;
        Ok(Self { _allocator: allocator, _heap: heap, before, after, readback, hz })
    }

    unsafe fn milliseconds(&self) -> Option<f64> {
        let mut p = std::ptr::null_mut();
        self.readback.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 16 }), Some(&mut p)).ok()?;
        let ticks = if p.is_null() { None } else {
            let p = p.cast::<u64>();
            p.add(1).read().checked_sub(p.read())
        };
        self.readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        ticks.map(|ticks| ticks as f64 * 1000.0 / self.hz as f64)
    }
}

struct Chunk { frame: u64, lists: usize, ops: Recording }
pub(super) struct Submission { chunk: Option<Chunk>, markers: Option<Markers>, issued: bool }
struct Pending { chunk: Chunk, markers: Markers, queue: usize, receipt: SubmissionReceipt }

pub(super) unsafe fn prepare_submit(queue: *mut c_void, lists: &[*mut c_void]) -> Option<Submission> {
    if PHASE.load(Ordering::Acquire) != CAPTURE || lists.is_empty() || queue.is_null() { return None; }
    let mut d = DATA.lock().unwrap();
    if PHASE.load(Ordering::Acquire) != CAPTURE { return None; }
    let ops = Recording::chunk(lists, &d.recordings);
    if ops.tags.is_empty() { d.no_tags += 1; return None; }
    if d.in_frame >= PER_FRAME || d.reserved >= MAX_CHUNKS { d.over_budget += 1; return None; }
    d.reserved += 1;
    d.in_frame += 1;
    d.preparing += 1;
    let chunk = Chunk { frame: d.frame, lists: lists.len(), ops };
    drop(d);
    match Markers::create(queue, lists[0]) {
        Ok(markers) => Some(Submission { chunk: Some(chunk), markers: Some(markers), issued: false }),
        Err(e) => {
            let mut d = DATA.lock().unwrap();
            d.failed += 1;
            d.preparing -= 1;
            if d.failed == 1 { crate::xlog_warn!("GPU compute times: marker setup failed: {e}"); }
            None
        }
    }
}

impl Submission {
    pub(super) unsafe fn begin(&mut self, queue: *mut c_void) {
        self.issued = true;
        let q = ID3D12CommandQueue::from_raw_borrowed(&queue).unwrap();
        real::native_queue_execute(q, &self.markers.as_ref().unwrap().before);
    }
    pub(super) unsafe fn end(&self, queue: *mut c_void) {
        let q = ID3D12CommandQueue::from_raw_borrowed(&queue).unwrap();
        real::native_queue_execute(q, &self.markers.as_ref().unwrap().after);
    }
    pub(super) fn complete(mut self, queue: *mut c_void, receipt: Option<SubmissionReceipt>) {
        let mut d = DATA.lock().unwrap();
        if let Some(receipt) = receipt.filter(|_| PHASE.load(Ordering::Acquire) != DONE) {
            d.pending.push(Pending { chunk: self.chunk.take().unwrap(), markers: self.markers.take().unwrap(), queue: queue as usize, receipt });
        } else { d.failed += 1; }
    }
}

impl Drop for Submission {
    fn drop(&mut self) {
        if self.issued {
            if let Some(m) = self.markers.take() { UNCONFIRMED.lock().unwrap().push(m); }
        }
        DATA.lock().unwrap().preparing -= 1;
    }
}

pub(super) fn present(frame: u64) {
    let Some((frames, delay)) = config() else { return };
    static FIRST: OnceLock<Instant> = OnceLock::new();
    if FIRST.get_or_init(Instant::now).elapsed() < delay { return; }
    if PHASE.load(Ordering::Acquire) > CAPTURE { return; }
    let mut d = DATA.lock().unwrap();
    match PHASE.load(Ordering::Acquire) {
        WAITING => {
            d.first = frame;
            d.frame = frame + 1;
            PHASE.store(CAPTURE, Ordering::Release);
            crate::xlog_info!("GPU compute times: capturing {frames} present intervals after boundary {frame}, up to {PER_FRAME} compute chunks per interval");
        }
        CAPTURE if frame >= d.first + frames => {
            PHASE.store(DRAIN, Ordering::Release);
            drop(d);
            if let Err(e) = std::thread::Builder::new().name("xcl-compute-times".into()).spawn(report) {
                PHASE.store(DONE, Ordering::Release);
                crate::xlog_warn!("GPU compute times: could not start reporter: {e}");
            }
        }
        CAPTURE if frame >= d.frame => { d.frame = frame + 1; d.in_frame = 0; }
        _ => {}
    }
}

fn report() {
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut pending = Vec::new();
    let mut measured = Vec::new();
    let mut incomplete = 0;
    loop {
        pending.append(&mut DATA.lock().unwrap().pending);
        let timeout = Instant::now() >= deadline;
        let mut waiting = Vec::new();
        for p in pending.drain(..) {
            match p.receipt.status() {
                SubmissionReceiptStatus::Complete => {
                    if let Some(ms) = unsafe { p.markers.milliseconds() } { measured.push((ms, p.queue, p.chunk)); }
                    else { incomplete += 1; }
                }
                SubmissionReceiptStatus::Pending if !timeout => waiting.push(p),
                SubmissionReceiptStatus::Pending => { incomplete += 1; UNCONFIRMED.lock().unwrap().push(p.markers); }
                SubmissionReceiptStatus::DeviceLost => { incomplete += 1; }
            }
        }
        pending = waiting;
        let mut d = DATA.lock().unwrap();
        if timeout || (d.preparing == 0 && d.pending.is_empty() && pending.is_empty()) {
            PHASE.store(DONE, Ordering::Release);
            for p in d.pending.drain(..) { UNCONFIRMED.lock().unwrap().push(p.markers); incomplete += 1; }
            crate::xlog_info!("GPU compute times: {} completed chunks, {incomplete} incomplete, {} marker/receipt failures, {} over budget, {} chunks without a recorded compute label, {} submit callbacks outstanding",
                measured.len(), d.failed, d.over_budget, d.no_tags, d.preparing);
            d.recordings.clear();
            d.pipelines.clear();
            break;
        }
        drop(d);
        std::thread::sleep(Duration::from_millis(25));
    }
    measured.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (ms, queue, chunk) in measured {
        let kind = if chunk.ops.isolated { "isolated compute" } else { "whole chunk" };
        let mut names = Vec::new();
        for t in chunk.ops.tags {
            let op = if t.indirect { format!("indirect max {}", t.size[0]) } else { format!("dispatch {:?}", t.size) };
            names.push(format!("{:016x} {op} x{}", t.hash, t.calls));
        }
        crate::xlog_info!("GPU compute times: {ms:.3} ms {kind}, present {}, queue {queue:#x}, {} list(s), compute records [{}], {} other/unlabelled compute calls",
            chunk.frame, chunk.lists, names.join(", "), chunk.ops.other);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_capture_requires_valid_frames_and_delay() {
        assert_eq!(parse("4,190"), Some((4, Duration::from_secs(190))));
        assert_eq!(parse("1"), Some((1, Duration::ZERO)));
        for bad in ["0", "17", "1,-2", "2,nan", "1,1,2"] { assert!(parse(bad).is_none()); }
    }

    #[test]
    fn only_one_isolated_native_list_identifies_an_exact_operation() {
        let l = 1usize as *mut c_void;
        let r = Recording { tags: vec![Tag { hash: 42, indirect: true, size: [1, 0, 0], calls: 1 }], other: 0, isolated: true };
        let recordings = HashMap::from([(l as usize, r)]);
        assert!(Recording::chunk(&[l], &recordings).isolated);
        let replay = Recording::chunk(&[l, l], &recordings);
        assert!(!replay.isolated);
        assert_eq!(replay.tags[0].calls, 2);
        assert!(!Recording::chunk(&[l, 2usize as *mut c_void], &recordings).isolated);
    }

    #[test]
    fn replay_on_two_queues_uses_private_native_markers() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        let Ok(dev) = crate::gpu::agility::create_device(None, D3D_FEATURE_LEVEL_11_0) else {
            crate::gpu::recomp::runner::skip_test("no D3D12 device");
            return;
        };
        unsafe {
            let ty = D3D12_COMMAND_LIST_TYPE_DIRECT;
            let make_queue = || -> ID3D12CommandQueue {
                dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() }).unwrap()
            };
            let (q0, q1) = (make_queue(), make_queue());
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc, None).unwrap();
            list.Close().unwrap();
            let first = Markers::create(q0.as_raw(), list.as_raw()).unwrap();
            let second = Markers::create(q1.as_raw(), list.as_raw()).unwrap();
            assert_ne!(first._heap.as_raw(), second._heap.as_raw());
            assert_ne!(first.readback.as_raw(), second.readback.as_raw());
            let title: ID3D12CommandList = list.cast().unwrap();
            let done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            for (q, markers, value) in [(&q0, &first, 1u64), (&q1, &second, 2u64)] {
                real::native_queue_execute(q, &markers.before);
                real::native_queue_execute(q, &title);
                real::native_queue_execute(q, &markers.after);
                q.Signal(&done, value).unwrap();
                crate::gpu::fence::wait(&done, value, &dev, None, 10_000).unwrap();
                assert!(markers.milliseconds().is_some());
            }
        }
    }
}
