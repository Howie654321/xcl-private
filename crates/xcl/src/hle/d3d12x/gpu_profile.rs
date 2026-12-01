//! `XCL_GPU_PROFILE=1`: the GPU time each console program takes.
//! `XCL_GPU_PROFILE=rt` with `XCL_RT_TRACE=1`: only translated BVH compute dispatches.
//!
//! Each draw, dispatch and ExecuteIndirect of console code gets a timestamp query on its PC
//! list right before it and one right after it, and the pair is resolved into a readback buffer
//! right behind them. The resolve waits on the GPU for the op to finish, so with the profile on
//! a queue runs its ops one after the other. Nothing on the CPU waits for them: a reporter thread looks at the pairs
//! every 100 ms, adds the ones the GPU has written to their program, and every 2 s logs the 15
//! programs that took the most GPU time in those 2 s (every 20 s: since the start), with their
//! calls, longest call, group counts and, for compute, thread group size, wave size and code size.
//!
//! A pair measures the GPU clock between the two stamps (ticks of a title queue's
//! `GetTimestampFrequency`): the time the op held its queue. Queues run on the GPU at the same
//! time, so the time of ops that overlap is counted for each of them, and the sum over programs
//! can exceed the wall time. The driver decides when a stamp is taken relative to the work
//! around it. Bundles get no stamps (no queries in bundles), and a recording that runs again
//! without a Reset is counted once.

use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::{offset_of, size_of, transmute};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use windows::core::{Interface, HRESULT};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use super::real;

/// begin / end pairs in flight (a ring): two queries and 16 readback bytes each
const PAIRS: usize = 1 << 17;
/// programs a log names
const TOP: usize = 15;
const POLL: Duration = Duration::from_millis(100);
const WINDOW: Duration = Duration::from_secs(2);
/// windows between two logs of the totals since the start
const SINCE_START_EVERY: u32 = 10;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode { Off, All, Rt }

impl Mode {
    fn parse(value: &str, trace: bool) -> Self {
        match value.trim() {
            "1" => Self::All,
            "rt" if trace => Self::Rt,
            _ => Self::Off,
        }
    }

    fn select(self, kind: Kind, bvh: impl FnOnce() -> Option<u64>) -> Option<Selection> {
        match self {
            Self::All => Some(Selection::All),
            Self::Rt if matches!(kind, Kind::Dispatch | Kind::IndirectDispatch) => bvh().map(Selection::Bvh),
            _ => None,
        }
    }
}

#[derive(Debug, PartialEq)]
enum Selection { All, Bvh(u64) }

static MODE: LazyLock<Mode> = LazyLock::new(|| {
    Mode::parse(&std::env::var("XCL_GPU_PROFILE").unwrap_or_default(), super::raytrace_probe::enabled())
});

pub(super) fn full() -> bool {
    *MODE == Mode::All
}

pub(super) fn needs_compute_shape(has_rays: bool) -> bool {
    full() || (*MODE == Mode::Rt && has_rays) || super::gpu_times::enabled()
}

/// The op a pair times.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) enum Kind {
    Dispatch,
    /// an ExecuteIndirect of dispatches with a translated pipeline
    IndirectDispatch,
    Draw,
    /// an ExecuteIndirect of draws with a translated pipeline
    IndirectDraw,
    /// an ExecuteIndirect with a PC pipeline
    PcIndirect,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Dispatch => "Dispatch",
            Kind::IndirectDispatch => "ExecuteIndirect (dispatches)",
            Kind::Draw => "draw",
            Kind::IndirectDraw => "ExecuteIndirect (draws)",
            Kind::PcIndirect => "ExecuteIndirect with a PC pipeline",
        }
    }
}

/// A program: the kind of op and its console shaders, (CS, 0) or (VS, PS); (0, 0): none known.
type Key = (Kind, u64, u64, Groups);

/// Separate RT rows with positive, empty and unavailable arguments. Preserve the ordinary
/// profiler's per-program grouping when it profiles everything.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Groups { All, Positive, Empty, Unknown }

struct Op {
    key: Key,
    /// a dispatch's groups, a draw's (vertices or indices, instances, 0), an ExecuteIndirect's
    /// (max count, 0, 0)
    size: [u32; 3],
    /// an ExecuteIndirect whose counts XCL reads (`indirect_guard`): where they are
    counts: Option<u32>,
}

impl Op {
    /// its size, with the counts the GPU read where they are known
    fn sample(&self) -> (Key, [u32; 3]) {
        let readback = self.counts.and_then(super::indirect_guard::counts);
        let (kind, a, b, _) = self.key;
        let (class, size) = observed(*MODE, kind, self.size, readback);
        ((kind, a, b, class), size)
    }
}

fn observed(mode: Mode, kind: Kind, size: [u32; 3], readback: Option<[u32; 3]>) -> (Groups, [u32; 3]) {
    let size = readback.unwrap_or(size);
    let class = match mode {
        Mode::Rt if kind == Kind::IndirectDispatch && readback.is_none() => Groups::Unknown,
        Mode::Rt if size.contains(&0) => Groups::Empty,
        Mode::Rt => Groups::Positive,
        _ => Groups::All,
    };
    (class, size)
}

#[derive(Default, Clone, Debug, PartialEq)]
struct Total {
    calls: u64,
    ticks: u64,
    /// ticks of the longest call, and its size
    max: u64,
    size: [u32; 3],
}

/// What a pair of readback words holds.
#[derive(Debug, PartialEq)]
pub(super) enum Stamps {
    /// not both written yet
    Pending,
    /// the end before the begin: the GPU wrote an earlier op's pair over the slot
    Bad,
    Span(u64),
}

pub(super) fn stamps(begin: u64, end: u64) -> Stamps {
    match (begin, end) {
        (0, _) | (_, 0) => Stamps::Pending,
        (b, e) if e < b => Stamps::Bad,
        (b, e) => Stamps::Span(e - b),
    }
}

fn add(totals: &mut HashMap<Key, Total>, key: Key, ticks: u64, size: [u32; 3]) {
    let t = totals.entry(key).or_default();
    t.calls += 1;
    t.ticks += ticks;
    if ticks >= t.max {
        t.max = ticks;
        t.size = size;
    }
}

/// The `n` programs of `totals` with the most ticks, most first.
fn top(totals: &HashMap<Key, Total>, n: usize) -> Vec<(Key, Total)> {
    let mut v: Vec<(Key, Total)> = totals.iter().map(|(k, t)| (*k, t.clone())).collect();
    v.sort_by(|a, b| b.1.ticks.cmp(&a.1.ticks).then(b.1.calls.cmp(&a.1.calls)).then((a.0 .1, a.0 .2).cmp(&(b.0 .1, b.0 .2))));
    v.truncate(n);
    v
}

/// A console compute program as its pipeline was made.
#[derive(Clone, Copy)]
struct Shape {
    threads: [u32; 3],
    wave64: bool,
    /// run as two 32-lane halves (`docs/wave64-on-wave32.md`)
    split: bool,
    code: usize,
    dxil: usize,
}

/// console CS hash → its shape
static SHAPES: Mutex<Option<HashMap<u64, Shape>>> = Mutex::new(None);

/// A translated compute pipeline of console shader `blob` (hash `hash`, `dxil` bytes of DXIL)
/// was made, on a device that runs wave64 programs split (`split_device`).
pub(super) fn note_compute(hash: u64, blob: &[u8], dxil: usize, split_device: bool) {
    let mut g = SHAPES.lock().unwrap();
    let m = g.get_or_insert_with(HashMap::new);
    if m.contains_key(&hash) {
        return;
    }
    if let Some((threads, wave64, code)) = crate::gpu::recomp::pso::compute_shape(blob) {
        m.insert(hash, Shape { threads, wave64, split: wave64 && split_device, code, dxil });
    }
}

/// The wave size console compute program `hash` runs with (None: not noted).
pub(super) fn wave_of(hash: u64) -> Option<&'static str> {
    let s = *SHAPES.lock().unwrap().as_ref()?.get(&hash)?;
    Some(if s.split { "wave64 split in halves" } else if s.wave64 { "wave64" } else { "wave32" })
}

/// ticks a second of the title queues' timestamps (0: no queue seen yet)
static FREQUENCY: AtomicU64 = AtomicU64::new(0);

/// `queue` (a title queue) executes lists: its timestamp frequency converts the pairs' ticks.
pub(super) unsafe fn note_queue(queue: *mut c_void) {
    if *MODE == Mode::Off || queue.is_null() || FREQUENCY.load(Ordering::Relaxed) != 0 {
        return;
    }
    const SLOT: usize = offset_of!(ID3D12CommandQueue_Vtbl, GetTimestampFrequency) / size_of::<usize>();
    let f: unsafe extern "system" fn(*mut c_void, *mut u64) -> HRESULT = transmute(pc_fn(queue, SLOT));
    let mut hz = 0u64;
    if f(queue, &mut hz).is_ok() && hz != 0 && FREQUENCY.swap(hz, Ordering::Relaxed) == 0 {
        crate::xlog_info!("D3D12.X: XCL_GPU_PROFILE: GPU timestamps at {hz} Hz");
    }
}

struct Profile {
    _heap: ID3D12QueryHeap,
    _buf: ID3D12Resource,
    heap: usize,
    buf: usize,
    /// the readback buffer's mapping: two u64 a pair
    words: usize,
    /// two dwords a pair the GPU sets to 1: [everything before the op has finished, the op has]
    _marks: ID3D12Resource,
    marks_va: u64,
    marks: usize,
    /// ops seen begun and not ended, and since when
    running: HashMap<usize, Instant>,
    next: usize,
    ops: Vec<Option<Op>>,
    in_flight: usize,
    window: HashMap<Key, Total>,
    since_start: HashMap<Key, Total>,
    /// pairs taken again before the GPU wrote them, and pairs the GPU wrote out of order
    lost: u64,
    bad: u64,
}

// SAFETY: the readback mapping lives as long as `_buf`; D3D12 objects are free-threaded.
unsafe impl Send for Profile {}

static STATE: Mutex<Option<Profile>> = Mutex::new(None);

unsafe fn init(dev: &ID3D12Device) -> Option<Profile> {
    let mut heap: Option<ID3D12QueryHeap> = None;
    let desc = D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2 * PAIRS as u32, NodeMask: 0 };
    if let Err(e) = dev.CreateQueryHeap(&desc, &mut heap) {
        crate::xlog_warn!("D3D12.X: XCL_GPU_PROFILE: no timestamp query heap ({e})");
        return None;
    }
    let heap = heap?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: (PAIRS * 16) as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let mut buf: Option<ID3D12Resource> = None;
    if let Err(e) = dev.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut buf) {
        crate::xlog_warn!("D3D12.X: XCL_GPU_PROFILE: no readback buffer ({e})");
        return None;
    }
    let buf = buf?;
    let mut p = std::ptr::null_mut();
    buf.Map(0, None, Some(&mut p)).ok()?;
    std::ptr::write_bytes(p.cast::<u8>(), 0, PAIRS * 16);
    let mut md = desc;
    md.Width = (PAIRS * 8) as u64;
    let mut marks: Option<ID3D12Resource> = None;
    if let Err(e) = dev.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &md, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut marks) {
        crate::xlog_warn!("D3D12.X: XCL_GPU_PROFILE: no buffer for the marks ({e})");
        return None;
    }
    let marks = marks?;
    let mut mp = std::ptr::null_mut();
    marks.Map(0, None, Some(&mut mp)).ok()?;
    std::ptr::write_bytes(mp.cast::<u8>(), 0, PAIRS * 8);
    let marks_va = marks.GetGPUVirtualAddress();
    let _ = std::thread::Builder::new().name("xcl-gpu-profile".into()).spawn(|| {
        let (mut last, mut windows) = (Instant::now(), 0u32);
        loop {
            std::thread::sleep(POLL);
            poll();
            if last.elapsed() >= WINDOW && report(last.elapsed(), (windows + 1) % SINCE_START_EVERY == 0) {
                windows += 1;
                last = Instant::now();
            }
        }
    });
    if *MODE == Mode::Rt {
        crate::xlog_info!("D3D12.X: XCL_GPU_PROFILE=rt: timing translated BVH compute dispatches on the GPU");
    } else {
        crate::xlog_info!("D3D12.X: XCL_GPU_PROFILE: draws, dispatches and ExecuteIndirects of console code are timed on the GPU; the programs that take the most GPU time are logged every 2 s");
    }
    Some(Profile {
        heap: heap.as_raw() as usize,
        buf: buf.as_raw() as usize,
        _heap: heap,
        _buf: buf,
        words: p as usize,
        _marks: marks,
        marks_va,
        marks: mp as usize,
        running: HashMap::new(),
        next: 0,
        ops: (0..PAIRS).map(|_| None).collect(),
        in_flight: 0,
        window: HashMap::new(),
        since_start: HashMap::new(),
        lost: 0,
        bad: 0,
    })
}

/// The profile, made on first use with `dev` (outside the lock: the device calls go through
/// XCL's hooks).
fn with_state<R>(dev: impl FnOnce() -> Option<ID3D12Device>, f: impl FnOnce(&mut Profile) -> R) -> Option<R> {
    static INIT: std::sync::Once = std::sync::Once::new();
    if !INIT.is_completed() {
        let dev = dev()?;
        INIT.call_once(|| {
            let s = unsafe { init(&dev) };
            *STATE.lock().unwrap() = s;
        });
    }
    STATE.lock().unwrap().as_mut().map(f)
}

impl Profile {
    fn word(&self, i: usize) -> &AtomicU64 {
        unsafe { &*(self.words as *const AtomicU64).add(i) }
    }

    fn mark(&self, i: usize) -> &std::sync::atomic::AtomicU32 {
        unsafe { &*(self.marks as *const std::sync::atomic::AtomicU32).add(i) }
    }
}

type WriteImmediateFn = unsafe extern "system" fn(*mut c_void, u32, *const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER, *const D3D12_WRITEBUFFERIMMEDIATE_MODE);

/// The GPU writes 1 at `va` once everything recorded on `list` before this has finished.
unsafe fn mark_done(list: *mut c_void, va: u64) {
    const WRITE: usize = offset_of!(ID3D12GraphicsCommandList2_Vtbl, WriteBufferImmediate) / size_of::<usize>();
    let f: WriteImmediateFn = transmute(pc_fn(list, WRITE));
    let p = D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: va, Value: 1 };
    let m = D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT;
    f(list, 1, &p, &m);
}

/// The PC method in `slot` of `obj` (an adopted object's own, not XCL's console-layout entry).
pub(super) unsafe fn pc_fn(obj: *mut c_void, slot: usize) -> usize {
    if real::is_adopted(obj) {
        real::orig_fn(obj, slot)
    } else {
        *(*(obj as *const *const usize)).add(slot)
    }
}

type EndQueryFn = unsafe extern "system" fn(*mut c_void, usize, D3D12_QUERY_TYPE, u32);
type ResolveFn = unsafe extern "system" fn(*mut c_void, usize, D3D12_QUERY_TYPE, u32, u32, usize, u64);

/// The begin stamp of an op on a list: `end` records the end stamp and the resolve.
pub(super) struct Pair {
    k: u32,
    heap: usize,
    buf: usize,
    marks_va: u64,
    end_query: EndQueryFn,
    resolve: ResolveFn,
}

/// Before the PC call of an op of console code on `list` (`pso`: its pipeline as bound).
pub(super) unsafe fn begin(list: *mut c_void, pso: usize, kind: Kind, size: [u32; 3]) -> Option<Pair> {
    // (every draw and dispatch with a translated pipeline comes by here: the ring of the last ones)
    super::watch::note(pso, kind as u8 + 1, size);
    super::gpu_times::before_op(list, pso, kind, size);
    if *MODE == Mode::Off { return None; }
    begin_profile(list, pso, kind, size)
}

/// This path has never been part of the full profile or the separate watch and frame timers.
pub(super) unsafe fn begin_split_indirect(list: *mut c_void, pso: usize) -> Option<Pair> {
    if *MODE != Mode::Rt { return None; }
    begin_profile(list, pso, Kind::IndirectDispatch, [1, 0, 0])
}

unsafe fn begin_profile(list: *mut c_void, pso: usize, kind: Kind, size: [u32; 3]) -> Option<Pair> {
    if list.is_null() {
        return None;
    }
    // All compute call sites pass the resolved PSO. Reject draws and unrelated compute work
    // before touching the list, query heap or readback ring.
    let selection = MODE.select(kind, || super::raytrace_probe::record_for(pso))?;
    const GET_TYPE: usize = offset_of!(ID3D12CommandList_Vtbl, GetType) / size_of::<usize>();
    const END_QUERY: usize = offset_of!(ID3D12GraphicsCommandList_Vtbl, EndQuery) / size_of::<usize>();
    const RESOLVE: usize = offset_of!(ID3D12GraphicsCommandList_Vtbl, ResolveQueryData) / size_of::<usize>();
    let get_type: unsafe extern "system" fn(*mut c_void) -> D3D12_COMMAND_LIST_TYPE = transmute(pc_fn(list, GET_TYPE));
    let ty = get_type(list);
    if ty != D3D12_COMMAND_LIST_TYPE_DIRECT && ty != D3D12_COMMAND_LIST_TYPE_COMPUTE {
        return None;
    }
    let (a, b) = match selection {
        Selection::All => real::pso_shaders(super::pso_async::resolve(pso)).unwrap_or((0, 0)),
        Selection::Bvh(record) => (record, 0),
    };
    let key = (kind, a, b, Groups::All);
    let (k, heap, buf, marks_va) = with_state(
        || {
            let mut dev: Option<ID3D12Device> = None;
            ID3D12GraphicsCommandList::from_raw_borrowed(&list)?.GetDevice(&mut dev).ok()?;
            dev
        },
        |s| {
            let k = s.next;
            s.next = (k + 1) % PAIRS;
            if s.ops[k].is_some() {
                s.lost += 1;
            } else {
                s.in_flight += 1;
            }
            s.word(2 * k).store(0, Ordering::Release);
            s.word(2 * k + 1).store(0, Ordering::Release);
            s.mark(2 * k).store(0, Ordering::Release);
            s.mark(2 * k + 1).store(0, Ordering::Release);
            s.running.remove(&k);
            s.ops[k] = Some(Op { key, size, counts: None });
            (k as u32, s.heap, s.buf, s.marks_va)
        },
    )?;
    let pair = Pair { k, heap, buf, marks_va, end_query: transmute(pc_fn(list, END_QUERY)), resolve: transmute(pc_fn(list, RESOLVE)) };
    mark_done(list, marks_va + 8 * k as u64);
    (pair.end_query)(list, heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * k);
    Some(pair)
}

/// The op of `pair` runs the counts in slot `slot` (`indirect_guard`).
pub(super) fn note_counts(pair: &Option<Pair>, slot: u32) {
    let Some(p) = pair else { return };
    if let Some(op) = STATE.lock().unwrap().as_mut().and_then(|s| s.ops[p.k as usize].as_mut()) {
        op.counts = Some(slot);
    }
}

/// After the PC call of the op `begin` gave `pair` for.
pub(super) unsafe fn end(list: *mut c_void, pair: Option<Pair>) {
    super::gpu_times::after(list);
    end_profile(list, pair);
}

#[inline]
pub(super) unsafe fn end_profile(list: *mut c_void, pair: Option<Pair>) {
    let Some(p) = pair else { return };
    (p.end_query)(list, p.heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * p.k + 1);
    mark_done(list, p.marks_va + 8 * p.k as u64 + 4);
    (p.resolve)(list, p.heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * p.k, 2, p.buf, 16 * p.k as u64);
}

/// Add the pairs the GPU has written to their programs.
fn poll() {
    let mut g = STATE.lock().unwrap();
    let Some(s) = g.as_mut() else { return };
    let mut left = s.in_flight;
    for k in 0..PAIRS {
        if left == 0 {
            break;
        }
        let Some(op) = &s.ops[k] else { continue };
        left -= 1;
        let span = match stamps(s.word(2 * k).load(Ordering::Acquire), s.word(2 * k + 1).load(Ordering::Acquire)) {
            Stamps::Pending => {
                if s.mark(2 * k).load(Ordering::Acquire) != 0 && s.mark(2 * k + 1).load(Ordering::Acquire) == 0 {
                    s.running.entry(k).or_insert_with(Instant::now);
                } else {
                    s.running.remove(&k);
                }
                continue;
            }
            Stamps::Bad => None,
            Stamps::Span(t) => Some(t),
        };
        let (key, size) = op.sample();
        match span {
            Some(t) => {
                add(&mut s.window, key, t, size);
                add(&mut s.since_start, key, t, size);
            }
            None => s.bad += 1,
        }
        s.ops[k] = None;
        s.running.remove(&k);
        s.in_flight -= 1;
    }
}

fn program(key: Key, shapes: &HashMap<u64, Shape>) -> String {
    let (kind, a, b, _) = key;
    match kind {
        Kind::Dispatch | Kind::IndirectDispatch => {
            let shape = shapes.get(&a).map_or(String::new(), |s| {
                format!(
                    "; {}x{}x{} threads, {}, {} B code, {} B DXIL",
                    s.threads[0],
                    s.threads[1],
                    s.threads[2],
                    if s.split { "wave64 split in halves" } else if s.wave64 { "wave64" } else { "wave32" },
                    s.code,
                    s.dxil
                )
            });
            format!("CS {a:016x} {}{shape}", kind.name())
        }
        Kind::Draw | Kind::IndirectDraw if a != 0 => format!("VS {a:016x} PS {b:016x} {}", kind.name()),
        Kind::Draw | Kind::IndirectDraw => format!("{} with no console shader known", kind.name()),
        Kind::PcIndirect => kind.name().to_owned(),
    }
}

fn size_text(kind: Kind, class: Groups, size: [u32; 3]) -> String {
    if class == Groups::Unknown {
        return format!("group dimensions unknown, max command count {}", size[0]);
    }
    if class != Groups::All {
        let source = if kind == Kind::IndirectDispatch { "indirect guard input" } else { "requested" };
        return format!("{}x{}x{} groups ({source})", size[0], size[1], size[2]);
    }
    match kind {
        Kind::Dispatch => format!("{}x{}x{} groups", size[0], size[1], size[2]),
        Kind::Draw => format!("{} vertices or indices x {} instances", size[0], size[1]),
        Kind::IndirectDispatch if size[1..] != [0, 0] => format!("{}x{}x{} groups, the GPU's", size[0], size[1], size[2]),
        Kind::IndirectDraw if size[1..] != [0, 0] => format!("{} vertices or indices x {} instances, the GPU's", size[0], size[1]),
        Kind::IndirectDispatch | Kind::IndirectDraw | Kind::PcIndirect => format!("max count {} (its counts are the GPU's)", size[0]),
    }
}

/// Calls and ticks of `totals`, summed.
fn sums(totals: &HashMap<Key, Total>) -> (u64, u64) {
    totals.values().fold((0, 0), |(n, ticks), t| (n + t.calls, ticks + t.ticks))
}

/// Log the programs that took the most GPU time in the last `elapsed` (and since the start).
/// False: nothing logged (no queue's timestamp frequency yet); the window goes on.
fn report(elapsed: Duration, since_start: bool) -> bool {
    let hz = FREQUENCY.load(Ordering::Relaxed);
    if hz == 0 {
        return false;
    }
    let (window, all, in_flight, lost, bad, running) = {
        let mut g = STATE.lock().unwrap();
        let Some(s) = g.as_mut() else { return false };
        let all = since_start.then(|| (top(&s.since_start, TOP), sums(&s.since_start)));
        let mut running: Vec<(u128, Key, [u32; 3])> = s
            .running
            .iter()
            .filter_map(|(&k, t)| {
                let (key, size) = s.ops[k].as_ref()?.sample();
                Some((t.elapsed().as_millis(), key, size))
            })
            .filter(|r| r.0 >= 500)
            .collect();
        running.sort_by(|a, b| b.0.cmp(&a.0));
        running.truncate(6);
        (std::mem::take(&mut s.window), all, s.in_flight, s.lost, s.bad, running)
    };
    let ms = |ticks: u64| ticks as f64 * 1000.0 / hz as f64;
    let shapes = SHAPES.lock().unwrap().clone().unwrap_or_default();
    let lines = |what: &str, totals: Vec<(Key, Total)>, (ops, ticks): (u64, u64)| {
        let scope = if *MODE == Mode::Rt { "translated BVH compute code" } else { "console code" };
        let precision = if *MODE == Mode::Rt { 3 } else { 1 };
        crate::xlog_info!(
            "D3D12.X: XCL_GPU_PROFILE: {what}: {:.precision$} ms of GPU time in {ops} op(s) of {scope} ({in_flight} in flight, {lost} lost, {bad} out of order); the {} that took most:",
            ms(ticks),
            totals.len()
        );
        for (i, (key, t)) in totals.into_iter().enumerate() {
            crate::xlog_info!(
                "D3D12.X: XCL_GPU_PROFILE:   {:>2}. {:>9.precision$} ms  {}: {} call(s), longest {:.precision$} ms ({})",
                i + 1,
                ms(t.ticks),
                program(key, &shapes),
                t.calls,
                ms(t.max),
                size_text(key.0, key.3, t.size)
            );
        }
    };
    if !window.is_empty() {
        lines(&format!("last {:.1} s", elapsed.as_secs_f64()), top(&window, TOP), sums(&window));
    }
    for (ms_running, key, size) in running {
        crate::xlog_warn!("D3D12.X: XCL_GPU_PROFILE: RUNNING for {ms_running} ms and not finished: {} ({})", program(key, &shapes), size_text(key.0, key.3, size));
    }
    if let Some((all, sum)) = all {
        lines("since the start", all, sum);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rt_queries_require_both_switches_and_a_classified_compute_shader() {
        assert_eq!(Mode::parse("rt", false), Mode::Off);
        assert_eq!(Mode::parse(" rt ", true), Mode::Rt);
        assert_eq!(Mode::parse("0", true), Mode::Off);
        assert_eq!(Mode::parse("1", false), Mode::All);
        for kind in [Kind::Draw, Kind::IndirectDraw, Kind::PcIndirect] {
            assert_eq!(Mode::Rt.select(kind, || panic!("BVH lookup")), None);
        }
        for kind in [Kind::Dispatch, Kind::IndirectDispatch] {
            assert_eq!(Mode::Rt.select(kind, || None), None);
            assert_eq!(Mode::Rt.select(kind, || Some(17)), Some(Selection::Bvh(17)));
        }
        assert_eq!(Mode::All.select(Kind::Draw, || panic!("BVH lookup")), Some(Selection::All));
        assert_eq!(Mode::Off.select(Kind::Dispatch, || panic!("BVH lookup")), None);
    }

    #[test]
    fn rt_reports_distinguish_requested_groups_guard_input_and_missing_arguments() {
        let indirect = Kind::IndirectDispatch;
        let max = [1, 0, 0];
        let mut totals = HashMap::new();
        for (ticks, readback, expected) in [(30, None, Groups::Unknown), (15, Some([2, 0, 0]), Groups::Empty), (9, Some([2, 3, 4]), Groups::Positive)] {
            let (class, size) = observed(Mode::Rt, indirect, max, readback);
            assert_eq!(class, expected);
            add(&mut totals, (indirect, 17, 0, class), ticks, size);
        }
        assert_eq!(totals.len(), 3);
        assert_eq!(size_text(indirect, Groups::Unknown, max), "group dimensions unknown, max command count 1");
        for (class, ticks, size) in [(Groups::Empty, 15, [2, 0, 0]), (Groups::Positive, 9, [2, 3, 4])] {
            let row = &totals[&(indirect, 17, 0, class)];
            assert_eq!((row.ticks, row.size), (ticks, size));
            assert!(size_text(indirect, class, size).contains("indirect guard input"));
        }
        assert_eq!(observed(Mode::Rt, Kind::Dispatch, [8, 4, 1], None), (Groups::Positive, [8, 4, 1]));
        assert_eq!(observed(Mode::All, indirect, max, None), (Groups::All, max));
    }

    #[test]
    fn a_pair_counts_once_both_stamps_are_written_and_in_order() {
        assert_eq!(stamps(0, 0), Stamps::Pending);
        // (the resolve's copy can be seen half done)
        assert_eq!(stamps(1_000, 0), Stamps::Pending);
        assert_eq!(stamps(0, 1_000), Stamps::Pending);
        assert_eq!(stamps(2_000, 1_000), Stamps::Bad);
        assert_eq!(stamps(1_000, 1_000), Stamps::Span(0));
        assert_eq!(stamps(1_000, 4_500), Stamps::Span(3_500));
    }

    #[test]
    fn programs_are_ranked_by_their_total_and_keep_their_longest_call() {
        let mut t = HashMap::new();
        let (a, b, c) = ((Kind::Dispatch, 0xA, 0, Groups::All), (Kind::IndirectDispatch, 0xB, 0, Groups::All), (Kind::Draw, 0xC, 0xD, Groups::All));
        add(&mut t, a, 10, [1, 1, 1]);
        add(&mut t, a, 30, [8, 4, 1]);
        add(&mut t, a, 20, [2, 1, 1]);
        add(&mut t, b, 100, [1, 0, 0]);
        add(&mut t, c, 5, [3, 1, 0]);
        let r = top(&t, 2);
        assert_eq!(r.len(), 2);
        assert_eq!(r[0], (b, Total { calls: 1, ticks: 100, max: 100, size: [1, 0, 0] }));
        assert_eq!(r[1], (a, Total { calls: 3, ticks: 60, max: 30, size: [8, 4, 1] }));
        // the same op with the same program under two kinds stays two programs
        add(&mut t, (Kind::IndirectDispatch, 0xA, 0, Groups::All), 1, [1, 0, 0]);
        assert_eq!(top(&t, 10).len(), 4);
    }
}
