//! PSOs for a split compute entry. The first piece is the real PSO returned
//! to the caller. Other pieces and the lazily built whole form belong to it.
use super::*;
use super::super::used_journal::Journal;
use super::super::shader_code_probe as code_probe;
use crate::gpu::{dxil::kernel::DispatchChain, recomp::pso};
use std::collections::HashSet;
use std::sync::{Arc, LazyLock, OnceLock, Weak};

static PROGRAMS: AtomicU64 = AtomicU64::new(0);
static PIECES: AtomicU64 = AtomicU64::new(0);
static DISPATCHES: AtomicU64 = AtomicU64::new(0);
/// slabs dispatched (`pso::dispatch_slabs`)
static SLABS: AtomicU64 = AtomicU64::new(0);
/// scratch alive now, the most there was, and the most a dispatch would have needed at once (bytes)
static LIVE: AtomicU64 = AtomicU64::new(0);
static PEAK: AtomicU64 = AtomicU64::new(0);
static WANTED: AtomicU64 = AtomicU64::new(0);

struct IndirectUsed {
    now: Journal,
}

static INDIRECT_USED: OnceLock<IndirectUsed> = OnceLock::new();
static EARLIER_INDIRECT_USED: LazyLock<HashMap<u64, usize>> = LazyLock::new(|| {
    if cfg!(test) {
        HashMap::new()
    } else {
        parse_used_order(&std::fs::read_to_string(indirect_used_path()).unwrap_or_default())
    }
});

fn parse_used_order(text: &str) -> HashMap<u64, usize> {
    let mut order = HashMap::new();
    for record in text.lines()
        .filter_map(|line| u64::from_str_radix(line.trim(), 16).ok())
        .filter(|&record| record != 0)
    {
        let rank = order.len();
        order.entry(record).or_insert(rank);
    }
    order
}

fn indirect_used_path() -> std::path::PathBuf {
    crate::gpu::recomp::dxc::cache_dir().join("used-indirect-split.txt")
}

fn indirect_used() -> &'static IndirectUsed {
    INDIRECT_USED.get_or_init(|| {
        if cfg!(test) {
            return IndirectUsed { now: Journal::memory(HashSet::new()) };
        }
        let path = indirect_used_path();
        let now = Journal::file(path, earlier_indirect_used());
        IndirectUsed { now }
    })
}

fn note_indirect_use(chain: &Chain) {
    if !chain.indirect_noted.swap(true, Ordering::Relaxed) {
        indirect_used().now.note(chain.builder.record);
    }
}

pub(crate) fn earlier_indirect_used() -> HashSet<u64> {
    EARLIER_INDIRECT_USED.keys().copied().collect()
}

pub(crate) fn earlier_indirect_order() -> &'static HashMap<u64, usize> {
    &EARLIER_INDIRECT_USED
}

pub(crate) fn shutdown_indirect_used(timeout: std::time::Duration) {
    if let Some(used) = INDIRECT_USED.get() {
        let _ = used.now.shutdown_bounded(timeout);
    }
}

pub(crate) fn flush_indirect_used(timeout: std::time::Duration) {
    if let Some(used) = INDIRECT_USED.get() {
        let _ = used.now.flush_bounded(timeout);
    }
}

/// (only when a count changed since the last line: called every 10 s in every run)
pub(crate) fn log_counts() {
    static LAST: Mutex<[u64; 7]> = Mutex::new([0; 7]);
    let now = [&PROGRAMS, &PIECES, &DISPATCHES, &SLABS, &LIVE, &PEAK, &WANTED].map(|c| c.load(Ordering::Relaxed));
    if std::mem::replace(&mut *LAST.lock().unwrap(), now) == now {
        return;
    }
    let mib = |a: &AtomicU64| a.load(Ordering::Relaxed) >> 20;
    crate::xlog_info!("compute split: {} programs split, {} pieces built, {} chained dispatches issued in {} slabs; scratch {} MiB (most {}, largest dispatch {} in one slab)",
        PROGRAMS.load(Ordering::Relaxed), PIECES.load(Ordering::Relaxed), DISPATCHES.load(Ordering::Relaxed), SLABS.load(Ordering::Relaxed),
        mib(&LIVE), mib(&PEAK), mib(&WANTED));
}

/// The scratch a dispatch uses at once, `XCL_SPLIT_SCRATCH_MB` (256): more groups than fit run in
/// slabs. A retail title's split programs need 190 KB for each group (median), 3 GB for 960x540
/// pixels in groups of 8x4.
fn scratch_budget() -> u64 {
    static B: OnceLock<u64> = OnceLock::new();
    *B.get_or_init(|| std::env::var("XCL_SPLIT_SCRATCH_MB").ok().and_then(|v| v.trim().parse().ok()).filter(|&m| m > 0).unwrap_or(256u64).min(4096) << 20)
}

struct PipelineBuilder {
    device: ID3D12Device,
    create: PsoFn,
    signature: ID3D12RootSignature,
    samplers: Vec<pso::StaticSampler>,
    flags: D3D12_PIPELINE_STATE_FLAGS,
    node: u32,
    record: u64,
    mode: ComputeBuild,
}

impl PipelineBuilder {
    unsafe fn pipeline(&self, dxil: &[u8], iid: &GUID) -> Result<BuiltPipeline, HRESULT> {
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC { NodeMask: self.node, Flags: self.flags, ..Default::default() };
        let mut raw = std::ptr::null_mut();
        let (hr, in_driver, _, blob_bytes) = compute_container(self.device.as_raw(), self.create, &desc, self.signature.as_raw(),
            dxil, &self.samplers, self.record, iid, &mut raw, self.mode);
        // (as `translated_compute_pso_once` logs a huge whole program the driver refuses)
        if hr < 0 && dxil.len() >= huge_pso_bytes() {
            let root = driver_cache::ChainRoot::DirectConstants;
            crate::xlog_warn!(
                "D3D12.X: the driver refused a dispatch chain's compute PSO of record {:016x} ({} B DXIL, driver cache {}) with {hr:#x} after {} ms in the driver",
                self.record,
                dxil.len(),
                driver_cache::name_for_chain_root_node(dxil, self.flags.0, root, &self.samplers, self.node),
                in_driver.as_millis()
            );
        }
        if hr >= 0 && !raw.is_null() { Ok((ID3D12PipelineState::from_raw(raw), blob_bytes)) } else { Err(hr) }
    }
}

type BuiltPipeline = (ID3D12PipelineState, Option<usize>);

/// One exact chain's whole-form outcome. The owning `Chain` fixes device, DXIL, root signature,
/// flags and node; releasing/recreating the pipeline gets a fresh outcome.
pub(super) struct WholeBuild<T> {
    result: OnceLock<Result<T, HRESULT>>,
    retry_at: Mutex<Option<std::time::Instant>>,
}

impl<T: Clone> WholeBuild<T> {
    pub(super) fn new() -> Self {
        Self { result: OnceLock::new(), retry_at: Mutex::new(None) }
    }

    pub(super) fn get_or_build(&self, now: std::time::Instant, build: impl FnOnce() -> Result<T, HRESULT>) -> Result<T, HRESULT> {
        if let Some(result) = self.result.get() {
            return result.clone();
        }
        let mut retry_at = self.retry_at.lock().unwrap();
        if let Some(result) = self.result.get() {
            return result.clone();
        }
        if retry_at.is_some_and(|at| now < at) {
            return Err(crate::util::E_OUTOFMEMORY);
        }
        match build() {
            Err(hr) if hr == crate::util::E_OUTOFMEMORY => {
                *retry_at = Some(now + WHOLE_RETRY);
                Err(hr)
            }
            result => {
                let _ = self.result.set(result.clone());
                result
            }
        }
    }

    fn ready(&self) -> Option<Result<T, HRESULT>> {
        self.result.get().cloned()
    }
}

/// A transient whole-form OOM is retried after memory has had time to drain.
const WHOLE_RETRY: std::time::Duration = std::time::Duration::from_secs(10);

struct Chain {
    builder: Arc<PipelineBuilder>,
    tail: Vec<ID3D12PipelineState>,
    words: u32,
    whole_code: Vec<u8>,
    whole: WholeBuild<BuiltPipeline>,
    trace_id: u64,
    indirect_noted: AtomicBool,
    /// a thread of its own builds the whole form (`whole_ready`)
    whole_sent: AtomicBool,
}

/// A chain for the thread that builds its whole form (D3D12 objects are free-threaded).
struct ChainRef(Arc<Chain>);
unsafe impl Send for ChainRef {}

impl Chain {
    /// Build the whole form (or take the one built). `on_title_thread` is true only when a title
    /// thread is synchronously blocked waiting for this compile (registers a long PC call).
    unsafe fn whole(&self, on_title_thread: bool) -> Result<BuiltPipeline, String> {
        let result = match self.whole.ready() {
            Some(result) => result,
            None => {
                // (only when a title thread is held while this compile lasts, as in any other long PC call)
                let _call = on_title_thread.then(super::super::pso_async::pc_call);
                self.whole.get_or_build(std::time::Instant::now(), || self.builder.pipeline(&self.whole_code, &pc_iid(Kind::PipelineState)))
            }
        };
        result.map_err(|hr| if hr == crate::util::E_OUTOFMEMORY { "whole compute pipeline: out of memory".into() } else { format!("whole compute pipeline ({hr:#x})") })
    }

    fn code_tag(&self, lane: code_probe::Lane, bank: code_probe::Bank) -> Option<code_probe::Tag> {
        (self.trace_id != 0).then_some(code_probe::Tag { chain: self.trace_id, record: self.builder.record, lane, bank })
    }

    unsafe fn ready_whole(&self, on_title_thread: bool) -> Result<Whole, String> {
        let (pipeline, size) = self.whole(on_title_thread)?;
        let mut bank = code_probe::Bank::default();
        bank.add(size);
        Ok(Whole::Ready(pipeline, self.code_tag(code_probe::Lane::DirectWhole, bank)))
    }
}

type WholeJob = Box<dyn FnOnce() + Send + 'static>;

/// Single persistent worker (`xcl-pso-whole`, 64 MiB stack) for building split programs' whole
/// forms off the title thread. A single worker avoids spawning an unbounded number of 64 MiB-stack
/// OS threads behind `real::huge_compile_turn` (which already serializes late giant compiles), and
/// runs each job under `pso_async::with_late_build` so it gets half commit headroom. Each job is
/// wrapped in `catch_unwind` so a panic cannot kill the worker and strand queued chains.
fn whole_worker() -> Option<&'static std::sync::mpsc::Sender<WholeJob>> {
    static TX: OnceLock<Option<std::sync::mpsc::Sender<WholeJob>>> = OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<WholeJob>();
        std::thread::Builder::new()
            .name("xcl-pso-whole".into())
            .stack_size(64 << 20)
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        super::super::pso_async::with_late_build(job);
                    }))
                    .is_err()
                    {
                        crate::xlog_warn!("D3D12.X: whole split-PSO worker caught a panic; continuing queued builds");
                    }
                }
            })
            .ok()
            .map(|_| tx)
    })
    .as_ref()
}

/// Clears `whole_sent` if a queued whole-form job panics or is dropped before completing normally.
struct WholeSentGuard {
    job: ChainRef,
    finished: bool,
}

impl WholeSentGuard {
    fn finish(mut self) {
        self.finished = true;
    }
}

impl Drop for WholeSentGuard {
    fn drop(&mut self) {
        if !self.finished && self.job.0.whole.ready().is_none() {
            self.job.0.whole_sent.store(false, Ordering::Release);
        }
    }
}

fn enqueue_whole(job: WholeJob) -> bool {
    whole_worker().is_some_and(|tx| tx.send(job).is_ok())
}

static CHAINS: LazyLock<Mutex<HashMap<usize, Arc<Chain>>>> = LazyLock::new(Default::default);
/// Shared for the process lifetime so chains with a common piece also share its driver blob.
static SIGNATURES: LazyLock<Mutex<HashMap<(usize, Vec<u32>), ID3D12RootSignature>>> = LazyLock::new(Default::default);

fn sampler_key(samplers: &[pso::StaticSampler]) -> Vec<u32> {
    samplers.iter().flat_map(|(words, comparison)| words.iter().copied().chain([*comparison as u32])).collect()
}

unsafe fn signature_for(dev: &ID3D12Device, samplers: &[pso::StaticSampler]) -> Option<ID3D12RootSignature> {
    let key = (dev.as_raw() as usize, sampler_key(samplers));
    if let Some(signature) = SIGNATURES.lock().unwrap().get(&key).cloned() {
        return Some(signature);
    }
    let created = match pso::dispatch_chain_root_signature(dev, samplers) {
        Ok(signature) => signature,
        Err(e) => {
            note_translation_error(format!("dispatch-chain root signature: {e}"));
            return None;
        }
    };
    Some(SIGNATURES.lock().unwrap().entry(key).or_insert(created).clone())
}

pub(super) unsafe fn build(this: *mut c_void, create: PsoFn, desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC,
    iid: *const GUID, result: *mut *mut c_void, record: u64, whole: &[u8], samplers: &[pso::StaticSampler],
    plan: Arc<DispatchChain>) -> Option<usize> {
    if result.is_null() || iid.is_null() || plan.pieces.len() < 2 { return None; }
    let dev = ID3D12Device::from_raw_borrowed(&this)?;
    let signature = signature_for(dev, samplers)?;
    let rs = signature.as_raw() as usize;
    let builder = Arc::new(PipelineBuilder { device: dev.clone(), create, signature, samplers: samplers.to_vec(),
        flags: desc.Flags, node: desc.NodeMask, record, mode: ComputeBuild::DirectChain });
    let jobs = (0..plan.pieces.len()).map(|i| {
        let plan = plan.clone();
        let builder = builder.clone();
        let iid = if i == 0 { *iid } else { pc_iid(Kind::PipelineState) };
        Box::new(move || builder.pipeline(&plan.pieces[i], &iid).map_or(0, |(p, _)| p.into_raw() as usize)) as super::super::pso_async::Job
    }).collect();
    // Take ownership of every success, including when a different piece failed.
    let largest = plan.pieces.iter().map(Vec::len).max().unwrap_or(0);
    let built: Vec<_> = super::super::pso_async::build_pieces(jobs, largest).into_iter()
        .map(|p| (p != 0).then(|| ID3D12PipelineState::from_raw(p as *mut c_void))).collect();
    let mut pieces = built.into_iter().collect::<Option<Vec<_>>>()?.into_iter();
    let first = pieces.next()?;
    let chain = Arc::new(Chain { builder, tail: pieces.collect(), words: plan.dwords_per_group,
        whole_code: whole.to_vec(), whole: WholeBuild::new(), trace_id: code_probe::next_chain(),
        indirect_noted: AtomicBool::new(false), whole_sent: AtomicBool::new(false) });
    // Initialize the journal on this preparation worker, never on the first recording call.
    let _ = indirect_used();
    PROGRAMS.fetch_add(1, Ordering::Relaxed);
    PIECES.fetch_add(plan.pieces.len() as u64, Ordering::Relaxed);
    *result = first.into_raw();
    CHAINS.lock().unwrap().insert(*result as usize, chain);
    Some(rs)
}

pub(super) fn forget(pso: usize) {
    let gone = CHAINS.lock().unwrap().remove(&pso);
    drop(gone); // releasing a tail PSO also goes through forget_pso
}

/// The whole form of a split program for an indirect dispatch, which runs no chain (its group
/// counts are the GPU's).
pub(in crate::hle::d3d12x) enum Whole {
    /// no split program: the pipeline as it is
    Plain,
    Ready(ID3D12PipelineState, Option<code_probe::Tag>),
    /// still being built on the `xcl-pso-whole` worker: this dispatch goes without it
    Late,
}

/// `whole` where a compute pipeline's dispatches go on without it while it is built
/// (`pso_async::cs_goes_on`): the whole form, the largest program the driver compiles, is queued
/// onto the single `xcl-pso-whole` worker, once, and until it is there its dispatches are left out
/// as those of any late compute pipeline. Built in the call, a retail title's render thread stood
/// in the driver's compiler for it (1.1 MB of DXIL) and every other thread that dispatched it
/// stood behind its build: no frame for over two minutes after its first world frame.
pub(in crate::hle::d3d12x) unsafe fn whole_ready(pso: usize) -> Result<Whole, String> {
    let chain = CHAINS.lock().unwrap().get(&pso).cloned();
    let Some(chain) = chain else { return Ok(Whole::Plain) };
    // Signatures and argument buffers that cannot use the split indirect path still need
    // the whole pipeline with this chain's root signature on the next launch.
    note_indirect_use(&chain);
    if chain.whole.ready().is_some() {
        return chain.ready_whole(false);
    }
    if !super::super::pso_async::cs_goes_on() || !queue_whole(&chain) {
        return chain.ready_whole(true);
    }
    Ok(Whole::Late)
}

/// Queue `chain`'s whole form onto the `xcl-pso-whole` worker, once; false: it could not be.
fn queue_whole(chain: &Arc<Chain>) -> bool {
    if chain.whole_sent.swap(true, Ordering::AcqRel) {
        return true;
    }
    let guard = WholeSentGuard { job: ChainRef(chain.clone()), finished: false };
    let queued = enqueue_whole(Box::new(move || {
        match unsafe { guard.job.0.whole(false) } {
            Ok(_) => guard.finish(),
            // out of memory (`WholeBuild`): no result is kept, and the guard lets a later
            // dispatch queue it again after `WHOLE_RETRY`
            Err(_) if guard.job.0.whole.ready().is_none() => drop(guard),
            Err(e) => {
                crate::xlog_warn!("D3D12.X: the whole form of a split compute program was not built ({e}): its indirect dispatches stay left out");
                guard.finish();
            }
        }
    }));
    if !queued {
        chain.whole_sent.store(false, Ordering::Release);
    }
    queued
}

struct Scratch {
    buffer: ID3D12Resource,
    bytes: u64,
}

impl Drop for Scratch {
    fn drop(&mut self) {
        LIVE.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

struct Recording {
    scratch: Arc<Scratch>,
    /// Keep the title-visible first piece alive while this recording may still execute.
    first: ID3D12PipelineState,
    chain: Arc<Chain>,
    _indirect_commands: Option<Arc<CommandStorage>>,
}

static RECORDINGS: LazyLock<Mutex<HashMap<usize, Vec<Arc<Recording>>>>> = LazyLock::new(Default::default);
/// list → the allocator it records on and the scratch its chains share: they are dispatched one
/// after another, with a barrier between them (the recordings keep it alive)
static SHARED: LazyLock<Mutex<HashMap<usize, (usize, std::sync::Weak<Scratch>)>>> = LazyLock::new(Default::default);
/// One recording list reuses indirect commands at offset zero. Buffer state transitions are
/// resource-wide, so storage is deliberately never shared across lists.
static COMMANDS: LazyLock<Mutex<HashMap<usize, (usize, Weak<CommandStorage>)>>> = LazyLock::new(Default::default);

struct CommandStorage {
    buffer: ID3D12Resource,
    bytes: u64,
}

const COMMAND_STORAGE_BYTES: u64 = 64 << 10;

fn command_storage_bytes(bytes: u64) -> u64 {
    bytes.max(COMMAND_STORAGE_BYTES).next_multiple_of(COMMAND_STORAGE_BYTES)
}

unsafe fn commands_for(
    dev: &ID3D12Device, list: usize, allocator: usize, bytes: u64,
) -> Option<Arc<CommandStorage>> {
    {
        let commands = COMMANDS.lock().unwrap();
        if let Some((_, storage)) = commands.get(&list).filter(|entry| entry.0 == allocator) {
            if let Some(storage) = storage.upgrade().filter(|storage| storage.bytes >= bytes) {
                return Some(storage);
            }
        }
    }
    let size = command_storage_bytes(bytes);
    let storage = Arc::new(CommandStorage { buffer: pso::chain_commands_storage(dev, size)?, bytes: size });
    COMMANDS.lock().unwrap().insert(list, (allocator, Arc::downgrade(&storage)));
    Some(storage)
}

/// `list` begins another recording, which the GPU may run beside the last one.
pub(in crate::hle::d3d12x) fn list_reset(list: usize) {
    SHARED.lock().unwrap().remove(&list);
    COMMANDS.lock().unwrap().remove(&list);
}

/// `to` records right after `from` on the same allocator: its chains go on in `from`'s scratch.
pub(in crate::hle::d3d12x) fn list_follows(from: usize, to: usize) {
    let mut shared = SHARED.lock().unwrap();
    if let Some(e) = shared.get(&from).cloned() {
        shared.insert(to, e);
    }
}

/// The scratch of all recordings alive together, `XCL_SPLIT_SCRATCH_TOTAL_MB` (384). A recording
/// keeps its scratch until its allocator is reset, and a title that records ahead of the GPU has
/// many: with a bound on one dispatch alone a retail title's world took 1.2 GB and went on growing.
fn scratch_total() -> u64 {
    static B: OnceLock<u64> = OnceLock::new();
    *B.get_or_init(|| std::env::var("XCL_SPLIT_SCRATCH_TOTAL_MB").ok().and_then(|v| v.trim().parse().ok()).filter(|&m| m > 0).unwrap_or(384u64) << 20)
}

/// A recording gets at least this much (or one group's worth) however much the others hold.
const LEAST: u64 = 2 << 20;

/// How much scratch a dispatch of `needed` bytes (`group` for one group) runs with at once: the
/// list's own buffer (`had` bytes) when that is enough or no more may be made, else a new one of
/// the bytes given (second: make one).
fn scratch_bytes(needed: u64, group: u64, budget: u64, had: Option<u64>, live: u64, total: u64) -> (u64, bool) {
    let want = needed.min(budget).max(group);
    let room = total.saturating_sub(live);
    match had {
        Some(h) if h >= want || (room < want && h >= group) => (h, false),
        _ => (want.min(room.max(LEAST)).max(group), true),
    }
}

/// A scratch for a chain of `needed` bytes recorded on `list` with `allocator`, and whether a
/// chain before it on the list used it.
unsafe fn scratch_for(dev: &ID3D12Device, list: usize, allocator: usize, needed: u64, group: u64) -> Option<(Arc<Scratch>, bool)> {
    let had = SHARED.lock().unwrap().get(&list).filter(|s| s.0 == allocator).and_then(|s| s.1.upgrade());
    let (bytes, make) = scratch_bytes(needed, group, scratch_budget(), had.as_ref().map(|s| s.bytes), LIVE.load(Ordering::Relaxed), scratch_total());
    if !make {
        return had.map(|s| (s, true));
    }
    let s = Arc::new(Scratch { buffer: scratch_buffer(dev, bytes)?, bytes });
    let live = LIVE.fetch_add(bytes, Ordering::Relaxed) + bytes;
    PEAK.fetch_max(live, Ordering::Relaxed);
    SHARED.lock().unwrap().insert(list, (allocator, Arc::downgrade(&s)));
    Some((s, false))
}

pub(in crate::hle::d3d12x) fn allocator_reset(allocator: usize) {
    let recordings = RECORDINGS.lock().unwrap().remove(&allocator);
    drop(recordings);
}

unsafe fn scratch_buffer(dev: &ID3D12Device, bytes: u64) -> Option<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: bytes, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default()
    };
    let mut resource = None;
    dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, CreationNodeMask: 1, VisibleNodeMask: 1, ..Default::default() },
        D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, None, &mut resource).ok()?;
    resource
}

fn remapped_grid(mut grid: [u32; 3], remap: Option<(u32, u32)>) -> Option<[u32; 3]> {
    if grid.into_iter().any(|n| n > 65_535) {
        return None;
    }
    if let Some((ratio, dim)) = remap {
        let count = grid.get_mut(dim as usize)?;
        let scaled = count.checked_mul(ratio)?;
        // D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION (an SDK macro, not in windows-rs).
        if scaled > 65_535 {
            return None;
        }
        *count = scaled;
    }
    Some(grid)
}

/// Called with the original six ABI views bound. The extended signature is
/// common to every piece and the whole fallback. Choose before recording any
/// part of the dispatch, including when scratch allocation fails.
pub(in crate::hle::d3d12x) unsafe fn dispatch(
    list: &ID3D12GraphicsCommandList, original: usize, pso: usize, allocator: usize, grid: [u32; 3],
) -> Result<(), String> {
    if grid.into_iter().any(|n| n > 65_535) {
        return Err("dispatch group count exceeds 65535 on one axis".into());
    }
    let [x, y, z] = grid;
    let chain = CHAINS.lock().unwrap().get(&pso).cloned();
    let Some(chain) = chain else {
        match remapped_grid(grid, super::pso_dispatch_remap_exact(pso)) {
            Some([x, y, z]) => list.Dispatch(x, y, z),
            None => {
                let whole = super::remap_fallback::whole_exact(pso)?;
                super::bind_pipeline_exact(list.as_raw(), original, whole.as_raw() as usize);
                list.Dispatch(x, y, z);
            }
        }
        return Ok(())
    };
    if grid.contains(&0) { return Ok(()); }
    // A title Reset can switch to a different PC allocator while this
    // recording is still submitted on the old one. Retain by backing.
    let allocator = if super::super::alloc_pool::enabled() {
        super::super::alloc_pool::recording_backing(list.as_raw() as usize).unwrap_or(0)
    } else { allocator };
    let group = u64::from(chain.words) * 4;
    let needed = grid.into_iter().fold(group, |s, n| s.saturating_mul(n as u64));
    WANTED.fetch_max(needed, Ordering::Relaxed);
    let scratch = (allocator != 0 && list.GetType() != D3D12_COMMAND_LIST_TYPE_BUNDLE)
        .then(|| scratch_for(&chain.builder.device, list.as_raw() as usize, allocator, needed, group)).flatten();
    let most = scratch.as_ref().map_or(1, |(s, _)| (s.bytes / group).max(1));
    let slabs = pso::dispatch_slabs(grid, most);
    let Some((scratch, used)) = scratch else {
        let (whole, _) = chain.whole(true)?;
        super::bind_pipeline_exact(list.as_raw(), original, whole.as_raw() as usize);
        list.Dispatch(x, y, z);
        return Ok(());
    };
    let first = ID3D12PipelineState::from_raw_borrowed(&(pso as *mut c_void)).ok_or("first compute piece")?.clone();
    let held = Arc::new(Recording { scratch, first, chain, _indirect_commands: None });
    RECORDINGS.lock().unwrap().entry(allocator).or_default().push(held.clone());
    DISPATCHES.fetch_add(1, Ordering::Relaxed);
    SLABS.fetch_add(slabs.len() as u64, Ordering::Relaxed);
    pso::record_dispatch_chain(
        list, grid, most, &held.scratch.buffer, used,
        std::iter::once(&held.first).chain(&held.chain.tail),
        |piece| super::bind_pipeline_exact(list.as_raw(), original, piece.as_raw() as usize),
    );
    Ok(())
}

fn indirect_rounds() -> u32 {
    static ROUNDS: OnceLock<u32> = OnceLock::new();
    *ROUNDS.get_or_init(|| std::env::var("XCL_SPLIT_INDIRECT_ROUNDS").ok().and_then(|v| v.trim().parse().ok())
        .filter(|&n| n > 0).unwrap_or(16u32).min(1024))
}

/// What `execute_indirect` did with a split program's indirect dispatch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::hle::d3d12x) enum Indirect {
    /// its chain ran
    Ran,
    /// not a split program, or one whose chain cannot run here: the whole form (`whole_ready`)
    Whole,
}

/// Run one Dispatch-only indirect command through an existing split chain: the pieces a direct
/// dispatch runs, each round's root constants and groups from the slicer's commands
/// (`pso::chain_command_signature`), so it waits for no other build. The slicer writes either
/// bounded piece commands or the whole-form command, never a partial chain; the latter is left out
/// while the whole form is not there (queued as for `whole_ready`, never waited for).
/// `around_slicer(true)` and `(false)` bracket the one pass that reads `args`, only when it is
/// recorded.
pub(in crate::hle::d3d12x) unsafe fn execute_indirect(
    list: &ID3D12GraphicsCommandList, original: usize, pso: usize, allocator: usize, args: u64,
    bind: impl FnOnce(usize) -> Result<(), String>, mut around_slicer: impl FnMut(bool),
) -> Result<Indirect, String> {
    let Some(chain) = CHAINS.lock().unwrap().get(&pso).cloned() else { return Ok(Indirect::Whole) };
    note_indirect_use(&chain);
    let allocator = if super::super::alloc_pool::enabled() {
        super::super::alloc_pool::recording_backing(list.as_raw() as usize).unwrap_or(0)
    } else { allocator };
    if allocator == 0 || list.GetType() == D3D12_COMMAND_LIST_TYPE_BUNDLE { return Ok(Indirect::Whole); }
    let group = u64::from(chain.words) * 4;
    let Some((scratch, _)) = scratch_for(&chain.builder.device, list.as_raw() as usize, allocator, scratch_budget(), group) else {
        return Ok(Indirect::Whole);
    };
    let signature = pso::chain_command_signature(&chain.builder.device, &chain.builder.signature)?;
    let tail_signature = pso::dispatch_command_signature(&chain.builder.device)?;
    // for a dispatch whose groups do not fit the slicer's rounds
    let whole = match chain.whole.ready() {
        Some(result) => result.ok(),
        None => {
            queue_whole(&chain);
            None
        }
    };
    let rounds = indirect_rounds();
    let command_bytes = pso::chain_tail_offset(rounds) + 12;
    let commands = commands_for(
        &chain.builder.device, list.as_raw() as usize, allocator, command_bytes,
    ).ok_or("no command buffer for split ExecuteIndirect")?;
    let first = ID3D12PipelineState::from_raw_borrowed(&(pso as *mut c_void)).ok_or("first compute piece")?.clone();
    around_slicer(true);
    let sliced = pso::record_indirect_slicer(
        list, args, rounds, (scratch.bytes / group).max(1), &commands.buffer,
        |slicer| super::bind_pipeline_exact(list.as_raw(), original, slicer.as_raw() as usize),
    );
    around_slicer(false);
    sliced?;
    let bound = bind(chain.builder.signature.as_raw() as usize);
    if bound.is_ok() {
        use super::super::gpu_profile;
        let pair = gpu_profile::begin_split_indirect(list.as_raw(), pso);
        if let Some((whole, _)) = &whole {
            super::bind_pipeline_exact(list.as_raw(), original, whole.as_raw() as usize);
            list.ExecuteIndirect(&tail_signature, 1, &commands.buffer,
                pso::chain_tail_offset(rounds), None::<&ID3D12Resource>, 0);
        }
        pso::record_dispatch_chain_indirect(
            list, &signature, &commands.buffer, rounds, &scratch.buffer, std::iter::once(&first).chain(&chain.tail),
            |piece| super::bind_pipeline_exact(list.as_raw(), original, piece.as_raw() as usize),
        );
        gpu_profile::end_profile(list.as_raw(), pair);
        if code_probe::enabled() {
            // (the pieces' blob sizes are not kept: counted, unsized)
            let mut pieces = code_probe::Bank::default();
            (0..=chain.tail.len()).for_each(|_| pieces.add(None));
            let whole_code = whole.as_ref().map(|&(_, size)| {
                let mut bank = code_probe::Bank::default();
                bank.add(size);
                bank
            });
            super::super::list_x::note_split_code(list.as_raw(), [
                whole_code.and_then(|bank| chain.code_tag(code_probe::Lane::IndirectWhole, bank)),
                chain.code_tag(code_probe::Lane::IndirectPieces, pieces),
            ].into_iter().flatten());
        }
    }
    pso::restore_indirect_commands(list, &commands.buffer);
    RECORDINGS.lock().unwrap().entry(allocator).or_default().push(Arc::new(Recording {
        scratch, first, chain, _indirect_commands: Some(commands),
    }));
    bound?;
    Ok(Indirect::Ran)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indirect_history_ranks_distinct_nonzero_records_by_first_use() {
        assert_eq!(
            parse_used_order("2\n0000000000000001\ninvalid\n0\n2\n3\n"),
            HashMap::from([(2, 0), (1, 1), (3, 2)]),
        );
    }

    const MB: u64 = 1 << 20;

    #[test]
    fn indirect_command_storage_covers_the_fixed_recording_at_64k_granularity() {
        assert_eq!(command_storage_bytes(12), 64 << 10);
        assert_eq!(command_storage_bytes((64 << 10) + 1), 128 << 10);
        assert!(command_storage_bytes(pso::chain_tail_offset(1024) + 12)
            >= pso::chain_tail_offset(1024) + 12);
    }

    #[test]
    fn signature_identity_includes_sampler_words_order_and_comparison() {
        let a = ([1, 2, 3, 4], false);
        let b = ([5, 6, 7, 8], true);
        assert_eq!(sampler_key(&[a, b]), sampler_key(&[a, b]));
        assert_ne!(sampler_key(&[a, b]), sampler_key(&[b, a]));
        assert_ne!(sampler_key(&[a]), sampler_key(&[([1, 2, 3, 4], true)]));
    }

    #[test]
    fn remapped_grid_scales_only_its_dimension_and_refuses_overflow() {
        assert_eq!(remapped_grid([3, 5, 7], Some((4, 1))), Some([3, 20, 7]));
        assert_eq!(remapped_grid([3, 5, 7], None), Some([3, 5, 7]));
        assert_eq!(remapped_grid([65_535, 1, 1], None), Some([65_535, 1, 1]));
        assert_eq!(remapped_grid([65_536, 1, 1], None), None);
        assert_eq!(remapped_grid([1, 65_536, 1], None), None);
        assert_eq!(remapped_grid([1, 1, 65_536], None), None);
        assert_eq!(remapped_grid([32_768, 1, 1], Some((2, 0))), None);
        assert_eq!(remapped_grid([u32::MAX, 1, 1], Some((2, 0))), None);
        assert_eq!(remapped_grid([1, 1, 1], Some((2, 3))), None);
    }

    #[test]
    fn released_pipeline_does_not_lend_its_remap_to_address_reuse() {
        let pso = 0x7E57_6400usize;
        super::super::note_pso_dispatch_remap(pso as *mut c_void, Some((4, 0)));
        assert_eq!(super::super::pso_dispatch_remap(pso), Some((4, 0)));
        super::super::forget_pso_for_test(pso);
        assert_eq!(super::super::pso_dispatch_remap(pso), None);
    }

    #[test]
    fn a_list_recorded_after_another_goes_on_in_its_scratch() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::{D3D12CreateDevice, ID3D12Device};
        use windows::Win32::Graphics::Dxgi::*;
        let mut dev: Option<ID3D12Device> = None;
        if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev) }.is_err() {
            let warp = unsafe { CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>()) };
            if warp.and_then(|w| unsafe { D3D12CreateDevice(&w, D3D_FEATURE_LEVEL_11_0, &mut dev) }).is_err() {
                crate::gpu::recomp::runner::skip_test("no GPU");
                return;
            }
        }
        let dev = dev.unwrap();
        let (a, b, c, alloc) = (0x7E57_5C01usize, 0x7E57_5C02usize, 0x7E57_5C03usize, 0x7E57_5CA0usize);
        let (first, used) = unsafe { super::scratch_for(&dev, a, alloc, MB, 4096) }.unwrap();
        assert!(!used);
        super::list_follows(a, b);
        let (second, used) = unsafe { super::scratch_for(&dev, b, alloc, MB, 4096) }.unwrap();
        assert!(used && std::sync::Arc::ptr_eq(&first, &second), "the list after it made a scratch of its own");
        let (third, _) = unsafe { super::scratch_for(&dev, c, alloc, MB, 4096) }.unwrap();
        assert!(!std::sync::Arc::ptr_eq(&first, &third));
        for list in [a, b, c] {
            super::list_reset(list);
        }
    }

    #[test]
    fn a_chains_scratch_is_bounded_by_what_all_recordings_hold() {
        let group = 187 << 10;
        // the first of a recording: as much as it needs, up to the budget of one dispatch
        assert_eq!(scratch_bytes(15 * MB, group, 64 * MB, None, 0, 384 * MB), (15 * MB, true));
        assert_eq!(scratch_bytes(900 * MB, group, 64 * MB, None, 0, 384 * MB), (64 * MB, true));
        // the others hold nearly all: what is left, and at least LEAST
        assert_eq!(scratch_bytes(900 * MB, group, 64 * MB, None, 364 * MB, 384 * MB), (20 * MB, true));
        assert_eq!(scratch_bytes(900 * MB, group, 64 * MB, None, 1200 * MB, 384 * MB), (LEAST, true));
        // the list's own buffer: kept when big enough, or when no more may be made
        assert_eq!(scratch_bytes(8 * MB, group, 64 * MB, Some(16 * MB), 100 * MB, 384 * MB), (16 * MB, false));
        assert_eq!(scratch_bytes(60 * MB, group, 64 * MB, Some(16 * MB), 380 * MB, 384 * MB), (16 * MB, false));
        // … but made again, larger, while there is room
        assert_eq!(scratch_bytes(60 * MB, group, 64 * MB, Some(16 * MB), 100 * MB, 384 * MB), (60 * MB, true));
        // one group always fits, whatever the bounds say
        assert_eq!(scratch_bytes(9 * MB, 9 * MB, 4 * MB, None, 400 * MB, 384 * MB), (9 * MB, true));
        assert_eq!(scratch_bytes(9 * MB, 9 * MB, 4 * MB, Some(MB), 400 * MB, 384 * MB), (9 * MB, true));
    }

    #[test]
    fn a_non_oom_whole_failure_is_final_only_for_that_chain() {
        let at = std::time::Instant::now();
        let whole: WholeBuild<u32> = WholeBuild::new();
        let mut calls = 0;
        assert_eq!(whole.get_or_build(at, || { calls += 1; Err(crate::util::E_FAIL) }), Err(crate::util::E_FAIL));
        assert_eq!(whole.get_or_build(at + WHOLE_RETRY, || { calls += 1; Ok(7) }), Err(crate::util::E_FAIL));
        assert_eq!(calls, 1, "the same immutable chain does not repeat a deterministic driver failure");

        let rebuilt: WholeBuild<u32> = WholeBuild::new();
        assert_eq!(rebuilt.get_or_build(at, || Ok(7)), Ok(7), "a new chain after policy/cache changes still builds");
    }

    #[test]
    fn a_whole_oom_is_throttled_then_retried() {
        let at = std::time::Instant::now();
        let whole: WholeBuild<u32> = WholeBuild::new();
        let mut calls = 0;
        assert_eq!(whole.get_or_build(at, || { calls += 1; Err(crate::util::E_OUTOFMEMORY) }), Err(crate::util::E_OUTOFMEMORY));
        assert_eq!(whole.get_or_build(at + WHOLE_RETRY / 2, || { calls += 1; Ok(7) }), Err(crate::util::E_OUTOFMEMORY));
        assert_eq!(calls, 1, "calls during the cooldown do not enter the driver");
        assert_eq!(whole.get_or_build(at + WHOLE_RETRY, || { calls += 1; Ok(7) }), Ok(7));
        assert_eq!(whole.get_or_build(at + WHOLE_RETRY * 2, || { calls += 1; Ok(8) }), Ok(7));
        assert_eq!(calls, 2, "the successful retry is retained");
    }

    #[test]
    fn failed_binding_keeps_indirect_commands_until_allocator_reset() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        unsafe extern "system" fn never(_: *mut c_void, _: *const c_void, _: *const GUID, _: *mut *mut c_void) -> HRESULT { E_INVALIDARG }
        unsafe {
            let mut dev = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            }
            let dev = dev.unwrap();
            let Ok(dxil) = crate::gpu::recomp::dxc::compile("[numthreads(1,1,1)] void main() {}", "main", "cs_6_0", &[]) else {
                return crate::gpu::recomp::runner::skip_test("no DXC");
            };
            let rs = pso::dispatch_chain_root_signature(&dev, &[]).unwrap();
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC { pRootSignature: std::mem::transmute_copy(&rs),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr().cast(), BytecodeLength: dxil.len() }, ..Default::default() };
            let first: ID3D12PipelineState = dev.CreateComputePipelineState(&desc).unwrap();
            let whole = WholeBuild::new();
            whole.get_or_build(std::time::Instant::now(), || Ok((first.clone(), None))).unwrap();
            let builder = Arc::new(PipelineBuilder { device: dev.clone(), create: never, signature: rs.clone(), samplers: Vec::new(),
                flags: D3D12_PIPELINE_STATE_FLAG_NONE, node: 0, record: 0, mode: ComputeBuild::DirectChain });
            let key = first.as_raw() as usize;
            CHAINS.lock().unwrap().insert(key, Arc::new(Chain { builder, tail: vec![first.clone()], words: 4,
                whole_code: Vec::new(), whole, trace_id: 0, indirect_noted: AtomicBool::new(false), whole_sent: AtomicBool::new(false) }));
            let ty = D3D12_COMMAND_LIST_TYPE_COMPUTE;
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc, None).unwrap();
            // (a list as XCL has a title's: the slicer is bound through the PC call)
            super::super::adopt(list.as_raw(), Kind::CommandList);
            super::super::super::list_x::on_create(list.as_raw(), alloc.as_raw() as usize, 0, ty);
            let (raw_list, allocator) = (list.as_raw() as usize, alloc.as_raw() as usize);
            super::super::super::alloc_pool::created_on(raw_list, allocator, ty.0);
            let args = pso::chain_commands_buffer(&dev, 1).unwrap();
            assert_eq!(execute_indirect(&list, key, key, allocator, args.GetGPUVirtualAddress(), |_| Err("bind failed".into()), |_| {}), Err("bind failed".into()));
            let recorded = RECORDINGS.lock().unwrap().get(&allocator).unwrap()[0]._indirect_commands.clone().unwrap();
            let reused = commands_for(&dev, raw_list, allocator, pso::chain_tail_offset(1) + 12).unwrap();
            assert!(Arc::ptr_eq(&recorded, &reused));
            list_reset(raw_list);
            let next_recording = commands_for(&dev, raw_list, allocator, pso::chain_tail_offset(1) + 12).unwrap();
            assert!(!Arc::ptr_eq(&recorded, &next_recording));
            type Close = unsafe extern "system" fn(*mut c_void) -> HRESULT;
            let close: Close = std::mem::transmute(super::super::orig_fn(list.as_raw(), 9));
            assert!(close(list.as_raw()) >= 0);
            allocator_reset(allocator);
            list_reset(raw_list);
            forget(key);
            super::super::super::alloc_pool::forget_list(raw_list);
        }
    }

    /// An indirect dispatch of a split program runs the chain's own pieces under its root signature
    /// at once, with no other build and no whole form there: it never waits for the whole form
    /// (only queues it, for the slicer's overflow tail).
    #[test]
    fn an_indirect_dispatch_runs_its_chain_without_any_whole_form() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        unsafe extern "system" fn never(_: *mut c_void, _: *const c_void, _: *const GUID, _: *mut *mut c_void) -> HRESULT { E_INVALIDARG }
        unsafe {
            let mut dev = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            }
            let dev = dev.unwrap();
            let Ok(dxil) = crate::gpu::recomp::dxc::compile("[numthreads(1,1,1)] void main() {}", "main", "cs_6_0", &[]) else {
                return crate::gpu::recomp::runner::skip_test("no DXC");
            };
            let rs = pso::dispatch_chain_root_signature(&dev, &[]).unwrap();
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC { pRootSignature: std::mem::transmute_copy(&rs),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr().cast(), BytecodeLength: dxil.len() }, ..Default::default() };
            let first: ID3D12PipelineState = dev.CreateComputePipelineState(&desc).unwrap();
            let builder = Arc::new(PipelineBuilder { device: dev.clone(), create: never, signature: rs.clone(), samplers: Vec::new(),
                flags: D3D12_PIPELINE_STATE_FLAG_NONE, node: 0, record: 0, mode: ComputeBuild::DirectChain });
            // (marked as queued: no whole-form job runs here)
            let chain = Arc::new(Chain { builder, tail: vec![first.clone()], words: 4, whole_code: Vec::new(), whole: WholeBuild::new(),
                trace_id: 0, indirect_noted: AtomicBool::new(false), whole_sent: AtomicBool::new(true) });
            let ty = D3D12_COMMAND_LIST_TYPE_COMPUTE;
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc, None).unwrap();
            // (a list as XCL has a title's: the chain binds its pieces through the PC calls)
            super::super::adopt(list.as_raw(), Kind::CommandList);
            super::super::super::list_x::on_create(list.as_raw(), alloc.as_raw() as usize, 0, ty);
            let (raw_list, allocator) = (list.as_raw() as usize, alloc.as_raw() as usize);
            super::super::super::alloc_pool::created_on(raw_list, allocator, ty.0);
            let args = pso::chain_commands_buffer(&dev, 1).unwrap();
            let key = first.as_raw() as usize;
            // the chain's own root signature, which `bind` sets as the title's binding does
            let bind = |root: usize| {
                assert_eq!(root, rs.as_raw() as usize, "the chain's root signature, as for a direct dispatch");
                list.SetComputeRootSignature(&rs);
                Ok(())
            };
            // (the guard's transitions around the slicer: none where no chain records one)
            let mut around = Vec::new();
            assert_eq!(execute_indirect(&list, key, key, allocator, args.GetGPUVirtualAddress(), |_| Ok(()), |r| around.push(r)), Ok(Indirect::Whole));
            assert!(around.is_empty(), "no slicer, no transitions");
            CHAINS.lock().unwrap().insert(key, chain);
            assert_eq!(execute_indirect(&list, key, key, allocator, args.GetGPUVirtualAddress(), bind, |r| around.push(r)), Ok(Indirect::Ran));
            assert_eq!(around, [true, false], "the slicer bracketed once");
            let ran = CHAINS.lock().unwrap().get(&key).cloned().unwrap();
            assert!(ran.whole.ready().is_none(), "the whole form was not built");
            type Close = unsafe extern "system" fn(*mut c_void) -> HRESULT;
            let close: Close = std::mem::transmute(super::super::orig_fn(list.as_raw(), 9));
            assert!(close(list.as_raw()) >= 0, "the recorded chain closes");
            allocator_reset(allocator);
            list_reset(raw_list);
            forget(key);
            super::super::super::alloc_pool::forget_list(raw_list);
        }
    }

    /// A split program's indirect dispatch runs its chain from the counts the guard let through
    /// (`bind::execute_indirect_chain`), not from the title's buffer: the slicer, the one pass that
    /// reads them, writes no groups for garbage there, where it would clamp it to 65 535 groups.
    /// And the pieces run the groups the slicer wrote: vkd3d-proton ran their ExecuteIndirects
    /// from the commands as they were before it (`pso::record_indirect_slicer`).
    #[test]
    fn a_split_indirect_dispatch_slices_the_counts_the_guard_let_through() {
        use super::super::super::{bind, indirect_guard, list_x};
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        unsafe extern "system" fn never(_: *mut c_void, _: *const c_void, _: *const GUID, _: *mut *mut c_void) -> HRESULT { E_INVALIDARG }
        // the counts in the title's buffer, and the groups the slicer may hand the pieces
        let cases: [([u32; 3], u64); 3] = [([3, 2, 1], 6), ([1, 1, 0x1_0000], 0), ([2, 1, 1], 2)];
        unsafe {
            let _one = indirect_guard::tests::ONE.lock().unwrap_or_else(|e| e.into_inner());
            let mut dev = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            }
            let dev: ID3D12Device = dev.unwrap();
            // (a piece that counts its groups, in the ABI's first root UAV)
            let src = "RWByteAddressBuffer c : register(u0);\n[numthreads(1, 1, 1)]\nvoid main() { c.InterlockedAdd(0, 1u); }";
            let Ok(dxil) = crate::gpu::recomp::dxc::compile(src, "main", "cs_6_0", &[]) else {
                return crate::gpu::recomp::runner::skip_test("no DXC");
            };
            let rs = pso::dispatch_chain_root_signature(&dev, &[]).unwrap();
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC { pRootSignature: std::mem::transmute_copy(&rs),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr().cast(), BytecodeLength: dxil.len() }, ..Default::default() };
            let first: ID3D12PipelineState = dev.CreateComputePipelineState(&desc).unwrap();
            let builder = Arc::new(PipelineBuilder { device: dev.clone(), create: never, signature: rs.clone(), samplers: Vec::new(),
                flags: D3D12_PIPELINE_STATE_FLAG_NONE, node: 0, record: 0, mode: ComputeBuild::DirectChain });
            let key = first.as_raw() as usize;
            CHAINS.lock().unwrap().insert(key, Arc::new(Chain { builder, tail: Vec::new(), words: 4, whole_code: Vec::new(),
                whole: WholeBuild::new(), indirect_noted: AtomicBool::new(false), whole_sent: AtomicBool::new(true) }));
            // buffers the CPU and the GPU see: the title's arguments, the slicer's commands, the
            // groups run
            let cpu_buffer = |width: u64| {
                let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_CUSTOM, CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                    MemoryPoolPreference: D3D12_MEMORY_POOL_L0, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: width, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
                    SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default() };
                let mut r: Option<ID3D12Resource> = None;
                dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r).unwrap();
                let r = r.unwrap();
                let mut p = std::ptr::null_mut();
                r.Map(0, None, Some(&mut p)).unwrap();
                (r, p as *mut u32)
            };
            let rounds = indirect_rounds();
            let command_bytes = pso::chain_tail_offset(rounds) + 12;
            let ((args, args_at), (sliced, sliced_at), (ran, ran_at)) = (cpu_buffer(256), cpu_buffer(command_bytes), cpu_buffer(256));
            let arg = D3D12_INDIRECT_ARGUMENT_DESC { Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, ..Default::default() };
            let mut sig: Option<ID3D12CommandSignature> = None;
            dev.CreateCommandSignature(&D3D12_COMMAND_SIGNATURE_DESC { ByteStride: 12, NumArgumentDescs: 1, pArgumentDescs: &arg, NodeMask: 0 }, None, &mut sig).unwrap();
            let sig = sig.unwrap();
            indirect_guard::note_signature(sig.as_raw() as usize, &[D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH.0]);
            let ty = D3D12_COMMAND_LIST_TYPE_COMPUTE;
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() }).unwrap();
            let transition = |r: &ID3D12Resource, before, after| D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE, Anonymous: D3D12_RESOURCE_BARRIER_0 { Transition: std::mem::ManuallyDrop::new(
                    D3D12_RESOURCE_TRANSITION_BARRIER { pResource: std::mem::transmute_copy(r), Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: before, StateAfter: after }) } };
            for (want, runs) in cases {
                for (i, w) in want.iter().enumerate() {
                    *args_at.add(i) = *w;
                }
                *ran_at = 0;
                let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).unwrap();
                let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc, None).unwrap();
                // (a list as XCL has a title's)
                super::super::adopt(list.as_raw(), Kind::CommandList);
                list_x::on_create(list.as_raw(), alloc.as_raw() as usize, 0, ty);
                let (raw, allocator) = (list.as_raw(), alloc.as_raw() as usize);
                super::super::super::alloc_pool::created_on(raw as usize, allocator, ty.0);
                let Some(checked) = indirect_guard::check(raw, key, sig.as_raw() as usize, 1, args.as_raw() as usize, 0, 0) else {
                    panic!("{want:x?}: checked");
                };
                let bind = |root: usize| {
                    assert_eq!(root, rs.as_raw() as usize);
                    list.SetComputeRootSignature(&rs);
                    list.SetComputeRootUnorderedAccessView(0, ran.GetGPUVirtualAddress());
                    Ok(())
                };
                let chained = bind::execute_indirect_chain(raw, &list, key, key, allocator, Some(&checked), args.as_raw() as usize, 0, 0, bind);
                assert_eq!(chained, Ok(Indirect::Ran), "{want:x?}");
                // what the slicer wrote, for the CPU
                let commands = RECORDINGS.lock().unwrap().get(&allocator).unwrap().last().unwrap()._indirect_commands.clone().unwrap();
                list.ResourceBarrier(&[transition(&commands.buffer, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                list.CopyBufferRegion(&sliced, 0, &commands.buffer, 0, command_bytes);
                list.ResourceBarrier(&[transition(&commands.buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                type Close = unsafe extern "system" fn(*mut c_void) -> HRESULT;
                let close: Close = std::mem::transmute(super::super::orig_fn(raw, 9));
                assert!(close(raw) >= 0, "{want:x?}: the recorded chain closes");
                let done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                queue.Signal(&done, 1).unwrap();
                crate::gpu::fence::wait(&done, 1, &dev, None, 10_000).unwrap();
                // each round's Dispatch arguments, then the whole form's
                let groups = |at: u64| (0..3).map(|i| u64::from(std::ptr::read_volatile(sliced_at.add(at as usize / 4 + i)))).product::<u64>();
                let total: u64 = (0..rounds).map(|r| groups(pso::chain_tail_offset(r) + pso::CHAIN_DISPATCH_AT)).sum::<u64>()
                    + groups(pso::chain_tail_offset(rounds));
                assert_eq!(total, runs, "{want:x?}: groups sliced");
                assert_eq!(u64::from(std::ptr::read_volatile(ran_at)), runs, "{want:x?}: groups the pieces ran");
                allocator_reset(allocator);
                list_reset(raw as usize);
                super::super::super::alloc_pool::forget_list(raw as usize);
            }
            forget(key);
        }
    }

    #[test]
    fn remap_compile_oom_retries_but_deterministic_failure_is_final() {
        let at = std::time::Instant::now();
        let oom = super::super::remap_fallback::compile_error_hr("DXC: E_OUTOFMEMORY (0x8007000E)");
        let whole: WholeBuild<u32> = WholeBuild::new();
        assert_eq!(whole.get_or_build(at, || Err(oom)), Err(crate::util::E_OUTOFMEMORY));
        assert_eq!(whole.get_or_build(at + WHOLE_RETRY, || Ok(7)), Ok(7));

        let compile = super::super::remap_fallback::compile_error_hr("dxc: invalid operation");
        let deterministic: WholeBuild<u32> = WholeBuild::new();
        assert_eq!(deterministic.get_or_build(at, || Err(compile)), Err(crate::util::E_INVALIDARG));
        assert_eq!(deterministic.get_or_build(at + WHOLE_RETRY, || Ok(8)), Err(crate::util::E_INVALIDARG));
    }

    #[test]
    fn whole_worker_runs_all_jobs_on_one_late_thread() {
        use std::collections::HashSet;
        use std::sync::{mpsc, Arc, Mutex};
        use std::thread::ThreadId;

        assert!(!super::super::super::pso_async::build_is_late());
        let seen = Arc::new(Mutex::new(Vec::<(ThreadId, Option<String>, bool)>::new()));
        let (done_tx, done_rx) = mpsc::channel();
        const N: usize = 16;
        for _ in 0..N {
            let seen = seen.clone();
            let done_tx = done_tx.clone();
            assert!(super::enqueue_whole(Box::new(move || {
                let id = std::thread::current().id();
                let name = std::thread::current().name().map(str::to_string);
                let late = super::super::super::pso_async::build_is_late();
                seen.lock().unwrap().push((id, name, late));
                let _ = done_tx.send(());
            })));
        }
        for _ in 0..N {
            done_rx.recv_timeout(std::time::Duration::from_secs(5)).expect("whole worker job finished");
        }
        let rows = seen.lock().unwrap();
        assert_eq!(rows.len(), N);
        let threads: HashSet<ThreadId> = rows.iter().map(|(id, _, _)| *id).collect();
        assert_eq!(threads.len(), 1, "expected all whole-PSO jobs to run on a single worker thread");
        assert!(rows.iter().all(|(_, name, late)| name.as_deref() == Some("xcl-pso-whole") && *late));
    }

    #[test]
    fn with_late_build_resets_after_return_and_panic() {
        use super::super::super::pso_async::{build_is_late, with_late_build};

        assert!(!build_is_late());
        let inside = with_late_build(build_is_late);
        assert!(inside);
        assert!(!build_is_late());

        let panicked = std::panic::catch_unwind(|| {
            with_late_build(|| {
                assert!(build_is_late());
                panic!("unwind check");
            });
        });
        assert!(panicked.is_err());
        assert!(!build_is_late());
    }

    #[test]
    fn whole_worker_survives_a_panicking_job_and_runs_queued_work() {
        use std::sync::{mpsc, Arc};
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::Duration;

        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let (done2_tx, done2_rx) = mpsc::channel();
        let (done3_tx, done3_rx) = mpsc::channel();

        // Simulate a pending flag cleared by a Drop guard if the first job panics.
        struct FlagGuard(Arc<AtomicBool>, bool);
        impl Drop for FlagGuard {
            fn drop(&mut self) {
                if !self.1 {
                    self.0.store(false, Ordering::Release);
                }
            }
        }
        let sent1 = Arc::new(AtomicBool::new(true));
        let guard1 = FlagGuard(sent1.clone(), false);

        assert!(super::enqueue_whole(Box::new(move || {
            let _g = guard1;
            let _ = entered_tx.send(std::thread::current().id());
            let _ = release_rx.recv();
            panic!("injected whole-PSO worker panic");
        })));
        let worker_tid = entered_rx.recv_timeout(Duration::from_secs(5)).expect("job 1 entered worker");

        // Queue job 2 while job 1 is still active on the worker, then let job 1 panic.
        assert!(super::enqueue_whole(Box::new(move || {
            let late = super::super::super::pso_async::build_is_late();
            let _ = done2_tx.send((std::thread::current().id(), late));
        })));
        let _ = release_tx.send(());

        let (tid2, late2) = done2_rx.recv_timeout(Duration::from_secs(5)).expect("job 2 ran after job 1 panicked");
        assert_eq!(tid2, worker_tid, "job 2 should run on the same surviving worker");
        assert!(late2, "late-build flag should still be active for job 2");
        assert!(!sent1.load(Ordering::Acquire), "panicking job's pending flag should be cleared on unwind");

        // A third job submitted after the panic is also accepted and executed.
        assert!(super::enqueue_whole(Box::new(move || {
            let _ = done3_tx.send(std::thread::current().id());
        })));
        let tid3 = done3_rx.recv_timeout(Duration::from_secs(5)).expect("job 3 ran after panic");
        assert_eq!(tid3, worker_tid);
    }
}
