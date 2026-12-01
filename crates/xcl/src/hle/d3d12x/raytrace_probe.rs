//! Opt-in evidence of recorded dispatches for translated Xbox ray-intersection shaders.
//! This observes CPU command recording without modifying shaders or their cache keys.

use crate::gpu::{rdna2, recomp::pso, xbox};
use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

#[derive(Default)]
struct Probe {
    classified: HashMap<u64, bool>,
    pipelines: HashMap<usize, u64>,
    reported: HashSet<u64>,
}

#[derive(Default)]
struct Registry {
    data: Mutex<Probe>,
    // Only a change in the set of native BVH pipelines invalidates render-thread lookups.
    generation: AtomicU64,
}

type CachedRecord = Cell<Option<(u64, usize, Option<u64>)>>;

fn probe() -> Option<&'static Registry> {
    static PROBE: OnceLock<Option<Registry>> = OnceLock::new();
    PROBE.get_or_init(|| (std::env::var("XCL_RT_TRACE").as_deref() == Ok("1"))
        .then(Registry::default)).as_ref()
}

pub(super) fn enabled() -> bool {
    probe().is_some()
}

fn compute_uses_ray_intersection(blob: &[u8]) -> bool {
    if let Some(shader) = pso::fspx(blob) {
        return contains_ray_intersection(shader.code);
    }
    let Some(shader) = xbox::parse(blob) else { return false };
    let Some(variant) = shader.fssm.iter().find(|f| f.stages.first().is_some_and(|s| s.hw == 6)) else { return false };
    let Some(program) = variant.programs.first() else { return false };
    let Some(end) = program.offset.checked_add(program.len) else { return false };
    variant.data.get(program.offset..end).is_some_and(contains_ray_intersection)
}

fn contains_ray_intersection(code: &[u8]) -> bool {
    let mut offset = 0;
    while let Ok(instruction) = rdna2::decode(&code[offset..], offset as u64) {
        if matches!(instruction.inst.name, "IMAGE_BVH_INTERSECT_RAY" | "IMAGE_BVH64_INTERSECT_RAY") {
            return true;
        }
        offset += instruction.len;
    }
    false
}

/// Register only successful native compute PSOs, including a split chain's head.
pub(super) fn note_compute(pipeline: usize, record: u64, blob: &[u8]) -> bool {
    let Some(registry) = probe() else { return false };
    let classified = registry.data.lock().unwrap().classified.get(&record).copied();
    // Decoding may be expensive. Keep it outside the lock shared by the rendering threads.
    let has_rays = classified.unwrap_or_else(|| compute_uses_ray_intersection(blob));
    let mut probe = registry.data.lock().unwrap();
    probe.classified.entry(record).or_insert(has_rays);
    registry.update(&mut probe, pipeline, has_rays.then_some(record));
    has_rays
}

pub(super) fn forget(pipeline: usize) {
    if let Some(registry) = probe() {
        registry.update(&mut registry.data.lock().unwrap(), pipeline, None);
    }
}

impl Registry {
    fn update(&self, probe: &mut Probe, pipeline: usize, record: Option<u64>) {
        let previous = match record {
            Some(record) => probe.pipelines.insert(pipeline, record),
            None => probe.pipelines.remove(&pipeline),
        };
        if previous != record {
            self.generation.fetch_add(1, Ordering::Release);
        }
    }

    fn lookup(&self, pipeline: usize, cache: &CachedRecord) -> Option<u64> {
        let generation = self.generation.load(Ordering::Acquire);
        if let Some((old, pso, record)) = cache.get() {
            if old == generation && pso == pipeline { return record; }
        }
        let record = self.data.lock().unwrap().pipelines.get(&pipeline).copied();
        cache.set(Some((generation, pipeline, record)));
        record
    }
}

/// Both the timestamp filter and the recording trace see the resolved native PSO.
/// Repeated dispatches on a thread, including misses, need no second lock.
pub(super) fn record_for(pipeline: usize) -> Option<u64> {
    thread_local! {
        static CACHE: [CachedRecord; 32] = const { [const { Cell::new(None) }; 32] };
    }
    let registry = probe()?;
    CACHE.with(|cache| registry.lookup(pipeline, &cache[super::sharded::part(pipeline, cache.len())]))
}

pub(super) fn recorded(pipeline: usize, command: &str) {
    let Some(record) = record_for(pipeline) else { return };
    if !probe().unwrap().data.lock().unwrap().reported.insert(record) { return; }
    let mode = if crate::gpu::recomp::force_bvh_miss() { " (forced misses)" } else { "" };
    crate::xlog_info!("D3D12.X: RT trace: recorded {command} for translated Xbox BVH compute shader {record:016x}{mode}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identifies_both_ray_intersection_opcodes() {
        let non_ray = rdna2::encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap();
        assert!(!contains_ray_intersection(&non_ray));
        assert!(!contains_ray_intersection(&[]));
        for name in ["IMAGE_BVH_INTERSECT_RAY", "IMAGE_BVH64_INTERSECT_RAY"] {
            let mut code = rdna2::encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 129)], None).unwrap();
            code.extend(rdna2::encode(name, "ENC_MIMG", &[("VDATA", 28), ("VADDR", 0), ("SRSRC", 3), ("DMASK", 15)], None).unwrap());
            assert!(contains_ray_intersection(&code), "{name}");
        }
    }

    #[test]
    fn cached_misses_and_hits_follow_native_pipeline_reuse() {
        let registry = Registry::default();
        let cache = Cell::new(None);
        assert_eq!(registry.lookup(2, &cache), None);
        for record in [Some(17), Some(38), None] {
            assert_eq!(cache.get().unwrap().1, 2);
            registry.update(&mut registry.data.lock().unwrap(), 2, record);
            assert_eq!(registry.lookup(2, &cache), record);
            assert_eq!(registry.lookup(2, &cache), record);
        }
        assert_eq!(registry.lookup(3, &cache), None);
    }
}
