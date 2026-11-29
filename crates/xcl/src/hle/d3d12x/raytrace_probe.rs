//! Opt-in evidence of recorded dispatches for translated Xbox ray-intersection shaders.
//! This observes CPU command recording without modifying shaders or their cache keys.

use crate::gpu::{rdna2, recomp::pso, xbox};
use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, OnceLock};

#[derive(Default)]
struct Probe {
    classified: HashMap<u64, bool>,
    pipelines: HashMap<usize, u64>,
    reported: HashSet<u64>,
}

fn probe() -> Option<&'static Mutex<Probe>> {
    static PROBE: OnceLock<Option<Mutex<Probe>>> = OnceLock::new();
    PROBE.get_or_init(|| (std::env::var("XCL_RT_TRACE").as_deref() == Ok("1"))
        .then(Mutex::default)).as_ref()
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
pub(super) fn note_compute(pipeline: usize, record: u64, blob: &[u8]) {
    let Some(probe) = probe() else { return };
    let classified = probe.lock().unwrap().classified.get(&record).copied();
    // Decoding may be expensive. Keep it outside the lock shared by the rendering threads.
    let has_rays = classified.unwrap_or_else(|| compute_uses_ray_intersection(blob));
    let mut probe = probe.lock().unwrap();
    probe.classified.entry(record).or_insert(has_rays);
    if has_rays {
        probe.pipelines.insert(pipeline, record);
    }
}

pub(super) fn forget(pipeline: usize) {
    if let Some(probe) = probe() {
        probe.lock().unwrap().pipelines.remove(&pipeline);
    }
}

pub(super) fn recorded(pipeline: usize, command: &str) {
    let Some(probe) = probe() else { return };
    let record = {
        let mut probe = probe.lock().unwrap();
        let Some(&record) = probe.pipelines.get(&pipeline) else { return };
        if !probe.reported.insert(record) { return; }
        record
    };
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
}
