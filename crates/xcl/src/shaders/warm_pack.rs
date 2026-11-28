//! Skip re-emitting graphics stages when their successful pack pass still has all its DXIL.
use super::{warm_blobs::digest, warm_replay::{read_receipt, write_receipt}};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::os::windows::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

type Stamp = [u64; 3];

#[derive(Default, Serialize, Deserialize)]
struct Receipt {
    indices: BTreeSet<usize>,
    outputs: BTreeMap<PathBuf, Stamp>,
}

fn stamp(cache: &Path, relative: &Path) -> Option<Stamp> {
    use std::path::Component;
    if !relative.components().all(|part| matches!(part, Component::Normal(_))) {
        return None;
    }
    let m = std::fs::symlink_metadata(cache.join(relative)).ok()?;
    (m.is_file() && m.file_attributes() & 0x400 == 0).then(|| [m.len(), m.creation_time(), m.last_write_time()])
}

impl Receipt {
    fn valid(&self, count: usize, cache: &Path) -> bool {
        !self.indices.is_empty() && !self.outputs.is_empty() && self.indices.last().is_some_and(|i| *i < count)
            && self.outputs.iter().all(|(path, expected)| stamp(cache, path) == Some(*expected))
    }
}

pub(super) struct Stages {
    cache: PathBuf,
    path: PathBuf,
    prior: Option<Receipt>,
    fresh: Mutex<Vec<(usize, Vec<(PathBuf, u64)>)>>,
}

impl Stages {
    pub(super) fn open(native: u64, data: &[u8], count: usize, windows: u32, split: bool, graphics_split: bool) -> Option<Self> {
        let cache = crate::gpu::recomp::dxc::cache_dir();
        let key = digest(&(native, digest(&data), count, windows, split, graphics_split));
        let path = cache.join(format!("pack-stages-v2-{key:016x}.bin"));
        let prior = read_receipt::<Receipt>(&path).filter(|r| r.valid(count, &cache));
        if let Some(r) = &prior {
            crate::xlog_info!("Shader preparation: reusing verified DXIL for {} graphics records in the pack", r.indices.len());
        }
        Some(Self { cache, path, prior, fresh: Mutex::default() })
    }

    pub(super) fn covered(&self, i: usize) -> bool {
        self.prior.as_ref().is_some_and(|r| r.indices.contains(&i))
    }

    pub(super) fn record(&self, index: usize, outputs: Vec<(PathBuf, u64)>) {
        if !outputs.is_empty() { self.fresh.lock().unwrap().push((index, outputs)); }
    }

    pub(super) fn save(self) {
        let newly = self.fresh.into_inner().unwrap();
        if newly.is_empty() { return; }
        let mut receipt = self.prior.unwrap_or_default();
        if receipt.outputs.iter().any(|(path, expected)| stamp(&self.cache, path) != Some(*expected)) { return; }
        for (index, stages) in newly {
            let verified: Option<Vec<_>> = stages.into_iter().map(|(path, len)| {
                let actual = stamp(&self.cache, &path).filter(|s| len != 0 && s[0] == len)?;
                Some((path, actual))
            }).collect();
            if let Some(outputs) = verified {
                receipt.outputs.extend(outputs);
                receipt.indices.insert(index);
            }
        }
        if !receipt.indices.is_empty() { write_receipt(&self.path, &receipt); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graphics_pack_proof_requires_every_output_and_valid_indices() {
        let cache = std::env::temp_dir().join(format!("xcl-pack-stages-{}", std::process::id()));
        std::fs::create_dir_all(&cache).unwrap();
        let raw = PathBuf::from("stage.dxil");
        let translated = PathBuf::from("translated.bin");
        std::fs::write(cache.join(&raw), [0x11; 30]).unwrap();
        std::fs::write(cache.join(&translated), [0x22; 60]).unwrap();
        let receipt = Receipt { indices: BTreeSet::from([0, 3]), outputs: [&raw, &translated].into_iter()
            .map(|p| (p.clone(), stamp(&cache, p).unwrap())).collect() };
        assert!(receipt.valid(4, &cache));
        assert!(!receipt.valid(3, &cache));
        std::fs::write(cache.join(&translated), [0x33; 61]).unwrap();
        assert!(!receipt.valid(4, &cache));
        std::fs::remove_file(cache.join(&translated)).unwrap();
        assert!(!receipt.valid(4, &cache));
        std::fs::remove_file(cache.join(&raw)).unwrap();
        std::fs::remove_dir(cache).unwrap();
    }
}
