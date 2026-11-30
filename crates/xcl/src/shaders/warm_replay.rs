//! A recipe can be left on disk only after a successful replay identified every
//! native blob it used. The render device still creates the live PSO on first use.
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::HashMap;
use std::os::windows::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Interrupted writes or a damaged index fall back to ordinary preparation.
pub(crate) fn read_receipt<T: serde::de::DeserializeOwned>(path: &Path) -> Option<T> {
    let bytes = std::fs::read(path).ok()?;
    let (checksum, payload) = bytes.split_at_checked(8)?;
    if checksum != crate::gpu::shader::fnv64(payload).to_le_bytes() { return None; }
    serde_json::from_slice(payload).ok()
}

pub(crate) fn write_receipt<T: Serialize>(path: &Path, receipt: &T) -> bool {
    let Some(bytes) = receipt_bytes(receipt) else { return false };
    crate::hle::d3d12x::real::driver_cache::write(path, &bytes)
}

pub(crate) fn receipt_bytes<T: Serialize>(receipt: &T) -> Option<Vec<u8>> {
    let mut bytes = vec![0; 8];
    if serde_json::to_writer(&mut bytes, receipt).is_err() { return None; }
    let checksum = crate::gpu::shader::fnv64(&bytes[8..]).to_le_bytes();
    bytes[..8].copy_from_slice(&checksum);
    Some(bytes)
}

pub(crate) type Stamp = [u64; 3];
pub(crate) type Inventory = HashMap<String, Stamp>;

fn stamp(m: &std::fs::Metadata) -> Option<Stamp> {
    (m.is_file() && m.len() != 0 && m.file_attributes() & 0x400 == 0).then(|| [m.len(), m.creation_time(), m.last_write_time()])
}

pub(crate) fn driver_files(dir: &Path) -> Option<Inventory> {
    let mut files = Inventory::new();
    for e in std::fs::read_dir(dir).ok()? {
        let e = e.ok()?;
        let m = e.metadata().ok()?;
        if m.file_attributes() & 0x400 != 0 { continue; }
        let Some(stamp) = stamp(&m) else { continue };
        if let Ok(name) = e.file_name().into_string() {
            if name.ends_with(".pso") { files.insert(name, stamp); }
        }
    }
    Some(files)
}
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
struct File { name: String, stamp: Stamp }
type Recipes = HashMap<u64, Vec<File>>;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Pass { OrdinaryGraphics, TwoPassGraphics, TwoPassCompute }

#[derive(PartialEq, Eq)]
pub(super) struct CapturedFile { pass: Pass, file: File }

thread_local! { static CAPTURE: RefCell<Option<Vec<CapturedFile>>> = const { RefCell::new(None) }; }

pub(super) fn capture(f: impl FnOnce() -> bool) -> (bool, Vec<CapturedFile>) {
    CAPTURE.with(|slot| { *slot.borrow_mut() = Some(Vec::new()); });
    let success = f();
    let files = CAPTURE.with(|slot| slot.take().unwrap_or_default());
    (success, files)
}

/// Record only bytes accepted by the native driver that still occupy this cache file.
pub(crate) fn accepted(pass: Pass, path: Option<&Path>, bytes: &[u8]) {
    CAPTURE.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(files) = slot.as_mut() else { return };
        let verified = || {
            let path = path?;
            let before = stamp(&path.metadata().ok()?)?;
            if before[0] != bytes.len() as u64 || std::fs::read(path).ok()?.as_slice() != bytes { return None; }
            if stamp(&path.metadata().ok()?)? != before { return None; }
            Some(CapturedFile { pass, file: File { name: path.file_name()?.to_str()?.to_owned(), stamp: before } })
        };
        if let Some(file) = verified().filter(|file| !files.contains(file)) { files.push(file); }
    });
}

pub(super) struct Index {
    path: PathBuf,
    entries: Recipes,
    pending: Mutex<Pending>,
}

#[derive(Default)]
struct Pending {
    recipes: Recipes,
    additions: usize,
}

const CHECKPOINT_RECIPES: usize = 16;

impl Index {
    pub(super) fn open(dir: &Path, known: &Inventory, native: u64, windows: u32) -> Self {
        // Exact recipe hashes identify entries. The worker batch may change on each launch.
        // V3 could admit a legacy geometry recipe with just its graphics pass.
        let path = dir.join(format!("warm-recipes-v4-{native:016x}-{windows:02x}.bin"));
        let mut entries: Recipes = read_receipt(&path).unwrap_or_default();
        entries.retain(|_, files| !files.is_empty() && files.iter().all(|f| known.get(&f.name) == Some(&f.stamp)));
        Self { path, entries, pending: Default::default() }
    }
    pub(super) fn can_defer(&self, hash: u64) -> bool { self.entries.contains_key(&hash) }
    pub(super) fn add(&self, hash: u64, files: Vec<CapturedFile>, mesh: bool) {
        let complete = match files.as_slice() {
            [file] => !mesh && file.pass == Pass::OrdinaryGraphics,
            [first, second] => first.file.name != second.file.name && matches!((first.pass, second.pass),
                (Pass::TwoPassGraphics, Pass::TwoPassCompute) | (Pass::TwoPassCompute, Pass::TwoPassGraphics)),
            _ => false,
        };
        if !complete { return; }
        let mut pending = self.pending.lock().unwrap();
        pending.recipes.insert(hash, files.into_iter().map(|file| file.file).collect());
        pending.additions += 1;
        // Optional preparation workers can be stopped before their final flush.
        if pending.additions % CHECKPOINT_RECIPES == 1 { checkpoint(&self.path, &mut pending.recipes); }
    }
    pub(super) fn save(self) {
        checkpoint(&self.path, &mut self.pending.into_inner().unwrap().recipes);
    }
}

fn checkpoint(path: &Path, new: &mut Recipes) {
    if new.is_empty() { return; }
    match save_recipes(path, new) {
        Ok(()) => new.clear(),
        Err(error) => crate::xlog_warn!("PSO preparation: could not save the verified recipe index: {error}"),
    }
}

fn save_recipes(path: &Path, new: &Recipes) -> std::io::Result<()> {
    std::fs::create_dir_all(path.parent().unwrap())?;
    // Writers atomically replace the index, so hold a separate lock across the read and write.
    let lock = std::fs::OpenOptions::new().create(true).truncate(false).read(true).write(true)
        .open(path.with_extension("lock"))?;
    lock.lock()?;
    let mut entries: Recipes = read_receipt(path).unwrap_or_default();
    entries.extend(new.iter().map(|(&hash, files)| (hash, files.clone())));
    if !write_receipt(path, &entries) {
        return Err(std::io::Error::other("could not replace the recipe index"));
    }
    Ok(())
}

pub(super) fn native_key(dev: &windows::Win32::Graphics::Direct3D12::ID3D12Device) -> Option<u64> {
    let gpu = crate::hle::d3d12x::real::preparation_driver_identity(dev)?;
    let translation = crate::gpu::recomp::pso::translation_cache_identity();
    if translation == 0 || !crate::hle::d3d12x::real::driver_cache::enabled() { return None; }
    let cache = std::path::absolute(crate::gpu::recomp::dxc::cache_dir()).ok()?;
    Some(super::warm_blobs::digest(&(env!("XCL_NATIVE_PREPARATION_ID"), gpu, translation, cache, super::warm_settings_key())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hle::d3d12x::real::driver_cache;

    #[test]
    fn verified_mesh_needs_both_unchanged_driver_files() {
        let dir = std::env::temp_dir().join(format!("xcl-warm-mesh-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let graphics = dir.join(driver_cache::graphics_name(0x1234, 0x1000));
        let compute = dir.join(driver_cache::name_for_root_node(b"dxil", 0, false, &[], 0));
        std::fs::write(&graphics, b"graphics").unwrap();
        std::fs::write(&compute, b"compute").unwrap();
        let open = || Index::open(&dir, &driver_files(&dir).unwrap(), 1, 4);
        let capture_passes = |compute_bytes: &[u8]| capture(|| {
            accepted(Pass::TwoPassGraphics, Some(&graphics), b"graphics");
            accepted(Pass::TwoPassCompute, Some(&compute), compute_bytes);
            true
        }).1;
        let book = open();
        book.add(1, capture_passes(b"wrong"), true);
        book.add(3, capture_passes(b"wrong"), false);
        book.add(2, capture_passes(b"compute"), true);
        assert!(open().can_defer(2), "the first checkpoint survives an interrupted worker");
        book.add(4, capture_passes(b"compute"), false);
        book.save();
        assert!(!open().can_defer(1));
        assert!(!open().can_defer(3));
        assert!(open().can_defer(2));
        assert!(open().can_defer(4));
        std::fs::remove_file(&compute).unwrap();
        assert!(!open().can_defer(2));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn separate_worker_batches_preserve_each_others_verified_recipes() {
        let dir = std::env::temp_dir().join(format!("xcl-warm-graphics-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("gfx-test.pso");
        std::fs::write(&path, b"graphics").unwrap();
        let known = driver_files(&dir).unwrap();
        let first = Index::open(&dir, &known, 2, 4);
        let second = Index::open(&dir, &known, 2, 4);
        let verified = || capture(|| {
            accepted(Pass::OrdinaryGraphics, Some(&path), b"graphics");
            true
        }).1;
        first.add(10, verified(), false);
        second.add(20, verified(), false);
        std::thread::scope(|s| {
            s.spawn(move || first.save());
            s.spawn(move || second.save());
        });
        let replay = Index::open(&dir, &known, 2, 4);
        assert!(replay.can_defer(10));
        assert!(replay.can_defer(20));
        assert!(!replay.can_defer(30));
        assert!(!Index::open(&dir, &known, 2, 8).can_defer(10));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn verified_mesh_accepts_driver_cache_gfx_and_compute_names() {
        let dir = std::env::temp_dir().join(format!("xcl-warm-mesh-real-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let graphics = dir.join("gfx-9b08d56cb6957a44-7984.pso");
        let compute = dir.join("56be0fb0629df03a-440f8-0-0b5a42b25d50e0ab-1.pso");
        std::fs::write(&graphics, b"graphics").unwrap();
        std::fs::write(&compute, b"compute").unwrap();
        let open = || Index::open(&dir, &driver_files(&dir).unwrap(), 1, 4);
        let (_, files) = capture(|| {
            accepted(Pass::TwoPassGraphics, Some(&graphics), b"graphics");
            accepted(Pass::TwoPassCompute, Some(&compute), b"compute");
            true
        });
        let book = open();
        book.add(7, files, true);
        book.save();
        assert!(open().can_defer(7));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
