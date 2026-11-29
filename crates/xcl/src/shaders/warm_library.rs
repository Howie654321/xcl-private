//! A completed corpus's semantic receipt and validated native pipeline-library bytes.

use super::{pipeline_library::NativeLibrary, pso_corpus::Corpus};
#[cfg(test)]
use super::Pipelines;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use windows::Win32::Graphics::Direct3D12::ID3D12Device;

const VERSION: u32 = 2;
const RECEIPT: &str = "pipeline-libraries-v2.json";
const LEGACY_RECEIPT: &str = "pipeline-libraries-v1.json";
const GRAPHICS: &str = "graphics.plib";
const COMPUTE: &str = "compute.plib";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Compatibility {
    layout: u64,
    translation: u64,
    settings: u64,
    windows: u32,
    driver: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Receipt {
    version: u32,
    corpus: [u8; 32],
    graphics: Option<Component>,
    compute: Option<Component>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Component {
    compatibility: Compatibility,
    bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct LegacySemantic {
    version: u32,
    corpus: [u8; 32],
    layout: u64,
    translation: u64,
    settings: u64,
    windows: u32,
    driver: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct LegacyReceipt {
    semantic: LegacySemantic,
    graphics_bytes: Option<u64>,
    compute_bytes: Option<u64>,
}

#[allow(dead_code)] // Consumed by the stacked lazy runtime integration.
pub(crate) struct Ready {
    pub(crate) graphics: Option<Arc<[u8]>>,
    pub(crate) compute: Option<Arc<[u8]>>,
    pub(crate) driver: u64,
    pub(crate) migration: Option<(PathBuf, Vec<u8>)>,
}

static READY: Mutex<Option<Ready>> = Mutex::new(None);

#[allow(dead_code)] // Consumed by the stacked lazy runtime integration.
pub(crate) fn take_ready() -> Option<Ready> { READY.lock().unwrap().take() }

fn compatibility(windows: u32, driver: u64) -> Compatibility {
    Compatibility {
        layout: u64::from_str_radix(env!("XCL_PIPELINE_LAYOUT_ID"), 16).expect("pipeline layout id"),
        translation: crate::gpu::recomp::pso::translation_cache_identity(),
        settings: super::warm_settings_key(),
        windows,
        driver,
    }
}

fn expected(corpus: &Corpus, device: &ID3D12Device) -> Option<([u8; 32], Compatibility)> {
    Some((
        corpus.identity()?,
        compatibility(corpus.windows(), crate::hle::d3d12x::real::preparation_driver_identity(device)?),
    ))
}

fn expected_for_adapter(corpus: &Corpus, adapter: &str) -> Option<([u8; 32], Compatibility)> {
    Some((
        corpus.identity()?,
        compatibility(corpus.windows(), crate::hle::d3d12x::real::preparation_driver_identity_for_adapter(adapter)?),
    ))
}

fn paths(dir: &Path) -> (PathBuf, PathBuf, PathBuf) {
    (dir.join(GRAPHICS), dir.join(COMPUTE), dir.join(RECEIPT))
}

fn read(dir: &Path) -> Option<(Receipt, bool)> {
    let (_, _, path) = paths(dir);
    if path.exists() {
        return super::warm_replay::read_receipt::<Receipt>(&path)
            .filter(|r| r.version == VERSION).map(|receipt| (receipt, false));
    }
    let old = super::warm_replay::read_receipt::<LegacyReceipt>(&dir.join(LEGACY_RECEIPT))?;
    if old.semantic.version != 1 { return None }
    let compatibility = Compatibility {
        layout: old.semantic.layout,
        translation: old.semantic.translation,
        settings: old.semantic.settings,
        windows: old.semantic.windows,
        driver: old.semantic.driver,
    };
    Some((Receipt {
        version: VERSION,
        corpus: old.semantic.corpus,
        graphics: old.graphics_bytes.map(|bytes| Component { compatibility: compatibility.clone(), bytes }),
        compute: old.compute_bytes.map(|bytes| Component { compatibility, bytes }),
    }, true))
}

fn semantic_changes(saved: &Compatibility, current: &Compatibility) -> Vec<String> {
    let mut changed = Vec::new();
    if saved.layout != current.layout { changed.push(format!("layout {:016x}->{:016x}", saved.layout, current.layout)); }
    if saved.translation != current.translation { changed.push(format!("translation {:016x}->{:016x}", saved.translation, current.translation)); }
    if saved.settings != current.settings { changed.push(format!("settings {:016x}->{:016x}", saved.settings, current.settings)); }
    if saved.windows != current.windows { changed.push(format!("windows {}->{}", saved.windows, current.windows)); }
    if saved.driver != current.driver { changed.push(format!("driver {:016x}->{:016x}", saved.driver, current.driver)); }
    changed
}

fn compatible_identity_migration(saved: &Compatibility, expected: &Compatibility) -> bool {
    let mut migrated = saved.clone();
    if saved.settings == super::legacy_warm_settings_key() { migrated.settings = expected.settings; }
    if saved.translation == crate::gpu::recomp::pso::legacy_translation_cache_identity() {
        migrated.translation = expected.translation;
    }
    if saved.layout == u64::from_str_radix(env!("XCL_LEGACY_PIPELINE_LAYOUT_ID"), 16).expect("legacy pipeline layout id") {
        migrated.layout = expected.layout;
    }
    migrated == *expected
}

fn identity_migration(name: &str, saved: &Compatibility, expected: &Compatibility, strict: bool) -> Result<bool, String> {
    if saved == expected { return Ok(false) }
    let reason = || format!("{name} identity changed ({})", semantic_changes(saved, expected).join(", "));
    if strict { return Err(reason()) }
    if compatible_identity_migration(saved, expected) { return Ok(true) }
    Err(reason())
}

pub(crate) fn status(corpus: &Corpus, adapter: &str) -> Result<Vec<String>, String> {
    let (current_corpus, current) = expected_for_adapter(corpus, adapter).ok_or("corpus or driver has no semantic identity")?;
    let (graphics, compute, _) = paths(corpus.directory());
    let (receipt, legacy) = read(corpus.directory()).ok_or("receipt missing or corrupt")?;
    let component = |name: &str, saved: &Option<Component>| match saved {
        None => format!("{name}: absent"),
        Some(saved) => {
            let changes = semantic_changes(&saved.compatibility, &current);
            let state = if changes.is_empty() { "compatible".to_owned() }
                else if compatible_identity_migration(&saved.compatibility, &current) { format!("compatible after validated migration ({})", changes.join(", ")) }
                else { changes.join(", ") };
            format!("{name}: {state}")
        }
    };
    let file = |path: &Path, expected: Option<u64>| match (std::fs::metadata(path), expected) {
        (Ok(meta), Some(n)) if meta.len() == n => format!("{} bytes, present", meta.len()),
        (Ok(meta), Some(n)) => format!("{} bytes, expected {n}", meta.len()),
        (Ok(meta), None) => format!("{} bytes, not named by receipt", meta.len()),
        (Err(_), Some(n)) => format!("missing, expected {n} bytes"),
        (Err(_), None) => "not required".to_owned(),
    };
    let corpus_match = receipt.corpus == current_corpus;
    let counts = corpus.counts();
    let components_match = (counts.0 != 0) == receipt.graphics.is_some() && (counts.1 != 0) == receipt.compute.is_some();
    let exact = corpus_match && components_match
        && receipt.graphics.as_ref().is_none_or(|c| c.compatibility == current)
        && receipt.compute.as_ref().is_none_or(|c| c.compatibility == current);
    let migratable = corpus_match && components_match
        && receipt.graphics.as_ref().is_none_or(|c| compatible_identity_migration(&c.compatibility, &current))
        && receipt.compute.as_ref().is_none_or(|c| compatible_identity_migration(&c.compatibility, &current));
    Ok(vec![
        format!("pipeline cache: {}{}", if exact { "compatible" } else if migratable { "compatible after runtime validation (cache-only rejects identity changes)" } else { "incompatible" }, if legacy { " (v1 receipt)" } else { "" }),
        format!("corpus: {}", if corpus_match { "compatible" } else { "changed" }),
        component("graphics identity", &receipt.graphics),
        component("compute identity", &receipt.compute),
        format!("graphics library: {}", file(&graphics, receipt.graphics.as_ref().map(|c| c.bytes))),
        format!("compute library: {}", file(&compute, receipt.compute.as_ref().map(|c| c.bytes))),
    ])
}

fn pending(path: &Path) -> PathBuf { path.with_extension("plib.pending") }

fn validate(path: &Path, expected: u64) -> Option<Arc<[u8]>> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() as u64 != expected { return None }
    Some(bytes.into())
}

fn validate_set(dir: &Path, receipt: &Receipt, driver: u64) -> Option<Ready> {
    let (graphics, compute, _) = paths(dir);
    Some(Ready {
        graphics: match &receipt.graphics { Some(c) => Some(validate(&graphics, c.bytes)?), None => None },
        compute: match &receipt.compute { Some(c) => Some(validate(&compute, c.bytes)?), None => None },
        driver,
        migration: None,
    })
}

pub(crate) fn reuse(corpus: &Corpus, adapter: &str, strict_identity: bool) -> bool {
    match reuse_inner(corpus, adapter, strict_identity) {
        Ok(ready) => {
            *READY.lock().unwrap() = Some(ready);
            true
        }
        Err(reason) => {
            crate::xlog_info!("Pipeline preparation: native library fast path unavailable ({reason})");
            false
        }
    }
}

fn reuse_inner(corpus: &Corpus, adapter: &str, strict_identity: bool) -> Result<Ready, String> {
    let (expected_corpus, expected) = expected_for_adapter(corpus, adapter).ok_or("corpus or driver has no semantic identity")?;
    let (_, _, path) = paths(corpus.directory());
    let (mut receipt, legacy) = read(corpus.directory()).ok_or("receipt missing or corrupt")?;
    if receipt.corpus != expected_corpus { return Err("receipt semantic identity changed (corpus)".into()) }
    let counts = corpus.counts();
    if (counts.0 != 0) != receipt.graphics.is_some() || (counts.1 != 0) != receipt.compute.is_some() {
        return Err("receipt component set differs from the corpus".into());
    }
    let migrate_graphics = receipt.graphics.as_ref().map(|c| identity_migration("graphics", &c.compatibility, &expected, strict_identity)).transpose()?.unwrap_or(false);
    let migrate_compute = receipt.compute.as_ref().map(|c| identity_migration("compute", &c.compatibility, &expected, strict_identity)).transpose()?.unwrap_or(false);
    if migrate_graphics { receipt.graphics.as_mut().unwrap().compatibility = expected.clone(); }
    if migrate_compute { receipt.compute.as_mut().unwrap().compatibility = expected.clone(); }
    let mut ready = validate_set(corpus.directory(), &receipt, expected.driver)
        .ok_or("serialized library missing or wrong size")?;
    if legacy || migrate_graphics || migrate_compute {
        let encoded = super::warm_replay::receipt_bytes(&receipt).ok_or("encoding migrated pipeline library receipt")?;
        ready.migration = Some((path, encoded));
    }
    Ok(ready)
}

pub(crate) fn publish(corpus: &Corpus, device: &ID3D12Device) -> Result<(), String> {
    let Some((corpus_identity, compatibility)) = expected(corpus, device) else { return Ok(()) };
    let driver = compatibility.driver;
    if !NativeLibrary::supported(device) { return Ok(()) }
    let (graphics, compute, receipt_path) = paths(corpus.directory());
    let counts = corpus.counts();
    let graphics_pending = pending(&graphics);
    let compute_pending = pending(&compute);
    let graphics_ready: Option<Arc<[u8]>> = (counts.0 != 0).then(|| std::fs::read(&graphics_pending)).transpose()
        .map_err(|e| format!("Reading prepared graphics library: {e}"))?.map(Into::into);
    let compute_ready: Option<Arc<[u8]>> = (counts.1 != 0).then(|| std::fs::read(&compute_pending)).transpose()
        .map_err(|e| format!("Reading prepared compute library: {e}"))?.map(Into::into);
    let open = |bytes: &Arc<[u8]>| NativeLibrary::open_shared(device, bytes.clone());
    graphics_ready.as_ref().map(open).transpose()
        .map_err(|e| format!("Validating prepared graphics library: {e}"))?;
    compute_ready.as_ref().map(open).transpose()
        .map_err(|e| format!("Validating prepared compute library: {e}"))?;
    if let Some(bytes) = &graphics_ready {
        super::pipeline_library::write_atomic(&graphics, bytes).map_err(|e| e.to_string())?;
    }
    if let Some(bytes) = &compute_ready {
        super::pipeline_library::write_atomic(&compute, bytes).map_err(|e| e.to_string())?;
    }
    let receipt = Receipt {
        version: VERSION,
        corpus: corpus_identity,
        graphics: graphics_ready.as_ref().map(|b| Component { compatibility: compatibility.clone(), bytes: b.len() as u64 }),
        compute: compute_ready.as_ref().map(|b| Component { compatibility, bytes: b.len() as u64 }),
    };
    let encoded = super::warm_replay::receipt_bytes(&receipt).ok_or("Encoding pipeline library receipt")?;
    super::pipeline_library::write_atomic(&receipt_path, &encoded).map_err(|e| e.to_string())?;
    if graphics_ready.is_some() { let _ = std::fs::remove_file(graphics_pending); }
    if compute_ready.is_some() { let _ = std::fs::remove_file(compute_pending); }
    *READY.lock().unwrap() = Some(Ready {
        graphics: graphics_ready,
        compute: compute_ready,
        driver,
        migration: None,
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::recomp;
    use std::mem::ManuallyDrop;
    use windows::Win32::Graphics::Direct3D12::*;

    #[test]
    fn semantic_inputs_each_invalidate_the_receipt() {
        let base = compatibility(4, 7);
        let mut changed = base.clone(); changed.layout ^= 1; assert_ne!(base, changed);
        let mut changed = base.clone(); changed.translation ^= 1; assert_ne!(base, changed);
        let mut changed = base.clone(); changed.settings ^= 1; assert_ne!(base, changed);
        let mut changed = base.clone(); changed.windows ^= 1; assert_ne!(base, changed);
        let mut changed = base.clone(); changed.driver ^= 1; assert_ne!(base, changed);
    }

    #[test]
    fn status_names_each_changed_identity() {
        let base = compatibility(4, 7);
        let mut changed = base.clone();
        changed.layout ^= 1;
        changed.translation ^= 1;
        changed.settings ^= 1;
        changed.windows ^= 1;
        changed.driver ^= 1;
        let names = semantic_changes(&base, &changed).join(", ");
        for name in ["layout", "translation", "settings", "windows", "driver"] { assert!(names.contains(name)); }
    }

    #[test]
    fn known_identity_changes_migrate_only_outside_strict_mode() {
        let expected = compatibility(4, 7);
        let mut saved = expected.clone();
        saved.layout = u64::from_str_radix(env!("XCL_LEGACY_PIPELINE_LAYOUT_ID"), 16).unwrap();
        saved.translation = crate::gpu::recomp::pso::legacy_translation_cache_identity();
        saved.settings = super::super::legacy_warm_settings_key();
        assert!(compatible_identity_migration(&saved, &expected));
        assert_eq!(identity_migration("graphics", &saved, &expected, false), Ok(true));
        assert!(identity_migration("graphics", &saved, &expected, true).is_err());
    }

    #[test]
    fn unrelated_identity_changes_never_migrate() {
        let expected = compatibility(4, 7);
        let mut saved = expected.clone();
        saved.driver ^= 1;
        assert!(!compatible_identity_migration(&saved, &expected));
        assert!(identity_migration("graphics", &saved, &expected, false).is_err());
    }

    #[test]
    fn a_v1_receipt_becomes_independent_v2_components() {
        let dir = std::env::temp_dir().join(format!("xcl-library-v1-receipt-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let old = LegacyReceipt {
            semantic: LegacySemantic { version: 1, corpus: [3; 32], layout: 4, translation: 5, settings: 6, windows: 7, driver: 8 },
            graphics_bytes: Some(9),
            compute_bytes: Some(10),
        };
        std::fs::write(dir.join(LEGACY_RECEIPT), super::super::warm_replay::receipt_bytes(&old).unwrap()).unwrap();
        let (new, legacy) = read(&dir).unwrap();
        assert!(legacy);
        assert_eq!(new.version, VERSION);
        assert_eq!(new.corpus, [3; 32]);
        assert_eq!(new.graphics.unwrap().bytes, 9);
        assert_eq!(new.compute.unwrap().bytes, 10);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn corrupt_and_truncated_receipts_do_not_parse() {
        let dir = std::env::temp_dir().join(format!("xcl-library-receipt-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join(RECEIPT);
        std::fs::write(&path, b"{").unwrap();
        assert!(super::super::warm_replay::read_receipt::<Receipt>(&path).is_none());
        std::fs::write(&path, b"not json").unwrap();
        assert!(super::super::warm_replay::read_receipt::<Receipt>(&path).is_none());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn corrupt_v2_receipt_does_not_fall_back_to_v1() {
        let dir = std::env::temp_dir().join(format!("xcl-library-no-v1-fallback-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let old = LegacyReceipt {
            semantic: LegacySemantic { version: 1, corpus: [3; 32], layout: 4, translation: 5, settings: 6, windows: 7, driver: 8 },
            graphics_bytes: Some(9),
            compute_bytes: Some(10),
        };
        std::fs::write(dir.join(LEGACY_RECEIPT), super::super::warm_replay::receipt_bytes(&old).unwrap()).unwrap();
        std::fs::write(dir.join(RECEIPT), b"{").unwrap();
        assert!(read(&dir).is_none());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn adapter_identity_matches_the_device_identity() {
        let pipelines = match Pipelines::new() {
            Ok(pipelines) => pipelines,
            Err(reason) => { recomp::runner::skip_test(&reason); return; }
        };
        let from_device = crate::hle::d3d12x::real::preparation_driver_identity(&pipelines.dev);
        let from_adapter = crate::hle::d3d12x::real::preparation_driver_identity_for_adapter("auto");
        assert!(from_device.is_some());
        assert_eq!(from_device, from_adapter);
    }

    #[test]
    fn incomplete_preparation_never_publishes_a_receipt() {
        let pipelines = match Pipelines::new() {
            Ok(pipelines) => pipelines,
            Err(reason) => { recomp::runner::skip_test(&reason); return; }
        };
        if !NativeLibrary::supported(&pipelines.dev) {
            recomp::runner::skip_test("adapter does not support pipeline libraries");
            return;
        }
        let root = std::env::temp_dir().join(format!("xcl-incomplete-library-{}", std::process::id()));
        struct Cleanup(PathBuf);
        impl Drop for Cleanup { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }
        let _cleanup = Cleanup(root.clone());
        let dir = root.join(".xcl/pso-corpus");
        std::fs::create_dir_all(dir.join("compute")).unwrap();
        std::fs::write(dir.join("complete"), "0 1\n").unwrap();
        std::fs::write(dir.join("windows"), "1\n").unwrap();
        std::fs::write(dir.join("identity"), "01".repeat(32)).unwrap();
        std::fs::write(dir.join("compute/0000000000000001.dxbc"), b"fixture").unwrap();
        let corpus = super::super::pso_corpus::discover(&root).unwrap().unwrap();
        assert!(publish(&corpus, &pipelines.dev).is_err());
        assert!(!dir.join(RECEIPT).exists());
    }

    #[test]
    fn cold_publish_makes_an_unchanged_corpus_reusable() {
        if let Err(reason) = recomp::dxc::location() {
            recomp::runner::skip_test(&format!("no DXC: {reason}"));
            return;
        }
        let pipelines = match Pipelines::new() {
            Ok(pipelines) => pipelines,
            Err(reason) => { recomp::runner::skip_test(&reason); return; }
        };
        if !NativeLibrary::supported(&pipelines.dev) {
            recomp::runner::skip_test("adapter does not support pipeline libraries");
            return;
        }
        let root = std::env::temp_dir().join(format!("xcl-warm-library-{}", std::process::id()));
        struct Cleanup(PathBuf);
        impl Drop for Cleanup { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }
        let _cleanup = Cleanup(root.clone());
        let dir = root.join(".xcl/pso-corpus");
        std::fs::create_dir_all(dir.join("compute")).unwrap();
        std::fs::write(dir.join("complete"), "0 1\n").unwrap();
        std::fs::write(dir.join("windows"), "1\n").unwrap();
        std::fs::write(dir.join("identity"), "01".repeat(32)).unwrap();
        std::fs::write(dir.join("compute/0000000000000001.dxbc"), b"fixture").unwrap();
        let corpus = super::super::pso_corpus::discover(&root).unwrap().unwrap();

        let source = "#define RS \"UAV(u0)\"\nRWByteAddressBuffer b:register(u0);\n[RootSignature(RS)][numthreads(1,1,1)] void main(){b.Store(0,1);}";
        let dxil = recomp::dxc::compile(source, "main", "cs_6_6", &[]).unwrap();
        let signature: ID3D12RootSignature = unsafe { pipelines.dev.CreateRootSignature(0, &dxil) }.unwrap();
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(signature)),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr().cast(), BytecodeLength: dxil.len() },
            ..Default::default()
        };
        let pso = unsafe { pipelines.dev.CreateComputePipelineState::<ID3D12PipelineState>(&desc) }.unwrap();
        let _serial = super::super::pipeline_library::BUILD_TEST.lock().unwrap_or_else(|e| e.into_inner());
        super::super::pipeline_library::abort();
        assert!(super::super::pipeline_library::begin(&pipelines.dev, None).unwrap());
        super::super::pipeline_library::store("fixture.pso".into(), &pso).unwrap();
        super::super::pipeline_library::finish(&dir.join("compute.plib.pending")).unwrap();
        publish(&corpus, &pipelines.dev).unwrap();
        assert!(dir.join(RECEIPT).is_file() && dir.join(COMPUTE).is_file());
        assert!(!dir.join("compute.plib.pending").exists());
        assert!(take_ready().unwrap().compute.is_some());
        let current = super::super::warm_replay::read_receipt::<Receipt>(&dir.join(RECEIPT)).unwrap();
        let compute = current.compute.as_ref().unwrap();
        let old = LegacyReceipt {
            semantic: LegacySemantic {
                version: 1,
                corpus: current.corpus,
                layout: compute.compatibility.layout,
                translation: compute.compatibility.translation,
                settings: compute.compatibility.settings,
                windows: compute.compatibility.windows,
                driver: compute.compatibility.driver,
            },
            graphics_bytes: None,
            compute_bytes: Some(compute.bytes),
        };
        std::fs::write(dir.join(LEGACY_RECEIPT), super::super::warm_replay::receipt_bytes(&old).unwrap()).unwrap();
        std::fs::remove_file(dir.join(RECEIPT)).unwrap();
        std::fs::remove_file(dir.join("compute/0000000000000001.dxbc")).unwrap();
        std::fs::write(root.join("shaders.rpf"), b"invalid pack that the fast path must not read").unwrap();
        let progress = super::super::LaunchPreparation { adapter: "auto".into(), ..Default::default() };
        super::super::prepare_for_launch(&root, &progress).unwrap();
        assert_eq!(progress.done.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert_eq!(progress.total.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert!(!dir.join(RECEIPT).exists(), "migration waits for the runtime device to validate both libraries");
        super::super::pipeline_library::activate(&pipelines.dev).unwrap();
        assert!(dir.join(RECEIPT).exists(), "runtime validation commits the migrated receipt");
        assert!(super::super::pipeline_library::load_compute("fixture.pso", &desc).is_some());
        assert!(super::super::pipeline_library::load_compute("missing.pso", &desc).is_none());
        let final_path = dir.join(COMPUTE);
        let valid = std::fs::read(&final_path).unwrap();
        std::fs::write(&final_path, b"corrupt").unwrap();
        assert!(!reuse(&corpus, "auto", false));
        std::fs::remove_file(&final_path).unwrap();
        assert!(!reuse(&corpus, "auto", false));
        std::fs::write(&final_path, valid).unwrap();
        std::fs::write(dir.join("identity"), "02".repeat(32)).unwrap();
        let changed = super::super::pso_corpus::summary(&root).unwrap().unwrap();
        assert!(!reuse(&changed, "auto", false));
        drop(ManuallyDrop::into_inner(desc.pRootSignature));
    }
}
