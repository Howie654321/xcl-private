//! A small native library for expensive compute pipelines used by a title.

use super::pipeline_library::{self, NativeLibrary};
use std::collections::HashSet;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use windows::Win32::Graphics::Direct3D12::{
    ID3D12Device, ID3D12PipelineState, D3D12_COMPUTE_PIPELINE_STATE_DESC,
};

// DXIL size alone does not predict driver time. Retain only measured slow creations.
pub(crate) const MIN_DXIL_BYTES: usize = 32 << 10;
const MIN_BUILD_TIME: Duration = Duration::from_millis(200);
const ADMISSION_LIMIT_BYTES: usize = 96 << 20;
const MAX_BYTES: usize = 128 << 20;
const MAX_ADDITIONS: usize = 256;
// Startup can consume two snapshots before the title reaches its costly world pipelines.
const MAX_SNAPSHOTS: usize = 8;
const QUIET: Duration = Duration::from_secs(6);

struct Cache {
    path: PathBuf,
    library: NativeLibrary,
    reopened: bool,
    names: [Mutex<()>; 64],
    writes: Mutex<Writes>,
}

#[derive(Default)]
struct Writes {
    attempted: HashSet<String>,
    added: usize,
    snapshots: usize,
    saving: bool,
    full: bool,
    updated: Option<Instant>,
}

static CACHE: OnceLock<Cache> = OnceLock::new();

pub(crate) fn activate(device: &ID3D12Device) {
    if CACHE.get().is_some()
        || std::env::var("XCL_HISTORY_COMPUTE_LIBRARY").as_deref() == Ok("0")
    {
        return;
    }
    let Some(boot) = crate::state::boot() else { return };
    if !NativeLibrary::supported(device) {
        crate::xlog_info!("Pipeline library: title adapter does not support history compute libraries");
        return;
    }
    let path = boot.cache_dir().join(concat!("used-native-compute-v1-", env!("XCL_PIPELINE_LAYOUT_ID"), ".plib"));
    let prior = read_bounded(&path).and_then(|bytes| NativeLibrary::open(device, bytes).ok());
    let (library, reopened) = match prior {
        Some(library) => (library, true),
        None => match NativeLibrary::empty(device) {
            Ok(library) => (library, false),
            Err(error) => {
                crate::xlog_info!("Pipeline library: could not create title compute history ({error})");
                return;
            }
        },
    };
    let full = library.serialized_size() >= ADMISSION_LIMIT_BYTES;
    if CACHE.set(Cache {
        path,
        library,
        reopened,
        names: std::array::from_fn(|_| Mutex::new(())),
        writes: Mutex::new(Writes { full, ..Writes::default() }),
    }).is_ok() {
        crate::xlog_info!("Pipeline library: title compute history {}", if reopened { "reopened" } else { "started empty" });
    }
}

fn read_bounded(path: &Path) -> Option<Vec<u8>> {
    let mut file = std::fs::File::open(path).ok()?;
    let size = usize::try_from(file.metadata().ok()?.len()).ok()?;
    if size == 0 || size > MAX_BYTES { return None; }
    let mut bytes = vec![0; size];
    file.read_exact(&mut bytes).ok()?;
    (file.read(&mut [0]).ok()? == 0).then_some(bytes)
}

pub(crate) fn load(
    name: &str, desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC,
) -> Option<windows::core::Result<ID3D12PipelineState>> {
    let cache = CACHE.get().filter(|cache| cache.reopened)?;
    let slot = crate::gpu::shader::fnv64(name.as_bytes()) as usize % cache.names.len();
    let _same_name = cache.names[slot].lock().unwrap();
    Some(cache.library.load_compute(name, desc))
}

pub(crate) fn remember(name: &str, pipeline: &ID3D12PipelineState, build_time: Duration) {
    if build_time < MIN_BUILD_TIME {
        return;
    }
    let Some(cache) = CACHE.get() else { return };
    let mut writes = cache.writes.lock().unwrap();
    if writes.full || writes.snapshots == MAX_SNAPSHOTS || writes.attempted.len() == MAX_ADDITIONS
        || !writes.attempted.insert(name.into())
    {
        return;
    }
    if cache.library.store(name, pipeline).is_err() {
        return;
    }
    writes.added += 1;
    // Leave room for the entry that crosses the admission limit. The driver
    // reports the resulting size only after accepting the new pipeline.
    writes.full = cache.library.serialized_size() >= ADMISSION_LIMIT_BYTES;
    writes.updated = Some(Instant::now());
    if !writes.saving {
        writes.saving = std::thread::Builder::new().name("xcl-compute-library".into())
            .spawn(move || save_after_quiet(cache)).is_ok();
    }
}

fn save_after_quiet(cache: &Cache) {
    loop {
        std::thread::sleep(QUIET);
        let (added, bytes) = {
            let writes = cache.writes.lock().unwrap();
            if writes.updated.is_some_and(|updated| updated.elapsed() < QUIET) {
                continue;
            }
            let bytes = if cache.library.serialized_size() <= MAX_BYTES {
                cache.library.serialize().map_err(|error| error.to_string())
            } else {
                Err(format!("the serialized library exceeds its {} MiB limit", MAX_BYTES >> 20))
            };
            (writes.added, bytes)
        };
        match bytes.and_then(|bytes| {
            pipeline_library::write_atomic(&cache.path, &bytes).map_err(|error| error.to_string())?;
            Ok(bytes.len())
        }) {
            Ok(size) => crate::xlog_info!("Pipeline library: saved title compute history ({added} new PSOs, {size} bytes)"),
            Err(error) => crate::xlog_warn!("Pipeline library: could not save title compute history ({error})"),
        }
        let mut writes = cache.writes.lock().unwrap();
        writes.snapshots += 1;
        if writes.added == added || writes.snapshots == MAX_SNAPSHOTS {
            writes.saving = false;
            return;
        }
    }
}
