//! The graphics pipelines a title used, as it described them, kept for the shader preparation of
//! its next run (`shaders::prepare_for_launch`): it builds them before the title starts, the way
//! the title does (`real::prepare_graphics`), so the title finds their translations and the
//! driver's blobs on disk. `used-pipelines.txt` holds only the keys of the shader sets and the
//! driver cache only blobs named after the translated DXIL: neither is enough to make one again.
//!
//! `used-graphics-pipelines.bin` in the title's cache (older runs used the shared DXIL cache):
//!
//! ```text
//! file     = "XCLGFXP\0", version u32, entry*
//! entry    = length u32, check u32 (the low half of fnv64 of the payload), payload
//! payload  = 1 key u64 shaders [u64; 5] state input*      a pipeline
//!          | 2 key u64 bytes                              a shader (preparation job files only)
//!          | 3 key u64 shaders [u64; 2] layout state     a mesh pipeline stream
//!          | 4 key u64 shaders [u64; 5] state input*     a pipeline with depth bounds enabled
//! key      = `real::shaders_key` of the set, in mesh then PS order for mesh; in a shader entry,
//!            `real::shader_key` of it
//! shaders  = `real::shader_key` of VS, PS, DS, HS, GS, or mesh, PS (0: none)
//! layout   = subobject count (u8), then subobject types in stream order (u8 each)
//! state    = every field of the description but its pointers, in `state`'s order (varints)
//! input    = count, then each element's semantic name (length, bytes), index, format, slot,
//!            offset, class, step rate (varints)
//! ```
//!
//! Integers little-endian, varints LEB128. A pipeline entry holds no shader code: the preparation
//! takes the shaders from the title's shader files by key, as it does those of `used-shaders.txt`
//! (~200 bytes a pipeline). A file of another version is read as none and started again; an entry
//! cut short or damaged ends the file there (the writer cuts it off before it appends). The title
//! side: a pipeline's description is noted at its first use in a run (`note`, from
//! `pso_async::on_first_use`), each once, written by a thread of its own, the file at most
//! `XCL_GFX_RECORDS_MB` (64).

use std::collections::{HashMap, HashSet};
use std::ffi::CString;
use std::io::{Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Mutex, OnceLock};
use windows::Win32::Graphics::Direct3D12::*;

const MAGIC: &[u8; 8] = b"XCLGFXP\0";
/// The file format and existing entry layouts. Optional new tags keep earlier entries readable.
const VERSION: u32 = 1;
const HEADER: usize = 12;
const PIPELINE: u8 = 1;
const SHADER: u8 = 2;
const MESH_PIPELINE: u8 = 3;
const DEPTH_BOUNDS_PIPELINE: u8 = 4;
const MAX_MESH_LAYOUT: usize = 19; // includes four inactive shader slots and an empty input layout

/// Stable identity of one exact serialized graphics or mesh recipe.
pub(crate) fn payload_key(payload: &[u8]) -> u64 {
    crate::gpu::shader::fnv64(payload)
}

/// New records belong to the active title. A shared translation cache can serve unrelated titles.
pub(crate) fn path() -> PathBuf {
    let name = history_file_name();
    if let Some(boot) = crate::state::boot() { return boot.cache_dir().join(name); }
    shared_history_path()
}

/// `used-graphics-pipelines.bin`, or its Series S (`lockhart`) name.
fn history_file_name() -> String {
    super::pso_async::used_file_name("used-graphics-pipelines", "bin", super::pso_async::profile_is_series_s())
}

pub(crate) fn shared_history_path() -> PathBuf {
    crate::gpu::recomp::dxc::cache_dir().join(history_file_name())
}

#[derive(Default)]
struct VariantFamily {
    pixels: HashSet<u64>,
    captured: usize,
}

#[derive(Default)]
struct VariantPreload {
    families: HashMap<Vec<u8>, VariantFamily>,
    captured: usize,
}

const VARIANTS_PER_FAMILY: usize = 128;
const CAPTURED_VARIANTS: usize = 384;

pub(crate) fn variant_history_path(history: &Path) -> PathBuf {
    let series_s = history.file_stem().and_then(|stem| stem.to_str()).is_some_and(|stem| stem.ends_with("-lockhart"));
    history.with_file_name(super::pso_async::used_file_name("graphics-variant-preload", "bin", series_s))
}

pub(crate) fn variant_preload_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("XCL_GFX_VARIANT_PRELOAD").as_deref() == Ok("1"))
}

// A normal graphics entry starts with its tag, shader-set hash and five stage hashes.
// Keep the vertex hash, the other non-pixel stages and the complete fixed state/layout.
fn pixel_variant(payload: &[u8]) -> Option<(Vec<u8>, u64)> {
    const VERTEX: usize = 1 + 8;
    const PIXEL: usize = VERTEX + 8;
    const AFTER_PIXEL: usize = PIXEL + 8;
    if payload.first() != Some(&PIPELINE) || payload.len() <= VERTEX + 5 * 8 {
        return None;
    }
    let vertex = &payload[VERTEX..PIXEL];
    let pixel = u64::from_le_bytes(payload[PIXEL..AFTER_PIXEL].try_into().ok()?);
    if pixel == 0 || vertex.iter().all(|&byte| byte == 0) { return None; }
    Some(([vertex, &payload[AFTER_PIXEL..]].concat(), pixel))
}

/// Capture exact title-created variants for the next preparation. First-use history still
/// advances only at actual demand, so captured siblings do not compete for runtime build slots.
pub(super) fn capture_variant_for_preparation(payload: &[u8]) {
    static PRELOAD: OnceLock<Option<Mutex<VariantPreload>>> = OnceLock::new();
    let Some(preload) = PRELOAD.get_or_init(|| {
        if !variant_preload_enabled() || crate::state::boot().is_none() {
            return None;
        }
        let mut state = VariantPreload::default();
        let _ = visit_payloads_with_tail(&path(), true, |payload| {
            if let Some((family, pixel)) = pixel_variant(payload) {
                state.families.entry(family).or_default().pixels.insert(pixel);
            }
            Ok(())
        });
        state.families.retain(|_, family| family.pixels.len() >= 3);
        let _ = visit_payloads_with_tail(&variant_history_path(&path()), true, |payload| {
            if let Some((key, pixel)) = pixel_variant(payload) {
                if let Some(family) = state.families.get_mut(&key) {
                    if family.pixels.insert(pixel) {
                        family.captured += 1;
                        state.captured += 1;
                    }
                }
            }
            Ok(())
        });
        crate::xlog_info!("D3D12.X: graphics variant preload learned {} families and {} captured variants from title history", state.families.len(), state.captured);
        (!state.families.is_empty()).then(|| Mutex::new(state))
    }) else { return };

    let Some((key, pixel)) = pixel_variant(payload) else { return };
    let mut preload = preload.lock().unwrap();
    if preload.captured >= CAPTURED_VARIANTS { return; }
    let Some(family) = preload.families.get_mut(&key) else { return };
    if family.captured >= VARIANTS_PER_FAMILY || !family.pixels.insert(pixel) { return; }
    family.captured += 1;
    preload.captured += 1;
    let captured = preload.captured;
    drop(preload);
    note_variant(payload.to_vec());
    if captured == 1 || captured % 32 == 0 {
        crate::xlog_info!("D3D12.X: graphics variant preload captured {captured} additional exact recipes for startup");
    }
}

/// `XCL_GFX_RECORDS_MB`: the most the records may take on disk (64 MB: ~300 000 pipelines).
fn cap_bytes() -> u64 {
    cap_of(std::env::var("XCL_GFX_RECORDS_MB").ok().as_deref())
}

fn cap_of(v: Option<&str>) -> u64 {
    v.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(64) << 20
}

fn put_var(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn var(&mut self) -> Option<u64> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let (&b, rest) = self.0.split_first()?;
            self.0 = rest;
            v |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                return Some(v);
            }
        }
        None
    }
    fn u32var(&mut self) -> Option<u32> {
        self.var().and_then(|v| u32::try_from(v).ok())
    }
    fn bounded_var(&mut self, max: u32) -> Option<u32> {
        let before = self.0.len();
        let v = self.u32var()?;
        let bits = (u32::BITS - v.leading_zeros()).max(1);
        (before - self.0.len() == bits.div_ceil(7) as usize && v <= max).then_some(v)
    }
    fn u64(&mut self) -> Option<u64> {
        let (b, rest) = self.0.split_at_checked(8)?;
        self.0 = rest;
        Some(u64::from_le_bytes(b.try_into().ok()?))
    }
    fn bytes(&mut self, n: usize) -> Option<&[u8]> {
        let (b, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(b)
    }
}

/// Every field of `d` but its pointers (shaders, root signature, input layout, stream output,
/// cached blob), each as a u32 handed to `f`, which may change it: one order for writing and
/// reading. What the title's translated pipeline is made of beside its shaders
/// (`real::graphics_blob_key` hashes the same).
fn state(d: &mut D3D12_GRAPHICS_PIPELINE_STATE_DESC, f: &mut dyn FnMut(&mut u32, u32)) {
    macro_rules! int {
        ($x:expr) => {{
            let mut v = $x as u32;
            f(&mut v, u32::MAX);
            $x = v as i32;
        }};
    }
    macro_rules! byte {
        ($x:expr) => {{
            let mut v = $x as u32;
            f(&mut v, u8::MAX.into());
            $x = v as u8;
        }};
    }
    macro_rules! float {
        ($x:expr) => {{
            let mut v = $x.to_bits();
            f(&mut v, u32::MAX);
            $x = f32::from_bits(v);
        }};
    }
    let b = &mut d.BlendState;
    int!(b.AlphaToCoverageEnable.0);
    int!(b.IndependentBlendEnable.0);
    for rt in &mut b.RenderTarget {
        int!(rt.BlendEnable.0);
        int!(rt.LogicOpEnable.0);
        int!(rt.SrcBlend.0);
        int!(rt.DestBlend.0);
        int!(rt.BlendOp.0);
        int!(rt.SrcBlendAlpha.0);
        int!(rt.DestBlendAlpha.0);
        int!(rt.BlendOpAlpha.0);
        int!(rt.LogicOp.0);
        byte!(rt.RenderTargetWriteMask);
    }
    f(&mut d.SampleMask, u32::MAX);
    let r = &mut d.RasterizerState;
    int!(r.FillMode.0);
    int!(r.CullMode.0);
    int!(r.FrontCounterClockwise.0);
    int!(r.DepthBias);
    float!(r.DepthBiasClamp);
    float!(r.SlopeScaledDepthBias);
    int!(r.DepthClipEnable.0);
    int!(r.MultisampleEnable.0);
    int!(r.AntialiasedLineEnable.0);
    f(&mut r.ForcedSampleCount, u32::MAX);
    int!(r.ConservativeRaster.0);
    let z = &mut d.DepthStencilState;
    int!(z.DepthEnable.0);
    int!(z.DepthWriteMask.0);
    int!(z.DepthFunc.0);
    int!(z.StencilEnable.0);
    byte!(z.StencilReadMask);
    byte!(z.StencilWriteMask);
    for face in [&mut z.FrontFace, &mut z.BackFace] {
        int!(face.StencilFailOp.0);
        int!(face.StencilDepthFailOp.0);
        int!(face.StencilPassOp.0);
        int!(face.StencilFunc.0);
    }
    int!(d.IBStripCutValue.0);
    int!(d.PrimitiveTopologyType.0);
    f(&mut d.NumRenderTargets, 8);
    for format in &mut d.RTVFormats {
        int!(format.0);
    }
    int!(d.DSVFormat.0);
    f(&mut d.SampleDesc.Count, u32::MAX);
    f(&mut d.SampleDesc.Quality, u32::MAX);
    f(&mut d.NodeMask, u32::MAX);
    int!(d.Flags.0);
}

/// The pipeline entry of `d` (a title's description, its input layout readable), of the shader
/// set `key` whose shaders are `shaders` (`Record::shaders`).
pub(crate) unsafe fn encode(key: u64, shaders: [u64; 5], d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC) -> Vec<u8> {
    let mut out = Vec::with_capacity(256);
    out.push(PIPELINE);
    out.extend_from_slice(&key.to_le_bytes());
    for s in shaders {
        out.extend_from_slice(&s.to_le_bytes());
    }
    // (a copy for `state`, which takes the fields by `&mut`; its pointers are not used)
    let mut copy: D3D12_GRAPHICS_PIPELINE_STATE_DESC = std::ptr::read(d);
    state(&mut copy, &mut |v, _| put_var(&mut out, *v as u64));
    let il = &d.InputLayout;
    let elems = if il.NumElements > 0 && !il.pInputElementDescs.is_null() { std::slice::from_raw_parts(il.pInputElementDescs, il.NumElements as usize) } else { &[] };
    put_var(&mut out, elems.len() as u64);
    for e in elems {
        let name = if e.SemanticName.0.is_null() { &[][..] } else { std::ffi::CStr::from_ptr(e.SemanticName.0 as *const std::ffi::c_char).to_bytes() };
        put_var(&mut out, name.len() as u64);
        out.extend_from_slice(name);
        for v in [e.SemanticIndex, e.Format.0 as u32, e.InputSlot, e.AlignedByteOffset, e.InputSlotClass.0 as u32, e.InstanceDataStepRate] {
            put_var(&mut out, v as u64);
        }
    }
    out
}

fn valid_mesh_layout(shaders: [u64; 2], layout: &[u32]) -> bool {
    if shaders[0] == 0 || layout.len() > MAX_MESH_LAYOUT {
        return false;
    }
    let mut seen = 0u32;
    for &id in layout {
        match D3D12_PIPELINE_STATE_SUBOBJECT_TYPE(id as i32) {
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS => {}
            _ => return false,
        }
        let bit = 1 << id;
        if seen & bit != 0 {
            return false;
        }
        seen |= bit;
    }
    let has = |kind: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE| seen & (1 << kind.0) != 0;
    (has(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS) != has(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS))
        && (shaders[1] == 0 || has(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS))
        && !(has(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL) && has(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1))
}

/// A mesh stream entry with shader keys in mesh, PS order and subobjects in their original order.
pub(crate) fn encode_mesh(key: u64, shaders: [u64; 2], layout: &[u32], d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, depth_bounds: bool) -> Option<Vec<u8>> {
    if key == 0 || !valid_mesh_layout(shaders, layout) || d.NumRenderTargets > 8 {
        return None;
    }
    let depth1 = layout.contains(&(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1.0 as u32));
    if depth_bounds && !depth1 { return None; }
    let mut values = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        BlendState: d.BlendState,
        SampleMask: d.SampleMask,
        RasterizerState: d.RasterizerState,
        DepthStencilState: d.DepthStencilState,
        IBStripCutValue: d.IBStripCutValue,
        PrimitiveTopologyType: d.PrimitiveTopologyType,
        NumRenderTargets: d.NumRenderTargets,
        RTVFormats: d.RTVFormats,
        DSVFormat: d.DSVFormat,
        SampleDesc: d.SampleDesc,
        NodeMask: d.NodeMask,
        Flags: d.Flags,
        ..Default::default()
    };
    let mut out = Vec::with_capacity(256);
    out.push(MESH_PIPELINE);
    out.extend_from_slice(&key.to_le_bytes());
    for shader in shaders {
        out.extend_from_slice(&shader.to_le_bytes());
    }
    out.push(layout.len() as u8);
    out.extend(layout.iter().map(|&id| id as u8));
    state(&mut values, &mut |v, _| put_var(&mut out, (*v).into()));
    if depth1 { put_var(&mut out, u64::from(depth_bounds)); }
    Some(out)
}

/// A shader entry (the preparation's job files): `bytes`, of `real::shader_key` `key`.
pub(crate) fn shader_entry(key: u64, bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(9 + bytes.len());
    out.push(SHADER);
    out.extend_from_slice(&key.to_le_bytes());
    out.extend_from_slice(bytes);
    out
}

/// A pipeline as a title described it, but its shaders and root signature (`desc` puts them in).
pub(crate) struct Record {
    pub key: u64,
    pub depth_bounds: bool,
    /// `real::shader_key` of the VS, PS, DS, HS, GS (0: none)
    pub shaders: [u64; 5],
    desc: Box<D3D12_GRAPHICS_PIPELINE_STATE_DESC>,
    inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    _names: Vec<CString>,
}

// (only read once made; the names the inputs point at live as long)
unsafe impl Send for Record {}
unsafe impl Sync for Record {}

impl Record {
    /// The description with the shaders `code` (VS, PS, DS, HS, GS), pointing into `self` and
    /// `code`, with no root signature (a translated pipeline gets XCL's).
    pub(crate) fn desc(&self, code: [Option<&[u8]>; 5]) -> D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        // (no root signature in it: nothing is released twice)
        let mut d: D3D12_GRAPHICS_PIPELINE_STATE_DESC = unsafe { std::ptr::read(&*self.desc) };
        let bytecode = |c: Option<&[u8]>| c.map_or_else(D3D12_SHADER_BYTECODE::default, |c| D3D12_SHADER_BYTECODE { pShaderBytecode: c.as_ptr().cast(), BytecodeLength: c.len() });
        let [vs, ps, ds, hs, gs] = code;
        (d.VS, d.PS, d.DS, d.HS, d.GS) = (bytecode(vs), bytecode(ps), bytecode(ds), bytecode(hs), bytecode(gs));
        if !self.inputs.is_empty() {
            d.InputLayout = D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: self.inputs.as_ptr(), NumElements: self.inputs.len() as u32 };
        }
        d
    }
}

pub(crate) struct MeshRecord {
    pub key: u64,
    pub shaders: [u64; 2],
    pub layout: Vec<u32>,
    pub depth_bounds: bool,
    desc: Box<D3D12_GRAPHICS_PIPELINE_STATE_DESC>,
}

pub(crate) fn depth_stencil1(d: &D3D12_DEPTH_STENCIL_DESC, bounds: bool) -> D3D12_DEPTH_STENCIL_DESC1 {
    D3D12_DEPTH_STENCIL_DESC1 {
        DepthEnable: d.DepthEnable, DepthWriteMask: d.DepthWriteMask, DepthFunc: d.DepthFunc,
        StencilEnable: d.StencilEnable, StencilReadMask: d.StencilReadMask, StencilWriteMask: d.StencilWriteMask,
        FrontFace: d.FrontFace, BackFace: d.BackFace, DepthBoundsTestEnable: bounds.into(),
    }
}

// The decoder starts with null pointers and only fills scalar fields. The descriptor is immutable.
unsafe impl Send for MeshRecord {}
unsafe impl Sync for MeshRecord {}

impl MeshRecord {
    pub(crate) fn state(&self) -> &D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        &self.desc
    }
}

pub(crate) enum Entry {
    Pipeline(Record),
    MeshPipeline(MeshRecord),
    Shader(u64, Vec<u8>),
}

fn decode_mesh(key: u64, mut r: Reader<'_>) -> Option<MeshRecord> {
    let shaders = [r.u64()?, r.u64()?];
    let n = *r.bytes(1)?.first()? as usize;
    if key == 0 || n > MAX_MESH_LAYOUT {
        return None;
    }
    let layout: Vec<u32> = r.bytes(n)?.iter().map(|&id| id.into()).collect();
    if !valid_mesh_layout(shaders, &layout) {
        return None;
    }
    let mut desc = Box::<D3D12_GRAPHICS_PIPELINE_STATE_DESC>::default();
    let mut valid = true;
    state(&mut desc, &mut |v, max| match r.bounded_var(max) {
        Some(x) => *v = x,
        None => valid = false,
    });
    let depth_bounds = layout.contains(&(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1.0 as u32)) && r.bounded_var(1)? != 0;
    (valid && r.0.is_empty()).then_some(MeshRecord { key, shaders, layout, desc, depth_bounds })
}

/// The entry of `payload` (None: not one this version writes).
pub(crate) fn decode(payload: &[u8]) -> Option<Entry> {
    let (&tag, rest) = payload.split_first()?;
    let mut r = Reader(rest);
    let key = r.u64()?;
    if tag == SHADER {
        return Some(Entry::Shader(key, r.0.to_vec()));
    }
    if tag == MESH_PIPELINE {
        return decode_mesh(key, r).map(Entry::MeshPipeline);
    }
    if !matches!(tag, PIPELINE | DEPTH_BOUNDS_PIPELINE) {
        return None;
    }
    let mut shaders = [0u64; 5];
    for s in &mut shaders {
        *s = r.u64()?;
    }
    let mut desc: Box<D3D12_GRAPHICS_PIPELINE_STATE_DESC> = Box::new(unsafe { std::mem::zeroed() });
    let mut short = false;
    state(&mut desc, &mut |v, _| match r.u32var() {
        Some(x) => *v = x,
        None => short = true,
    });
    if short {
        return None;
    }
    let n = r.var()? as usize;
    let mut names = Vec::new();
    let mut fields = Vec::new();
    for _ in 0..n.min(64) {
        let len = r.var()? as usize;
        names.push(CString::new(r.bytes(len)?).ok()?);
        let mut f = [0u32; 6];
        for v in &mut f {
            *v = r.u32var()?;
        }
        fields.push(f);
    }
    if n > 64 || !r.0.is_empty() {
        return None;
    }
    let inputs = names
        .iter()
        .zip(&fields)
        .map(|(name, f)| D3D12_INPUT_ELEMENT_DESC {
            SemanticName: windows::core::PCSTR(name.as_ptr().cast()),
            SemanticIndex: f[0],
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f[1] as i32),
            InputSlot: f[2],
            AlignedByteOffset: f[3],
            InputSlotClass: D3D12_INPUT_CLASSIFICATION(f[4] as i32),
            InstanceDataStepRate: f[5],
        })
        .collect();
    Some(Entry::Pipeline(Record { key, shaders, depth_bounds: tag == DEPTH_BOUNDS_PIPELINE, desc, inputs, _names: names }))
}

fn header() -> [u8; HEADER] {
    let mut h = [0u8; HEADER];
    h[..8].copy_from_slice(MAGIC);
    h[8..].copy_from_slice(&VERSION.to_le_bytes());
    h
}

fn check(payload: &[u8]) -> u32 {
    crate::gpu::shader::fnv64(payload) as u32
}

/// The payloads of a file's whole entries and where the last of them ends. None: no file of this
/// version (another one, or not one at all).
fn payloads(file: &[u8]) -> Option<(Vec<&[u8]>, usize)> {
    if file.len() < HEADER || file[..HEADER] != header() {
        return None;
    }
    let (mut list, mut at) = (Vec::new(), HEADER);
    while let Some(head) = file.get(at..at + 8) {
        let len = u32::from_le_bytes(head[..4].try_into().unwrap()) as usize;
        let Some(payload) = file.get(at + 8..at + 8 + len) else { break };
        if check(payload) != u32::from_le_bytes(head[4..].try_into().unwrap()) {
            break;
        }
        list.push(payload);
        at += 8 + len;
    }
    Some((list, at))
}

/// The entries of the file at `path` (none: no file, or one of another version).
pub(crate) fn read(path: &Path) -> Vec<Vec<u8>> {
    let file = std::fs::read(path).unwrap_or_default();
    payloads(&file).map_or_else(Vec::new, |(list, _)| list.into_iter().map(<[u8]>::to_vec).collect())
}

/// A completed worker job must contain only whole, supported records. A title history
/// may end inside an append after the previous run stopped.
fn visit_payloads_with_tail(path: &Path, allow_incomplete_tail: bool, mut visit: impl FnMut(&[u8]) -> Result<(), String>) -> Result<(), String> {
    use std::io::{BufReader, Read};
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let size = file.metadata().map_err(|e| e.to_string())?.len();
    let mut reader = BufReader::new(file);
    let mut magic = [0; HEADER];
    if reader.read_exact(&mut magic).is_err() || magic != header() {
        return Err("unrecognized graphics job header".into());
    }
    let mut offset = HEADER as u64;
    let mut payload = Vec::new();
    while offset < size {
        let damaged = || format!("damaged graphics job at byte {offset}");
        let mut frame = [0; 8];
        if size - offset < 8 {
            if allow_incomplete_tail { break; }
            return Err(damaged());
        }
        reader.read_exact(&mut frame).map_err(|_| damaged())?;
        let len = u32::from_le_bytes(frame[..4].try_into().unwrap()) as usize;
        if len as u64 > size - offset - 8 {
            if allow_incomplete_tail { break; }
            return Err(damaged());
        }
        payload.resize(len, 0);
        reader.read_exact(&mut payload).map_err(|_| damaged())?;
        if check(&payload) != u32::from_le_bytes(frame[4..].try_into().unwrap()) { return Err(damaged()); }
        visit(&payload)?;
        offset += 8 + len as u64;
    }
    Ok(())
}

pub(crate) fn visit_payloads(path: &Path, visit: impl FnMut(&[u8]) -> Result<(), String>) -> Result<(), String> {
    visit_payloads_with_tail(path, false, visit)
}

pub(crate) fn shader_payload(payload: &[u8]) -> Option<(u64, &[u8])> {
    let (&tag, rest) = payload.split_first()?;
    if tag != SHADER { return None; }
    let mut r = Reader(rest);
    Some((r.u64()?, r.0))
}

fn read_complete<T>(path: &Path, allow_incomplete_tail: bool, mut take: impl FnMut(&[u8], Entry) -> T) -> Result<Vec<T>, String> {
    let mut entries = Vec::new();
    visit_payloads_with_tail(path, allow_incomplete_tail, |bytes| {
        // A newer recorder can add a tag without changing the frame format.
        if allow_incomplete_tail && bytes.first().is_some_and(|tag| !matches!(*tag, PIPELINE | SHADER | MESH_PIPELINE | DEPTH_BOUNDS_PIPELINE)) {
            return Ok(());
        }
        let entry = decode(bytes).ok_or_else(|| format!("invalid graphics job entry {}", entries.len() + 1))?;
        entries.push(take(bytes, entry));
        Ok(())
    })?;
    Ok(entries)
}

pub(crate) fn read_history_payloads(path: &Path) -> Result<Vec<Vec<u8>>, String> {
    read_complete(path, true, |bytes, _| bytes.to_vec())
}

pub(crate) fn read_job(path: &Path) -> Result<Vec<(u64, Entry)>, String> {
    read_complete(path, false, |bytes, entry| {
        let recipe = if matches!(entry, Entry::Shader(_, _)) { 0 } else { crate::gpu::shader::fnv64(bytes) };
        (recipe, entry)
    })
}

/// What became of an entry handed to `Writer::add`.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Added {
    New,
    /// in the file already
    Known,
    /// not written: the file is at its cap
    Full,
}

/// Appends entries to a file of records, each once, up to `cap` bytes.
pub(crate) struct Writer {
    file: std::fs::File,
    len: u64,
    cap: u64,
    seen: HashSet<u64>,
    full: bool,
}

impl Writer {
    /// The file at `path` for appending: its whole entries are kept (a cut-short tail is cut off),
    /// one of another version is started again.
    pub(crate) fn open(path: &Path, cap: u64) -> std::io::Result<Writer> {
        let old = std::fs::read(path).unwrap_or_default();
        let (seen, end) = match payloads(&old) {
            Some((list, end)) => (list.iter().map(|p| crate::gpu::shader::fnv64(p)).collect(), end),
            None => (HashSet::new(), 0),
        };
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let mut file = std::fs::OpenOptions::new().write(true).create(true).truncate(false).open(path)?;
        let len = if end == 0 {
            file.set_len(0)?;
            file.write_all(&header())?;
            HEADER as u64
        } else {
            file.set_len(end as u64)?;
            end as u64
        };
        file.seek(std::io::SeekFrom::Start(len))?;
        Ok(Writer { file, len, cap, seen, full: false })
    }

    /// Entries in the file.
    pub(crate) fn count(&self) -> usize {
        self.seen.len()
    }

    pub(crate) fn add(&mut self, payload: &[u8]) -> std::io::Result<Added> {
        let id = payload_key(payload);
        if self.seen.contains(&id) {
            return Ok(Added::Known);
        }
        let n = 8 + payload.len() as u64;
        if self.full || self.len + n > self.cap {
            self.full = true;
            return Ok(Added::Full);
        }
        let mut entry = Vec::with_capacity(n as usize);
        entry.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        entry.extend_from_slice(&check(payload).to_le_bytes());
        entry.extend_from_slice(payload);
        self.file.write_all(&entry)?;
        self.len += n;
        self.seen.insert(id);
        Ok(Added::New)
    }
}

/// A graphics pipeline's first use in this run: its entry (`encode`) goes to the file on a thread
/// of its own, not the title's.
pub(crate) fn note(payload: Vec<u8>) {
    static TX: RecordSender = OnceLock::new();
    enqueue_record(&TX, path, cap_bytes(), "first-use", payload);
}

fn note_variant(payload: Vec<u8>) {
    static TX: RecordSender = OnceLock::new();
    enqueue_record(&TX, || variant_history_path(&path()), 4 << 20, "variant-preload", payload);
}

type RecordSender = OnceLock<Mutex<mpsc::Sender<Vec<u8>>>>;

fn enqueue_record(tx: &'static RecordSender, path: impl FnOnce() -> PathBuf, cap: u64, reason: &'static str, payload: Vec<u8>) {
    // (a test does not write the user's file)
    if cfg!(test) {
        return;
    }
    let tx = tx.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Vec<u8>>();
        let path = path();
        let _ = std::thread::Builder::new().name("xcl-gfx-records".into()).spawn(move || {
            let mut w = match Writer::open(&path, cap) {
                Ok(w) => w,
                Err(e) => {
                    crate::xlog_warn!("D3D12.X: {}: {e} â€“ the graphics pipelines of this run are not prepared before the next", path.display());
                    return;
                }
            };
            crate::xlog_info!("D3D12.X: recording {reason} graphics pipelines for startup ({} from earlier runs)", w.count());
            for payload in rx.iter() {
                match w.add(&payload) {
                    Ok(Added::Full) => {
                        crate::xlog_warn!("D3D12.X: {reason} graphics records reached their {} MiB limit", cap >> 20);
                        // (the rest are dropped unread)
                        for _ in rx.iter() {}
                        return;
                    }
                    Ok(_) => {}
                    Err(e) => {
                        crate::xlog_warn!("D3D12.X: {}: {e} â€“ no more graphics pipelines are recorded in this run", path.display());
                        return;
                    }
                }
            }
        });
        Mutex::new(tx)
    });
    let _ = tx.lock().unwrap().send(payload);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixel_variant_family_keeps_vertex_shader_and_fixed_state() {
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC::default();
        let family = |key, vertex, pixel, desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC| unsafe {
            pixel_variant(&encode(key, [vertex, pixel, 0, 0, 0], desc)).unwrap().0
        };
        let first = family(1, 10, 11, &desc);
        assert_eq!(first, family(2, 10, 12, &desc));
        assert_ne!(first, family(3, 20, 12, &desc));
        desc.SampleMask = !0;
        assert_ne!(first, family(2, 10, 12, &desc));
    }
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

    struct Directory(PathBuf);
    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn directory(name: &str) -> Directory {
        let dir = std::env::temp_dir().join(format!("xcl-gfx-records-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        Directory(dir)
    }

    /// A description with every field set to a value of its own (none its default), written out
    /// field by field here: a field `state` leaves out does not come back.
    fn described() -> D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        let mut d = D3D12_GRAPHICS_PIPELINE_STATE_DESC::default();
        let mut n = 0x10;
        let mut next = || {
            n += 3;
            n
        };
        let b = &mut d.BlendState;
        b.AlphaToCoverageEnable.0 = 1;
        b.IndependentBlendEnable.0 = 1;
        for rt in &mut b.RenderTarget {
            rt.BlendEnable.0 = 1;
            rt.LogicOpEnable.0 = 1;
            rt.SrcBlend.0 = next();
            rt.DestBlend.0 = next();
            rt.BlendOp.0 = next();
            rt.SrcBlendAlpha.0 = next();
            rt.DestBlendAlpha.0 = next();
            rt.BlendOpAlpha.0 = next();
            rt.LogicOp.0 = next();
            rt.RenderTargetWriteMask = next() as u8;
        }
        d.SampleMask = 0xfedc_ba98;
        let r = &mut d.RasterizerState;
        r.FillMode.0 = next();
        r.CullMode.0 = next();
        r.FrontCounterClockwise.0 = 1;
        r.DepthBias = -1234;
        r.DepthBiasClamp = -0.25;
        r.SlopeScaledDepthBias = 3.5;
        r.DepthClipEnable.0 = 1;
        r.MultisampleEnable.0 = 1;
        r.AntialiasedLineEnable.0 = 1;
        r.ForcedSampleCount = 8;
        r.ConservativeRaster.0 = 1;
        let z = &mut d.DepthStencilState;
        z.DepthEnable.0 = 1;
        z.DepthWriteMask.0 = 1;
        z.DepthFunc.0 = next();
        z.StencilEnable.0 = 1;
        z.StencilReadMask = 0x3c;
        z.StencilWriteMask = 0xc3;
        for face in [&mut z.FrontFace, &mut z.BackFace] {
            face.StencilFailOp.0 = next();
            face.StencilDepthFailOp.0 = next();
            face.StencilPassOp.0 = next();
            face.StencilFunc.0 = next();
        }
        d.IBStripCutValue.0 = 2;
        d.PrimitiveTopologyType.0 = 3;
        d.NumRenderTargets = 7;
        for f in &mut d.RTVFormats {
            *f = DXGI_FORMAT(next());
        }
        d.DSVFormat = DXGI_FORMAT(next());
        d.SampleDesc.Count = 4;
        d.SampleDesc.Quality = 9;
        d.NodeMask = 0x5;
        d.Flags.0 = 1;
        d
    }

    fn pipeline(payload: &[u8]) -> Record {
        match decode(payload) {
            Some(Entry::Pipeline(r)) => r,
            _ => panic!("not a pipeline entry"),
        }
    }

    #[test]
    fn classic_depth_bounds_record_keeps_version_one_state() {
        let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC::default();
        let mut bytes = unsafe { encode(7, [9, 0, 0, 0, 0], &desc) };
        assert!(!pipeline(&bytes).depth_bounds);
        bytes[0] = DEPTH_BOUNDS_PIPELINE;
        let record = pipeline(&bytes);
        assert!(record.depth_bounds);
        assert_eq!(record.shaders, [9, 0, 0, 0, 0]);
        assert_eq!(record.key, 7);
        bytes.pop();
        assert!(decode(&bytes).is_none());
    }

    /// A description comes back with every field (as the key of its translated pipeline's driver
    /// blob sees them), its input layout and its shaders' keys.
    #[test]
    fn a_description_comes_back_as_it_was_written() {
        let names = [CString::new("POSITION").unwrap(), CString::new("TEXCOORD").unwrap()];
        let elems = [
            D3D12_INPUT_ELEMENT_DESC { SemanticName: windows::core::PCSTR(names[0].as_ptr().cast()), SemanticIndex: 0, Format: DXGI_FORMAT(6), InputSlot: 0, AlignedByteOffset: 0, InputSlotClass: D3D12_INPUT_CLASSIFICATION(0), InstanceDataStepRate: 0 },
            D3D12_INPUT_ELEMENT_DESC { SemanticName: windows::core::PCSTR(names[1].as_ptr().cast()), SemanticIndex: 3, Format: DXGI_FORMAT(16), InputSlot: 2, AlignedByteOffset: u32::MAX, InputSlotClass: D3D12_INPUT_CLASSIFICATION(1), InstanceDataStepRate: 7 },
        ];
        let mut d = described();
        d.InputLayout = D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: elems.as_ptr(), NumElements: 2 };
        let shaders = [11, 22, 0, 0, 55];
        let payload = unsafe { encode(0xabcd_ef01, shaders, &d) };
        assert!(payload.len() < 400, "{} bytes", payload.len());
        let r = pipeline(&payload);
        assert_eq!((r.key, r.shaders), (0xabcd_ef01, shaders));
        let (vs, ps, gs) = (b"vs".as_slice(), b"pixel".as_slice(), b"g".as_slice());
        let back = r.desc([Some(vs), Some(ps), None, None, Some(gs)]);
        let key = |d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC| unsafe { super::super::real::graphics_blob_key(d, b"dxil", None, None, &[]) };
        assert_eq!(key(&back), key(&d), "the state and the input layout");
        assert_ne!(key(&back), key(&described()), "(the input layout is in the key)");
        assert_eq!(unsafe { encode(0xabcd_ef01, shaders, &back) }, payload);
        assert_eq!((back.VS.BytecodeLength, back.PS.BytecodeLength, back.DS.BytecodeLength, back.GS.BytecodeLength), (2, 5, 0, 1));
        assert!(back.pRootSignature.is_none());
        // a description without an input layout
        let plain = unsafe { encode(1, [1, 0, 0, 0, 0], &described()) };
        let back = pipeline(&plain).desc([None; 5]);
        assert_eq!((back.InputLayout.NumElements, back.InputLayout.pInputElementDescs.is_null()), (0, true));
        assert_eq!(key(&back), key(&described()));
    }

    #[test]
    fn a_shader_entry_and_a_damaged_payload() {
        match decode(&shader_entry(0x77, b"code")) {
            Some(Entry::Shader(k, b)) => assert_eq!((k, b.as_slice()), (0x77, b"code".as_slice())),
            _ => panic!("not a shader entry"),
        }
        let payload = unsafe { encode(9, [9, 0, 0, 0, 0], &described()) };
        assert!(decode(&payload[..payload.len() - 1]).is_none(), "cut short");
        assert!(decode(&[payload.as_slice(), &[0]].concat()).is_none(), "a byte too many");
        assert!(decode(&[u8::MAX, 0, 0, 0, 0, 0, 0, 0, 0]).is_none(), "another kind of entry");
    }

    #[test]
    fn a_mesh_entry_preserves_moved_shader_slot_order_and_state() {
        let layout = [
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS,
        ].map(|kind| kind.0 as u32);
        let shaders = [0x13, 0x27];
        let mut desc = described();
        let ps = b"pixel";
        desc.PS = D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr().cast(), BytecodeLength: ps.len() };
        let payload = encode_mesh(0x1234, shaders, &layout, &desc, false).unwrap();
        let Some(Entry::MeshPipeline(record)) = decode(&payload) else { panic!("expected a mesh entry") };
        assert_eq!((record.key, record.shaders), (0x1234, shaders));
        assert_eq!(record.layout, layout);
        assert_eq!(record.state().RasterizerState.DepthBias, desc.RasterizerState.DepthBias);
        assert_eq!(record.state().RTVFormats, desc.RTVFormats);
        assert!(record.state().PS.pShaderBytecode.is_null());
        assert_eq!(encode_mesh(record.key, record.shaders, &record.layout, record.state(), record.depth_bounds).unwrap(), payload);
    }

    #[test]
    fn mesh_entries_require_supported_unique_layout_and_exact_payload() {
        let ms = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS.0 as u32;
        let moved = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS.0 as u32;
        let ps = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS.0 as u32;
        let input = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT.0 as u32;
        let d = described();
        let stream_output = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT.0 as u32;
        for layout in [vec![], vec![ms, moved], vec![ms, ms], vec![ms, ps, ps], vec![ms, stream_output], vec![ms, 11, 21]] {
            assert!(encode_mesh(1, [1, 0], &layout, &d, false).is_none(), "unsupported layout {layout:?}");
        }
        assert!(encode_mesh(1, [1, 2], &[ms], &d, false).is_none());
        assert!(encode_mesh(1, [0, 0], &[ms], &d, false).is_none());
        let payload = encode_mesh(1, [1, 0], &[ms], &d, false).unwrap();
        assert!(decode(&payload[..payload.len() - 1]).is_none());
        assert!(decode(&[payload.as_slice(), &[0]].concat()).is_none());

        let count_at = 1 + 3 * std::mem::size_of::<u64>();
        let mut invalid = payload.clone();
        invalid[count_at] = MAX_MESH_LAYOUT as u8 + 1;
        assert!(decode(&invalid).is_none());
        invalid[count_at] = 1;
        invalid[count_at + 1] = input as u8;
        assert!(decode(&invalid).is_none());
        let state_at = count_at + 2;
        let overlong = [&payload[..state_at], &[0x81, 0], &payload[state_at + 1..]].concat();
        assert!(decode(&overlong).is_none());
    }

    #[test]
    fn mesh_bounds_and_empty_subobjects_survive_the_worker_job() {
        let layout = [0, 25, 2, 3, 4, 5, 8, 9, 10, 21, 17, 12, 14, 15, 16];
        let desc = described();
        for bounds in [false, true] {
            let job = encode_mesh(1, [1, 0], &layout, &desc, bounds).unwrap();
            let Some(Entry::MeshPipeline(record)) = decode(&job) else { panic!("mesh record missing") };
            assert_eq!(record.layout, layout);
            assert_eq!(record.depth_bounds, bounds);
            assert_eq!(record.shaders, [1, 0]);
            let state = depth_stencil1(&record.state().DepthStencilState, record.depth_bounds);
            assert_eq!(state.BackFace, desc.DepthStencilState.BackFace);
            assert_eq!(state.DepthBoundsTestEnable.as_bool(), bounds);
            assert!(decode(&job[..job.len() - 1]).is_none());
            let mut bad = job; *bad.last_mut().unwrap() = 2;
            assert!(decode(&bad).is_none());
        }
        assert!(encode_mesh(1, [1, 0], &[25, 11], &desc, true).is_none());
    }

    #[test]
    fn complete_jobs_reject_damaged_or_unknown_entries() {
        let dir = directory("complete-job");
        let path = dir.0.join("job.bin");
        assert!(read_job(&path).is_err());
        {
            let mut writer = Writer::open(&path, u64::MAX).unwrap();
            writer.add(&shader_entry(5, b"shader")).unwrap();
        }
        assert_eq!(read_job(&path).unwrap().len(), 1);
        let original = std::fs::read(&path).unwrap();
        std::fs::write(&path, [&original[..], &[1, 2]].concat()).unwrap();
        assert!(read_job(&path).is_err());
        assert_eq!(read(&path).len(), 1);
        std::fs::write(&path, original).unwrap();
        Writer::open(&path, u64::MAX).unwrap().add(&[0xff]).unwrap();
        assert!(read_job(&path).is_err());
    }

    #[test]
    fn history_reader_keeps_verified_entries_after_an_incomplete_final_append() {
        let dir = directory("history-tail");
        let path = dir.0.join("history.bin");
        let first = shader_entry(5, b"shader");
        let mut writer = Writer::open(&path, u64::MAX).unwrap();
        writer.add(&first).unwrap();
        drop(writer);
        let original = std::fs::read(&path).unwrap();
        let mut writer = Writer::open(&path, u64::MAX).unwrap();
        writer.add(&shader_entry(6, b"next")).unwrap();
        drop(writer);
        let complete = std::fs::read(&path).unwrap();
        let second = &complete[original.len()..];
        for tail in [&second[..3], &second[..second.len() - 2]] {
            std::fs::write(&path, [original.as_slice(), tail].concat()).unwrap();
            assert_eq!(read_history_payloads(&path).unwrap(), vec![first.clone()]);
            assert!(read_job(&path).is_err(), "worker jobs still require whole frames");
        }
        let mut corrupt = original;
        corrupt[HEADER + 8] ^= 1;
        std::fs::write(&path, corrupt).unwrap();
        assert!(read_history_payloads(&path).is_err(), "a complete but corrupt frame is not a torn append");
        std::fs::write(&path, &complete).unwrap();
        Writer::open(&path, u64::MAX).unwrap().add(&[0xff]).unwrap();
        assert_eq!(read_history_payloads(&path).unwrap(), vec![first, shader_entry(6, b"next")]);
        assert!(read_job(&path).is_err(), "an unsupported worker entry remains an error");
    }

    #[test]
    fn legacy_pipeline_and_mesh_entries_share_version_one_history() {
        let dir = directory("mesh-version-one");
        let path = dir.0.join("records.bin");
        let legacy = unsafe { encode(3, [3, 0, 0, 0, 0], &described()) };
        let shader = shader_entry(5, b"mesh");
        let mesh = encode_mesh(5, [5, 0], &[D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS.0 as u32], &described(), false).unwrap();
        let mut writer = Writer::open(&path, 1 << 20).unwrap();
        writer.add(&legacy).unwrap();
        writer.add(&mesh).unwrap();
        writer.add(&shader).unwrap();
        drop(writer);
        assert_eq!(&std::fs::read(&path).unwrap()[8..HEADER], &1u32.to_le_bytes());
        assert_eq!(read(&path), vec![legacy.clone(), mesh.clone(), shader.clone()]);
        assert_eq!(pipeline(&legacy).key, 3);
        assert!(matches!(decode(&mesh), Some(Entry::MeshPipeline(_))));
        assert!(matches!(decode(&shader), Some(Entry::Shader(5, _))));
    }

    /// Written, read back in order, each entry once; a file cut short in its last entry keeps the
    /// ones before it and the writer goes on after them.
    #[test]
    fn entries_are_written_once_and_read_back() {
        let dir = directory("round");
        let p = dir.0.join("cache").join("records.bin");
        let a = unsafe { encode(1, [1, 0, 0, 0, 0], &described()) };
        let b = shader_entry(2, b"shader");
        let mut w = Writer::open(&p, 1 << 20).unwrap();
        assert_eq!(w.add(&a).unwrap(), Added::New);
        assert_eq!(w.add(&b).unwrap(), Added::New);
        assert_eq!(w.add(&a).unwrap(), Added::Known);
        drop(w);
        assert_eq!(read(&p), vec![a.clone(), b.clone()]);
        let mut w = Writer::open(&p, 1 << 20).unwrap();
        assert_eq!((w.count(), w.add(&b).unwrap()), (2, Added::Known), "known from the file");
        drop(w);
        // a run cut short in its third entry
        let whole = std::fs::read(&p).unwrap();
        std::fs::write(&p, [whole.as_slice(), &[40, 0, 0, 0, 1, 2]].concat()).unwrap();
        assert_eq!(read(&p), vec![a.clone(), b.clone()]);
        let c = shader_entry(3, b"another");
        let mut w = Writer::open(&p, 1 << 20).unwrap();
        assert_eq!(w.add(&c).unwrap(), Added::New);
        drop(w);
        assert_eq!(read(&p), vec![a.clone(), b.clone(), c.clone()]);
        // a damaged entry ends the file there
        let mut bytes = std::fs::read(&p).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        std::fs::write(&p, &bytes).unwrap();
        assert_eq!(read(&p), vec![a, b]);
    }

    /// A file of another version (or no file of records at all) is read as none, and the writer
    /// starts it again.
    #[test]
    fn a_file_of_another_version_is_passed_over() {
        let dir = directory("version");
        let p = dir.0.join("records.bin");
        let a = shader_entry(5, b"five");
        let mut w = Writer::open(&p, 1 << 20).unwrap();
        w.add(&a).unwrap();
        drop(w);
        let mut bytes = std::fs::read(&p).unwrap();
        bytes[8..12].copy_from_slice(&(VERSION + 1).to_le_bytes());
        std::fs::write(&p, &bytes).unwrap();
        assert!(read(&p).is_empty());
        let mut w = Writer::open(&p, 1 << 20).unwrap();
        assert_eq!((w.count(), w.add(&a).unwrap()), (0, Added::New));
        drop(w);
        assert_eq!(read(&p), vec![a.clone()]);
        assert_eq!(&std::fs::read(&p).unwrap()[8..12], &VERSION.to_le_bytes());
        std::fs::write(&p, b"not records").unwrap();
        assert!(read(&p).is_empty());
        assert!(read(&dir.0.join("none.bin")).is_empty());
    }

    /// An entry that would take the file past its cap is not written, nor any after it.
    #[test]
    fn the_file_stops_at_its_cap() {
        assert_eq!(cap_of(None), 64 << 20);
        assert_eq!(cap_of(Some(" 2 ")), 2 << 20);
        assert_eq!(cap_of(Some("lots")), 64 << 20);
        let dir = directory("cap");
        let p = dir.0.join("records.bin");
        let (a, b, small) = (shader_entry(1, &[1; 40]), shader_entry(2, &[2; 40]), shader_entry(3, &[]));
        // (room for `small` after `a`, not for `b`)
        let cap = (HEADER + 8 + a.len() + 8 + small.len()) as u64;
        let mut w = Writer::open(&p, cap).unwrap();
        assert_eq!(w.add(&a).unwrap(), Added::New);
        assert_eq!(w.add(&b).unwrap(), Added::Full);
        assert_eq!(w.add(&small).unwrap(), Added::Full, "nothing after the cap was hit");
        assert_eq!(w.add(&a).unwrap(), Added::Known);
        drop(w);
        assert_eq!(read(&p), vec![a]);
        assert!(std::fs::metadata(&p).unwrap().len() <= cap);
    }

    #[test]
    fn varints_round_trip() {
        for v in [0u64, 1, 0x7f, 0x80, 0x3fff, 0x4000, u32::MAX as u64, u64::MAX] {
            let mut out = Vec::new();
            put_var(&mut out, v);
            let mut r = Reader(&out);
            assert_eq!(r.var(), Some(v));
            assert!(r.0.is_empty());
        }
        assert_eq!(Reader(&[0x80]).var(), None, "cut short");
    }
}
