//! Legacy D3D12 transitions for the R16 depth textures used by enhanced Xbox barriers.

use std::collections::HashMap;
use std::mem::ManuallyDrop;
use std::sync::{Mutex, OnceLock};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R16_TYPELESS;

#[derive(Clone, Copy)]
struct Shape {
    mips: u32,
    slices: u32,
}

#[derive(Debug, PartialEq)]
pub(super) struct Transition {
    pub resource: usize,
    pub subresource: u32,
    before: D3D12_RESOURCE_STATES,
    pub after: D3D12_RESOURCE_STATES,
}

impl Transition {
    pub unsafe fn native(&self) -> D3D12_RESOURCE_BARRIER {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::transmute_copy(&self.resource),
                    Subresource: self.subresource,
                    StateBefore: self.before,
                    StateAfter: self.after,
                }),
            },
        }
    }
}

static R16_TEXTURES: OnceLock<Mutex<HashMap<usize, Shape>>> = OnceLock::new();

pub(super) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("XCL_R16_DEPTH_BARRIERS").as_deref() != Ok("0"))
}

pub(super) fn created(res: usize, title: &[u8; 0x38], pc: &[u8; 0x38]) {
    let dword = |desc: &[u8; 0x38], at: usize| u32::from_le_bytes(desc[at..at + 4].try_into().unwrap());
    let depth_uav = (D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0) as u32;
    if !enabled()
        || dword(pc, 0) != D3D12_RESOURCE_DIMENSION_TEXTURE2D.0 as u32
        || dword(pc, 0x20) != DXGI_FORMAT_R16_TYPELESS.0 as u32
        || dword(pc, 0x24) != 1
        || dword(title, 0x30) & depth_uav != depth_uav
        || dword(pc, 0x30) & depth_uav != D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 as u32
    {
        return;
    }
    let word = |at: usize| u32::from(u16::from_le_bytes(pc[at..at + 2].try_into().unwrap()));
    let (mips, slices) = (word(0x1e), word(0x1c));
    if mips != 0 && slices != 0 {
        R16_TEXTURES.get_or_init(Mutex::default).lock().unwrap().insert(res, Shape { mips, slices });
    }
}

pub(super) fn forgotten(res: usize) {
    if let Some(textures) = R16_TEXTURES.get() {
        textures.lock().unwrap().remove(&res);
    }
}

fn native_state(layout: D3D12_BARRIER_LAYOUT, access: D3D12_BARRIER_ACCESS) -> Option<D3D12_RESOURCE_STATES> {
    let shaders = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0;
    let state = match (layout, access) {
        // The resource cannot simultaneously carry native DEPTH_STENCIL and UAV flags.
        // Its initial Xbox UAV layout rests in the native depth-write state.
        (D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS)
        | (D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE) => D3D12_RESOURCE_STATE_DEPTH_WRITE.0,
        (D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_SHADER_RESOURCE) => shaders,
        (D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ) => D3D12_RESOURCE_STATE_DEPTH_READ.0,
        (D3D12_BARRIER_LAYOUT_COPY_SOURCE, D3D12_BARRIER_ACCESS_COPY_SOURCE) => D3D12_RESOURCE_STATE_COPY_SOURCE.0,
        (D3D12_BARRIER_LAYOUT_COPY_DEST, D3D12_BARRIER_ACCESS_COPY_DEST) => D3D12_RESOURCE_STATE_COPY_DEST.0,
        (D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ, access)
            if access.0 == (D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0 | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0) =>
        {
            D3D12_RESOURCE_STATE_DEPTH_READ.0 | shaders
        }
        _ => return None,
    };
    Some(D3D12_RESOURCE_STATES(state))
}

fn append_transition(shape: Shape, res: usize, barrier: &D3D12_TEXTURE_BARRIER, out: &mut Vec<Transition>) {
    if barrier.Flags != D3D12_TEXTURE_BARRIER_FLAG_NONE
        || barrier.SyncBefore == D3D12_BARRIER_SYNC_SPLIT || barrier.SyncAfter == D3D12_BARRIER_SYNC_SPLIT
    {
        return;
    }
    let Some(before) = native_state(barrier.LayoutBefore, barrier.AccessBefore) else { return };
    let Some(after) = native_state(barrier.LayoutAfter, barrier.AccessAfter) else { return };
    if before == after {
        return;
    }
    let record = |subresource| Transition { resource: res, subresource, before, after };
    let range = barrier.Subresources;
    let first = range.IndexOrFirstMipLevel;
    if range.NumMipLevels == 0 {
        if first == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES || first < shape.slices * shape.mips {
            out.push(record(first));
        }
        return;
    }
    let Some(end_mip) = first.checked_add(range.NumMipLevels) else { return };
    let Some(end_slice) = range.FirstArraySlice.checked_add(range.NumArraySlices) else { return };
    if end_mip > shape.mips || end_slice > shape.slices || range.FirstPlane != 0 || range.NumPlanes != 1 {
        return;
    }
    for slice in range.FirstArraySlice..end_slice {
        for mip in first..end_mip {
            out.push(record(slice * shape.mips + mip));
        }
    }
}

pub(super) fn record(res: usize, barrier: &D3D12_TEXTURE_BARRIER, out: &mut Vec<Transition>) {
    let shape = R16_TEXTURES.get().and_then(|textures| textures.lock().unwrap().get(&res).copied());
    if let Some(shape) = shape {
        append_transition(shape, res, barrier, out);
    }
}

#[cfg(test)]
#[test]
fn r16_shadow_transitions_name_the_selected_slice_and_preserve_the_uav_park_state() {
    let mut barriers = Vec::new();
    let shape = Shape { mips: 1, slices: 6 };
    let mut transition = D3D12_TEXTURE_BARRIER {
        LayoutBefore: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        LayoutAfter: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
            IndexOrFirstMipLevel: 0, NumMipLevels: 1, FirstArraySlice: 4, NumArraySlices: 1, FirstPlane: 0, NumPlanes: 1,
        },
        ..Default::default()
    };
    append_transition(shape, 0x1234, &transition, &mut barriers);
    assert_eq!(barriers, [Transition {
        resource: 0x1234,
        subresource: 4,
        before: D3D12_RESOURCE_STATE_DEPTH_WRITE,
        after: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    }]);
    transition.Subresources.FirstArraySlice = 6;
    append_transition(shape, 0x1234, &transition, &mut barriers);
    assert_eq!(barriers.len(), 1);
    transition.Subresources.FirstArraySlice = 0;
    transition.SyncAfter = D3D12_BARRIER_SYNC_SPLIT;
    append_transition(shape, 0x1234, &transition, &mut barriers);
    assert_eq!(barriers.len(), 1);
}
