//! Batch independent constant V_READLANE reads of the same VGPR into one split-wave meet.
//! Read the actual hardware lanes, including when launch limits leave a partial wave.
//! A result is written to its SGPR at the original instruction, so arithmetic between
//! restores can consume and reuse the same scalar destination.

use std::collections::BTreeMap;

use super::cfg::Cfg;
use super::kernel::real_lds_access;
use super::lower::{Dst, Lw};
use crate::gpu::rdna2::{self, Decoded, Variant};

#[derive(Clone, Copy)]
struct LaneRead {
    index: usize,
    lane: u32,
    dest: u32,
}

struct Batch {
    source: u64,
    reads: Vec<LaneRead>,
}

#[derive(Default)]
pub(super) struct Plan {
    first: BTreeMap<usize, Batch>,
    pub width: u32,
}

// Bound TGSM and live values to one short sequence. A larger run starts a fresh batch.
const MAX: usize = 8;

fn read(d: &Decoded, index: usize) -> Option<(u64, LaneRead)> {
    if d.inst.name != "V_READLANE_B32" || d.enc.name != "ENC_VOP3" || d.variant != Variant::Plain { return None; }
    let field = |n| rdna2::field_value(d.enc, &d.words, n);
    let source = field("SRC0")?.checked_sub(256)?;
    let dest = field("VDST")? as u32;
    let lane = field("SRC1")?.checked_sub(128)?;
    if source >= 256 || dest > 101 || lane >= 64
        || ["ABS", "NEG", "OMOD", "CLAMP", "OP_SEL"].iter().any(|f| field(f).unwrap_or(0) != 0) { return None; }
    Some((source, LaneRead { index, lane: lane as u32, dest }))
}

// Only straight-line operations whose direct lowering never meets another wave, changes
// EXEC or leaves this block. Any other instruction ends the batch, as does a bank write.
fn transparent(d: &Decoded, source: u64) -> bool {
    if d.variant != Variant::Plain { return false; }
    match d.inst.name {
        "S_WAITCNT" | "S_NOP" => true,
        "S_MOV_B32" => rdna2::field_value(d.enc, &d.words, "SDST") == Some(125),
        "V_FMA_F32" | "V_FMAC_F32" | "V_MUL_LEGACY_F32" | "V_MAX_F32" =>
            rdna2::field_value(d.enc, &d.words, "VDST").is_some_and(|v| v != source),
        _ => false,
    }
}

impl Plan {
    pub fn analyze(cfg: &Cfg) -> Self {
        let mut plan = Self::default();
        if cfg.insts.iter().any(|d| real_lds_access(d) || d.inst.name == "S_BARRIER") { return plan; }
        for &block in &cfg.rpo {
            let mut pending: Option<Batch> = None;
            for &index in &cfg.blocks[block].insts {
                let d = &cfg.insts[index];
                if let Some((source, r)) = read(d, index) {
                    if pending.as_ref().is_some_and(|p| p.source != source || p.reads.len() == MAX) {
                        plan.finish(pending.take());
                    }
                    pending.get_or_insert_with(|| Batch { source, reads: Vec::new() }).reads.push(r);
                } else if pending.as_ref().is_some_and(|p| !transparent(d, p.source)) {
                    plan.finish(pending.take());
                }
            }
            plan.finish(pending);
        }
        plan
    }

    fn finish(&mut self, pending: Option<Batch>) {
        if let Some(batch) = pending.filter(|b| b.reads.len() > 1) {
            self.width = self.width.max(batch.reads.len() as u32);
            self.first.insert(batch.reads[0].index, batch);
        }
    }

    // Return a result for this instruction only. All values in pending were produced
    // at the first read of this same straight-line basic block.
    pub fn emit(&self, lw: &mut Lw, index: usize, pending: &mut BTreeMap<usize, (u32, super::module::Value)>) -> bool {
        if let Some(batch) = self.first.get(&index) {
            debug_assert!(pending.is_empty());
            let v = lw.vreg(batch.source);
            let own: Vec<_> = batch.reads.iter().map(|r| {
                let lane = lw.c(r.lane & 31);
                lw.s.wave_read_lane_at(v, lane)
            }).collect();
            let other = lw.exchange_n(&own);
            for ((r, mine), partner) in batch.reads.iter().zip(own).zip(other) {
                let same = lw.cmpc(super::module::Pred::Eq, lw.half, r.lane >> 5);
                pending.insert(r.index, (r.dest, lw.sel(same, mine, partner)));
            }
        }
        if let Some((dest, value)) = pending.remove(&index) {
            lw.write32(&Dst::S(dest as u64), value);
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::dxil::kernel::{translate_compute_tuned, ComputeTuning, KernelOptions};
    use crate::gpu::recomp::{runner, CsInterface, IO_THREAD_LIMIT};

    fn op(name: &str, enc: &str, fields: &[(&str, u64)]) -> Vec<u8> {
        rdna2::encode(name, enc, fields, None).unwrap_or_else(|e| panic!("{name}: {e}"))
    }

    fn restore(source: u64, lane: u64) -> Vec<u8> {
        op("V_READLANE_B32", "ENC_VOP3", &[("VDST", 5), ("SRC0", 256 + source), ("SRC1", lane)])
    }

    fn program(instructions: &[Vec<u8>]) -> Vec<u8> {
        let mut code = instructions.concat();
        code.extend(op("S_ENDPGM", "ENC_SOPP", &[]));
        code
    }

    fn counts(insts: &[Vec<u8>]) -> Vec<usize> {
        let p = Plan::analyze(&Cfg::build(&program(insts)).unwrap());
        p.first.values().map(|b| b.reads.len()).collect()
    }

    #[test]
    fn exchange_groups_stop_at_aliases_exec_branches_memory_and_dynamic_lanes() {
        let r = restore(84, 130);
        let fma = |v| op("V_FMA_F32", "ENC_VOP3", &[("VDST", v), ("SRC0", 5), ("SRC1", 244), ("SRC2", 242)]);
        assert_eq!(counts(&[r.clone(), fma(4), r.clone()]), [2]);
        assert_eq!(counts(&vec![r.clone(); 10]), [8, 2]);
        for barrier in [
            fma(84), restore(3, 160), restore(84, 12),
            op("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 129)]),
            op("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", 2)]),
            op("S_LOAD_DWORD", "ENC_SMEM", &[("SDATA", 1), ("SBASE", 4), ("SOFFSET", 125)]),
        ] {
            assert!(counts(&[r.clone(), barrier, r.clone()]).is_empty());
        }
        for forbidden in [
            op("S_BARRIER", "ENC_SOPP", &[]),
            op("DS_READ_B32", "ENC_DS", &[("VDST", 2), ("ADDR", 0)]),
        ] {
            assert!(counts(&[r.clone(), r.clone(), forbidden]).is_empty());
        }
    }

    #[test]
    fn split_lane_batch_matches_scalar_exchanges_under_partial_launch_and_exec() {
        if runner::wave32_supported() != Ok(true) { return runner::skip_test("no wave32 GPU"); }
        let code = program(&[
            op("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 84), ("SRC0", 256)]),
            op("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 14), ("SRC0", 131), ("VSRC1", 0)]),
            op("V_MOV_B32", "ENC_VOP1", &[("VDST", 15), ("SRC0", 128)]),
            op("S_MOV_B64", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 126)]),
            op("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 129)]),
            restore(84, 130),
            op("V_FMA_F32", "ENC_VOP3", &[("VDST", 10), ("SRC0", 5), ("SRC1", 244), ("SRC2", 242)]),
            restore(84, 161),
            op("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 8)]),
            op("V_MOV_B32", "ENC_VOP1", &[("VDST", 11), ("SRC0", 5)]),
            op("GLOBAL_STORE_DWORDX2", "ENC_FLAT_GLBL", &[("ADDR", 14), ("DATA", 10), ("SADDR", 125)]),
        ]);
        let cs = CsInterface { threads: [64, 1, 1], user_sgprs: 0, tgid: [false; 3], tg_size: false, tid_components: 1 };
        let options = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
        let compile = |lane_batches| translate_compute_tuned(&code, options, &cs, &[], ComputeTuning { lane_batches, lds_words: None }).unwrap().dxil;
        let base = compile(false);
        let batch = compile(true);
        if super::super::kernel::compact_mode() != Some(true) {
            assert_ne!(base, batch);
            let a = super::super::validate::disassemble(&base).unwrap();
            let b = super::super::validate::disassemble(&batch).unwrap();
            assert!(a.matches("atomicrmw").count() > b.matches("atomicrmw").count());
        }
        let sentinel = 0xcdcd_cdcd;
        for limit in [0, 40, 16] {
            let mut sgprs = vec![0; IO_THREAD_LIMIT[2] + 1];
            sgprs[IO_THREAD_LIMIT[0]] = limit;
            let initial = vec![sentinel; 128];
            let mut expected = initial.clone();
            let active = if limit == 0 { 64 } else { limit as usize };
            for (lane, pair) in expected[..2 * active].chunks_exact_mut(2).enumerate() {
                pair[0] = if lane == 0 || lane >= 32 { 5.0f32.to_bits() } else { 0 };
                pair[1] = if active > 33 { 33.0f32.to_bits() } else { 0 };
            }
            for dxil in [&base, &batch] {
                let got = runner::dispatch(dxil, [1, 1, 1], &sgprs, &initial).unwrap();
                assert_eq!(got, expected, "thread limit {limit}");
            }
        }
    }
}
