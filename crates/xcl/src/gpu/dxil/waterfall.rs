//! De-scalarize RDNA2 sampler (`S#`) waterfall self-loops into single-pass SM 6.6
//! non-uniform heap sampler lookups (`SamplerDescriptorHeap[NonUniformResourceIndex(...)]`).
//!
//! RDNA2 hardware requires `SSAMP` on `ENC_MIMG` to be wave-uniform, so console shaders
//! wrap per-lane sampler descriptors `v[vb..vb+3]` in a self-loop:
//! ```text
//! loop:
//!   v_readfirstlane_b32 s[sb+0..sb+3], v[vb+0..vb+3]
//!   v_cmp_eq_u64        vcc, s[sb+0:sb+1], v[vb+0:vb+1]
//!   v_cmp_eq_u64        s[tmp], s[sb+2:sb+3], v[vb+2:vb+3]
//!   s_and_b64           s[tmp], vcc, s[tmp]
//!   s_and_saveexec_b64  s[iter], s[tmp]
//!   ... (uniform s_load* + image_sample* using s[sb..sb+3] as SSAMP) ...
//!   s_xor_b64           exec, exec, s[iter]
//!   s_cbranch_execnz    loop
//! fallthrough:
//!   s_mov_b64           exec, s[save]
//! ```
//! Because XCL's Direct DXIL backend already lowers dynamic `SSAMP` via
//! `SamplerDescriptorHeap[NonUniformResourceIndex(s3 & SAMPLER_HEAP_MASK)]`, the entire
//! waterfall loop (and its cross-half split-wave64 exchanges and backward CFG edge) can be
//! collapsed into straight-line execution reading `v[vb+3]` directly when none of the
//! waterfall's scalar temporaries are live out of the loop.

use std::collections::{BTreeMap, HashSet};

use crate::gpu::rdna2::{self, Decoded, Variant};

use super::cfg::{Cfg, Term};

const VCC_LO: u64 = 106;
const EXEC_LO: u64 = 126;
const SCC_REG: u64 = 200;

fn field(d: &Decoded, name: &str) -> Option<u64> {
    rdna2::field_value(d.enc, &d.words, name)
}

fn is_noop(name: &str) -> bool {
    matches!(name, "S_NOP" | "V_NOP" | "S_WAITCNT" | "S_WAITCNT_VSCNT" | "S_WAITCNT_DEPCTR")
}

/// Scalar registers + VCC (106/107) + SCC (200) read and written by `d`.
fn scalar_uses_defs(d: &Decoded) -> (Vec<u64>, Vec<u64>) {
    let (mut r, mut w) = rdna2::sgpr_uses(d);
    for o in d.ienc.operands {
        if !o.implicit {
            continue;
        }
        if o.ty.contains("VCC") {
            let dst = if o.output { &mut w } else { &mut r };
            dst.push(VCC_LO);
            dst.push(VCC_LO + 1);
        } else if o.ty.contains("SCC") {
            let dst = if o.output { &mut w } else { &mut r };
            dst.push(SCC_REG);
        } else if o.ty.contains("EXEC") {
            let dst = if o.output { &mut w } else { &mut r };
            dst.push(EXEC_LO);
            dst.push(EXEC_LO + 1);
        }
    }
    if d.enc.name == "ENC_VOPC" {
        w.push(VCC_LO);
        w.push(VCC_LO + 1);
    }
    match d.inst.name {
        "S_CBRANCH_VCCZ" | "S_CBRANCH_VCCNZ" => {
            r.push(VCC_LO);
            r.push(VCC_LO + 1);
        }
        "S_CBRANCH_SCC0" | "S_CBRANCH_SCC1" => r.push(SCC_REG),
        "S_CBRANCH_EXECZ" | "S_CBRANCH_EXECNZ" => {
            r.push(EXEC_LO);
            r.push(EXEC_LO + 1);
        }
        _ => {}
    }
    (r, w)
}

/// Backward dataflow liveness of scalar regs (0..128) + SCC (200) at each block's entry.
fn scalar_live_in(cfg: &Cfg) -> Vec<HashSet<u64>> {
    let n = cfg.blocks.len();
    let mut use_b = vec![HashSet::new(); n];
    let mut def_b = vec![HashSet::new(); n];
    for (b, blk) in cfg.blocks.iter().enumerate() {
        let mut iter = blk.insts.iter().copied().collect::<Vec<_>>();
        if let Term::Cond(br, _, _) = blk.term {
            iter.push(br);
        }
        for idx in iter {
            let (uses, defs) = scalar_uses_defs(&cfg.insts[idx]);
            for u in uses {
                if !def_b[b].contains(&u) {
                    use_b[b].insert(u);
                }
            }
            for df in defs {
                def_b[b].insert(df);
            }
        }
    }
    let mut live_in = vec![HashSet::new(); n];
    let mut changed = true;
    while changed {
        changed = false;
        for &b in cfg.rpo.iter().rev() {
            let mut out = HashSet::new();
            match cfg.blocks[b].term {
                Term::Jump(t) => out.extend(&live_in[t]),
                Term::Cond(_, t, f) => {
                    out.extend(&live_in[t]);
                    out.extend(&live_in[f]);
                }
                Term::End => {}
            }
            let mut new_in = use_b[b].clone();
            for r in out {
                if !def_b[b].contains(&r) {
                    new_in.insert(r);
                }
            }
            if new_in != live_in[b] {
                live_in[b] = new_in;
                changed = true;
            }
        }
    }
    live_in
}

/// Match `v_cmp_eq_u64` comparing 64-bit SGPR pair `s_base` and 64-bit VGPR pair `v_base`.
/// Returns the destination scalar pair register (106 for VOPC implicit VCC, or SDST for VOP3).
fn match_vcmp_eq_u64(d: &Decoded, s_base: u64, v_base: u64) -> Option<u64> {
    if d.inst.name != "V_CMP_EQ_U64" || d.variant != Variant::Plain {
        return None;
    }
    let s0 = field(d, "SRC0")?;
    let is_vopc = d.enc.name == "ENC_VOPC";
    let s1 = if is_vopc {
        field(d, "VSRC1")?
    } else {
        field(d, "SRC1")?
    };
    let pair_matches = (s0 == s_base && s1 == 256 + v_base) || (s1 == s_base && s0 == 256 + v_base);
    // In VOPC, VSRC1 is a raw VGPR index (0..255), whereas in VOP3 VGPRs are 256..511.
    let vopc_matches = is_vopc && s0 == s_base && s1 == v_base;
    if !pair_matches && !vopc_matches {
        return None;
    }
    if is_vopc {
        Some(VCC_LO)
    } else {
        field(d, "VDST").or_else(|| field(d, "SDST"))
    }
}

/// Collapse 4-dword sampler (`S#`) waterfall self-loops in `cfg` and return a map
/// `mimg_pc -> vgpr_index_of_s3` for each collapsed `ENC_MIMG` instruction.
pub fn collapse(cfg: &mut Cfg) -> BTreeMap<u64, u64> {
    if std::env::var("XCL_WATERFALL_COLLAPSE").is_ok_and(|v| v.trim() == "0") {
        return BTreeMap::new();
    }
    let mut ssamp_vgpr = BTreeMap::new();
    let live_in = scalar_live_in(cfg);
    let mut collapsed_blocks = Vec::new();

    for b in 0..cfg.blocks.len() {
        let Term::Cond(br_idx, taken, fallthrough) = cfg.blocks[b].term else { continue };
        if taken != b || fallthrough == b {
            continue;
        }
        if cfg.insts[br_idx].inst.name != "S_CBRANCH_EXECNZ" {
            continue;
        }
        // Fallthrough must immediately restore EXEC (e.g. `s_mov_b64 exec, s[save]`) so leaving
        // EXEC intact at the end of `b` produces the exact same EXEC after `fallthrough`'s restore.
        let restores_exec = cfg.blocks[fallthrough]
            .insts
            .iter()
            .map(|&i| &cfg.insts[i])
            .find(|d| !is_noop(d.inst.name))
            .is_some_and(|d| {
                matches!(d.inst.name, "S_MOV_B64" | "S_MOV_B32")
                    && field(d, "SDST") == Some(EXEC_LO)
            });
        if !restores_exec {
            continue;
        }

        // Collect non-noop instructions of the self-loop block.
        let active: Vec<usize> = cfg.blocks[b]
            .insts
            .iter()
            .copied()
            .filter(|&i| !is_noop(cfg.insts[i].inst.name))
            .collect();
        // Need at least: 4 readfirstlane + 2 v_cmp_eq_u64 + 1 s_and + 1 s_and_saveexec + 1 mimg + 1 s_xor = 10.
        if active.len() < 10 {
            continue;
        }

        // 1. Prefix: 4× `V_READFIRSTLANE_B32 s[sb+k], v[vb+k]` (consecutive aligned SGPRs, any 4 VGPRs).
        let mut rfl = [(0u64, 0u64); 4];
        let mut ok = true;
        for k in 0..4 {
            let d = &cfg.insts[active[k]];
            if d.inst.name != "V_READFIRSTLANE_B32" || d.variant != Variant::Plain {
                ok = false;
                break;
            }
            let (Some(sd), Some(src)) = (field(d, "VDST"), field(d, "SRC0")) else {
                ok = false;
                break;
            };
            if sd >= 104 || src < 256 {
                ok = false;
                break;
            }
            rfl[k] = (sd, src - 256);
        }
        if !ok {
            continue;
        }
        let sb = rfl[0].0;
        let vb = rfl[0].1;
        if sb % 4 != 0
            || rfl[1] != (sb + 1, vb + 1)
            || rfl[2] != (sb + 2, vb + 2)
            || rfl[3] != (sb + 3, vb + 3)
        {
            continue;
        }

        // 2. Two `V_CMP_EQ_U64` comparing (sb..sb+1, vb..vb+1) and (sb+2..sb+3, vb+2..vb+3).
        let (Some(c0), Some(c1)) = (
            match_vcmp_eq_u64(&cfg.insts[active[4]], sb, vb),
            match_vcmp_eq_u64(&cfg.insts[active[5]], sb + 2, vb + 2),
        ) else {
            continue;
        };

        // 3. `S_AND_B64` combining `c0` and `c1` into `mask_reg`.
        let and_d = &cfg.insts[active[6]];
        if and_d.inst.name != "S_AND_B64" {
            continue;
        }
        let (Some(mask_reg), Some(a0), Some(a1)) = (field(and_d, "SDST"), field(and_d, "SSRC0"), field(and_d, "SSRC1")) else {
            continue;
        };
        if !((a0 == c0 && a1 == c1) || (a0 == c1 && a1 == c0)) {
            continue;
        }

        // 4. `S_AND_SAVEEXEC_B64 s[iter], mask_reg`.
        let save_d = &cfg.insts[active[7]];
        if save_d.inst.name != "S_AND_SAVEEXEC_B64" || field(save_d, "SSRC0") != Some(mask_reg) {
            continue;
        }
        let Some(iter_reg) = field(save_d, "SDST") else { continue };

        // 5. Footer: `S_XOR_B64 exec, exec, s[iter]`.
        let xor_d = &cfg.insts[*active.last().unwrap()];
        if xor_d.inst.name != "S_XOR_B64" || field(xor_d, "SDST") != Some(EXEC_LO) {
            continue;
        }
        let (Some(x0), Some(x1)) = (field(xor_d, "SSRC0"), field(xor_d, "SSRC1")) else { continue };
        if !((x0 == EXEC_LO && x1 == iter_reg) || (x1 == EXEC_LO && x0 == iter_reg)) {
            continue;
        }

        // 6. Validate body instructions `active[8..active.len()-1]`:
        //    only uniform SMEM loads and `ENC_MIMG` sampling/gather ops using `SSAMP = sb / 4`.
        let body = &active[8..active.len() - 1];
        if body.is_empty() {
            continue;
        }
        let mut mimg_pcs = Vec::new();
        let mut body_ok = true;
        for &idx in body {
            let d = &cfg.insts[idx];
            if d.enc.name == "ENC_MIMG" {
                if d.inst.name.starts_with("IMAGE_BVH") || d.inst.name.starts_with("IMAGE_ATOMIC") {
                    body_ok = false;
                    break;
                }
                let Some(ssamp) = field(d, "SSAMP") else {
                    body_ok = false;
                    break;
                };
                if ssamp * 4 != sb {
                    body_ok = false;
                    break;
                }
                // SRSRC must not overlap `sb..sb+4`.
                if let Some(srsrc) = field(d, "SRSRC") {
                    let sr = srsrc * 4;
                    if sr < sb + 4 && sr + 8 > sb {
                        body_ok = false;
                        break;
                    }
                }
                // MIMG must not overwrite `vb..vb+4` (in case there are multiple MIMGs in one body).
                let (_, vdefs) = rdna2::vgpr_uses(d);
                if vdefs.iter().any(|&v| v >= vb && v < vb + 4) {
                    body_ok = false;
                    break;
                }
                mimg_pcs.push(d.pc);
            } else if d.enc.name == "ENC_SMEM" && d.inst.name.starts_with("S_") && d.inst.name.contains("LOAD") {
                let (suses, sdefs) = scalar_uses_defs(d);
                if suses.iter().any(|&s| (s >= sb && s < sb + 4) || (s >= iter_reg && s < iter_reg + 2))
                    || sdefs.iter().any(|&s| (s >= sb && s < sb + 4) || (s >= iter_reg && s < iter_reg + 2) || s == EXEC_LO || s == EXEC_LO + 1)
                {
                    body_ok = false;
                    break;
                }
            } else {
                body_ok = false;
                break;
            }
        }
        if !body_ok || mimg_pcs.is_empty() {
            continue;
        }

        // 7. None of the waterfall's scalar temporaries (sb..sb+4, c0..c0+2, c1..c1+2,
        //    mask_reg..mask_reg+2, iter_reg..iter_reg+2, SCC) may be live into `fallthrough`.
        let out_live = &live_in[fallthrough];
        let clobbered = [
            sb, sb + 1, sb + 2, sb + 3,
            c0, c0 + 1, c1, c1 + 1,
            mask_reg, mask_reg + 1,
            iter_reg, iter_reg + 1,
            SCC_REG,
        ];
        if clobbered.iter().any(|r| out_live.contains(r)) {
            continue;
        }

        // All preconditions proven: collapse the self-loop into straight-line body!
        for pc in mimg_pcs {
            ssamp_vgpr.insert(pc, vb + 3);
        }
        collapsed_blocks.push((b, fallthrough, body.to_vec()));
    }

    for (b, fallthrough, body) in collapsed_blocks {
        cfg.blocks[b].insts = body;
        cfg.blocks[b].term = Term::Jump(fallthrough);
        cfg.blocks[b].preds.retain(|&p| p != b);
        cfg.headers.remove(&b);
    }
    ssamp_vgpr
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::rdna2;

    fn enc(name: &str, enc_name: &str, fields: &[(&str, u64)]) -> Vec<u8> {
        rdna2::encode(name, enc_name, fields, None).unwrap_or_else(|e| panic!("{name}: {e}"))
    }

    #[test]
    fn collapses_sampler_waterfall_self_loop_and_preserves_s3_vgpr() {
        let mut code = Vec::new();
        // s_mov_b64 s[32:33], exec
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]));
        let loop_pc = code.len();
        // 4x v_readfirstlane_b32 s[8..11], v[85..88]
        for k in 0..4u64 {
            code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8 + k), ("SRC0", 256 + 85 + k)]));
        }
        // v_cmp_eq_u64 vcc, s[8:9], v[85:86]
        code.extend(enc("V_CMP_EQ_U64", "ENC_VOPC", &[("SRC0", 8), ("VSRC1", 85)]));
        // v_cmp_eq_u64 s[0:1], s[10:11], v[87:88]
        code.extend(enc("V_CMP_EQ_U64", "ENC_VOP3", &[("VDST", 0), ("SRC0", 10), ("SRC1", 256 + 87)]));
        // s_and_b64 s[0:1], vcc, s[0:1]
        code.extend(enc("S_AND_B64", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 106), ("SSRC1", 0)]));
        // s_and_saveexec_b64 s[34:35], s[0:1]
        code.extend(enc("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 34), ("SSRC0", 0)]));
        let mimg_pc = code.len() as u64;
        // image_sample_lz v[97:98], v[94:95], s[0:7], s[8:11] dmask:0x3 dim:1
        code.extend(enc("IMAGE_SAMPLE_LZ", "ENC_MIMG", &[
            ("VDATA", 97), ("VADDR", 94), ("SRSRC", 0), ("SSAMP", 2), ("DMASK", 0x3), ("DIM", 1),
        ]));
        // s_xor_b64 exec, exec, s[34:35]
        code.extend(enc("S_XOR_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 34)]));
        // s_cbranch_execnz loop_pc
        let br_pc = code.len();
        let rel = ((loop_pc as isize) - ((br_pc + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
        // fallthrough: s_mov_b64 exec, s[32:33]; s_endpgm
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 32)]));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let mut cfg = Cfg::build(&code).expect("cfg");
        assert!(!cfg.headers.is_empty(), "self-loop should be a header before collapse");
        let map = collapse(&mut cfg);
        assert_eq!(map.get(&mimg_pc), Some(&88), "mimg should read s3 from v88");
        assert!(cfg.headers.is_empty(), "self-loop header should be removed");
    }

    #[test]
    fn refuses_collapse_when_waterfall_sgpr_is_live_out() {
        let mut code = Vec::new();
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]));
        let loop_pc = code.len();
        for k in 0..4u64 {
            code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8 + k), ("SRC0", 256 + 85 + k)]));
        }
        code.extend(enc("V_CMP_EQ_U64", "ENC_VOPC", &[("SRC0", 8), ("VSRC1", 85)]));
        code.extend(enc("V_CMP_EQ_U64", "ENC_VOP3", &[("VDST", 0), ("SRC0", 10), ("SRC1", 256 + 87)]));
        code.extend(enc("S_AND_B64", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 106), ("SSRC1", 0)]));
        code.extend(enc("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 34), ("SSRC0", 0)]));
        code.extend(enc("IMAGE_SAMPLE_LZ", "ENC_MIMG", &[
            ("VDATA", 97), ("VADDR", 94), ("SRSRC", 0), ("SSAMP", 2), ("DMASK", 0x3), ("DIM", 1),
        ]));
        code.extend(enc("S_XOR_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 34)]));
        let br_pc = code.len();
        let rel = ((loop_pc as isize) - ((br_pc + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
        // fallthrough restores exec, then reads s8 (waterfall temp) -> must NOT collapse!
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 32)]));
        code.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 8)]));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let mut cfg = Cfg::build(&code).expect("cfg");
        let map = collapse(&mut cfg);
        assert!(map.is_empty(), "must refuse collapse when s8 is live out of loop");
        assert!(!cfg.headers.is_empty(), "loop header must remain");
    }

    #[test]
    fn collapsed_waterfall_translates_and_validates_direct_dxil() {
        use super::super::{kernel, validate};
        let mut code = Vec::new();
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]));
        let loop_pc = code.len();
        for k in 0..4u64 {
            code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8 + k), ("SRC0", 256 + 10 + k)]));
        }
        code.extend(enc("V_CMP_EQ_U64", "ENC_VOPC", &[("SRC0", 8), ("VSRC1", 10)]));
        code.extend(enc("V_CMP_EQ_U64", "ENC_VOP3", &[("VDST", 0), ("SRC0", 10), ("SRC1", 256 + 12)]));
        code.extend(enc("S_AND_B64", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 106), ("SSRC1", 0)]));
        code.extend(enc("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 34), ("SSRC0", 0)]));
        code.extend(enc("IMAGE_SAMPLE_LZ", "ENC_MIMG", &[
            ("VDATA", 20), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 2), ("DMASK", 0x3), ("DIM", 1),
        ]));
        code.extend(enc("S_XOR_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 34)]));
        let br_pc = code.len();
        let rel = ((loop_pc as isize) - ((br_pc + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 32)]));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let ko = kernel::KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 };
        let dxil = kernel::translate(&code, ko).expect("direct translate with waterfall collapse");
        validate::validate(&dxil).expect("dxil validate");
        let dis = validate::disassemble(&dxil).expect("dxil disassemble");
        assert!(dis.contains("createHandleFromHeap"), "expected sampler heap handle:\n{dis}");
        assert!(!dis.contains("waveReadLaneFirst"), "collapsed waterfall should not emit waveReadLaneFirst:\n{dis}");
        assert!(!dis.contains("waveActiveBallot"), "collapsed waterfall should not emit waveActiveBallot:\n{dis}");

        // Also validate under split-wave64 (no waveActiveBallot from waterfall comparisons).
        let ko_split = kernel::KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
        let dxil_split = kernel::translate(&code, ko_split).expect("split-wave64 direct translate");
        validate::validate(&dxil_split).expect("split-wave64 dxil validate");
        let dis_split = validate::disassemble(&dxil_split).expect("split-wave64 disassemble");
        assert!(dis_split.contains("createHandleFromHeap"), "expected sampler heap handle in split-wave64:\n{dis_split}");
        assert!(!dis_split.contains("waveActiveBallot"), "collapsed split-wave64 waterfall should not emit waveActiveBallot:\n{dis_split}");
    }
}
